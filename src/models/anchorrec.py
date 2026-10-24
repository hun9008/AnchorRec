"""Self-contained stochastic MM-anchor AnchorRec model.

The only project model dependency is GeneralRecommender. For every epoch,
MM-ID, MM-V, and MM-T independently stop the MM-side gradient with probability
alignment_detach_prob. Architecture and objectives otherwise match AnchorRec.
"""

import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender
MODALITIES = ("image", "text", "mm")
PAIR_NAMES = ("id", "image", "text")


def build_sim(context):
    """Cosine-similarity matrix with safe handling of zero vectors."""
    norm = torch.norm(context, p=2, dim=-1, keepdim=True).clamp_min(1e-12)
    normalized = context.div(norm)
    return torch.mm(normalized, normalized.transpose(1, 0))


class AnchorRec(GeneralRecommender):
    modalities = MODALITIES
    norm_kind = 'rms'
    model_width = None

    @staticmethod
    def validate_config(config):
        width = config["embedding_size"]
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("embedding_size must be a positive integer")
        probability = float(config["alignment_detach_prob"])
        if not 0.0 <= probability <= 1.0:
            raise ValueError("alignment_detach_prob must be in [0, 1]")

    def __init__(self, config, dataset):
        self.validate_config(config)
        super().__init__(config, dataset)

        # Model hyperparameters
        self.embedding_dim = config["embedding_size"]
        self.n_layers = config["n_layers"]
        self.knn_k = config["knn_k"]
        self.is_sparse = config["is_sparse"]
        self.fusion_coeff = config["fusion_coeff"]
        self.reg_weight = config["reg_weight"]
        self.alignment_loss = config["alignment_loss"]  # Lambda for MM-anchor alignment.
        self.alignment_tau = config["alignment_tau"]
        self.alignment_unique_items = config["alignment_unique_items"]
        self.alignment_unique_users = config["alignment_unique_users"]
        self.amp_loss = float(config["amp_loss"])
        self.ablation = config['ablation'] or 'full'
        if self.ablation not in ('full', 'wo_t', 'wo_v', 'wo_align', 'wo_mp', 'wo_fusion'):
            raise ValueError('Unknown AnchorRec ablation: ' + self.ablation)
        self.active_modalities = tuple(m for m in MODALITIES
                                       if m != {'wo_t': 'text', 'wo_v': 'image'}.get(self.ablation))
        if self.ablation == 'wo_align':
            self.alignment_loss = 0.0
        if self.ablation == 'wo_mp':
            self.amp_loss = 0.0

        if self.v_feat is None:
            raise ValueError("V feature is required")
        if self.t_feat is None:
            raise ValueError("T feature is required")
        if self.mm_feat is None and not self.uses_generated_mm():
            raise ValueError("MM feature is required")

        # Subclasses may replace the external joint feature with a V/T-derived
        # feature.  The returned tensor is only the initialization snapshot
        # used by the fixed MM KNN graph; forward() calls
        # project_mm_features() so a learnable generator remains trainable.
        mm_initial_feature = self.initialize_mm_feature(config)

        # User-item interaction graph
        self.interaction_matrix = dataset.inter_matrix(form="coo").astype(
            np.float32
        )
        self.norm_R, self.norm_adj = self.get_norm_adj_mat()

        # User/item ID embeddings
        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_id_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        # Raw multimodal feature embeddings
        self.image_embedding = nn.Embedding.from_pretrained(
            self.v_feat, freeze=False
        )
        self.text_embedding = nn.Embedding.from_pretrained(
            self.t_feat, freeze=False
        )
        self.mm_embedding = nn.Embedding.from_pretrained(
            mm_initial_feature, freeze=False
        )

        # Feature projections
        self.image_trs = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        self.text_trs = nn.Linear(self.t_feat.shape[1], self.embedding_dim)
        self.mm_trs = nn.Linear(mm_initial_feature.shape[1], self.embedding_dim)

        # Behavior-guided feature gates
        self.gate_v = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_t = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )
        self.gate_mm = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim), nn.Sigmoid()
        )

        # V/T/MM item-item KNN graphs
        dataset_path = os.path.abspath(config["data_path"] + config["dataset"])
        image_adj_file = os.path.join(
            dataset_path, f"image_adj_{self.knn_k}_{self.is_sparse}.pt"
        )
        text_adj_file = os.path.join(
            dataset_path, f"text_adj_{self.knn_k}_{self.is_sparse}.pt"
        )
        source = self.mm_cache_source(config)
        mm_adj_file = os.path.join(
            dataset_path,
            f"vanilla_msca_mm_adj_{self.knn_k}_{self.is_sparse}_{source}.pt",
        )
        self.image_original_adj = self.get_modality_adj(
            self.image_embedding.weight, image_adj_file
        )
        self.text_original_adj = self.get_modality_adj(
            self.text_embedding.weight, text_adj_file
        )
        self.mm_original_adj = self.get_modality_adj(
            self.mm_embedding.weight, mm_adj_file
        )

        # MSCA common-information extractor (same structure and naming as MSCA).
        self.query_common = nn.Sequential(
            nn.Linear(self.embedding_dim, self.embedding_dim),
            nn.Tanh(),
            nn.Linear(self.embedding_dim, 1, bias=False),
        )
        self.softmax = nn.Softmax(dim=-1)

        self.restore_user_e, self.restore_item_e = None, None
        self.fusion_mode = 'red'
        self.preserve_mode = 'anchorrec_mp'
        self.structural_weight = 0.0
        self.structural_enabled = False

        del self._rank_training_statistics

        self.alignment_detach_prob = float(config["alignment_detach_prob"])
        policy_seed = config["alignment_policy_seed"]
        self.alignment_policy_seed = int(
            config["seed"] if policy_seed is None else policy_seed
        )
        self.register_buffer(
            "alignment_policy_epoch", torch.tensor(-1, dtype=torch.long)
        )
        self.register_buffer(
            "alignment_detach_flags",
            torch.zeros(len(PAIR_NAMES), dtype=torch.bool),
        )

    def uses_generated_mm(self):
        return False

    def initialize_mm_feature(self, config):
        return self.mm_feat

    def mm_cache_source(self, config):
        return (
            os.path.basename(os.path.normpath(config["multimodal_data_dir"]))
            or "default"
        )

    def project_mm_features(self):
        return self.mm_trs(self.mm_embedding.weight)

    def _epoch_uniform(self, epoch, pair_index):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(
            self.alignment_policy_seed + 1009 * int(epoch) + 9176 * pair_index
        )
        return float(torch.rand((), generator=generator).item())

    @torch.no_grad()
    def pre_epoch_processing(self):
        self.alignment_policy_epoch.add_(1)
        epoch = int(self.alignment_policy_epoch.item())
        sampled = [
            self._epoch_uniform(epoch, pair_index) < self.alignment_detach_prob
            for pair_index in range(len(PAIR_NAMES))
        ]
        self.alignment_detach_flags.copy_(
            torch.tensor(sampled, dtype=torch.bool, device=self.device)
        )

    def post_epoch_processing(self):
        flags = ", ".join(
            f"{name}={int(flag)}"
            for name, flag in zip(
                PAIR_NAMES, self.alignment_detach_flags.detach().cpu().tolist()
            )
        )
        return (
            "anchor=mm anchor_policy=stochastic_detach_pair "
            f"p={self.alignment_detach_prob:g} "
            f"epoch={int(self.alignment_policy_epoch.item())} detach[{flags}]"
        )

    @property
    def redundancy_scorer(self):
        """Deprecated compatibility alias; MSCA calls this module query_common."""
        return self.query_common

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        """Accept checkpoints saved before query_common matched MSCA naming."""
        old_prefix = prefix + "redundancy_scorer."
        new_prefix = prefix + "query_common."
        for key in list(state_dict):
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix):]
                if new_key not in state_dict:
                    state_dict[new_key] = state_dict[key]
                del state_dict[key]
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs,
        )

    def modality_fusion_coeff(self):
        """Return the modality mass used in the final representation."""
        return self.fusion_coeff

    def get_norm_adj_mat(self):
        R = self.interaction_matrix.tocsr()
        user_degrees = np.asarray(R.sum(axis=1)).ravel()
        item_degrees = np.asarray(R.sum(axis=0)).ravel()
        with np.errstate(divide="ignore"):
            d_user = np.power(user_degrees, -0.5)
            d_item = np.power(item_degrees, -0.5)
        d_user[np.isinf(d_user)] = 0.0
        d_item[np.isinf(d_item)] = 0.0
        norm_R = sp.diags(d_user).dot(R).dot(sp.diags(d_item)).tocoo()
        top = sp.hstack(
            [sp.csr_matrix((self.n_users, self.n_users)), norm_R]
        )
        bottom = sp.hstack(
            [norm_R.T, sp.csr_matrix((self.n_items, self.n_items))]
        )
        norm_adj = sp.vstack([top, bottom]).tocoo()
        matrix = self.interaction_matrix.tocoo()
        rows = torch.as_tensor(matrix.row, device=self.device, dtype=torch.long)
        cols = torch.as_tensor(matrix.col, device=self.device, dtype=torch.long)
        values = torch.as_tensor(matrix.data, device=self.device, dtype=torch.float32)
        degree = torch.zeros(self.n_users, device=self.device).scatter_add_(0, rows, values)
        mean_R = torch.sparse_coo_tensor(
            torch.stack([rows, cols]), values / degree[rows].clamp_min(1e-12),
            (self.n_users, self.n_items)).coalesce()
        # The bipartite CF graph retains the original symmetric normalization.
        return mean_R, self.sparse_mx_to_torch_sparse_tensor(norm_adj).float().to(self.device)

    @staticmethod
    def sparse_mx_to_torch_sparse_tensor(sparse_mx):
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
        )
        values = torch.from_numpy(sparse_mx.data)
        return torch.sparse_coo_tensor(indices, values, sparse_mx.shape).coalesce()

    @staticmethod
    def rank_product_neighbors(semantic, support, k):
        def competition_rank(scores):
            negative = -scores.contiguous()
            ordered = negative.sort(dim=1).values.contiguous()
            return torch.searchsorted(ordered, negative.contiguous(), right=False) + 1
        product = competition_rank(semantic) * competition_rank(support)
        product = product.masked_fill(semantic < 0, semantic.shape[1] ** 2 + 1)
        return (-product).topk(k, dim=1).indices

    @torch.no_grad()
    def get_modality_adj(self, feature, cache_file):
        if not hasattr(self, '_rank_training_statistics'):
            matrix = self.interaction_matrix.tocsr()
            cooccurrence = (matrix.T @ matrix).tocsr()
            squared_norm = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel().astype(np.float32)
            self._rank_training_statistics = cooccurrence, squared_norm
        cooccurrence, squared_norm = self._rank_training_statistics
        x = F.normalize(feature.detach(), dim=1)
        indices, values = [], []
        for start in range(0, len(x), 512):
            semantic = x[start:start + 512] @ x.T
            counts = cooccurrence[start:start + len(semantic)].toarray()
            denominator = np.sqrt(
                squared_norm[start:start + len(semantic), None] * squared_norm[None, :]
            ).clip(min=1e-12)
            support = torch.from_numpy(counts / denominator).to(semantic.device)
            selected = self.rank_product_neighbors(semantic, support, self.knn_k)
            weight = semantic.gather(1, selected).clamp_min(0)
            rows = torch.arange(start, start + len(selected), device=x.device)[:, None].expand_as(selected)
            indices.append(torch.stack([rows.flatten(), selected.flatten()]))
            values.append(weight.flatten())
        edges, weight = torch.cat(indices, dim=1), torch.cat(values)
        degree = torch.zeros(len(x), device=x.device).scatter_add_(0, edges[0], weight)
        inverse = degree.pow(-.5)
        inverse[torch.isinf(inverse)] = 0
        return torch.sparse_coo_tensor(
            edges, weight * inverse[edges[0]] * inverse[edges[1]],
            (len(x), len(x))).coalesce()

    @staticmethod
    def rms_normalize_projected(x):
        """Per-item RMS over hidden dimensions, eps=1e-5, no affine or centering."""
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)

    def forward(self, test=True):
        projected = [self.image_trs(self.image_embedding.weight),
                     self.text_trs(self.text_embedding.weight), self.project_mm_features()]
        projected = [self.rms_normalize_projected(x) for x in projected]
        ego = torch.cat([self.user_embedding.weight, self.item_id_embedding.weight])
        layers = []
        for _ in range(self.n_layers):
            ego = torch.sparse.mm(self.norm_adj, ego)
            layers.append(ego)
        collaborative = torch.stack(layers, dim=1).mean(dim=1)
        views = []
        active_views = []
        for modality, feature, gate, graph in zip(
                MODALITIES, projected, (self.gate_v, self.gate_t, self.gate_mm),
                (self.image_original_adj, self.text_original_adj, self.mm_original_adj)):
            if modality not in self.active_modalities:
                view = torch.zeros_like(collaborative)
            else:
                items = torch.sparse.mm(graph, self.item_id_embedding.weight * gate(feature))
                users = torch.sparse.mm(self.norm_R, items)
                view = torch.cat([users, items])
                active_views.append(view)
            views.append(view)
        if self.ablation == 'wo_fusion':
            side = sum(active_views)
        else:
            weights = F.softmax(
                torch.cat([self.query_common(x) for x in active_views], dim=1),
                dim=-1,
            )
            # Preserve the evaluated RMS model's residual summation order.
            side = sum(
                (1 - w[:, None]) * x
                for w, x in zip(weights.unbind(1), active_views)
            )
        final = collaborative + self.fusion_coeff * side
        self.current_views = views
        users, items = final.split([self.n_users, self.n_items])
        users = torch.cat([torch.ones_like(users[:, :1]), users[:, 1:]], dim=1)
        return (users, items) if test else (users, items, collaborative, *views)

    @staticmethod
    def InfoNCE(view1, view2, temperature):
        view1 = F.normalize(view1, dim=1)
        view2 = F.normalize(view2, dim=1)
        logits = torch.matmul(view1, view2.transpose(0, 1)) / temperature
        labels = torch.arange(logits.size(0), device=logits.device)
        return F.cross_entropy(logits, labels)

    def _pair_alignment(self, pair_index, anchor, target):
        if bool(self.alignment_detach_flags[pair_index].item()):
            anchor = anchor.detach()
        return self.InfoNCE(anchor, target, self.alignment_tau)

    def mm_anchor_alignment_loss(
        self, users, items, collab_embeds, image_embeds, text_embeds, mm_embeds
    ):
        collab_users, collab_items = torch.split(
            collab_embeds, [self.n_users, self.n_items], dim=0
        )
        image_users, image_items = torch.split(
            image_embeds, [self.n_users, self.n_items], dim=0
        )
        text_users, text_items = torch.split(
            text_embeds, [self.n_users, self.n_items], dim=0
        )
        mm_users, mm_items = torch.split(
            mm_embeds, [self.n_users, self.n_items], dim=0
        )
        alignment_users = (
            torch.unique(users) if self.alignment_unique_users else users
        )
        item_targets = (
            collab_items[items],
            image_items[items],
            text_items[items],
        )
        user_targets = (
            collab_users[alignment_users],
            image_users[alignment_users],
            text_users[alignment_users],
        )
        anchor_items = mm_items[items]
        anchor_users = mm_users[alignment_users]
        item_losses = [
            self._pair_alignment(index, anchor_items, target)
            for index, target in enumerate(item_targets)
            if index == 0 or PAIR_NAMES[index] in self.active_modalities
        ]
        user_losses = [
            self._pair_alignment(index, anchor_users, target)
            for index, target in enumerate(user_targets)
            if index == 0 or PAIR_NAMES[index] in self.active_modalities
        ]
        return sum(item_losses) + sum(user_losses)

    def anchorrec_mp_loss(self, views, pos_items):
        """AnchorRec Gram loss with current features, duplicates and diagonal.

        Predictions are unnormalized branch dot products. Targets are raw-feature
        cosine similarities. The Frobenius norm is NOT squared or an MSE.
        As in AnchorRec, raw features share storage with trainable embeddings.
        Recompute targets each batch and detach only the similarity matrices.
        """
        weighted_losses = []
        for modality, view, feature in zip(
                MODALITIES, views, (self.v_feat, self.t_feat, self.mm_feat)):
            if modality not in self.active_modalities:
                continue
            embedding = view[self.n_users:][pos_items]
            target = build_sim(feature[pos_items])
            residual = embedding @ embedding.T - target.detach()
            loss = torch.norm(residual, p=2) / len(pos_items)
            weighted_losses.append(loss)
        return sum(weighted_losses)

    @staticmethod
    def bpr_loss(users, pos_items, neg_items):
        pos_scores = torch.sum(users * pos_items, dim=1)
        neg_scores = torch.sum(users * neg_items, dim=1)
        return -torch.mean(F.logsigmoid(pos_scores - neg_scores))

    def regularization_loss(self):
        loss = 0
        for parameter in self.parameters():
            loss += parameter.norm(2).square()
        return loss

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[:3]
        (
            final_user_embeds,
            final_item_embeds,
            collab_embeds,
            image_embeds,
            text_embeds,
            mm_embeds,
        ) = self.forward(test=False)

        recommendation_loss = self.bpr_loss(
            final_user_embeds[users],
            final_item_embeds[pos_items],
            final_item_embeds[neg_items],
        )
        alignment_items = (
            torch.unique(pos_items) if self.alignment_unique_items else pos_items
        )
        alignment_loss = final_item_embeds.new_zeros(())
        alignment_enabled = self.alignment_loss != 0
        if alignment_enabled:
            alignment_loss = self.mm_anchor_alignment_loss(
                users,
                alignment_items,
                collab_embeds,
                image_embeds,
                text_embeds,
                mm_embeds,
            )
        preserving_loss = final_item_embeds.new_zeros(())
        if self.amp_loss != 0:
            preserving_loss = self.anchorrec_mp_loss(
                (image_embeds, text_embeds, mm_embeds), pos_items
            )
        reg_loss = self.regularization_loss()

        return (
            recommendation_loss
            + self.reg_weight * reg_loss
            + self.alignment_loss * alignment_loss
            + self.amp_loss * preserving_loss
        )

    def full_sort_predict(self, interaction):
        users = interaction[0]
        self.restore_user_e, self.restore_item_e = self.forward(test=True)
        user_embeddings = self.restore_user_e[users]
        return torch.matmul(user_embeddings, self.restore_item_e.transpose(0, 1))



# Support the existing uppercase model selector.
ANCHORREC = AnchorRec
