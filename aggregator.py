"""Relation-aware hierarchical attention and swap aggregation for TIHA-GNN."""

import torch
from torch import nn
from torch.nn import functional as F


class Aggregator(nn.Module):
    def __init__(self, dim: int, num_relations: int, method: str = "sum"):
        super().__init__()
        if method not in {"sum", "concat", "pool"}:
            raise ValueError(f"Unknown aggregator: {method}")
        self.dim = dim
        self.num_relations = num_relations
        self.method = method
        # Eq. (15) specifies two MLPs, one for each attention level.
        self.relation_scorer = nn.Sequential(
            nn.Linear(8 * dim, dim), nn.ReLU(), nn.Linear(dim, 1)
        )
        self.entity_scorer = nn.Sequential(
            nn.Linear(8 * dim, dim), nn.ReLU(), nn.Linear(dim, 1)
        )
        self.projection = nn.Linear(2 * dim if method == "concat" else dim, dim)

    def forward(self, self_vectors, neighbor_vectors, neighbor_relations,
                user_embeddings, neighbor_relation_ids):
        """Inputs have shapes [B,M,D], [B,M,N,D], [B,M,N,D], [B,D], [B,M,N]."""
        b, m, n, d = neighbor_vectors.shape
        u = F.normalize(user_embeddings, dim=-1)[:, None, None, :].expand(b, m, n, d)
        e = F.normalize(neighbor_vectors, dim=-1)
        r = F.normalize(neighbor_relations, dim=-1)
        features = torch.cat((u, r, e, u * e, u * r, r * e,
                              (u - e).abs(), (u - r).abs()), dim=-1)
        ent_scores = self.entity_scorer(features).squeeze(-1)

        # Eq. (16) requires one xi_{u,r} per distinct relation. Eq. (15)
        # supplies triple features but does not define a reduction when the
        # same relation occurs with multiple entities. Mean triple features
        # are the declared, reproducible choice for that missing step; the
        # relation MLP is then applied once per relation type.
        relation_index = neighbor_relation_ids[..., None].expand(b, m, n, 8 * d)
        relation_features = features.new_zeros((b, m, self.num_relations, 8 * d))
        relation_features.scatter_add_(2, relation_index, features)
        relation_count = features.new_zeros((b, m, self.num_relations))
        relation_count.scatter_add_(2, neighbor_relation_ids,
                                    torch.ones_like(ent_scores))
        relation_features = relation_features / relation_count.clamp_min(1)[..., None]
        relation_scores = self.relation_scorer(relation_features).squeeze(-1)
        relation_scores = relation_scores.masked_fill(
            relation_count == 0, torch.finfo(relation_scores.dtype).min
        )
        relation_weight = F.softmax(relation_scores, dim=-1).gather(
            -1, neighbor_relation_ids
        )

        # Stable softmax across entities that share the same relation type.
        group_max = ent_scores.new_full((b, m, self.num_relations),
                                         torch.finfo(ent_scores.dtype).min)
        group_max.scatter_reduce_(-1, neighbor_relation_ids, ent_scores,
                                  reduce="amax", include_self=True)
        centered = ent_scores - group_max.gather(-1, neighbor_relation_ids)
        exp_scores = centered.exp()
        group_sum = ent_scores.new_zeros((b, m, self.num_relations))
        group_sum.scatter_add_(-1, neighbor_relation_ids, exp_scores)
        entity_weight = exp_scores / group_sum.gather(-1, neighbor_relation_ids)

        mixed = (relation_weight[..., None] * e +
                 entity_weight[..., None] * r).sum(dim=-2)
        if self.method == "concat":
            combined = torch.cat((self_vectors, mixed), dim=-1)
        elif self.method == "sum":
            combined = self_vectors + mixed
        else:
            combined = torch.maximum(self_vectors, mixed)
        return self.projection(combined)
