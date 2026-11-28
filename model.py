"""Paper-aligned TIHA-GNN: relation groups, swap attention, multi-hop propagation."""

import random

import torch
from torch import nn

from aggregator import Aggregator


class TIHA_GNN(nn.Module):
    """Model class used by the training entry point."""

    def __init__(self, num_user, num_ent, num_rel, kg, args, device, UAndI):
        super().__init__()
        self.num_user = num_user
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.dim = args.dim
        self.n_neighbor = args.neighbor_sample_size
        self.n_iter = args.n_iter
        self.aggregator = Aggregator(args.dim, num_rel, args.aggregator)
        self.usr = nn.Embedding(num_user, args.dim)
        self.ent = nn.Embedding(num_ent, args.dim)
        self.rel = nn.Embedding(num_rel, args.dim)
        # Eq. (49) uses a scalar triadic discrimination function g_MLP.
        self.contrastive_scorer = nn.Sequential(
            nn.Linear(8 * args.dim, args.dim), nn.ReLU(),
            nn.Linear(args.dim, 1),
        )
        self.conv = nn.Conv2d(self.n_neighbor, 1, kernel_size=3, stride=1, padding=1)

        adjacency_entities = torch.arange(num_ent)[:, None].repeat(1, self.n_neighbor)
        adjacency_relations = torch.zeros((num_ent, self.n_neighbor), dtype=torch.long)
        for entity, links in kg.items():
            selected = (random.sample(links, self.n_neighbor)
                        if len(links) >= self.n_neighbor else
                        random.choices(links, k=self.n_neighbor))
            adjacency_relations[entity] = torch.tensor([r for r, _ in selected])
            adjacency_entities[entity] = torch.tensor([e for _, e in selected])
        self.register_buffer("adj_ent_gpu", adjacency_entities)
        self.register_buffer("adj_rel_gpu", adjacency_relations)
        history = torch.zeros((num_user, self.n_neighbor), dtype=torch.long)
        history_present = torch.zeros(num_user, dtype=torch.bool)
        for user, items in UAndI.items():
            history[int(user)] = torch.as_tensor(items, dtype=torch.long)
            history_present[int(user)] = True
        self.register_buffer("user_history_gpu", history)
        self.register_buffer("history_present", history_present)

        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.xavier_uniform_(module.weight)
            elif isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def user_vectors(self, users):
        preferences = self.ent(self.user_history_gpu[users])
        # Section 4.2 pads users without training history with zero vectors.
        preferences = preferences * self.history_present[users, None, None]
        fused = self.usr(users[:, None]) * preferences
        return self.conv(fused.unsqueeze(-1)).squeeze(1).squeeze(-1)

    def item_vectors(self, users, items, user_vectors=None):
        if user_vectors is None:
            user_vectors = self.user_vectors(users)
        nodes = [items[:, None]]
        relations = []
        for _ in range(self.n_iter):
            parent = nodes[-1]
            relations.append(self.adj_rel_gpu[parent])
            nodes.append(self.adj_ent_gpu[parent].reshape(len(items), -1))

        values = self.ent(nodes[-1])
        for hop in range(self.n_iter - 1, -1, -1):
            b, parents = nodes[hop].shape
            neighbors = values.reshape(b, parents, self.n_neighbor, self.dim)
            rel_ids = relations[hop]
            rel_vectors = self.rel(rel_ids)
            values = self.aggregator(self.ent(nodes[hop]), neighbors,
                                     rel_vectors, user_vectors, rel_ids)
        return values[:, 0, :]

    def forward(self, users, items):
        users, items = users.reshape(-1), items.reshape(-1)
        user_vectors = self.user_vectors(users)
        item_vectors = self.item_vectors(users, items, user_vectors)
        return torch.sigmoid((user_vectors * item_vectors).sum(dim=-1))

    def forward_with_embeddings(self, users, items):
        users, items = users.reshape(-1), items.reshape(-1)
        user_vectors = self.user_vectors(users)
        item_vectors = self.item_vectors(users, items, user_vectors)
        scores = torch.sigmoid((user_vectors * item_vectors).sum(dim=-1))
        return scores, user_vectors, item_vectors
