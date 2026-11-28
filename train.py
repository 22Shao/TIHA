"""TIHA-GNN experiment following the specified manuscript equations.

The manuscript specifies BCE + alpha * InfoNCE + lambda * ||theta||^2, but
does not give alpha, temperature, contrastive-negative count, or the complete
form of its scalar triadic discriminator. These choices are explicit CLI
parameters below and must be reported as implementation assumptions.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from data_loader import DataLoader
from model import TIHA_GNN


CONFIGS = {
    "music": dict(dim=32, aggregator="sum", neighbor_sample_size=8, n_iter=2,
                  batch_size=32, l2_weight=1e-3, lr=1e-4),
    "movie20": dict(dim=16, aggregator="sum", neighbor_sample_size=8, n_iter=1,
                    batch_size=4096, l2_weight=1e-4, lr=1e-4),
    "restaurant": dict(dim=16, aggregator="sum", neighbor_sample_size=32, n_iter=1,
                       batch_size=4096, l2_weight=1e-6, lr=1e-4),
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_kg_fast(df_kg):
    kg = {}
    for head, relation, tail in df_kg.itertuples(index=False, name=None):
        kg.setdefault(head, []).append((relation, tail))
        kg.setdefault(tail, []).append((relation, head))
    return kg


@torch.inference_mode()
def predict(model, users, items, batch_size=4096):
    model.eval()
    pieces = []
    for i in range(0, len(users), batch_size):
        pieces.append(model(users[i:i+batch_size], items[i:i+batch_size]).view(-1))
    return torch.cat(pieces).cpu().numpy()


def evaluate_split(model, split, device):
    arr = split[["userID", "itemID", "label"]].to_numpy()
    users = torch.as_tensor(arr[:, 0].astype(np.int64), device=device)
    items = torch.as_tensor(arr[:, 1].astype(np.int64), device=device)
    labels = arr[:, 2].astype(np.int64)
    scores = predict(model, users, items)
    return dict(auc=float(roc_auc_score(labels, scores)),
                f1=float(f1_score(labels, scores >= 0.5, zero_division=0)),
                rows=len(labels))


def evaluate_hit_at_k(model, full_data, test, device, seed, candidate_count=50,
                      user_count=1000):
    """Paper protocol: one held-out positive and 49 unobserved items per user."""
    positives = test.loc[test.label == 1, ["userID", "itemID"]]
    eligible = positives.userID.unique()
    if len(eligible) < user_count:
        raise ValueError(f"Hit@K requires {user_count} test users with positives; "
                         f"found {len(eligible)}")
    rng = np.random.default_rng(seed)
    selected_users = rng.choice(eligible, size=user_count, replace=False)
    item_pool = np.sort(full_data.itemID.unique().astype(np.int64))
    known = full_data.loc[full_data.label == 1].groupby("userID").itemID.apply(set)
    test_by_user = positives.groupby("userID").itemID.apply(np.asarray)
    candidate_users = np.repeat(selected_users, candidate_count)
    candidate_items = np.empty(user_count * candidate_count, dtype=np.int64)
    for index, user in enumerate(selected_users):
        positive = rng.choice(test_by_user[user])
        unknown = item_pool[~np.isin(item_pool, list(known[user]))]
        if len(unknown) < candidate_count - 1:
            raise ValueError(f"User {user} has too few unobserved candidate items")
        start = index * candidate_count
        candidate_items[start] = positive
        candidate_items[start+1:start+candidate_count] = rng.choice(
            unknown, size=candidate_count-1, replace=False)
    users = torch.as_tensor(candidate_users, device=device)
    items = torch.as_tensor(candidate_items, device=device)
    scores = predict(model, users, items).reshape(user_count, candidate_count)
    ranks = (scores[:, 1:] > scores[:, :1]).sum(axis=1) + 1
    return {f"hit@{k}": round(float(np.mean(ranks <= k)), 4) for k in (1, 5, 10)}


def sample_unobserved(users, positive_items, item_ids, known_pairs, num_entities,
                      negatives):
    """Uniformly sample items without using validation or test labels."""
    sampled = item_ids[torch.randint(len(item_ids),
                                    (len(users), negatives), device=users.device)]
    keys = users[:, None] * num_entities + sampled
    # Training positives only. The held-out labels are never consulted here.
    for _ in range(30):
        positions = torch.searchsorted(known_pairs, keys.reshape(-1))
        matches = (positions < len(known_pairs)) & (
            known_pairs[positions.clamp(max=len(known_pairs)-1)] == keys.reshape(-1))
        bad = matches.reshape_as(sampled) | (sampled == positive_items[:, None])
        if not bool(bad.any()):
            return sampled
        sampled[bad] = item_ids[torch.randint(len(item_ids), (int(bad.sum()),),
                                              device=users.device)]
        keys = users[:, None] * num_entities + sampled
    raise RuntimeError("Could not sample unobserved items in 30 attempts")


def triadic_discriminator(model, users, items):
    """One scalar per candidate from the independent triadic discriminator.

    Eq. (49) calls for a scalar g_MLP of triadic features. The manuscript does
    not define which relation/entity to use for an item with multiple sampled
    neighbors. We average scalar logits across those neighbors.
    """
    u = model.user_vectors(users)
    entities = model.ent(model.adj_ent_gpu[items])
    relations = model.rel(model.adj_rel_gpu[items])
    u = F.normalize(u, dim=-1)[:, None, :].expand_as(entities)
    e = F.normalize(entities, dim=-1)
    r = F.normalize(relations, dim=-1)
    features = torch.cat((u, r, e, u*e, u*r, e*r,
                          (u-e).abs(), (u-r).abs()), dim=-1)
    return model.contrastive_scorer(features).squeeze(-1).mean(dim=-1)


def contrastive_loss(model, users, positive_items, item_ids, known_pairs,
                     num_entities, negatives, temperature):
    negative_items = sample_unobserved(users, positive_items, item_ids,
                                       known_pairs, num_entities, negatives)
    candidates = torch.cat((positive_items[:, None], negative_items), dim=1)
    scores = triadic_discriminator(
        model, users[:, None].expand_as(candidates).reshape(-1), candidates.reshape(-1))
    scores = scores.reshape(len(users), negatives + 1) / temperature
    return F.cross_entropy(scores, torch.zeros(len(users), device=users.device,
                                               dtype=torch.long))


def main(dataset, dim, seed, epochs, output_dir, lr_override=None,
         alpha=0.1, temperature=0.2, negatives=4, l2_override=None,
         validation_only=False, patience=None, min_delta=0.0,
         device_name="cuda"):
    started = time.perf_counter()
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA runtime required")
    config = dict(CONFIGS[dataset], seed=seed)
    if dim is not None:
        config["dim"] = dim
    if lr_override is not None:
        config["lr"] = lr_override
    if l2_override is not None:
        config["l2_weight"] = l2_override
    args = argparse.Namespace(dataset=dataset, n_epochs=epochs, **config)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device(device_name)
    loader = DataLoader(dataset)
    kg_started = time.perf_counter()
    kg = build_kg_fast(loader.df_kg)
    kg_seconds = time.perf_counter() - kg_started
    df = loader.load_dataset()
    train, middle = train_test_split(df, train_size=0.6, test_size=0.4,
                                     random_state=2023)
    test, valid = train_test_split(middle, test_size=0.5, random_state=2023)
    history = {}
    for user, item, label in train[["userID", "itemID", "label"]].itertuples(index=False, name=None):
        if label == 1:
            history.setdefault(user, []).append(item)
    for user, items in history.items():
        n = args.neighbor_sample_size
        if len(items) < n:
            items.extend(random.choices(items, k=n-len(items)))
        elif len(items) > n:
            history[user] = random.sample(items, n)
    num_user, num_entity, num_relation = loader.get_num()
    model = TIHA_GNN(num_user, num_entity, num_relation, kg, args,
                      device, history).to(device)
    a = train[["userID", "itemID", "label"]].to_numpy()
    train_users = torch.as_tensor(a[:, 0].astype(np.int64), device=device)
    train_items = torch.as_tensor(a[:, 1].astype(np.int64), device=device)
    train_labels = torch.as_tensor(a[:, 2].astype(np.float32), device=device)
    sync()
    setup_seconds = time.perf_counter() - started
    # Adam's coupled L2 term uses gradient 2*lambda*theta for lambda*||theta||^2.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=2 * args.l2_weight)
    criterion = torch.nn.BCELoss()
    output_dir.mkdir(parents=True, exist_ok=True)
    items_available = torch.as_tensor(np.sort(df.itemID.unique().astype(np.int64)),
                                      device=device)
    positive_rows = train.loc[train.label == 1, ["userID", "itemID"]].to_numpy(np.int64)
    known_pairs = torch.as_tensor(np.unique(positive_rows[:, 0] * num_entity +
                                           positive_rows[:, 1]), device=device)
    protocol = dict(model="TIHA-GNN manuscript-specified components",
                    dataset=dataset, dim=args.dim, seed=seed, split_seed=2023,
                    split_rows=dict(train=len(train), valid=len(valid), test=len(test)),
                    epochs=epochs, hyperparameters=config, kg_seconds=kg_seconds,
                    early_stopping=dict(patience=patience, min_delta=min_delta,
                                        metric="validation AUC"),
                    setup_seconds=setup_seconds,
                    attention="unique relation softmax and within-relation entity softmax",
                    relation_score_reduction="mean triple features per sampled relation; manuscript unspecified",
                    propagation_hops=args.n_iter,
                    sum_aggregation="linear projection of self plus swap-aggregated neighbors",
                    metric="whole validation/test split AUC and F1 at threshold 0.5; paper Hit@1/5/10 protocol",
                    best_epoch="maximum validation AUC; test once after selection when enabled",
                    validation_only=validation_only,
                    loss="mean BCE + alpha * batch mean InfoNCE + lambda * ||theta||^2",
                    contrastive=dict(alpha=alpha, temperature=temperature,
                                     negative_items_per_positive=negatives,
                                     positive_source="training rows with label=1",
                                     negative_pool="observed item catalog, excluding training positives",
                                     discriminator="independent scalar triadic MLP; mean across sampled KG neighbors",
                                     note="alpha, temperature, negative count and scalar mapping are not specified by paper"),
                    l2_implementation="Adam coupled weight_decay=2*lambda",
                    timing=f"{device_name}; train, validation, test separate; setup excluded")
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print("PROTOCOL", json.dumps(protocol), flush=True)
    rows = []
    best_auc = float("-inf")
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        sync(); t0 = time.perf_counter()
        order = torch.randperm(len(train_users), device=device)
        bce_sum = torch.zeros((), device=device)
        cl_sum = torch.zeros((), device=device)
        cl_batches = 0
        chunks = order.split(args.batch_size)
        for chunk in chunks:
            optimizer.zero_grad(set_to_none=True)
            pred = model(train_users[chunk], train_items[chunk]).view(-1)
            bce = criterion(pred, train_labels[chunk])
            positives = chunk[train_labels[chunk] == 1]
            if alpha > 0 and len(positives):
                cl = contrastive_loss(model, train_users[positives],
                                      train_items[positives], items_available,
                                      known_pairs, num_entity, negatives, temperature)
                loss = bce + alpha * cl
                cl_sum += cl.detach()
                cl_batches += 1
            else:
                loss = bce
            bce_sum += bce.detach()
            loss.backward()
            optimizer.step()
        sync(); t1 = time.perf_counter()
        val = evaluate_split(model, valid, device)
        sync(); t2 = time.perf_counter()
        if val["auc"] > best_auc + min_delta:
            best_auc = val["auc"]
            stale_epochs = 0
            if not validation_only:
                torch.save(model.state_dict(), output_dir / "best.pt")
            best_epoch = epoch
            best_f1 = val["f1"]
        else:
            stale_epochs += 1
        row = dict(dataset=dataset, dim=args.dim, seed=seed, epoch=epoch,
                   train_seconds=round(t1-t0, 4), validation_seconds=round(t2-t1, 4),
                   total_epoch_seconds=round(t2-t0, 4),
                   bce_batch_mean=float(bce_sum)/len(chunks),
                   contrastive_batch_mean=float(cl_sum)/max(cl_batches, 1),
                   val_auc=val["auc"], val_f1=val["f1"])
        rows.append(row)
        pd.DataFrame(rows).to_csv(output_dir / "epochs.csv", index=False,
                                  float_format="%.6f")
        print("TIHA_DIM_EPOCH", json.dumps(row), flush=True)
        if patience is not None and stale_epochs >= patience:
            print("TIHA_EARLY_STOP", json.dumps(dict(epoch=epoch,
                  best_epoch=best_epoch, best_val_auc=best_auc,
                  patience=patience, min_delta=min_delta)), flush=True)
            break
    if validation_only:
        tst = None
        test_seconds = None
    else:
        model.load_state_dict(torch.load(output_dir / "best.pt", map_location=device,
                                         weights_only=True))
        sync(); t3 = time.perf_counter()
        tst = evaluate_split(model, test, device)
        tst.update(evaluate_hit_at_k(model, df, test, device, seed))
        sync(); t4 = time.perf_counter()
        test_seconds = round(t4-t3, 4)
    best = dict(dataset=dataset, dim=args.dim, seed=seed, best_epoch=best_epoch,
                epochs_run=len(rows), stop_reason=("early_stopping" if len(rows) < epochs else "safety_cap"),
                val_auc=best_auc, val_f1=best_f1,
                test_auc=None if tst is None else tst["auc"],
                test_f1=None if tst is None else tst["f1"],
                hit_at_1=None if tst is None else tst["hit@1"],
                hit_at_5=None if tst is None else tst["hit@5"],
                hit_at_10=None if tst is None else tst["hit@10"],
                test_seconds=test_seconds,
                train_seconds=sum(r["train_seconds"] for r in rows),
                mean_train_epoch_seconds=float(np.mean([r["train_seconds"] for r in rows])))
    (output_dir / "best.json").write_text(json.dumps(best, indent=2))
    print("TIHA_DIM_BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=CONFIGS)
    parser.add_argument("--dim", type=int, choices=(16, 32, 64, 128, 256),
                        help="Override Table 1 embedding dimension for an ablation")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--l2", type=float)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = parser.parse_args()
    if (a.alpha < 0 or a.temperature <= 0 or a.negatives < 1 or
        (a.l2 is not None and a.l2 < 0) or
        (a.patience is not None and a.patience < 1) or a.min_delta < 0):
        parser.error("require alpha >= 0, temperature > 0, negatives >= 1, l2 >= 0, patience >= 1, min_delta >= 0")
    main(a.dataset, a.dim, a.seed, a.epochs, a.out, a.lr,
         a.alpha, a.temperature, a.negatives, a.l2, a.validation_only,
         a.patience, a.min_delta, a.device)
