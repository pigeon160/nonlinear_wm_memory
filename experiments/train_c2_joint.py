"""Train & evaluate the Unified Joint Transformer (Scheme 2) on BMDA oracle supervision.

Architecture (faithful to user-approved Scheme 2):
1. Four token types: [CLS, Cap_0..Cap_{m-1}, OrdIv_0..OrdIv_{N-1}, Lock_0..Lock_{K-1}]
   with unified scale S = max(max(cap), max(w), 1).
2. Structural Attention Bias encoding:
   - OrdIv <-> Cap coverage, Lock <-> Cap zpos coverage
   - OrdIv <-> OrdIv overlap & same-cid
   - Lock <-> OrdIv same-cid & overlap
   - Lock <-> Lock zpos conflict overlap
3. 4-layer StructTransformerLayer backbone -> Lock bilinear matrix A_lock (K x K),
   per-lock priority score, and CLS f_star prediction.
4. Validation decoding with user-specified fallback verification:
   - Greedily lock unbacked chunks in descending lock_score order.
   - Evaluate H_total using StructC1Transformer (c1_distill_warm_struct.pt).
   - Fallback check: if H_total < H_base, pop lowest-scored locked chunks (or revert to H_base)
     until H_total >= H_base is strictly guaranteed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.c2_bmda_oracle import evaluate_c1_with_struct_model
from experiments.train_c1_struct import StructC1Transformer, StructTransformerLayer


def build_joint_tensors(
    m: int,
    cap: list[int],
    ord_ivs: list[tuple[int, int, int, int]],
    lock_items: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build normalized features and structural relation matrices for all 4 token types."""
    n_ord = len(ord_ivs)
    n_lock = len(lock_items)
    max_w_ord = max((x[2] for x in ord_ivs), default=1)
    max_w_lock = max((x["w"] for x in lock_items), default=1)
    scale = float(max(max(cap), max_w_ord, max_w_lock, 1))

    cap_feats = torch.tensor(
        [[t / m, (t + 1) / m, cap[t] / scale] for t in range(m)],
        dtype=torch.float32,
    )

    if n_ord > 0:
        ord_rows = []
        for l, r, w, _gid in ord_ivs:
            min_c = min(cap[l : r + 1])
            ord_rows.append(
                [
                    l / m,
                    (r + 1) / m,
                    (r - l + 1) / m,
                    w / scale,
                    min_c / scale,
                    w / max(min_c, 1),
                ]
            )
        ord_feats = torch.tensor(ord_rows, dtype=torch.float32)
    else:
        ord_feats = torch.zeros((0, 6), dtype=torch.float32)

    lock_rows = []
    for item in lock_items:
        zpos = item["zpos"]
        w = item["w"]
        min_zc = min(cap[t] for t in zpos)
        lock_rows.append(
            [
                zpos[0] / m,
                (zpos[-1] + 1) / m,
                len(zpos) / m,
                item["own_iv_cnt"] / m,
                w / scale,
                min_zc / scale,
                w / max(min_zc, 1),
            ]
        )
    lock_feats = torch.tensor(lock_rows, dtype=torch.float32)

    L = 1 + m + n_ord + n_lock
    # Relation types:
    # 0=none, 1=cls, 2=ord-cap, 3=lock-cap, 4=ord-ord-ov, 5=same-cid,
    # 6=lock-conflict-ov, 7=adj-cap, 8=self
    rel_type = torch.zeros((L, L), dtype=torch.long)
    rel_scalar = torch.zeros((L, L), dtype=torch.float32)

    rel_type[0, 1:] = 1
    rel_type[1:, 0] = 1
    for i in range(L):
        rel_type[i, i] = 8
    for t in range(m - 1):
        rel_type[1 + t, 1 + t + 1] = 7
        rel_type[1 + t + 1, 1 + t] = 7

    ord_off = 1 + m
    lock_off = 1 + m + n_ord

    for i, (l, r, w, _gid) in enumerate(ord_ivs):
        u = ord_off + i
        for t in range(l, r + 1):
            v = 1 + t
            rel_type[u, v] = 2
            rel_type[v, u] = 2
            rat = w / max(cap[t], 1)
            rel_scalar[u, v] = rat
            rel_scalar[v, u] = rat

    for i, item in enumerate(lock_items):
        u = lock_off + i
        w = item["w"]
        for t in item["zpos"]:
            v = 1 + t
            rel_type[u, v] = 3
            rel_type[v, u] = 3
            rat = w / max(cap[t], 1)
            rel_scalar[u, v] = rat
            rel_scalar[v, u] = rat

    for i in range(n_ord):
        li, ri, _wi, gi = ord_ivs[i]
        u = ord_off + i
        for j in range(i + 1, n_ord):
            lj, rj, _wj, gj = ord_ivs[j]
            v = ord_off + j
            if gi == gj:
                rel_type[u, v] = 5
                rel_type[v, u] = 5
            else:
                ov = min(ri, rj) - max(li, lj) + 1
                if ov > 0:
                    rel_type[u, v] = 4
                    rel_type[v, u] = 4
                    rat = ov / min(ri - li + 1, rj - lj + 1)
                    rel_scalar[u, v] = rat
                    rel_scalar[v, u] = rat

    lock_zsets = [set(item["zpos"]) for item in lock_items]
    for i in range(n_lock):
        u = lock_off + i
        ci = lock_items[i]["cid"]
        zi = lock_zsets[i]
        for j in range(n_ord):
            v = ord_off + j
            lj, rj, _wj, gj = ord_ivs[j]
            if ci == gj:
                rel_type[u, v] = 5
                rel_type[v, u] = 5
            else:
                ov = sum(1 for t in range(lj, rj + 1) if t in zi)
                if ov > 0:
                    rel_type[u, v] = 6
                    rel_type[v, u] = 6
                    rat = ov / min(len(zi), rj - lj + 1)
                    rel_scalar[u, v] = rat
                    rel_scalar[v, u] = rat
        for j in range(i + 1, n_lock):
            v = lock_off + j
            zj = lock_zsets[j]
            ov = len(zi & zj)
            if ov > 0:
                rel_type[u, v] = 6
                rel_type[v, u] = 6
                rat = ov / min(len(zi), len(zj))
                rel_scalar[u, v] = rat
                rel_scalar[v, u] = rat

    return cap_feats, ord_feats, lock_feats, rel_type, rel_scalar


def load_c2_dataset(nodes_csv: Path, pairs_csv: Path) -> list[dict[str, Any]]:
    raw_nodes: dict[int, list[dict[str, str]]] = defaultdict(list)
    with nodes_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_nodes[int(row["sample_id"])].append(row)

    raw_pairs: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    with pairs_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_pairs[int(row["sample_id"])].append(
                (int(row["lock_a"]), int(row["lock_b"]), float(row["cooccur_freq"]))
            )

    samples: list[dict[str, Any]] = []
    for sid in sorted(raw_nodes.keys()):
        rows = sorted(raw_nodes[sid], key=lambda r: int(r["lock_idx"]))
        m = int(rows[0]["m"])
        regime = rows[0]["regime"]
        h_base = int(rows[0]["h_base"])
        f_star = float(rows[0]["f_star"])
        cap = json.loads(rows[0]["cap_list"])
        ord_ivs = [tuple(x) for x in json.loads(rows[0]["ord_ivs"])]

        lock_items = []
        freq_list = []
        for r in rows:
            lock_items.append(
                {
                    "cid": int(r["cid"]),
                    "w": int(r["w"]),
                    "zpos": tuple(json.loads(r["zpos"])),
                    "own_iv_cnt": int(r["own_iv_cnt"]),
                }
            )
            freq_list.append(float(r["lock_freq"]))

        n_lock = len(lock_items)
        pair_mat = torch.zeros((n_lock, n_lock), dtype=torch.float32)
        for i in range(n_lock):
            pair_mat[i, i] = freq_list[i]
        for a, b, co in raw_pairs[sid]:
            pair_mat[a, b] = co
            pair_mat[b, a] = co

        cap_feats, ord_feats, lock_feats, rel_type, rel_scalar = build_joint_tensors(
            m, cap, ord_ivs, lock_items
        )
        samples.append(
            {
                "sample_id": sid,
                "regime": regime,
                "m": m,
                "cap": cap,
                "ord_ivs": ord_ivs,
                "lock_items": lock_items,
                "h_base": h_base,
                "f_star": f_star,
                "cap_feats": cap_feats,
                "ord_feats": ord_feats,
                "lock_feats": lock_feats,
                "rel_type": rel_type,
                "rel_scalar": rel_scalar,
                "freq": torch.tensor(freq_list, dtype=torch.float32),
                "pair_mat": pair_mat,
            }
        )
    return samples


class JointStructTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.type_emb = nn.Embedding(4, d_model)  # 0=CLS, 1=Cap, 2=OrdIv, 3=Lock

        self.cap_proj = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.ord_proj = nn.Sequential(nn.Linear(6, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.lock_proj = nn.Sequential(nn.Linear(7, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.rel_emb = nn.Embedding(9, nhead)
        self.rel_scalar_proj = nn.Linear(1, nhead)

        self.layers = nn.ModuleList(
            [StructTransformerLayer(d_model, nhead, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

        self.lock_score_head = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.fstar_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        cap_feats: torch.Tensor,
        ord_feats: torch.Tensor,
        lock_feats: torch.Tensor,
        rel_type: torch.Tensor,
        rel_scalar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = cap_feats.size(0)
        n_ord = ord_feats.size(0)
        n_lock = lock_feats.size(0)
        device = cap_feats.device

        parts = [
            self.cls_token + self.type_emb(torch.zeros((1, 1), dtype=torch.long, device=device)),
            self.cap_proj(cap_feats).unsqueeze(0)
            + self.type_emb(torch.ones((1, m), dtype=torch.long, device=device)),
        ]
        if n_ord > 0:
            parts.append(
                self.ord_proj(ord_feats).unsqueeze(0)
                + self.type_emb(torch.full((1, n_ord), 2, dtype=torch.long, device=device))
            )
        parts.append(
            self.lock_proj(lock_feats).unsqueeze(0)
            + self.type_emb(torch.full((1, n_lock), 3, dtype=torch.long, device=device))
        )

        x = torch.cat(parts, dim=1)
        bias = self.rel_emb(rel_type) + self.rel_scalar_proj(rel_scalar.unsqueeze(-1))
        attn_bias = bias.permute(2, 0, 1).unsqueeze(0)

        for layer in self.layers:
            x = layer(x, attn_bias)
        x = self.final_norm(x)

        h_cls = x[0, 0, :]
        h_lock = x[0, 1 + m + n_ord :, :]  # (K, d)

        q = self.q_proj(h_lock)
        k = self.k_proj(h_lock)
        A = torch.sigmoid((q @ k.transpose(0, 1)) / (self.d_model ** 0.5))

        A_sym = 0.5 * (A + A.transpose(0, 1))
        diag_a = torch.diagonal(A).unsqueeze(-1)
        row_mean = A_sym.mean(dim=-1, keepdim=True)
        h_agg = (A_sym @ h_lock) / max(n_lock, 1)

        score_in = torch.cat([h_lock, h_agg, diag_a, row_mean], dim=-1)
        lock_scores = self.lock_score_head(score_in).squeeze(-1)
        pred_fstar = F.softplus(self.fstar_head(h_cls).squeeze(-1))

        return A, lock_scores, pred_fstar


def compute_c2_loss(
    A: torch.Tensor,
    lock_scores: torch.Tensor,
    pred_fstar: torch.Tensor,
    freq: torch.Tensor,
    pair_mat: torch.Tensor,
    f_star: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    n = A.size(0)
    diag_a = torch.diagonal(A)
    loss_node = F.mse_loss(diag_a, freq)

    A_sym = 0.5 * (A + A.transpose(0, 1))
    off_mask = ~torch.eye(n, dtype=torch.bool, device=A.device)
    if off_mask.any():
        loss_pair = F.mse_loss(A_sym[off_mask], pair_mat[off_mask])
        loss_sym = ((A - A.transpose(0, 1)) ** 2).mean()
    else:
        loss_pair = torch.tensor(0.0, device=A.device)
        loss_sym = torch.tensor(0.0, device=A.device)

    f_t = torch.tensor(float(f_star), dtype=torch.float32, device=A.device)
    loss_fstar = F.smooth_l1_loss(pred_fstar, f_t)

    freq_diff = freq.unsqueeze(1) - freq.unsqueeze(0)
    rank_mask = freq_diff > 1e-3
    if rank_mask.any():
        score_diff = lock_scores.unsqueeze(1) - lock_scores.unsqueeze(0)
        loss_rank = (freq_diff[rank_mask] * F.softplus(-score_diff[rank_mask])).mean()
    else:
        loss_rank = torch.tensor(0.0, device=A.device)

    total = loss_node + loss_pair + 0.2 * loss_sym + 0.05 * loss_fstar + 0.5 * loss_rank
    return total, {
        "total": float(total.item()),
        "node": float(loss_node.item()),
        "pair": float(loss_pair.item()),
        "rank": float(loss_rank.item()),
    }


def decode_joint_with_fallback(
    c1_model: StructC1Transformer,
    sample: dict[str, Any],
    lock_scores: list[float],
) -> tuple[float, int, int, bool]:
    """Decode locked unbacked chunks by descending score, then verify H_total >= H_base.

    Uses user-approved reverse exponential backoff from L (L, L-1, L-3, L-7, ...)
    followed by binary search in [lo_ok, hi_fail - 1] to guarantee H_total >= H_base.
    """
    m = sample["m"]
    cap = sample["cap"]
    ord_ivs = sample["ord_ivs"]
    lock_items = sample["lock_items"]
    h_base = sample["h_base"]

    order = sorted(range(len(lock_items)), key=lambda i: lock_scores[i], reverse=True)
    rem = list(cap)
    acc: list[int] = []
    for idx in order:
        item = lock_items[idx]
        wb = item["w"]
        if all(rem[t] >= wb for t in item["zpos"]):
            for t in item["zpos"]:
                rem[t] -= wb
            acc.append(idx)

    memo: dict[int, tuple[bool, float, int, int]] = {}

    def check(k: int) -> tuple[bool, float, int, int]:
        if k in memo:
            return memo[k]
        if k == 0:
            res = (True, float(h_base), h_base, 0)
            memo[0] = res
            return res
        cur = acc[:k]
        rem_cap = list(cap)
        locked_cids = set()
        h_own = 0
        for idx in cur:
            item = lock_items[idx]
            locked_cids.add(item["cid"])
            for t in item["zpos"]:
                rem_cap[t] -= item["w"]
            h_own += item["own_iv_cnt"]
        rem_ivs = [iv for iv in ord_ivs if iv[3] not in locked_cids]
        h_other = evaluate_c1_with_struct_model(c1_model, m, rem_cap, rem_ivs)
        h_tot = h_own + h_other
        ok = h_tot >= h_base
        res = (ok, float(h_tot + k) if ok else 0.0, h_tot, k)
        memo[k] = res
        return res

    L = len(acc)
    if L == 0:
        return float(h_base), h_base, 0, False

    ok_L, f_L, ht_L, lc_L = check(L)
    if ok_L:
        return f_L, ht_L, lc_L, False

    # Reverse exponential backoff from L
    step = 1
    hi_fail = L
    lo_ok = 0
    best_res = (True, float(h_base), h_base, 0)
    while True:
        cand = max(0, L - step)
        res_c = check(cand)
        if res_c[0]:
            lo_ok = cand
            best_res = res_c
            break
        hi_fail = cand
        step *= 2

    lo, hi = lo_ok, hi_fail - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        res_m = check(mid)
        if res_m[0]:
            lo = mid
            best_res = res_m
        else:
            hi = mid - 1

    return best_res[1], best_res[2], best_res[3], True


@torch.no_grad()
def evaluate_joint(
    joint_model: JointStructTransformer,
    c1_model: StructC1Transformer,
    val_samples: list[dict[str, Any]],
) -> dict[str, float]:
    joint_model.eval()
    ratios: list[float] = []
    gains_got: list[float] = []
    gains_star: list[float] = []
    node_maes: list[float] = []
    pair_maes: list[float] = []
    fallbacks = 0
    t0 = time.perf_counter()

    for s in val_samples:
        A, lock_scores, _ = joint_model(
            s["cap_feats"], s["ord_feats"], s["lock_feats"], s["rel_type"], s["rel_scalar"]
        )
        diag_a = torch.diagonal(A)
        A_sym = 0.5 * (A + A.transpose(0, 1))
        node_maes.append(float((diag_a - s["freq"]).abs().mean().item()))
        n = A.size(0)
        off_mask = ~torch.eye(n, dtype=torch.bool)
        if off_mask.any():
            pair_maes.append(float((A_sym[off_mask] - s["pair_mat"][off_mask]).abs().mean().item()))

        got_f, _ht, _lc, fb = decode_joint_with_fallback(c1_model, s, lock_scores.tolist())
        if fb:
            fallbacks += 1
        ratios.append(got_f / max(s["f_star"], 1.0))
        gains_got.append(got_f - s["h_base"])
        gains_star.append(s["f_star"] - s["h_base"])

    ms_per_sample = (time.perf_counter() - t0) * 1000.0 / max(len(val_samples), 1)
    return {
        "ratio_f": statistics.fmean(ratios),
        "mean_gain_got": statistics.fmean(gains_got),
        "mean_gain_star": statistics.fmean(gains_star),
        "node_mae": statistics.fmean(node_maes),
        "pair_mae": statistics.fmean(pair_maes) if pair_maes else 0.0,
        "fallback_rate": fallbacks / max(len(val_samples), 1),
        "ms_per_sample": ms_per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Unified Joint Transformer (Scheme 2)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--batch-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--c1-ckpt",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_warm_struct.pt",
    )
    parser.add_argument(
        "--nodes-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c2_bmda_nodes.csv",
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c2_bmda_pairs.csv",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c2_joint_model.pt",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    c1_ckpt = torch.load(args.c1_ckpt, map_location="cpu", weights_only=True)
    c1_model = StructC1Transformer(**c1_ckpt["config"])
    c1_model.load_state_dict(c1_ckpt["model_state"])
    c1_model.eval()

    samples = load_c2_dataset(args.nodes_csv, args.pairs_csv)
    random.shuffle(samples)
    split = int(len(samples) * 0.8)
    train_set = samples[:split]
    val_set = samples[split:]
    print(f"Loaded {len(samples)} joint samples -> train={len(train_set)}, val={len(val_set)}")

    model = JointStructTransformer(
        d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_ratio = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_set)
        optimizer.zero_grad()

        loss_acc = defaultdict(float)
        cnt = 0
        for idx, s in enumerate(train_set, start=1):
            A, scores, pred_f = model(
                s["cap_feats"], s["ord_feats"], s["lock_feats"], s["rel_type"], s["rel_scalar"]
            )
            loss, parts = compute_c2_loss(A, scores, pred_f, s["freq"], s["pair_mat"], s["f_star"])
            (loss / args.batch_accum).backward()
            for k, v in parts.items():
                loss_acc[k] += v
            cnt += 1

            if idx % args.batch_accum == 0 or idx == len(train_set):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        val_m = evaluate_joint(model, c1_model, val_set)

        if val_m["ratio_f"] > best_ratio:
            best_ratio = val_m["ratio_f"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "num_layers": args.num_layers,
                    },
                    "val_metrics": val_m,
                },
                args.save_path,
            )

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:2d}/{args.epochs} | loss={loss_acc['total']/cnt:.4f} "
                f"(node={loss_acc['node']/cnt:.4f}, pair={loss_acc['pair']/cnt:.4f}, rank={loss_acc['rank']/cnt:.4f}) | "
                f"val ratio(f*)={val_m['ratio_f']:.4f} | gain={val_m['mean_gain_got']:.2f}/{val_m['mean_gain_star']:.2f} | "
                f"fb={val_m['fallback_rate']:.1%} | node_mae={val_m['node_mae']:.4f} | infer={val_m['ms_per_sample']:.2f}ms"
            )

    print(f"Finished in {time.perf_counter()-t0:.1f}s | Best val ratio(f*)={best_ratio:.4f} -> {args.save_path}")


if __name__ == "__main__":
    main()
