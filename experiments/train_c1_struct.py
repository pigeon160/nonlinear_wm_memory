"""Controlled-experiment C1 Transformer with Structural Attention Bias & full-depth capacity tokens.

Improvements over train_c1_distill.py (keeping dataset, split, seed, and loss weights identical):
1. Structural Attention Bias: injects exact pairwise geometry (interval-covers-segment,
   interval-overlap, same-group, adjacent-segments, and continuous overlap / w-over-C ratio)
   directly into attention logits per head.
2. Full-depth capacity retention: keeps [CLS, Cap_0..Cap_{m-1}, Iv_0..Iv_{N-1}] across all
   Transformer blocks before extracting CLS and interval representations for matrix A & score heads.
3. Direct bottleneck features on interval tokens: adds (min_C / S) and (w / min_C).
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

from experiments.train_c1_distill import compute_loss, decode_greedy_by_score


def build_sample_tensors(
    m_disc: int,
    c_list: list[int],
    intervals: list[tuple[int, int, int, int]],  # (l, r, w, gid)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build normalized cap_feats, iv_feats, rel_type (L, L), and rel_scalar (L, L)."""
    n_iv = len(intervals)
    scale = float(max(max(c_list), max(x[2] for x in intervals), 1))

    cap_feats = torch.tensor(
        [[t / m_disc, (t + 1) / m_disc, c_list[t] / scale] for t in range(m_disc)],
        dtype=torch.float32,
    )

    iv_rows = []
    for l, r, w, _gid in intervals:
        min_c = min(c_list[l : r + 1])
        iv_rows.append(
            [
                l / m_disc,
                (r + 1) / m_disc,
                (r - l + 1) / m_disc,
                w / scale,
                min_c / scale,
                w / max(min_c, 1),
            ]
        )
    iv_feats = torch.tensor(iv_rows, dtype=torch.float32)

    L = 1 + m_disc + n_iv
    # rel_type: 0=none, 1=cls-link, 2=iv-covers-cap, 3=iv-overlap, 4=same-group, 5=adj-cap, 6=self
    rel_type = torch.zeros((L, L), dtype=torch.long)
    rel_scalar = torch.zeros((L, L), dtype=torch.float32)

    # CLS links
    rel_type[0, 1:] = 1
    rel_type[1:, 0] = 1
    for i in range(L):
        rel_type[i, i] = 6

    # Adjacent capacity segments
    for t in range(m_disc - 1):
        rel_type[1 + t, 1 + t + 1] = 5
        rel_type[1 + t + 1, 1 + t] = 5

    # Interval <-> Capacity coverage
    iv_off = 1 + m_disc
    for i, (l, r, w, _gid) in enumerate(intervals):
        u = iv_off + i
        for t in range(l, r + 1):
            v = 1 + t
            rel_type[u, v] = 2
            rel_type[v, u] = 2
            ratio = w / max(c_list[t], 1)
            rel_scalar[u, v] = ratio
            rel_scalar[v, u] = ratio

    # Interval <-> Interval overlap / same-group
    for i in range(n_iv):
        li, ri, _wi, gi = intervals[i]
        u = iv_off + i
        len_i = ri - li + 1
        for j in range(i + 1, n_iv):
            lj, rj, _wj, gj = intervals[j]
            v = iv_off + j
            if gi == gj:
                rel_type[u, v] = 4
                rel_type[v, u] = 4
            else:
                ov = min(ri, rj) - max(li, lj) + 1
                if ov > 0:
                    rel_type[u, v] = 3
                    rel_type[v, u] = 3
                    ov_ratio = ov / min(len_i, rj - lj + 1)
                    rel_scalar[u, v] = ov_ratio
                    rel_scalar[v, u] = ov_ratio

    return cap_feats, iv_feats, rel_type, rel_scalar


def load_struct_dataset(nodes_csv: Path, pairs_csv: Path) -> list[dict[str, Any]]:
    raw_nodes: dict[int, list[dict[str, str]]] = defaultdict(list)
    with nodes_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_nodes[int(row["sample_id"])].append(row)

    raw_pairs: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    with pairs_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_pairs[int(row["sample_id"])].append(
                (int(row["iv_a"]), int(row["iv_b"]), float(row["cooccur_freq"]))
            )

    samples: list[dict[str, Any]] = []
    for sid in sorted(raw_nodes.keys()):
        rows = sorted(raw_nodes[sid], key=lambda r: int(r["iv_idx"]))
        n_iv = len(rows)
        m_disc = int(rows[0]["m_disc"])
        c_list: list[int] = json.loads(rows[0]["c_list"])
        opt_val = int(rows[0]["opt_val"])
        regime = rows[0]["regime"]

        intervals_gid = [
            (int(r["l_disc"]), int(r["r_disc"]), int(r["w"]), int(r["group_id"]))
            for r in rows
        ]
        freq_list = [float(r["select_freq"]) for r in rows]
        cap_feats, iv_feats, rel_type, rel_scalar = build_sample_tensors(
            m_disc, c_list, intervals_gid
        )

        pair_mat = torch.zeros((n_iv, n_iv), dtype=torch.float32)
        for i in range(n_iv):
            pair_mat[i, i] = freq_list[i]
        for a, b, co in raw_pairs[sid]:
            pair_mat[a, b] = co
            pair_mat[b, a] = co

        samples.append(
            {
                "sample_id": sid,
                "regime": regime,
                "m_disc": m_disc,
                "c_list": c_list,
                "intervals": [(l, r, w) for l, r, w, _ in intervals_gid],
                "opt_val": opt_val,
                "cap_feats": cap_feats,
                "iv_feats": iv_feats,
                "rel_type": rel_type,
                "rel_scalar": rel_scalar,
                "freq": torch.tensor(freq_list, dtype=torch.float32),
                "pair_mat": pair_mat,
            }
        )
    return samples


class StructTransformerLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.05) -> None:
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        # x: (1, L, d), attn_bias: (1, nhead, L, L)
        L = x.size(1)
        h = self.norm1(x)
        qkv = self.qkv(h).view(1, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (1, nhead, L, head_dim)
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, dropout_p=self.drop.p if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, L, self.d_model)
        x = x + self.drop(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class StructC1Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.type_emb = nn.Embedding(3, d_model)

        self.cap_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.iv_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.rel_emb = nn.Embedding(7, nhead)
        self.rel_scalar_proj = nn.Linear(1, nhead)

        self.layers = nn.ModuleList(
            [StructTransformerLayer(d_model, nhead, dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)

        self.score_head = nn.Sequential(
            nn.Linear(d_model * 2 + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.opt_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        cap_feats: torch.Tensor,
        iv_feats: torch.Tensor,
        rel_type: torch.Tensor,
        rel_scalar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = cap_feats.size(0)
        n = iv_feats.size(0)
        device = cap_feats.device

        t_cls = self.cls_token + self.type_emb(torch.zeros((1, 1), dtype=torch.long, device=device))
        t_cap = self.cap_proj(cap_feats).unsqueeze(0) + self.type_emb(
            torch.ones((1, m), dtype=torch.long, device=device)
        )
        t_iv = self.iv_proj(iv_feats).unsqueeze(0) + self.type_emb(
            torch.full((1, n), 2, dtype=torch.long, device=device)
        )

        x = torch.cat([t_cls, t_cap, t_iv], dim=1)  # (1, L, d)

        # Structural attention bias: (1, nhead, L, L)
        bias = self.rel_emb(rel_type) + self.rel_scalar_proj(rel_scalar.unsqueeze(-1))
        attn_bias = bias.permute(2, 0, 1).unsqueeze(0)

        for layer in self.layers:
            x = layer(x, attn_bias)
        x = self.final_norm(x)

        h_cls = x[0, 0, :]         # (d,)
        h_iv = x[0, 1 + m :, :]    # (N, d)

        q = self.q_proj(h_iv)
        k = self.k_proj(h_iv)
        A = torch.sigmoid((q @ k.transpose(0, 1)) / (self.d_model ** 0.5))

        A_sym = 0.5 * (A + A.transpose(0, 1))
        diag_a = torch.diagonal(A).unsqueeze(-1)
        row_mean = A_sym.mean(dim=-1, keepdim=True)
        h_agg = (A_sym @ h_iv) / max(n, 1)

        score_in = torch.cat([h_iv, h_agg, diag_a, row_mean], dim=-1)
        scores = self.score_head(score_in).squeeze(-1)
        pred_opt = F.softplus(self.opt_head(h_cls).squeeze(-1))

        return A, scores, pred_opt


@torch.no_grad()
def evaluate_struct(model: StructC1Transformer, val_samples: list[dict[str, Any]]) -> dict[str, float]:
    model.eval()
    ratios_score: list[float] = []
    ratios_diag: list[float] = []
    exact_score = 0
    exact_diag = 0
    node_maes: list[float] = []
    pair_maes: list[float] = []
    t0 = time.perf_counter()

    for s in val_samples:
        A, scores, _ = model(s["cap_feats"], s["iv_feats"], s["rel_type"], s["rel_scalar"])
        diag_a = torch.diagonal(A)
        A_sym = 0.5 * (A + A.transpose(0, 1))

        node_maes.append(float((diag_a - s["freq"]).abs().mean().item()))
        n = A.size(0)
        off_mask = ~torch.eye(n, dtype=torch.bool)
        if off_mask.any():
            pair_maes.append(float((A_sym[off_mask] - s["pair_mat"][off_mask]).abs().mean().item()))

        got_score = decode_greedy_by_score(s["m_disc"], s["c_list"], s["intervals"], scores.tolist())
        got_diag = decode_greedy_by_score(s["m_disc"], s["c_list"], s["intervals"], diag_a.tolist())
        opt_val = s["opt_val"]

        ratios_score.append(got_score / opt_val)
        ratios_diag.append(got_diag / opt_val)
        if got_score == opt_val:
            exact_score += 1
        if got_diag == opt_val:
            exact_diag += 1

    ms_per_sample = (time.perf_counter() - t0) * 1000.0 / max(len(val_samples), 1)
    return {
        "ratio_score": statistics.fmean(ratios_score),
        "exact_score": exact_score / len(val_samples),
        "ratio_diag": statistics.fmean(ratios_diag),
        "exact_diag": exact_diag / len(val_samples),
        "node_mae": statistics.fmean(node_maes),
        "pair_mae": statistics.fmean(pair_maes) if pair_maes else 0.0,
        "ms_per_sample": ms_per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train StructC1Transformer with Attention Bias")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--batch-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--nodes-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_warm_nodes.csv",
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_warm_pairs.csv",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_warm_struct.pt",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = load_struct_dataset(args.nodes_csv, args.pairs_csv)
    random.shuffle(samples)

    split = int(len(samples) * 0.8)
    train_set = samples[:split]
    val_set = samples[split:]
    print(f"Loaded {len(samples)} samples -> train={len(train_set)}, val={len(val_set)}")

    model = StructC1Transformer(
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_exact = -1.0
    best_ratio = -1.0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_set)
        optimizer.zero_grad()

        loss_acc = defaultdict(float)
        step_cnt = 0
        for idx, s in enumerate(train_set, start=1):
            A, scores, pred_opt = model(
                s["cap_feats"], s["iv_feats"], s["rel_type"], s["rel_scalar"]
            )
            loss, parts = compute_loss(A, scores, pred_opt, s["freq"], s["pair_mat"], s["opt_val"])
            (loss / args.batch_accum).backward()
            for k, v in parts.items():
                loss_acc[k] += v
            step_cnt += 1

            if idx % args.batch_accum == 0 or idx == len(train_set):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        val_m = evaluate_struct(model, val_set)

        if (val_m["ratio_score"] > best_ratio) or (
            abs(val_m["ratio_score"] - best_ratio) < 1e-6 and val_m["exact_score"] > best_exact
        ):
            best_ratio = val_m["ratio_score"]
            best_exact = val_m["exact_score"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "num_layers": args.num_layers,
                        "dropout": args.dropout,
                    },
                    "val_metrics": val_m,
                },
                args.save_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:2d}/{args.epochs} | "
                f"loss={loss_acc['total']/step_cnt:.4f} "
                f"(node={loss_acc['node']/step_cnt:.4f}, pair={loss_acc['pair']/step_cnt:.4f}, "
                f"sym={loss_acc['sym']/step_cnt:.4f}, rank={loss_acc['rank']/step_cnt:.4f}) | "
                f"val ratio(score)={val_m['ratio_score']:.4f} "
                f"(exact={val_m['exact_score']:.1%}), "
                f"ratio(diag)={val_m['ratio_diag']:.4f}, "
                f"node_mae={val_m['node_mae']:.4f}, "
                f"infer={val_m['ms_per_sample']:.2f}ms/sample"
            )

    print(
        f"Finished in {time.perf_counter() - t_start:.1f}s | "
        f"Best val ratio(score)={best_ratio:.4f} (exact={best_exact:.1%}) -> {args.save_path}"
    )
    ckpt = torch.load(args.save_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    for name, subset in [
        ("TRAIN", train_set),
        ("VAL", val_set),
        ("VAL-extreme", [s for s in val_set if s["regime"] == "extreme"]),
    ]:
        m = evaluate_struct(model, subset)
        print(
            f"  [{name:11s}] ratio(score)={m['ratio_score']:.4f} (exact={m['exact_score']:.1%}) | "
            f"ratio(diag)={m['ratio_diag']:.4f} (exact={m['exact_diag']:.1%}) | "
            f"node_mae={m['node_mae']:.4f} | pair_mae={m['pair_mae']:.4f} | "
            f"infer={m['ms_per_sample']:.2f}ms"
        )


if __name__ == "__main__":
    main()
