"""Train & evaluate the user-designed Two-Stage Transformer for C1 interval selection distillation.

Architecture (faithful to user specification):
1. Input sequence: [CLS, Cap_0..Cap_{m-1}, Iv_0..Iv_{N-1}] with type embeddings.
   - Unified scale factor S = max(max(C_t), max(w_j), 1) so w_j/S and C_t/S preserve linear constraints.
   - Coordinates normalized by m_disc.
2. Stage 1: Transformer Encoder over the full sequence [CLS, Caps, Intervals].
3. Stage 2: Extract updated CLS (O) and interval tokens [O, Iv_0..Iv_{N-1}], pass through
   Stage-2 Transformer Encoder blocks.
4. Heads:
   - Bilinear matrix A = sigmoid(Q K^T / sqrt(d)) in [0, 1]^{N x N}.
   - diag(A) supervises marginal select_freq.
   - 0.5 * (A + A^T) off-diagonal supervises pairwise cooccur_freq, with symmetry penalty ||A - A^T||^2.
   - Permutation-equivariant reduction from A and H produces per-interval priority score s in R^N.
   - CLS head + sum(diag(A)) supervise opt_val; pairwise ranking loss aligns s with select_freq.
5. Validation decoding:
   - Sort intervals by predicted score s descending, greedily accept if capacity allows (skip otherwise),
     and measure exact optimality ratio (decoded_count / opt_val).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_distill_dataset(
    nodes_csv: Path,
    pairs_csv: Path,
) -> list[dict[str, Any]]:
    """Load node-level and pair-level supervision CSVs into per-sample dicts."""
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

        l_list = [int(r["l_disc"]) for r in rows]
        r_list = [int(r["r_disc"]) for r in rows]
        w_list = [int(r["w"]) for r in rows]
        freq_list = [float(r["select_freq"]) for r in rows]

        scale = float(max(max(c_list), max(w_list), 1))
        cap_feats = torch.tensor(
            [[t / m_disc, (t + 1) / m_disc, c_list[t] / scale] for t in range(m_disc)],
            dtype=torch.float32,
        )
        iv_feats = torch.tensor(
            [
                [
                    l_list[i] / m_disc,
                    (r_list[i] + 1) / m_disc,
                    (r_list[i] - l_list[i] + 1) / m_disc,
                    w_list[i] / scale,
                ]
                for i in range(n_iv)
            ],
            dtype=torch.float32,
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
                "intervals": list(zip(l_list, r_list, w_list)),
                "opt_val": opt_val,
                "cap_feats": cap_feats,
                "iv_feats": iv_feats,
                "freq": torch.tensor(freq_list, dtype=torch.float32),
                "pair_mat": pair_mat,
            }
        )
    return samples


class TwoStageC1Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        stage1_layers: int = 2,
        stage2_layers: int = 2,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.type_emb = nn.Embedding(3, d_model)  # 0=CLS, 1=Cap, 2=Interval

        self.cap_proj = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.iv_proj = nn.Sequential(
            nn.Linear(4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        enc1_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stage1 = nn.TransformerEncoder(enc1_layer, num_layers=stage1_layers)

        enc2_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.stage2 = nn.TransformerEncoder(enc2_layer, num_layers=stage2_layers)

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
        self, cap_feats: torch.Tensor, iv_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward for a single variable-length sample.

        Returns:
            A: (N, N) probability matrix in (0, 1)
            scores: (N,) priority score per interval
            pred_opt: scalar predicted opt_val
        """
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

        # Stage 1: [CLS, Cap_0..Cap_{m-1}, Iv_0..Iv_{N-1}]
        seq1 = torch.cat([t_cls, t_cap, t_iv], dim=1)
        out1 = self.stage1(seq1)

        # Stage 2: Extract updated CLS (O) and interact with interval tokens
        h_cls1 = out1[:, :1, :]
        h_iv1 = out1[:, 1 + m :, :]
        seq2 = torch.cat([h_cls1, h_iv1], dim=1)
        out2 = self.stage2(seq2)

        h_cls2 = out2[0, 0, :]      # (d,)
        h_iv2 = out2[0, 1:, :]      # (N, d)

        # Bilinear N x N matrix A
        q = self.q_proj(h_iv2)      # (N, d)
        k = self.k_proj(h_iv2)      # (N, d)
        logits_a = (q @ k.transpose(0, 1)) / (self.d_model ** 0.5)
        A = torch.sigmoid(logits_a)

        A_sym = 0.5 * (A + A.transpose(0, 1))
        diag_a = torch.diagonal(A).unsqueeze(-1)              # (N, 1)
        row_mean = A_sym.mean(dim=-1, keepdim=True)           # (N, 1)
        h_agg = (A_sym @ h_iv2) / max(n, 1)                   # (N, d)

        score_in = torch.cat([h_iv2, h_agg, diag_a, row_mean], dim=-1)
        scores = self.score_head(score_in).squeeze(-1)        # (N,)
        pred_opt = F.softplus(self.opt_head(h_cls2).squeeze(-1))

        return A, scores, pred_opt


def compute_loss(
    A: torch.Tensor,
    scores: torch.Tensor,
    pred_opt: torch.Tensor,
    freq: torch.Tensor,
    pair_mat: torch.Tensor,
    opt_val: int,
    w_node: float = 1.0,
    w_pair: float = 1.0,
    w_sym: float = 0.2,
    w_opt: float = 0.05,
    w_rank: float = 0.5,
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

    opt_t = torch.tensor(float(opt_val), dtype=torch.float32, device=A.device)
    loss_opt = F.smooth_l1_loss(pred_opt, opt_t) + F.smooth_l1_loss(diag_a.sum(), opt_t)

    # Pairwise ranking loss: if freq_i > freq_j, encourage score_i > score_j
    freq_diff = freq.unsqueeze(1) - freq.unsqueeze(0)
    rank_mask = freq_diff > 1e-3
    if rank_mask.any():
        score_diff = scores.unsqueeze(1) - scores.unsqueeze(0)
        weights = freq_diff[rank_mask]
        loss_rank = (weights * F.softplus(-score_diff[rank_mask])).mean()
    else:
        loss_rank = torch.tensor(0.0, device=A.device)

    total = w_node * loss_node + w_pair * loss_pair + w_sym * loss_sym + w_opt * loss_opt + w_rank * loss_rank
    parts = {
        "total": float(total.item()),
        "node": float(loss_node.item()),
        "pair": float(loss_pair.item()),
        "sym": float(loss_sym.item()),
        "opt": float(loss_opt.item()),
        "rank": float(loss_rank.item()),
    }
    return total, parts


def decode_greedy_by_score(
    m_disc: int,
    c_list: list[int],
    intervals: list[tuple[int, int, int]],
    scores: list[float],
) -> int:
    """Sort intervals by score descending and accept each if capacity allows (skip otherwise)."""
    order = sorted(range(len(intervals)), key=lambda i: scores[i], reverse=True)
    rem = list(c_list)
    selected_cnt = 0
    for idx in order:
        l, r, w = intervals[idx]
        ok = True
        for t in range(l, r + 1):
            if rem[t] < w:
                ok = False
                break
        if ok:
            for t in range(l, r + 1):
                rem[t] -= w
            selected_cnt += 1
    return selected_cnt


@torch.no_grad()
def evaluate(model: TwoStageC1Transformer, val_samples: list[dict[str, Any]]) -> dict[str, float]:
    model.eval()
    ratios_score: list[float] = []
    ratios_diag: list[float] = []
    exact_score = 0
    exact_diag = 0
    node_maes: list[float] = []
    pair_maes: list[float] = []
    t0 = time.perf_counter()

    for s in val_samples:
        A, scores, _pred_opt = model(s["cap_feats"], s["iv_feats"])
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
    parser = argparse.ArgumentParser(description="Train Two-Stage Transformer for C1 distillation")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--stage1-layers", type=int, default=2)
    parser.add_argument("--stage2-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--w-node", type=float, default=1.0)
    parser.add_argument("--w-pair", type=float, default=1.0)
    parser.add_argument("--w-sym", type=float, default=0.2)
    parser.add_argument("--w-opt", type=float, default=0.05)
    parser.add_argument("--w-rank", type=float, default=0.5)
    parser.add_argument("--batch-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--nodes-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_optima_nodes.csv",
    )
    parser.add_argument(
        "--pairs-csv",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_optima_pairs.csv",
    )
    parser.add_argument(
        "--save-path",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_model.pt",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = load_distill_dataset(args.nodes_csv, args.pairs_csv)
    random.shuffle(samples)

    split = int(len(samples) * 0.8)
    train_set = samples[:split]
    val_set = samples[split:]
    print(f"Loaded {len(samples)} samples -> train={len(train_set)}, val={len(val_set)}")

    model = TwoStageC1Transformer(
        d_model=args.d_model,
        nhead=args.nhead,
        stage1_layers=args.stage1_layers,
        stage2_layers=args.stage2_layers,
        dropout=args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_ratio = -1.0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_set)
        optimizer.zero_grad()

        loss_acc = defaultdict(float)
        step_cnt = 0
        for idx, s in enumerate(train_set, start=1):
            A, scores, pred_opt = model(s["cap_feats"], s["iv_feats"])
            loss, parts = compute_loss(
                A, scores, pred_opt, s["freq"], s["pair_mat"], s["opt_val"],
                w_node=args.w_node, w_pair=args.w_pair, w_sym=args.w_sym,
                w_opt=args.w_opt, w_rank=args.w_rank,
            )
            (loss / args.batch_accum).backward()
            for k, v in parts.items():
                loss_acc[k] += v
            step_cnt += 1

            if idx % args.batch_accum == 0 or idx == len(train_set):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        scheduler.step()
        val_metrics = evaluate(model, val_set)

        if val_metrics["ratio_score"] > best_ratio:
            best_ratio = val_metrics["ratio_score"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "d_model": args.d_model,
                        "nhead": args.nhead,
                        "stage1_layers": args.stage1_layers,
                        "stage2_layers": args.stage2_layers,
                    },
                    "val_metrics": val_metrics,
                },
                args.save_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:2d}/{args.epochs} | "
                f"loss={loss_acc['total']/step_cnt:.4f} "
                f"(node={loss_acc['node']/step_cnt:.4f}, pair={loss_acc['pair']/step_cnt:.4f}, "
                f"sym={loss_acc['sym']/step_cnt:.4f}, rank={loss_acc['rank']/step_cnt:.4f}) | "
                f"val ratio(score)={val_metrics['ratio_score']:.4f} "
                f"(exact={val_metrics['exact_score']:.1%}), "
                f"ratio(diag)={val_metrics['ratio_diag']:.4f}, "
                f"node_mae={val_metrics['node_mae']:.4f}, "
                f"infer={val_metrics['ms_per_sample']:.2f}ms/sample"
            )

    print(f"Finished in {time.perf_counter() - t_start:.1f}s | Best val ratio(score)={best_ratio:.4f} -> {args.save_path}")
    ckpt = torch.load(args.save_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    for name, subset in [
        ("TRAIN", train_set),
        ("VAL", val_set),
        ("VAL-extreme", [s for s in val_set if s["regime"] == "extreme"]),
    ]:
        m = evaluate(model, subset)
        print(
            f"  [{name:11s}] ratio(score)={m['ratio_score']:.4f} (exact={m['exact_score']:.1%}) | "
            f"ratio(diag)={m['ratio_diag']:.4f} (exact={m['exact_diag']:.1%}) | "
            f"node_mae={m['node_mae']:.4f} | pair_mae={m['pair_mae']:.4f} | "
            f"infer={m['ms_per_sample']:.2f}ms"
        )


if __name__ == "__main__":
    main()
