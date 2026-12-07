"""Offline BMDA (Chow-Liu Tree EDA) oracle for joint unbacked-chunk locking + C1 scheduling.

Implements the user-specified BMDA pipeline:
1. Unbiased Stochastic Repair (remove-only, random priority order) for infeasible samples.
2. Hard-threshold + continuous penalty ramp objective f(x) evaluated with StructC1Transformer.
   Forces x = 0 (score H_base) into the history at round 0 as guaranteed baseline.
3. Multi-seed damped BMDA (Chow-Liu maximum mutual information tree) search feeding into
   a global deduplicated pool of qualified solutions (H_total >= H_base).
4. Near-optimal band selection + Softmax weighting to export:
   - Marginal locking frequency p_i per unbacked chunk
   - Pairwise joint locking frequency p_{ij}
   - Best total objective f*

Includes a brute-force verification mode on small n_lock <= 8 instances.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import csv
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.c1_scanline_oracle import extract_train_distributions
from experiments.train_c1_distill import decode_greedy_by_score
from experiments.train_c1_struct import StructC1Transformer, build_sample_tensors


def evaluate_c1_with_struct_model(
    model: StructC1Transformer,
    m_orig: int,
    cap: list[int],
    intervals: list[tuple[int, int, int, int]],  # (l, r, w, gid)
) -> int:
    """Run StructC1Transformer + greedy decoder on remaining capacity and ordinary intervals."""
    feas = [(l, r, w, gid) for (l, r, w, gid) in intervals if w <= min(cap[l : r + 1])]
    if not feas:
        return 0

    pts = sorted({x for l, r, _w, _g in feas for x in (l, r + 1)})
    p2i = {x: idx for idx, x in enumerate(pts)}
    m_disc = len(pts) - 1
    c_list = [min(cap[pts[t] : pts[t + 1]]) for t in range(m_disc)]
    d_ivs = [(p2i[l], p2i[r + 1] - 1, w, gid) for (l, r, w, gid) in feas]

    cap_feats, iv_feats, rel_type, rel_scalar = build_sample_tensors(m_disc, c_list, d_ivs)
    with torch.no_grad():
        _, scores, _ = model(cap_feats, iv_feats, rel_type, rel_scalar)

    return decode_greedy_by_score(
        m_disc,
        c_list,
        [(ld, rd, wb) for ld, rd, wb, _ in d_ivs],
        scores.tolist(),
    )


def stochastic_repair(
    rng: random.Random,
    raw_vec: list[int],
    cap: list[int],
    lock_items: list[dict[str, Any]],
    marg_p: list[float] | None = None,
    bias_eps: float = 0.0,
) -> tuple[int, ...]:
    """Unbiased remove-only repair: shuffle chosen indices and keep greedily if capacity fits."""
    chosen = [i for i, v in enumerate(raw_vec) if v == 1]
    if not chosen:
        return tuple(0 for _ in lock_items)

    # Check if already feasible
    used = [0] * len(cap)
    ok_all = True
    for i in chosen:
        wb = lock_items[i]["w"]
        for t in lock_items[i]["zpos"]:
            used[t] += wb
            if used[t] > cap[t]:
                ok_all = False
                break
        if not ok_all:
            break
    if ok_all:
        return tuple(raw_vec)

    if marg_p is not None and bias_eps > 0.0:
        chosen.sort(key=lambda i: marg_p[i] + rng.uniform(0.0, bias_eps), reverse=True)
    else:
        rng.shuffle(chosen)

    rem = list(cap)
    out = [0] * len(lock_items)
    for i in chosen:
        wb = lock_items[i]["w"]
        zpos = lock_items[i]["zpos"]
        if all(rem[t] >= wb for t in zpos):
            for t in zpos:
                rem[t] -= wb
            out[i] = 1
    return tuple(out)


def build_chow_liu_tree(
    n: int, marg_p: list[float], pair_p: list[list[float]]
) -> tuple[int, list[tuple[int, int]]]:
    """Build maximum mutual information spanning tree (Chow-Liu Tree) via Kruskal."""
    if n <= 1:
        return 0, []

    edges: list[tuple[float, int, int]] = []
    eps = 1e-6
    for i in range(n):
        pi1 = min(max(marg_p[i], eps), 1.0 - eps)
        pi0 = 1.0 - pi1
        for j in range(i + 1, n):
            pj1 = min(max(marg_p[j], eps), 1.0 - eps)
            pj0 = 1.0 - pj1

            p11 = min(max(pair_p[i][j], eps * 0.1), min(pi1, pj1) - eps * 0.1)
            p10 = max(pi1 - p11, eps * 0.1)
            p01 = max(pj1 - p11, eps * 0.1)
            p00 = max(1.0 - p11 - p10 - p01, eps * 0.1)
            norm = p11 + p10 + p01 + p00
            p11 /= norm
            p10 /= norm
            p01 /= norm
            p00 /= norm

            mi = 0.0
            for pxy, px, py in (
                (p11, pi1, pj1),
                (p10, pi1, pj0),
                (p01, pi0, pj1),
                (p00, pi0, pj0),
            ):
                if pxy > 0.0:
                    mi += pxy * math.log(pxy / (px * py))
            edges.append((mi, i, j))

    edges.sort(reverse=True)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj: list[list[int]] = [[] for _ in range(n)]
    used_edges = 0
    for _mi, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            adj[u].append(v)
            adj[v].append(u)
            used_edges += 1
            if used_edges == n - 1:
                break

    # Orient tree from root 0 via BFS
    root = 0
    directed: list[tuple[int, int]] = []
    visited = [False] * n
    visited[root] = True
    q = deque([root])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if not visited[v]:
                visited[v] = True
                directed.append((u, v))
                q.append(v)
    return root, directed


def sample_from_chow_liu_tree(
    rng: random.Random,
    n: int,
    root: int,
    directed_edges: list[tuple[int, int]],
    marg_p: list[float],
    pair_p: list[list[float]],
) -> list[int]:
    """Sample a binary vector from the oriented Chow-Liu Tree distribution."""
    vec = [0] * n
    vec[root] = 1 if rng.random() < marg_p[root] else 0
    eps = 1e-4
    for u, v in directed_edges:
        pu = min(max(marg_p[u], eps), 1.0 - eps)
        pv = min(max(marg_p[v], eps), 1.0 - eps)
        p11 = min(max(pair_p[u][v], 0.0), min(pu, pv))
        if vec[u] == 1:
            cond = p11 / pu
        else:
            cond = (pv - p11) / (1.0 - pu)
        cond = min(max(cond, 0.02), 0.98)
        vec[v] = 1 if rng.random() < cond else 0
    return vec


class BMDAEvaluator:
    """Memoized evaluator for f(x) combining locked unbacked chunks and StructC1Transformer."""

    def __init__(
        self,
        model: StructC1Transformer,
        m: int,
        cap: list[int],
        ordinary_ivs: list[tuple[int, int, int, int]],
        lock_items: list[dict[str, Any]],
        penalty_lambda: float = 8.0,
    ) -> None:
        self.model = model
        self.m = m
        self.cap = cap
        self.ordinary_ivs = ordinary_ivs
        self.lock_items = lock_items
        self.penalty_lambda = penalty_lambda
        self.lock_cids = {item["cid"] for item in lock_items}
        self.cache: dict[tuple[int, ...], tuple[float, int, int]] = {}

        # Round-0 baseline x = 0
        zero_vec = tuple(0 for _ in lock_items)
        self.h_base = evaluate_c1_with_struct_model(model, m, cap, ordinary_ivs)
        self.cache[zero_vec] = (float(self.h_base), self.h_base, 0)

    def evaluate(self, vec: tuple[int, ...]) -> tuple[float, int, int]:
        """Return (f_score, h_total, lock_count)."""
        cached = self.cache.get(vec)
        if cached is not None:
            return cached

        rem_cap = list(self.cap)
        locked_cids: set[int] = set()
        h_own = 0
        lock_cnt = 0
        for i, flag in enumerate(vec):
            if flag == 1:
                item = self.lock_items[i]
                locked_cids.add(item["cid"])
                wb = item["w"]
                for t in item["zpos"]:
                    rem_cap[t] -= wb
                h_own += item["own_iv_cnt"]
                lock_cnt += 1

        rem_ivs = [iv for iv in self.ordinary_ivs if iv[3] not in locked_cids]
        h_other = evaluate_c1_with_struct_model(self.model, self.m, rem_cap, rem_ivs)
        h_total = h_own + h_other

        if h_total >= self.h_base:
            f_val = float(h_total + lock_cnt)
        else:
            f_val = float(h_total) - self.penalty_lambda * float(self.h_base - h_total)

        res = (f_val, h_total, lock_cnt)
        self.cache[vec] = res
        return res


def run_bmda_for_sample(
    evaluator: BMDAEvaluator,
    num_seeds: int = 3,
    iters_per_seed: int = 10,
    pop_size: int = 24,
    elite_k: int = 8,
    damping: float = 0.3,
    delta_band: float = 1.0,
    max_export_k: int = 64,
    softmax_tau: float = 0.5,
    base_seed: int = 100,
) -> dict[str, Any]:
    """Run multi-seed damped BMDA and export Softmax-weighted marginal & pairwise frequencies."""
    n = len(evaluator.lock_items)
    # Global deduplicated pool of qualified solutions (H_total >= H_base)
    zero_vec = tuple(0 for _ in range(n))
    qualified_pool: dict[tuple[int, ...], tuple[float, int, int]] = {
        zero_vec: evaluator.cache[zero_vec]
    }

    for s_idx in range(num_seeds):
        rng = random.Random(base_seed + s_idx * 97)
        marg_p = [0.5] * n
        pair_p = [[0.25 if i != j else 0.5 for j in range(n)] for i in range(n)]

        for it in range(iters_per_seed):
            root, directed = build_chow_liu_tree(n, marg_p, pair_p)
            pop_results: list[tuple[float, tuple[int, ...]]] = []

            for _ in range(pop_size):
                if it == 0 and s_idx == 0:
                    raw = [1 if rng.random() < 0.5 else 0 for _ in range(n)]
                else:
                    raw = sample_from_chow_liu_tree(rng, n, root, directed, marg_p, pair_p)
                vec = stochastic_repair(rng, raw, evaluator.cap, evaluator.lock_items)
                f_val, h_total, lock_cnt = evaluator.evaluate(vec)
                pop_results.append((f_val, vec))
                if h_total >= evaluator.h_base:
                    qualified_pool[vec] = (f_val, h_total, lock_cnt)

            # Select Top-K elites from current population
            pop_results.sort(key=lambda x: x[0], reverse=True)
            elites = [vec for _f, vec in pop_results[:elite_k]]

            # Damped update with [0.05, 0.95] clipping
            new_marg = [sum(v[i] for v in elites) / elite_k for i in range(n)]
            for i in range(n):
                p_upd = (1.0 - damping) * marg_p[i] + damping * new_marg[i]
                marg_p[i] = min(max(p_upd, 0.05), 0.95)

            for i in range(n):
                pair_p[i][i] = marg_p[i]
                for j in range(i + 1, n):
                    emp_ij = sum(1 for v in elites if v[i] == 1 and v[j] == 1) / elite_k
                    pij_upd = (1.0 - damping) * pair_p[i][j] + damping * emp_ij
                    pair_p[i][j] = pij_upd
                    pair_p[j][i] = pij_upd

    # Export phase: filter near-optimal band from global deduplicated qualified pool
    sorted_pool = sorted(qualified_pool.items(), key=lambda kv: kv[1][0], reverse=True)
    f_star = sorted_pool[0][1][0]
    best_h_total = sorted_pool[0][1][1]
    best_lock_cnt = sorted_pool[0][1][2]

    band = [kv for kv in sorted_pool if kv[1][0] >= f_star - delta_band]
    if len(band) > max_export_k:
        band = band[:max_export_k]

    weights = [math.exp((kv[1][0] - f_star) / softmax_tau) for kv in band]
    w_sum = sum(weights)
    probs = [w / w_sum for w in weights]

    export_marg = [0.0] * n
    export_pair = [[0.0] * n for _ in range(n)]
    for (vec, _meta), prob in zip(band, probs):
        for i in range(n):
            if vec[i] == 1:
                export_marg[i] += prob
                for j in range(i + 1, n):
                    if vec[j] == 1:
                        export_pair[i][j] += prob
                        export_pair[j][i] += prob
        for i in range(n):
            export_pair[i][i] = export_marg[i]

    return {
        "f_star": f_star,
        "h_base": evaluator.h_base,
        "best_h_total": best_h_total,
        "best_lock_cnt": best_lock_cnt,
        "pool_size": len(qualified_pool),
        "band_size": len(band),
        "eval_calls": len(evaluator.cache),
        "marg_p": export_marg,
        "pair_p": export_pair,
    }


def generate_joint_batch(
    rng: random.Random,
    dist: dict[str, Any],
    regime: str,
    max_lock_items: int | None = None,
) -> tuple[int, list[int], list[tuple[int, int, int, int]], list[dict[str, Any]]] | None:
    """Generate one synthetic Warm-Start batch containing both ordinary intervals and unbacked chunks."""
    W = rng.choice(dist["window_sizes"])
    chunk_sizes_kb = dist["chunk_sizes_kb"]

    if regime == "moderate":
        target_branches = rng.randint(8, 13)
        vram_headroom_mult = rng.uniform(1.22, 1.45)
        n_steps = rng.randint(60, 100)
    else:
        target_branches = rng.randint(12, 17)
        vram_headroom_mult = rng.uniform(1.04, 1.22)
        n_steps = rng.randint(80, 130)

    next_cid, next_bid = 1, 1
    csize: dict[int, int] = {}
    recent_order: list[int] = []

    def new_chunk() -> int:
        nonlocal next_cid
        cid = next_cid
        next_cid += 1
        csize[cid] = rng.choice(chunk_sizes_kb) * 1024
        recent_order.append(cid)
        return cid

    branches: dict[int, list[int]] = {0: [new_chunk()]}
    for _ in range(rng.randint(4, W)):
        branches[0] = (branches[0] + [new_chunk()])[-W:]

    for _ in range(n_steps):
        bids = list(branches.keys())
        r = rng.random()
        if len(bids) < target_branches and r < 0.28:
            branches[next_bid] = list(branches[rng.choice(bids)])
            next_bid += 1
        elif len(bids) > max(4, target_branches // 2) and r < 0.36:
            del branches[rng.choice(bids)]
        elif r < 0.68:
            b = rng.choice(bids)
            branches[b] = (branches[b] + [new_chunk()])[-W:]
        elif r < 0.82:
            b = rng.choice(bids)
            branches[b][rng.randrange(len(branches[b]))] = new_chunk()
        elif r < 0.94:
            dst, src = rng.choice(bids), rng.choice(bids)
            s_seq = branches[src]
            a = rng.randrange(len(s_seq))
            b_end = rng.randint(a + 1, min(len(s_seq), a + 4))
            branches[dst] = (branches[dst] + s_seq[a:b_end])[-W:]
        else:
            b = rng.choice(bids)
            if len(branches[b]) > 2:
                branches[b] = branches[b][: rng.randint(1, len(branches[b]) - 1)]

    batch_bids = list(branches.keys())
    rng.shuffle(batch_bids)
    batch_bids = batch_bids[:target_branches]
    m = len(batch_bids)

    reqs = [sum(csize[cid] for cid in set(branches[b])) for b in batch_bids]
    vram_cap = int(max(reqs) * vram_headroom_mult)
    cap = [vram_cap - req for req in reqs]

    pos_map: dict[int, list[int]] = defaultdict(list)
    for idx, b in enumerate(batch_bids):
        for cid in set(branches[b]):
            pos_map[cid].append(idx)

    # Simulate initial VRAM residents (50%..95% fill): recent chunks are unbacked, older are backed
    live_in_batch = set(pos_map.keys())
    unbacked_cids: set[int] = set()
    backed_warm_cids: set[int] = set()
    used_fill = 0
    target_fill = int(vram_cap * rng.uniform(0.55, 0.95))

    # Most recent live chunks -> unbacked residents
    unbacked_target = int(target_fill * rng.uniform(0.25, 0.55))
    seen: set[int] = set()
    for cid in reversed(recent_order):
        if cid in seen or cid not in live_in_batch:
            continue
        seen.add(cid)
        if used_fill + csize[cid] <= unbacked_target:
            unbacked_cids.add(cid)
            used_fill += csize[cid]

    other_live = [cid for cid in live_in_batch if cid not in unbacked_cids]
    rng.shuffle(other_live)
    for cid in other_live:
        if used_fill + csize[cid] <= target_fill:
            backed_warm_cids.add(cid)
            used_fill += csize[cid]

    # Build ordinary intervals (head l=0 for initial VRAM residents + middle intervals)
    ordinary_ivs: list[tuple[int, int, int, int]] = []
    own_iv_count: dict[int, int] = defaultdict(int)
    for cid, ps in pos_map.items():
        wb = csize[cid]
        if (cid in backed_warm_cids or cid in unbacked_cids) and ps[0] >= 1:
            ordinary_ivs.append((0, ps[0] - 1, wb, cid))
            own_iv_count[cid] += 1
        for a, b_idx in zip(ps, ps[1:]):
            if b_idx - a > 1:
                ordinary_ivs.append((a + 1, b_idx - 1, wb, cid))
                own_iv_count[cid] += 1

    # Build feasible unbacked lock items
    lock_items: list[dict[str, Any]] = []
    for cid in sorted(unbacked_cids):
        wb = csize[cid]
        used_set = set(pos_map[cid])
        zpos = tuple(t for t in range(m) if t not in used_set)
        if not zpos:
            continue
        if wb <= min(cap[t] for t in zpos):
            lock_items.append(
                {
                    "cid": cid,
                    "w": wb,
                    "zpos": zpos,
                    "first_use": pos_map[cid][0],
                    "last_use": pos_map[cid][-1],
                    "own_iv_cnt": own_iv_count[cid],
                }
            )

    if max_lock_items is not None and len(lock_items) > max_lock_items:
        lock_items = lock_items[:max_lock_items]

    if len(lock_items) < 2:
        return None
    return m, cap, ordinary_ivs, lock_items


def verify_bmda_against_bruteforce(model: StructC1Transformer, dist: dict[str, Any]) -> None:
    """Compare BMDA f* against exact 2^n brute force on 10 small instances (n_lock <= 8)."""
    rng = random.Random(777)
    ratios: list[float] = []
    exact_hits = 0
    checked = 0

    while checked < 10:
        batch = generate_joint_batch(rng, dist, regime="extreme", max_lock_items=8)
        if batch is None:
            continue
        m, cap, ord_ivs, lock_items = batch
        n = len(lock_items)
        if n < 3 or n > 8:
            continue

        ev = BMDAEvaluator(model, m, cap, ord_ivs, lock_items, penalty_lambda=8.0)

        # Exact brute force over all feasible 2^n subsets
        bf_best = float(ev.h_base)
        for mask in range(1 << n):
            vec = tuple((mask >> i) & 1 for i in range(n))
            # Check capacity
            used = [0] * m
            ok = True
            for i, flag in enumerate(vec):
                if flag:
                    wb = lock_items[i]["w"]
                    for t in lock_items[i]["zpos"]:
                        used[t] += wb
                        if used[t] > cap[t]:
                            ok = False
                            break
                    if not ok:
                        break
            if ok:
                f_val, _ht, _lc = ev.evaluate(vec)
                if f_val > bf_best:
                    bf_best = f_val

        res = run_bmda_for_sample(
            ev, num_seeds=3, iters_per_seed=8, pop_size=20, elite_k=6, base_seed=100 + checked
        )
        bmda_best = res["f_star"]
        ratios.append(bmda_best / max(bf_best, 1.0))
        if abs(bmda_best - bf_best) < 1e-6:
            exact_hits += 1
        checked += 1

    print(
        f"BMDA vs 2^n Brute-Force (10 small instances, n<=8): "
        f"mean_ratio={statistics.fmean(ratios):.4f} | exact_hits={exact_hits}/10"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate C2 joint locking dataset via BMDA")
    parser.add_argument("--num-samples", type=int, default=300)
    parser.add_argument("--num-seeds", type=int, default=2)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--pop-size", type=int, default=20)
    parser.add_argument("--elite-k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--c1-ckpt",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c1_distill_warm_struct.pt",
    )
    parser.add_argument(
        "--out-nodes",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c2_bmda_nodes.csv",
    )
    parser.add_argument(
        "--out-pairs",
        type=Path,
        default=_PROJECT_ROOT / "experiments" / "c2_bmda_pairs.csv",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.c1_ckpt, map_location="cpu", weights_only=True)
    model = StructC1Transformer(**ckpt["config"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dist = extract_train_distributions()

    print("1. Verifying BMDA against 2^n brute force on small instances (n <= 8)...")
    verify_bmda_against_bruteforce(model, dist)

    rng = random.Random(args.seed)
    args.out_nodes.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    solved = 0
    node_rows = 0
    pair_rows = 0
    gains: list[float] = []
    n_locks: list[int] = []

    with (
        args.out_nodes.open("w", newline="", encoding="utf-8") as fn,
        args.out_pairs.open("w", newline="", encoding="utf-8") as fp,
    ):
        wn = csv.writer(fn)
        wp = csv.writer(fp)
        wn.writerow([
            "sample_id", "regime", "m", "lock_idx", "cid", "w", "zpos", "own_iv_cnt",
            "h_base", "f_star", "best_h_total", "best_lock_cnt", "lock_freq", "cap_list", "ord_ivs",
        ])
        wp.writerow([
            "sample_id", "lock_a", "lock_b", "freq_a", "freq_b", "cooccur_freq", "f_star",
        ])

        while solved < args.num_samples:
            regime = "moderate" if solved % 2 == 0 else "extreme"
            batch = generate_joint_batch(rng, dist, regime=regime)
            if batch is None:
                continue
            m, cap, ord_ivs, lock_items = batch
            ev = BMDAEvaluator(model, m, cap, ord_ivs, lock_items, penalty_lambda=8.0)
            res = run_bmda_for_sample(
                ev,
                num_seeds=args.num_seeds,
                iters_per_seed=args.iters,
                pop_size=args.pop_size,
                elite_k=args.elite_k,
                base_seed=args.seed + solved * 13,
            )

            cap_json = json.dumps(cap)
            ord_json = json.dumps(ord_ivs)
            n = len(lock_items)
            for i, item in enumerate(lock_items):
                wn.writerow([
                    solved, regime, m, i, item["cid"], item["w"], json.dumps(list(item["zpos"])),
                    item["own_iv_cnt"], ev.h_base, f"{res['f_star']:.4f}", res["best_h_total"],
                    res["best_lock_cnt"], f"{res['marg_p'][i]:.8f}", cap_json, ord_json,
                ])
                node_rows += 1

            for i in range(n):
                for j in range(i + 1, n):
                    wp.writerow([
                        solved, i, j, f"{res['marg_p'][i]:.8f}", f"{res['marg_p'][j]:.8f}",
                        f"{res['pair_p'][i][j]:.8f}", f"{res['f_star']:.4f}",
                    ])
                    pair_rows += 1

            gains.append(res["f_star"] - ev.h_base)
            n_locks.append(n)
            solved += 1
            if solved % 25 == 0:
                dt = time.perf_counter() - t0
                print(
                    f"  Progress {solved}/{args.num_samples} ({dt:.1f}s, {dt/solved:.2f}s/sample) | "
                    f"mean_gain={statistics.fmean(gains):.2f}"
                )

    dt = time.perf_counter() - t0
    print(f"2. Done in {dt:.1f}s -> {args.out_nodes} ({node_rows} rows), {args.out_pairs} ({pair_rows} rows)")
    print(f"   n_lock: min={min(n_locks)}, mean={statistics.fmean(n_locks):.1f}, max={max(n_locks)}")
    print(f"   gain (f* - h_base): min={min(gains):.1f}, mean={statistics.fmean(gains):.2f}, max={max(gains):.1f}")


if __name__ == "__main__":
    main()
