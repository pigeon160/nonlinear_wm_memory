"""Neural-distillation two-tier nonlinear DAG memory manager (`MyNonlinearMemoryManager`) - Solver v2.2.

Preserves the main exploration solver documented in `SOLUTION_LOG.md` (loads
`experiments/c1_distill_warm_struct.pt` and `experiments/c2_joint_1200.pt`),
structured into four subproblems:
- Subproblem A: Logical DAG timeline windows with deferred reference-counting reclamation.
- Subproblem B: Two-tier lazy-backup model (at most one D2H per chunk) with microsecond
  expected PCIe value comparison and lazy-deletion min-heap maintenance.
- Subproblem C: Batch scheduling via 2-opt Simulated Annealing longest Hamiltonian path
  (with initial-VRAM virtual start), Warm-Struct C1 Transformer, and Joint C2 Transformer
  with one-shot threshold check (if H_total < H_base, reject lock set and revert to base).
- Subproblem D: Exact-byte left-first contiguous VRAM allocation with minimum-copy
  sliding-window local compaction (guaranteeing zero OOM whenever single branch fits).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import random
import sys
from typing import Any, Callable

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.train_c1_distill import decode_greedy_by_score
from experiments.train_c1_struct import StructC1Transformer
from experiments.train_c2_joint import JointStructTransformer
from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


_C1_MODEL_CACHE: StructC1Transformer | None = None
_C2_MODEL_CACHE: JointStructTransformer | None = None


def _get_models() -> tuple[StructC1Transformer | None, JointStructTransformer | None]:
    global _C1_MODEL_CACHE, _C2_MODEL_CACHE
    exp_dir = _PROJECT_ROOT / "experiments"
    if _C1_MODEL_CACHE is None:
        c1_path = exp_dir / "c1_distill_warm_struct.pt"
        if c1_path.exists():
            ckpt = torch.load(c1_path, map_location="cpu", weights_only=True)
            m1 = StructC1Transformer(**ckpt["config"])
            m1.load_state_dict(ckpt["model_state"])
            m1.eval()
            _C1_MODEL_CACHE = m1
    if _C2_MODEL_CACHE is None:
        c2_path = exp_dir / "c2_joint_1200.pt"
        if not c2_path.exists():
            c2_path = exp_dir / "c2_joint_model.pt"
        if c2_path.exists():
            ckpt = torch.load(c2_path, map_location="cpu", weights_only=True)
            m2 = JointStructTransformer(**ckpt["config"])
            m2.load_state_dict(ckpt["model_state"])
            m2.eval()
            _C2_MODEL_CACHE = m2
    return _C1_MODEL_CACHE, _C2_MODEL_CACHE


def _build_c1_tensors_fast(
    m_disc: int,
    c_list: list[int],
    intervals: list[tuple[int, int, int, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch tensor builder identical to `build_sample_tensors`."""
    n_iv = len(intervals)
    c_t = torch.tensor(c_list, dtype=torch.float32)
    l_t = torch.tensor([x[0] for x in intervals], dtype=torch.long)
    r_t = torch.tensor([x[1] for x in intervals], dtype=torch.long)
    w_t = torch.tensor([x[2] for x in intervals], dtype=torch.float32)
    g_t = torch.tensor([x[3] for x in intervals], dtype=torch.long)

    scale = max(float(c_t.max().item()), float(w_t.max().item()), 1.0)
    t_idx = torch.arange(m_disc, dtype=torch.float32)
    cap_feats = torch.stack([t_idx / m_disc, (t_idx + 1.0) / m_disc, c_t / scale], dim=-1)

    seg_grid = torch.arange(m_disc, dtype=torch.long).unsqueeze(0)
    cov_mask = (seg_grid >= l_t.unsqueeze(1)) & (seg_grid <= r_t.unsqueeze(1))

    c_masked = c_t.unsqueeze(0).expand(n_iv, m_disc).masked_fill(~cov_mask, float("inf"))
    min_c = c_masked.min(dim=1).values
    iv_feats = torch.stack(
        [
            l_t.float() / m_disc,
            (r_t.float() + 1.0) / m_disc,
            (r_t - l_t + 1).float() / m_disc,
            w_t / scale,
            min_c / scale,
            w_t / min_c.clamp(min=1.0),
        ],
        dim=-1,
    )

    L = 1 + m_disc + n_iv
    rel_type = torch.zeros((L, L), dtype=torch.long)
    rel_scalar = torch.zeros((L, L), dtype=torch.float32)

    rel_type[0, 1:] = 1
    rel_type[1:, 0] = 1
    if m_disc > 1:
        idx_c = torch.arange(1, m_disc)
        rel_type[idx_c, idx_c + 1] = 5
        rel_type[idx_c + 1, idx_c] = 5

    iv_off = 1 + m_disc
    w_over_c = w_t.unsqueeze(1) / c_t.clamp(min=1.0).unsqueeze(0)
    rel_type[iv_off:, 1:iv_off] = torch.where(cov_mask, 2, 0)
    rel_type[1:iv_off, iv_off:] = rel_type[iv_off:, 1:iv_off].t()
    sc_cov = torch.where(cov_mask, w_over_c, 0.0)
    rel_scalar[iv_off:, 1:iv_off] = sc_cov
    rel_scalar[1:iv_off, iv_off:] = sc_cov.t()

    same_g = g_t.unsqueeze(1) == g_t.unsqueeze(0)
    ov = torch.minimum(r_t.unsqueeze(1), r_t.unsqueeze(0)) - torch.maximum(
        l_t.unsqueeze(1), l_t.unsqueeze(0)
    ) + 1
    len_iv = (r_t - l_t + 1).float()
    min_len = torch.minimum(len_iv.unsqueeze(1), len_iv.unsqueeze(0))
    ov_pos = (~same_g) & (ov > 0)

    iv_rel = torch.where(same_g, 4, torch.where(ov_pos, 3, 0))
    iv_sc = torch.where(ov_pos, ov.float() / min_len, 0.0)
    rel_type[iv_off:, iv_off:] = iv_rel
    rel_scalar[iv_off:, iv_off:] = iv_sc

    diag_idx = torch.arange(L)
    rel_type[diag_idx, diag_idx] = 6
    rel_scalar[diag_idx, diag_idx] = 0.0

    return cap_feats, iv_feats, rel_type, rel_scalar


def _build_joint_tensors_fast(
    m: int,
    cap: list[int],
    ord_ivs: list[tuple[int, int, int, int]],
    lock_items: list[dict[str, Any]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch tensor builder identical to `build_joint_tensors`."""
    n_ord = len(ord_ivs)
    n_lock = len(lock_items)

    c_t = torch.tensor(cap, dtype=torch.float32)
    lw_t = torch.tensor([it["w"] for it in lock_items], dtype=torch.float32)
    lg_t = torch.tensor([it["cid"] for it in lock_items], dtype=torch.long)

    if n_ord > 0:
        ol_t = torch.tensor([x[0] for x in ord_ivs], dtype=torch.long)
        or_t = torch.tensor([x[1] for x in ord_ivs], dtype=torch.long)
        ow_t = torch.tensor([x[2] for x in ord_ivs], dtype=torch.float32)
        og_t = torch.tensor([x[3] for x in ord_ivs], dtype=torch.long)
        max_ow = float(ow_t.max().item())
    else:
        max_ow = 1.0

    scale = max(float(c_t.max().item()), max_ow, float(lw_t.max().item()), 1.0)
    t_idx = torch.arange(m, dtype=torch.float32)
    cap_feats = torch.stack([t_idx / m, (t_idx + 1.0) / m, c_t / scale], dim=-1)

    seg_grid = torch.arange(m, dtype=torch.long).unsqueeze(0)
    if n_ord > 0:
        ord_cov = (seg_grid >= ol_t.unsqueeze(1)) & (seg_grid <= or_t.unsqueeze(1))
        min_oc = c_t.unsqueeze(0).expand(n_ord, m).masked_fill(~ord_cov, float("inf")).min(dim=1).values
        ord_feats = torch.stack(
            [
                ol_t.float() / m,
                (or_t.float() + 1.0) / m,
                (or_t - ol_t + 1).float() / m,
                ow_t / scale,
                min_oc / scale,
                ow_t / min_oc.clamp(min=1.0),
            ],
            dim=-1,
        )
    else:
        ord_cov = torch.zeros((0, m), dtype=torch.bool)
        ord_feats = torch.zeros((0, 6), dtype=torch.float32)

    lock_cov = torch.zeros((n_lock, m), dtype=torch.bool)
    z0_list, z1_list, zlen_list, own_list = [], [], [], []
    for i, it in enumerate(lock_items):
        zp = it["zpos"]
        lock_cov[i, list(zp)] = True
        z0_list.append(zp[0] / m)
        z1_list.append((zp[-1] + 1) / m)
        zlen_list.append(len(zp) / m)
        own_list.append(it["own_iv_cnt"] / m)

    min_lc = c_t.unsqueeze(0).expand(n_lock, m).masked_fill(~lock_cov, float("inf")).min(dim=1).values
    lock_feats = torch.stack(
        [
            torch.tensor(z0_list, dtype=torch.float32),
            torch.tensor(z1_list, dtype=torch.float32),
            torch.tensor(zlen_list, dtype=torch.float32),
            torch.tensor(own_list, dtype=torch.float32),
            lw_t / scale,
            min_lc / scale,
            lw_t / min_lc.clamp(min=1.0),
        ],
        dim=-1,
    )

    L = 1 + m + n_ord + n_lock
    rel_type = torch.zeros((L, L), dtype=torch.long)
    rel_scalar = torch.zeros((L, L), dtype=torch.float32)

    rel_type[0, 1:] = 1
    rel_type[1:, 0] = 1
    if m > 1:
        idx_c = torch.arange(1, m)
        rel_type[idx_c, idx_c + 1] = 7
        rel_type[idx_c + 1, idx_c] = 7

    ord_off = 1 + m
    lock_off = 1 + m + n_ord
    c_safe = c_t.clamp(min=1.0).unsqueeze(0)

    if n_ord > 0:
        ow_c = ow_t.unsqueeze(1) / c_safe
        rel_type[ord_off:lock_off, 1:ord_off] = torch.where(ord_cov, 2, 0)
        rel_type[1:ord_off, ord_off:lock_off] = rel_type[ord_off:lock_off, 1:ord_off].t()
        sc_oc = torch.where(ord_cov, ow_c, 0.0)
        rel_scalar[ord_off:lock_off, 1:ord_off] = sc_oc
        rel_scalar[1:ord_off, ord_off:lock_off] = sc_oc.t()

        same_og = og_t.unsqueeze(1) == og_t.unsqueeze(0)
        ov_oo = torch.minimum(or_t.unsqueeze(1), or_t.unsqueeze(0)) - torch.maximum(
            ol_t.unsqueeze(1), ol_t.unsqueeze(0)
        ) + 1
        len_o = (or_t - ol_t + 1).float()
        ov_oo_pos = (~same_og) & (ov_oo > 0)
        rel_type[ord_off:lock_off, ord_off:lock_off] = torch.where(
            same_og, 5, torch.where(ov_oo_pos, 4, 0)
        )
        rel_scalar[ord_off:lock_off, ord_off:lock_off] = torch.where(
            ov_oo_pos, ov_oo.float() / torch.minimum(len_o.unsqueeze(1), len_o.unsqueeze(0)), 0.0
        )

    lw_c = lw_t.unsqueeze(1) / c_safe
    rel_type[lock_off:, 1:ord_off] = torch.where(lock_cov, 3, 0)
    rel_type[1:ord_off, lock_off:] = rel_type[lock_off:, 1:ord_off].t()
    sc_lc = torch.where(lock_cov, lw_c, 0.0)
    rel_scalar[lock_off:, 1:ord_off] = sc_lc
    rel_scalar[1:ord_off, lock_off:] = sc_lc.t()

    len_l = lock_cov.sum(dim=1).float()
    if n_ord > 0:
        same_lo = lg_t.unsqueeze(1) == og_t.unsqueeze(0)
        ov_lo = (lock_cov.float() @ ord_cov.float().t()).long()
        ov_lo_pos = (~same_lo) & (ov_lo > 0)
        r_lo = torch.where(same_lo, 5, torch.where(ov_lo_pos, 6, 0))
        s_lo = torch.where(
            ov_lo_pos, ov_lo.float() / torch.minimum(len_l.unsqueeze(1), len_o.unsqueeze(0)), 0.0
        )
        rel_type[lock_off:, ord_off:lock_off] = r_lo
        rel_type[ord_off:lock_off, lock_off:] = r_lo.t()
        rel_scalar[lock_off:, ord_off:lock_off] = s_lo
        rel_scalar[ord_off:lock_off, lock_off:] = s_lo.t()

    ov_ll = (lock_cov.float() @ lock_cov.float().t()).long()
    ov_ll_pos = ov_ll > 0
    rel_type[lock_off:, lock_off:] = torch.where(ov_ll_pos, 6, 0)
    rel_scalar[lock_off:, lock_off:] = torch.where(
        ov_ll_pos, ov_ll.float() / torch.minimum(len_l.unsqueeze(1), len_l.unsqueeze(0)), 0.0
    )

    diag_idx = torch.arange(L)
    rel_type[diag_idx, diag_idx] = 8
    rel_scalar[diag_idx, diag_idx] = 0.0

    return cap_feats, ord_feats, lock_feats, rel_type, rel_scalar


@dataclass
class _ChunkMeta:
    uid: int
    nbytes: int
    ref_count: int = 0
    ram_handle: int | None = None
    vram_offset: int | None = None
    heap_ver: int = 0
    unit_val: float = 0.0


@dataclass
class _BranchState:
    window: list[int]
    current_step: int


class MyNonlinearMemoryManager(BaseWindowManager):
    """User-designed two-tier nonlinear DAG window memory manager."""

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        super().__init__(hw=hw, window_size=window_size)
        self._branches: dict[int, _BranchState] = {}
        self._next_branch_id: int = 0

        self._chunks: dict[int, _ChunkMeta] = {}
        self._next_uid: int = 1
        self._min_chunk_bytes: int = 0

        self._vram_blocks: list[tuple[int, int, int]] = []
        self._vram_used_bytes: int = 0
        self._evict_heap: list[tuple[float, int, int]] = []

        self._c1_model, self._c2_model = _get_models()

    def _get_branch(self, branch_id: int) -> _BranchState:
        if branch_id not in self._branches:
            raise KeyError(f"Branch {branch_id} does not exist or has been pruned.")
        return self._branches[branch_id]

    def _release_zero_ref_chunks(self, candidate_uids: set[int]) -> None:
        removed_from_vram = False
        for uid in candidate_uids:
            meta = self._chunks.get(uid)
            if meta is None or meta.ref_count > 0:
                continue
            if meta.vram_offset is not None:
                self._vram_used_bytes -= meta.nbytes
                meta.vram_offset = None
                meta.heap_ver += 1
                removed_from_vram = True
            if meta.ram_handle is not None:
                self.hw.ram_free(meta.ram_handle)
                meta.ram_handle = None
            del self._chunks[uid]

        if removed_from_vram:
            self._vram_blocks = [
                blk for blk in self._vram_blocks if blk[2] in self._chunks and self._chunks[blk[2]].vram_offset is not None
            ]

    def _pcie_time_us(self, nbytes: int) -> float:
        return self.hw.pcie_latency_us + nbytes / (self.hw.pcie_bandwidth_gbps * 1e3)

    def _expected_keep_prob(self, nbytes: int, ref_count: int) -> float:
        base = self._min_chunk_bytes if self._min_chunk_bytes > 0 else nbytes
        ratio_vram = min(nbytes / max(self.hw.vram_capacity_bytes, 1), 1.0)
        size_mult = max(nbytes / max(base, 1), 1.0)
        deg = min(max(ref_count, 1), 8)
        p = 1.034 - 0.1682 * min(ratio_vram * 10.0, 1.0) - 0.0873 * math.log2(size_mult) + 0.082 * deg
        return min(max(p, 0.10), 0.99)

    def _chunk_expected_value_us(self, nbytes: int, ref_count: int, is_unbacked: bool) -> float:
        p_keep = self._expected_keep_prob(nbytes, ref_count)
        t_pcie = self._pcie_time_us(nbytes)
        return ((1.0 if is_unbacked else 0.0) + p_keep) * t_pcie

    def _push_heap_entry(self, uid: int) -> None:
        meta = self._chunks.get(uid)
        if meta is None or meta.vram_offset is None:
            return
        meta.heap_ver += 1
        val = self._chunk_expected_value_us(meta.nbytes, meta.ref_count, meta.ram_handle is None)
        meta.unit_val = val / meta.nbytes
        heapq.heappush(self._evict_heap, (meta.unit_val, meta.heap_ver, uid))

    def _touch_chunks_in_heap(self, uids: set[int]) -> None:
        for uid in uids:
            meta = self._chunks.get(uid)
            if meta is not None and meta.vram_offset is not None and meta.ref_count > 0:
                self._push_heap_entry(uid)

    def _evict_from_vram(self, uid: int) -> None:
        meta = self._chunks[uid]
        if meta.vram_offset is None:
            return
        if meta.ram_handle is None and meta.ref_count > 0:
            meta.ram_handle = self.hw.pcie_d2h(meta.vram_offset, meta.nbytes)
        self._vram_used_bytes -= meta.nbytes
        off = meta.vram_offset
        meta.vram_offset = None
        meta.heap_ver += 1
        for i, blk in enumerate(self._vram_blocks):
            if blk[0] == off and blk[2] == uid:
                self._vram_blocks.pop(i)
                break

    def _ingest_new_chunk(self, chunk: KVChunk) -> int:
        nbytes = chunk.nbytes
        if self._min_chunk_bytes == 0 or nbytes < self._min_chunk_bytes:
            self._min_chunk_bytes = nbytes

        uid = self._next_uid
        self._next_uid += 1
        meta = _ChunkMeta(uid=uid, nbytes=nbytes, ref_count=1)
        self._chunks[uid] = meta

        free_total = self.hw.vram_capacity_bytes - self._vram_used_bytes
        if free_total >= nbytes:
            off = self._alloc_vram_space(nbytes)
            self.hw.ingest_to_vram(chunk, off)
            self._insert_vram_block(off, nbytes, uid)
            return uid

        new_val = self._chunk_expected_value_us(nbytes, ref_count=1, is_unbacked=True)
        evict_candidates: list[tuple[float, int, int]] = []
        evict_val_sum = 0.0
        gained = free_total

        while self._evict_heap and gained < nbytes:
            dens, ver, ru = heapq.heappop(self._evict_heap)
            rmeta = self._chunks.get(ru)
            if rmeta is None or rmeta.vram_offset is None or rmeta.heap_ver != ver:
                continue
            evict_candidates.append((dens, ver, ru))
            evict_val_sum += dens * rmeta.nbytes
            gained += rmeta.nbytes

        if gained >= nbytes and new_val > evict_val_sum:
            for _dens, _ver, ru in evict_candidates:
                self._evict_from_vram(ru)
            off = self._alloc_vram_space(nbytes)
            self.hw.ingest_to_vram(chunk, off)
            self._insert_vram_block(off, nbytes, uid)
        else:
            for entry in evict_candidates:
                heapq.heappush(self._evict_heap, entry)
            meta.ram_handle = self.hw.ingest_to_ram(chunk)

        return uid

    def _insert_vram_block(self, offset: int, nbytes: int, uid: int) -> None:
        self._chunks[uid].vram_offset = offset
        self._vram_used_bytes += nbytes
        idx = 0
        while idx < len(self._vram_blocks) and self._vram_blocks[idx][0] < offset:
            idx += 1
        self._vram_blocks.insert(idx, (offset, nbytes, uid))
        self._push_heap_entry(uid)

    def _find_leftmost_hole(self, nbytes: int) -> int | None:
        cur = 0
        for off, nb, _uid in self._vram_blocks:
            if off - cur >= nbytes:
                return cur
            cur = off + nb
        if self.hw.vram_capacity_bytes - cur >= nbytes:
            return cur
        return None

    def _alloc_vram_space(self, nbytes: int) -> int:
        off = self._find_leftmost_hole(nbytes)
        if off is not None:
            return off

        cap = self.hw.vram_capacity_bytes
        blocks = self._vram_blocks
        k = len(blocks)
        if k == 0:
            return 0

        pref = [0] * (k + 1)
        for idx in range(k):
            pref[idx + 1] = pref[idx] + blocks[idx][1]

        best_cost = cap + 1
        best_range: tuple[int, int] | None = None

        j = 0
        for i in range(k):
            left_bound = 0 if i == 0 else (blocks[i - 1][0] + blocks[i - 1][1])
            if j < i:
                j = i
            while j < k:
                right_bound = cap if j == k - 1 else blocks[j + 1][0]
                occ = pref[j + 1] - pref[i]
                free_span = (right_bound - left_bound) - occ
                if free_span >= nbytes:
                    if occ < best_cost:
                        best_cost = occ
                        best_range = (i, j)
                    break
                j += 1

        if best_range is None:
            best_range = (0, k - 1)

        bi, bj = best_range
        cur_pos = 0 if bi == 0 else (blocks[bi - 1][0] + blocks[bi - 1][1])
        for idx in range(bi, bj + 1):
            old_off, nb, uid = blocks[idx]
            if old_off != cur_pos:
                self.hw.vram_memmove(old_off, cur_pos, nb)
                blocks[idx] = (cur_pos, nb, uid)
                self._chunks[uid].vram_offset = cur_pos
            cur_pos += nb

        return cur_pos

    def init_root(self, initial_chunk: KVChunk) -> int:
        uid = self._ingest_new_chunk(initial_chunk)
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _BranchState(window=[uid], current_step=0)
        return bid

    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        new_uid = self._ingest_new_chunk(chunk)
        dropped: set[int] = set()
        state.window.append(new_uid)
        state.current_step += 1
        while len(state.window) > self.window_size:
            old_uid = state.window.pop(0)
            self._chunks[old_uid].ref_count -= 1
            dropped.add(old_uid)
        if dropped:
            self._release_zero_ref_chunks(dropped)
            self._touch_chunks_in_heap(dropped)

    def fork(self, src_branch_id: int) -> int:
        src = self._get_branch(src_branch_id)
        new_window = list(src.window)
        touched: set[int] = set()
        for uid in new_window:
            self._chunks[uid].ref_count += 1
            touched.add(uid)
        self._touch_chunks_in_heap(touched)
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _BranchState(window=new_window, current_step=src.current_step)
        return bid

    def prune(self, branch_id: int) -> None:
        state = self._get_branch(branch_id)
        dropped: set[int] = set()
        for uid in state.window:
            self._chunks[uid].ref_count -= 1
            dropped.add(uid)
        del self._branches[branch_id]
        if dropped:
            self._release_zero_ref_chunks(dropped)
            self._touch_chunks_in_heap(dropped)

    def rollback(self, branch_id: int, target_step: int) -> None:
        state = self._get_branch(branch_id)
        earliest = state.current_step - len(state.window) + 1
        if target_step < earliest or target_step > state.current_step:
            raise ValueError(
                f"target_step={target_step} out of retained window "
                f"[{earliest}, {state.current_step}] for branch {branch_id}."
            )
        keep_count = target_step - earliest + 1
        dropped: set[int] = set()
        for uid in state.window[keep_count:]:
            self._chunks[uid].ref_count -= 1
            dropped.add(uid)
        state.window = state.window[:keep_count]
        state.current_step = target_step
        if dropped:
            self._release_zero_ref_chunks(dropped)
            self._touch_chunks_in_heap(dropped)

    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        earliest = state.current_step - len(state.window) + 1
        if step_idx < earliest or step_idx > state.current_step:
            raise ValueError(
                f"step_idx={step_idx} out of retained window "
                f"[{earliest}, {state.current_step}] for branch {branch_id}."
            )
        pos = step_idx - earliest
        new_uid = self._ingest_new_chunk(new_chunk)
        old_uid = state.window[pos]
        state.window[pos] = new_uid
        self._chunks[old_uid].ref_count -= 1
        self._release_zero_ref_chunks({old_uid})
        self._touch_chunks_in_heap({old_uid})

    def splice(
        self,
        dst_branch_id: int,
        src_branch_id: int,
        start_step: int,
        end_step: int,
    ) -> None:
        dst = self._get_branch(dst_branch_id)
        src = self._get_branch(src_branch_id)
        src_earliest = src.current_step - len(src.window) + 1
        if start_step < src_earliest or end_step < start_step or end_step > src.current_step + 1:
            raise ValueError(
                f"splice range [{start_step}, {end_step}) out of retained window "
                f"[{src_earliest}, {src.current_step + 1}) for src branch {src_branch_id}."
            )
        if start_step == end_step:
            return

        seg = list(src.window[start_step - src_earliest : end_step - src_earliest])
        touched: set[int] = set()
        for uid in seg:
            self._chunks[uid].ref_count += 1
            touched.add(uid)

        dst.window.extend(seg)
        dst.current_step += len(seg)

        dropped: set[int] = set()
        while len(dst.window) > self.window_size:
            old_uid = dst.window.pop(0)
            self._chunks[old_uid].ref_count -= 1
            dropped.add(old_uid)
            touched.add(old_uid)

        if dropped:
            self._release_zero_ref_chunks(dropped)
        if touched:
            self._touch_chunks_in_heap(touched)

    @staticmethod
    def _sa_longest_hamiltonian_path(
        w_mat: list[list[int]], start_w: list[int], iters: int = 600
    ) -> list[int]:
        m = len(start_w)
        if m <= 1:
            return list(range(m))
        rng = random.Random(42)
        order = list(range(m))
        cur = start_w[order[0]] + sum(w_mat[order[i]][order[i + 1]] for i in range(m - 1))
        best = cur
        best_ord = list(order)

        temp = 5.0
        decay = (0.05 / temp) ** (1.0 / max(iters, 1))
        for _ in range(iters):
            i = rng.randrange(m)
            j = rng.randrange(m)
            if i == j:
                continue
            if i > j:
                i, j = j, i
            old_e = start_w[order[i]] if i == 0 else w_mat[order[i - 1]][order[i]]
            new_e = start_w[order[j]] if i == 0 else w_mat[order[i - 1]][order[j]]
            if j < m - 1:
                old_e += w_mat[order[j]][order[j + 1]]
                new_e += w_mat[order[i]][order[j + 1]]
            delta = new_e - old_e
            if delta >= 0 or rng.random() < math.exp(delta / temp):
                order[i : j + 1] = reversed(order[i : j + 1])
                cur += delta
                if cur > best:
                    best = cur
                    best_ord = list(order)
            temp *= decay
        return best_ord

    def _solve_c1_intervals(
        self,
        m: int,
        cap: list[int],
        intervals: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        feas = [(l, r, w, u) for (l, r, w, u) in intervals if w <= min(cap[l : r + 1])]
        if not feas:
            return []

        load = [0] * m
        for l, r, w, _u in feas:
            for t in range(l, r + 1):
                load[t] += w
        if all(load[t] <= cap[t] for t in range(m)):
            return feas

        if self._c1_model is None:
            scores = [1.0 / (w * (r - l + 1)) for (l, r, w, _u) in feas]
        else:
            pts = sorted({x for l, r, _w, _u in feas for x in (l, r + 1)})
            p2i = {x: idx for idx, x in enumerate(pts)}
            m_disc = len(pts) - 1
            c_list = [min(cap[pts[t] : pts[t + 1]]) for t in range(m_disc)]
            d_ivs = [(p2i[l], p2i[r + 1] - 1, w, u) for (l, r, w, u) in feas]

            cap_feats, iv_feats, rel_type, rel_scalar = _build_c1_tensors_fast(m_disc, c_list, d_ivs)
            with torch.no_grad():
                _, scores_t, _ = self._c1_model(cap_feats, iv_feats, rel_type, rel_scalar)
            scores = scores_t.tolist()

        order = sorted(range(len(feas)), key=lambda i: scores[i], reverse=True)
        rem = list(cap)
        chosen: list[tuple[int, int, int, int]] = []
        for idx in order:
            l, r, w, u = feas[idx]
            if all(rem[t] >= w for t in range(l, r + 1)):
                for t in range(l, r + 1):
                    rem[t] -= w
                chosen.append((l, r, w, u))
        return chosen

    def _plan_batch_retention(
        self,
        ordered_sets: list[set[int]],
    ) -> tuple[set[int], list[tuple[int, int, int, int]]]:
        m = len(ordered_sets)
        cap = [
            self.hw.vram_capacity_bytes - sum(self._chunks[u].nbytes for u in st)
            for st in ordered_sets
        ]

        pos_map: dict[int, list[int]] = defaultdict(list)
        for t, st in enumerate(ordered_sets):
            for u in st:
                pos_map[u].append(t)

        initial_vram = {u for _off, _nb, u in self._vram_blocks}
        ord_ivs: list[tuple[int, int, int, int]] = []
        own_iv_cnt: dict[int, int] = defaultdict(int)

        for u, ps in pos_map.items():
            wb = self._chunks[u].nbytes
            if u in initial_vram and ps[0] >= 1:
                ord_ivs.append((0, ps[0] - 1, wb, u))
                own_iv_cnt[u] += 1
            for a, b in zip(ps, ps[1:]):
                if b - a > 1:
                    ord_ivs.append((a + 1, b - 1, wb, u))
                    own_iv_cnt[u] += 1

        lock_items: list[dict[str, Any]] = []
        free_locked: set[int] = set()
        for u in initial_vram:
            meta = self._chunks[u]
            if meta.ram_handle is not None:
                continue
            used_set = set(pos_map.get(u, ()))
            zpos = tuple(t for t in range(m) if t not in used_set)
            if not zpos:
                free_locked.add(u)
                continue
            if meta.nbytes <= min(cap[t] for t in zpos):
                lock_items.append(
                    {
                        "cid": u,
                        "w": meta.nbytes,
                        "zpos": zpos,
                        "own_iv_cnt": own_iv_cnt[u],
                    }
                )

        base_chosen = self._solve_c1_intervals(m, cap, ord_ivs)
        h_base = len(base_chosen)

        if not lock_items or self._c2_model is None:
            return free_locked, base_chosen

        cap_feats, ord_feats, lock_feats, rel_type, rel_scalar = _build_joint_tensors_fast(
            m, cap, ord_ivs, lock_items
        )
        with torch.no_grad():
            _, lock_scores_t, _ = self._c2_model(
                cap_feats, ord_feats, lock_feats, rel_type, rel_scalar
            )
        lock_scores = lock_scores_t.tolist()

        order = sorted(range(len(lock_items)), key=lambda i: lock_scores[i], reverse=True)
        rem_cap = list(cap)
        locked_set = set(free_locked)
        h_own = 0
        accepted_cnt = 0
        for idx in order:
            it = lock_items[idx]
            wb = it["w"]
            if all(rem_cap[t] >= wb for t in it["zpos"]):
                for t in it["zpos"]:
                    rem_cap[t] -= wb
                locked_set.add(it["cid"])
                h_own += it["own_iv_cnt"]
                accepted_cnt += 1

        if accepted_cnt == 0:
            return free_locked, base_chosen

        rem_ivs = [iv for iv in ord_ivs if iv[3] not in locked_set]
        chosen_other = self._solve_c1_intervals(m, rem_cap, rem_ivs)
        if (h_own + len(chosen_other)) >= h_base:
            return locked_set, chosen_other
        return free_locked, base_chosen

    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        for bid in branch_ids:
            self._get_branch(bid)
        if not branch_ids:
            return

        m = len(branch_ids)
        branch_sets = [set(self._branches[bid].window) for bid in branch_ids]
        initial_vram = {u for _off, _nb, u in self._vram_blocks}

        if m > 1:
            w_mat = [
                [len(branch_sets[i] & branch_sets[j]) if i != j else 0 for j in range(m)]
                for i in range(m)
            ]
            start_w = [len(initial_vram & branch_sets[i]) for i in range(m)]
            perm = self._sa_longest_hamiltonian_path(w_mat, start_w, iters=600)
        else:
            perm = [0]

        ordered_bids = [branch_ids[i] for i in perm]
        ordered_sets = [branch_sets[i] for i in perm]

        locked_uids, selected_ord_ivs = self._plan_batch_retention(ordered_sets)

        protected: list[set[int]] = [set(ordered_sets[t]) | locked_uids for t in range(m)]
        for l, r, _w, u in selected_ord_ivs:
            for t in range(l, r + 1):
                protected[t].add(u)

        for t, bid in enumerate(ordered_bids):
            req_set = ordered_sets[t]
            prot_set = protected[t]

            missing = [u for u in req_set if self._chunks[u].vram_offset is None]
            if missing:
                need_bytes = sum(self._chunks[u].nbytes for u in missing)
                if self.hw.vram_capacity_bytes - self._vram_used_bytes < need_bytes:
                    unprot = [
                        (self._chunks[ru].unit_val, ru)
                        for _off, _nb, ru in self._vram_blocks
                        if ru not in prot_set
                    ]
                    unprot.sort(key=lambda x: x[0])
                    for _dens, ru in unprot:
                        if self.hw.vram_capacity_bytes - self._vram_used_bytes >= need_bytes:
                            break
                        self._evict_from_vram(ru)

                if self.hw.vram_capacity_bytes - self._vram_used_bytes < need_bytes:
                    soft_prot = [
                        (self._chunks[ru].unit_val, ru)
                        for _off, _nb, ru in self._vram_blocks
                        if ru not in req_set
                    ]
                    soft_prot.sort(key=lambda x: x[0])
                    for _dens, ru in soft_prot:
                        if self.hw.vram_capacity_bytes - self._vram_used_bytes >= need_bytes:
                            break
                        self._evict_from_vram(ru)

                if len(missing) > 1:
                    missing.sort(key=lambda u: self._chunks[u].nbytes, reverse=True)

                for u in missing:
                    meta = self._chunks[u]
                    nbytes = meta.nbytes
                    off = self._alloc_vram_space(nbytes)
                    assert meta.ram_handle is not None, f"Missing chunk {u} has no Host RAM backup!"
                    self.hw.pcie_h2d(meta.ram_handle, off)
                    self._insert_vram_block(off, nbytes, u)

            slices = [
                VRAMSlice(offset=self._chunks[u].vram_offset, nbytes=self._chunks[u].nbytes)  # type: ignore[arg-type]
                for u in self._branches[bid].window
            ]
            consumer_fn(bid, slices)

    def get_stats(self) -> dict[str, Any]:
        stats = self.hw.get_hw_stats()
        stats["active_branches"] = len(self._branches)
        stats["window_size"] = self.window_size
        stats["live_unique_chunks"] = len(self._chunks)
        stats["vram_resident_chunks"] = len(self._vram_blocks)
        stats["vram_used_bytes"] = self._vram_used_bytes
        return stats
