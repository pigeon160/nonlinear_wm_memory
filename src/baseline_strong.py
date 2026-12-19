"""Classic industry-style strong heuristic baseline for two-tier nonlinear DAG memory management.

Combines standard systems techniques:
- Reference-counted DAG chunk sharing with deferred reclamation (RadixAttention-style).
- Greedy Nearest-Neighbor batch ordering maximizing inter-branch byte overlap.
- Belady-style farthest-next-use lookahead eviction inside `execute_batch` + LRU outside batch.
- Lazy single D2H backup (`ram_handle` created only on eviction) + First-Fit VRAM allocation
  with left compaction fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


@dataclass
class _StrongChunkMeta:
    uid: int
    nbytes: int
    ref_count: int = 0
    last_used_tick: int = 0
    ram_handle: int | None = None
    vram_offset: int | None = None


@dataclass
class _StrongBranchState:
    window: list[int]
    current_step: int


class StrongHeuristicWindowManager(BaseWindowManager):
    """Industry strong baseline: RefCount DAG + Greedy Batch Order + Belady Eviction + First-Fit."""

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        super().__init__(hw=hw, window_size=window_size)
        self._branches: dict[int, _StrongBranchState] = {}
        self._next_branch_id: int = 0
        self._chunks: dict[int, _StrongChunkMeta] = {}
        self._next_uid: int = 1
        self._tick: int = 0
        self._vram_blocks: list[tuple[int, int, int]] = []  # sorted by offset: (offset, nbytes, uid)
        self._vram_used_bytes: int = 0

    def _get_branch(self, branch_id: int) -> _StrongBranchState:
        if branch_id not in self._branches:
            raise KeyError(f"Branch {branch_id} does not exist or has been pruned.")
        return self._branches[branch_id]

    def _release_zero_ref(self, candidate_uids: set[int]) -> None:
        removed_vram = False
        for uid in candidate_uids:
            meta = self._chunks.get(uid)
            if meta is None or meta.ref_count > 0:
                continue
            if meta.vram_offset is not None:
                self._vram_used_bytes -= meta.nbytes
                meta.vram_offset = None
                removed_vram = True
            if meta.ram_handle is not None:
                self.hw.ram_free(meta.ram_handle)
                meta.ram_handle = None
            del self._chunks[uid]

        if removed_vram:
            self._vram_blocks = [
                blk for blk in self._vram_blocks if blk[2] in self._chunks and self._chunks[blk[2]].vram_offset is not None
            ]

    def _evict_from_vram(self, uid: int) -> None:
        meta = self._chunks[uid]
        if meta.vram_offset is None:
            return
        if meta.ram_handle is None and meta.ref_count > 0:
            meta.ram_handle = self.hw.pcie_d2h(meta.vram_offset, meta.nbytes)
        self._vram_used_bytes -= meta.nbytes
        off = meta.vram_offset
        meta.vram_offset = None
        for i, blk in enumerate(self._vram_blocks):
            if blk[0] == off and blk[2] == uid:
                self._vram_blocks.pop(i)
                break

    def _insert_vram_block(self, offset: int, nbytes: int, uid: int) -> None:
        self._chunks[uid].vram_offset = offset
        self._vram_used_bytes += nbytes
        idx = 0
        while idx < len(self._vram_blocks) and self._vram_blocks[idx][0] < offset:
            idx += 1
        self._vram_blocks.insert(idx, (offset, nbytes, uid))

    def _find_first_fit(self, nbytes: int) -> int | None:
        cur = 0
        for off, nb, _uid in self._vram_blocks:
            if off - cur >= nbytes:
                return cur
            cur = off + nb
        if self.hw.vram_capacity_bytes - cur >= nbytes:
            return cur
        return None

    def _alloc_vram_space(self, nbytes: int) -> int:
        off = self._find_first_fit(nbytes)
        if off is not None:
            return off
        # Compact left when external fragmentation prevents First-Fit
        cur_pos = 0
        for idx, (old_off, nb, uid) in enumerate(self._vram_blocks):
            if old_off != cur_pos:
                self.hw.vram_memmove(old_off, cur_pos, nb)
                self._vram_blocks[idx] = (cur_pos, nb, uid)
                self._chunks[uid].vram_offset = cur_pos
            cur_pos += nb
        return cur_pos

    def _ingest_chunk(self, chunk: KVChunk) -> int:
        self._tick += 1
        nbytes = chunk.nbytes
        uid = self._next_uid
        self._next_uid += 1
        meta = _StrongChunkMeta(uid=uid, nbytes=nbytes, ref_count=1, last_used_tick=self._tick)
        self._chunks[uid] = meta

        # Evict LRU residents if needed to admit new chunk directly to VRAM (zero initial PCIe)
        if self.hw.vram_capacity_bytes - self._vram_used_bytes < nbytes:
            lru = sorted(
                self._vram_blocks,
                key=lambda blk: (self._chunks[blk[2]].ram_handle is None, self._chunks[blk[2]].last_used_tick),
            )
            for _off, _nb, ru in lru:
                if self.hw.vram_capacity_bytes - self._vram_used_bytes >= nbytes:
                    break
                self._evict_from_vram(ru)

        off = self._alloc_vram_space(nbytes)
        self.hw.ingest_to_vram(chunk, off)
        self._insert_vram_block(off, nbytes, uid)
        return uid

    def init_root(self, initial_chunk: KVChunk) -> int:
        uid = self._ingest_chunk(initial_chunk)
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _StrongBranchState(window=[uid], current_step=0)
        return bid

    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        new_uid = self._ingest_chunk(chunk)
        dropped: set[int] = set()
        state.window.append(new_uid)
        state.current_step += 1
        while len(state.window) > self.window_size:
            old_uid = state.window.pop(0)
            self._chunks[old_uid].ref_count -= 1
            dropped.add(old_uid)
        if dropped:
            self._release_zero_ref(dropped)

    def fork(self, src_branch_id: int) -> int:
        src = self._get_branch(src_branch_id)
        new_win = list(src.window)
        for uid in new_win:
            self._chunks[uid].ref_count += 1
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _StrongBranchState(window=new_win, current_step=src.current_step)
        return bid

    def prune(self, branch_id: int) -> None:
        state = self._get_branch(branch_id)
        dropped: set[int] = set()
        for uid in state.window:
            self._chunks[uid].ref_count -= 1
            dropped.add(uid)
        del self._branches[branch_id]
        if dropped:
            self._release_zero_ref(dropped)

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
            self._release_zero_ref(dropped)

    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        earliest = state.current_step - len(state.window) + 1
        if step_idx < earliest or step_idx > state.current_step:
            raise ValueError(
                f"step_idx={step_idx} out of retained window "
                f"[{earliest}, {state.current_step}] for branch {branch_id}."
            )
        pos = step_idx - earliest
        new_uid = self._ingest_chunk(new_chunk)
        old_uid = state.window[pos]
        state.window[pos] = new_uid
        self._chunks[old_uid].ref_count -= 1
        self._release_zero_ref({old_uid})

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
        for uid in seg:
            self._chunks[uid].ref_count += 1
        dst.window.extend(seg)
        dst.current_step += len(seg)

        dropped: set[int] = set()
        while len(dst.window) > self.window_size:
            old_uid = dst.window.pop(0)
            self._chunks[old_uid].ref_count -= 1
            dropped.add(old_uid)
        if dropped:
            self._release_zero_ref(dropped)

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

        # Greedy Nearest-Neighbor ordering maximizing byte overlap
        if m > 1:
            remaining = set(range(m))
            first = max(
                remaining,
                key=lambda i: sum(self._chunks[u].nbytes for u in (branch_sets[i] & initial_vram)),
            )
            order = [first]
            remaining.remove(first)
            cur_set = branch_sets[first]
            while remaining:
                nxt = max(
                    remaining,
                    key=lambda i: sum(self._chunks[u].nbytes for u in (branch_sets[i] & cur_set)),
                )
                order.append(nxt)
                remaining.remove(nxt)
                cur_set = branch_sets[nxt]
        else:
            order = [0]

        ordered_bids = [branch_ids[i] for i in order]
        ordered_sets = [branch_sets[i] for i in order]

        # Precompute next-use positions for Belady-style lookahead eviction
        appearances: dict[int, list[int]] = {}
        for t, st in enumerate(ordered_sets):
            for u in st:
                appearances.setdefault(u, []).append(t)

        ptr: dict[int, int] = {u: 0 for u in appearances}

        for t, bid in enumerate(ordered_bids):
            self._tick += 1
            req_set = ordered_sets[t]
            for u in req_set:
                self._chunks[u].last_used_tick = self._tick

            missing = [u for u in req_set if self._chunks[u].vram_offset is None]
            for u in missing:
                meta = self._chunks[u]
                nbytes = meta.nbytes
                if self.hw.vram_capacity_bytes - self._vram_used_bytes < nbytes:
                    # Belady farthest-next-use eviction (prefer already-backed chunks on ties)
                    candidates: list[tuple[int, int, int, int]] = []
                    for _off, _nb, ru in self._vram_blocks:
                        if ru in req_set:
                            continue
                        nxt_use = m + 1
                        app = appearances.get(ru)
                        if app is not None:
                            p = ptr[ru]
                            while p < len(app) and app[p] <= t:
                                p += 1
                            ptr[ru] = p
                            if p < len(app):
                                nxt_use = app[p]
                        # Sort descending by nxt_use (evict farthest first), then prefer backed (ram_handle is not None)
                        is_backed = 1 if self._chunks[ru].ram_handle is not None else 0
                        candidates.append((-nxt_use, -is_backed, self._chunks[ru].last_used_tick, ru))
                    candidates.sort()
                    for _nu, _bk, _tk, ru in candidates:
                        if self.hw.vram_capacity_bytes - self._vram_used_bytes >= nbytes:
                            break
                        self._evict_from_vram(ru)

                off = self._alloc_vram_space(nbytes)
                assert meta.ram_handle is not None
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
        return stats
