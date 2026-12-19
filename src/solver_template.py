"""Deterministic pure-Python heuristic solver (`MyNonlinearMemoryManager`).

This module serves as the deterministic heuristic reference implementation imported
by `src/benchmark.py` (`--solver custom`) and `tests/conftest.py`. The neural
distillation exploration solver is preserved separately in
`my_solver_backup/solver_v2.py`.

Core components:
1. Deferred Reference-Counted DAG Windows with Pre-Release:
   - Exact logical timeline tracking (`init_root`, `append_chunk`, `fork`, `prune`,
     `rollback`, variable-size `patch_chunk`, cross/self `splice`).
   - Pre-releases dying chunks before ingesting replacements in `append_chunk` and
     `patch_chunk`, reclaiming VRAM holes immediately without unnecessary D2H.

2. Latency-Aware Online Ingestion (Lazy Single-D2H Backup):
   - Precomputes exact hardware PCIe time `pcie_latency_us + nbytes / (bw * 1e3)`
     per chunk.
   - Admits new chunks to VRAM directly when free space exists, or when the expected
     eviction cost of resident victims is strictly lower than direct `ingest_to_ram`.

3. Deterministic Batch Scheduler (`execute_batch`):
   - Inverted-index construction of the exact PCIe-time overlap matrix (skipping
     universal root chunks shared by all branches).
   - Greedy Nearest-Neighbor seeded deterministic 2-opt Longest Hamiltonian Path
     starting from the current VRAM resident set.
   - Unified Lookahead Space-Time Cost-Density Eviction: combines Belady next-use
     distance, chunk byte size, and unbacked D2H protection into a single per-step
     batch eviction pass.

4. Best-Fit Decreasing (BFD) VRAM Allocator with Min-Copy Local Compaction:
   - Allocates missing chunks in descending size order using Exact-Fit / Best-Fit
     to preserve large contiguous holes and avoid fragmentation.
   - Falls back to sliding-window minimum-copy local compaction only when external
     fragmentation prevents placement, keeping VRAM Write Amplification low
     while guaranteeing Zero-OOM.
"""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Callable

from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


class _ChunkMeta:
    __slots__ = (
        "uid",
        "nbytes",
        "pcie_us",
        "ref_count",
        "last_used_tick",
        "ram_handle",
        "vram_offset",
    )

    def __init__(self, uid: int, nbytes: int, pcie_us: float, tick: int) -> None:
        self.uid: int = uid
        self.nbytes: int = nbytes
        self.pcie_us: float = pcie_us
        self.ref_count: int = 1
        self.last_used_tick: int = tick
        self.ram_handle: int | None = None
        self.vram_offset: int | None = None


class _BranchState:
    __slots__ = ("window", "current_step")

    def __init__(self, window: list[int], current_step: int) -> None:
        self.window: list[int] = window
        self.current_step: int = current_step


class MyNonlinearMemoryManager(BaseWindowManager):
    """Deterministic pure-Python heuristic two-tier nonlinear DAG window memory manager."""

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        super().__init__(hw=hw, window_size=window_size)
        self._branches: dict[int, _BranchState] = {}
        self._next_branch_id: int = 0

        self._chunks: dict[int, _ChunkMeta] = {}
        self._next_uid: int = 1
        self._tick: int = 0

        # Physical VRAM resident list kept sorted by offset: (offset, nbytes, uid)
        self._vram_blocks: list[tuple[int, int, int]] = []
        self._vram_used_bytes: int = 0

        # Cache hardware timing constants for fast arithmetic
        self._vram_cap: int = hw.vram_capacity_bytes
        self._pcie_lat: float = hw.pcie_latency_us
        self._inv_pcie_bw: float = 1.0 / (hw.pcie_bandwidth_gbps * 1e3)

    # ------------------------------------------------------------------
    # Internal helpers: DAG lookup & reclamation
    # ------------------------------------------------------------------

    def _get_branch(self, branch_id: int) -> _BranchState:
        state = self._branches.get(branch_id)
        if state is None:
            raise KeyError(f"Branch {branch_id} does not exist or has been pruned.")
        return state

    def _release_single_if_dead(self, uid: int) -> None:
        meta = self._chunks.get(uid)
        if meta is None or meta.ref_count > 0:
            return
        if meta.vram_offset is not None:
            off = meta.vram_offset
            self._vram_used_bytes -= meta.nbytes
            meta.vram_offset = None
            blocks = self._vram_blocks
            idx = bisect_left(blocks, (off, 0, 0))
            if idx < len(blocks) and blocks[idx][0] == off:
                blocks.pop(idx)
        if meta.ram_handle is not None:
            self.hw.ram_free(meta.ram_handle)
            meta.ram_handle = None
        del self._chunks[uid]

    def _release_zero_ref_chunks(self, candidate_uids: set[int]) -> None:
        chunks = self._chunks
        hw_ram_free = self.hw.ram_free
        removed_vram = False
        for uid in candidate_uids:
            meta = chunks.get(uid)
            if meta is None or meta.ref_count > 0:
                continue
            if meta.vram_offset is not None:
                self._vram_used_bytes -= meta.nbytes
                meta.vram_offset = None
                removed_vram = True
            if meta.ram_handle is not None:
                hw_ram_free(meta.ram_handle)
                meta.ram_handle = None
            del chunks[uid]

        if removed_vram:
            self._vram_blocks = [
                blk
                for blk in self._vram_blocks
                if blk[2] in chunks and chunks[blk[2]].vram_offset is not None
            ]

    # ------------------------------------------------------------------
    # Physical VRAM allocation & min-copy local compaction
    # ------------------------------------------------------------------

    def _insert_vram_block(self, offset: int, nbytes: int, uid: int) -> None:
        self._chunks[uid].vram_offset = offset
        self._vram_used_bytes += nbytes
        blocks = self._vram_blocks
        idx = bisect_left(blocks, (offset, 0, 0))
        blocks.insert(idx, (offset, nbytes, uid))

    def _find_best_fit(self, nbytes: int) -> int | None:
        """Return offset of the tightest contiguous hole >= nbytes (Exact-Fit fast exit)."""
        cur = 0
        best_off: int | None = None
        best_gap = self._vram_cap + 1
        for off, nb, _uid in self._vram_blocks:
            gap = off - cur
            if gap >= nbytes:
                if gap == nbytes:
                    return cur
                if gap < best_gap:
                    best_gap = gap
                    best_off = cur
            cur = off + nb
        tail = self._vram_cap - cur
        if tail >= nbytes and tail < best_gap:
            return cur
        return best_off

    def _alloc_vram_space(self, nbytes: int) -> int:
        """Allocate contiguous `nbytes` in VRAM using Best-Fit + min-copy local compaction."""
        off = self._find_best_fit(nbytes)
        if off is not None:
            return off

        # External fragmentation: run sliding-window minimum-copy local compaction
        cap = self._vram_cap
        blocks = self._vram_blocks
        k = len(blocks)
        if k == 0:
            return 0

        pref = [0] * (k + 1)
        acc = 0
        for idx in range(k):
            acc += blocks[idx][1]
            pref[idx + 1] = acc

        best_cost = cap + 1
        best_i = 0
        best_j = k - 1
        j = 0
        for i in range(k):
            left_bound = 0 if i == 0 else (blocks[i - 1][0] + blocks[i - 1][1])
            # If blocks[i] is already flush with left_bound, moving [i..j] wouldn't move i;
            # starting at i+1 strictly dominates (unless i == k-1).
            if blocks[i][0] == left_bound and i + 1 < k:
                continue
            if j < i:
                j = i
            while j < k:
                right_bound = cap if j == k - 1 else blocks[j + 1][0]
                occ = pref[j + 1] - pref[i]
                if (right_bound - left_bound) - occ >= nbytes:
                    if occ < best_cost:
                        best_cost = occ
                        best_i = i
                        best_j = j
                    break
                j += 1

        # Compact [best_i .. best_j] tightly to left_bound
        cur_pos = 0 if best_i == 0 else (blocks[best_i - 1][0] + blocks[best_i - 1][1])
        chunks = self._chunks
        memmove = self.hw.vram_memmove
        for idx in range(best_i, best_j + 1):
            old_off, nb, uid = blocks[idx]
            if old_off != cur_pos:
                memmove(old_off, cur_pos, nb)
                blocks[idx] = (cur_pos, nb, uid)
                chunks[uid].vram_offset = cur_pos
            cur_pos += nb
        return cur_pos

    # ------------------------------------------------------------------
    # Online chunk ingestion (lazy single D2H + microsecond value check)
    # ------------------------------------------------------------------

    def _ingest_new_chunk(self, chunk: KVChunk) -> int:
        self._tick += 1
        nbytes = chunk.nbytes
        pcie_us = self._pcie_lat + nbytes * self._inv_pcie_bw

        uid = self._next_uid
        self._next_uid += 1
        meta = _ChunkMeta(uid=uid, nbytes=nbytes, pcie_us=pcie_us, tick=self._tick)
        self._chunks[uid] = meta

        free_total = self._vram_cap - self._vram_used_bytes
        if free_total >= nbytes:
            off = self._alloc_vram_space(nbytes)
            self.hw.ingest_to_vram(chunk, off)
            self._insert_vram_block(off, nbytes, uid)
            return uid

        # Compare expected eviction cost of lowest-density residents vs direct ingest_to_ram
        chunks = self._chunks
        cur_tick = self._tick
        # Score = expected PCIe cost if evicted / nbytes
        # Backed residents have 0 immediate D2H cost; unbacked residents pay full pcie_us D2H
        residents: list[tuple[float, float, int, int]] = []
        for _off, nb, ru in self._vram_blocks:
            rm = chunks[ru]
            rc = rm.ref_count
            reuse_w = 0.55 + 0.12 * (rc if rc < 6 else 6)
            # Slight recency bias so older residents are preferred victims
            age = cur_tick - rm.last_used_tick
            if age > 32:
                reuse_w *= 0.85
            d2h_cost = rm.pcie_us if rm.ram_handle is None else 0.0
            evict_cost = d2h_cost + reuse_w * rm.pcie_us
            residents.append((evict_cost / nb, evict_cost, nb, ru))

        residents.sort()

        evict_uids: list[int] = []
        evict_cost_sum = 0.0
        gained = free_total
        for _dens, cost, nb, ru in residents:
            evict_uids.append(ru)
            evict_cost_sum += cost
            gained += nb
            if gained >= nbytes:
                break

        # Direct ingest_to_ram costs 1 D2H now + ~0.65 expected H2D later
        direct_ram_cost = 1.65 * pcie_us

        if gained >= nbytes:
            # Backward overshoot trim: drop unnecessary higher-cost victims if still >= nbytes
            overshoot = gained - nbytes
            if overshoot > 0 and len(evict_uids) > 1:
                trimmed: list[int] = []
                for idx in range(len(evict_uids) - 1, -1, -1):
                    _dens, cost, nb, ru = residents[idx]
                    if nb <= overshoot:
                        overshoot -= nb
                        evict_cost_sum -= cost
                    else:
                        trimmed.append(ru)
                evict_uids = trimmed

        # Compare value density (amortizing freed overshoot space that future small chunks can reuse)
        evicted_bytes = gained - free_total
        # Effective cost attributable to the `nbytes` actually consumed by the new chunk:
        # When evicting a large chunk (e.g. 64KB) for a small chunk (e.g. 16KB), the leftover
        # free space (48KB) stays available in VRAM for subsequent chunks.
        needed_from_evict = nbytes - free_total
        if evicted_bytes > needed_from_evict and evicted_bytes > 0:
            # Credit 75% of the proportional leftover space
            eff_evict_cost = evict_cost_sum * (
                0.25 + 0.75 * (needed_from_evict / evicted_bytes)
            )
        else:
            eff_evict_cost = evict_cost_sum

        if gained >= nbytes and eff_evict_cost < direct_ram_cost:
            hw_d2h = self.hw.pcie_d2h
            for ru in evict_uids:
                rm = chunks[ru]
                if rm.vram_offset is not None:
                    if rm.ram_handle is None and rm.ref_count > 0:
                        rm.ram_handle = hw_d2h(rm.vram_offset, rm.nbytes)
                    self._vram_used_bytes -= rm.nbytes
                    rm.vram_offset = None
            self._vram_blocks = [
                blk for blk in self._vram_blocks if chunks[blk[2]].vram_offset is not None
            ]
            off = self._alloc_vram_space(nbytes)
            self.hw.ingest_to_vram(chunk, off)
            self._insert_vram_block(off, nbytes, uid)
        else:
            meta.ram_handle = self.hw.ingest_to_ram(chunk)

        return uid

    # ------------------------------------------------------------------
    # BaseWindowManager timeline operations
    # ------------------------------------------------------------------

    def init_root(self, initial_chunk: KVChunk) -> int:
        uid = self._ingest_new_chunk(initial_chunk)
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _BranchState(window=[uid], current_step=0)
        return bid

    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        # Pre-release the oldest chunk if window is already full so its VRAM hole can be reused
        if len(state.window) >= self.window_size:
            old_uid = state.window.pop(0)
            self._chunks[old_uid].ref_count -= 1
            self._release_single_if_dead(old_uid)
        new_uid = self._ingest_new_chunk(chunk)
        state.window.append(new_uid)
        state.current_step += 1

    def fork(self, src_branch_id: int) -> int:
        src = self._get_branch(src_branch_id)
        new_window = list(src.window)
        chunks = self._chunks
        for uid in new_window:
            chunks[uid].ref_count += 1
        bid = self._next_branch_id
        self._next_branch_id += 1
        self._branches[bid] = _BranchState(window=new_window, current_step=src.current_step)
        return bid

    def prune(self, branch_id: int) -> None:
        state = self._get_branch(branch_id)
        chunks = self._chunks
        dropped: set[int] = set()
        for uid in state.window:
            chunks[uid].ref_count -= 1
            dropped.add(uid)
        del self._branches[branch_id]
        if dropped:
            self._release_zero_ref_chunks(dropped)

    def rollback(self, branch_id: int, target_step: int) -> None:
        state = self._get_branch(branch_id)
        earliest = state.current_step - len(state.window) + 1
        if target_step < earliest or target_step > state.current_step:
            raise ValueError(
                f"target_step={target_step} out of retained window "
                f"[{earliest}, {state.current_step}] for branch {branch_id}."
            )
        keep_count = target_step - earliest + 1
        chunks = self._chunks
        dropped: set[int] = set()
        for uid in state.window[keep_count:]:
            chunks[uid].ref_count -= 1
            dropped.add(uid)
        state.window = state.window[:keep_count]
        state.current_step = target_step
        if dropped:
            self._release_zero_ref_chunks(dropped)

    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        earliest = state.current_step - len(state.window) + 1
        if step_idx < earliest or step_idx > state.current_step:
            raise ValueError(
                f"step_idx={step_idx} out of retained window "
                f"[{earliest}, {state.current_step}] for branch {branch_id}."
            )
        pos = step_idx - earliest
        old_uid = state.window[pos]
        # Pre-release replaced chunk if it is uniquely owned by this branch
        self._chunks[old_uid].ref_count -= 1
        self._release_single_if_dead(old_uid)
        new_uid = self._ingest_new_chunk(new_chunk)
        state.window[pos] = new_uid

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

        # Atomic pre-state snapshot (exact for dst == src self-splice)
        seg = src.window[start_step - src_earliest : end_step - src_earliest]
        chunks = self._chunks
        for uid in seg:
            chunks[uid].ref_count += 1

        dst.window.extend(seg)
        dst.current_step += len(seg)

        excess = len(dst.window) - self.window_size
        if excess > 0:
            dropped: set[int] = set()
            for uid in dst.window[:excess]:
                chunks[uid].ref_count -= 1
                dropped.add(uid)
            del dst.window[:excess]
            self._release_zero_ref_chunks(dropped)

    # ------------------------------------------------------------------
    # Ultra-fast batch ordering: Inverted Index + Greedy NN + 2-opt
    # ------------------------------------------------------------------

    def _order_batch(
        self,
        branch_sets: list[set[int]],
    ) -> list[int]:
        m = len(branch_sets)
        if m <= 1:
            return list(range(m))

        chunks = self._chunks
        # Build inverted index: chunk_uid -> list of branch indices in this batch
        chunk_to_branches: dict[int, list[int]] = {}
        for i, st in enumerate(branch_sets):
            for u in st:
                lst = chunk_to_branches.get(u)
                if lst is None:
                    chunk_to_branches[u] = [i]
                else:
                    lst.append(i)

        # Exact PCIe-time weighted overlap matrix + start weights from current VRAM
        w_mat: list[list[float]] = [[0.0] * m for _ in range(m)]
        start_w: list[float] = [0.0] * m

        for u, blist in chunk_to_branches.items():
            meta = chunks[u]
            w_val = meta.pcie_us
            if meta.vram_offset is not None:
                for b_idx in blist:
                    start_w[b_idx] += w_val
            k = len(blist)
            # Skip chunks in only 1 branch (no pair) or all m branches (constant offset)
            if 1 < k < m:
                for a_pos in range(k - 1):
                    bi = blist[a_pos]
                    row_i = w_mat[bi]
                    for b_pos in range(a_pos + 1, k):
                        bj = blist[b_pos]
                        row_i[bj] += w_val
                        w_mat[bj][bi] += w_val

        # Step 1: Greedy Nearest-Neighbor + 2-opt + 1-node relocate
        def _build_and_improve(seed_node: int) -> tuple[float, list[int]]:
            unvisited = set(range(m))
            order = [seed_node]
            unvisited.remove(seed_node)
            cur = seed_node
            while unvisited:
                row = w_mat[cur]
                nxt = max(unvisited, key=row.__getitem__)
                order.append(nxt)
                unvisited.remove(nxt)
                cur = nxt

            # Deterministic 2-opt
            if m >= 3:
                for _pass in range(4):
                    improved = False
                    for i in range(m - 1):
                        oi = order[i]
                        oi_prev = order[i - 1] if i > 0 else -1
                        old_left = start_w[oi] if i == 0 else w_mat[oi_prev][oi]
                        for j in range(i + 1, m):
                            oj = order[j]
                            new_left = start_w[oj] if i == 0 else w_mat[oi_prev][oj]
                            if j < m - 1:
                                oj_next = order[j + 1]
                                delta = (new_left + w_mat[oi][oj_next]) - (
                                    old_left + w_mat[oj][oj_next]
                                )
                            else:
                                delta = new_left - old_left
                            if delta > 1e-6:
                                order[i : j + 1] = order[i : j + 1][::-1]
                                oi = order[i]
                                old_left = start_w[oi] if i == 0 else w_mat[oi_prev][oi]
                                improved = True
                    if not improved:
                        break

                # Deterministic 1-node relocate (Or-opt-1, single fast pass)
                for i in range(m):
                    u = order[i]
                    if i == 0:
                        rem_old = start_w[u] + w_mat[u][order[1]]
                        rem_new = start_w[order[1]]
                    elif i == m - 1:
                        rem_old = w_mat[order[i - 1]][u]
                        rem_new = 0.0
                    else:
                        rem_old = w_mat[order[i - 1]][u] + w_mat[u][order[i + 1]]
                        rem_new = w_mat[order[i - 1]][order[i + 1]]
                    rem_delta = rem_new - rem_old
                    row_u = w_mat[u]

                    best_j = -1
                    best_delta = 1e-6
                    for j in range(m):
                        if j == i or j == i + 1:
                            continue
                        if j == 0:
                            ins_delta = start_w[u] + row_u[order[0]] - start_w[order[0]]
                        else:
                            prev_n = order[j - 1]
                            next_n = order[j]
                            ins_delta = (
                                w_mat[prev_n][u] + row_u[next_n] - w_mat[prev_n][next_n]
                            )
                        tot = rem_delta + ins_delta
                        if tot > best_delta:
                            best_delta = tot
                            best_j = j
                    if i != m - 1:
                        tot = rem_delta + w_mat[order[m - 1]][u]
                        if tot > best_delta:
                            best_delta = tot
                            best_j = m

                    if best_j != -1:
                        node = order.pop(i)
                        if best_j > i:
                            best_j -= 1
                        order.insert(best_j, node)
                        break

            total_w = start_w[order[0]]
            for idx in range(m - 1):
                total_w += w_mat[order[idx]][order[idx + 1]]
            return total_w, order

        # Single best seed by initial VRAM overlap + 2-opt + 1-node relocate (fast & deterministic)
        best_seed = max(range(m), key=start_w.__getitem__)
        _, best_order = _build_and_improve(best_seed)
        return best_order

    # ------------------------------------------------------------------
    # Batch execution: Unified Lookahead Eviction + BFD Allocation
    # ------------------------------------------------------------------

    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        branches = self._branches
        for bid in branch_ids:
            if bid not in branches:
                raise KeyError(f"Branch {bid} does not exist or has been pruned.")
        if not branch_ids:
            return

        m = len(branch_ids)
        branch_sets = [set(branches[bid].window) for bid in branch_ids]

        perm = self._order_batch(branch_sets)
        ordered_bids = [branch_ids[i] for i in perm]
        ordered_sets = [branch_sets[i] for i in perm]

        # Precompute exact per-step slack capacity cap[t] = vram_cap - sum(branch t)
        chunks = self._chunks
        vram_cap = self._vram_cap
        cap: list[int] = [0] * m
        appearances: dict[int, list[int]] = {}
        for t, st in enumerate(ordered_sets):
            b_bytes = 0
            for u in st:
                b_bytes += chunks[u].nbytes
                lst = appearances.get(u)
                if lst is None:
                    appearances[u] = [t]
                else:
                    lst.append(t)
            cap[t] = vram_cap - b_bytes

        # ------------------------------------------------------------------
        # Fast Unified Analytic C1 + C2 Global Retention Planner (~40-80 us/batch)
        # ------------------------------------------------------------------
        # Item tuple: (-score, kind, aux, nb, u, payload)
        #   Using negative score + numeric prefix allows C-level list.sort() without lambda.
        #   kind == 0 -> interval: aux = l, payload = r
        #   kind == 1 -> lock:     aux = 0, payload = zpos (list[int])
        plan_items: list[tuple[float, int, int, int, int, Any]] = []
        own_iv_cnt: dict[int, int] = {}

        for u, ps in appearances.items():
            meta = chunks[u]
            nb = meta.nbytes
            pcie_us = meta.pcie_us
            cnt = 0
            # Initial-VRAM interval [0 .. ps[0]-1]
            if meta.vram_offset is not None and ps[0] >= 1:
                r = ps[0] - 1
                ok = True
                for k in range(r + 1):
                    if cap[k] < nb:
                        ok = False
                        break
                if ok:
                    plan_items.append((-pcie_us / (nb * (r + 1)), 0, 0, nb, u, r))
                    cnt += 1
            # Inter-occurrence intervals [a+1 .. b-1]
            plen = len(ps)
            if plen > 1:
                for idx in range(plen - 1):
                    a = ps[idx]
                    b = ps[idx + 1]
                    if b - a > 1:
                        l = a + 1
                        r = b - 1
                        ok = True
                        for k in range(l, r + 1):
                            if cap[k] < nb:
                                ok = False
                                break
                        if ok:
                            plan_items.append((-pcie_us / (nb * (r - l + 1)), 0, l, nb, u, r))
                            cnt += 1
            if cnt:
                own_iv_cnt[u] = cnt

        # Add C2 full-batch lock candidates for unbacked VRAM residents
        for _off, nb, u in self._vram_blocks:
            meta = chunks[u]
            if meta.ram_handle is not None:
                continue
            ps = appearances.get(u)
            zpos: list[int] = []
            ok = True
            if ps is None:
                for k in range(m):
                    if cap[k] < nb:
                        ok = False
                        break
                    zpos.append(k)
            else:
                pi = 0
                plen = len(ps)
                for k in range(m):
                    if pi < plen and ps[pi] == k:
                        pi += 1
                        continue
                    if cap[k] < nb:
                        ok = False
                        break
                    zpos.append(k)
            if ok and zpos:
                total_gain = meta.pcie_us * (1.0 + own_iv_cnt.get(u, 0))
                plan_items.append((-total_gain / (nb * len(zpos)), 1, 0, nb, u, zpos))

        rem_cap = list(cap)
        protected: list[set[int]] = [set(st) for st in ordered_sets]
        locked_uids: set[int] = set()

        if plan_items:
            plan_items.sort()
            for _neg_sc, kind, aux, nb, u, payload in plan_items:
                if u in locked_uids:
                    continue
                if kind == 0:
                    l = aux
                    r = payload
                    ok = True
                    for k in range(l, r + 1):
                        if rem_cap[k] < nb:
                            ok = False
                            break
                    if ok:
                        for k in range(l, r + 1):
                            rem_cap[k] -= nb
                            protected[k].add(u)
                else:
                    zpos = payload
                    need_pos = [k for k in zpos if u not in protected[k]]
                    if not need_pos:
                        locked_uids.add(u)
                        continue
                    ok = True
                    for k in need_pos:
                        if rem_cap[k] < nb:
                            ok = False
                            break
                    if ok:
                        for k in need_pos:
                            rem_cap[k] -= nb
                            protected[k].add(u)
                        locked_uids.add(u)

        hw_d2h = self.hw.pcie_d2h
        hw_h2d = self.hw.pcie_h2d

        for t, bid in enumerate(ordered_bids):
            self._tick += 1
            cur_tick = self._tick
            req_set = ordered_sets[t]
            prot_set = protected[t]

            missing: list[tuple[int, int]] = []  # (-nbytes, uid) for C-level sort
            need_bytes = 0
            for u in req_set:
                meta = chunks[u]
                meta.last_used_tick = cur_tick
                if meta.vram_offset is None:
                    nb = meta.nbytes
                    missing.append((-nb, u))
                    need_bytes += nb

            if missing:
                free_bytes = vram_cap - self._vram_used_bytes
                if free_bytes < need_bytes:
                    # Tier 0: unprotected & already backed (zero D2H, zero planned H2D loss)
                    # Tier 1: unprotected & unbacked (lowest pcie_us/nb first)
                    # Tier 2: safety fallback (non-required protected, guarantees Zero-OOM)
                    t0_victims: list[tuple[int, int, int]] = []  # (-off, nb, ru)
                    t1_victims: list[tuple[float, int, int]] = []  # (pcie_us/nb, nb, ru)
                    t0_bytes = 0

                    for off, nb, ru in self._vram_blocks:
                        if ru in prot_set:
                            continue
                        rm = chunks[ru]
                        if rm.ram_handle is not None:
                            t0_victims.append((-off, nb, ru))
                            t0_bytes += nb
                        else:
                            t1_victims.append((rm.pcie_us / nb, nb, ru))

                    evicted_any = False
                    if t0_victims:
                        if free_bytes + t0_bytes <= need_bytes:
                            for _k, nb, ru in t0_victims:
                                self._vram_used_bytes -= nb
                                chunks[ru].vram_offset = None
                                free_bytes += nb
                            evicted_any = True
                        else:
                            t0_victims.sort()
                            for _k, nb, ru in t0_victims:
                                self._vram_used_bytes -= nb
                                chunks[ru].vram_offset = None
                                free_bytes += nb
                                evicted_any = True
                                if free_bytes >= need_bytes:
                                    break

                    if free_bytes < need_bytes and t1_victims:
                        t1_victims.sort()
                        chosen_t1: list[tuple[int, int]] = []
                        gained = free_bytes
                        for _sc, nb, ru in t1_victims:
                            chosen_t1.append((nb, ru))
                            gained += nb
                            if gained >= need_bytes:
                                break
                        overshoot = gained - need_bytes
                        if overshoot > 0 and len(chosen_t1) > 1:
                            kept: list[tuple[int, int]] = []
                            for idx in range(len(chosen_t1) - 1, -1, -1):
                                nb, ru = chosen_t1[idx]
                                if nb <= overshoot:
                                    overshoot -= nb
                                else:
                                    kept.append((nb, ru))
                            chosen_t1 = kept
                        for nb, ru in chosen_t1:
                            rm = chunks[ru]
                            if rm.ram_handle is None and rm.ref_count > 0:
                                rm.ram_handle = hw_d2h(rm.vram_offset, nb)  # type: ignore[arg-type]
                            self._vram_used_bytes -= nb
                            rm.vram_offset = None
                            free_bytes += nb
                            evicted_any = True

                    # Safety fallback (should rarely trigger since rem_cap was verified)
                    if free_bytes < need_bytes:
                        fallback: list[tuple[float, int, int]] = []
                        for _off, nb, ru in self._vram_blocks:
                            if ru in req_set:
                                continue
                            rm = chunks[ru]
                            if rm.vram_offset is None:
                                continue
                            sc = (rm.pcie_us * (2.0 if rm.ram_handle is None else 1.0)) / nb
                            fallback.append((sc, nb, ru))
                        fallback.sort()
                        for _sc, nb, ru in fallback:
                            rm = chunks[ru]
                            if rm.ram_handle is None and rm.ref_count > 0:
                                rm.ram_handle = hw_d2h(rm.vram_offset, nb)  # type: ignore[arg-type]
                            self._vram_used_bytes -= nb
                            rm.vram_offset = None
                            free_bytes += nb
                            evicted_any = True
                            if free_bytes >= need_bytes:
                                break

                    if evicted_any:
                        self._vram_blocks = [
                            blk for blk in self._vram_blocks if chunks[blk[2]].vram_offset is not None
                        ]

                # Best-Fit Decreasing (BFD): place largest missing chunks first
                if len(missing) > 1:
                    missing.sort()

                for neg_nb, u in missing:
                    meta = chunks[u]
                    nb = -neg_nb
                    off = self._alloc_vram_space(nb)
                    assert meta.ram_handle is not None, f"Missing chunk {u} has no Host RAM backup!"
                    hw_h2d(meta.ram_handle, off)
                    self._insert_vram_block(off, nb, u)

            slices = [
                VRAMSlice(chunks[u].vram_offset, chunks[u].nbytes)  # type: ignore[arg-type]
                for u in branches[bid].window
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
