"""Naive Host-RAM baseline for two-tier nonlinear DAG window memory management.

Every branch maintains an independent copy of its active window in Host RAM.
`fork` and `splice` duplicate blocks into fresh RAM handles; `execute_batch`
streams each branch into VRAM from offset 0 in order without cross-branch reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


@dataclass
class _RAMChunkRef:
    ram_handle: int
    nbytes: int


@dataclass
class _BranchState:
    window: list[_RAMChunkRef]
    current_step: int


class NaiveLinearWindowManager(BaseWindowManager):
    """Naive baseline: independent Host RAM copies per branch, full H2D stream per execute_batch."""

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        super().__init__(hw=hw, window_size=window_size)
        self._branches: dict[int, _BranchState] = {}
        self._next_branch_id: int = 0

    def _get_branch(self, branch_id: int) -> _BranchState:
        if branch_id not in self._branches:
            raise KeyError(f"Branch {branch_id} does not exist or has been pruned.")
        return self._branches[branch_id]

    def _duplicate_ram_chunk(self, ref: _RAMChunkRef) -> _RAMChunkRef:
        """Duplicate a Host RAM block into a fresh independent handle using hardware primitives."""
        self.hw.pcie_h2d(ref.ram_handle, 0)
        new_handle = self.hw.pcie_d2h(0, ref.nbytes)
        return _RAMChunkRef(ram_handle=new_handle, nbytes=ref.nbytes)

    def init_root(self, initial_chunk: KVChunk) -> int:
        handle = self.hw.ingest_to_ram(initial_chunk)
        branch_id = self._next_branch_id
        self._next_branch_id += 1
        self._branches[branch_id] = _BranchState(
            window=[_RAMChunkRef(ram_handle=handle, nbytes=initial_chunk.nbytes)],
            current_step=0,
        )
        return branch_id

    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        handle = self.hw.ingest_to_ram(chunk)
        if len(state.window) >= self.window_size:
            evicted = state.window.pop(0)
            self.hw.ram_free(evicted.ram_handle)
        state.window.append(_RAMChunkRef(ram_handle=handle, nbytes=chunk.nbytes))
        state.current_step += 1

    def fork(self, src_branch_id: int) -> int:
        src_state = self._get_branch(src_branch_id)
        copied_window = [self._duplicate_ram_chunk(ref) for ref in src_state.window]
        new_branch_id = self._next_branch_id
        self._next_branch_id += 1
        self._branches[new_branch_id] = _BranchState(
            window=copied_window,
            current_step=src_state.current_step,
        )
        return new_branch_id

    def prune(self, branch_id: int) -> None:
        state = self._get_branch(branch_id)
        for ref in state.window:
            self.hw.ram_free(ref.ram_handle)
        del self._branches[branch_id]

    def rollback(self, branch_id: int, target_step: int) -> None:
        state = self._get_branch(branch_id)
        earliest_step = state.current_step - len(state.window) + 1
        if target_step < earliest_step or target_step > state.current_step:
            raise ValueError(
                f"target_step={target_step} out of retained window "
                f"[{earliest_step}, {state.current_step}] for branch {branch_id}."
            )
        keep_count = target_step - earliest_step + 1
        for dropped in state.window[keep_count:]:
            self.hw.ram_free(dropped.ram_handle)
        state.window = state.window[:keep_count]
        state.current_step = target_step

    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        state = self._get_branch(branch_id)
        earliest_step = state.current_step - len(state.window) + 1
        if step_idx < earliest_step or step_idx > state.current_step:
            raise ValueError(
                f"step_idx={step_idx} out of retained window "
                f"[{earliest_step}, {state.current_step}] for branch {branch_id}."
            )
        pos = step_idx - earliest_step
        new_handle = self.hw.ingest_to_ram(new_chunk)
        old_ref = state.window[pos]
        self.hw.ram_free(old_ref.ram_handle)
        state.window[pos] = _RAMChunkRef(ram_handle=new_handle, nbytes=new_chunk.nbytes)

    def splice(
        self,
        dst_branch_id: int,
        src_branch_id: int,
        start_step: int,
        end_step: int,
    ) -> None:
        dst_state = self._get_branch(dst_branch_id)
        src_state = self._get_branch(src_branch_id)
        src_earliest = src_state.current_step - len(src_state.window) + 1
        if start_step < src_earliest or end_step < start_step or end_step > src_state.current_step + 1:
            raise ValueError(
                f"splice range [{start_step}, {end_step}) out of retained window "
                f"[{src_earliest}, {src_state.current_step + 1}) for src branch {src_branch_id}."
            )
        if start_step == end_step:
            return

        # Snapshot source slice first to safely handle self-splice (dst == src)
        src_start_pos = start_step - src_earliest
        src_end_pos = end_step - src_earliest
        src_snapshot = list(src_state.window[src_start_pos:src_end_pos])
        duplicated = [self._duplicate_ram_chunk(ref) for ref in src_snapshot]

        dst_state.window.extend(duplicated)
        dst_state.current_step += len(duplicated)
        while len(dst_state.window) > self.window_size:
            evicted = dst_state.window.pop(0)
            self.hw.ram_free(evicted.ram_handle)

    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        for bid in branch_ids:
            self._get_branch(bid)

        for bid in branch_ids:
            state = self._branches[bid]
            offset = 0
            slices: list[VRAMSlice] = []
            for ref in state.window:
                self.hw.pcie_h2d(ref.ram_handle, offset)
                slices.append(VRAMSlice(offset=offset, nbytes=ref.nbytes))
                offset += ref.nbytes
            consumer_fn(bid, slices)

    def get_stats(self) -> dict[str, Any]:
        stats = self.hw.get_hw_stats()
        stats["active_branches"] = len(self._branches)
        stats["window_size"] = self.window_size
        return stats
