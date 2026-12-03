"""Blank solver template for implementing a custom two-tier nonlinear DAG memory manager.

Implement `MyNonlinearMemoryManager` using only the public hardware primitives exposed by
`self.hw` (`HardwareSimulator`) while strictly satisfying the `BaseWindowManager` contract:
    - Zero OOM whenever every single branch's active window fits within `hw.vram_capacity_bytes`.
    - Strict cross-branch write isolation across `fork`, `append_chunk`, `rollback`,
      `patch_chunk`, `splice` (including self-splice), and `prune`.
    - Exact VRAM byte materialization for every branch passed to `execute_batch`.
"""

from __future__ import annotations

from typing import Any, Callable

from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


class MyNonlinearMemoryManager(BaseWindowManager):
    """Custom two-tier nonlinear DAG window memory manager (to be implemented)."""

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        """Initialize the manager bound to `hw` with per-branch attention limit `window_size`."""
        super().__init__(hw=hw, window_size=window_size)
        raise NotImplementedError

    def init_root(self, initial_chunk: KVChunk) -> int:
        """Create the initial branch at logical step 0 with `initial_chunk` and return its `branch_id`."""
        raise NotImplementedError

    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        """Append `chunk` to `branch_id`, advancing its logical step by 1 and enforcing `window_size`."""
        raise NotImplementedError

    def fork(self, src_branch_id: int) -> int:
        """Fork an independent branch from `src_branch_id` and return the new `branch_id`."""
        raise NotImplementedError

    def prune(self, branch_id: int) -> None:
        """Destroy `branch_id` and release any VRAM/RAM resources no longer needed."""
        raise NotImplementedError

    def rollback(self, branch_id: int, target_step: int) -> None:
        """Revert `branch_id` to retained logical step `target_step` (inclusive)."""
        raise NotImplementedError

    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        """Replace retained step `step_idx` of `branch_id` with variable-sized `new_chunk` without affecting other branches."""
        raise NotImplementedError

    def splice(
        self,
        dst_branch_id: int,
        src_branch_id: int,
        start_step: int,
        end_step: int,
    ) -> None:
        """Append retained slice `[start_step, end_step)` of `src_branch_id` to `dst_branch_id` (supporting self-splice)."""
        raise NotImplementedError

    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        """Ensure each branch in `branch_ids` has its complete active window resident in VRAM and invoke `consumer_fn(bid, slices)` once per branch."""
        raise NotImplementedError

    def get_stats(self) -> dict[str, Any]:
        """Return a stats dictionary including `active_branches`, `window_size`, and hardware telemetry."""
        raise NotImplementedError
