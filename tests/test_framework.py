"""Unit tests for the upgraded two-tier variable-size nonlinear DAG memory management framework.

Run against the naive baseline (default):
    pytest -v nonlinear_wm_memory/tests/test_framework.py

Run against your custom solver (`MyNonlinearMemoryManager`):
    pytest -v --solver custom nonlinear_wm_memory/tests/test_framework.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Callable

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.hardware import HardwareSimulator
from src.interfaces import (
    BaseWindowManager,
    InvalidRAMHandleError,
    KVChunk,
    RAMCapacityExceededError,
    VRAMOutOfBoundsError,
    VRAMSlice,
    compute_bytes_digest,
)
from src.inspect_train import analyze_train_workload
from src.solver_template import MyNonlinearMemoryManager
from src.verifier import run_workload_with_verification
from src.video_model_hook import run_demo
from src.workloads import get_all_workloads, get_test_workloads, get_train_workloads


def _assert_batch_matches(
    mgr: BaseWindowManager,
    hw: HardwareSimulator,
    expected_by_branch: dict[int, list[KVChunk]],
) -> None:
    """Execute a batch over `expected_by_branch.keys()` and verify exact VRAM bytes."""
    seen: set[int] = set()

    def _consumer(bid: int, slices: list[VRAMSlice]) -> None:
        assert bid in expected_by_branch
        assert bid not in seen, f"Duplicate consumption of branch {bid}"
        seen.add(bid)
        expected = expected_by_branch[bid]
        assert len(slices) == len(expected)
        for slc, exp_chunk in zip(slices, expected):
            assert slc.nbytes == exp_chunk.nbytes
            raw = hw.read_vram_raw(slc.offset, slc.nbytes)
            assert compute_bytes_digest(raw) == compute_bytes_digest(exp_chunk._payload)

    mgr.execute_batch(list(expected_by_branch.keys()), _consumer)
    assert seen == set(expected_by_branch.keys())


def test_hardware_simulator_primitives_and_bounds() -> None:
    hw = HardwareSimulator(vram_capacity_bytes=64, ram_capacity_bytes=128)
    c1 = KVChunk.create(chunk_id=1, nbytes=16)
    c2 = KVChunk.create(chunk_id=2, nbytes=32)

    # Direct ingest to VRAM & raw readback
    hw.ingest_to_vram(c1, vram_offset=0)
    assert hw.read_vram_raw(0, 16) == c1._payload
    assert hw.pcie_h2d_bytes == 0
    assert hw.pcie_d2h_bytes == 0
    assert hw.vram_internal_copy_bytes == 0

    # Overlapping vram_memmove in both directions (forward overlap & backward overlap)
    hw.vram_memmove(src_offset=0, dst_offset=8, nbytes=16)
    assert hw.read_vram_raw(8, 16) == c1._payload
    hw.vram_memmove(src_offset=8, dst_offset=4, nbytes=16)
    assert hw.read_vram_raw(4, 16) == c1._payload
    assert hw.vram_internal_copy_bytes == 32

    # PCIe D2H -> H2D roundtrip & RAM accounting
    h1 = hw.pcie_d2h(vram_offset=4, nbytes=16)
    hw.pcie_h2d(h1, vram_offset=32)
    assert hw.read_vram_raw(32, 16) == c1._payload
    assert hw.pcie_d2h_bytes == 16
    assert hw.pcie_h2d_bytes == 16

    h2 = hw.ingest_to_ram(c2)
    assert hw.get_hw_stats()["current_ram_bytes"] == 48
    assert hw.peak_ram_bytes == 48
    hw.ram_free(h1)
    hw.ram_free(h2)
    assert hw.get_hw_stats()["current_ram_bytes"] == 0

    # Invalid / double-freed RAM handle protection
    with pytest.raises(InvalidRAMHandleError):
        hw.ram_free(h1)
    with pytest.raises(InvalidRAMHandleError):
        hw.pcie_h2d(h1, 0)

    # VRAM out-of-bounds protection
    with pytest.raises(VRAMOutOfBoundsError):
        hw.ingest_to_vram(c2, vram_offset=40)
    with pytest.raises(VRAMOutOfBoundsError):
        hw.ingest_to_vram(c1, vram_offset=-1)
    with pytest.raises(VRAMOutOfBoundsError):
        hw.vram_memmove(src_offset=50, dst_offset=0, nbytes=20)
    with pytest.raises(VRAMOutOfBoundsError):
        hw.pcie_d2h(vram_offset=60, nbytes=8)

    # Host RAM capacity exceeded protection
    huge = KVChunk.create(chunk_id=99, nbytes=256)
    with pytest.raises(RAMCapacityExceededError):
        hw.ingest_to_ram(huge)


def test_kv_chunk_encapsulation() -> None:
    c = KVChunk.create(chunk_id=42, nbytes=128)
    assert c.chunk_id == 42
    assert c.nbytes == 128
    # Public repr must not leak raw byte payload
    assert repr(c) == "KVChunk(chunk_id=42, nbytes=128)"
    with pytest.raises(ValueError):
        KVChunk.create(chunk_id=0, nbytes=0)


def test_sliding_window_and_consecutive_rollback(
    manager_factory: Callable[[HardwareSimulator, int], BaseWindowManager],
) -> None:
    hw = HardwareSimulator(vram_capacity_bytes=64 * 1024, ram_capacity_bytes=1024 * 1024)
    mgr = manager_factory(hw, 4)

    chunks = [KVChunk.create(i, nbytes=(i + 1) * 1024) for i in range(6)]
    b0 = mgr.init_root(chunks[0])
    for step in range(1, 6):
        mgr.append_chunk(b0, chunks[step])

    # Window size 4 -> retains steps [2, 3, 4, 5]
    _assert_batch_matches(mgr, hw, {b0: chunks[2:6]})

    # Consecutive rollbacks: step 5 -> step 4 -> step 2
    mgr.rollback(b0, target_step=4)
    _assert_batch_matches(mgr, hw, {b0: chunks[2:5]})

    mgr.rollback(b0, target_step=2)
    _assert_batch_matches(mgr, hw, {b0: chunks[2:3]})

    # Out-of-window rollbacks must raise ValueError
    with pytest.raises(ValueError):
        mgr.rollback(b0, target_step=1)
    with pytest.raises(ValueError):
        mgr.rollback(b0, target_step=3)

    # Diverge forward after rollback (reusing logical step 3)
    c_new = KVChunk.create(99, nbytes=8192)
    mgr.append_chunk(b0, c_new)
    _assert_batch_matches(mgr, hw, {b0: [chunks[2], c_new]})


def test_patch_chunk_variable_sizes_and_isolation(
    manager_factory: Callable[[HardwareSimulator, int], BaseWindowManager],
) -> None:
    hw = HardwareSimulator(vram_capacity_bytes=128 * 1024, ram_capacity_bytes=2 * 1024 * 1024)
    mgr = manager_factory(hw, 6)

    c0 = KVChunk.create(0, nbytes=4096)
    c1 = KVChunk.create(1, nbytes=8192)
    c2 = KVChunk.create(2, nbytes=16384)
    c3 = KVChunk.create(3, nbytes=4096)

    parent = mgr.init_root(c0)
    mgr.append_chunk(parent, c1)
    mgr.append_chunk(parent, c2)
    mgr.append_chunk(parent, c3)

    child_grow = mgr.fork(parent)
    child_shrink = mgr.fork(parent)
    child_same = mgr.fork(parent)

    # Patch: grow (4KB -> 32KB), shrink (16KB -> 2KB), equal size (8KB -> 8KB)
    big_patch = KVChunk.create(100, nbytes=32768)
    small_patch = KVChunk.create(101, nbytes=2048)
    same_patch = KVChunk.create(102, nbytes=8192)

    mgr.patch_chunk(child_grow, step_idx=0, new_chunk=big_patch)
    mgr.patch_chunk(child_shrink, step_idx=2, new_chunk=small_patch)
    mgr.patch_chunk(child_same, step_idx=1, new_chunk=same_patch)

    # Out-of-range patch must raise ValueError
    with pytest.raises(ValueError):
        mgr.patch_chunk(parent, step_idx=4, new_chunk=small_patch)

    # All 4 branches must be completely isolated
    _assert_batch_matches(
        mgr,
        hw,
        {
            parent: [c0, c1, c2, c3],
            child_grow: [big_patch, c1, c2, c3],
            child_shrink: [c0, c1, small_patch, c3],
            child_same: [c0, same_patch, c2, c3],
        },
    )


def test_splice_cross_branch_and_self_splice_isolation(
    manager_factory: Callable[[HardwareSimulator, int], BaseWindowManager],
) -> None:
    hw = HardwareSimulator(vram_capacity_bytes=128 * 1024, ram_capacity_bytes=2 * 1024 * 1024)
    mgr = manager_factory(hw, 6)

    a_chunks = [KVChunk.create(i, nbytes=(i + 1) * 2048) for i in range(4)]
    b_chunks = [KVChunk.create(10 + i, nbytes=(i + 2) * 2048) for i in range(3)]

    branch_a = mgr.init_root(a_chunks[0])
    for c in a_chunks[1:]:
        mgr.append_chunk(branch_a, c)

    branch_b = mgr.init_root(b_chunks[0])
    for c in b_chunks[1:]:
        mgr.append_chunk(branch_b, c)

    # 1. Cross-branch splice: append branch_a[1:3] (steps 1, 2) onto branch_b
    mgr.splice(dst_branch_id=branch_b, src_branch_id=branch_a, start_step=1, end_step=3)
    expected_b = [b_chunks[0], b_chunks[1], b_chunks[2], a_chunks[1], a_chunks[2]]
    _assert_batch_matches(mgr, hw, {branch_a: a_chunks, branch_b: expected_b})

    # 2. Mutate source branch_a after splice (patch + rollback) -> branch_b must remain untouched
    patch_a1 = KVChunk.create(50, nbytes=12288)
    mgr.patch_chunk(branch_a, step_idx=1, new_chunk=patch_a1)
    mgr.rollback(branch_a, target_step=2)
    expected_a = [a_chunks[0], patch_a1, a_chunks[2]]
    _assert_batch_matches(mgr, hw, {branch_a: expected_a, branch_b: expected_b})

    # 3. Self-splice (dst == src) with sliding-window overflow (window_size = 6):
    # branch_b currently has steps [0..4] (5 chunks); self-splicing steps [1, 4) adds 3 chunks -> 8 -> evicted to last 6
    mgr.splice(dst_branch_id=branch_b, src_branch_id=branch_b, start_step=1, end_step=4)
    expected_b_after_self = (expected_b + expected_b[1:4])[-6:]
    _assert_batch_matches(mgr, hw, {branch_a: expected_a, branch_b: expected_b_after_self})

    # 4. Patch one of the duplicated slots inside branch_b; the other copy must NOT be affected!
    # branch_b current_step is 7 (earliest_step = 2).
    # expected_b_after_self = [b_chunks[2], a_chunks[1], a_chunks[2], b_chunks[1], b_chunks[2], a_chunks[1]]
    patch_dup = KVChunk.create(77, nbytes=4096)
    mgr.patch_chunk(branch_b, step_idx=3, new_chunk=patch_dup)  # replaces index 1 (a_chunks[1])
    expected_b_patched = list(expected_b_after_self)
    expected_b_patched[1] = patch_dup
    _assert_batch_matches(mgr, hw, {branch_a: expected_a, branch_b: expected_b_patched})

    # 5. Prune branch_a must not affect branch_b
    mgr.prune(branch_a)
    _assert_batch_matches(mgr, hw, {branch_b: expected_b_patched})


def test_tight_vram_zero_oom_batch_execution_and_reclamation(
    manager_factory: Callable[[HardwareSimulator, int], BaseWindowManager],
) -> None:
    """Single branch = 40 KB, VRAM = 48 KB, but 6 diverged branches total ~240 KB (5x VRAM): must execute with 0 OOM."""
    vram_cap = 48 * 1024
    ram_cap = 4 * 1024 * 1024
    hw = HardwareSimulator(vram_capacity_bytes=vram_cap, ram_capacity_bytes=ram_cap)
    mgr = manager_factory(hw, 4)

    # Root with 2 shared chunks (10 KB each)
    shared = [KVChunk.create(0, 10 * 1024), KVChunk.create(1, 10 * 1024)]
    root = mgr.init_root(shared[0])
    mgr.append_chunk(root, shared[1])

    expected: dict[int, list[KVChunk]] = {}
    branches = [root] + [mgr.fork(root) for _ in range(5)]
    cid = 10
    for bid in branches:
        c_a = KVChunk.create(cid, 10 * 1024)
        c_b = KVChunk.create(cid + 1, 10 * 1024)
        cid += 2
        mgr.append_chunk(bid, c_a)
        mgr.append_chunk(bid, c_b)
        expected[bid] = [shared[0], shared[1], c_a, c_b]

    # Run two batch passes under 5x VRAM oversubscription
    _assert_batch_matches(mgr, hw, expected)
    _assert_batch_matches(mgr, hw, expected)

    # Prune all branches and verify complete Host RAM reclamation
    for bid in branches:
        mgr.prune(bid)
    stats = mgr.get_stats()
    assert stats["active_branches"] == 0
    assert hw.get_hw_stats()["current_ram_bytes"] == 0
    assert hw.get_hw_stats()["live_ram_handles"] == 0


def test_all_adversarial_workloads_fast_scale(
    manager_factory: Callable[[HardwareSimulator, int], BaseWindowManager],
) -> None:
    for w in get_all_workloads(scale="fast", split="train"):
        # Verify workload invariants: single branch fits in VRAM, total unique WS > VRAM
        assert w.split == "train"
        assert w.max_single_branch_bytes <= w.vram_capacity_bytes
        assert w.peak_unique_working_set_bytes > w.vram_capacity_bytes

        hw = HardwareSimulator(
            vram_capacity_bytes=w.vram_capacity_bytes,
            ram_capacity_bytes=w.ram_capacity_bytes,
        )
        mgr = manager_factory(hw, w.window_size)
        res = run_workload_with_verification(mgr, hw, w)
        assert res.passed, f"{w.name} failed: {res.error_message}"


def test_train_inspector_and_hidden_test_split_separation() -> None:
    train_specs = get_train_workloads(scale="fast")
    assert len(train_specs) == 4
    for w in train_specs:
        profile = analyze_train_workload(w)
        assert profile["name"] == w.name
        assert profile["total_ops"] == len(w.ops)
        assert profile["unique_oversubscription_x"] > 1.0

    # Verify opaque hidden test bundles exist and respect zero-OOM invariants without exposing details
    for scale in ("fast", "heavy"):
        test_specs = get_test_workloads(scale=scale)
        assert len(test_specs) == 4
        train_names = {w.name for w in train_specs}
        for tw in test_specs:
            assert tw.split == "test"
            assert tw.name not in train_names
            assert tw.chunk_seed_salt != 0
            assert tw.max_single_branch_bytes <= tw.vram_capacity_bytes
            assert tw.peak_unique_working_set_bytes > tw.vram_capacity_bytes


def test_solver_template_is_unimplemented(solver_name: str) -> None:
    if solver_name == "custom":
        pytest.skip("Skipped when testing custom solver implementation.")
    hw = HardwareSimulator(vram_capacity_bytes=64 * 1024, ram_capacity_bytes=1024 * 1024)
    with pytest.raises(NotImplementedError):
        MyNonlinearMemoryManager(hw=hw, window_size=8)


def test_video_model_hook_demo_runs() -> None:
    run_demo()
