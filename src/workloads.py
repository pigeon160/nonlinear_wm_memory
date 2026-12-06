"""Deterministic adversarial workload generators for two-tier variable-size DAG memory benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Literal, Optional
import zlib

Scale = Literal["fast", "heavy"]
Split = Literal["train", "test"]
OpType = Literal[
    "init_root",
    "append",
    "fork",
    "prune",
    "rollback",
    "patch",
    "splice",
    "execute_batch",
]

# Variable chunk size multipliers (1x to 16x of base_unit)
_SIZE_MULTS_ALL = (1, 2, 3, 4, 6, 8, 12, 16)
_SIZE_MULTS_SMALL = (1, 2)
_SIZE_MULTS_LARGE = (12, 14, 16)


@dataclass(frozen=True)
class WorkloadOp:
    """A single trace operation using logical branch handles."""

    op_type: OpType
    branch_handle: int = -1
    new_branch_handle: Optional[int] = None
    src_branch_handle: Optional[int] = None
    chunk_id: Optional[int] = None
    nbytes: Optional[int] = None
    step_idx: Optional[int] = None
    target_step: Optional[int] = None
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    batch_handles: Optional[tuple[int, ...]] = None


@dataclass
class WorkloadSpec:
    """Complete specification for a deterministic two-tier DAG benchmark workload."""

    name: str
    scale: Scale
    description: str
    window_size: int
    vram_capacity_bytes: int
    ram_capacity_bytes: int
    max_single_branch_bytes: int
    peak_unique_working_set_bytes: int
    peak_naive_working_set_bytes: int
    ops: list[WorkloadOp]
    split: Split = "train"
    chunk_seed_salt: int = 0


@dataclass
class _TrackedBranch:
    # Each entry is (logical_chunk_id, nbytes)
    window: list[tuple[int, int]]
    current_step: int

    @property
    def earliest_step(self) -> int:
        return self.current_step - len(self.window) + 1

    @property
    def total_bytes(self) -> int:
        return sum(nb for _, nb in self.window)


class _TraceTracker:
    """Tracks exact logical branch windows and byte sizes while emitting guaranteed-valid traces."""

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size
        self.live_branches: dict[int, _TrackedBranch] = {}
        self._next_handle: int = 0
        self._next_chunk_id: int = 0
        self.ops: list[WorkloadOp] = []
        self.max_single_branch_bytes: int = 0
        self.peak_unique_working_set_bytes: int = 0
        self.peak_naive_working_set_bytes: int = 0

    def _record_peaks(self) -> None:
        unique_chunks: dict[int, int] = {}
        naive_total = 0
        for b in self.live_branches.values():
            b_bytes = b.total_bytes
            if b_bytes > self.max_single_branch_bytes:
                self.max_single_branch_bytes = b_bytes
            naive_total += b_bytes
            for cid, nb in b.window:
                unique_chunks[cid] = nb
        unique_total = sum(unique_chunks.values())
        if unique_total > self.peak_unique_working_set_bytes:
            self.peak_unique_working_set_bytes = unique_total
        if naive_total > self.peak_naive_working_set_bytes:
            self.peak_naive_working_set_bytes = naive_total

    def _next_cid(self) -> int:
        cid = self._next_chunk_id
        self._next_chunk_id += 1
        return cid

    def init_root(self, nbytes: int) -> int:
        h = self._next_handle
        self._next_handle += 1
        cid = self._next_cid()
        self.live_branches[h] = _TrackedBranch(window=[(cid, nbytes)], current_step=0)
        self.ops.append(WorkloadOp(op_type="init_root", branch_handle=h, chunk_id=cid, nbytes=nbytes))
        self._record_peaks()
        return h

    def append(self, handle: int, nbytes: int) -> None:
        b = self.live_branches[handle]
        cid = self._next_cid()
        if len(b.window) >= self.window_size:
            b.window.pop(0)
        b.window.append((cid, nbytes))
        b.current_step += 1
        self.ops.append(WorkloadOp(op_type="append", branch_handle=handle, chunk_id=cid, nbytes=nbytes))
        self._record_peaks()

    def fork(self, src_handle: int) -> int:
        src = self.live_branches[src_handle]
        new_h = self._next_handle
        self._next_handle += 1
        self.live_branches[new_h] = _TrackedBranch(
            window=list(src.window),
            current_step=src.current_step,
        )
        self.ops.append(
            WorkloadOp(op_type="fork", branch_handle=src_handle, new_branch_handle=new_h)
        )
        self._record_peaks()
        return new_h

    def prune(self, handle: int) -> None:
        del self.live_branches[handle]
        self.ops.append(WorkloadOp(op_type="prune", branch_handle=handle))

    def rollback(self, handle: int, target_step: int) -> None:
        b = self.live_branches[handle]
        earliest = b.earliest_step
        clamped = max(earliest, min(b.current_step, target_step))
        keep_count = clamped - earliest + 1
        b.window = b.window[:keep_count]
        b.current_step = clamped
        self.ops.append(
            WorkloadOp(op_type="rollback", branch_handle=handle, target_step=clamped)
        )

    def patch(self, handle: int, step_idx: int, nbytes: int) -> None:
        b = self.live_branches[handle]
        earliest = b.earliest_step
        clamped_step = max(earliest, min(b.current_step, step_idx))
        pos = clamped_step - earliest
        cid = self._next_cid()
        b.window[pos] = (cid, nbytes)
        self.ops.append(
            WorkloadOp(
                op_type="patch",
                branch_handle=handle,
                step_idx=clamped_step,
                chunk_id=cid,
                nbytes=nbytes,
            )
        )
        self._record_peaks()

    def splice(self, dst_handle: int, src_handle: int, start_step: int, end_step: int) -> None:
        dst = self.live_branches[dst_handle]
        src = self.live_branches[src_handle]
        src_earliest = src.earliest_step
        s = max(src_earliest, min(src.current_step + 1, start_step))
        e = max(s, min(src.current_step + 1, end_step))
        if s == e:
            return
        src_slice = list(src.window[s - src_earliest : e - src_earliest])
        dst.window.extend(src_slice)
        dst.current_step += len(src_slice)
        if len(dst.window) > self.window_size:
            dst.window = dst.window[-self.window_size :]
        self.ops.append(
            WorkloadOp(
                op_type="splice",
                branch_handle=dst_handle,
                src_branch_handle=src_handle,
                start_step=s,
                end_step=e,
            )
        )
        self._record_peaks()

    def execute_batch(self, handles: list[int]) -> None:
        # Preserve order while deduplicating live handles
        seen: set[int] = set()
        valid: list[int] = []
        for h in handles:
            if h in self.live_branches and h not in seen:
                seen.add(h)
                valid.append(h)
        if valid:
            self.ops.append(WorkloadOp(op_type="execute_batch", batch_handles=tuple(valid)))


def _align_up(val: int, align: int = 4096) -> int:
    return ((val + align - 1) // align) * align


def _compute_capacities(
    tracker: _TraceTracker,
    target_vram_ratio: float,
) -> tuple[int, int]:
    """Choose VRAM capacity strictly >= max_single_branch_bytes while targeting ~target_vram_ratio of unique working set."""
    min_vram = int(tracker.max_single_branch_bytes * 1.10)
    desired_vram = int(tracker.peak_unique_working_set_bytes * target_vram_ratio)
    vram_cap = _align_up(max(min_vram, desired_vram), 4096)
    ram_cap = _align_up(
        max(64 * 1024 * 1024, tracker.peak_naive_working_set_bytes * 4),
        4096,
    )
    return vram_cap, ram_cap


def _base_unit(scale: Scale) -> int:
    return 4096 if scale == "fast" else 16384


def generate_fanout_thrash(scale: Scale = "fast", seed: int = 42) -> WorkloadSpec:
    """High-frequency tree fanout + multi-pass execute_batch forcing intense two-tier paging."""
    rng = random.Random(seed)
    unit = _base_unit(scale)
    window_size = 16
    num_rounds = 6 if scale == "fast" else 16
    frontier_keep = 4 if scale == "fast" else 5
    fanout = 4

    tracker = _TraceTracker(window_size=window_size)
    root = tracker.init_root(rng.choice(_SIZE_MULTS_ALL) * unit)
    for _ in range(7):
        tracker.append(root, rng.choice(_SIZE_MULTS_ALL) * unit)

    # Seed initial frontier of 3 branches
    frontier = [root]
    for _ in range(2):
        b = tracker.fork(root)
        for _ in range(3):
            tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)
        frontier.append(b)

    for _ in range(num_rounds):
        children: list[int] = []
        for parent in frontier:
            for _ in range(fanout):
                child = tracker.fork(parent)
                steps = rng.randint(3, 5)
                for _ in range(steps):
                    tracker.append(child, rng.choice(_SIZE_MULTS_ALL) * unit)
                children.append(child)
            tracker.prune(parent)

        # Two interleaved execute_batch passes to stress batch scheduling & VRAM reuse
        batch_order = list(children)
        rng.shuffle(batch_order)
        tracker.execute_batch(batch_order)

        # Advance a subset and execute again before pruning
        for c in batch_order[: max(4, len(batch_order) // 2)]:
            tracker.append(c, rng.choice(_SIZE_MULTS_ALL) * unit)
        rng.shuffle(batch_order)
        tracker.execute_batch(batch_order)

        rng.shuffle(children)
        frontier = children[:frontier_keep]
        for loser in children[frontier_keep:]:
            tracker.prune(loser)

    vram_cap, ram_cap = _compute_capacities(tracker, target_vram_ratio=0.25)
    return WorkloadSpec(
        name="fanout_thrash",
        scale=scale,
        description="High-frequency 4-way tree branching with multi-pass execute_batch thrashing",
        window_size=window_size,
        vram_capacity_bytes=vram_cap,
        ram_capacity_bytes=ram_cap,
        max_single_branch_bytes=tracker.max_single_branch_bytes,
        peak_unique_working_set_bytes=tracker.peak_unique_working_set_bytes,
        peak_naive_working_set_bytes=tracker.peak_naive_working_set_bytes,
        ops=tracker.ops,
    )


def generate_fragmentation_torture(scale: Scale = "fast", seed: int = 101) -> WorkloadSpec:
    """Alternating tiny/huge chunks, interleaved prune, and size-changing patch_chunk to torture VRAM fragmentation."""
    rng = random.Random(seed)
    unit = _base_unit(scale)
    window_size = 14
    num_rounds = 10 if scale == "fast" else 26
    target_branches = 12 if scale == "fast" else 18

    tracker = _TraceTracker(window_size=window_size)
    root = tracker.init_root(16 * unit)
    for idx in range(9):
        mult = rng.choice(_SIZE_MULTS_SMALL if idx % 2 == 0 else _SIZE_MULTS_LARGE)
        tracker.append(root, mult * unit)

    live = [root]
    while len(live) < target_branches:
        b = tracker.fork(rng.choice(live))
        for k in range(4):
            mult = rng.choice(_SIZE_MULTS_LARGE if k % 2 == 0 else _SIZE_MULTS_SMALL)
            tracker.append(b, mult * unit)
        live.append(b)

    for round_idx in range(num_rounds):
        # Flip small <-> huge via variable-size patch_chunk
        for b in live:
            br = tracker.live_branches[b]
            for _ in range(2):
                step = rng.randint(br.earliest_step, br.current_step)
                old_nb = br.window[step - br.earliest_step][1]
                new_mult = rng.choice(_SIZE_MULTS_LARGE if old_nb <= 4 * unit else _SIZE_MULTS_SMALL)
                tracker.patch(b, step, new_mult * unit)

        # Interleaved append of alternating sizes
        for idx, b in enumerate(live):
            mult = rng.choice(_SIZE_MULTS_LARGE if (idx + round_idx) % 2 == 0 else _SIZE_MULTS_SMALL)
            tracker.append(b, mult * unit)

        batch = list(live)
        rng.shuffle(batch)
        tracker.execute_batch(batch)

        # Prune every other branch (checkerboard holes) and replace with fresh forks
        survivors: list[int] = []
        for idx, b in enumerate(live):
            if idx % 2 == 1 and len(live) - len(survivors) > 2:
                tracker.prune(b)
            else:
                survivors.append(b)
        live = survivors

        while len(live) < target_branches:
            child = tracker.fork(rng.choice(live))
            tracker.append(child, rng.choice(_SIZE_MULTS_LARGE) * unit)
            tracker.append(child, rng.choice(_SIZE_MULTS_SMALL) * unit)
            live.append(child)

    tracker.execute_batch(live)

    vram_cap, ram_cap = _compute_capacities(tracker, target_vram_ratio=0.28)
    return WorkloadSpec(
        name="fragmentation_torture",
        scale=scale,
        description="Alternating 1x/16x allocations, checkerboard prune, and size-changing patch_chunk",
        window_size=window_size,
        vram_capacity_bytes=vram_cap,
        ram_capacity_bytes=ram_cap,
        max_single_branch_bytes=tracker.max_single_branch_bytes,
        peak_unique_working_set_bytes=tracker.peak_unique_working_set_bytes,
        peak_naive_working_set_bytes=tracker.peak_naive_working_set_bytes,
        ops=tracker.ops,
    )


def generate_dag_splice_chaos(scale: Scale = "fast", seed: int = 202) -> WorkloadSpec:
    """High-frequency cross-branch splice, self-splice, patch_chunk, and rollback testing nonlinear DAG isolation."""
    rng = random.Random(seed)
    unit = _base_unit(scale)
    window_size = 16
    num_rounds = 10 if scale == "fast" else 24
    num_branches = 18 if scale == "fast" else 24

    tracker = _TraceTracker(window_size=window_size)
    root = tracker.init_root(rng.choice(_SIZE_MULTS_ALL) * unit)
    for _ in range(6):
        tracker.append(root, rng.choice(_SIZE_MULTS_ALL) * unit)

    live = [root]
    while len(live) < num_branches:
        b = tracker.fork(rng.choice(live))
        for _ in range(rng.randint(4, 6)):
            tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)
        live.append(b)

    for round_idx in range(num_rounds):
        # 1. Cross-branch splices
        for _ in range(len(live) // 2):
            dst = rng.choice(live)
            src = rng.choice(live)
            src_b = tracker.live_branches[src]
            win_len = len(src_b.window)
            if win_len >= 2:
                seg_len = rng.randint(1, min(5, win_len))
                start = rng.randint(src_b.earliest_step, src_b.current_step - seg_len + 1)
                tracker.splice(dst, src, start, start + seg_len)

        # 2. Explicit self-splices (dst == src)
        for b in rng.sample(live, k=min(4, len(live))):
            br = tracker.live_branches[b]
            win_len = len(br.window)
            if win_len >= 2:
                seg_len = rng.randint(1, min(4, win_len))
                start = rng.randint(br.earliest_step, br.current_step - seg_len + 1)
                tracker.splice(b, b, start, start + seg_len)

        # 3. Patch chunks on mutated branches to verify zero cross-branch leakage after splicing
        for b in rng.sample(live, k=min(6, len(live))):
            br = tracker.live_branches[b]
            step = rng.randint(br.earliest_step, br.current_step)
            tracker.patch(b, step, rng.choice(_SIZE_MULTS_ALL) * unit)

        # 4. Rollbacks on a subset
        for b in rng.sample(live, k=min(4, len(live))):
            br = tracker.live_branches[b]
            if br.current_step > br.earliest_step + 1:
                target = rng.randint(br.earliest_step, br.current_step - 1)
                tracker.rollback(b, target)
                tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)

        batch = list(live)
        rng.shuffle(batch)
        tracker.execute_batch(batch)

        # 5. Periodic churn (prune & fork)
        if round_idx % 2 == 1 and len(live) > 6:
            victims = rng.sample(live, k=3)
            for v in victims:
                live.remove(v)
                tracker.prune(v)
            for _ in range(3):
                child = tracker.fork(rng.choice(live))
                tracker.append(child, rng.choice(_SIZE_MULTS_ALL) * unit)
                live.append(child)

    tracker.execute_batch(live)

    vram_cap, ram_cap = _compute_capacities(tracker, target_vram_ratio=0.26)
    return WorkloadSpec(
        name="dag_splice_chaos",
        scale=scale,
        description="High-frequency cross-branch splice, self-splice, patch_chunk, and rollback chaos",
        window_size=window_size,
        vram_capacity_bytes=vram_cap,
        ram_capacity_bytes=ram_cap,
        max_single_branch_bytes=tracker.max_single_branch_bytes,
        peak_unique_working_set_bytes=tracker.peak_unique_working_set_bytes,
        peak_naive_working_set_bytes=tracker.peak_naive_working_set_bytes,
        ops=tracker.ops,
    )


def generate_nightmare_combo(scale: Scale = "fast", seed: int = 303) -> WorkloadSpec:
    """All operations combined under tight ~30% working-set VRAM with burst fanouts and batch rollbacks."""
    rng = random.Random(seed)
    unit = _base_unit(scale)
    window_size = 16
    num_phases = 8 if scale == "fast" else 20
    max_live = 18 if scale == "fast" else 26

    tracker = _TraceTracker(window_size=window_size)
    root = tracker.init_root(rng.choice(_SIZE_MULTS_ALL) * unit)
    for _ in range(8):
        tracker.append(root, rng.choice(_SIZE_MULTS_ALL) * unit)

    live = [root]
    for _ in range(6):
        b = tracker.fork(rng.choice(live))
        for _ in range(rng.randint(2, 4)):
            tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)
        live.append(b)

    for phase in range(num_phases):
        # Burst fanout
        burst_parents = rng.sample(live, k=min(3, len(live)))
        for p in burst_parents:
            for _ in range(3):
                if len(live) < max_live:
                    child = tracker.fork(p)
                    for _ in range(rng.randint(2, 4)):
                        tracker.append(child, rng.choice(_SIZE_MULTS_ALL) * unit)
                    live.append(child)

        # Mixed appends, patches, and splices
        for _ in range(12):
            action = rng.choices(
                ["append", "patch", "splice", "self_splice"],
                weights=[0.35, 0.25, 0.25, 0.15],
                k=1,
            )[0]
            b = rng.choice(live)
            br = tracker.live_branches[b]
            if action == "append":
                tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)
            elif action == "patch":
                step = rng.randint(br.earliest_step, br.current_step)
                tracker.patch(b, step, rng.choice(_SIZE_MULTS_ALL) * unit)
            elif action == "splice":
                src = rng.choice(live)
                src_b = tracker.live_branches[src]
                win_len = len(src_b.window)
                seg_len = rng.randint(1, min(4, win_len))
                start = rng.randint(src_b.earliest_step, src_b.current_step - seg_len + 1)
                tracker.splice(b, src, start, start + seg_len)
            else:
                win_len = len(br.window)
                seg_len = rng.randint(1, min(3, win_len))
                start = rng.randint(br.earliest_step, br.current_step - seg_len + 1)
                tracker.splice(b, b, start, start + seg_len)

        # Execute full batch under peak working set
        batch = list(live)
        rng.shuffle(batch)
        tracker.execute_batch(batch)

        # Batch rollback on ~half of branches, then diverge and re-execute
        rb_targets = rng.sample(live, k=max(2, len(live) // 2))
        for b in rb_targets:
            br = tracker.live_branches[b]
            if br.current_step > br.earliest_step + 1:
                target = rng.randint(br.earliest_step, br.current_step - 1)
                tracker.rollback(b, target)
                tracker.append(b, rng.choice(_SIZE_MULTS_ALL) * unit)
        tracker.execute_batch(rb_targets)

        # Prune down to keep churn high
        if phase < num_phases - 1 and len(live) > 8:
            prune_count = len(live) - 8
            for victim in rng.sample(live, k=prune_count):
                live.remove(victim)
                tracker.prune(victim)

    tracker.execute_batch(live)

    vram_cap, ram_cap = _compute_capacities(tracker, target_vram_ratio=0.30)
    return WorkloadSpec(
        name="nightmare_combo",
        scale=scale,
        description="Tight ~30% working-set VRAM combining burst fanout, splice, patch, and batch rollback",
        window_size=window_size,
        vram_capacity_bytes=vram_cap,
        ram_capacity_bytes=ram_cap,
        max_single_branch_bytes=tracker.max_single_branch_bytes,
        peak_unique_working_set_bytes=tracker.peak_unique_working_set_bytes,
        peak_naive_working_set_bytes=tracker.peak_naive_working_set_bytes,
        ops=tracker.ops,
    )


_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_BUNDLE_MAGIC = b"NWM1"
_BUNDLE_MASK = b"NWM_BLIND_EVAL_DO_NOT_INSPECT"


def get_train_workloads(scale: Scale = "fast", seed_offset: int = 0) -> list[WorkloadSpec]:
    """Return the 4 transparent training workloads (inspectable for data analysis & iteration)."""
    return [
        generate_fanout_thrash(scale=scale, seed=42 + seed_offset),
        generate_fragmentation_torture(scale=scale, seed=101 + seed_offset),
        generate_dag_splice_chaos(scale=scale, seed=202 + seed_offset),
        generate_nightmare_combo(scale=scale, seed=303 + seed_offset),
    ]


def get_test_workloads(scale: Scale = "fast") -> list[WorkloadSpec]:
    """Load the opaque blind test set bundle from `data/hidden_test_{scale}.bin`.

    Intended strictly for final evaluation via `benchmark.py --split test`.
    """
    bundle_path = _DATA_DIR / f"hidden_test_{scale}.bin"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Hidden test bundle not found: {bundle_path}")

    raw_file = bundle_path.read_bytes()
    if not raw_file.startswith(_BUNDLE_MAGIC):
        raise ValueError(f"Corrupted hidden test bundle header: {bundle_path}")

    masked = raw_file[len(_BUNDLE_MAGIC) :]
    compressed = bytes(b ^ _BUNDLE_MASK[i % len(_BUNDLE_MASK)] for i, b in enumerate(masked))
    payload = json.loads(zlib.decompress(compressed).decode("utf-8"))

    specs: list[WorkloadSpec] = []
    for item in payload["workloads"]:
        ops = [
            WorkloadOp(
                op_type=row[0],
                branch_handle=row[1],
                new_branch_handle=row[2],
                src_branch_handle=row[3],
                chunk_id=row[4],
                nbytes=row[5],
                step_idx=row[6],
                target_step=row[7],
                start_step=row[8],
                end_step=row[9],
                batch_handles=tuple(row[10]) if row[10] is not None else None,
            )
            for row in item["ops"]
        ]
        specs.append(
            WorkloadSpec(
                name=item["name"],
                scale=item["scale"],
                split="test",
                description=item["description"],
                window_size=int(item["window_size"]),
                vram_capacity_bytes=int(item["vram_capacity_bytes"]),
                ram_capacity_bytes=int(item["ram_capacity_bytes"]),
                max_single_branch_bytes=int(item["max_single_branch_bytes"]),
                peak_unique_working_set_bytes=int(item["peak_unique_working_set_bytes"]),
                peak_naive_working_set_bytes=int(item["peak_naive_working_set_bytes"]),
                ops=ops,
                chunk_seed_salt=int(item.get("chunk_seed_salt", 0)),
            )
        )
    return specs


def get_all_workloads(
    scale: Scale = "fast",
    split: Split = "train",
    seed_offset: int = 0,
) -> list[WorkloadSpec]:
    """Return all deterministic benchmark workloads for the requested `split` (`train` or `test`)."""
    if split == "train":
        return get_train_workloads(scale=scale, seed_offset=seed_offset)
    if split == "test":
        return get_test_workloads(scale=scale)
    raise ValueError(f"Unknown workload split: {split!r}")
