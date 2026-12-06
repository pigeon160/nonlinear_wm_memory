"""Independent Ground-Truth Oracle and VRAM byte-level verifier for two-tier DAG memory managers."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Optional

from src.hardware import HardwareSimulator
from src.interfaces import (
    BaseWindowManager,
    KVChunk,
    VRAMSlice,
    compute_bytes_digest,
)
from src.workloads import WorkloadSpec


@dataclass(frozen=True)
class _OracleChunk:
    chunk_id: int
    nbytes: int
    digest: str

    @classmethod
    def from_chunk(cls, chunk: KVChunk) -> _OracleChunk:
        return cls(
            chunk_id=chunk.chunk_id,
            nbytes=chunk.nbytes,
            digest=compute_bytes_digest(chunk._payload),
        )


@dataclass
class _OracleBranch:
    window: list[_OracleChunk]
    current_step: int

    @property
    def earliest_step(self) -> int:
        return self.current_step - len(self.window) + 1


class GroundTruthOracle:
    """Independent reference simulator tracking exact logical windows and BLAKE2b digests."""

    def __init__(self, window_size: int) -> None:
        self.window_size = window_size
        self.branches: dict[int, _OracleBranch] = {}

    def init_root(self, handle: int, chunk: KVChunk) -> None:
        self.branches[handle] = _OracleBranch(
            window=[_OracleChunk.from_chunk(chunk)],
            current_step=0,
        )

    def append_chunk(self, handle: int, chunk: KVChunk) -> None:
        b = self.branches[handle]
        if len(b.window) >= self.window_size:
            b.window.pop(0)
        b.window.append(_OracleChunk.from_chunk(chunk))
        b.current_step += 1

    def fork(self, src_handle: int, new_handle: int) -> None:
        src = self.branches[src_handle]
        self.branches[new_handle] = _OracleBranch(
            window=list(src.window),
            current_step=src.current_step,
        )

    def prune(self, handle: int) -> None:
        del self.branches[handle]

    def rollback(self, handle: int, target_step: int) -> None:
        b = self.branches[handle]
        earliest = b.earliest_step
        if target_step < earliest or target_step > b.current_step:
            raise ValueError(
                f"Oracle rollback out of range: target_step={target_step} "
                f"not in [{earliest}, {b.current_step}]"
            )
        keep_count = target_step - earliest + 1
        b.window = b.window[:keep_count]
        b.current_step = target_step

    def patch_chunk(self, handle: int, step_idx: int, new_chunk: KVChunk) -> None:
        b = self.branches[handle]
        earliest = b.earliest_step
        if step_idx < earliest or step_idx > b.current_step:
            raise ValueError(
                f"Oracle patch out of range: step_idx={step_idx} "
                f"not in [{earliest}, {b.current_step}]"
            )
        pos = step_idx - earliest
        b.window[pos] = _OracleChunk.from_chunk(new_chunk)

    def splice(self, dst_handle: int, src_handle: int, start_step: int, end_step: int) -> None:
        dst = self.branches[dst_handle]
        src = self.branches[src_handle]
        src_earliest = src.earliest_step
        if start_step < src_earliest or end_step < start_step or end_step > src.current_step + 1:
            raise ValueError(
                f"Oracle splice out of range: [{start_step}, {end_step}) "
                f"not in [{src_earliest}, {src.current_step + 1})"
            )
        if start_step == end_step:
            return
        # Snapshot before mutating dst so self-splice (dst == src) is exact
        seg = list(src.window[start_step - src_earliest : end_step - src_earliest])
        dst.window.extend(seg)
        dst.current_step += len(seg)
        if len(dst.window) > self.window_size:
            dst.window = dst.window[-self.window_size :]

    def get_expected_window(self, handle: int) -> list[_OracleChunk]:
        return self.branches[handle].window


@dataclass
class WorkloadRunResult:
    """Comprehensive hardware, latency, and verification telemetry for one workload run."""

    workload_name: str
    scale: str
    passed: bool
    error_message: Optional[str] = None
    total_ops: int = 0
    completed_ops: int = 0
    vram_capacity_bytes: int = 0
    ram_capacity_bytes: int = 0
    max_single_branch_bytes: int = 0
    peak_unique_working_set_bytes: int = 0
    pcie_h2d_bytes: int = 0
    pcie_d2h_bytes: int = 0
    pcie_total_bytes: int = 0
    vram_internal_copy_bytes: int = 0
    total_ingested_bytes: int = 0
    vram_write_amplification: float = 0.0
    simulated_hw_time_ms: float = 0.0
    cpu_schedule_time_ms: float = 0.0
    e2e_total_time_ms: float = 0.0
    peak_ram_bytes: int = 0
    final_ram_bytes: int = 0
    latencies_us: dict[str, list[float]] = field(
        default_factory=lambda: {
            "append": [],
            "fork": [],
            "prune": [],
            "rollback": [],
            "patch": [],
            "splice": [],
            "execute_batch": [],
        }
    )
    pcie_trace_mb: list[float] = field(default_factory=list)
    ram_trace_mb: list[float] = field(default_factory=list)


def verify_batch_execution(
    manager: BaseWindowManager,
    hw: HardwareSimulator,
    oracle: GroundTruthOracle,
    handle_to_branch_id: dict[int, int],
    batch_handles: list[int],
) -> tuple[Optional[str], float]:
    """Run `manager.execute_batch` and verify physical VRAM bytes against the Oracle.

    Returns ``(error_message, pure_manager_cpu_seconds)`` where verifier callback
    time is subtracted so profiling reflects only the manager's own CPU overhead.
    """
    branch_id_to_handle: dict[int, int] = {
        handle_to_branch_id[h]: h for h in batch_handles
    }
    branch_ids = [handle_to_branch_id[h] for h in batch_handles]
    expected_ids = set(branch_ids)
    seen_ids: set[int] = set()
    callback_error: list[str] = []
    verifier_time_s = 0.0

    def _consumer(bid: int, slices: list[VRAMSlice]) -> None:
        nonlocal verifier_time_s
        cb_t0 = time.perf_counter()
        try:
            if callback_error:
                return
            if bid not in expected_ids:
                callback_error.append(
                    f"execute_batch invoked consumer with unexpected branch_id={bid}"
                )
                return
            if bid in seen_ids:
                callback_error.append(
                    f"execute_batch invoked consumer more than once for branch_id={bid}"
                )
                return
            seen_ids.add(bid)

            handle = branch_id_to_handle[bid]
            expected = oracle.get_expected_window(handle)
            if len(slices) > manager.window_size:
                callback_error.append(
                    f"Branch {bid}: returned {len(slices)} slices > window_size={manager.window_size}"
                )
                return
            if len(slices) != len(expected):
                callback_error.append(
                    f"Branch {bid}: slice count mismatch (expected {len(expected)}, got {len(slices)})"
                )
                return

            for idx, (slc, exp) in enumerate(zip(slices, expected)):
                if slc.nbytes != exp.nbytes:
                    callback_error.append(
                        f"Branch {bid} pos {idx} (chunk {exp.chunk_id}): nbytes mismatch "
                        f"(expected {exp.nbytes}, got {slc.nbytes})"
                    )
                    return
                raw = hw.read_vram_raw(slc.offset, slc.nbytes)
                actual_digest = compute_bytes_digest(raw)
                if actual_digest != exp.digest:
                    callback_error.append(
                        f"Branch {bid} pos {idx} (chunk {exp.chunk_id}): VRAM byte content mismatch "
                        f"at offset={slc.offset}, nbytes={slc.nbytes} "
                        f"(expected digest {exp.digest}, got {actual_digest})"
                    )
                    return
        finally:
            verifier_time_s += time.perf_counter() - cb_t0

    t0 = time.perf_counter()
    manager.execute_batch(branch_ids, _consumer)
    total_s = time.perf_counter() - t0
    pure_manager_s = max(0.0, total_s - verifier_time_s)

    if callback_error:
        return callback_error[0], pure_manager_s
    if seen_ids != expected_ids:
        missing = sorted(expected_ids - seen_ids)
        return f"execute_batch omitted branch_ids={missing}", pure_manager_s
    return None, pure_manager_s


def _finalize_hw_metrics(
    result: WorkloadRunResult,
    hw: HardwareSimulator,
    total_cpu_s: float,
) -> WorkloadRunResult:
    stats = hw.get_hw_stats()
    result.pcie_h2d_bytes = int(stats["pcie_h2d_bytes"])
    result.pcie_d2h_bytes = int(stats["pcie_d2h_bytes"])
    result.pcie_total_bytes = int(stats["pcie_total_bytes"])
    result.vram_internal_copy_bytes = int(stats["vram_internal_copy_bytes"])
    result.total_ingested_bytes = int(stats["total_ingested_bytes"])
    result.vram_write_amplification = (
        result.vram_internal_copy_bytes / result.total_ingested_bytes
        if result.total_ingested_bytes > 0
        else 0.0
    )
    result.simulated_hw_time_ms = float(stats["simulated_hw_time_us"]) / 1000.0
    result.cpu_schedule_time_ms = total_cpu_s * 1000.0
    result.e2e_total_time_ms = result.simulated_hw_time_ms + result.cpu_schedule_time_ms
    result.peak_ram_bytes = int(stats["peak_ram_bytes"])
    result.final_ram_bytes = int(stats["current_ram_bytes"])
    return result


def run_workload_with_verification(
    manager: BaseWindowManager,
    hw: HardwareSimulator,
    workload: WorkloadSpec,
    max_op_cpu_ms: float = 2000.0,
) -> WorkloadRunResult:
    """Execute `workload` on `manager` + `hw` with full Oracle VRAM verification and telemetry."""
    oracle = GroundTruthOracle(window_size=workload.window_size)
    handle_to_branch_id: dict[int, int] = {}
    result = WorkloadRunResult(
        workload_name=workload.name,
        scale=workload.scale,
        passed=False,
        total_ops=len(workload.ops),
        vram_capacity_bytes=hw.vram_capacity_bytes,
        ram_capacity_bytes=hw.ram_capacity_bytes,
        max_single_branch_bytes=workload.max_single_branch_bytes,
        peak_unique_working_set_bytes=workload.peak_unique_working_set_bytes,
    )
    total_cpu_s = 0.0
    salt = workload.chunk_seed_salt

    def _make_chunk(cid: int, nbytes: int) -> KVChunk:
        if salt == 0:
            return KVChunk.create(chunk_id=cid, nbytes=nbytes)
        seed = ((cid + 1) * 0x9E3779B97F4A7C15 ^ nbytes ^ (salt * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        return KVChunk.create(chunk_id=cid, nbytes=nbytes, seed=seed)

    for step_idx, op in enumerate(workload.ops):
        prev_cpu_s = total_cpu_s
        try:
            if op.op_type == "init_root":
                assert op.chunk_id is not None and op.nbytes is not None
                chunk = _make_chunk(op.chunk_id, op.nbytes)
                t0 = time.perf_counter()
                bid = manager.init_root(chunk)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                handle_to_branch_id[op.branch_handle] = bid
                oracle.init_root(op.branch_handle, chunk)

            elif op.op_type == "append":
                assert op.chunk_id is not None and op.nbytes is not None
                bid = handle_to_branch_id[op.branch_handle]
                chunk = _make_chunk(op.chunk_id, op.nbytes)
                t0 = time.perf_counter()
                manager.append_chunk(bid, chunk)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["append"].append(dt * 1e6)
                oracle.append_chunk(op.branch_handle, chunk)

            elif op.op_type == "fork":
                assert op.new_branch_handle is not None
                src_bid = handle_to_branch_id[op.branch_handle]
                t0 = time.perf_counter()
                new_bid = manager.fork(src_bid)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["fork"].append(dt * 1e6)
                handle_to_branch_id[op.new_branch_handle] = new_bid
                oracle.fork(op.branch_handle, op.new_branch_handle)

            elif op.op_type == "prune":
                bid = handle_to_branch_id[op.branch_handle]
                t0 = time.perf_counter()
                manager.prune(bid)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["prune"].append(dt * 1e6)
                del handle_to_branch_id[op.branch_handle]
                oracle.prune(op.branch_handle)

            elif op.op_type == "rollback":
                assert op.target_step is not None
                bid = handle_to_branch_id[op.branch_handle]
                t0 = time.perf_counter()
                manager.rollback(bid, op.target_step)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["rollback"].append(dt * 1e6)
                oracle.rollback(op.branch_handle, op.target_step)

            elif op.op_type == "patch":
                assert op.step_idx is not None and op.chunk_id is not None and op.nbytes is not None
                bid = handle_to_branch_id[op.branch_handle]
                chunk = _make_chunk(op.chunk_id, op.nbytes)
                t0 = time.perf_counter()
                manager.patch_chunk(bid, op.step_idx, chunk)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["patch"].append(dt * 1e6)
                oracle.patch_chunk(op.branch_handle, op.step_idx, chunk)

            elif op.op_type == "splice":
                assert (
                    op.src_branch_handle is not None
                    and op.start_step is not None
                    and op.end_step is not None
                )
                dst_bid = handle_to_branch_id[op.branch_handle]
                src_bid = handle_to_branch_id[op.src_branch_handle]
                t0 = time.perf_counter()
                manager.splice(dst_bid, src_bid, op.start_step, op.end_step)
                dt = time.perf_counter() - t0
                total_cpu_s += dt
                result.latencies_us["splice"].append(dt * 1e6)
                oracle.splice(op.branch_handle, op.src_branch_handle, op.start_step, op.end_step)

            elif op.op_type == "execute_batch":
                assert op.batch_handles is not None
                err, pure_s = verify_batch_execution(
                    manager=manager,
                    hw=hw,
                    oracle=oracle,
                    handle_to_branch_id=handle_to_branch_id,
                    batch_handles=list(op.batch_handles),
                )
                total_cpu_s += pure_s
                result.latencies_us["execute_batch"].append(pure_s * 1e6)
                if err is not None:
                    result.completed_ops = step_idx + 1
                    result.error_message = f"Step {step_idx} (execute_batch): {err}"
                    return _finalize_hw_metrics(result, hw, total_cpu_s)

        except Exception as exc:
            result.completed_ops = step_idx
            result.error_message = f"Step {step_idx} ({op.op_type}) raised {type(exc).__name__}: {exc}"
            return _finalize_hw_metrics(result, hw, total_cpu_s)

        op_cpu_ms = (total_cpu_s - prev_cpu_s) * 1000.0 if "prev_cpu_s" in locals() else 0.0
        if max_op_cpu_ms > 0 and op_cpu_ms > max_op_cpu_ms:
            result.completed_ops = step_idx + 1
            result.error_message = (
                f"Step {step_idx} ({op.op_type}) exceeded CPU timeout: "
                f"{op_cpu_ms:.1f}ms > {max_op_cpu_ms:.1f}ms"
            )
            return _finalize_hw_metrics(result, hw, total_cpu_s)

        result.completed_ops = step_idx + 1
        hw_stats = hw.get_hw_stats()
        result.pcie_trace_mb.append(hw_stats["pcie_total_bytes"] / (1024.0 * 1024.0))
        result.ram_trace_mb.append(hw_stats["current_ram_bytes"] / (1024.0 * 1024.0))

    # Final exhaustive verification of every surviving branch
    if oracle.branches:
        err, pure_s = verify_batch_execution(
            manager=manager,
            hw=hw,
            oracle=oracle,
            handle_to_branch_id=handle_to_branch_id,
            batch_handles=list(oracle.branches.keys()),
        )
        total_cpu_s += pure_s
        if err is not None:
            result.error_message = f"Final verification failed: {err}"
            return _finalize_hw_metrics(result, hw, total_cpu_s)

    stats = manager.get_stats()
    if int(stats.get("active_branches", -1)) != len(oracle.branches):
        result.error_message = (
            f"Final active_branches mismatch: expected {len(oracle.branches)}, "
            f"got {stats.get('active_branches')}"
        )
        return _finalize_hw_metrics(result, hw, total_cpu_s)

    result.passed = True
    return _finalize_hw_metrics(result, hw, total_cpu_s)
