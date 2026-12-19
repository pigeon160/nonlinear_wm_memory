"""Simple single-threaded VRAM (bytearray) + Host RAM (dict) simulator with linear timing estimates."""

from __future__ import annotations

from typing import Any

from src.interfaces import (
    InvalidRAMHandleError,
    KVChunk,
    RAMCapacityExceededError,
    VRAMOutOfBoundsError,
)


class HardwareSimulator:
    """Simulates a byte-addressed VRAM buffer paired with a handle-addressed Host RAM pool.

    Timing model:
        - PCIe transfer (H2D / D2H / ingest_to_ram):
          ``pcie_latency_us + nbytes / (pcie_bandwidth_gbps * 1e3)`` microseconds.
        - HBM internal access (ingest_to_vram / vram_memmove):
          ``nbytes / (hbm_bandwidth_gbps * 1e3)`` microseconds.
    """

    def __init__(
        self,
        vram_capacity_bytes: int,
        ram_capacity_bytes: int,
        pcie_bandwidth_gbps: float = 32.0,
        pcie_latency_us: float = 15.0,
        hbm_bandwidth_gbps: float = 1000.0,
    ) -> None:
        if vram_capacity_bytes < 1:
            raise ValueError(f"vram_capacity_bytes must be >= 1, got {vram_capacity_bytes}")
        if ram_capacity_bytes < 1:
            raise ValueError(f"ram_capacity_bytes must be >= 1, got {ram_capacity_bytes}")
        if pcie_bandwidth_gbps <= 0:
            raise ValueError(f"pcie_bandwidth_gbps must be > 0, got {pcie_bandwidth_gbps}")
        if pcie_latency_us < 0:
            raise ValueError(f"pcie_latency_us must be >= 0, got {pcie_latency_us}")
        if hbm_bandwidth_gbps <= 0:
            raise ValueError(f"hbm_bandwidth_gbps must be > 0, got {hbm_bandwidth_gbps}")

        self.vram_capacity_bytes: int = int(vram_capacity_bytes)
        self.ram_capacity_bytes: int = int(ram_capacity_bytes)
        self.pcie_bandwidth_gbps: float = float(pcie_bandwidth_gbps)
        self.pcie_latency_us: float = float(pcie_latency_us)
        self.hbm_bandwidth_gbps: float = float(hbm_bandwidth_gbps)

        self._vram: bytearray = bytearray(self.vram_capacity_bytes)
        self._ram_store: dict[int, bytes] = {}
        self._next_ram_handle: int = 1
        self._current_ram_bytes: int = 0

        # Cumulative hardware telemetry
        self.peak_ram_bytes: int = 0
        self.pcie_h2d_bytes: int = 0
        self.pcie_d2h_bytes: int = 0
        self.vram_internal_copy_bytes: int = 0
        self.total_ingested_bytes: int = 0
        self.simulated_hw_time_us: float = 0.0

    def _check_vram_bounds(self, offset: int, nbytes: int) -> None:
        if offset < 0 or nbytes < 0 or offset + nbytes > self.vram_capacity_bytes:
            raise VRAMOutOfBoundsError(
                f"VRAM access [{offset}, {offset + nbytes}) out of bounds "
                f"[0, {self.vram_capacity_bytes})."
            )

    def _pcie_time_us(self, nbytes: int) -> float:
        if nbytes <= 0:
            return 0.0
        return self.pcie_latency_us + nbytes / (self.pcie_bandwidth_gbps * 1e3)

    def _hbm_time_us(self, nbytes: int) -> float:
        if nbytes <= 0:
            return 0.0
        return nbytes / (self.hbm_bandwidth_gbps * 1e3)

    def _allocate_ram(self, data: bytes) -> int:
        nbytes = len(data)
        if self._current_ram_bytes + nbytes > self.ram_capacity_bytes:
            raise RAMCapacityExceededError(
                f"Host RAM capacity exceeded: current={self._current_ram_bytes}, "
                f"requested={nbytes}, capacity={self.ram_capacity_bytes}."
            )
        handle = self._next_ram_handle
        self._next_ram_handle += 1
        self._ram_store[handle] = data
        self._current_ram_bytes += nbytes
        if self._current_ram_bytes > self.peak_ram_bytes:
            self.peak_ram_bytes = self._current_ram_bytes
        return handle

    # ------------------------------------------------------------------
    # Solver-facing hardware primitives
    # ------------------------------------------------------------------

    def ingest_to_vram(self, chunk: KVChunk, vram_offset: int) -> None:
        """Write a newly produced chunk directly into VRAM at `vram_offset` (HBM write only)."""
        nbytes = chunk.nbytes
        self._check_vram_bounds(vram_offset, nbytes)
        self._vram[vram_offset : vram_offset + nbytes] = chunk._payload
        self.total_ingested_bytes += nbytes
        self.simulated_hw_time_us += self._hbm_time_us(nbytes)

    def ingest_to_ram(self, chunk: KVChunk) -> int:
        """Write a newly produced chunk directly to Host RAM, returning its `ram_handle` (counts PCIe D2H)."""
        nbytes = chunk.nbytes
        handle = self._allocate_ram(chunk._payload)
        self.pcie_d2h_bytes += nbytes
        self.total_ingested_bytes += nbytes
        self.simulated_hw_time_us += self._pcie_time_us(nbytes)
        return handle

    def pcie_d2h(self, vram_offset: int, nbytes: int) -> int:
        """Copy `[vram_offset, vram_offset + nbytes)` from VRAM to Host RAM and return a new `ram_handle`."""
        self._check_vram_bounds(vram_offset, nbytes)
        data = bytes(self._vram[vram_offset : vram_offset + nbytes])
        handle = self._allocate_ram(data)
        self.pcie_d2h_bytes += nbytes
        self.simulated_hw_time_us += self._pcie_time_us(nbytes)
        return handle

    def pcie_h2d(self, ram_handle: int, vram_offset: int) -> None:
        """Copy the Host RAM block referenced by `ram_handle` into VRAM starting at `vram_offset`."""
        if ram_handle not in self._ram_store:
            raise InvalidRAMHandleError(f"Invalid or already freed ram_handle={ram_handle}.")
        data = self._ram_store[ram_handle]
        nbytes = len(data)
        self._check_vram_bounds(vram_offset, nbytes)
        self._vram[vram_offset : vram_offset + nbytes] = data
        self.pcie_h2d_bytes += nbytes
        self.simulated_hw_time_us += self._pcie_time_us(nbytes)

    def ram_free(self, ram_handle: int) -> None:
        """Release the Host RAM block referenced by `ram_handle`."""
        if ram_handle not in self._ram_store:
            raise InvalidRAMHandleError(f"Invalid or already freed ram_handle={ram_handle}.")
        data = self._ram_store.pop(ram_handle)
        self._current_ram_bytes -= len(data)

    def vram_memmove(self, src_offset: int, dst_offset: int, nbytes: int) -> None:
        """Move `nbytes` bytes inside VRAM from `src_offset` to `dst_offset` (overlap-safe)."""
        self._check_vram_bounds(src_offset, nbytes)
        self._check_vram_bounds(dst_offset, nbytes)
        if nbytes == 0 or src_offset == dst_offset:
            return
        tmp = bytes(self._vram[src_offset : src_offset + nbytes])
        self._vram[dst_offset : dst_offset + nbytes] = tmp
        self.vram_internal_copy_bytes += nbytes
        self.simulated_hw_time_us += self._hbm_time_us(nbytes)

    # ------------------------------------------------------------------
    # Verifier & telemetry helpers
    # ------------------------------------------------------------------

    def read_vram_raw(self, offset: int, nbytes: int) -> bytes:
        """Verifier-only raw read of physical VRAM bytes `[offset, offset + nbytes)`."""
        self._check_vram_bounds(offset, nbytes)
        return bytes(self._vram[offset : offset + nbytes])

    def get_hw_stats(self) -> dict[str, Any]:
        """Return a snapshot of hardware memory usage, traffic, and simulated time."""
        return {
            "vram_capacity_bytes": self.vram_capacity_bytes,
            "ram_capacity_bytes": self.ram_capacity_bytes,
            "current_ram_bytes": self._current_ram_bytes,
            "peak_ram_bytes": self.peak_ram_bytes,
            "live_ram_handles": len(self._ram_store),
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "pcie_d2h_bytes": self.pcie_d2h_bytes,
            "pcie_total_bytes": self.pcie_h2d_bytes + self.pcie_d2h_bytes,
            "vram_internal_copy_bytes": self.vram_internal_copy_bytes,
            "total_ingested_bytes": self.total_ingested_bytes,
            "simulated_hw_time_us": self.simulated_hw_time_us,
        }
