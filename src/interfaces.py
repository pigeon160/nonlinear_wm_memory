"""Core data structures, exceptions, and abstract interfaces for two-tier nonlinear DAG memory management."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
import random
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from src.hardware import HardwareSimulator


class HardwareError(Exception):
    """Base exception for simulated hardware violations."""


class VRAMOutOfBoundsError(HardwareError):
    """Raised when a VRAM access exceeds `[0, vram_capacity_bytes)`."""


class RAMCapacityExceededError(HardwareError):
    """Raised when Host RAM allocation exceeds `ram_capacity_bytes`."""


class InvalidRAMHandleError(HardwareError, KeyError):
    """Raised when accessing or freeing a non-existent or already-freed Host RAM handle."""


def compute_bytes_digest(data: bytes) -> str:
    """Compute a fast deterministic BLAKE2b content fingerprint for verification."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


@dataclass(frozen=True)
class VRAMSlice:
    """Describes a contiguous byte slice `[offset, offset + nbytes)` inside physical VRAM."""

    offset: int
    nbytes: int


class KVChunk:
    """Variable-length KV cache chunk with encapsulated private byte payload.

    Publicly exposes only ``chunk_id`` and ``nbytes``.
    The underlying ``_payload`` attribute is strictly private and reserved for
    ``HardwareSimulator`` and ``Verifier``; solver implementations must never read
    or cache ``_payload`` outside the hardware simulator.
    """

    __slots__ = ("chunk_id", "nbytes", "_payload")

    def __init__(self, chunk_id: int, payload: bytes) -> None:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError(f"payload must be bytes-like, got {type(payload).__name__}")
        raw = bytes(payload)
        if len(raw) == 0:
            raise ValueError("KVChunk payload must be non-empty (nbytes >= 1).")
        self.chunk_id: int = int(chunk_id)
        self.nbytes: int = len(raw)
        self._payload: bytes = raw

    def __repr__(self) -> str:
        return f"KVChunk(chunk_id={self.chunk_id}, nbytes={self.nbytes})"

    @classmethod
    def create(
        cls,
        chunk_id: int,
        nbytes: int,
        seed: Optional[int] = None,
    ) -> KVChunk:
        """Create a deterministic variable-length KVChunk of `nbytes` bytes."""
        if nbytes < 1:
            raise ValueError(f"nbytes must be >= 1, got {nbytes}")
        gen_seed = ((chunk_id + 1) * 0x9E3779B97F4A7C15 ^ nbytes) if seed is None else seed
        rng = random.Random(gen_seed & 0xFFFFFFFFFFFFFFFF)
        payload = rng.randbytes(nbytes)
        return cls(chunk_id=chunk_id, payload=payload)


class BaseWindowManager(ABC):
    """Abstract interface for two-tier heterogeneous nonlinear DAG window memory managers.

    Contract overview:
        - Physical memory is managed exclusively through ``self.hw`` (``HardwareSimulator``),
          comprising a fixed-size byte-addressed VRAM buffer and a Host RAM block pool.
        - Zero-OOM guarantee: as long as every single branch's own active window total
          byte size does not exceed ``hw.vram_capacity_bytes``, no operation may OOM.
        - Step indexing:
            * ``init_root(initial_chunk)`` creates a root branch at logical step ``0``
              (window length = 1).
            * ``append_chunk(branch_id, chunk)`` appends one chunk and increments
              ``current_step`` by 1; if window length exceeds ``window_size``, the oldest
              chunk is evicted from the branch's active window.
            * Retained logical steps for a branch are
              ``[earliest_step, current_step]`` where
              ``earliest_step = current_step - window_len + 1``.
        - Nonlinear mutations & write isolation:
            * ``fork``, ``rollback``, ``patch_chunk``, ``splice`` (including self-splice
              where ``dst_branch_id == src_branch_id``), and ``prune`` must preserve
              strict cross-branch isolation: mutating or pruning one branch must never
              corrupt any other live branch.
        - Batch execution:
            * ``execute_batch(branch_ids, consumer_fn)`` must ensure that for every
              ``bid`` in ``branch_ids`` (in any solver-chosen order), its full active
              window is simultaneously resident and valid in physical VRAM when invoking
              ``consumer_fn(bid, slices)`` exactly once.
    """

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.hw = hw
        self.window_size = window_size

    @abstractmethod
    def init_root(self, initial_chunk: KVChunk) -> int:
        """Create the initial branch at step 0 with `initial_chunk` and return its `branch_id`."""

    @abstractmethod
    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        """Advance `branch_id` by one step with `chunk`, enforcing `window_size`."""

    @abstractmethod
    def fork(self, src_branch_id: int) -> int:
        """Create an independent branch from the current state of `src_branch_id` and return its `branch_id`."""

    @abstractmethod
    def prune(self, branch_id: int) -> None:
        """Destroy `branch_id` and reclaim any storage no longer needed."""

    @abstractmethod
    def rollback(self, branch_id: int, target_step: int) -> None:
        """Revert `branch_id` to `target_step` (inclusive) within its retained window."""

    @abstractmethod
    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        """Replace the chunk at retained logical step `step_idx` of `branch_id` with `new_chunk`.

        `new_chunk.nbytes` may be larger than, equal to, or smaller than the previous chunk.
        Must not affect any other live branch.
        """

    @abstractmethod
    def splice(
        self,
        dst_branch_id: int,
        src_branch_id: int,
        start_step: int,
        end_step: int,
    ) -> None:
        """Append the retained slice `[start_step, end_step)` of `src_branch_id` onto `dst_branch_id`.

        Must support both cross-branch splicing and self-splicing (`dst_branch_id == src_branch_id`).
        Advances `dst_branch_id`'s `current_step` by `end_step - start_step` and enforces `window_size`.
        """

    @abstractmethod
    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        """Materialize each branch in `branch_ids` into physical VRAM and invoke `consumer_fn(bid, slices)`.

        The solver may choose any execution order over `branch_ids`, provided every
        branch is consumed exactly once while all of its active window slices hold
        valid bytes in VRAM.
        """

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Return manager & hardware summary metrics (must include `active_branches` and `window_size`)."""
