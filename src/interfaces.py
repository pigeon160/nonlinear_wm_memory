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

    Formal state model & invariants:
        - Let ``W = self.window_size`` (``W >= 1``). At any point, the manager maintains
          a set of live branch IDs ``B``, where each branch ``b in B`` has logical state
          ``S(b) = (seq_b, t_b)``:
            * ``seq_b = [c_0, c_1, ..., c_{L-1}]`` is an ordered sequence of ``KVChunk``
              payloads with ``1 <= L <= W``.
            * ``t_b >= 0`` is the current logical step of branch ``b``.
            * The retained logical step interval is ``[e_b, t_b]``, where
              ``e_b = t_b - L + 1``; element ``seq_b[k]`` corresponds to logical step
              ``e_b + k`` (for ``0 <= k < L``).
        - Zero-OOM invariant:
            * As long as ``sum(c.nbytes for c in seq_b) <= hw.vram_capacity_bytes`` holds
              for every ``b in B``, no operation may fail with OOM.
        - Cross-branch isolation invariant:
            * Every mutating operation on ``b`` (or ``dst``) affects only the target
              branch's logical state ``S(b)``; for all ``b' in B - {b}``, ``S(b')``
              must remain identical.

    Contract overview:
        - Physical memory is managed exclusively through ``self.hw`` (``HardwareSimulator``).
        - ``KVChunk.data`` / ``_payload`` is immutable; solvers must never store or read
          ``_payload`` outside ``self.hw``.
    """

    def __init__(self, hw: HardwareSimulator, window_size: int) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.hw = hw
        self.window_size = window_size

    @abstractmethod
    def init_root(self, initial_chunk: KVChunk) -> int:
        """Allocate a new branch ``b not in B`` with ``S(b) = ([initial_chunk], 0)`` and return ``b``."""

    @abstractmethod
    def append_chunk(self, branch_id: int, chunk: KVChunk) -> None:
        """Append ``chunk`` to ``branch_id``.

        Precondition: ``branch_id in B`` (else raise ``KeyError``).
        Transition: ``seq' = (seq + [chunk])[-W:]``, ``t' = t + 1``.
        """

    @abstractmethod
    def fork(self, src_branch_id: int) -> int:
        """Fork an independent branch ``b_new not in B`` from ``src_branch_id``.

        Precondition: ``src_branch_id in B`` (else raise ``KeyError``).
        Transition: ``B' = B U {b_new}``, ``S(b_new) = (list(seq_src), t_src)``.
        """

    @abstractmethod
    def prune(self, branch_id: int) -> None:
        """Destroy ``branch_id`` and reclaim any storage no longer referenced by ``B - {branch_id}``.

        Precondition: ``branch_id in B`` (else raise ``KeyError``).
        Transition: ``B' = B - {branch_id}``.
        """

    @abstractmethod
    def rollback(self, branch_id: int, target_step: int) -> None:
        """Revert ``branch_id`` to retained logical step ``target_step`` (inclusive).

        Preconditions:
            - ``branch_id in B`` (else raise ``KeyError``).
            - ``e_b <= target_step <= t_b`` (else raise ``ValueError``).
        Transition: ``seq' = seq[: target_step - e_b + 1]``, ``t' = target_step``.
        """

    @abstractmethod
    def patch_chunk(self, branch_id: int, step_idx: int, new_chunk: KVChunk) -> None:
        """Replace the chunk at retained logical step ``step_idx`` of ``branch_id`` with ``new_chunk``.

        Preconditions:
            - ``branch_id in B`` (else raise ``KeyError``).
            - ``e_b <= step_idx <= t_b`` (else raise ``ValueError``).
        Transition: ``seq'[step_idx - e_b] = new_chunk`` (``t' = t_b`` unchanged), where
        ``new_chunk.nbytes`` may be larger than, equal to, or smaller than the prior chunk.
        """

    @abstractmethod
    def splice(
        self,
        dst_branch_id: int,
        src_branch_id: int,
        start_step: int,
        end_step: int,
    ) -> None:
        """Append the retained slice ``[start_step, end_step)`` of ``src_branch_id`` onto ``dst_branch_id``.

        Preconditions:
            - ``dst_branch_id in B`` and ``src_branch_id in B`` (else raise ``KeyError``).
            - ``e_src <= start_step <= end_step <= t_src + 1`` (else raise ``ValueError``).
        Transition (evaluated atomically on pre-state, supporting ``dst_branch_id == src_branch_id``):
            Let ``seg = seq_src[start_step - e_src : end_step - e_src]`` and ``k = len(seg)``.
            ``seq_dst' = (seq_dst + seg)[-W:]``, ``t_dst' = t_dst + k``.
        """

    @abstractmethod
    def execute_batch(
        self,
        branch_ids: list[int],
        consumer_fn: Callable[[int, list[VRAMSlice]], None],
    ) -> None:
        """Materialize each branch in ``branch_ids`` into physical VRAM and invoke ``consumer_fn(bid, slices)``.

        Precondition: every ``bid in branch_ids`` belongs to ``B`` (else raise ``KeyError``).
        Postcondition: ``consumer_fn`` is invoked once per ``bid in branch_ids`` (in any
        solver-chosen permutation) while ``hw.read_vram_raw(s.offset, s.nbytes)`` for
        ``s in slices`` equals the exact byte sequence of ``seq_bid``.
        """

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """Return manager & hardware summary metrics (must include `active_branches` and `window_size`)."""
