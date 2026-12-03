"""Lightweight adapter skeleton for integrating real causal video world models (e.g., CausVid / Self-Forcing).

Demonstrates how variable-length per-chunk KV cache tensors are serialized into `KVChunk`
payloads, managed through `HardwareSimulator` + `BaseWindowManager`, and materialized
inside `execute_batch` via `VRAMSlice` descriptors.
"""

from __future__ import annotations

from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.baseline_naive import NaiveLinearWindowManager
from src.hardware import HardwareSimulator
from src.interfaces import BaseWindowManager, KVChunk, VRAMSlice


class VideoWorldModelHook:
    """Adapter skeleton bridging a causal video DiT KV cache with `HardwareSimulator` & `BaseWindowManager`."""

    def __init__(
        self,
        hw: HardwareSimulator,
        memory_manager: BaseWindowManager,
        num_layers: int = 8,
        num_heads: int = 4,
        head_dim: int = 32,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.hw = hw
        self.memory_manager = memory_manager
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self._elem_bytes = torch.tensor([], dtype=dtype).element_size()
        self._bytes_per_token = num_layers * num_heads * head_dim * self._elem_bytes
        self._next_chunk_id = 0

    def pack_kv_tensor(self, kv_tensor: torch.Tensor) -> KVChunk:
        """Serialize a variable-token KV tensor `[L, H, T_i, D]` into an encapsulated `KVChunk`."""
        if kv_tensor.ndim != 4:
            raise ValueError(f"Expected 4D KV tensor [L, H, T, D], got shape {tuple(kv_tensor.shape)}")
        if (kv_tensor.shape[0], kv_tensor.shape[1], kv_tensor.shape[3]) != (
            self.num_layers,
            self.num_heads,
            self.head_dim,
        ):
            raise ValueError(
                f"Expected (L, H, D)=({self.num_layers}, {self.num_heads}, {self.head_dim}), "
                f"got ({kv_tensor.shape[0]}, {kv_tensor.shape[1]}, {kv_tensor.shape[3]})"
            )
        raw = kv_tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        cid = self._next_chunk_id
        self._next_chunk_id += 1
        return KVChunk(chunk_id=cid, payload=raw)

    def unpack_vram_slices(self, slices: list[VRAMSlice]) -> torch.Tensor:
        """Reconstruct a concatenated attention context tensor `[L, H, sum(T_i), D]` from VRAM slices."""
        tensors: list[torch.Tensor] = []
        for slc in slices:
            raw = self.hw.read_vram_raw(slc.offset, slc.nbytes)
            if slc.nbytes % self._bytes_per_token != 0:
                raise ValueError(
                    f"Slice byte length {slc.nbytes} not divisible by bytes_per_token={self._bytes_per_token}"
                )
            num_tokens = slc.nbytes // self._bytes_per_token
            u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
            t = u8.view(self.dtype).reshape(self.num_layers, self.num_heads, num_tokens, self.head_dim)
            tensors.append(t)
        return torch.cat(tensors, dim=2)

    @torch.no_grad()
    def dummy_model_step(self, context_kv: torch.Tensor, action_token: int, num_tokens: int) -> torch.Tensor:
        """Placeholder for one causal video DiT forward pass producing `num_tokens` new KV tokens."""
        _ = context_kv.shape
        gen = torch.Generator(device="cpu").manual_seed(action_token + 1000)
        return torch.randn(
            (self.num_layers, self.num_heads, num_tokens, self.head_dim),
            generator=gen,
            dtype=self.dtype,
        )


def run_demo() -> None:
    """Run a local dummy multi-branch DAG video rollout using `HardwareSimulator` and `execute_batch`."""
    hw = HardwareSimulator(vram_capacity_bytes=512 * 1024, ram_capacity_bytes=16 * 1024 * 1024)
    manager = NaiveLinearWindowManager(hw=hw, window_size=8)
    hook = VideoWorldModelHook(hw=hw, memory_manager=manager)

    # 1. Seed root timeline with variable token counts (2, 4, 6 tokens)
    seed_kv = hook.dummy_model_step(torch.empty(0), action_token=0, num_tokens=2)
    root = manager.init_root(hook.pack_kv_tensor(seed_kv))
    for step, tok in enumerate((4, 6, 2), start=1):
        manager.append_chunk(root, hook.pack_kv_tensor(hook.dummy_model_step(torch.empty(0), step, tok)))

    # 2. Fork into interactive branches, patch one historical chunk, and cross-branch splice
    branch_a = manager.fork(root)
    branch_b = manager.fork(root)

    manager.patch_chunk(
        branch_a,
        step_idx=1,
        new_chunk=hook.pack_kv_tensor(hook.dummy_model_step(torch.empty(0), 50, num_tokens=8)),
    )
    manager.splice(dst_branch_id=branch_b, src_branch_id=branch_a, start_step=1, end_step=3)

    # 3. Execute a batch over all live branches and advance each using its VRAM-resident context
    next_chunks: dict[int, KVChunk] = {}

    def _step_consumer(bid: int, slices: list[VRAMSlice]) -> None:
        ctx = hook.unpack_vram_slices(slices)
        new_kv = hook.dummy_model_step(ctx, action_token=200 + bid, num_tokens=4)
        next_chunks[bid] = hook.pack_kv_tensor(new_kv)

    manager.execute_batch([root, branch_a, branch_b], _step_consumer)
    for bid, chunk in next_chunks.items():
        manager.append_chunk(bid, chunk)

    # 4. Rollback & prune
    manager.rollback(branch_a, target_step=2)
    manager.prune(branch_b)

    stats = manager.get_stats()
    print(
        f"Demo finished | active_branches={stats['active_branches']} | "
        f"pcie_total_kb={stats['pcie_total_bytes'] / 1024:.1f} | "
        f"peak_ram_kb={stats['peak_ram_bytes'] / 1024:.1f} | "
        f"sim_hw_time_us={stats['simulated_hw_time_us']:.1f}"
    )


if __name__ == "__main__":
    run_demo()
