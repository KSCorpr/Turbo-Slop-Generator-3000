"""Two-slot contiguous pinned ring-buffer streamer for PyTorch DiT models.

Adapted from ComfyUI-StrataRing (https://github.com/alexeyvolkoff/ComfyUI-StrataRing,
Apache-2.0, inspired by Niko1221/Strata) for standalone Diffusers / PyTorch runners
such as Kandinsky ImageSR 2.0.

Key properties:
  1. Contiguous 256-byte-aligned pinned host slabs (`pin_memory=True`) -> 1 coalesced
     `cudaMemcpyAsync` per DiT block instead of dozens of fragmented tensor transfers.
  2. Immediate per-block unpinned tensor release during packing -> ~1x host RAM peak
     instead of 2x (friendly to 16-32 GB RAM machines).
  3. Pre-allocated 2-slot ping-pong GPU arena -> zero runtime `cudaMalloc`/free stalls.
  4. Cross-tile / cross-step lookahead prefetch (handles both even and odd streamed
     block counts via dynamic start-slot parity).
  5. Auto-hybrid interleaved VRAM cache -> permanently pins evenly spaced blocks in
     spare VRAM above headroom so DMA has wider compute windows between streamed blocks.
"""
from __future__ import annotations

import copy
import dataclasses
import gc
import time
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn


@dataclasses.dataclass(frozen=True)
class _SlabEntry:
    name: str
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int
    is_param: bool


def _materialize_entry_view(slab: torch.Tensor, entry: _SlabEntry) -> torch.Tensor:
    return slab[entry.offset : entry.offset + entry.nbytes].view(entry.dtype).view(entry.shape)


def _pack_entry_into_slab(slab: torch.Tensor, raw: torch.Tensor, entry: _SlabEntry) -> None:
    _materialize_entry_view(slab, entry).copy_(raw.detach().cpu())


def _get_parent_and_leaf(module: nn.Module, qualname: str) -> tuple[nn.Module, str]:
    parts = qualname.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def _set_nested_tensor(
    module: nn.Module,
    qualname: str,
    new_tensor: torch.Tensor,
    is_param: bool,
) -> None:
    parent, leaf = _get_parent_and_leaf(module, qualname)
    if is_param:
        old = getattr(parent, leaf)
        if isinstance(old, nn.Parameter) and type(old.data) is torch.Tensor and type(new_tensor) is torch.Tensor:
            if old.requires_grad:
                old.requires_grad_(False)
            old.data = new_tensor
        else:
            setattr(parent, leaf, nn.Parameter(new_tensor, requires_grad=False))
    else:
        parent._buffers[leaf] = new_tensor


def _empty_shell(block: nn.Module) -> nn.Module:
    """Copy the structure once without duplicating a block's weight storage."""
    memo = {id(p): nn.Parameter(torch.empty(0, dtype=p.dtype), requires_grad=False)
            for p in block.parameters()}
    memo.update({id(b): torch.empty(0, dtype=b.dtype) for b in block.buffers()})
    return copy.deepcopy(block, memo)


def _resident_count(n_layers, slab_bytes, free_bytes, headroom_bytes, cap_bytes=None):
    """Fully resident models need no streaming slots. Otherwise reserve two."""
    slots = max(0, free_bytes - headroom_bytes) // slab_bytes
    cap = n_layers if cap_bytes is None else min(n_layers, cap_bytes // slab_bytes)
    if slots >= n_layers and cap == n_layers:
        return n_layers
    return min(cap, max(0, slots - 2))


def _compute_interleaved_resident_indices(n_layers: int, num_resident: int) -> set[int]:
    """Select `num_resident` evenly interleaved block indices across [0, n_layers)."""
    num_resident = max(0, min(num_resident, n_layers))
    if num_resident == 0:
        return set()
    if num_resident >= n_layers:
        return set(range(n_layers))
    step = n_layers / num_resident
    indices: set[int] = set()
    for k in range(num_resident):
        idx = int(round((k + 0.5) * step)) % n_layers
        while idx in indices:
            idx = (idx + 1) % n_layers
        indices.add(idx)
    return indices


def inspect_homogeneous_module_list(
    blocks: nn.ModuleList,
    min_blocks: int = 2,
    min_total_bytes: int = 0,
) -> Optional[tuple[list[_SlabEntry], int, int]]:
    """Verify every block in `blocks` shares identical plain-tensor parameter/buffer layout."""
    if not isinstance(blocks, nn.ModuleList) or len(blocks) < min_blocks:
        return None

    blk0 = blocks[0]
    entries: list[_SlabEntry] = []
    offset = 0
    for name, param in blk0.named_parameters():
        raw = param.data
        if type(raw) is not torch.Tensor:
            return None
        offset = (offset + 255) & ~255
        nbytes = raw.numel() * raw.element_size()
        entries.append(_SlabEntry(name, raw.shape, raw.dtype, offset, nbytes, True))
        offset += nbytes
    for name, buf in blk0.named_buffers():
        if type(buf) is not torch.Tensor:
            return None
        offset = (offset + 255) & ~255
        nbytes = buf.numel() * buf.element_size()
        entries.append(_SlabEntry(name, buf.shape, buf.dtype, offset, nbytes, False))
        offset += nbytes

    if not entries:
        return None

    # 4 KB page-aligned slab size for optimal PCIe hardware DMA.
    slab_bytes = (offset + 4095) & ~4095
    total_bytes = slab_bytes * len(blocks)
    if total_bytes < min_total_bytes:
        return None

    for idx in range(1, len(blocks)):
        blk = blocks[idx]
        p_map = dict(blk.named_parameters())
        b_map = dict(blk.named_buffers())
        if len(p_map) + len(b_map) != len(entries):
            return None
        for entry in entries:
            src = p_map.get(entry.name) if entry.is_param else b_map.get(entry.name)
            if src is None:
                return None
            raw = src.data if entry.is_param else src
            if type(raw) is not torch.Tensor or raw.shape != entry.shape or raw.dtype != entry.dtype:
                return None

    return entries, slab_bytes, total_bytes


class _RingBlockCallable:
    """Lazy proxy yielded by `StrataRingModuleList.__iter__` / `__getitem__`."""

    __slots__ = ("_ring", "_idx")

    def __init__(self, ring: "StrataRingModuleList", idx: int):
        self._ring = ring
        self._idx = idx

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._ring._exec_block(self._idx, args, kwargs)

    def modules(self) -> Iterator[nn.Module]:
        return iter(())

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        return iter(())

    def named_parameters(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, nn.Parameter]]:
        return iter(())

    def __getattr__(self, name: str) -> Any:
        ring = object.__getattribute__(self, "_ring")
        idx = object.__getattribute__(self, "_idx")
        res_blk = ring._resident_blocks.get(idx)
        if res_blk is not None:
            return getattr(res_blk, name)
        return getattr(ring._slot_templates[0], name)


class StrataRingModuleList(nn.Module):
    """Drop-in replacement for a DiT's homogeneous `nn.ModuleList`.

    Slabs and shells live outside PyTorch's `_modules`/`_parameters`/`_buffers`
    registries so `transformer.to("cuda")` moves only small head/tail modules while
    the ring streams transformer blocks asynchronously over PCIe DMA.
    """

    def __init__(
        self,
        orig_blocks: nn.ModuleList,
        device: str | torch.device = "cuda",
        enable_timing: bool = True,
        pin_memory: bool = True,
    ):
        super().__init__()
        spec = inspect_homogeneous_module_list(orig_blocks, min_blocks=2, min_total_bytes=0)
        if spec is None:
            raise TypeError("orig_blocks is not a homogeneous ModuleList")
        entries, slab_bytes, total_bytes = spec

        self._n_layers: int = len(orig_blocks)
        self._device: torch.device = torch.device(device)
        self._enable_timing: bool = enable_timing
        self._entries: list[_SlabEntry] = entries
        self.slab_bytes: int = slab_bytes
        self.total_bytes: int = total_bytes
        self.total_gb: float = total_bytes / 1e9

        use_pin = bool(pin_memory) and self._device.type == "cuda" and torch.cuda.is_available()

        # Keep the original ModuleList valid until GPU setup succeeds. Its
        # tensors become views into each packed slab, so a failed allocation
        # can fall back to Diffusers without loading or duplicating the model.
        blueprint = _empty_shell(orig_blocks[0])
        object.__setattr__(self, "_blueprint_shell", blueprint)
        self._slot_templates = [copy.deepcopy(blueprint), copy.deepcopy(blueprint)]
        t0 = time.perf_counter()
        self._host_slabs: list[torch.Tensor] = []
        for blk in orig_blocks:
            p_map = dict(blk.named_parameters())
            b_map = dict(blk.named_buffers())
            slab = torch.empty(self.slab_bytes, dtype=torch.uint8, pin_memory=use_pin)
            for entry in self._entries:
                src = p_map[entry.name].data if entry.is_param else b_map[entry.name]
                _pack_entry_into_slab(slab, src, entry)
                _set_nested_tensor(blk, entry.name, _materialize_entry_view(slab, entry),
                                   is_param=entry.is_param)
            self._host_slabs.append(slab)
        self.pack_s = time.perf_counter() - t0

        self._gpu_ready: bool = False
        self._dev_slabs: list[torch.Tensor] = []
        self._resident_indices: set[int] = set()
        self._resident_slabs: dict[int, torch.Tensor] = {}
        self._resident_blocks: dict[int, nn.Module] = {}
        self._stream_order: list[int] = list(range(self._n_layers))
        self._stream_pos: dict[int, int] = {i: i for i in range(self._n_layers)}

        self._dma_stream: Optional[torch.cuda.Stream] = None
        self._dma_done: list[torch.cuda.Event] = []
        self._comp_done: list[torch.cuda.Event] = []
        self._slot_loaded_idx: list[int] = [-1, -1]
        self._start_slot: int = 0
        self._initialized_events: bool = False

        self._step_count: int = 0
        self._comp_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._dma_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        self._proxies: list[_RingBlockCallable] = [
            _RingBlockCallable(self, i) for i in range(self._n_layers)
        ]

    def __len__(self) -> int:
        return self._n_layers

    @property
    def num_resident_blocks(self) -> int:
        return len(self._resident_indices)

    @property
    def active_vram_bytes(self) -> int:
        if not self._gpu_ready:
            return 0
        return (len(self._dev_slabs) + len(self._resident_slabs)) * self.slab_bytes

    def _clone_shell_for_slab(self, slab: torch.Tensor) -> nn.Module:
        shell = copy.deepcopy(self._blueprint_shell)
        for entry in self._entries:
            _set_nested_tensor(shell, entry.name, _materialize_entry_view(slab, entry), is_param=entry.is_param)
        return shell

    def _bind_template(self, slot: int, slab: torch.Tensor) -> None:
        blk = self._slot_templates[slot]
        for entry in self._entries:
            _set_nested_tensor(blk, entry.name, _materialize_entry_view(slab, entry), is_param=entry.is_param)

    def ensure_gpu_ready(
        self,
        device: Optional[str | torch.device] = None,
        cache_vram_gb: float = -1.0,
        vram_headroom_gb: float = 3.0,
        enable_timing: Optional[bool] = None,
    ) -> int:
        """Allocate the 2-slot GPU ring arena and optional interleaved resident slabs.

        Args:
            device: Target CUDA device (defaults to init device).
            cache_vram_gb:
                `0.0` -> pure 2-slot streaming (minimum VRAM).
                `< 0` -> auto-hybrid: pin interleaved blocks in spare VRAM above headroom.
                `> 0` -> pin up to `cache_vram_gb` GiB (clamped to safe free VRAM).
            vram_headroom_gb: VRAM kept free for activations, attention, and VAE.
        """
        if device is not None:
            new_dev = torch.device(device)
            if new_dev != self._device and self._gpu_ready:
                self.release_gpu()
            self._device = new_dev
        if enable_timing is not None:
            self._enable_timing = enable_timing

        is_cuda = self._device.type == "cuda"
        target_resident = 0
        if is_cuda and cache_vram_gb != 0:
            free_bytes, _ = torch.cuda.mem_get_info(self._device)
            cached_unused = max(
                0,
                torch.cuda.memory_reserved(self._device) - torch.cuda.memory_allocated(self._device),
            )
            target_resident = _resident_count(
                self._n_layers, self.slab_bytes,
                free_bytes + cached_unused + self.active_vram_bytes,
                int(max(0, vram_headroom_gb) * (1024 ** 3)),
                int(cache_vram_gb * (1024 ** 3)) if cache_vram_gb > 0 else None,
            )

        if self._gpu_ready and len(self._resident_indices) == target_resident:
            return target_resident
        if self._gpu_ready:
            self.release_gpu()

        self._resident_indices = _compute_interleaved_resident_indices(self._n_layers, target_resident)
        self._stream_order = [i for i in range(self._n_layers) if i not in self._resident_indices]
        self._stream_pos = {idx: k for k, idx in enumerate(self._stream_order)}

        n_slots = min(2, len(self._stream_order))
        self._dev_slabs = [
            torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            for _ in range(n_slots)
        ]
        for slot in range(n_slots):
            self._bind_template(slot, self._dev_slabs[slot])

        self._resident_slabs = {}
        self._resident_blocks = {}
        for idx in sorted(self._resident_indices):
            r_slab = torch.empty(self.slab_bytes, dtype=torch.uint8, device=self._device)
            # Same stream as the first forward. One stream fence suffices
            # even if inference later uses a different compute stream.
            r_slab.copy_(self._host_slabs[idx], non_blocking=is_cuda)
            self._resident_slabs[idx] = r_slab
            self._resident_blocks[idx] = self._clone_shell_for_slab(r_slab)

        if is_cuda:
            if self._resident_slabs:
                torch.cuda.current_stream(self._device).synchronize()
            self._dma_stream = torch.cuda.Stream(device=self._device)
            self._dma_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
            self._comp_done = [torch.cuda.Event() for _ in range(max(n_slots, 1))]
        else:
            self._dma_stream = None
            self._dma_done = []
            self._comp_done = []
        self._slot_loaded_idx = [-1] * max(n_slots, 1)
        self._start_slot = 0
        self._initialized_events = False
        self._gpu_ready = True
        return len(self._resident_indices)

    def release_gpu(self) -> None:
        """Free GPU VRAM slabs while keeping pinned host slabs warm in CPU RAM."""
        if not self._gpu_ready and not self._dev_slabs and not self._resident_slabs:
            return
        if self._device.type == "cuda":
            try:
                torch.cuda.synchronize(self._device)
            except Exception:
                pass
        for blk in self._slot_templates:
            for entry in self._entries:
                _set_nested_tensor(blk, entry.name, torch.empty(0, dtype=entry.dtype), is_param=entry.is_param)
        self._dev_slabs = []
        self._resident_slabs.clear()
        self._resident_blocks.clear()
        self._resident_indices.clear()
        self._dma_done = []
        self._comp_done = []
        self._dma_stream = None
        self._slot_loaded_idx = [-1, -1]
        self._start_slot = 0
        self._initialized_events = False
        self._gpu_ready = False
        self._comp_events.clear()
        self._dma_events.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _enqueue_prefetch(self, slot: int, layer_idx: int) -> None:
        if self._device.type != "cuda":
            self._dev_slabs[slot].copy_(self._host_slabs[layer_idx], non_blocking=False)
            self._slot_loaded_idx[slot] = layer_idx
            return
        assert self._dma_stream is not None
        with torch.cuda.stream(self._dma_stream):
            self._dma_stream.wait_event(self._comp_done[slot])
            if self._enable_timing:
                ds = torch.cuda.Event(enable_timing=True)
                de = torch.cuda.Event(enable_timing=True)
                ds.record(self._dma_stream)
                self._dev_slabs[slot].copy_(self._host_slabs[layer_idx], non_blocking=True)
                de.record(self._dma_stream)
                self._dma_events.append((ds, de))
            else:
                self._dev_slabs[slot].copy_(self._host_slabs[layer_idx], non_blocking=True)
            self._dma_done[slot].record(self._dma_stream)
        self._slot_loaded_idx[slot] = layer_idx

    def __getitem__(self, idx: int | slice) -> _RingBlockCallable | list[_RingBlockCallable]:
        return self._proxies[idx]

    def __iter__(self) -> Iterator[_RingBlockCallable]:
        return iter(self._proxies)

    def _exec_block(self, idx: int, args: tuple, kwargs: dict) -> Any:
        if not self._gpu_ready:
            self.ensure_gpu_ready()

        is_cuda = self._device.type == "cuda"
        compute_stream = torch.cuda.current_stream(self._device) if is_cuda else None
        if is_cuda and not self._initialized_events:
            for ev in self._comp_done:
                ev.record(compute_stream)
            self._initialized_events = True

        if idx == 0:
            self._step_count += 1

        m = len(self._stream_order)

        if idx in self._resident_indices:
            if idx == 0 and m > 0:
                first_idx = self._stream_order[0]
                slot0 = 0 if m == 1 else self._start_slot
                if self._slot_loaded_idx[slot0] != first_idx:
                    self._enqueue_prefetch(slot0, first_idx)
            return self._exec_resident(idx, args, kwargs)

        k = self._stream_pos[idx]
        if m == 1:
            if self._slot_loaded_idx[0] != idx:
                self._enqueue_prefetch(0, idx)
            if is_cuda:
                compute_stream.wait_event(self._dma_done[0])
            return self._exec_streamed(0, args, kwargs)

        cur = (self._start_slot + k) & 1
        nxt = (cur + 1) & 1

        if self._slot_loaded_idx[cur] != idx:
            self._enqueue_prefetch(cur, idx)
        if is_cuda:
            compute_stream.wait_event(self._dma_done[cur])

        next_idx = self._stream_order[(k + 1) % m]
        if self._slot_loaded_idx[nxt] != next_idx:
            self._enqueue_prefetch(nxt, next_idx)

        out = self._exec_streamed(cur, args, kwargs)
        if k == m - 1:
            self._start_slot = (self._start_slot + m) & 1
        return out

    def _exec_resident(self, idx: int, args: tuple, kwargs: dict) -> Any:
        blk = self._resident_blocks[idx]
        if self._device.type == "cuda" and self._enable_timing:
            compute_stream = torch.cuda.current_stream(self._device)
            cs = torch.cuda.Event(enable_timing=True)
            ce = torch.cuda.Event(enable_timing=True)
            cs.record(compute_stream)
            out = blk(*args, **kwargs)
            ce.record(compute_stream)
            self._comp_events.append((cs, ce))
            return out
        return blk(*args, **kwargs)

    def _exec_streamed(self, slot: int, args: tuple, kwargs: dict) -> Any:
        blk = self._slot_templates[slot]
        if self._device.type == "cuda":
            compute_stream = torch.cuda.current_stream(self._device)
            if self._enable_timing:
                cs = torch.cuda.Event(enable_timing=True)
                ce = torch.cuda.Event(enable_timing=True)
                cs.record(compute_stream)
                out = blk(*args, **kwargs)
                ce.record(compute_stream)
                self._comp_events.append((cs, ce))
            else:
                out = blk(*args, **kwargs)
            self._comp_done[slot].record(compute_stream)
            return out
        return blk(*args, **kwargs)

    def get_stats(self, wall_s: float) -> dict[str, Any]:
        if not self._gpu_ready or self._device.type != "cuda" or not self._comp_events:
            return {
                "num_layers": self._n_layers,
                "resident_blocks": len(self._resident_indices),
                "streamed_blocks": len(self._stream_order),
                "steps_executed": self._step_count,
                "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
                "ring_vram_mb": round(self.active_vram_bytes / (1024 ** 2), 1),
                "total_model_gb": round(self.total_gb, 2),
                "pack_s": round(self.pack_s, 2),
            }
        torch.cuda.synchronize(self._device)
        comp_ms = [s.elapsed_time(e) for s, e in self._comp_events]
        dma_ms = [s.elapsed_time(e) for s, e in self._dma_events]
        avg_comp = sum(comp_ms) / max(len(comp_ms), 1)
        avg_dma = sum(dma_ms) / max(len(dma_ms), 1)
        total_blocks = max(len(comp_ms), 1)
        ms_per_block_wall = (wall_s * 1000.0) / total_blocks
        exposed = max(0.0, ms_per_block_wall - avg_comp)
        hidden_pct = (
            100.0
            if not dma_ms
            else max(0.0, min(100.0, (1.0 - exposed / max(avg_dma, 1e-6)) * 100.0))
        )
        return {
            "num_layers": self._n_layers,
            "resident_blocks": len(self._resident_indices),
            "streamed_blocks": len(self._stream_order),
            "steps_executed": self._step_count,
            "slab_mb": round(self.slab_bytes / (1024 ** 2), 2),
            "ring_vram_mb": round(self.active_vram_bytes / (1024 ** 2), 1),
            "total_model_gb": round(self.total_gb, 2),
            "pack_s": round(self.pack_s, 2),
            "avg_dma_ms": round(avg_dma, 3),
            "avg_compute_ms": round(avg_comp, 3),
            "hidden_dma_pct": round(hidden_pct, 1),
        }
