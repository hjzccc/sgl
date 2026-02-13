"""
KV Cache Offload Manager for Hybrid Attention Models (e.g., Qwen3-Next).

Manages double-buffered GPU slots and CPU pinned memory for offloading
full-attention KV cache during linear attention layer computation.

Architecture:
  - 2 GPU buffer slots (ping-pong) for full attention KV cache
  - N CPU pinned memory buffers (one per full attention layer)
  - Separate CUDA streams for H2D (prefetch) and D2H (offload)
  - CUDA events for synchronization between compute and transfer streams

The layer pattern for Qwen3-Next is:
  [linear, linear, linear, FULL, linear, linear, linear, FULL, ...]
  Full attention layers at indices: 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47

During decode:
  - While computing 3 linear attention layers, the full attention KV cache is NOT needed
  - We offload the just-used KV cache to CPU (D2H) asynchronously
  - We prefetch the next-needed KV cache from CPU to GPU (H2D) asynchronously
  - This reduces GPU KV memory from 12 layers to 2 layers (83% reduction)
"""

import logging
from typing import List, Optional

import torch

logger = logging.getLogger(__name__)


class KVCacheOffloadManager:
    """Manages async CPU<->GPU KV cache transfers for hybrid attention models.

    Uses double-buffering: even-indexed full attention layers use GPU slot 0,
    odd-indexed use GPU slot 1. This fixed mapping is CUDA-graph-friendly
    since buffer addresses never change.
    """

    def __init__(
        self,
        full_attention_layer_ids: List[int],
        num_layers: int,
        gpu_k_buffers: List[torch.Tensor],  # 2 GPU slot K buffers
        gpu_v_buffers: List[torch.Tensor],  # 2 GPU slot V buffers
        device: str = "cuda",
    ):
        """
        Args:
            full_attention_layer_ids: Global layer indices that use full attention
                e.g. [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
            num_layers: Total number of layers in the model (e.g. 48)
            gpu_k_buffers: List of 2 GPU key buffer tensors (the double-buffer slots)
            gpu_v_buffers: List of 2 GPU value buffer tensors
            device: GPU device string
        """
        assert len(gpu_k_buffers) == 2, "Double-buffering requires exactly 2 GPU slots"
        assert len(gpu_v_buffers) == 2

        self.full_attention_layer_ids = full_attention_layer_ids
        self.num_full_attn_layers = len(full_attention_layer_ids)
        self.num_layers = num_layers
        self.device = device

        # GPU double-buffer slots (these are the actual MHATokenToKVPool buffers)
        self.gpu_k_buffers = gpu_k_buffers
        self.gpu_v_buffers = gpu_v_buffers

        # Map full-attn pool index (0..11) to GPU slot (0 or 1)
        # Even pool indices → slot 0, odd → slot 1
        self.pool_idx_to_gpu_slot = {
            i: i % 2 for i in range(self.num_full_attn_layers)
        }

        # Map global layer_id to full-attn pool index
        self.layer_id_to_pool_idx = {
            lid: i for i, lid in enumerate(full_attention_layer_ids)
        }

        # Precompute: for each global layer_id, what's the next full attention layer?
        self._next_full_attn = {}
        self._prev_full_attn = {}
        for i in range(num_layers):
            # Next full attention layer after layer i
            self._next_full_attn[i] = next(
                (lid for lid in full_attention_layer_ids if lid >= i), None
            )
            # Previous full attention layer before layer i (inclusive)
            self._prev_full_attn[i] = next(
                (lid for lid in reversed(full_attention_layer_ids) if lid <= i), None
            )

        # Precompute prefetch trigger points:
        # Start prefetching N's KV cache at the layer right after the previous full attn layer
        # e.g. for full_attn at layer 7, start prefetch at layer 4 (right after layer 3 completes)
        self._prefetch_trigger = {}  # layer_id -> pool_idx to prefetch
        for i, lid in enumerate(full_attention_layer_ids):
            if i == 0:
                # First full attention layer: prefetch at layer 0
                trigger = 0
            else:
                # Start prefetch right after the previous full attention layer
                trigger = full_attention_layer_ids[i - 1] + 1
            self._prefetch_trigger[trigger] = i

        # CPU pinned memory buffers (one per full attention layer)
        buf_shape_k = gpu_k_buffers[0].shape
        buf_shape_v = gpu_v_buffers[0].shape
        buf_dtype = gpu_k_buffers[0].dtype

        self.cpu_k_buffers = [
            torch.zeros(buf_shape_k, dtype=buf_dtype, device="cpu").pin_memory()
            for _ in range(self.num_full_attn_layers)
        ]
        self.cpu_v_buffers = [
            torch.zeros(buf_shape_v, dtype=buf_dtype, device="cpu").pin_memory()
            for _ in range(self.num_full_attn_layers)
        ]

        cpu_mem_bytes = sum(
            b.nelement() * b.element_size()
            for b in self.cpu_k_buffers + self.cpu_v_buffers
        )
        logger.info(
            f"KV Cache Offload Manager initialized: "
            f"{self.num_full_attn_layers} full-attn layers, "
            f"2 GPU slots, "
            f"CPU pinned memory: {cpu_mem_bytes / (1024**3):.2f} GB"
        )

        # CUDA streams for async transfers
        self.h2d_stream = torch.cuda.Stream(device=device)  # CPU→GPU prefetch
        self.d2h_stream = torch.cuda.Stream(device=device)  # GPU→CPU offload

        # CUDA events for synchronization
        self.prefetch_events = {}  # pool_idx -> Event (signals prefetch complete)
        self.offload_events = {}  # pool_idx -> Event (signals offload complete)

        self._on_gpu = set()
        self._prefetch_in_flight = set()
        self._initialized = False

    def get_gpu_slot(self, pool_idx: int) -> int:
        """Get the GPU buffer slot index (0 or 1) for a given full-attn pool index."""
        return self.pool_idx_to_gpu_slot[pool_idx]

    def _do_prefetch(self, pool_idx: int):
        """Async copy from CPU pinned memory to GPU slot."""
        if pool_idx in self._on_gpu or pool_idx in self._prefetch_in_flight:
            return  # Already on GPU or in flight

        gpu_slot = self.get_gpu_slot(pool_idx)

        # Wait for any pending offload on this GPU slot to complete
        # (the other pool_idx that shares this slot)
        for other_idx, evt in self.offload_events.items():
            if self.get_gpu_slot(other_idx) == gpu_slot:
                self.h2d_stream.wait_event(evt)

        # Wait for compute stream to finish using this slot before overwriting
        self.h2d_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(self.h2d_stream):
            self.gpu_k_buffers[gpu_slot].copy_(
                self.cpu_k_buffers[pool_idx], non_blocking=True
            )
            self.gpu_v_buffers[gpu_slot].copy_(
                self.cpu_v_buffers[pool_idx], non_blocking=True
            )
            event = torch.cuda.Event()
            event.record(self.h2d_stream)
            self.prefetch_events[pool_idx] = event

        self._prefetch_in_flight.add(pool_idx)

    def _do_offload(self, pool_idx: int):
        """Async copy from GPU slot to CPU pinned memory."""
        gpu_slot = self.get_gpu_slot(pool_idx)

        # Wait for compute stream to finish using this data
        self.d2h_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(self.d2h_stream):
            self.cpu_k_buffers[pool_idx].copy_(
                self.gpu_k_buffers[gpu_slot], non_blocking=True
            )
            self.cpu_v_buffers[pool_idx].copy_(
                self.gpu_v_buffers[gpu_slot], non_blocking=True
            )
            event = torch.cuda.Event()
            event.record(self.d2h_stream)
            self.offload_events[pool_idx] = event

        self._on_gpu.discard(pool_idx)

    def _sync_prefetch(self, pool_idx: int):
        """Block compute stream until prefetch for pool_idx is complete."""
        if pool_idx in self.prefetch_events:
            torch.cuda.current_stream(self.device).wait_event(
                self.prefetch_events[pool_idx]
            )
            self._prefetch_in_flight.discard(pool_idx)
            self._on_gpu.add(pool_idx)
            del self.prefetch_events[pool_idx]

    def save_to_cpu(self, pool_idx: int, gpu_slot: int):
        """Synchronously write-through current GPU slot contents to CPU buffer.

        This is the key invariant during decode: CPU is ALWAYS the source of truth.
        Called by set_kv_buffer during decode (not during prefill — see save_to_cpu_async).
        """
        # Skip during CUDA graph capture — synchronize/copy ops are not
        # allowed while a stream is recording a graph.
        if torch.cuda.is_current_stream_capturing():
            return

        # Sync any in-flight transfers that touch this pool_idx
        if pool_idx in self.offload_events:
            self.offload_events[pool_idx].synchronize()
            del self.offload_events[pool_idx]
        if pool_idx in self.prefetch_events:
            self.prefetch_events[pool_idx].synchronize()
            self._prefetch_in_flight.discard(pool_idx)
            del self.prefetch_events[pool_idx]

        # Ensure compute stream is done writing to this GPU slot
        torch.cuda.current_stream(self.device).synchronize()

        # Blocking copy GPU → CPU (pinned memory makes this fast)
        self.cpu_k_buffers[pool_idx].copy_(self.gpu_k_buffers[gpu_slot])
        self.cpu_v_buffers[pool_idx].copy_(self.gpu_v_buffers[gpu_slot])

    def prefill_before_layer(self, layer_id: int):
        """No-op placeholder; slot contention is avoided by scatter-copying
        only the written token positions to CPU (not the whole buffer)."""
        pass

    def prefill_save_positions(
        self, pool_idx: int, gpu_slot: int, loc: torch.Tensor
    ):
        """During prefill, copy only the written token positions to CPU.

        Only copies the `loc` positions actually written by set_kv_buffer.
        For a 512-token prefill this is ~64 KB per layer instead of ~800 MB.
        """
        if torch.cuda.is_current_stream_capturing():
            return

        loc_cpu = loc.cpu()
        self.cpu_k_buffers[pool_idx][loc_cpu] = (
            self.gpu_k_buffers[gpu_slot][loc].cpu()
        )
        self.cpu_v_buffers[pool_idx][loc_cpu] = (
            self.gpu_v_buffers[gpu_slot][loc].cpu()
        )

    def move_kv_on_cpu(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        """Apply move/compaction to ALL CPU buffers (source of truth).

        Called by OffloadingHybridLinearKVPool.move_kv_cache() after the
        parent's move_kv_cache updates the 2 GPU slots.
        """
        tgt_loc_cpu = tgt_loc.cpu()
        src_loc_cpu = src_loc.cpu()
        for pool_idx in range(self.num_full_attn_layers):
            self.cpu_k_buffers[pool_idx][tgt_loc_cpu] = (
                self.cpu_k_buffers[pool_idx][src_loc_cpu]
            )
            self.cpu_v_buffers[pool_idx][tgt_loc_cpu] = (
                self.cpu_v_buffers[pool_idx][src_loc_cpu]
            )

    def before_layer(self, layer_id: int):
        """Called before each layer's forward pass during decode.

        - If this is a full attention layer: sync the prefetch (ensure KV is ready)
        - If this is a prefetch trigger point: start async prefetch for the next
          full attention layer
        """
        if not self._initialized or torch.cuda.is_current_stream_capturing():
            return

        # Check if we should start prefetching a future full-attn layer's KV
        if layer_id in self._prefetch_trigger:
            target_pool_idx = self._prefetch_trigger[layer_id]
            self._do_prefetch(target_pool_idx)

        # If this is a full attention layer, ensure its KV cache is on GPU
        if layer_id in self.layer_id_to_pool_idx:
            pool_idx = self.layer_id_to_pool_idx[layer_id]
            self._sync_prefetch(pool_idx)
            # Safety guard: if data isn't marked on GPU, force a sync prefetch
            if pool_idx not in self._on_gpu:
                logger.warning(
                    f"KV offload: pool_idx {pool_idx} (layer {layer_id}) "
                    f"not on GPU at before_layer, forcing sync prefetch"
                )
                self._do_prefetch(pool_idx)
                self._sync_prefetch(pool_idx)

    def after_layer(self, layer_id: int):
        """Called after each layer's forward pass during decode.

        - If this is a full attention layer: start async offload of its KV cache
        """
        if not self._initialized or torch.cuda.is_current_stream_capturing():
            return

        # If a full attention layer just completed, offload its KV cache
        if layer_id in self.layer_id_to_pool_idx:
            pool_idx = self.layer_id_to_pool_idx[layer_id]
            self._do_offload(pool_idx)

    def on_forward_start(self):
        """Called at the start of each forward pass.

        On the very first decode pass, we need to populate CPU buffers from
        the GPU (since prefill wrote KV cache to all 12 layers on GPU in the
        non-offloading pool, and we need to copy them to our 2-slot system).
        """
        pass  # Managed by initial_load()

    def initial_load(self):
        """Transition from prefill to decode. CPU buffers were already
        populated position-by-position during prefill via prefill_save_positions.
        Mark initialized so the prefetch/offload mechanism takes over."""
        self._initialized = True
        self._on_gpu.clear()
        self._prefetch_in_flight.clear()
        self.prefetch_events.clear()
        self.offload_events.clear()

    def sync_all(self):
        """Wait for all pending transfers to complete."""
        self.h2d_stream.synchronize()
        self.d2h_stream.synchronize()
