"""
Standalone unit test for KV cache offloading.

Tests KVCacheOffloadManager and OffloadingHybridLinearKVPool
directly on GPU without needing sgl_kernel or full model loading.

Usage:
    python benchmark/qwen3_next/test_kv_offload_unit.py
"""

import sys
import traceback

import torch

# ---------------------------------------------------------------------------
# Test harness
# ---------------------------------------------------------------------------
_pass = 0
_fail = 0
_errors: list[str] = []


def check(cond: bool, msg: str) -> None:
    global _pass, _fail
    if cond:
        _pass += 1
        print(f"  ✓ {msg}")
    else:
        _fail += 1
        _errors.append(msg)
        print(f"  ✗ FAIL: {msg}")


def section(name: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Qwen3-Next layer layout constants
# ---------------------------------------------------------------------------
NUM_LAYERS = 48
FULL_ATTENTION_INTERVAL = 4
FULL_ATTN_LAYER_IDS = [i for i in range(NUM_LAYERS) if (i + 1) % FULL_ATTENTION_INTERVAL == 0]
# [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
NUM_FULL_ATTN = len(FULL_ATTN_LAYER_IDS)  # 12

# KV cache dimensions (small for testing)
POOL_SIZE = 64  # token slots
HEAD_NUM = 2
HEAD_DIM = 8
DEVICE = "cuda"
DTYPE = torch.float16


def make_gpu_buffers(n_slots: int = 2):
    """Create n GPU buffer tensors mimicking MHATokenToKVPool k_buffer/v_buffer."""
    k = [torch.zeros(POOL_SIZE, HEAD_NUM, HEAD_DIM, dtype=DTYPE, device=DEVICE) for _ in range(n_slots)]
    v = [torch.zeros(POOL_SIZE, HEAD_NUM, HEAD_DIM, dtype=DTYPE, device=DEVICE) for _ in range(n_slots)]
    return k, v


# ===========================================================================
# TEST 1: KVCacheOffloadManager init and basic properties
# ===========================================================================
def test_manager_init():
    section("Test 1: KVCacheOffloadManager init")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    check(mgr.num_full_attn_layers == 12, f"num_full_attn_layers={mgr.num_full_attn_layers} expected 12")
    check(len(mgr.cpu_k_buffers) == 12, f"cpu_k_buffers count={len(mgr.cpu_k_buffers)} expected 12")
    check(len(mgr.cpu_v_buffers) == 12, f"cpu_v_buffers count={len(mgr.cpu_v_buffers)} expected 12")
    check(all(b.is_pinned() for b in mgr.cpu_k_buffers), "all cpu_k_buffers pinned")
    check(all(b.is_pinned() for b in mgr.cpu_v_buffers), "all cpu_v_buffers pinned")

    # Double-buffer mapping: even pool → slot 0, odd pool → slot 1
    for i in range(12):
        expected_slot = i % 2
        check(mgr.get_gpu_slot(i) == expected_slot, f"pool_idx {i} → slot {mgr.get_gpu_slot(i)}, expected {expected_slot}")

    # layer_id → pool_idx mapping
    for i, lid in enumerate(FULL_ATTN_LAYER_IDS):
        check(mgr.layer_id_to_pool_idx[lid] == i, f"layer {lid} → pool_idx {mgr.layer_id_to_pool_idx[lid]}, expected {i}")

    check(not mgr._initialized, "not initialized before initial_load()")
    return mgr


# ===========================================================================
# TEST 2: Prefetch trigger points
# ===========================================================================
def test_prefetch_triggers():
    section("Test 2: Prefetch trigger points")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Expected triggers:
    # pool_idx 0 (layer 3): trigger at layer 0
    # pool_idx 1 (layer 7): trigger at layer 4 (after layer 3)
    # pool_idx 2 (layer 11): trigger at layer 8 (after layer 7)
    # etc.
    expected_triggers = {0: 0, 4: 1, 8: 2, 12: 3, 16: 4, 20: 5, 24: 6, 28: 7, 32: 8, 36: 9, 40: 10, 44: 11}
    check(mgr._prefetch_trigger == expected_triggers, f"prefetch triggers match: {mgr._prefetch_trigger}")
    return mgr


# ===========================================================================
# TEST 3: save_to_cpu correctness
# ===========================================================================
def test_save_to_cpu():
    section("Test 3: save_to_cpu")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Write known data to GPU slot 0
    gpu_k[0].fill_(1.0)
    gpu_v[0].fill_(2.0)

    # save_to_cpu for pool_idx=0 (maps to slot 0)
    mgr.save_to_cpu(pool_idx=0, gpu_slot=0)

    check(torch.allclose(mgr.cpu_k_buffers[0], torch.ones_like(mgr.cpu_k_buffers[0])),
          "cpu_k_buffers[0] matches GPU slot 0 data (all 1.0)")
    check(torch.allclose(mgr.cpu_v_buffers[0], torch.full_like(mgr.cpu_v_buffers[0], 2.0)),
          "cpu_v_buffers[0] matches GPU slot 0 data (all 2.0)")

    # CPU buffer for pool_idx=1 should still be zeros
    check(mgr.cpu_k_buffers[1].sum().item() == 0.0, "cpu_k_buffers[1] still zero")

    # Write different data and save pool_idx=2 (also maps to slot 0)
    gpu_k[0].fill_(3.0)
    gpu_v[0].fill_(4.0)
    mgr.save_to_cpu(pool_idx=2, gpu_slot=0)
    check(torch.allclose(mgr.cpu_k_buffers[2], torch.full_like(mgr.cpu_k_buffers[2], 3.0)),
          "cpu_k_buffers[2] matches updated GPU slot 0 data (all 3.0)")
    # pool_idx=0 CPU buffer should still be old data
    check(torch.allclose(mgr.cpu_k_buffers[0], torch.ones_like(mgr.cpu_k_buffers[0])),
          "cpu_k_buffers[0] unchanged (still 1.0)")


# ===========================================================================
# TEST 4: move_kv_on_cpu correctness
# ===========================================================================
def test_move_kv_on_cpu():
    section("Test 4: move_kv_on_cpu")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Fill CPU buffers with distinct values per pool and per token slot
    for pool_idx in range(12):
        for token_idx in range(POOL_SIZE):
            val = float(pool_idx * 100 + token_idx)
            mgr.cpu_k_buffers[pool_idx][token_idx].fill_(val)
            mgr.cpu_v_buffers[pool_idx][token_idx].fill_(val + 0.5)

    # Move: copy token slot 5 → token slot 10
    tgt = torch.tensor([10], device=DEVICE)
    src = torch.tensor([5], device=DEVICE)
    mgr.move_kv_on_cpu(tgt, src)

    for pool_idx in range(12):
        expected_k = float(pool_idx * 100 + 5)
        expected_v = expected_k + 0.5
        actual_k = mgr.cpu_k_buffers[pool_idx][10][0, 0].item()
        actual_v = mgr.cpu_v_buffers[pool_idx][10][0, 0].item()
        # fp16 tolerance: large values lose fractional precision
        tol = max(1.0, abs(expected_k) * 1e-3)
        check(abs(actual_k - expected_k) < tol,
              f"pool {pool_idx}: cpu_k[10] = {actual_k}, expected {expected_k}")
        check(abs(actual_v - expected_v) < tol,
              f"pool {pool_idx}: cpu_v[10] = {actual_v}, expected {expected_v}")


# ===========================================================================
# TEST 5: Full decode cycle — before_layer/after_layer
# ===========================================================================
def test_decode_cycle():
    section("Test 5: Full decode cycle (before_layer/after_layer)")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Simulate prefill: write unique data for each full-attn layer to CPU
    for pool_idx in range(12):
        val = float(pool_idx + 1)
        gpu_slot = mgr.get_gpu_slot(pool_idx)
        gpu_k[gpu_slot].fill_(val)
        gpu_v[gpu_slot].fill_(val * 10)
        mgr.save_to_cpu(pool_idx, gpu_slot)

    # Verify CPU is populated correctly
    for pool_idx in range(12):
        expected = float(pool_idx + 1)
        actual = mgr.cpu_k_buffers[pool_idx].mean().item()
        check(abs(actual - expected) < 0.01,
              f"CPU buffer pool_idx={pool_idx} has value {actual}, expected {expected}")

    # Now activate offloading
    mgr.initial_load()
    check(mgr._initialized, "manager is initialized")
    check(len(mgr._on_gpu) == 0, "no pool indices on GPU after initial_load()")

    # Simulate one full decode pass through all 48 layers
    for layer_id in range(NUM_LAYERS):
        mgr.before_layer(layer_id)

        if layer_id in mgr.layer_id_to_pool_idx:
            pool_idx = mgr.layer_id_to_pool_idx[layer_id]
            gpu_slot = mgr.get_gpu_slot(pool_idx)

            # Verify the data on GPU matches what we saved
            expected = float(pool_idx + 1)
            actual = gpu_k[gpu_slot].mean().item()
            check(abs(actual - expected) < 0.01,
                  f"layer {layer_id} (pool {pool_idx}, slot {gpu_slot}): "
                  f"GPU k_buffer = {actual:.4f}, expected {expected:.4f}")

        mgr.after_layer(layer_id)

    # After full pass, sync all and verify CPU buffers are intact
    mgr.sync_all()
    for pool_idx in range(12):
        expected = float(pool_idx + 1)
        actual = mgr.cpu_k_buffers[pool_idx].mean().item()
        check(abs(actual - expected) < 0.01,
              f"Post-decode CPU buffer pool_idx={pool_idx}: {actual:.4f}, expected {expected:.4f}")


# ===========================================================================
# TEST 6: Safety guard — before_layer when data not on GPU
# ===========================================================================
def test_safety_guard():
    section("Test 6: Safety guard in before_layer")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Populate CPU
    for pool_idx in range(12):
        mgr.cpu_k_buffers[pool_idx].fill_(float(pool_idx + 1))
        mgr.cpu_v_buffers[pool_idx].fill_(float(pool_idx + 1) * 10)

    mgr.initial_load()

    # Force a situation where we call before_layer for a full-attn layer
    # WITHOUT having called the prefetch trigger first.
    # The safety guard should handle this by forcing a sync prefetch.
    # Jump directly to layer 7 (pool_idx=1, full attention) without
    # going through layers 0-6.
    mgr.before_layer(7)

    pool_idx = 1
    gpu_slot = mgr.get_gpu_slot(pool_idx)
    expected = float(pool_idx + 1)  # 2.0
    actual = gpu_k[gpu_slot].mean().item()
    check(abs(actual - expected) < 0.01,
          f"Safety guard: layer 7 data on GPU = {actual:.4f}, expected {expected:.4f}")


# ===========================================================================
# TEST 7: Multiple decode passes (steady-state behavior)
# ===========================================================================
def test_multiple_decode_passes():
    section("Test 7: Multiple decode passes")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Prefill
    for pool_idx in range(12):
        val = float(pool_idx + 1)
        gpu_slot = mgr.get_gpu_slot(pool_idx)
        gpu_k[gpu_slot].fill_(val)
        gpu_v[gpu_slot].fill_(val * 10)
        mgr.save_to_cpu(pool_idx, gpu_slot)

    mgr.initial_load()

    # Run 3 complete decode passes
    for pass_num in range(3):
        errors_this_pass = 0
        for layer_id in range(NUM_LAYERS):
            mgr.before_layer(layer_id)

            if layer_id in mgr.layer_id_to_pool_idx:
                pool_idx = mgr.layer_id_to_pool_idx[layer_id]
                gpu_slot = mgr.get_gpu_slot(pool_idx)
                expected = float(pool_idx + 1)
                actual = gpu_k[gpu_slot].mean().item()
                if abs(actual - expected) >= 0.01:
                    errors_this_pass += 1

            mgr.after_layer(layer_id)

        mgr.sync_all()
        check(errors_this_pass == 0,
              f"Pass {pass_num}: {errors_this_pass} verification errors")


# ===========================================================================
# TEST 8: Decode with token append (simulating new tokens added during decode)
# ===========================================================================
def test_decode_with_token_append():
    section("Test 8: Decode with token append (save_to_cpu during decode)")
    from sglang.srt.mem_cache.kv_cache_offload_manager import KVCacheOffloadManager

    gpu_k, gpu_v = make_gpu_buffers(2)
    mgr = KVCacheOffloadManager(
        full_attention_layer_ids=FULL_ATTN_LAYER_IDS,
        num_layers=NUM_LAYERS,
        gpu_k_buffers=gpu_k,
        gpu_v_buffers=gpu_v,
        device=DEVICE,
    )

    # Initial prefill: token slots 0-9 filled
    for pool_idx in range(12):
        gpu_slot = mgr.get_gpu_slot(pool_idx)
        gpu_k[gpu_slot][:10].fill_(1.0)
        gpu_v[gpu_slot][:10].fill_(1.0)
        mgr.save_to_cpu(pool_idx, gpu_slot)

    mgr.initial_load()

    # First decode step: process all layers
    # When we hit a full-attn layer, we simulate appending a new token at slot 10
    for layer_id in range(NUM_LAYERS):
        mgr.before_layer(layer_id)

        if layer_id in mgr.layer_id_to_pool_idx:
            pool_idx = mgr.layer_id_to_pool_idx[layer_id]
            gpu_slot = mgr.get_gpu_slot(pool_idx)

            # Simulate attention kernel writing new token at slot 10
            gpu_k[gpu_slot][10].fill_(2.0)
            gpu_v[gpu_slot][10].fill_(2.0)

            # This is what set_kv_buffer would call after writing
            mgr.save_to_cpu(pool_idx, gpu_slot)

        mgr.after_layer(layer_id)

    mgr.sync_all()

    # Verify CPU buffers have the new token
    for pool_idx in range(12):
        old_val = mgr.cpu_k_buffers[pool_idx][5].mean().item()  # original token
        new_val = mgr.cpu_k_buffers[pool_idx][10].mean().item()  # appended token
        check(abs(old_val - 1.0) < 0.01, f"pool {pool_idx}: old token slot 5 = {old_val:.4f}")
        check(abs(new_val - 2.0) < 0.01, f"pool {pool_idx}: new token slot 10 = {new_val:.4f}")


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    if not torch.cuda.is_available():
        print("CUDA not available, skipping tests")
        sys.exit(1)

    tests = [
        test_manager_init,
        test_prefetch_triggers,
        test_save_to_cpu,
        test_move_kv_on_cpu,
        test_decode_cycle,
        test_safety_guard,
        test_multiple_decode_passes,
        test_decode_with_token_append,
    ]

    for test_fn in tests:
        try:
            test_fn()
        except Exception as e:
            global _fail
            _fail += 1
            _errors.append(f"EXCEPTION in {test_fn.__name__}: {e}")
            print(f"  ✗ EXCEPTION: {e}")
            traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"  Results: {_pass} passed, {_fail} failed")
    print(f"{'='*60}")

    if _errors:
        print("\nFailures:")
        for e in _errors:
            print(f"  - {e}")

    sys.exit(0 if _fail == 0 else 1)


if __name__ == "__main__":
    main()
