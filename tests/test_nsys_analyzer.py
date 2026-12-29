"""Tests for NVIDIA Nsight Systems (`nsys`) CSV parser and bottleneck classifier."""

from __future__ import annotations

from dflash_engine.profiling import analyze_nsys_csv, classify_kernel_name


def test_kernel_classification():
    assert classify_kernel_name("nvjet_tst_128x128_64x4_2x1_v_bz_TNT_bf16") == "gemm"
    assert classify_kernel_name("flash_fwd_kernel_bf16") == "attention"
    assert classify_kernel_name("_triton_dflash_block_attn_kernel") == "attention"
    assert classify_kernel_name("at::native::CatArrayBatchedCopy") == "kv_memory"
    assert classify_kernel_name("at::native::vectorized_elementwise_kernel<silu>") == "norm_rope"
    assert classify_kernel_name("at::native::reduce_kernel<argmax>") == "verify_sample"


def test_nsys_csv_parsing_detects_sync_gaps_and_buckets():
    kern_csv = """Time (%),Total Time (ns),Instances,Avg (ns),Name
45.0,45000000,120,375000,ampere_bf16_s16816gemm_bf16_128x64
20.0,20000000,40,500000,flash_fwd_kernel_bf16
20.0,20000000,820,24390,at::native::CatArrayBatchedCopy
15.0,15000000,600,25000,at::native::vectorized_elementwise_kernel
"""
    api_csv = """Time (%),Total Time (ns),Instances,Avg (ns),Name
80.0,35000000,140,250000,cudaStreamSynchronize
20.0,5000000,140,35714,cudaMemcpyDtoHAsync
"""
    report = analyze_nsys_csv(kern_csv, api_csv_text_or_path=api_csv, wall_ms=145.0)
    assert abs(report.total_gpu_kernel_ms - 100.0) < 1e-6
    assert abs(report.launch_and_sync_gap_ms - 45.0) < 1e-6
    assert report.host_sync_calls == 280
    assert report.bucket_launches["kv_memory"] == 820
    assert report.gpu_busy_fraction < 0.70
