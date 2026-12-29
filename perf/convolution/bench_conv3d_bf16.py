# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Benchmark HCU BF16 Conv3d cases."""

import argparse

SHAPES = (256, 784, 3136, 4096, 12544)
OUT_CHANNELS = 1152
REDUCTION_SIZE = 1536
VARIANTS = {
    "a": dict(block_M=128, use_tail_balance=False, group_oc_tiles_on_die=False),
    "b": dict(block_M=256, use_tail_balance=True, group_oc_tiles_on_die=True),
    "b-noswizzle": dict(block_M=256, use_tail_balance=True, group_oc_tiles_on_die=False),
}


def run_shapes(shapes, variant, num_cus, warmup, repeat):
    import torch
    import torch.nn.functional as F

    from perf.convolution.conv3d_bf16_api import conv3d_bf16

    if not torch.cuda.is_available():
        raise SystemExit("BF16 Conv3d benchmark requires a CUDA/HIP device")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if num_cus is None:
        num_cus = props.multi_processor_count

    torch.manual_seed(42)
    schedule = dict(block_N=128, block_K=64, num_stages=2, **VARIANTS[variant]) if variant in VARIANTS else {}

    for rows in shapes:
        x_cpu = (torch.randn(rows, 3, 2, 16, 16, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        w_cpu = (torch.randn(OUT_CHANNELS, 3, 2, 16, 16, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        b_cpu = (torch.randn(OUT_CHANNELS, dtype=torch.float32) * 0.25).to(torch.bfloat16)

        ref_fp32 = F.conv3d(
            x_cpu.float(),
            w_cpu.float(),
            b_cpu.float(),
            stride=(2, 16, 16),
            padding=0,
            dilation=1,
        )
        ref_bf16 = ref_fp32.to(torch.bfloat16).float()

        x = x_cpu.cuda()
        w = w_cpu.cuda()
        b = b_cpu.cuda()

        print(f"\n--- Launching {num_cus} CUs M={rows} variant={variant} {schedule} ---", flush=True)
        out = conv3d_bf16(
            x,
            w,
            b,
            stride=(2, 16, 16),
            padding=0,
            dilation=1,
            num_persistent_blocks=num_cus,
            auto_schedule=variant == "auto",
            **schedule,
        )
        torch.cuda.synchronize()
        out_cpu = out.cpu().float()

        diff_bf16 = (out_cpu - ref_bf16).abs().max().item()
        diff_fp32 = (out_cpu - ref_fp32).abs().max().item()
        rel_err = ((out_cpu - ref_fp32).abs() / ref_fp32.abs().clamp(min=1.0)).max().item()
        ok = (diff_bf16 <= 0.5) and (rel_err <= 2e-2)
        timing = ""
        if repeat > 0:
            for _ in range(warmup):
                conv3d_bf16(
                    x,
                    w,
                    b,
                    stride=(2, 16, 16),
                    padding=0,
                    dilation=1,
                    num_persistent_blocks=num_cus,
                    auto_schedule=variant == "auto",
                    **schedule,
                )
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeat):
                conv3d_bf16(
                    x,
                    w,
                    b,
                    stride=(2, 16, 16),
                    padding=0,
                    dilation=1,
                    num_persistent_blocks=num_cus,
                    auto_schedule=variant == "auto",
                    **schedule,
                )
            end.record()
            torch.cuda.synchronize()
            avg_us = start.elapsed_time(end) * 1e3 / repeat
            tflops = (2.0 * rows * OUT_CHANNELS * REDUCTION_SIZE) / (avg_us * 1e-6) / 1e12
            timing = f" latency={avg_us:.2f} us throughput={tflops:.2f} TFLOP/s"
        print(
            f"[{'PASS' if ok else 'FAIL'}] {num_cus} CUs M={rows:5d} shape={tuple(out.shape)} "
            f"vs_bf16_max={diff_bf16:.6f} vs_fp32_max={diff_fp32:.6f} rel_max={rel_err:.5f}{timing}",
            flush=True,
        )
        if not ok:
            raise SystemExit(f"Case M={rows} failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=SHAPES, help="one M instead of all five")
    parser.add_argument(
        "--variant",
        choices=("auto", *VARIANTS),
        default="auto",
        help="manual variants (a/b/b-noswizzle) require M=12544",
    )
    parser.add_argument("--num-cus", type=int, default=None, help="persistent CTA count (default: device CU count)")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    args = parser.parse_args()

    rows = args.m
    if args.variant != "auto":
        if rows not in (None, 12544):
            parser.error("manual variants require M=12544")
        rows = 12544
    run_shapes(SHAPES if rows is None else (rows,), args.variant, args.num_cus, args.warmup, args.repeat)


if __name__ == "__main__":
    main()
