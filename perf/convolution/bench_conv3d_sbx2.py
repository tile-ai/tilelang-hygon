#!/usr/bin/env python3
"""Run or summarize Qwen3-VL PatchEmbed cases on PMD sb or sbx2 at 1.5 GHz."""

import argparse

from perf.convolution.pmd_utils import compute_perf, parse_pmd_stats


SHAPES = (256, 784, 3136, 4096, 12544)
SMALL_VARIANTS = ('mmac64', 'mmac96', 'mmac32', 'valu32', 'valu16',
                  'mmac32w1', 'mmac32w1k64', 'mmac32w2k64', 'mmac32w4k64',
                  'pack2k64')
CU_COUNTS = {"sb": 48, "sbx2": 96}
CLOCK_GHZ = 1.5
OUT_CHANNELS = 1152
REDUCTION_SIZE = 1536
VARIANTS = {
    "a": dict(block_M=128, use_hytis=False, group_oc_tiles_on_die=False),
    "b": dict(block_M=256, use_hytis=True, group_oc_tiles_on_die=True),
    "b-noswizzle": dict(block_M=256, use_hytis=True, group_oc_tiles_on_die=False),
}


def summarize(parser, run_dir, dispatch, rows, chip):
    stats = parse_pmd_stats(run_dir, num_cus=CU_COUNTS[chip], clock_ghz=CLOCK_GHZ)
    if not stats:
        parser.error(f"no dispatch statistics under {run_dir}/m5out/0")
    if dispatch is None:
        if len(stats) != 1:
            available = ", ".join(str(entry["dispatch"]) for entry in stats)
            parser.error(f"select the main kernel with --dispatch; found: {available}")
        main = stats[0]
    else:
        main = next((entry for entry in stats if entry["dispatch"] == dispatch), None)
        if main is None:
            parser.error(f"dispatch {dispatch} not found under {run_dir}")

    print(f"Dispatch {main['dispatch']} | M={rows}")
    if main.get('wave_timing_valid') and 0 < main['body_us'] <= main['total_us']:
        outside = main['total_us'] - main['body_us']
        print(f"outside_wave_us={outside:.3f}  outside_wave_pct={100 * outside / main['total_us']:.2f}%")
    else:
        print("outside_wave_us=N/A  outside_wave_pct=N/A")
    for metric in ("total_us", "body_us"):
        latency = main[metric]
        if latency <= 0:
            parser.error(f"dispatch {main['dispatch']} has no positive {metric}")
        tflops, eff_pct, _ = compute_perf(
            rows, OUT_CHANNELS, REDUCTION_SIZE, latency, num_cus=CU_COUNTS[chip], clock_ghz=CLOCK_GHZ
        )
        print(f"{metric}={latency:.2f} us  {tflops:.2f} TFLOP/s  {eff_pct:.2f}% peak")
    print(
        f"lds_conf={main['lds_conf']} tcc_misses={main['tcc_misses']} "
        f"die_link_requests={main['die_link_requests']}"
    )
    print(
        f"CU00 SIMD0: vector_or_matrix={main['mmac_pct']:.1f}% salu={main['salu_pct']:.1f}% "
        f"lgkm={main['lgkm_pct']:.1f}% barrier={main['bar_pct']:.1f}%"
    )


def run_shapes(shapes, variant, chip):
    import torch
    import torch.nn.functional as F

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
    if arch != "gfx946" or props.multi_processor_count != CU_COUNTS[chip]:
        raise SystemExit(f"expected {chip} (gfx946, {CU_COUNTS[chip]} CUs), got {props}")

    from perf.convolution.conv3d_bf16_gfx946 import conv3d_bf16_gfx946

    torch.manual_seed(42)
    schedule = dict(block_N=128, block_K=64, num_stages=2, **VARIANTS[variant]) if variant in VARIANTS else {}

    for rows in shapes:
        x_cpu = (torch.randn(rows, 3, 2, 16, 16, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        w_cpu = (torch.randn(OUT_CHANNELS, 3, 2, 16, 16, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        b_cpu = (torch.randn(OUT_CHANNELS, dtype=torch.float32) * 0.25).to(torch.bfloat16)

        ref_fp32 = F.conv3d(
            x_cpu.float(), w_cpu.float(), b_cpu.float(),
            stride=(2, 16, 16), padding=0, dilation=1,
        )
        ref_bf16 = ref_fp32.to(torch.bfloat16).float()

        x = x_cpu.cuda()
        w = w_cpu.cuda()
        b = b_cpu.cuda()

        print(f"\n--- Launching {chip} M={rows} variant={variant} {schedule} ---", flush=True)
        if variant in SMALL_VARIANTS:
            from perf.convolution.conv3d_small_m import compile_small_m

            kernel = compile_small_m(variant)
            out = kernel(x.flatten(1), w.flatten(1), b).view(rows, OUT_CHANNELS, 1, 1, 1)
        else:
            out = conv3d_bf16_gfx946(
                x, w, b,
                stride=(2, 16, 16), padding=0, dilation=1,
                num_persistent_blocks=CU_COUNTS[chip], auto_schedule=variant == "auto",
                **schedule,
            )
        torch.cuda.synchronize()
        out_cpu = out.cpu().float()

        diff_bf16 = (out_cpu - ref_bf16).abs().max().item()
        diff_fp32 = (out_cpu - ref_fp32).abs().max().item()
        rel_err = ((out_cpu - ref_fp32).abs() / ref_fp32.abs().clamp(min=1.0)).max().item()
        ok = (diff_bf16 <= 0.5) and (rel_err <= 2e-2)
        print(
            f"[{'PASS' if ok else 'FAIL'}] {chip} M={rows:5d} shape={tuple(out.shape)} "
            f"vs_bf16_max={diff_bf16:.6f} vs_fp32_max={diff_fp32:.6f} rel_max={rel_err:.5f}",
            flush=True,
        )
        if not ok:
            raise SystemExit(f"Case M={rows} failed on {chip}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, choices=SHAPES, help="one M instead of all five")
    parser.add_argument(
        "--variant", choices=("auto", *VARIANTS, *SMALL_VARIANTS), default="auto",
        help="a/b/b-noswizzle require M=12544; mmac/valu/pack variants require M=256",
    )
    parser.add_argument("--chip", choices=CU_COUNTS, default="sbx2")
    parser.add_argument("--s-barrier", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--stats-dir", help="read the run directory containing m5out instead of launching")
    parser.add_argument("--dispatch", type=int, help="main kernel dispatch ID for --stats-dir")
    args = parser.parse_args()

    rows = args.m
    if args.variant in SMALL_VARIANTS:
        if rows not in (None, 256):
            parser.error("small variants require M=256")
        rows = 256
    elif args.variant != "auto":
        if rows not in (None, 12544):
            parser.error("manual variants require M=12544")
        rows = 12544
    if args.stats_dir is not None:
        if rows is None:
            parser.error("--stats-dir requires --m or a manual --variant")
        summarize(parser, args.stats_dir, args.dispatch, rows, args.chip)
    else:
        if args.dispatch is not None:
            parser.error("--dispatch requires --stats-dir")
        run_shapes(SHAPES if rows is None else (rows,), args.variant, args.chip)


if __name__ == "__main__":
    main()
