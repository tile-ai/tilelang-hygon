# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Bench the static 1x1/3x3 WASP examples: 48 CUs, six tiles per CU.

Hardware: python -m perf.convolution.bench_conv_wasp
Model:    python -m perf.convolution.bench_conv_wasp --mode model
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


CASES = {
    "1x1": dict(N=1, H=96, W=128, IC=4608, OC=1536, kernel_H=1, padding=0, k_stagger_groups=16),
    "3x3": dict(N=1, H=96, W=128, IC=512, OC=1536, kernel_H=3, padding=1, k_stagger_groups=0),
}
TUNING = dict(
    block_M=256,
    block_N=256,
    block_K=64,
    num_persistent_blocks=48,
    stride=1,
    dilation=1,
    use_matrix_store=True,
    use_matrix_load_filter=True,
    filter_bypass_l1=True,
    input_bypass_l1=False,
    unroll_samples=True,
    matrix_store_batch_atoms=2,
    dynamic_nhw=False,
)


def run_case(args, directory):
    # Import after the child process has entered its own artifact directory:
    # PMD reads its configuration during torch/runtime initialization.
    import torch
    from perf.convolution.conv_wasp_api import conv2d_wasp, get_conv_wasp_kernel

    torch.set_num_threads(8)
    options = {**TUNING, **CASES[args.case]}
    started = time.monotonic()
    kernel = get_conv_wasp_kernel(**options, device=args.device)
    compile_seconds = time.monotonic() - started
    (directory / "kernel.cpp").write_text(kernel.get_kernel_source())
    n, h, w, ic, oc = (options[k] for k in ("N", "H", "W", "IC", "OC"))
    kh, padding = options["kernel_H"], options["padding"]
    m, k = n * h * w, kh * kh * ic
    result = dict(
        case=args.case,
        options=options,
        max_m_align=min(m & -m, 512),
        gemm_mnk=[m, oc, k],
        output_tiles=288,
        tiles_per_cta=6,
        flops=2 * m * oc * k,
        compile_seconds=compile_seconds,
        correctness="not_run",
    )
    if args.compile_only:
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    generator = torch.Generator().manual_seed(321)
    data = torch.randint(-2, 3, (n, h, w, ic), generator=generator).half()
    weight = torch.randint(-2, 3, (oc, kh, kh, ic), generator=generator).half()
    if not args.skip_check:
        expected = (
            torch.nn.functional.conv2d(
                data.permute(0, 3, 1, 2).float(),
                weight.permute(0, 3, 1, 2).float(),
                padding=padding,
            )
            .permute(0, 2, 3, 1)
            .half()
            .contiguous()
        )
    tuning = {k: v for k, v in options.items() if k not in ("N", "H", "W", "IC", "OC", "kernel_H")}
    with torch.cuda.device(args.device):
        data_gpu, weight_gpu = data.cuda(), weight.cuda()
        torch.cuda.synchronize()
        print(f"LAUNCH {args.case}: GEMM {m}x{oc}x{k}, grid48, six tiles/CTA", flush=True)
        started = time.monotonic()
        actual = conv2d_wasp(data_gpu, weight_gpu, **tuning)
        torch.cuda.synchronize()
        result["dispatch_wall_seconds"] = time.monotonic() - started
        if not args.skip_check:
            actual_cpu = actual.cpu()
            torch.testing.assert_close(actual_cpu, expected, rtol=0, atol=0)
            result.update(correctness="PASS", mismatch_elements=0)
        if args.mode == "bench":
            from tilelang.profiler import do_bench

            # Time the prepared kernel, excluding Python validation/compilation.
            latency_ms = do_bench(
                lambda: kernel(data_gpu, weight_gpu), warmup=args.warmup, rep=args.rep, backend=args.backend, device=args.device
            )
            result.update(latency_us=latency_ms * 1000, tflops=result["flops"] / latency_ms / 1e9)
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def add_model_metrics(directory, result):
    paths = list(directory.glob("m5out/0/*/stats.txt"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one PMD stats.txt in {directory}, got {len(paths)}")
    stats = {m[1]: float(m[2]) for m in re.finditer(r"^(\S+)\s+([\d.eE+-]+)(?:\s|$)", paths[0].read_text(), re.M)}
    active = busy = 0
    for cu in range(48):
        prefix = f"system.shaders.CUs{cu:02d}."
        if stats[prefix + "completedWGs"] != 1 or stats[prefix + "numInstrTypeExecuted::MMOP"] != 6 * 73728:
            raise RuntimeError(f"CU{cu} did not execute exactly six output tiles")
        active += sum(stats[prefix + f"SIMD{s}.activeTimeCounter"] for s in range(4))
        busy += sum(stats[prefix + f"SIMD{s}.mmopRunTimeCounter"] for s in range(4))
    cycles = stats["system.gcSimCycles"]
    result.update(
        cycles=cycles,
        latency_us=cycles / stats["gcFrequency"] / 1000,
        mmac_busy_percent=100 * busy / active,
        effective_peak_percent=100 * result["flops"] / (cycles * 48 * 4096),
        all_48_cus_six_tiles=True,
        perf=[str(p) for p in paths[0].parent.glob("[0-9]*_python*.perf")],
    )
    result["tflops"] = result["flops"] / result["latency_us"] / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("all", *CASES), default="all")
    parser.add_argument(
        "--mode",
        choices=("bench", "model"),
        default="model" if os.environ.get("GPU_CHIP") else "bench",
        help="model launches each case once; bench repeats on hardware",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--backend", choices=("event", "cudagraph"), default="cudagraph")
    parser.add_argument("--warmup", type=float, default=25, help="hardware warmup budget in ms")
    parser.add_argument("--rep", type=float, default=100, help="hardware measurement budget in ms")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--artifact-dir", default="conv_wasp_bench_results")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    directory = Path(args.artifact_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if args.worker:
        run_case(args, directory)
        return
    results = []
    for case in CASES if args.case == "all" else (args.case,):
        case_dir = directory / case
        case_dir.mkdir(exist_ok=True)
        if any(case_dir.glob("m5out/0/*/stats.txt")):
            raise RuntimeError(f"{case_dir} already contains model results; choose a new --artifact-dir")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        if args.mode == "model":
            env.setdefault("GPU_DFLAGS", '["TT0","TT32","Perf"]')
            env.setdefault("GPU_ARGS", '["--gpu-clock=1.9GHz"]')
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--case",
            case,
            "--mode",
            args.mode,
            "--device",
            str(args.device),
            "--backend",
            args.backend,
            "--warmup",
            str(args.warmup),
            "--rep",
            str(args.rep),
            "--artifact-dir",
            str(case_dir),
        ]
        if args.skip_check:
            command.append("--skip-check")
        if args.compile_only:
            command.append("--compile-only")
        subprocess.run(command, cwd=case_dir, env=env, check=True)
        result_path = case_dir / "result.json"
        result = json.loads(result_path.read_text())
        if args.mode == "model" and not args.compile_only:
            add_model_metrics(case_dir, result)
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        (directory / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        if "latency_us" in result:
            print(
                f"{case}: {result['latency_us']:.3f} us, {result['tflops']:.2f} TFLOP/s"
                + (
                    f", MMAC busy {result['mmac_busy_percent']:.2f}%, effective peak {result['effective_peak_percent']:.2f}%"
                    if args.mode == "model"
                    else ""
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
