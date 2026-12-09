# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Benchmark persistent HCU WASP convolution on hardware or PMD.

python -m perf.convolution.bench_conv_wasp  # FP16 convolution
python -m perf.convolution.bench_conv_wasp --dtype int8 --case 1x1-dequant
python -m perf.convolution.bench_conv_wasp --dtype int8 --case 1x1-requant
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


INT8_1X1 = dict(N=1024, H=7, W=7, IC=2048, OC=512, kernel_size=1, padding=0, k_stagger_groups=0)
INT8_3X3 = dict(N=512, H=14, W=14, IC=256, OC=256, kernel_size=3, padding=1)
CASES = {
    "fp16": {
        "1x1": dict(N=1, H=96, W=128, IC=4608, OC=1536, kernel_H=1, padding=0, k_stagger_groups=16),
        "3x3": dict(N=1, H=96, W=128, IC=512, OC=1536, kernel_H=3, padding=1, k_stagger_groups=0),
    },
    "int8": {
        "1x1-dequant": dict(**INT8_1X1, requantize=False),
        "1x1-requant": dict(**INT8_1X1, requantize=True),
        "3x3-dequant": dict(**INT8_3X3, requantize=False),
        "3x3-requant": dict(**INT8_3X3, requantize=True),
    },
}
COMMON_TUNING = dict(
    block_M=256,
    block_N=256,
    stride=1,
    dilation=1,
    use_matrix_load_filter=True,
)
FP16_TUNING = dict(
    **COMMON_TUNING,
    num_persistent_blocks=48,
    block_K=64,
    use_matrix_store=True,
    filter_bypass_l1=True,
    input_bypass_l1=False,
    unroll_samples=True,
    matrix_store_batch_atoms=2,
    dynamic_nhw=False,
)
INT8_TUNING = dict(**COMMON_TUNING, block_K=128, num_persistent_blocks=96, group_oc_tiles_on_die=True)
MMAC_K = {"fp16": 16, "int8": 32}


def _case_label(dtype, case, dsl_matrix_store, use_s_barrier):
    if dtype == "fp16":
        return case
    store = "-dsl" if dsl_matrix_store else ""
    sync = "-s-barrier" if use_s_barrier else ""
    return f"int8-{case}{store}{sync}"


def _select_cases(dtype, case, output_dtype):
    cases = CASES[dtype]
    if dtype == "fp16":
        if output_dtype == "int8":
            raise ValueError("--output-dtype int8 requires --dtype int8")
        if case == "all":
            return tuple(cases)
        if case in cases:
            return (case,)
        raise ValueError("FP16 convolution supports 1x1 and 3x3")

    requantize = output_dtype == "int8"
    if case in cases:
        if output_dtype is not None and cases[case]["requantize"] != requantize:
            raise ValueError(f"--output-dtype {output_dtype} conflicts with case {case}")
        return (case,)
    if case == "all":
        return tuple(name for name, config in cases.items() if config["requantize"] == requantize)
    epilogue = "requant" if requantize else "dequant"
    return (f"{case}-{epilogue}",)


def run_case(args, directory):
    # Import after the child process has entered its own artifact directory:
    # PMD reads its configuration during torch/runtime initialization.
    import torch
    from perf.convolution.conv_wasp import _conv_geometry

    torch.set_num_threads(8)
    is_int8 = args.dtype == "int8"
    config = CASES[args.dtype][args.case]
    requantize = config.get("requantize", False)
    label = _case_label(args.dtype, args.case, args.dsl_matrix_store, args.s_barrier)
    if is_int8:
        from perf.convolution.conv_int8_api import get_conv_int8_kernel as get_kernel

        options = {**INT8_TUNING, **config, "use_s_barrier": args.s_barrier}
        if args.group_oc_tiles_on_die is not None:
            options["group_oc_tiles_on_die"] = args.group_oc_tiles_on_die
        if args.dsl_matrix_store:
            options["use_dsl_matrix_store"] = True
        if args.batch is not None:
            options["N"] = args.batch
        if args.num_persistent_blocks is not None:
            options["num_persistent_blocks"] = args.num_persistent_blocks
        kh = options["kernel_size"]
    else:
        from perf.convolution.conv_wasp_api import get_conv_wasp_kernel as get_kernel

        options = {**FP16_TUNING, **config}
        kh = options["kernel_H"]
    started = time.monotonic()
    kernel = get_kernel(**options, device=args.device)
    compile_seconds = time.monotonic() - started
    (directory / "kernel.cpp").write_text(kernel.get_kernel_source())
    n, h, w, ic, oc = (options[k] for k in ("N", "H", "W", "IC", "OC"))
    padding, stride, dilation = (options[key] for key in ("padding", "stride", "dilation"))
    _, oh, ow = _conv_geometry(h, w, kh, kh, stride, dilation, padding)
    m, k = n * oh * ow, kh * kh * ic
    bm, bn = options["block_M"], options["block_N"]
    output_tiles = ((m + bm - 1) // bm) * ((oc + bn - 1) // bn)
    grid_size = min(options["num_persistent_blocks"], output_tiles)
    tiles_per_cta, extra_tiles = divmod(output_tiles, grid_size)
    tile_distribution = {tiles_per_cta: grid_size - extra_tiles}
    if extra_tiles:
        tile_distribution[tiles_per_cta + 1] = extra_tiles
    result = dict(
        case=args.case.split("-", 1)[0],
        benchmark_case=args.case,
        dtype=args.dtype,
        output_dtype="int8" if requantize else "float16",
        options=options,
        gemm_mnk=[m, oc, k],
        grid_size=grid_size,
        output_tiles=output_tiles,
        tiles_per_cta=tiles_per_cta if not extra_tiles else None,
        output_tiles_by_cta_distribution=tile_distribution,
        compute_ops=2 * m * oc * k,
        compile_seconds=compile_seconds,
        correctness="not_run",
    )
    if is_int8:
        result["epilogue"] = "requant" if requantize else "dequant"
        result["pipeline"] = "s-barrier" if args.s_barrier else "ebarrier"
    else:
        result.update(max_m_align=min(m & -m, 2 * bm), flops=result["compute_ops"])
    if args.compile_only:
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    generator = torch.Generator().manual_seed(321)
    input_dtype = torch.int8 if is_int8 else torch.float16
    lo, hi = (-8, 8) if is_int8 else (-2, 3)
    data = torch.randint(lo, hi, (n, h, w, ic), generator=generator).to(input_dtype)
    weight = torch.randint(lo, hi, (oc, kh, kh, ic), generator=generator).to(input_dtype)
    inputs = (data, weight)
    if is_int8:
        activation_scale = torch.tensor([1 / 32], dtype=torch.float32)
        weight_scale = torch.arange(1, oc + 1, dtype=torch.float32) / 256
        bias = (torch.arange(oc, dtype=torch.float32) - oc // 2) / 4
        inputs += (activation_scale, weight_scale, bias)
        if requantize:
            output_inv_scale = torch.tensor([8.0], dtype=torch.float32)
            inputs += (output_inv_scale,)
            result["output_inv_scale"] = output_inv_scale.item()
    if not args.skip_check:
        expected = torch.nn.functional.conv2d(
            data.permute(0, 3, 1, 2).float(),
            weight.permute(0, 3, 1, 2).float(),
            padding=padding,
            stride=stride,
            dilation=dilation,
        ).permute(0, 2, 3, 1)
        if is_int8:
            expected = torch.relu(expected * (activation_scale * weight_scale) + bias)
        if requantize:
            expected = (expected * output_inv_scale).round().clamp_(0, 127).to(torch.int8)
        else:
            expected = expected.half()
        expected = expected.reshape(m, oc)
    with torch.cuda.device(args.device):
        gpu_inputs = tuple(tensor.cuda() for tensor in inputs)
        torch.cuda.synchronize()
        print(f"LAUNCH {label}: GEMM {m}x{oc}x{k}, {grid_size} CTAs, {output_tiles} output tiles", flush=True)
        started = time.monotonic()
        actual = kernel(*gpu_inputs)
        torch.cuda.synchronize()
        result["dispatch_wall_seconds"] = time.monotonic() - started
        if not args.skip_check:
            actual_cpu = actual.cpu()
            torch.testing.assert_close(actual_cpu, expected, rtol=0, atol=0)
            result.update(correctness="PASS", mismatch_elements=0)
        if args.mode == "bench":
            from tilelang.profiler import do_bench

            # Time the prepared kernel, excluding Python validation/compilation.
            latency_ms = do_bench(lambda: kernel(*gpu_inputs), warmup=args.warmup, rep=args.rep, backend=args.backend, device=args.device)
            result["latency_us"] = latency_ms * 1000
            throughput_key = "tops" if is_int8 else "tflops"
            result[throughput_key] = result["compute_ops"] / latency_ms / 1e9
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


def add_model_metrics(directory, result):
    paths = list(directory.glob("m5out/0/*/stats.txt"))
    if len(paths) != 1:
        raise RuntimeError(f"expected one PMD stats.txt in {directory}, got {len(paths)}")
    stats = {m[1]: float(m[2]) for m in re.finditer(r"^(\S+)\s+([\d.eE+-]+)(?:\s|$)", paths[0].read_text(), re.M)}
    cu_workgroups = {
        match[1]: int(value)
        for name, value in stats.items()
        if (match := re.fullmatch(r"(system\.shaders\d*\.CUs\d+\.)completedWGs", name))
    }
    grid_size = result["grid_size"]
    if not cu_workgroups or sum(cu_workgroups.values()) != grid_size:
        raise RuntimeError(f"PMD completed {sum(cu_workgroups.values())} workgroups, expected {grid_size}")
    options = result["options"]
    mmac_k = MMAC_K[result["dtype"]]
    mmacs_per_tile = options["block_M"] * options["block_N"] * result["gemm_mnk"][2] // (16 * 16 * mmac_k)
    # The PMD benchmark configuration uses four SIMDs and eight cycles per MMAC.
    peak_ops_per_cu_cycle = 4 * (2 * 16 * 16 * mmac_k) // 8
    tile_counts = Counter()
    active = busy = 0
    for prefix, workgroups in cu_workgroups.items():
        tiles, remainder = divmod(int(stats[prefix + "numInstrTypeExecuted::MMOP"]), mmacs_per_tile)
        if remainder or workgroups != int(tiles > 0):
            raise RuntimeError(f"{prefix.rstrip('.')} has inconsistent MMAC and persistent CTA counts")
        if tiles:
            tile_counts[tiles] += 1
        active += sum(stats[prefix + f"SIMD{s}.activeTimeCounter"] for s in range(4))
        busy += sum(stats[prefix + f"SIMD{s}.mmopRunTimeCounter"] for s in range(4))
    expected_tiles = {int(count): cus for count, cus in result["output_tiles_by_cta_distribution"].items()}
    if tile_counts != expected_tiles:
        raise RuntimeError(f"PMD output tile distribution {dict(tile_counts)} differs from {expected_tiles}")
    cycles = stats["system.gcSimCycles"]
    num_cus = len(cu_workgroups)
    result.update(
        cycles=cycles,
        frequency_ghz=stats["gcFrequency"],
        latency_us=cycles / stats["gcFrequency"] / 1000,
        mmac_busy_percent=100 * busy / active,
        effective_peak_percent=100 * result["compute_ops"] / (cycles * num_cus * peak_ops_per_cu_cycle),
        peak_ops_per_cu_cycle=peak_ops_per_cu_cycle,
        workgroups_by_cu_distribution=dict(Counter(cu_workgroups.values())),
        output_tiles_by_cu_distribution=dict(tile_counts),
        perf=[str(p) for p in paths[0].parent.glob("[0-9]*_python*.perf")],
    )
    throughput_key = "tops" if result["dtype"] == "int8" else "tflops"
    result[throughput_key] = result["compute_ops"] / result["latency_us"] / 1e6
    if result["dtype"] == "fp16":
        result["all_48_cus_six_tiles"] = tile_counts == {6: 48} and num_cus == 48


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=tuple(CASES), default="fp16", help="input and weight precision")
    parser.add_argument(
        "--output-dtype",
        choices=("fp16", "int8"),
        help="select the INT8 output for legacy shape names or all (default fp16)",
    )
    parser.add_argument("--dsl-matrix-store", action="store_true", help="use T.matrix_store for the INT8 output")
    parser.add_argument(
        "--s-barrier",
        action=argparse.BooleanOptionalAction,
        help="use the single-producer INT8 CTA-barrier schedule (default for INT8)",
    )
    parser.add_argument(
        "--case",
        choices=("all", *CASES["fp16"], *CASES["int8"]),
        default="all",
        help="select a named case or use all to run both shapes for the selected output",
    )
    parser.add_argument("--batch", type=int, help="override the INT8 case batch size")
    parser.add_argument("--num-persistent-blocks", type=int, help="override the INT8 persistent CTA count; default: 96")
    parser.add_argument(
        "--group-oc-tiles-on-die",
        action=argparse.BooleanOptionalAction,
        help="group the OC tiles of each INT8 M tile on one die (default for INT8)",
    )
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
    parser.add_argument("--worker-prefix", default="", help="optional launcher prefix for each benchmark subprocess")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        selected_cases = _select_cases(args.dtype, args.case, args.output_dtype)
    except ValueError as error:
        parser.error(str(error))
    if args.batch is not None and (args.dtype != "int8" or args.batch <= 0):
        parser.error("--batch requires INT8 and a positive batch size")
    if args.num_persistent_blocks is not None and (args.dtype != "int8" or args.num_persistent_blocks <= 0):
        parser.error("--num-persistent-blocks requires INT8 and a positive CTA count")
    if args.dsl_matrix_store and any(not CASES[args.dtype][case].get("requantize") for case in selected_cases):
        parser.error("--dsl-matrix-store requires a requantization case")
    if args.s_barrier is not None and args.dtype != "int8":
        parser.error("--s-barrier/--no-s-barrier requires INT8")
    if args.s_barrier is None:
        args.s_barrier = args.dtype == "int8"
    directory = Path(args.artifact_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if args.worker:
        (args.case,) = selected_cases
        run_case(args, directory)
        return
    results = []
    for case in selected_cases:
        name = _case_label(args.dtype, case, args.dsl_matrix_store, args.s_barrier)
        case_dir = directory / name
        case_dir.mkdir(exist_ok=True)
        if any(case_dir.glob("m5out/0/*/stats.txt")):
            raise RuntimeError(f"{case_dir} already contains model results; choose a new --artifact-dir")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        if args.mode == "model":
            env.setdefault("GPU_DFLAGS", '["TT0","TT32","Perf"]')
            env.setdefault("GPU_ARGS", '["--gpu-clock=1.9GHz"]')
        command = [
            *shlex.split(args.worker_prefix),
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--case",
            case,
            "--dtype",
            args.dtype,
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
        if args.dsl_matrix_store:
            command.append("--dsl-matrix-store")
        if args.dtype == "int8":
            command.append("--s-barrier" if args.s_barrier else "--no-s-barrier")
        if args.compile_only:
            command.append("--compile-only")
        if args.batch is not None:
            command.extend(["--batch", str(args.batch)])
        if args.num_persistent_blocks is not None:
            command.extend(["--num-persistent-blocks", str(args.num_persistent_blocks)])
        if args.group_oc_tiles_on_die is not None:
            command.append("--group-oc-tiles-on-die" if args.group_oc_tiles_on_die else "--no-group-oc-tiles-on-die")
        subprocess.run(command, cwd=case_dir, env=env, check=True)
        result_path = case_dir / "result.json"
        result = json.loads(result_path.read_text())
        if args.mode == "model" and not args.compile_only:
            add_model_metrics(case_dir, result)
            result_path.write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
        (directory / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
        if "latency_us" in result:
            int8 = args.dtype == "int8"
            throughput = result["tops"] if int8 else result["tflops"]
            unit = "TOPS" if int8 else "TFLOP/s"
            print(
                f"{name}: {result['latency_us']:.3f} us, {throughput:.2f} {unit}"
                + (
                    f", MMAC busy {result['mmac_busy_percent']:.2f}%, effective peak {result['effective_peak_percent']:.2f}%"
                    if args.mode == "model"
                    else ""
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
