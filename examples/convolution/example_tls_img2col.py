"""HCU TLS convolution with the existing MLS descriptor/reader.

``convolution`` retains the single-sample matrix_load weight baseline.
``convolution_filter`` groups samples and loads native OC/KH/KW/IC weights
through TLS. Stages 1/2 use automatic pipeline commit/wait and LDS barriers;
stage 0 uses explicit commit/wait with automatic LDS barriers.
Hardware samp_num is always zero.
"""

import argparse
import numpy as np
import torch
import tilelang
import tilelang.hcu.language as T


@tilelang.jit
def convolution(data, weight, filter_size=3, padding=1, block_m=32, block_k=32, threads=64, stride=1, dilation=1):
    N, H, W, C, F = T.const("N, H, W, C, F")
    OH = (H + 2 * padding - dilation * (filter_size - 1) - 1) // stride + 1
    OW = (W + 2 * padding - dilation * (filter_size - 1) - 1) // stride + 1
    data: T.Tensor((N, H, W, C), T.float16)
    weight: T.Tensor((filter_size * filter_size * C, F), T.float16)
    output = T.empty((N * OH * OW, F), T.float32)

    with T.Kernel(T.ceildiv(F, 32), T.ceildiv(N * OH * OW, block_m), threads=threads) as (bx, by):
        data_lds = T.alloc_shared((block_m, block_k), T.float16)
        weight_lds = T.alloc_shared((block_k, 32), T.float16)
        data_fragment = T.alloc_fragment((block_m, block_k), T.float16)
        weight_fragment = T.alloc_fragment((block_k, 32), T.float16)
        accum = T.alloc_fragment((block_m, 32), T.float32)
        T.clear(accum)
        for sample in T.unroll(filter_size * filter_size):
            for channel in T.serial(T.ceildiv(C, block_k)):
                T.img2col_load(
                    data,
                    data_lds,
                    output_coord=(by * block_m % OW, by * block_m // OW % OH, by * block_m // (OH * OW)),
                    coffset=channel * (block_k // 32),
                    filter_size=filter_size,
                    padding=padding,
                    stride=stride,
                    dilation=dilation,
                    sample_idx=sample,
                )
                T.s_waitcnt(0, flag="vmcnt")
                T.sync_threads()
                T.ds_read_format(data_lds, data_fragment)
                T.matrix_load(weight[sample * C + channel * block_k, bx * 32], weight_lds)
                T.s_waitcnt(0, flag="vmcnt")
                T.sync_threads()
                T.ds_read_format(weight_lds, weight_fragment)
                T.gemm(data_fragment, weight_fragment, accum)
                # Finish all LDS reads before the next asynchronous overwrite.
                T.s_waitcnt(0, flag="lgkmcnt")
                T.sync_threads()
        T.copy(accum, output[by * block_m, bx * 32])
    return output


@tilelang.jit
def convolution_filter(
    data, weight, filter_size=3, padding=1, block_m=32, block_k=32, sample_num=2, threads=64, num_stages=0, stride=1, dilation=1
):
    N, H, W, C, F = T.const("N, H, W, C, F")
    OH = (H + 2 * padding - dilation * (filter_size - 1) - 1) // stride + 1
    OW = (W + 2 * padding - dilation * (filter_size - 1) - 1) // stride + 1
    total_k = block_k * sample_num
    tail = filter_size * filter_size % sample_num
    channel_tiles = T.ceildiv(C, block_k)
    data: T.Tensor((N, H, W, C), T.float16)
    weight: T.Tensor((F, filter_size, filter_size, C), T.float16)
    output = T.empty((N * OH * OW, F), T.float32)

    with T.Kernel(T.ceildiv(F, 32), T.ceildiv(N * OH * OW, block_m), threads=threads) as (bx, by):
        data_lds = T.alloc_shared((block_m, total_k), T.float16)
        weight_lds = T.alloc_shared((32, total_k), T.float16)
        data_fragment = T.alloc_fragment((block_m, total_k), T.float16)
        weight_fragment = T.alloc_fragment((32, total_k), T.float16)
        accum = T.alloc_fragment((block_m, 32), T.float32)
        T.clear(accum)
        # A single reduction loop exposes both sample and channel iterations
        # to pipeline planning. Each TLS call fills the entire destination.
        for iteration in T.Pipelined(filter_size * filter_size // sample_num * channel_tiles, num_stages=num_stages):
            group = iteration // channel_tiles
            channel = iteration % channel_tiles
            T.img2col_load(
                data,
                data_lds,
                output_coord=(by * block_m % OW, by * block_m // OW % OH, by * block_m // (OH * OW)),
                coffset=channel * (block_k // 32),
                filter_size=filter_size,
                padding=padding,
                stride=stride,
                dilation=dilation,
                sample_idx=group * sample_num,
                sample_num=sample_num,
            )
            T.filter_load(
                weight,
                weight_lds,
                output_channel=bx * 32,
                coffset=channel * (block_k // 32),
                sample_idx=group * sample_num,
                sample_num=sample_num,
            )
            if num_stages == 0:
                # Stage 0 has no pipeline groups. Commit both TLS loads
                # explicitly before waiting; ThreadSync supplies barriers.
                T.ptx_commit_group()
                T.ptx_wait_group(0)
            T.ds_read_format(data_lds, data_fragment)
            T.ds_read_format(weight_lds, weight_fragment)
            T.gemm(data_fragment, weight_fragment, accum, transpose_B=True)
        # A smaller final sample window has a different real K shape. Never
        # issue an invalid sample, even when channel zero fill is enabled.
        if tail:
            tail_data_lds = T.alloc_shared((block_m, block_k * tail), T.float16)
            tail_weight_lds = T.alloc_shared((32, block_k * tail), T.float16)
            tail_data_fragment = T.alloc_fragment((block_m, block_k * tail), T.float16)
            tail_weight_fragment = T.alloc_fragment((32, block_k * tail), T.float16)
            for channel in T.Pipelined(channel_tiles, num_stages=num_stages):
                T.img2col_load(
                    data,
                    tail_data_lds,
                    output_coord=(by * block_m % OW, by * block_m // OW % OH, by * block_m // (OH * OW)),
                    coffset=channel * (block_k // 32),
                    filter_size=filter_size,
                    padding=padding,
                    stride=stride,
                    dilation=dilation,
                    sample_idx=filter_size * filter_size - tail,
                    sample_num=tail,
                )
                T.filter_load(
                    weight,
                    tail_weight_lds,
                    output_channel=bx * 32,
                    coffset=channel * (block_k // 32),
                    sample_idx=filter_size * filter_size - tail,
                    sample_num=tail,
                )
                if num_stages == 0:
                    T.ptx_commit_group()
                    T.ptx_wait_group(0)
                T.ds_read_format(tail_data_lds, tail_data_fragment)
                T.ds_read_format(tail_weight_lds, tail_weight_fragment)
                T.gemm(tail_data_fragment, tail_weight_fragment, accum, transpose_B=True)
        T.copy(accum, output[by * block_m, bx * 32])
    return output


def run_case(
    block_m,
    block_k,
    threads,
    filter_size,
    padding,
    channels=32,
    sample_num=2,
    native_filter=True,
    features=32,
    num_stages=0,
    stride=1,
    dilation=1,
    n=2,
    h=4,
    w=4,
):
    effective_filter = dilation * (filter_size - 1) + 1
    oh = (h + 2 * padding - effective_filter) // stride + 1
    ow = (w + 2 * padding - effective_filter) // stride + 1
    if min(oh, ow) <= 0:
        raise ValueError("input/padding must produce a nonempty convolution output")
    if not 1 <= sample_num <= filter_size * filter_size:
        raise ValueError("sample_num must be within the filter window")
    rng = np.random.default_rng(42)
    data = rng.integers(-2, 3, (n, h, w, channels)).astype(np.float16)
    weight_shape = (features, filter_size, filter_size, channels) if native_filter else (filter_size * filter_size * channels, features)
    weight = rng.integers(-2, 3, weight_shape).astype(np.float16)
    # Input generation and golden stay on CPU. The model executes only TileLang.
    data_gpu = torch.from_numpy(data).cuda()
    weight_gpu = torch.from_numpy(weight).cuda()
    config = dict(
        N=n,
        H=h,
        W=w,
        C=channels,
        F=features,
        filter_size=filter_size,
        padding=padding,
        block_m=block_m,
        block_k=block_k,
        threads=threads,
        stride=stride,
        dilation=dilation,
    )
    if native_filter:
        kernel = convolution_filter.compile(**config, sample_num=sample_num, num_stages=num_stages)
    else:
        kernel = convolution.compile(**config)
    actual = kernel(data_gpu, weight_gpu).cpu().numpy()
    padded = np.pad(data.astype(np.float32), ((0, 0), (padding, padding), (padding, padding), (0, 0)))
    golden = np.zeros((n, oh, ow, features), dtype=np.float32)
    for r in range(filter_size):
        for s in range(filter_size):
            tap = weight[:, r, s, :].T if native_filter else weight[(r * filter_size + s) * channels : (r * filter_size + s + 1) * channels]
            tap = tap.astype(np.float32)
            golden += (
                padded[:, r * dilation : r * dilation + oh * stride : stride, s * dilation : s * dilation + ow * stride : stride, :] @ tap
            )
    golden = golden.reshape(-1, features)
    error = np.max(np.abs(actual - golden))
    print(
        f"TLS conv M={block_m} per_sample_K={block_k} samples={sample_num if native_filter else 1} "
        f"stages={num_stages} threads={threads} filter={filter_size} pad={padding} stride={stride} dilation={dilation} "
        f"C={channels} OC={features} "
        f"weight={'TLS_OC_R_S_C' if native_filter else 'MLS_RSC_OC'} max_error={error}",
        flush=True,
    )
    np.testing.assert_array_equal(actual, golden)
    return kernel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-m", type=int, default=32)
    parser.add_argument("--block-k", type=int, default=32)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument("--filter", type=int, default=3)
    parser.add_argument("--padding", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--height", type=int, default=4)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--stages", type=int, default=0)
    parser.add_argument("--features", type=int, default=32)
    parser.add_argument("--weight-mode", choices=("tls", "matrix"), default="tls")
    args = parser.parse_args()
    samples = args.samples if args.samples is not None else min(2, args.filter * args.filter)
    run_case(
        args.block_m,
        args.block_k,
        args.threads,
        args.filter,
        args.padding,
        args.channels,
        samples,
        args.weight_mode == "tls",
        args.features,
        args.stages,
        stride=args.stride,
        dilation=args.dilation,
        h=args.height,
        w=args.width,
    )
