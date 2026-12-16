"""Experimental gfx946 PatchEmbed kernels for M=256, N=1152, K=1536."""

import tilelang
import tilelang.language as T


TILES = {
    'mmac64': (64, 64, 256),
    'mmac96': (32, 96, 256),
    'mmac32': (32, 32, 256),
    'mmac32w1': (32, 32, 64),
    'mmac32w1k64': (32, 32, 64),
    'mmac32w2k64': (32, 32, 128),
    'mmac32w4k64': (32, 32, 256),
    'pack2k64': (32, 32, 256),
    'valu32': (32, 32, 256),
    'valu16': (16, 16, 64),
}


def compile_small_m(variant):
    bm, bn, threads = TILES[variant]
    bk = 64 if variant.endswith('k64') else 32
    dtype = 'bfloat16'
    use_mmac = not variant.startswith('valu')
    k_pack = 2 if variant == 'pack2k64' else 1
    width = bm * bn // threads

    @T.prim_func
    def patch_small(
        data: T.Tensor((256, 1536), dtype),
        weight: T.Tensor((1152, 1536), dtype),
        bias: T.Tensor((1152,), dtype),
        out: T.Tensor((256, 1152), dtype),
    ):
        with T.Kernel(1152 // bn, 256 // bm, threads=threads) as (bx, by):
            activation = T.alloc_shared((bm, bk), dtype)
            filters = T.alloc_shared((bn, bk), dtype)
            if use_mmac:
                accum = T.alloc_fragment((bm, bn), 'float32')
                T.clear(accum)
                for step in T.Pipelined(1536 // bk, num_stages=2):
                    T.copy(data[by * bm, step * bk], activation)
                    T.copy(weight[bx * bn, step * bk], filters)
                    T.gemm(activation, filters, accum, transpose_B=True, k_pack=k_pack)
                for row, col in T.Parallel(bm, bn):
                    out[by * bm + row, bx * bn + col] = T.cast(
                        accum[row, col] + T.cast(bias[bx * bn + col], 'float32'), dtype)
            else:
                lane = T.get_thread_binding()
                col = lane % bn
                partial = T.alloc_local((width,), 'float32')
                T.clear(partial)
                for step in T.Pipelined(1536 // bk, num_stages=2):
                    T.copy(data[by * bm, step * bk], activation)
                    T.copy(weight[bx * bn, step * bk], filters)
                    for inner in T.unroll(bk):
                        for index in T.unroll(width):
                            row = lane // bn + index * (threads // bn)
                            partial[index] += T.cast(activation[row, inner], 'float32') * T.cast(filters[col, inner], 'float32')
                for index in T.unroll(width):
                    row = lane // bn + index * (threads // bn)
                    out[by * bm + row, bx * bn + col] = T.cast(
                        partial[index] + T.cast(bias[bx * bn + col], 'float32'), dtype)

    return tilelang.compile(patch_small, out_idx=[3])
