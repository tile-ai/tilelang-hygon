"""Public BF16 Conv3d entry points."""

from perf.convolution.conv3d_bf16_gfx946 import (
    _cached_wasp_kernel,
    auto_select_gfx946_schedule,
    conv3d_bf16,
    conv3d_bf16_gfx946,
    gemm_bf16_wasp_bias,
    is_zerocopy_patchembed,
    select_bf16_auto_schedule,
)

__all__ = [
    "auto_select_gfx946_schedule",
    "conv3d_bf16",
    "conv3d_bf16_gfx946",
    "gemm_bf16_wasp_bias",
    "is_zerocopy_patchembed",
    "select_bf16_auto_schedule",
]


def get_conv3d_bf16_kernel(M: int, N: int, K: int, *, num_persistent_blocks: int, auto_schedule: bool = True, **options):
    """Return a cached matrix kernel for a static flattened shape."""
    if auto_schedule:
        options = {**select_bf16_auto_schedule(M, N, K, num_persistent_blocks), **options}
    options["num_persistent_blocks"] = num_persistent_blocks
    return _cached_wasp_kernel(M, N, K, **options)


__all__.append("get_conv3d_bf16_kernel")
