"""Tile mapping and HyTiS tail planning for BF16 PatchEmbed."""

import math

import tilelang.hcu.language as T


def _map_tile_id_py(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _map_tile_id_tir(tid, m_tiles, n_tiles, layout_kind, group_size):
    if layout_kind == "row":
        return tid // n_tiles, tid % n_tiles
    if layout_kind == "group_m":
        group_tiles = group_size * n_tiles
        gid = tid // group_tiles
        in_g = tid % group_tiles
        first_m = gid * group_size
        cur_gm = T.min(group_size, m_tiles - first_m)
        return first_m + in_g % cur_gm, in_g // cur_gm
    group_tiles = group_size * m_tiles
    gid = tid // group_tiles
    in_g = tid % group_tiles
    first_n = gid * group_size
    cur_gn = T.min(group_size, n_tiles - first_n)
    return in_g // cur_gn, first_n + in_g % cur_gn


def _select_adaptive_tile_layout(m_tiles, n_tiles, grid_x, full_m, full_n, active_tiles):
    """HyTiS §3.3 analytical model: minimize wave-level DRAM->L2 traffic."""
    if m_tiles <= 1 or n_tiles <= 1 or active_tiles <= grid_x:
        return "row", 1
    candidates = [("row", 1)]
    s_gm_f = math.sqrt(grid_x * full_n / full_m)
    for s in {max(1, min(m_tiles, math.floor(s_gm_f))), max(1, min(m_tiles, math.ceil(s_gm_f)))}:
        candidates.append(("group_m", s))
    s_gn_f = math.sqrt(grid_x * full_m / full_n)
    for s in {max(1, min(n_tiles, math.floor(s_gn_f))), max(1, min(n_tiles, math.ceil(s_gn_f)))}:
        candidates.append(("group_n", s))

    best = ("row", 1)
    best_vol = None
    for kind, gs in candidates:
        vol = 0
        for wave_start in range(0, active_tiles, grid_x):
            ms, ns = set(), set()
            for tid in range(wave_start, min(wave_start + grid_x, active_tiles)):
                tm, tn = _map_tile_id_py(tid, m_tiles, n_tiles, kind, gs)
                ms.add(tm)
                ns.add(tn)
            vol += len(ms) * full_m + len(ns) * full_n
        if best_vol is None or vol < best_vol:
            best_vol = vol
            best = (kind, gs)
    return best


def _plan_hytis_tail(
    total_blocks, num_persistent_blocks, block_M, block_N, use_hytis, num_stages, allow_m64=True
):
    """Plan HyTiS two-level (or LO-only) tail split for BF16 WASP.

    Prefers 64x128 (factor=4 for BN=128) when the coalesced 16-row C++ epilogue is available,
    falling back to 128x128 (factor=2 for BN=128) for larger tails.
    """
    if not (use_hytis and num_stages in (2, 4) and block_M == 256 and block_N in (128, 256)):
        return None
    n1_waves, rem_tiles = divmod(total_blocks, num_persistent_blocks)
    if rem_tiles == 0:
        return None
    candidates = ((64, 128), (128, 128)) if allow_m64 else ((128, 128),)
    for l2_block_m, l2_block_n in candidates:
        if block_M % l2_block_m != 0 or block_N % l2_block_n != 0:
            continue
        sub_m, sub_n = block_M // l2_block_m, block_N // l2_block_n
        factor = sub_m * sub_n
        if factor > 1 and rem_tiles * factor <= num_persistent_blocks:
            return dict(
                n1_waves=n1_waves,
                n1_tiles=n1_waves * num_persistent_blocks,
                rem_tiles=rem_tiles,
                l2_block_m=l2_block_m,
                l2_half_m=l2_block_m // 2,
                l2_block_n=l2_block_n,
                sub_m=sub_m,
                sub_n=sub_n,
                factor=factor,
                n2_tiles=rem_tiles * factor,
                lo_only=(n1_waves == 0),
            )
    return None
