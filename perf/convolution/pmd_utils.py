#!/usr/bin/env python3
"""PMD stats.txt parser for gfx946 (sb / sbx2 @ 1.5 GHz)."""

import glob
import os
import re
from typing import Dict, List


def parse_pmd_stats(run_dir: str, num_cus: int = 48, clock_ghz: float = 1.5) -> List[Dict]:
    """Parse dispatch timings, per-die TCC counts, and die-link request counts."""
    files = sorted(
        glob.glob(os.path.join(run_dir, "m5out", "0", "*", "stats.txt")),
        key=lambda p: int(os.path.basename(os.path.dirname(p))),
    )
    results = []
    for path in files:
        with open(path) as f:
            txt = f.read()

        def _get(pat, default=0.0):
            m = re.search(pat, txt, re.M)
            return float(m.group(1)) if m else default

        sim_ticks = _get(r"^system\.simTicks\s+(\d+)", 0)
        sim_freq = _get(r"^simFreq\s+(\d+)", 1e12)
        us_per_tick = 1e6 / sim_freq
        total_us = sim_ticks * us_per_tick
        wave_ticks = {}
        for shader, counter, ticks in re.findall(
            r"^system\.shaders(\d*)\.(firstWaveStartTick|lastWaveEndTick)\s+(\d+)", txt, re.M
        ):
            wave_ticks.setdefault(shader, {})[counter] = int(ticks)
        wave_intervals = [
            (ticks["firstWaveStartTick"], ticks["lastWaveEndTick"])
            for ticks in wave_ticks.values()
            if "firstWaveStartTick" in ticks and ticks.get("lastWaveEndTick", 0) > ticks["firstWaveStartTick"]
        ]
        body_us = (
            (max(end for _, end in wave_intervals) - min(start for start, _ in wave_intervals)) * us_per_tick
            if wave_intervals else total_us
        )

        tcc_by_die = {}
        for shader, kind, count in re.findall(
            r"^system\.shaders(\d*)\.cache_system\.tccs\d+\.num(Hit|Miss)Requests\s+(\d+)", txt, re.M
        ):
            counts = tcc_by_die.setdefault(int(shader or 0), {"hit": 0, "miss": 0})
            counts[kind.lower()] += int(count)
        tcc_hits = sum(counts["hit"] for counts in tcc_by_die.values())
        tcc_misses = sum(counts["miss"] for counts in tcc_by_die.values())
        die_link_requests = {}
        for link, kind, count in re.findall(
            r"^system\.dieSimXcdXcd(\d+)\.num(Read|Write|Atomic)Requests\s+(\d+)", txt, re.M
        ):
            die_link_requests.setdefault(int(link), {})[kind.lower()] = int(count)

        # Sum LDS bank conflicts across all CUs
        lds_conf = sum(int(float(v)) for v in re.findall(r"ldsBankConflict\s+([0-9.]+)", txt))
        # CU00 SIMD0 breakdown
        active_qc = _get(r"CUs00\.SIMD0\.activeTimeCounter\s+([0-9.]+)")
        no_vm_qc = _get(r"CUs00\.SIMD0\.noVorMInstCounter\s+([0-9.]+)")
        salu_qc = _get(r"CUs00\.SIMD0\.saluCounter\s+([0-9.]+)")
        lgkm_qc = _get(r"CUs00\.SIMD0\.waitLgkmCounter\s+([0-9.]+)")
        bar_qc = _get(r"CUs00\.SIMD0\.barrierCounter\s+([0-9.]+)")
        ibuf_qc = _get(r"CUs00\.SIMD0\.emptyBufferCounter\s+([0-9.]+)")
        mmac_pct = 100.0 * (active_qc - no_vm_qc) / active_qc if active_qc > 0 else 0.0
        salu_pct = 100.0 * salu_qc / active_qc if active_qc > 0 else 0.0
        lgkm_pct = 100.0 * lgkm_qc / active_qc if active_qc > 0 else 0.0
        bar_pct = 100.0 * bar_qc / active_qc if active_qc > 0 else 0.0
        ibuf_pct = 100.0 * ibuf_qc / active_qc if active_qc > 0 else 0.0

        results.append(
            dict(
                dispatch=int(os.path.basename(os.path.dirname(path))),
                total_us=total_us,
                body_us=body_us,
                wave_timing_valid=len(wave_intervals) == (2 if num_cus == 96 else 1),
                tcc_by_die=tcc_by_die,
                tcc_hits=tcc_hits,
                tcc_misses=tcc_misses,
                tcc_hit_pct=100.0 * tcc_hits / (tcc_hits + tcc_misses) if tcc_hits + tcc_misses else None,
                die_link_requests=die_link_requests,
                lds_conf=lds_conf,
                mmac_pct=mmac_pct,
                salu_pct=salu_pct,
                lgkm_pct=lgkm_pct,
                bar_pct=bar_pct,
                ibuf_pct=ibuf_pct,
            )
        )
    return results


def compute_perf(M: int, N: int, K: int, latency_us: float, num_cus: int = 48, clock_ghz: float = 1.5):
    flops = 2.0 * M * N * K
    tflops = flops / (latency_us * 1e-6) / 1e12
    # gfx946 BF16 16x16x16 v_mmac: 4096 FLOP/CU/cycle
    peak_tflops = num_cus * 4096.0 * clock_ghz / 1e3
    eff_pct = 100.0 * tflops / peak_tflops
    return tflops, eff_pct, peak_tflops
