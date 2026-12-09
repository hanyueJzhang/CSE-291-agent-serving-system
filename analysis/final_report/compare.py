"""Which runs the final report compares, and the paired statistics over them.

A policy run is only ever compared with a baseline run of the *same workload
instance*: same trace window (workload_family), same load and same seed, so
both runs see identical tasks, prompts, arrival times, tool waits and output
lengths. For each pair we take the relative change of a metric and report
mean ± sample std over the pairs (seeds), exactly like analysis.paired.

Where possible the baseline comes from the same sweep, run back to back with
the policy. Some policies were run in later sweeps; those are paired with the
baseline of the reference sweep by seed (`same_sweep=False` below), and the
report says so. `noise_floor()` measures how much the baseline itself moves
between sweeps, which bounds the error that cross-sweep pairing can add.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from analysis.slot_trace import percentile

from .runs import Run, runs

MAIN = "w1_fifo_c6_p5_cram4g"  # hand-tuned main line: FIFO c = 6, 5 slots + 4 GiB host cache

# Reference baselines (main line) per load on W1.
MAIN_L95 = f"phase2_lease_dec/{MAIN}_l95_s4?"
MAIN_L115 = f"phase2_lease_dec_stress/{MAIN}_l115_s4?"
MAIN_REF = {95: MAIN_L95, 115: MAIN_L115}

# Back-to-back check (phase2_baseline_check): per seed, FIFO c5, the main line
# (FIFO c6) and the best configuration ran one after another, at both loads.
BASECHECK = "phase2_baseline_check"
BEST = "w1_lease_kvu8_dec6_b128"
C5_P5 = "w1_fifo_c5_p5_cram4g"


def _bc(name: str, load: int) -> str:
    return f"{BASECHECK}/{name}_l{load}_s4?"


@dataclass(frozen=True)
class Arm:
    key: str            # short id used in tables/figures
    label: str          # human-readable label
    pattern: str        # glob under results/
    base: str           # baseline glob under results/
    same_sweep: bool    # policy and baseline ran in the same sweep


# Main storyline at 0.95X and 1.15X on W1 (seeds 42-44), all vs the main line.
STORY = {
    95: [
        Arm("fifo_c5", "FIFO c5 (Phase 1 baseline)", "phase2_lease/w1_fifo_c5_l95_s4?", f"phase2_lease/{MAIN}_l95_s4?", True),
        Arm("main", "Main line (FIFO c6, 5 slots + 4 GiB)", MAIN_L95, MAIN_L95, True),
        Arm("adaptive", "Adaptive admission", "phase2_adaptive/w1_adapt_p5_cram4g_l95_s4?", f"phase2_p5_cram/{MAIN}_l95_s4?", False),
        Arm("lease6", "Lease, shared pool, 6 leases", "phase2_lease_dec/w1_lease_kvu8_c6_l95_s4?", MAIN_L95, True),
        Arm("dec6", "Lease + decode limit 6 (dec6)", "phase2_lease_dec/w1_lease_kvu8_dec6_l95_s4?", MAIN_L95, True),
        # The headline arm: paired with the main line run back to back with it.
        Arm("best", "dec6 + chunked prefill (-b 128)", _bc(BEST, 95), _bc(MAIN, 95), True),
    ],
    115: [
        Arm("fifo_c5", "FIFO c5 (Phase 1 baseline)", "phase2_stress/w1_fifo_c5_l115_s4?", MAIN_L115, False),
        Arm("main", "Main line (FIFO c6, 5 slots + 4 GiB)", MAIN_L115, MAIN_L115, True),
        Arm("adaptive", "Adaptive admission", "phase2_adaptive/w1_adapt_p5_cram4g_l115_s4?", f"phase2_adaptive/{MAIN}_l115_s4?", True),
        Arm("lease6", "Lease, shared pool, 6 leases", "phase2_lease_dec_stress/w1_lease_kvu8_c6_l115_s4?", MAIN_L115, True),
        Arm("dec6", "Lease + decode limit 6 (dec6)", "phase2_lease_dec_stress/w1_lease_kvu8_dec6_l115_s4?", MAIN_L115, True),
        Arm("best", "dec6 + chunked prefill (-b 128)", _bc(BEST, 115), _bc(MAIN, 115), True),
    ],
}

# Chunked-prefill ablation: the same server flag on the main line.
CHUNK_MAIN = {
    95: Arm("main_b128", "Main line + -b 128", f"phase2_main_chunk/{MAIN}_b128_l95_s4?", MAIN_L95, False),
    115: Arm("main_b128", "Main line + -b 128", f"phase2_main_chunk/{MAIN}_b128_l115_s4?", MAIN_L115, False),
}

# Chunk size, vs dec6 in the same sweep.
CHUNK_SIZES = {
    load: [Arm(f"b{b}", f"dec6 + -b {b}", f"phase2_srv_quick/w1_lease_kvu8_dec6_b{b}_l{load}_s4?",
               f"phase2_srv_quick/w1_lease_kvu8_dec6_l{load}_s4?", True) for b in (512, 256, 128)]
    for load in (95, 115)
}

# Generalization of the best configuration (all back to back with the main line).
GENERAL = [
    Arm("w1_l75", "W1 0.75X", "phase2_best_l75/w1_lease_kvu8_dec6_b128_l75_s4?", f"phase2_best_l75/{MAIN}_l75_s4?", True),
    Arm("w1_l95", "W1 0.95X", STORY[95][-1].pattern, STORY[95][-1].base, STORY[95][-1].same_sweep),
    Arm("w1_l115", "W1 1.15X", STORY[115][-1].pattern, STORY[115][-1].base, STORY[115][-1].same_sweep),
    Arm("w2", "W2", "phase2_best_w23/w2_lease_kvu8_dec6_b128_l95_s4?", "phase2_best_w23/w2_fifo_c6_p5_cram4g_l95_s4?", True),
    Arm("w3", "W3", "phase2_best_w23/w3_lease_kvu8_dec6_b128_l95_s4?", "phase2_best_w23/w3_fifo_c6_p5_cram4g_l95_s4?", True),
]
W3_DEC6 = Arm("w3_dec6", "W3, dec6 without chunking", "phase2_w3_dec6/w3_lease_kvu8_dec6_l95_s4?",
              "phase2_best_w23/w3_fifo_c6_p5_cram4g_l95_s4?", False)

# Longer tool waits (4x), seed 42 only.
TOOL4X = [
    Arm("hold2", "dec6 + -b 128, hold 2 s", "phase2_tool4x_quick/w1tool4x_lease_kvu8_dec6_b128_hold2_l95_s42",
        "phase2_tool4x_quick/w1tool4x_fifo_c6_p5_cram4g_l95_s42", True),
    Arm("hold6", "dec6 + -b 128, hold 6 s", "phase2_tool4x_quick/w1tool4x_lease_kvu8_dec6_b128_hold6_l95_s42",
        "phase2_tool4x_quick/w1tool4x_fifo_c6_p5_cram4g_l95_s42", True),
]

# Variants that did not beat the main line (W1 0.95X unless noted).
NEGATIVE = [
    Arm("fifo_kvu8_cram", "Shared pool + 4 GiB host cache", "phase2_kvu_cram/w1_fifo_c6_kvu8_cram4g_l95_s4?", f"phase2_p5_cram/{MAIN}_l95_s4?", False),
    Arm("cf15", "FIFO c6 + continuation-first", "phase2_p5_grid/w1_p5_cram4g_c6_cfage15_l95_s4?", f"phase2_p5_cram/{MAIN}_l95_s4?", False),
    Arm("adaptive_cf", "Adaptive + continuation-first", "phase2_adaptive_cf/w1_adapt_cf15_p5_cram4g_l95_s4?", f"phase2_p5_cram/{MAIN}_l95_s4?", False),
    Arm("adaptive_trim", "Adaptive + startup trim (start c5)", "phase2_adaptive_trim/w1_adapt_trim_p5_cram4g_start5_l95_s4?", f"phase2_p5_cram/{MAIN}_l95_s4?", False),
    Arm("lease_p5", "Lease on 5 plain slots", "phase2_lease_kvu/w1_lease_p5_l95_s4?", f"phase2_lease_kvu/{MAIN}_l95_s4?", True),
    Arm("lease8", "Lease, shared pool, 8 leases", "phase2_lease_kvu/w1_lease_kvu8_c8_l95_s4?", f"phase2_lease_kvu/{MAIN}_l95_s4?", True),
    Arm("soft6", "Lease soft limit 6", "phase2_lease_soft/w1_lease_kvu8_soft6_l95_s4?", f"phase2_lease_soft/{MAIN}_l95_s4?", True),
    Arm("lease8_115", "Lease, 8 leases, 1.15X", "phase2_lease_stress/w1_lease_kvu8_c8_l115_s4?", f"phase2_lease_stress/{MAIN}_l115_s4?", True),
    Arm("soft6_115", "Lease soft limit 6, 1.15X", "phase2_lease_stress/w1_lease_kvu8_soft6_l115_s4?", f"phase2_lease_stress/{MAIN}_l115_s4?", True),
    Arm("q8", "dec6 + q8_0 KV (seed 42)", "phase2_srv_quick/w1_lease_kvu8_dec6_q8_l95_s42", "phase2_srv_quick/w1_lease_kvu8_dec6_l95_s42", True),
]

# Fixed-configuration FIFO baselines explored before picking the main line
# (W1 0.95X, seeds 42-44), all vs the main line of phase2_p5_cram.
_P5 = f"phase2_p5_cram/{MAIN}_l95_s4?"
BASELINES = [
    Arm("b_c5", "4 slots, c5, no cache (Phase 1 best)", "phase2_lease/w1_fifo_c5_l95_s4?", f"phase2_lease/{MAIN}_l95_s4?", True),
    Arm("b_c5_4g", "4 slots, c5, 4 GiB host cache", "cache_budget/w1_fifo_c5_l95_cram4g*", _P5, False),
    Arm("b_c5_8g", "4 slots, c5, 8 GiB host cache", "cache_budget/w1_fifo_c5_l95_cram8g*", _P5, False),
    Arm("b_p5_c6", "5 slots, c6, no cache", "phase2_p5_grid/w1_fifo_c6_p5_l95_s4?", _P5, False),
    # Run back to back with the main line (phase2_baseline_check); the earlier
    # cross-sweep pairing of this configuration is BASELINE_C5_EARLY below.
    Arm("b_p5_c5_4g_b2b", "5 slots, c5, 4 GiB host cache$^\\ddagger$", _bc(C5_P5, 95), _bc(MAIN, 95), True),
    Arm("b_kvu_c4", "8-slot shared pool, c4", "phase2_kvu_cap4_age5/w1_fifo_c4_kvu8_l95_s4?", _P5, False),
    Arm("b_kvu_c5", "8-slot shared pool, c5", "phase2_kvu_capped/w1_fifo_c5_kvu8_l95_s4?", _P5, False),
    Arm("b_kvu_c6", "8-slot shared pool, c6", "phase2_kvu_capped/w1_fifo_c6_kvu8_l95_s4?", _P5, False),
]
BASELINE_C5_EARLY = Arm("b_p5_c5_4g", "5 slots, c5, 4 GiB host cache (separate sweep)",
                        "phase2_p5_grid/w1_fifo_c5_p5_cram4g_l95_s4?", _P5, False)

# Baseline check: which fixed configuration is the right baseline, and how much
# cross-sweep pairing moved the headline. Per load: key -> arm.
BASECHECK_ARMS = {
    load: [
        Arm("c5_vs_c6", "FIFO c5 vs FIFO c6 (same sweep)", _bc(C5_P5, load), _bc(MAIN, load), True),
        Arm("best_vs_c6", "Best vs FIFO c6 (same sweep)", _bc(BEST, load), _bc(MAIN, load), True),
        Arm("best_vs_c5", "Best vs FIFO c5 (same sweep)", _bc(BEST, load), _bc(C5_P5, load), True),
        Arm("best_xs", "Best (earlier sweep) vs FIFO c6 (reference sweep)",
            f"phase2_srv_quick/{BEST}_l{load}_s4?", MAIN_REF[load], False),
        Arm("c6_rerun", "FIFO c6 rerun vs FIFO c6 (reference sweep)", _bc(MAIN, load), MAIN_REF[load], False),
        Arm("best_rerun", "Best rerun vs best (earlier sweep)", _bc(BEST, load), f"phase2_srv_quick/{BEST}_l{load}_s4?", False),
    ]
    for load in (95, 115)
}

METRICS = ["task_p50_s", "task_p95_s", "first_ttft_p95_s", "first_queue_mean_s", "followup_queue_mean_s",
           "followup_cached_pct", "avoidable_reprefill_s", "throughput_tasks_s", "tasks_not_ok"]


def pairs(arm: Arm) -> list[tuple[Run, Run]]:
    pol = runs(arm.pattern)
    base = {r.key(): r for r in runs(arm.base)}
    out = [(p, base[p.key()]) for p in pol if p.key() in base]
    if not out:
        raise ValueError(f"no pairs for {arm.key}: {arm.pattern} vs {arm.base}")
    return sorted(out, key=lambda pr: pr[0].seed)


def first_ttft_swaps(arm: Arm) -> list[dict[str, float]]:
    """Recompute policy P95 after substituting matched baseline prefill or wait."""
    result = []
    for policy, baseline in pairs(arm):
        if policy.first_step_timing.keys() != baseline.first_step_timing.keys():
            raise ValueError(f"first-step timings must cover the same tasks: {policy.name} vs {baseline.name}")
        prefill_swapped, wait_swapped = [], []
        for task_id, (ttft, prefill, wait) in policy.first_step_timing.items():
            _, baseline_prefill, baseline_wait = baseline.first_step_timing[task_id]
            prefill_swapped.append(ttft - prefill + baseline_prefill)
            wait_swapped.append(ttft - wait + baseline_wait)
        result.append({
            "seed": policy.seed,
            "baseline_s": baseline.metrics["first_ttft_p95_s"],
            "policy_s": policy.metrics["first_ttft_p95_s"],
            "with_baseline_prefill_s": percentile(prefill_swapped, 95),
            "with_baseline_wait_s": percentile(wait_swapped, 95),
        })
    return result


def _rel(v: float, b: float) -> float | None:
    if b in (0, None) or v is None or b != b or v != v:
        return None
    return 100 * (v - b) / b


def summarize(arm: Arm) -> dict[str, Any]:
    prs = pairs(arm)
    out: dict[str, Any] = {"key": arm.key, "label": arm.label, "n": len(prs), "same_sweep": arm.same_sweep,
                           "runs": [p.name for p, _ in prs], "baseline_runs": [b.name for _, b in prs],
                           "seeds": [p.seed for p, _ in prs], "metrics": {}}
    for m in METRICS:
        rel = [_rel(p.metrics[m], b.metrics[m]) for p, b in prs]
        rel_ok = [x for x in rel if x is not None]
        out["metrics"][m] = {
            "rel": rel,
            "mean_rel": statistics.mean(rel_ok) if rel_ok else None,
            "std_rel": statistics.stdev(rel_ok) if len(rel_ok) > 1 else None,
            "value": statistics.mean(p.metrics[m] for p, _ in prs),
            "base_value": statistics.mean(b.metrics[m] for _, b in prs),
        }
    # Integrity: same tasks offered, outputs not shortened.
    out["check"] = {
        "tasks_offered_equal": all(p.extra["tasks"] == b.extra["tasks"] for p, b in prs),
        "output_tokens_equal": all(p.task_output_tokens == b.task_output_tokens for p, b in prs
                                   if p.extra["tasks_ok"] == p.extra["tasks"] and b.extra["tasks_ok"] == b.extra["tasks"]),
        "tasks_not_ok": [p.metrics["tasks_not_ok"] for p, _ in prs],
    }
    for k in ("peak_gpu_mem_mb", "peak_server_rss_mb", "mean_kv_tokens", "peak_kv_tokens", "dispatch_p50_ms",
              "decode_ms_per_token_p50", "mean_gpu_util_pct", "tasks", "tasks_ok", "prefill_s_total",
              "prefill_tokens_per_s", "first_step_cached_pct", "inflight_peak", "inflight_above6_pct"):
        out[k] = statistics.mean(p.extra[k] for p, _ in prs)
        out["base_" + k] = statistics.mean(b.extra[k] for _, b in prs)
    out["kv_capacity_tokens"] = prs[0][0].extra["kv_capacity_tokens"]
    out["inflight_above6_pct_range"] = [min(p.extra["inflight_above6_pct"] for p, _ in prs),
                                        max(p.extra["inflight_above6_pct"] for p, _ in prs)]
    out["inflight_peak_max"] = max(p.extra["inflight_peak"] for p, _ in prs)
    out["scheduler_summary"] = [p.config.get("scheduler_summary") for p, _ in prs]
    return out


def noise_floor() -> dict[str, Any]:
    """Main line at W1 0.95X was rerun in six sweeps; how much does it move per seed?"""
    sweeps = ["phase2_p5_cram", "phase2_lease", "phase2_lease_kvu", "phase2_lease_soft", "phase2_lease_dec",
              "phase2_baseline_check"]
    out: dict[str, Any] = {"sweeps": sweeps, "per_seed": {}}
    spread = {m: [] for m in ("task_p50_s", "task_p95_s", "first_ttft_p95_s")}
    for seed in (42, 43, 44):
        rs = [runs(f"{s}/{MAIN}_l95_s{seed}")[0] for s in sweeps]
        row = {}
        for m in spread:
            vals = [r.metrics[m] for r in rs]
            ref = statistics.mean(vals)
            dev = max(abs(v - ref) / ref * 100 for v in vals)
            row[m] = {"values": vals, "max_dev_from_mean_pct": dev}
            spread[m].append(dev)
        out["per_seed"][seed] = row
    out["max_dev_pct"] = {m: max(v) for m, v in spread.items()}
    return out
