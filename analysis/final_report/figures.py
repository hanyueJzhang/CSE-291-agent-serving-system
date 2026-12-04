"""Figures for the final report. Every value plotted is computed from results/ here."""

from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np

from analysis.prefill_stall import load_samples, stall_free_ms

from . import compare as C
from .runs import runs
from .style import COLORS, PARTS, SHORT, plt, save, setup

POLICIES = ["adaptive", "lease6", "dec6", "best"]
LOAD_NAME = {95: "W1 0.95X", 115: "W1 1.15X (overload)"}


def _arm(load: int, key: str) -> C.Arm:
    return next(a for a in C.STORY[load] if a.key == key)


def _hbar_with_seeds(ax, ys, means, rels, colors, xlabel):
    ax.barh(ys, means, height=0.62, color=colors, edgecolor="white", linewidth=0.8, zorder=2)
    for y, rel in zip(ys, rels):
        ax.scatter([r for r in rel if r is not None], [y] * len([r for r in rel if r is not None]),
                   s=9, color="#191919", zorder=3, linewidths=0)
    ax.axvline(0, color="#191919", linewidth=0.8, zorder=1)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)


def fig_diagnosis(out: Path) -> dict:
    """KV occupancy under the Phase 1 FIFO baseline, and decode speed vs batch size."""
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    base = runs("phase2_lease/w1_fifo_c5_l95_s4?")
    r = base[0]
    t, kv = zip(*r.extra["kv_series"])
    cap = r.extra["kv_capacity_tokens"]
    ax = axes[0]
    ax.fill_between(t, np.array(kv) / 1000, color="#257de0", alpha=0.25, linewidth=0)
    ax.plot(t, np.array(kv) / 1000, color="#257de0", linewidth=0.8)
    ax.axhline(cap / 1000, color="#191919", linestyle="--", linewidth=0.9)
    ax.text(5, cap / 1000 * 0.93, f"KV capacity ({cap:,} tokens, 4 slots)", va="top", fontsize=6.8)
    mean_occ = statistics.mean(x.extra["mean_kv_tokens"] / x.extra["kv_capacity_tokens"] for x in base)
    ax.axhline(r.extra["mean_kv_tokens"] / 1000, color="#f47230", linewidth=0.9)
    ax.text(t[-1] * 0.99, cap / 1000 * 0.62, f"mean {100 * r.extra['mean_kv_tokens'] / cap:.0f}% of capacity",
            ha="right", fontsize=6.8, color="#191919")
    ax.set_xlim(0, t[-1])
    ax.set_ylim(0, cap / 1000 * 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("KV in use (K tokens)")
    ax.set_title("(a) KV pool use, FIFO c5, seed 42")

    pool = []
    # Decode speed on the 8-slot shared pool (no chunking), pooled over the lease
    # runs at 0.95X; "stall-free" requests only (analysis.prefill_stall).
    srcs = ["phase2_lease_kvu/w1_lease_kvu8_c?_l95_s4?", "phase2_lease_dec/w1_lease_kvu8_*_l95_s4?"]
    for pat in srcs:
        for x in runs(pat):
            pool += load_samples(x.path)[0]
    ms = stall_free_ms(pool)
    ns = [n for n, (m, c) in ms.items() if c >= 10 and n >= 1]
    per_tok = [ms[n][0] for n in ns]
    agg = [1000 * n / ms[n][0] for n in ns]
    axes[1].plot(ns, per_tok, marker="o", markersize=4, color="#f47230")
    axes[1].set_xlabel("requests decoding together")
    axes[1].set_ylabel("ms per output token")
    axes[1].set_title("(b) Per-request decode speed")
    axes[1].set_ylim(0, max(per_tok) * 1.15)
    axes[2].plot(ns, agg, marker="o", markersize=4, color="#257de0")
    axes[2].set_xlabel("requests decoding together")
    axes[2].set_ylabel("output tokens/s (all requests)")
    axes[2].set_title("(c) Aggregate decode rate")
    axes[2].set_ylim(0, max(agg) * 1.15)
    for a in axes[1:]:
        a.set_xticks(ns)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "diagnosis")
    return {"mean_kv_occupancy_pct_fifo_c5_l95": 100 * mean_occ,
            "stall_free_ms_per_token": {n: ms[n][0] for n in ns},
            "stall_free_samples": {n: ms[n][1] for n in ns},
            "aggregate_tokens_per_s": dict(zip(ns, agg)),
            "diag_runs": srcs}


def fig_main(out: Path, summaries: dict) -> None:
    setup()
    metrics = [("task_p50_s", "task P50"), ("task_p95_s", "task P95"), ("first_ttft_p95_s", "new-task TTFT P95")]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(7.0, 3.6), sharey=True)
    for j, load in enumerate((95, 115)):
        for i, (m, mlabel) in enumerate(metrics):
            ax = axes[i, j]
            ss = [summaries[load][k] for k in POLICIES]
            ys = np.arange(len(POLICIES))[::-1]
            _hbar_with_seeds(ax, ys, [s["metrics"][m]["mean_rel"] for s in ss],
                             [s["metrics"][m]["rel"] for s in ss], [COLORS[k] for k in POLICIES],
                             f"{mlabel}: change vs main line (%)" if i == len(metrics) - 1 else None)
            ax.set_yticks(ys)
            ax.set_yticklabels([SHORT[k] for k in POLICIES])
            if i == 0:
                ax.set_title(LOAD_NAME[load])
            ax.text(0.99, 0.04, mlabel, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#444444")
    for i in range(len(metrics)):
        lo = min(min(a.get_xlim()[0] for a in axes[i]), -60)
        hi = max(max(a.get_xlim()[1] for a in axes[i]), 20)
        for a in axes[i]:
            a.set_xlim(lo, hi)
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    save(fig, out, "main_results")


def fig_cdf(out: Path) -> None:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    keys = ["main", "adaptive", "lease6", "dec6", "best"]
    for ax, load in zip(axes, (95, 115)):
        for k in keys:
            arm = _arm(load, k)
            lat = sorted(v for r in runs(arm.pattern) for v in r.task_latency.values())
            y = np.arange(1, len(lat) + 1) / len(lat)
            ax.plot(lat, y, color=COLORS[k], label=SHORT[k], linewidth=1.3,
                    linestyle="--" if k == "adaptive" else "-")
        ax.set_xscale("log")
        ticks = [5, 10, 20, 40, 80] if load == 115 else [5, 10, 20, 40]
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(x) for x in ticks])
        ax.minorticks_off()
        ax.set_xlabel("task latency (s, log scale, includes tool waits)")
        ax.set_ylabel("fraction of tasks")
        ax.set_title(LOAD_NAME[load])
        ax.axhline(0.95, color="#999999", linewidth=0.6, linestyle=":")
        ax.text(ax.get_xlim()[0] * 1.05, 0.955, "P95", fontsize=6.5, color="#666666", va="bottom")
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "latency_cdf")


def fig_breakdown(out: Path, summaries: dict) -> dict:
    setup()
    keys = ["main", "adaptive", "lease6", "dec6", "best"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), sharey=True)
    data = {}
    for ax, load in zip(axes, (95, 115)):
        ys = np.arange(len(keys))[::-1]
        data[load] = {}
        for y, k in zip(ys, keys):
            rs = runs(_arm(load, k).pattern)
            b = {p: statistics.mean(r.extra["breakdown"][p] for r in rs) for p, _, _ in PARTS}
            data[load][k] = b
            left = 0.0
            for p, lab, col in PARTS:
                w = max(b[p], 0.0)
                ax.barh(y, w, left=left, height=0.62, color=col, edgecolor="white", linewidth=0.8,
                        label=lab if (y == ys[0] and load == 95) else None)
                left += w
        ax.set_yticks(ys)
        ax.set_yticklabels([SHORT[k] for k in keys])
        ax.set_xlabel("mean time per task (s)")
        ax.set_title(LOAD_NAME[load])
        ax.grid(axis="y", visible=False)
    fig.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.55, 1.08), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "time_breakdown")
    return data


def fig_chunk(out: Path, summaries: dict, chunk_main: dict, chunk_sizes: dict) -> None:
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    # Effect of adding -b 128, each against the same scheduler without it.
    b128 = {load: next(x for x in chunk_sizes[load] if x["key"] == "b128") for load in (95, 115)}
    groups = [("main_b128", chunk_main), ("best", b128)]
    width = 0.36
    for j, load in enumerate((95, 115)):
        for i, (k, src) in enumerate(groups):
            s = src[load]
            m = s["metrics"]["task_p95_s"]
            x = i + (j - 0.5) * width
            ax.bar(x, m["mean_rel"], width=width * 0.92, color=COLORS[k], alpha=1.0 if load == 95 else 0.55,
                   edgecolor="white", linewidth=0.6)
            ax.scatter([x] * len(m["rel"]), m["rel"], s=8, color="#191919", zorder=3, linewidths=0)
            ext = max(m["rel"]) if m["mean_rel"] >= 0 else min(m["rel"])
            ax.text(x, ext + (3 if m["mean_rel"] >= 0 else -3), f"{m['mean_rel']:+.0f}%", ha="center",
                    va="bottom" if m["mean_rel"] >= 0 else "top", fontsize=6.5)
    ax.axhline(0, color="#191919", linewidth=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["FIFO main line\n(vs FIFO main line)", "Lease dec6\n(vs dec6, same sweep)"])
    ax.set_ylabel("task P95 change from -b 128 (%)")
    ax.set_title("(a) Same server flag, two schedulers")
    ax.set_ylim(-50, 50)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#777777", label="0.95X"), Patch(color="#777777", alpha=0.45, label="1.15X")],
              loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    sizes = ["b512", "b256", "b128"]
    for j, load in enumerate((95, 115)):
        for i, key in enumerate(sizes):
            s = next(x for x in chunk_sizes[load] if x["key"] == key)
            for k, (metric, col) in enumerate([("task_p95_s", "#257de0"), ("first_ttft_p95_s", "#f47230")]):
                m = s["metrics"][metric]
                x = i + (j - 0.5) * 0.4 + (k - 0.5) * 0.17
                ax.bar(x, m["mean_rel"], width=0.16, color=col, alpha=1.0 if load == 95 else 0.55,
                       edgecolor="white", linewidth=0.5,
                       label=("task P95" if metric == "task_p95_s" else "new-task TTFT P95") if (i == 0 and j == 0) else None)
                ax.scatter([x] * len(m["rel"]), m["rel"], s=6, color="#191919", zorder=3, linewidths=0)
    ax.axhline(0, color="#191919", linewidth=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["-b 512\n(seed 42)", "-b 256", "-b 128"])
    ax.set_ylabel("change vs dec6, default -b 2048 (%)")
    ax.set_title("(b) Chunk size, vs dec6 (dark 0.95X, light 1.15X)")
    ax.legend(loc="lower left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "chunked_prefill")


def fig_general(out: Path, general: list[dict]) -> None:
    setup()
    metrics = [("task_p50_s", "task P50"), ("task_p95_s", "task P95"), ("first_ttft_p95_s", "new-task TTFT P95")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95), sharey=True)
    xs = np.arange(len(general))
    for ax, (m, lab) in zip(axes, metrics):
        means = [g["metrics"][m]["mean_rel"] for g in general]
        cols = ["#257de0" if v <= 0 else "#ec4647" for v in means]
        ax.bar(xs, means, width=0.62, color=cols, edgecolor="white", linewidth=0.6)
        for x, g in zip(xs, general):
            rel = g["metrics"][m]["rel"]
            ax.scatter([x] * len(rel), rel, s=8, color="#191919", zorder=3, linewidths=0)
        ax.axhline(0, color="#191919", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([g["label"].replace("W1 ", "W1\n") for g in general])
        ax.set_title(lab)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("change vs main line (%)")
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "generalization")


def fig_adaptive(out: Path) -> dict:
    setup()
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    shares = {}
    for r, col in zip(runs("phase2_adaptive/w1_adapt_p5_cram4g_l95_s4?"), ["#6a4ce2", "#00b894", "#f2a600"]):
        tr = [e for e in r.config.get("scheduler_trace") or [] if e.get("event") == "eval"]
        t = [0.0] + [e["t"] for e in tr]
        lim = [tr[0]["prev_limit"]] + [e["limit"] for e in tr]
        ax.step(t, lim, where="post", color=col, linewidth=1.0, label=f"seed {r.seed}")
        evals = [e["limit"] for e in tr]
        shares[r.seed] = {L: evals.count(L) / len(evals) for L in sorted(set(evals))}
    ax.axhline(5, color="#191919", linestyle="--", linewidth=0.8)
    ax.text(10, 4.75, "server slots", fontsize=6.5, va="top")
    ax.set_ylim(3.5, 9.5)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("admission limit")
    ax.legend(loc="upper right", ncol=3)
    fig.tight_layout()
    save(fig, out, "adaptive_limit")
    return shares


def fairness(load: int) -> dict:
    """Per-task latency change of the best config vs the main line, by task size."""
    arm = _arm(load, "best")
    rows = []
    for p, b in C.pairs(arm):
        for tid, lat in p.task_latency.items():
            if tid in b.task_latency:
                rows.append((b.task_output_tokens[tid], b.task_step0_prompt[tid], lat, b.task_latency[tid]))
    out = {}
    for name, idx in (("output", 0), ("prompt", 1)):
        vals = sorted(r[idx] for r in rows)
        edges = [vals[int(len(vals) * q)] for q in (0.25, 0.5, 0.75)]
        groups = {g: [] for g in range(4)}
        for r in rows:
            g = sum(r[idx] >= e for e in edges)
            groups[g].append(r)
        out[name] = []
        for g, rs in groups.items():
            ch = sorted(100 * (r[2] - r[3]) / r[3] for r in rs)
            pol = sorted(r[2] for r in rs)
            base = sorted(r[3] for r in rs)
            out[name].append({
                "quartile": g + 1, "n": len(rs), "size_min": min(r[idx] for r in rs), "size_max": max(r[idx] for r in rs),
                "median_change_pct": statistics.median(ch), "q25": ch[len(ch) // 4], "q75": ch[3 * len(ch) // 4],
                "share_slower_pct": 100 * sum(c > 0 for c in ch) / len(ch),
                "p95_policy_s": pol[int(0.95 * (len(pol) - 1))], "p95_base_s": base[int(0.95 * (len(base) - 1))],
            })
    out["n_pairs"] = len(rows)
    return out


def fig_fairness(out: Path) -> dict:
    setup()
    res = {load: fairness(load) for load in (95, 115)}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), sharey=True)
    for ax, (name, xlabel) in zip(axes, [("output", "task size quartile by total output tokens"),
                                         ("prompt", "task size quartile by first-step prompt tokens")]):
        for j, (load, col) in enumerate([(95, "#257de0"), (115, "#f47230")]):
            g = res[load][name]
            x = np.arange(4) + (j - 0.5) * 0.36
            med = [q["median_change_pct"] for q in g]
            ax.bar(x, med, width=0.34, color=col, edgecolor="white", linewidth=0.6, label=LOAD_NAME[load])
            ax.errorbar(x, med, yerr=[[m - q["q25"] for m, q in zip(med, g)], [q["q75"] - m for m, q in zip(med, g)]],
                        fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2)
        ax.axhline(0, color="#191919", linewidth=0.8)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["Q1\n(smallest)", "Q2", "Q3", "Q4\n(largest)"])
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("per-task latency change (%)")
    axes[0].set_ylim(-80, 0)
    axes[1].legend(loc="lower right", ncol=2)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "fairness")
    return res
