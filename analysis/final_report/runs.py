"""Per-run metrics for the final report, computed from the raw CSVs of one run folder.

Everything here is derived from `requests.csv`, `tasks.csv`, `memory.csv` and
`run_config.json` (see results/SCHEMA.md). The headline metrics reuse
`analysis.paired.run_metrics` unchanged, so the numbers match the
`python -m analysis.paired` tables quoted in earlier write-ups; this module
only adds the extra quantities the final report needs (memory, time
breakdown, per-task data for CDFs and fairness, output-token checks,
scheduler decision latency).
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from analysis.paired import run_metrics

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(v: str | None) -> float | None:
    return float(v) if v not in (None, "") else None


@dataclass
class Run:
    path: Path
    config: dict[str, Any]
    metrics: dict[str, float]
    extra: dict[str, Any] = field(default_factory=dict)
    task_latency: dict[str, float] = field(default_factory=dict)       # ok tasks: id -> latency s
    task_output_tokens: dict[str, int] = field(default_factory=dict)   # all tasks: id -> sum of output tokens (ok requests)
    task_step0_prompt: dict[str, int] = field(default_factory=dict)    # id -> step-0 prompt tokens
    task_total_output: dict[str, int] = field(default_factory=dict)    # alias kept for clarity in fairness plots
    first_step_timing: dict[str, tuple[float, float, float]] = field(default_factory=dict)  # TTFT, prefill, wait (s)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def dims(self) -> dict[str, Any]:
        return self.config.get("dimensions") or {}

    @property
    def seed(self) -> int:
        return int(self.dims.get("seed", 42))

    @property
    def family(self) -> str:
        return str(self.dims.get("workload_family"))

    @property
    def load(self) -> int:
        return int(self.dims.get("load_pct_x"))

    def key(self) -> tuple[str, int, int]:
        """Workload instance: same family, load and seed means the same task set."""
        return (self.family, self.load, self.seed)


@lru_cache(maxsize=None)
def load(path: str | Path) -> Run:
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    config = json.loads((p / "run_config.json").read_text(encoding="utf-8"))
    tasks = _read(p / "tasks.csv")
    reqs = _read(p / "requests.csv")
    mem = _read(p / "memory.csv")
    run = Run(p, config, run_metrics(p))

    ok_tasks = {t["task_id"]: t for t in tasks if t["status"] == "ok"}
    run.task_latency = {tid: _f(t["t_finish"]) - _f(t["t_arrive"]) for tid, t in ok_tasks.items()}

    by_task: dict[str, list[dict[str, str]]] = {}
    for r in reqs:
        if r["status"] == "ok":
            by_task.setdefault(r["task_id"], []).append(r)
    for steps in by_task.values():
        steps.sort(key=lambda r: int(r["step_idx"]))
    for tid, steps in by_task.items():
        run.task_output_tokens[tid] = sum(int(r["output_tokens"] or 0) for r in steps)
        run.task_step0_prompt[tid] = int(steps[0]["prompt_tokens"] or 0)
    run.task_total_output = run.task_output_tokens

    # Per-task time breakdown (means over ok tasks). Waiting uses the same
    # definition as analysis.paired: ready until the request holds a slot,
    # including any wait inside llama-server.
    def wait(r: dict[str, str]) -> float:
        start = _f(r["t_dispatch"])
        first, prefill = _f(r.get("t_first_token")), _f(r.get("prefill_ms")) or 0.0
        if first is not None:
            start = max(start, first - prefill / 1000)
        return start - _f(r["t_arrive"])

    rows = []
    for tid, t in ok_tasks.items():
        steps = by_task.get(tid, [])
        if not steps:
            continue
        first_step = steps[0]
        first_wait = wait(first_step)
        first_token = _f(first_step.get("t_first_token"))
        if first_token is not None:
            first_prefill = (_f(first_step.get("prefill_ms")) or 0.0) / 1000
            run.first_step_timing[tid] = (first_token - _f(t["t_arrive"]), first_prefill, first_wait)
        fu_wait = sum(wait(r) for r in steps[1:])
        prefill = sum((_f(r["prefill_ms"]) or 0) for r in steps) / 1000
        decode = sum((_f(r["decode_ms"]) or 0) for r in steps) / 1000
        tool = _f(t["total_tool_s"]) or 0.0
        lat = run.task_latency[tid]
        rows.append((first_wait, fu_wait, prefill, decode, tool, lat - first_wait - fu_wait - prefill - decode - tool))
    n = len(rows) or 1
    names = ["first_wait_s", "followup_wait_s", "prefill_s", "decode_s", "tool_s", "other_s"]
    run.extra["breakdown"] = {k: sum(r[i] for r in rows) / n for i, k in enumerate(names)}

    gpu = [_f(m["gpu_mem_used_mb"]) for m in mem if m.get("gpu_mem_used_mb")]
    rss = [_f(m["server_rss_mb"]) for m in mem if m.get("server_rss_mb")]
    kv = [_f(m["slot_tokens_total"]) for m in mem if m.get("slot_tokens_total")]
    util = [_f(m["gpu_util_pct"]) for m in mem if m.get("gpu_util_pct")]
    server = config.get("server") or {}
    # KV pool size: llama-server's -c (with --kv-unified the slots share it;
    # otherwise it is split evenly, so slots x per-slot context is the same).
    cmd = server.get("cmdline") or []
    kv_cap = int(cmd[cmd.index("-c") + 1]) if "-c" in cmd else \
        (server.get("total_slots") or 0) * (server.get("n_ctx_per_slot") or 0)
    ok_reqs = [r for steps in by_task.values() for r in steps]
    decode_ms_tok = [(_f(r["decode_ms"]) or 0) / int(r["output_tokens"]) for r in ok_reqs if int(r["output_tokens"] or 0) > 0]
    # Scheduler decision latency: ready -> sent, for requests that did not
    # wait for capacity (the scheduler's own per-request cost).
    dispatch = sorted(_f(r["t_dispatch"]) - _f(r["t_arrive"]) for r in ok_reqs)
    s0 = [r for r in ok_reqs if r["step_idx"] == "0"]
    prefill_s_total = sum((_f(r["prefill_ms"]) or 0) for r in ok_reqs) / 1000
    uncached = sum(int(r["prompt_tokens"] or 0) - int(r["cached_tokens"] or 0) for r in ok_reqs)
    # Requests in flight at once (sent until finished, prefill included): how
    # far returning follow-ups take the lease past its new-task decode limit.
    ev = sorted([(_f(r["t_dispatch"]), 1) for r in ok_reqs] + [(_f(r["t_finish"]), -1) for r in ok_reqs])
    cur = peak = 0
    above6 = span = 0.0
    last = None
    for t, d in ev:
        if last is not None:
            span += t - last
            above6 += (t - last) if cur > 6 else 0.0
        cur += d
        peak = max(peak, cur)
        last = t
    run.extra.update({
        "inflight_peak": peak,
        "inflight_above6_pct": 100 * above6 / span if span else float("nan"),
        "prefill_s_total": prefill_s_total,
        "prefill_tokens_per_s": uncached / prefill_s_total if prefill_s_total else float("nan"),
        "first_step_cached_pct": 100 * sum(int(r["cached_tokens"] or 0) for r in s0) / max(sum(int(r["prompt_tokens"] or 0) for r in s0), 1),
        "tasks": len(tasks),
        "tasks_ok": len(ok_tasks),
        "requests_ok": len(ok_reqs),
        "output_tokens_total": sum(int(r["output_tokens"] or 0) for r in ok_reqs),
        "peak_gpu_mem_mb": max(gpu) if gpu else float("nan"),
        "peak_server_rss_mb": max(rss) if rss else float("nan"),
        "mean_kv_tokens": statistics.mean(kv) if kv else float("nan"),
        "peak_kv_tokens": max(kv) if kv else float("nan"),
        "kv_capacity_tokens": kv_cap,
        "mean_gpu_util_pct": statistics.mean(util) if util else float("nan"),
        "decode_ms_per_token_p50": statistics.median(decode_ms_tok) if decode_ms_tok else float("nan"),
        "dispatch_p50_ms": 1000 * dispatch[len(dispatch) // 2] if dispatch else float("nan"),
        "kv_series": [(_f(m["t"]), _f(m["slot_tokens_total"])) for m in mem if m.get("slot_tokens_total")],
        "makespan_s": max(_f(t["t_finish"]) for t in tasks) - min(_f(t["t_arrive"]) for t in tasks),
    })
    return run


def runs(pattern: str) -> list[Run]:
    """All complete run folders matching a glob relative to results/."""
    out = []
    for p in sorted(RESULTS.glob(pattern)):
        if (p / "requests.csv").is_file() and ".incomplete-" not in p.name:
            out.append(load(p))
    return out
