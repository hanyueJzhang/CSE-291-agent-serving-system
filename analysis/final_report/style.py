"""Shared matplotlib style for the final-report figures (print, light background)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Fixed colour per configuration (never re-assigned by rank).
COLORS = {
    "fifo_c5": "#a6a6a6",
    "main": "#595959",
    "adaptive": "#6a4ce2",
    "lease6": "#f2a600",
    "dec6": "#f47230",
    "best": "#257de0",
    "main_b128": "#00b894",
}
SHORT = {
    "fifo_c5": "FIFO c5 (Phase 1)",
    "main": "Main line",
    "adaptive": "Adaptive admission",
    "lease6": "Lease-6",
    "dec6": "Lease dec6",
    "best": "dec6 + chunked prefill",
    "main_b128": "Main line + chunked prefill",
}
# Time-breakdown components (sequential-ish, distinguishable in grayscale).
PARTS = [
    ("first_wait_s", "first-step wait", "#9ecae9"),
    ("followup_wait_s", "follow-up wait", "#257de0"),
    ("prefill_s", "prefill", "#f47230"),
    ("decode_s", "decode", "#f2c75c"),
    ("tool_s", "tool", "#bdbdbd"),
    ("other_s", "other", "#e8e8e8"),
]

TEXT = "#191919"
GRID = "#e6e6e6"


def setup() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": TEXT,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.6,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def save(fig, out_dir, name: str) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None, metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(str(p))
    plt.close(fig)
    return paths
