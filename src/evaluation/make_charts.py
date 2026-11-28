"""
Charts for the README, drawn from the CSVs in reports/.

Usage:  python -m src.evaluation.make_charts
Writes: reports/retrieval_by_wording.png
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPORTS = "reports"
SYSTEM = "hybrid + reranker"

# reference palette (validated: CVD ΔE 26.6 protan; orange is < 3:1 on white, so every bar is labelled)
BLUE, ORANGE = "#257de0", "#f47230"
SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#e5e5e5"


def system_hit_at_3(filename: str) -> float:
    with open(os.path.join(REPORTS, filename), encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["stage"] == SYSTEM)
    return float(row["Hit@3"])


def rounded_bar(ax, x, width, height, color):
    """A bar with a 4px-style rounded top, flat on the baseline."""
    radius = min(0.035, height / 2) if height > 0 else 0
    ax.add_patch(FancyBboxPatch((x, 0), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                                linewidth=0, facecolor=color, mutation_aspect=1 / 1.6))
    ax.add_patch(plt.Rectangle((x, 0), width, min(height, radius), linewidth=0, facecolor=color))


def main():
    wordings = ["Filing's exact\nwording", "Metric reworded\n(\"revenue\")",
                "Period reworded\n(\"Q3 of fiscal 2026\")", "Both reworded"]
    before = [system_hit_at_3("retrieval_eval.csv"), system_hit_at_3("retrieval_eval_paraphrased_metric.csv"),
              system_hit_at_3("retrieval_eval_paraphrased_period.csv"), system_hit_at_3("retrieval_eval_paraphrased.csv")]
    # The rewriter leaves the first two sets untouched (verified: 0 questions changed), so their
    # retrieval is identical by construction; the other two were re-run with rewriting on.
    after = [before[0], before[1], system_hit_at_3("retrieval_eval_paraphrased_period_rewritten.csv"),
             system_hit_at_3("retrieval_eval_paraphrased_rewritten.csv")]

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    width, gap = 0.36, 0.02
    for i, (b, a) in enumerate(zip(before, after)):
        for x, value, color in [(i - width - gap / 2, b, BLUE), (i + gap / 2, a, ORANGE)]:
            rounded_bar(ax, x, width, value, color)
            ax.text(x + width / 2, value + 0.02, f"{value:.2f}", ha="center", va="bottom", fontsize=9, color=INK)

    ax.set_xlim(-0.6, len(wordings) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(range(len(wordings)))
    ax.set_xticklabels(wordings, fontsize=9, color=INK_2)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", colors=INK_2, labelsize=9, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_ylabel("Hit@3 (answer in the 3 chunks the LLM sees)", fontsize=9, color=INK_2)

    fig.suptitle("Fiscal-period rewriting recovers everyday-wording questions", x=0.06, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    ax.set_title("Same 87 SEC-verified questions, worded four ways · full system (hybrid + reranker)",
                 loc="left", fontsize=9, color=INK_2, pad=10)
    legend = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    ax.legend(legend, ["before period rewriting", "after period rewriting"], loc="upper right",
              frameon=False, fontsize=9, labelcolor=INK_2)

    fig.tight_layout()
    out = os.path.join(REPORTS, "retrieval_by_wording.png")
    fig.savefig(out, facecolor=SURFACE)
    print("wrote", out)


if __name__ == "__main__":
    main()
