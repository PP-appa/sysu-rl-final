"""Rebuild audit charts directly from machine-readable result tables."""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from decision.stats4 import R

blue = "#1B5683"
green = "#08796A"
orange = "#BA5223"
ink = "#152C3B"
slate = "#617483"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titleweight": "bold",
        "axes.labelcolor": ink,
        "text.color": ink,
        "ytick.color": ink,
        "xtick.color": slate,
        "axes.grid": True,
        "grid.color": "#E3E9EA",
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def finish(fig, name, note):
    fig.text(0.045, 0.023, note, color=slate, fontsize=9)
    fig.tight_layout(rect=(0.025, 0.06, 0.98, 0.965), w_pad=2.8, h_pad=3.0)
    fig.savefig(R / (name + ".png"), dpi=170, facecolor="white")
    plt.close(fig)


def main():
    df = pd.read_csv(R / "summary.csv")
    test = df[(df.split == "test") & (df.budget == 120)].set_index("method")
    training = pd.read_csv(R / "training.csv")
    pairs = pd.read_csv(R / "paired.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.2))
    for name, label, color in [
        ("base", "PPO", blue),
        ("no_memory", "PPO, memory frozen", orange),
        ("path_ppo", "Trajectory BC + PPO", green),
    ]:
        s = (
            training[(training.encoder == "features") & (training.method == name)]
            .groupby("update")
            .dev_success
        )
        m = s.mean() * 100
        d = s.std() * 100
        a.plot(m.index, m.values, color=color, lw=2, label=label)
        a.fill_between(m.index, (m - d).values, (m + d).values, color=color, alpha=0.10)
    a.set(xlim=(0, 30), ylim=(0, 100), xlabel="PPO updates", ylabel="Success (%)")
    a.set_title("A    Development learning curves", loc="left", pad=16)
    a.legend(frameon=False, loc="upper left")
    names = [
        "bc",
        "base",
        "path_bc",
        "path_ppo",
        "local_bc",
        "local_base",
        "map",
        "bc_plan",
        "full",
        "oracle",
    ]
    labels = [
        "Single-state BC",
        "BC + PPO",
        "Trajectory BC",
        "Trajectory BC + PPO",
        "Cell readout BC",
        "Cell readout BC + PPO",
        "Map only",
        "BC + map",
        "PPO + map",
        "Oracle ceiling",
    ]
    for i, name in enumerate(names):
        v = 100 * test.loc[name, "success"]
        b.barh(
            i,
            v,
            color=(
                green
                if "plan" in name or name in ("full", "map")
                else blue if name in ("base", "local_base", "path_ppo") else "#A9BBC6"
            ),
            height=0.62,
        )
        b.text(v + 1, i, f"{v:.1f}", va="center", fontsize=9)
    b.set(
        yticks=range(len(names)),
        yticklabels=labels,
        xlim=(0, 100),
        xlabel="Success (%)",
    )
    b.invert_yaxis()
    b.grid(axis="y", visible=False)
    b.set_title("B    Test success by controller", loc="left", pad=16)
    finish(
        fig,
        "policy",
        "1   /   NanoJev Maze   •   120 steps   •   dev 48, test 44   •   five training seeds; shading = one sample SD   •   deterministic rules run once.",
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4))
    subset = ["E01", "E02", "E03", "E06", "E23", "E29", "E32", "E41", "E42", "E45"]
    labels = [
        "PPO after BC",
        "PPO after trajectory BC",
        "Trainable memory",
        "PPO clipping",
        "PPO, cell readout",
        "Map after feedback",
        "PPO with map",
        "Router vs never",
        "Router vs always",
        "Router vs random",
    ]
    pp = pairs[pairs.split == "test"].set_index("experiment")
    for i, ex in enumerate(subset):
        r = pp.loc[ex]
        color = green if r.low > 0 else orange if r.high < 0 else slate
        a.plot([100 * r.low, 100 * r.high], [i, i], color=color, lw=2.5)
        a.scatter(100 * r.success, i, color=color, s=36, zorder=3)
    a.axvline(0, color=ink, lw=0.8)
    a.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        xlabel="Change in success (percentage points)",
    )
    a.invert_yaxis()
    a.set_title("A    Paired effects on test mazes", loc="left", pad=14)
    for name, label, shift in [
        ("never", "Never", (4, 6)),
        ("always", "Always", (-44, 7)),
        ("cost1", "0.001", (4, -13)),
        ("cost2", "0.002", (-20, 12)),
        ("router", "0.004", (-24, 10)),
        ("random_cost2", "Random / 0.002", (3, -16)),
        ("random_rate", "Random / 0.004", (3, -14)),
    ]:
        r = test.loc[name]
        color = (
            orange
            if name.startswith("random")
            else green if name in ("always", "never") else blue
        )
        b.scatter(r.plans, r.success * 100, s=55, color=color)
        b.annotate(
            label,
            (r.plans, r.success * 100),
            xytext=shift,
            textcoords="offset points",
            fontsize=9,
            color=color,
        )
    b.set(
        xlim=(-2, 47),
        ylim=(77, 87),
        xlabel="Mean planner calls per episode",
        ylabel="Success (%)",
    )
    b.set_title("B    Planning cost and task success", loc="left", pad=14)
    finish(
        fig,
        "effects",
        "2   /   Test, 120 steps   •   95% paired bootstrap intervals over mazes   •   cost is charged per BFS call   •   random rates fixed on dev.",
    )
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for a, split, title in zip(
        ax, ["test", "ood"], ["A    Test / 44 mazes", "B    OOD / 16 mazes"]
    ):
        d = df[df.split == split]
        for name, label, color, style in [
            ("oracle", "Oracle", slate, "--"),
            ("full", "PPO + map", green, "-"),
            ("base", "PPO", blue, "-"),
            ("bc", "BC", orange, "-"),
        ]:
            rows = d[d.method == name].sort_values("budget")
            a.plot(
                rows.budget,
                100 * rows.success,
                marker="o",
                label=label,
                color=color,
                ls=style,
                lw=2,
            )
        a.set(
            xticks=[80, 120, 240],
            xlabel="Step budget",
            ylim=(0, 104),
            ylabel="Success (%)",
        )
        a.set_title(title, loc="left", pad=16)
    ax[1].legend(frameon=False, ncol=2, loc="upper left")
    finish(
        fig,
        "budgets",
        "3   /   Same policy checkpoints at all budgets   •   OOD mazes are 50 × 50   •   the oracle has full-map access.",
    )


if __name__ == "__main__":
    main()
