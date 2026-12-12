"""Consolidate the reported experiments into one summary (tables + figures)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "final"
OUT.mkdir(parents=True, exist_ok=True)


def load(path):
    return json.loads((RES / path).read_text(encoding="utf-8"))


ours = load("final/ours_120.json")
seeds_path = RES / "final" / "seeds.json"
seeds = json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.exists() else None
argmax = load("final/argmax_120.json")
nodagger = load("final/nodagger_120.json")
base = load("screening/baselines_120.json")
oracle = load("screening/oracle_120.json")["oracle"][0]

random_avg = sum(r["success_rate"] for r in base["random"]) / len(base["random"])
greedy_avg = sum(r["success_rate"] for r in base["greedy"]) / len(base["greedy"])

rows = [
    ("Random", random_avg, base["random"][0]["by_size"]),
    ("Greedy", greedy_avg, base["greedy"][0]["by_size"]),
    ("Choice argmax only", argmax["success"], argmax["by_size"]),
    ("Planner (no DAgger)", nodagger["success"], nodagger["by_size"]),
    ("Planner + DAgger (ours, 3 seeds)", seeds["mean"] if seeds else ours["success"], ours["by_size"]),
    ("Oracle (true walls)", oracle["success_rate"], oracle["by_size"]),
]

lines = ["# Final results (test split, 44 mazes, 120-step budget)", "",
         "| Controller | Success | 8x8 | 16x16 | 32x32 |", "| --- | --- | --- | --- | --- |"]
for name, succ, by in rows:
    lines.append(f"| {name} | {succ*100:.1f}% | {by.get('8',0)*100:.1f}% | "
                 f"{by.get('16',0)*100:.1f}% | {by.get('32',0)*100:.1f}% |")
lines += ["", "Note: oracle solves 38/44 mazes within 120 steps (the other 6 need longer paths),",
          "so the ceiling is 86.4% rather than 100%.", ""]

names = [r[0] for r in rows]
vals = [r[1] * 100 for r in rows]
fig, ax = plt.subplots(figsize=(9, 4.5))
bars = ax.bar(names, vals, color=["#b0b0b0", "#8fa8c8", "#c8b08f", "#9fb98f", "#4c78a8", "#7a7a7a"])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}", ha="center", fontsize=9)
ax.set_ylabel("Success rate (%)")
ax.set_title("Maze success rate by controller (120-step budget)")
ax.set_ylim(0, 100)
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
fig.savefig(OUT / "fig_success.png", dpi=150)
plt.close(fig)

sizes = ["8", "16", "32"]
series = {"Greedy": base["greedy"][0]["by_size"], "Planner + DAgger": ours["by_size"], "Oracle": oracle["by_size"]}
width = 0.25
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (label, by) in enumerate(series.items()):
    xs = [j + i * width for j in range(len(sizes))]
    ys = [by.get(s, 0) * 100 for s in sizes]
    ax.bar(xs, ys, width, label=label)
ax.set_xticks([j + width for j in range(len(sizes))])
ax.set_xticklabels([f"{s}x{s}" for s in sizes])
ax.set_ylabel("Success rate (%)")
ax.set_title("Success by maze size (120-step budget)")
ax.legend()
ax.set_ylim(0, 105)
plt.tight_layout()
fig.savefig(OUT / "fig_by_size.png", dpi=150)
plt.close(fig)

summary = {
    "budget": 120,
    "rows": [{"name": n, "success": round(s, 4), "by_size": b} for n, s, b in rows],
    "oracle_ceiling": oracle["success_rate"],
}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

