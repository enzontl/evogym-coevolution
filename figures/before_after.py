"""Old vs new PPO recipe on the same evolution (UpStepper-v0): progress during evolution + 3-seed validation.

Usage (from the repo root):  python figures/before_after.py
"""
import argparse
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from chrono import BG, GOAL, bloom  # same neon look as the robot figures

GRID, INK, TEXT = "#141826", "#E6E8EB", "#9FB4FF"
OLD, NEW = "#7B61FF", "#0FA3BF"  # neon violet / cyan, validated on BG with the dataviz checker (all checks pass)
GOAL_VOX = 69  # UpStepper-v0 finish line, in voxels


def load(run: Path):
    cfg = json.loads((run / "evo_config.json").read_text())
    per_gen = pd.read_csv(run / "best_per_gen.csv")
    trained = pd.read_csv(run / "summary.csv").query("not reused").groupby("generation").size()
    steps_m = (trained * cfg["steps"]).cumsum().reindex(per_gen.generation).to_numpy() / 1e6
    reval = pd.read_csv(run / "reval" / "reval_summary.csv").set_index("group")
    champ = reval.loc[["evolved"]].sort_values("fitness_mean").iloc[-1]  # the validated champion
    bars = [reval.loc["gen0_random"], champ, reval.loc["hand_designed"]]
    return {"x": steps_m, "best": per_gen.best_det_return * 10, "mean": per_gen.mean_det_return * 10,
            "bars": [(b.det_return_mean * 10, b.det_return_std * 10) for b in bars]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, default=Path("runs/evo_upstepper_ppo_best_s31"))
    ap.add_argument("--new", type=Path, default=Path("runs/evo_upstepper_rnd_s31"))
    ap.add_argument("--out", type=Path, default=Path("figures/07_before_after_stairs.png"))
    ap.add_argument("--deck", action="store_true", help="slide version: smaller canvas (fonts read larger), no title block")
    args = ap.parse_args()
    old, new = load(args.old), load(args.new)

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "axes.edgecolor": GRID})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5) if args.deck else (16, 6.2), dpi=150, sharey=True,
                               gridspec_kw={"width_ratios": [1.7, 1], "wspace": 0.08})
    fig.patch.set_facecolor(BG)
    for ax in (a, b):
        ax.set_facecolor(BG)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=11)
        ax.axhline(GOAL_VOX, color=GOAL, lw=1.2, ls=(0, (4, 3)), alpha=0.7)
    a.text(0.3, GOAL_VOX + 1.5, f"top of the stairs ({GOAL_VOX} voxels)", color=GOAL, fontsize=10, alpha=0.9)

    # Left: best body found so far (one training each) and population mean, against PPO steps spent
    for d, c, name in ((old, OLD, "old recipe"), (new, NEW, "new recipe")):
        a.plot(d["x"], d["best"], color=c, lw=2.2, marker="o", ms=8, mec=BG, mew=2, drawstyle="steps-post",
               label=f"{name} · best body")  # the record only changes when a generation ends
        a.plot(d["x"], d["mean"], color=c, lw=1.4, ls=(0, (3, 2)), alpha=0.75, label=f"{name} · population mean")
        a.annotate(f"{d['best'].iloc[-1]:.0f}", (d["x"][-1], d["best"].iloc[-1]), xytext=(10, 0),
                   textcoords="offset points", va="center", color=INK, fontsize=12, weight="bold")
    a.set_xlabel("PPO training steps spent by the evolution (millions)", fontsize=11)
    a.set_ylabel("distance climbed (voxels)", fontsize=11)
    a.set_title("During evolution · best body found so far", loc="left", color=INK, fontsize=13, pad=10)
    a.legend(loc="upper left", bbox_to_anchor=(0, 0.78), frameon=False, fontsize=10, labelcolor=TEXT)
    a.set_ylim(0, GOAL_VOX + 16)
    a.set_xlim(0, max(old["x"][-1], new["x"][-1]) * 1.06)

    # Right: validation, 3 fresh trainings per body (mean ± std)
    cats = ["best random\nbody (gen 0)", "evolved\nchampion", "hand-designed\nwalker"]
    x, w = np.arange(len(cats)), 0.36
    for d, c, off in ((old, OLD, -w / 2 - 0.01), (new, NEW, w / 2 + 0.01)):  # small gap between paired bars
        mean, std = np.array(d["bars"]).T
        b.bar(x + off, mean, w, facecolor=(*matplotlib.colors.to_rgb(c), 0.3), edgecolor=c, linewidth=2,
              yerr=std, error_kw={"ecolor": TEXT, "elinewidth": 1.2, "capsize": 4},
              label="old recipe" if c == OLD else "new recipe")
        for xi, m, s in zip(x + off, mean, std):
            b.text(xi, m + s + 1.2, f"{m:.0f}", ha="center", va="bottom", color=INK, fontsize=11)
    b.set_xticks(x, cats, fontsize=11)
    b.legend(loc="upper left", bbox_to_anchor=(0, 0.78), frameon=False, fontsize=10, labelcolor=TEXT)
    b.set_title("Validated · 3 fresh trainings per body", loc="left", color=INK, fontsize=13, pad=10)

    budget = f"same PPO budget: {old['x'][-1]:.0f}M vs {new['x'][-1]:.0f}M training steps"
    if not args.deck:
        fig.suptitle("A better brain unlocks the evolution  ·  UpStepper-v0", x=0.125, ha="left", y=1.02,
                     fontsize=16, weight="bold", color=INK)
        fig.text(0.125, 0.955, f"old recipe = PPO baseline  ·  new = + curiosity (RND), γ 0.995, σ fixed at 1  ·  {budget}  ·  "
                 "bars = mean ± std over seeds 31-33", color=TEXT, fontsize=11)
    buf = io.BytesIO()
    plt.savefig(buf, facecolor=BG, bbox_inches="tight", pad_inches=0.2)
    bloom(Image.open(buf).convert("RGB")).save(args.out)
    print("saved", args.out, "| old", old["bars"], "| new", new["bars"], "|", budget)


if __name__ == "__main__":
    main()
