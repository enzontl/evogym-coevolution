"""Neon chronophotograph of trained robots (saved PPO brain, deterministic) on their terrain, one row per run.
With --out *.gif: all runs race at the same time on one terrain, as glowing ghosts with long-exposure trails.

A run is a run dir (config.json + model.pt) or one of its intermediate weight files (model_<N>.pt).
Usage (from the repo root):
  python figures/chrono.py --env UpStepper-v0 --goal 6.9 \
    --runs runs/evo_upstepper_rnd_s31/reval/top2_gen02_ind02_s31 runs/evo_upstepper_rnd_s31/reval/ref_walker_s31 \
    --names "evolved champion (gen02_ind02)" "hand-designed walker" --out figures/07_chrono_stairs.png
"""
import argparse
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evolve import _load_agent_from_dir  # noqa: E402
from ppo import make_env, to_env_action  # noqa: E402

V = 0.1  # voxel size (sim units)
PPU = 300  # pixels per sim unit for --follow clips
COLORS = {1: "#DDE8FF", 2: "#5C6B99", 3: "#FF6A00", 4: "#00E5FF"}  # rigid, soft, horiz. muscle, vert. muscle
BG, TERRAIN, EDGE, TEXT, GOAL = "#04050A", "#0B0E1C", "#8A6CFF", "#9FB4FF", "#FFD166"
MUSCLE_KEY = "muscles glow when the brain contracts them"
MONO = font_manager.findfont("DejaVu Sans Mono")


def voxel_color(t, slot, act, flat=False):
    """Muscles light up when the brain contracts them (target < 1) and fade when it relaxes or stretches them."""
    base = np.array(to_rgb(COLORS[t]))
    if flat or slot is None:
        return base
    return base * (0.3 + 0.7 * np.clip((1 - act[slot]) / 0.4, 0, 1))  # EvoGym target in [0.6, 1.6], rest = 1


def bloom(img: Image.Image) -> Image.Image:
    """Neon glow: only the light sources (not the dark background) are blurred and screened back on top."""
    k = img.width / 1600
    bright = img.point(lambda v: v if v > 70 else 0)
    glow = ImageChops.screen(bright.filter(ImageFilter.GaussianBlur(4 * k)), bright.filter(ImageFilter.GaussianBlur(16 * k)))
    return ImageChops.screen(img, glow)


def rollout(run: Path, env_id: str):
    """Replay the saved brain deterministically.
    Returns body, voxels (type, corner indices, action slot), terrain cells, poses, actions, return."""
    run_dir = run if run.is_dir() else run.parent
    body = np.asarray(json.loads((run_dir / "config.json").read_text())["body"])
    agent = _load_agent_from_dir(run_dir, env_id, body)
    if run.is_file():  # an intermediate copy of the weights instead of the final model.pt
        agent.network.load_state_dict(torch.load(run, map_location=agent.device, weights_only=True))
    env = make_env(env_id, {"body": body})
    state, _ = env.reset(seed=0)  # same reset as evolve.evaluate_policy
    u = env.unwrapped
    robot = u.world.objects["robot"]  # world grids are stored bottom row first
    p0 = u.object_pos_at_time(u.get_time(), "robot").copy()
    lookup = {xy: k for k, xy in enumerate(zip(*np.round(p0 / V).astype(int)))}
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    H, W = robot.grid.shape
    # action k drives the k-th actuator, indexed row-major in the body as given (top row first)
    slot = {int(i): k for k, i in enumerate(u.get_actuator_indices("robot"))}
    voxels = [(t, [lookup[(robot.pos[0] + c + dx, robot.pos[1] + r + dy)] for dx, dy in corners],
               slot.get((H - 1 - r) * W + c)) for (r, c), t in np.ndenumerate(robot.grid) if t]
    assert sorted(s for t, _, s in voxels if t in (3, 4)) == list(range(len(slot))), "muscle/action mapping broken"
    terrain = [((o.pos[0] + c) * V, (o.pos[1] + r) * V) for name, o in u.world.objects.items()
               if name != "robot" for (r, c), t in np.ndenumerate(o.grid) if t]
    poses, acts, total, done = [p0], [np.ones(len(slot))], 0.0, False  # acts[k] = command that led to poses[k]
    while not done:
        with torch.no_grad():
            mean = agent.network(torch.as_tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0))[0]
        action = to_env_action(mean.squeeze(0).cpu().numpy(), env.action_space)
        state, r, te, tr, _ = env.step(action)
        total, done = total + float(r), te or tr
        poses.append(u.object_pos_at_time(u.get_time(), "robot").copy())
        acts.append(action)
    env.close()
    return body, voxels, terrain, poses, acts, total


def snapshots(poses, spacing):
    """Indices of poses spaced by distance travelled (clearer than fixed time steps), ending on the final pose."""
    keep, last = [0], poses[0][0].mean()
    for k, P in enumerate(poses[1:], 1):
        if P[0].mean() - last >= spacing:
            keep.append(k)
            last = P[0].mean()
    if keep[-1] != len(poses) - 1:
        keep.append(len(poses) - 1)
    return keep


def draw_stage(ax, terrain, xmax, ymax, goal):
    """Dark terrain whose exposed edges glow (works for floors, steps, obstacles and ceilings alike)."""
    ax.set_facecolor(BG)
    cells = {(round(x / V), round(y / V)) for x, y in terrain}
    edges = {True: [], False: []}  # bright (top and sides) / dim (undersides, e.g. of thin stair slabs)
    for cx, cy in cells:
        if cx * V >= xmax:
            continue
        ax.add_patch(Rectangle((cx * V, cy * V), V, V, facecolor=TERRAIN, edgecolor=TERRAIN, lw=0.5))
        for (dx, dy), seg in (((0, 1), [(0, 1), (1, 1)]), ((0, -1), [(0, 0), (1, 0)]),
                              ((1, 0), [(1, 0), (1, 1)]), ((-1, 0), [(0, 0), (0, 1)])):
            if (cx + dx, cy + dy) not in cells:
                edges[dy != -1].append([((cx + a) * V, (cy + b) * V) for a, b in seg])
    ax.add_collection(LineCollection(edges[True], colors=EDGE, linewidths=2, capstyle="round"))
    ax.add_collection(LineCollection(edges[False], colors=EDGE, linewidths=1, alpha=0.25))
    if goal:
        ax.axvline(goal, color=GOAL, alpha=0.6, lw=1, ls=(0, (4, 3)))
        ax.text(goal + 0.04, ymax - 0.06, "goal", color=GOAL, alpha=0.9, fontsize=11, family="monospace", va="top")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")


def neon_patch(ax, P, cs, col, alpha):
    return ax.add_patch(Polygon(P[:, cs].T, closed=True, facecolor=(*col, alpha * 0.35), edgecolor=(*col, alpha),
                                lw=1.3, joinstyle="round"))


def animate(rows, args, xmax, ymax):
    """All runs at the same time step, crisp by default; --trail > 0 keeps a fading copy of past frames (long exposure)."""
    n = len(rows)
    ymax += 0.07 * (n - 1)  # room for the staggered name tags
    size = (xmax * PPU / 160, ymax * PPU / 160) if args.follow else (12, 12 * ymax / xmax)  # follow: same scale on every terrain
    fig, ax = plt.subplots(figsize=size, dpi=160)  # otherwise 1920 px wide, the slide width
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(0, 0, 1, 1)
    draw_stage(ax, rows[0][3], xmax, ymax, args.goal)
    ghosts = []
    for i, (name, body, voxels, terrain, poses, acts) in enumerate(rows):
        alpha = 0.85 if args.equal_alpha else 0.35 + 0.65 * i / max(n - 1, 1)
        patches = [neon_patch(ax, poses[0], cs, to_rgb(COLORS[t]), alpha) for t, cs, _ in voxels]
        ghosts.append((name, voxels, poses, acts, patches, alpha, 0.04 + 0.07 * i))
    T = max(len(r[4]) for r in rows) - 1
    key = "" if args.flat_muscles else f"  ·  {MUSCLE_KEY}"
    font, small = ImageFont.truetype(MONO, 21), ImageFont.truetype(MONO, 19)
    frames, acc = [], None
    for f in list(range(0, T + 1, args.every)) + [T] * 40:  # hold the finish ~1.5 s
        tags = []
        for name, voxels, poses, acts, patches, alpha, lift in ghosts:
            k = min(f, len(poses) - 1)
            for p, (t, cs, s) in zip(patches, voxels):
                col = voxel_color(t, s, acts[k], args.flat_muscles)
                p.set_xy(poses[k][:, cs].T)
                p.set_facecolor((*col, alpha * 0.35))
                p.set_edgecolor((*col, alpha))
            tags.append((name, ax.transData.transform((poses[k][0].mean(), poses[k][1].max() + lift)), alpha))
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(np.float32)
        acc = img if acc is None or not args.trail else np.maximum(acc * args.trail, img)
        frame = bloom(Image.fromarray(acc.astype(np.uint8)))
        dx = 0
        dy = 0
        if args.follow:  # camera that tracks the lead robot: a window of --follow x 0.6·follow sim units
            lead = ghosts[-1][2][min(f, len(ghosts[-1][2]) - 1)]
            cx, cy = ax.transData.transform((lead[0].mean(), lead[1].mean()))
            win, hgt = min(int(args.follow * PPU), frame.width) // 2 * 2, min(int(0.6 * args.follow * PPU), frame.height) // 2 * 2
            dx = int(np.clip(cx - win / 2, 0, frame.width - win))
            dy = int(np.clip(frame.height - cy - 0.6 * hgt, 0, frame.height - hgt))  # robot sits in the lower part
            frame = frame.crop((dx, dy, dx + win, dy + hgt))
        draw = ImageDraw.Draw(frame)  # text drawn after the trails so it never smears
        h = frame.height
        if not args.follow:
            draw.text((22, 16), f"{args.env}  ·  step {min(f, T)}/{T}{key}", fill=TEXT, font=font)
        for name, (px, py), alpha in tags:
            draw.text((px - dx, img.shape[0] - py - dy) if args.follow else (px, h - py), name, fill=tuple(int(255 * (0.4 + 0.6 * alpha)) for _ in range(3)),
                      font=small, anchor="mb")
        frames.append(frame)
    plt.close(fig)
    gif = [f.quantize(colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=40, loop=0)
    print("saved", args.out)
    if shutil.which("ffmpeg"):  # sharper and lighter than the GIF, for the slides
        w, h = frames[0].width // 2 * 2, frames[0].height // 2 * 2  # H.264 needs even sizes
        mp4 = args.out.with_suffix(".mp4")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4)]
        subprocess.run(cmd, input=b"".join(f.crop((0, 0, w, h)).tobytes() for f in frames), check=True)
        print("saved", mp4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True)
    ap.add_argument("--runs", nargs="+", required=True, type=Path, help="run dirs with config.json + model.pt")
    ap.add_argument("--names", nargs="+", help="one label per run (default: dir name)")
    ap.add_argument("--goal", type=float, help="x of the finish line, drawn if given")
    ap.add_argument("--spacing", type=float, default=0.45, help="distance between snapshots (sim units)")
    ap.add_argument("--every", type=int, default=3, help="GIF only: sim steps per frame")
    ap.add_argument("--trail", type=float, default=0.0, help="GIF only: fading persistence of past frames (0 = crisp, 0.75 = long exposure)")
    ap.add_argument("--equal-alpha", action="store_true", help="GIF only: same opacity for all runs (no ordering)")
    ap.add_argument("--flat-muscles", action="store_true", help="fixed muscle colors instead of the brain's commands")
    ap.add_argument("--follow", type=float, help="GIF only: camera window width (sim units) that tracks the last run")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = args.names or [r.name for r in args.runs]
    assert len(names) == len(args.runs), "--names needs one label per run"

    rows = []
    for run, name in zip(args.runs, names):
        body, voxels, terrain, poses, acts, total = rollout(run, args.env)
        print(f"{run}: return {total:.2f}, steps {len(poses) - 1}")
        rows.append((name, body, voxels, terrain, poses, acts))

    xmax = max(max(P[0].max() for P in r[4]) for r in rows) + 0.4
    if args.goal:
        xmax = max(xmax, args.goal + 0.4)
    ytop = max(max(y for x, y in r[3] if x < xmax) + V for r in rows)
    ymax = max(ytop, max(max(P[1].max() for P in r[4]) for r in rows)) + 0.35  # headroom for the label
    if args.out.suffix == ".gif":
        return animate(rows, args, xmax, ymax)
    fig, axes = plt.subplots(len(rows), 1, figsize=(16, 16 * len(rows) * ymax / xmax + 0.2), dpi=150, squeeze=False)
    fig.patch.set_facecolor(BG)

    for ax, (name, body, voxels, terrain, poses, acts) in zip(axes[:, 0], rows):
        draw_stage(ax, terrain, xmax, ymax, args.goal)
        com = np.array([P.mean(1) for P in poses])
        trail = LineCollection(np.stack([com[:-1], com[1:]], 1), cmap="cool", lw=2.2, alpha=0.9)
        trail.set_array(np.linspace(0, 1, len(com) - 1))
        ax.add_collection(trail)
        frames = snapshots(poses, args.spacing)
        for i, k in enumerate(frames):
            alpha = 0.15 + 0.85 * (i / max(len(frames) - 1, 1)) ** 1.5
            for t, cs, s in voxels:
                neon_patch(ax, poses[k], cs, voxel_color(t, s, acts[k], args.flat_muscles), alpha)
        dist, steps = (com[-1, 0] - com[0, 0]) / V, len(poses) - 1
        done = f"reaches the top in {steps} steps" if args.goal and com[-1, 0] > args.goal else f"{dist:.0f} voxels in {steps} steps"
        n_act = int(np.isin(body, (3, 4)).sum())
        ax.text(0.05, ymax - 0.06, f"{name}  ·  {int((body > 0).sum())} voxels, {n_act} muscles  ·  {done}",
                color=TEXT, fontsize=12, family="monospace", va="top")

    axes[0, 0].set_title(args.env, loc="left", color=TEXT, fontsize=13, family="monospace", weight="bold")
    if not args.flat_muscles:
        axes[0, 0].set_title(MUSCLE_KEY, loc="right", color=TEXT, fontsize=11, family="monospace")
    buf = io.BytesIO()
    plt.savefig(buf, facecolor=BG, bbox_inches="tight", pad_inches=0.15)
    bloom(Image.open(buf).convert("RGB")).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
