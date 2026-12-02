"""Two-Stage Bio-Inspired Co-Evolution Pipeline (Complexifying CPG -> Deep RL PPO).

Stage 1 — Fast Morphological Complexification (~2-5 min for 2,000+ creatures):
    Starts from tiny primitive organisms (3-5 voxels) and grows complex 5x5 soft
    robots through bio-developmental mutations (grow, bilateral_grow, limb_extrude,
    specialize, prune, crossover) co-evolved with a 2-harmonic sensory-motor Central
    Pattern Generator (CPG, biological spinal rhythm + proprioceptive/terrain reflex).
    Uses a MAP-Elites anatomical archive (size x height niches) plus k-NN behavioral
    novelty over (distance, max_height_gain) — the evolutionary dual of Curiosity / RND
    (Burda et al. 2018, Pathak et al. 2017) — so evolution escapes local optima such as
    freezing in front of the first stair or obstacle.

Stage 2 — Closed-Loop Deep RL Brain Transfer (uses `ppo.py` unchanged):
    Replaces the open-loop CPG reflex of the Top-K diverse evolved morphologies
    (plus a Gen-0 primitive blob and the hand-designed `walker` reference) with a
    full sensor-driven PPO neural network trained across multiple seeds using
    `configs/ppo_best.json` or paper-faithful non-episodic annealed RND
    (`configs/ppo_rnd_paper.json`).

Example:
    caffeinate -i uv run --python .venv/bin/python evolve_complex.py \\
        --env UpStepper-v0 --pop-size 40 --generations 50 --workers 8 \\
        --ppo-top-k 3 --ppo-config configs/ppo_rnd_paper.json \\
        --ppo-steps 500000 --ppo-seeds 31 32 33 --ppo-ref walker \\
        --out runs/complex_upstepper_s31
"""

import argparse
import hashlib
import json
import os
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evolve import (
    ACTUATOR_MAX_STRAIN,
    ACTUATOR_REST_LENGTH,
    _filter_ppo_kwargs,
    body_stats,
    canonical_body_hash,
    evaluate_policy,
    is_valid_body,
)
from ppo import PPOAgent, load_body, make_env, train_agent

# Tissue sampling weights when adding/mutating non-empty voxels (1 rigid, 2 soft, 3 H-act, 4 V-act)
TISSUE_PROBS = np.array([0.22, 0.18, 0.30, 0.30], dtype=np.float64)
# Proprioceptive + exteroceptive sensory channels: [vx, vy, sin(ort), cos(ort)-1, step_ahead]
N_SENS = 5


# ---------------------------------------------------------------------------
# Spatial 2-harmonic CPG genome & complexification operators
# ---------------------------------------------------------------------------


def _bbox_height(body: np.ndarray) -> int:
    nz = np.argwhere(body > 0)
    if nz.size == 0:
        return 0
    return int(nz[:, 0].max() - nz[:, 0].min() + 1)


def _niche_key(body: np.ndarray) -> tuple[int, int]:
    """MAP-Elites anatomical niche: (size_bin, height_bin) -> 20 niches on 5x5."""
    n_vox = int((body > 0).sum())
    size_bin = min(4, max(0, (n_vox - 3) // 4))
    h = _bbox_height(body)
    height_bin = 0 if h <= 2 else min(3, h - 2)
    return (size_bin, height_bin)


def _random_cpg(rng: np.random.Generator, shape: tuple[int, int]) -> dict:
    """Create a spatial 2-harmonic sensory-motor CPG field over the voxel grid."""
    h, w = shape
    # Seed with a mild left-to-right phase wave + local jitter for organic locomotion.
    wave_slope = float(rng.uniform(-1.2, 1.2))
    base_phase = np.tile(np.arange(w, dtype=np.float64) * wave_slope, (h, 1))
    phase1 = (base_phase + rng.uniform(-0.8, 0.8, size=shape)) % (2.0 * np.pi)
    phase2 = rng.uniform(0.0, 2.0 * np.pi, size=shape)
    amp1 = rng.uniform(0.20, 0.45, size=shape)
    amp2 = rng.uniform(0.0, 0.18, size=shape)
    bias = rng.uniform(0.95, 1.18, size=shape)
    w_sens = rng.normal(0.0, 0.08, size=(h, w, N_SENS))
    return {
        "freq": float(rng.uniform(0.14, 0.48)),
        "phase1": phase1.tolist(),
        "amp1": amp1.tolist(),
        "phase2": phase2.tolist(),
        "amp2": amp2.tolist(),
        "bias": bias.tolist(),
        "w_sens": w_sens.tolist(),
    }


def _sample_cohesive_tissue(
    body: np.ndarray, r: int, c: int, rng: np.random.Generator, cohesion: float = 0.45
) -> int:
    """Sample a tissue type with biological organogenesis bias toward neighboring tissues."""
    h, w = body.shape
    nbr_tissues = [
        int(body[r + dr, c + dc])
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= r + dr < h and 0 <= c + dc < w and body[r + dr, c + dc] > 0
    ]
    if nbr_tissues and rng.random() < cohesion:
        return int(rng.choice(nbr_tissues))
    return int(rng.choice([1, 2, 3, 4], p=TISSUE_PROBS))


def sample_primitive_genome(
    rng: np.random.Generator,
    shape: tuple[int, int] = (5, 5),
    min_voxels: int = 3,
    max_voxels: int = 5,
    seen_hashes: set[str] | None = None,
    max_attempts: int = 2_000,
) -> dict:
    """Sample a tiny, simple 4-connected primitive organism (3-5 voxels) + CPG."""
    h, w = shape
    seen = seen_hashes or set()
    for _ in range(max_attempts):
        body = np.zeros(shape, dtype=int)
        # Start near lower-center with an actuator so growth radiates organically.
        r0 = int(rng.integers(max(0, h - 3), h))
        c0 = (
            w // 2
            if rng.random() < 0.5
            else int(rng.integers(max(0, w // 2 - 1), min(w, w // 2 + 2)))
        )
        body[r0, c0] = int(rng.choice([3, 4]))
        target = int(rng.integers(min_voxels, max_voxels + 1))
        symmetric_seed = rng.random() < 0.45

        while int((body > 0).sum()) < target:
            frontier = _adjacent_empty_cells(body)
            if not frontier:
                break
            r, c = frontier[int(rng.integers(0, len(frontier)))]
            tissue = _sample_cohesive_tissue(body, r, c, rng, cohesion=0.45)
            body[r, c] = tissue
            mc = w - 1 - c
            if (
                symmetric_seed
                and mc != c
                and body[r, mc] == 0
                and int((body > 0).sum()) < target
                and (r, mc) in set(_adjacent_empty_cells(body))
            ):
                body[r, mc] = tissue

        if not is_valid_body(body, min_voxels=min_voxels, min_actuators=1):
            continue
        bhash = canonical_body_hash(body)
        if bhash in seen:
            continue
        return {
            "body": body.tolist(),
            "body_hash": bhash,
            "cpg": _random_cpg(rng, shape),
        }
    raise RuntimeError("Failed to sample a novel primitive organism.")


def _adjacent_empty_cells(body: np.ndarray) -> list[tuple[int, int]]:
    """Return all empty (r, c) cells that are 4-adjacent to at least one filled voxel."""
    h, w = body.shape
    filled = set(map(tuple, np.argwhere(body > 0)))
    frontier = set()
    for r, c in filled:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and body[nr, nc] == 0:
                frontier.add((nr, nc))
    return sorted(frontier)


def _mutate_cpg(
    cpg: dict, body: np.ndarray, rng: np.random.Generator, scale: float = 1.0
) -> dict:
    """Size-invariant sensory-motor CPG mutation targeted strictly at active muscles."""
    phase1 = np.array(cpg["phase1"], dtype=np.float64)
    amp1 = np.array(cpg["amp1"], dtype=np.float64)
    phase2 = np.array(cpg["phase2"], dtype=np.float64)
    amp2 = np.array(cpg["amp2"], dtype=np.float64)
    bias = np.array(cpg["bias"], dtype=np.float64)
    w_sens = np.array(
        cpg.get("w_sens", np.zeros((*phase1.shape, N_SENS))), dtype=np.float64
    )
    freq = float(cpg["freq"])

    if rng.random() < (0.30 if scale >= 0.8 else 0.12):
        freq = float(np.clip(freq + rng.normal(0.0, 0.04 * scale), 0.08, 0.70))

    act_coords = np.argwhere(body >= 3)
    n_act = len(act_coords)
    if n_act > 0:
        # Mutate ~1-2 active muscles on average regardless of body size (3..25 voxels)
        p_act = min(0.55, (1.8 if scale >= 0.8 else 0.7) / n_act)
        sel = rng.random(n_act) < p_act
        if not sel.any():
            sel[int(rng.integers(0, n_act))] = True
        for idx in np.flatnonzero(sel):
            r, c = int(act_coords[idx, 0]), int(act_coords[idx, 1])
            phase1[r, c] = (phase1[r, c] + rng.normal(0.0, 0.45 * scale)) % (
                2.0 * np.pi
            )
            amp1[r, c] = np.clip(amp1[r, c] + rng.normal(0.0, 0.08 * scale), 0.0, 0.50)
            if rng.random() < 0.6:
                phase2[r, c] = (phase2[r, c] + rng.normal(0.0, 0.50 * scale)) % (
                    2.0 * np.pi
                )
                amp2[r, c] = np.clip(
                    amp2[r, c] + rng.normal(0.0, 0.06 * scale), 0.0, 0.25
                )
            if rng.random() < 0.6:
                bias[r, c] = np.clip(
                    bias[r, c] + rng.normal(0.0, 0.05 * scale), 0.80, 1.35
                )
            w_sens[r, c] = np.clip(
                w_sens[r, c] + rng.normal(0.0, 0.12 * scale, size=N_SENS), -0.60, 0.60
            )

    return {
        "freq": freq,
        "phase1": phase1.tolist(),
        "amp1": amp1.tolist(),
        "phase2": phase2.tolist(),
        "amp2": amp2.tolist(),
        "bias": bias.tolist(),
        "w_sens": w_sens.tolist(),
    }


def _inherit_neighbor_cpg(
    cpg: dict, body: np.ndarray, r: int, c: int, rng: np.random.Generator
) -> None:
    """Initialize a newly grown voxel's CPG + reflex weights from adjacent neighbors."""
    h, w = body.shape
    nbrs = [
        (r + dr, c + dc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= r + dr < h and 0 <= c + dc < w and body[r + dr, c + dc] > 0
    ]
    if not nbrs:
        return
    nr, nc = nbrs[int(rng.integers(0, len(nbrs)))]
    cpg["phase1"][r][c] = float(
        (cpg["phase1"][nr][nc] + rng.normal(0.0, 0.5)) % (2.0 * np.pi)
    )
    cpg["amp1"][r][c] = float(
        np.clip(cpg["amp1"][nr][nc] + rng.normal(0.0, 0.08), 0.1, 0.5)
    )
    cpg["phase2"][r][c] = float(
        (cpg["phase2"][nr][nc] + rng.normal(0.0, 0.5)) % (2.0 * np.pi)
    )
    cpg["amp2"][r][c] = float(
        np.clip(cpg["amp2"][nr][nc] + rng.normal(0.0, 0.05), 0.0, 0.25)
    )
    cpg["bias"][r][c] = float(
        np.clip(cpg["bias"][nr][nc] + rng.normal(0.0, 0.04), 0.85, 1.30)
    )
    w_nbr = np.array(cpg["w_sens"][nr][nc], dtype=np.float64)
    cpg["w_sens"][r][c] = np.clip(
        w_nbr + rng.normal(0.0, 0.08, size=N_SENS), -0.60, 0.60
    ).tolist()


def mutate_complex_genome(
    parent: dict,
    rng: np.random.Generator,
    progress: float = 0.0,
) -> tuple[dict, str, int]:
    """Apply a bio-developmental mutation (grow / bilateral_grow / limb_extrude / specialize / prune / gait).

    Returns (child_genome, operator_name, n_changed_voxels).
    """
    parent_body = np.array(parent["body"], dtype=int)
    n_vox = int((parent_body > 0).sum())
    max_cells = parent_body.size

    # Balance bio-developmental embryogenesis with dedicated sensory-motor gait refinement.
    grow_w = 0.20 * (1.0 - 0.35 * progress) if n_vox < max_cells else 0.0
    bilateral_w = 0.16 * (1.0 - 0.25 * progress) if n_vox < max_cells else 0.0
    extrude_w = 0.10 * (1.0 - 0.35 * progress) if n_vox + 2 <= max_cells else 0.0
    spec_w = 0.14
    prune_w = 0.07 if n_vox > 3 else 0.0
    gait_w = 0.42 + 0.24 * progress
    ops = ["grow", "bilateral_grow", "limb_extrude", "specialize", "prune", "gait"]
    probs = np.array(
        [grow_w, bilateral_w, extrude_w, spec_w, prune_w, gait_w], dtype=np.float64
    )
    probs /= probs.sum()
    op = str(rng.choice(ops, p=probs))

    child_body = parent_body.copy()
    # Preserve working gait during morphological changes; explore strongly during gait ops.
    child_cpg = _mutate_cpg(
        parent["cpg"],
        parent_body,
        rng,
        scale=1.1 if op == "gait" else 0.25,
    )

    if op == "grow":
        n_add = 2 if (rng.random() < 0.25 and n_vox + 2 <= max_cells) else 1
        for _ in range(n_add):
            frontier = _adjacent_empty_cells(child_body)
            if not frontier:
                break
            r, c = frontier[int(rng.integers(0, len(frontier)))]
            child_body[r, c] = _sample_cohesive_tissue(child_body, r, c, rng)
            _inherit_neighbor_cpg(child_cpg, child_body, r, c, rng)
    elif op == "bilateral_grow":
        # Paired symmetric growth across the vertical midline (legs, arches, paired muscles)
        _h, w = child_body.shape
        phase_shift = np.pi if rng.random() < 0.65 else 0.0
        frontier = _adjacent_empty_cells(child_body)
        frontier_set = set(frontier)
        # First try reflecting an existing asymmetric voxel; else grow a fresh bilateral pair
        filled = np.argwhere(child_body > 0)
        mirrored = False
        for idx in rng.permutation(len(filled)):
            r, c = int(filled[int(idx)][0]), int(filled[int(idx)][1])
            mc = w - 1 - c
            if mc != c and (r, mc) in frontier_set:
                child_body[r, mc] = int(child_body[r, c])
                child_cpg["phase1"][r][mc] = float(
                    (child_cpg["phase1"][r][c] + phase_shift) % (2.0 * np.pi)
                )
                child_cpg["amp1"][r][mc] = child_cpg["amp1"][r][c]
                child_cpg["phase2"][r][mc] = float(
                    (child_cpg["phase2"][r][c] + phase_shift) % (2.0 * np.pi)
                )
                child_cpg["amp2"][r][mc] = child_cpg["amp2"][r][c]
                child_cpg["bias"][r][mc] = child_cpg["bias"][r][c]
                child_cpg["w_sens"][r][mc] = list(child_cpg["w_sens"][r][c])
                mirrored = True
                break
        if not mirrored and frontier:
            r, c = frontier[int(rng.integers(0, len(frontier)))]
            tissue = _sample_cohesive_tissue(child_body, r, c, rng)
            child_body[r, c] = tissue
            _inherit_neighbor_cpg(child_cpg, child_body, r, c, rng)
            mc = w - 1 - c
            if mc != c and (r, mc) in set(_adjacent_empty_cells(child_body)):
                child_body[r, mc] = tissue
                child_cpg["phase1"][r][mc] = float(
                    (child_cpg["phase1"][r][c] + phase_shift) % (2.0 * np.pi)
                )
                child_cpg["amp1"][r][mc] = child_cpg["amp1"][r][c]
                child_cpg["phase2"][r][mc] = float(
                    (child_cpg["phase2"][r][c] + phase_shift) % (2.0 * np.pi)
                )
                child_cpg["amp2"][r][mc] = child_cpg["amp2"][r][c]
                child_cpg["bias"][r][mc] = child_cpg["bias"][r][c]
                child_cpg["w_sens"][r][mc] = list(child_cpg["w_sens"][r][c])
    elif op == "limb_extrude":
        # Extrude a coherent 2-voxel appendage (leg, climbing arm, or tail) outward
        h, w = child_body.shape
        filled = np.argwhere(child_body > 0)
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        extruded = False
        for idx in rng.permutation(len(filled)):
            r, c = int(filled[int(idx)][0]), int(filled[int(idx)][1])
            for dr, dc in [dirs[i] for i in rng.permutation(4)]:
                r1, c1 = r + dr, c + dc
                r2, c2 = r + 2 * dr, c + 2 * dc
                if (
                    0 <= r2 < h
                    and 0 <= c2 < w
                    and child_body[r1, c1] == 0
                    and child_body[r2, c2] == 0
                ):
                    limb_tissue = int(rng.choice([3, 4, 1], p=[0.42, 0.42, 0.16]))
                    child_body[r1, c1] = limb_tissue
                    _inherit_neighbor_cpg(child_cpg, child_body, r1, c1, rng)
                    child_body[r2, c2] = limb_tissue
                    _inherit_neighbor_cpg(child_cpg, child_body, r2, c2, rng)
                    extruded = True
                    break
            if extruded:
                break
    elif op == "specialize":
        filled = np.argwhere(child_body > 0)
        for _ in range(15):
            cand = child_body.copy()
            n_flip = 2 if (len(filled) >= 4 and rng.random() < 0.3) else 1
            chosen = rng.choice(
                len(filled), size=min(n_flip, len(filled)), replace=False
            )
            for idx in chosen:
                r, c = int(filled[int(idx)][0]), int(filled[int(idx)][1])
                cur = int(cand[r, c])
                # 45% biological tissue harmonization toward a neighbor, else free differentiation
                harmonized = _sample_cohesive_tissue(cand, r, c, rng, cohesion=0.45)
                if harmonized != cur:
                    cand[r, c] = harmonized
                else:
                    alts = [v for v in (1, 2, 3, 4) if v != cur]
                    cand[r, c] = int(rng.choice(alts))
            if is_valid_body(cand, min_voxels=3, min_actuators=1):
                child_body = cand
                break
    elif op == "prune":
        filled = np.argwhere(child_body > 0)
        order = rng.permutation(len(filled))
        for idx in order:
            r, c = filled[int(idx)]
            cand = child_body.copy()
            cand[r, c] = 0
            if is_valid_body(cand, min_voxels=3, min_actuators=1):
                child_body = cand
                break

    if not is_valid_body(child_body, min_voxels=3, min_actuators=1):
        child_body = parent_body.copy()
        op = "gait"

    n_changed = int((child_body != parent_body).sum())
    return (
        {
            "body": child_body.tolist(),
            "body_hash": canonical_body_hash(child_body),
            "cpg": child_cpg,
        },
        op,
        n_changed,
    )


def _largest_connected_component(body: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected component of non-empty voxels."""
    h, w = body.shape
    visited = np.zeros((h, w), dtype=bool)
    best_comp: list[tuple[int, int]] = []
    for r in range(h):
        for c in range(w):
            if body[r, c] > 0 and not visited[r, c]:
                comp = []
                q = deque([(r, c)])
                visited[r, c] = True
                while q:
                    cr, cc = q.popleft()
                    comp.append((cr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = cr + dr, cc + dc
                        if (
                            0 <= nr < h
                            and 0 <= nc < w
                            and body[nr, nc] > 0
                            and not visited[nr, nc]
                        ):
                            visited[nr, nc] = True
                            q.append((nr, nc))
                if len(comp) > len(best_comp):
                    best_comp = comp
    out = np.zeros_like(body)
    for r, c in best_comp:
        out[r, c] = body[r, c]
    return out


def crossover_genomes(
    parent_a: dict, parent_b: dict, rng: np.random.Generator
) -> tuple[dict, str, int]:
    """Spatial cut-and-splice morphological + CPG crossover between two MAP-Elites parents."""
    body_a = np.array(parent_a["body"], dtype=int)
    body_b = np.array(parent_b["body"], dtype=int)
    h, w = body_a.shape
    mask_a = np.zeros((h, w), dtype=bool)
    if rng.random() < 0.5:
        cut = int(rng.integers(1, w))
        mask_a[:, :cut] = True
    else:
        cut = int(rng.integers(1, h))
        mask_a[:cut, :] = True

    child_body = np.where(mask_a, body_a, body_b)
    child_body = _largest_connected_component(child_body)
    if not is_valid_body(child_body, min_voxels=3, min_actuators=1):
        return mutate_complex_genome(parent_a, rng, progress=0.5)

    cpg_a, cpg_b = parent_a["cpg"], parent_b["cpg"]
    child_cpg = {"freq": float(0.5 * (cpg_a["freq"] + cpg_b["freq"]))}
    for key in ("phase1", "amp1", "phase2", "amp2", "bias"):
        arr_a = np.array(cpg_a[key], dtype=np.float64)
        arr_b = np.array(cpg_b[key], dtype=np.float64)
        child_cpg[key] = np.where(mask_a, arr_a, arr_b).tolist()
    wa = np.array(cpg_a["w_sens"], dtype=np.float64)
    wb = np.array(cpg_b["w_sens"], dtype=np.float64)
    child_cpg["w_sens"] = np.where(mask_a[:, :, None], wa, wb).tolist()
    child_cpg = _mutate_cpg(child_cpg, child_body, rng, scale=0.35)
    n_changed = int((child_body != body_a).sum())
    return (
        {
            "body": child_body.tolist(),
            "body_hash": canonical_body_hash(child_body),
            "cpg": child_cpg,
        },
        "crossover",
        n_changed,
    )


# ---------------------------------------------------------------------------
# Fast parallel CPG evaluator (worker-safe top-level function)
# ---------------------------------------------------------------------------


def _eval_cpg_worker(task: tuple) -> dict:
    """Evaluate a single (body, CPG) genome on `env_id` inside a worker process."""
    warnings.filterwarnings("ignore")
    genome, env_id, eval_seed, w_speed, w_energy, w_jerk, gif_path_str = task
    body = np.array(genome["body"], dtype=int)
    cpg = genome["cpg"]
    mask = body >= 3

    freq = float(cpg["freq"])
    phase1 = np.array(cpg["phase1"], dtype=np.float64)[mask]
    amp1 = np.array(cpg["amp1"], dtype=np.float64)[mask]
    phase2 = np.array(cpg["phase2"], dtype=np.float64)[mask]
    amp2 = np.array(cpg["amp2"], dtype=np.float64)[mask]
    bias = np.array(cpg["bias"], dtype=np.float64)[mask]
    w_sens_raw = cpg.get("w_sens")
    if w_sens_raw is not None:
        w_sens = np.array(w_sens_raw, dtype=np.float64)[mask]
    else:
        w_sens = np.zeros((int(mask.sum()), N_SENS), dtype=np.float64)

    render_mode = "rgb_array" if gif_path_str else None
    env = make_env(env_id, {"body": body}, render_mode=render_mode)
    frames = []
    try:
        max_steps = int(env.spec.max_episode_steps or 500)
        grid_cells = int(body.size)
        stats = body_stats(body)

        env.reset(seed=eval_seed)
        u = env.unwrapped
        terr_objs = [k for k in ("ground", "terrain") if k in u.world.objects]
        p0 = u.object_pos_at_time(u.get_time(), "robot")
        x_init = float(p0[0].mean())
        y_init = float(p0[1].mean())
        last_valid_x = x_init
        max_y = y_init

        done = False
        steps = 0
        total_reward = 0.0
        last_reward = 0.0
        terminated = False
        non_finite = False
        total_effort = 0.0
        total_jerk = 0.0
        prev_action = None

        while not done:
            t = steps
            sim_t = u.get_time()
            vel = u.get_vel_com_obs("robot")
            ort = float(u.object_orientation_at_time(sim_t, "robot"))
            if terr_objs:
                fobs = u.get_floor_obs("robot", terr_objs, 5)
                step_ahead = float(np.max(fobs[7:10]) - fobs[5])
            else:
                step_ahead = 0.0
            sens = np.array(
                [
                    np.tanh(float(vel[0]) * 2.0),
                    np.tanh(float(vel[1]) * 2.0),
                    np.sin(ort),
                    np.cos(ort) - 1.0,
                    np.tanh(step_ahead * 3.0),
                ],
                dtype=np.float64,
            )
            if not np.all(np.isfinite(sens)):
                non_finite = True
                break
            action = np.clip(
                bias
                + amp1 * np.sin(freq * t + phase1)
                + amp2 * np.sin(2.0 * freq * t + phase2)
                + w_sens @ sens,
                env.action_space.low,
                env.action_space.high,
            )
            if not np.all(np.isfinite(action)):
                non_finite = True
                break
            strain = (action - ACTUATOR_REST_LENGTH) / ACTUATOR_MAX_STRAIN
            total_effort += float(np.sum(strain * strain))
            if prev_action is not None:
                da = action - prev_action
                total_jerk += float(np.sum(da * da))
            prev_action = action

            _, r, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            r_val = float(r)
            if np.isfinite(r_val):
                last_reward = r_val
                total_reward += r_val
            else:
                non_finite = True
                done = True

            pos = u.object_pos_at_time(u.get_time(), "robot")
            x_cur = float(pos[0].mean())
            y_cur = float(pos[1].mean())
            if np.isfinite(x_cur) and np.isfinite(y_cur):
                last_valid_x = x_cur
                max_y = max(max_y, y_cur)
            else:
                non_finite = True
                done = True

            steps += 1
            if gif_path_str and len(frames) < max_steps:
                frames.append(env.render()[::2, ::2])

        distance = (
            float(last_valid_x - x_init)
            if (np.isfinite(last_valid_x) and np.isfinite(x_init))
            else 0.0
        )
        max_height_gain = (
            float(max_y - y_init)
            if (np.isfinite(max_y) and np.isfinite(y_init))
            else 0.0
        )

        unstable = bool(non_finite or (terminated and last_reward < -1.0))
        goal_reached = bool(terminated and not unstable and last_reward > 0.5)

        norm_effort = (
            total_effort / max(steps * grid_cells, 1)
            if np.isfinite(total_effort)
            else 0.0
        )
        norm_jerk = (
            total_jerk / max((steps - 1) * grid_cells, 1)
            if (steps > 1 and np.isfinite(total_jerk))
            else 0.0
        )
        avg_speed = distance / max(steps, 1)
        cot = (
            float(total_effort / distance)
            if (not non_finite and np.isfinite(total_effort) and distance > 0.1)
            else None
        )

        speed_bonus = (
            w_speed * ((max_steps - steps) / max_steps) if goal_reached else 0.0
        )
        energy_penalty = w_energy * norm_effort + w_jerk * norm_jerk
        if not np.isfinite(energy_penalty):
            energy_penalty = 0.0
        if non_finite or not np.isfinite(total_reward):
            total_reward = -10.0
            fitness = -1e6
        else:
            fitness = total_reward + speed_bonus - energy_penalty
            if not np.isfinite(fitness):
                fitness = -1e6
    finally:
        env.close()

    if gif_path_str and frames:
        import imageio

        gp = Path(gif_path_str)
        gp.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(gp, frames[::2], duration=1 / 25, loop=0)

    return {
        "det_return": round(total_reward, 4),
        "distance": round(distance, 4),
        "max_height_gain": round(max_height_gain, 4),
        "steps": float(steps),
        "max_steps": max_steps,
        "goal_reached": goal_reached,
        "unstable": unstable,
        "avg_speed": round(avg_speed, 5),
        "total_energy": round(total_effort, 3),
        "norm_effort": round(norm_effort, 5),
        "norm_jerk": round(norm_jerk, 5),
        "cost_of_transport": round(cot, 4) if cot is not None else None,
        "speed_bonus": round(speed_bonus, 4),
        "energy_penalty": round(energy_penalty, 4),
        "fitness": round(fitness, 4),
        "height": _bbox_height(body),
        **stats,
    }


def _compute_novelty_scores(
    records: list[dict], behavior_archive: np.ndarray, k: int = 5
) -> np.ndarray:
    """k-NN behavioral novelty over (distance, max_height_gain, n_voxels/25)."""
    pts = np.array(
        [
            [
                r["metrics"]["distance"],
                r["metrics"]["max_height_gain"] * 2.5,
                r["metrics"]["n_voxels"] / 25.0,
            ]
            for r in records
        ],
        dtype=np.float64,
    )
    ref = pts if behavior_archive.size == 0 else np.vstack([behavior_archive, pts])
    if len(ref) <= 1:
        return np.zeros(len(records), dtype=np.float64)
    dists = np.linalg.norm(pts[:, None, :] - ref[None, :, :], axis=-1)
    dists.sort(axis=1)
    k_eff = min(k, dists.shape[1] - 1)
    return dists[:, 1 : 1 + k_eff].mean(axis=1)


# ---------------------------------------------------------------------------
# Stage 1: Complexifying MAP-Elites + Curiosity/Novelty Evolution
# ---------------------------------------------------------------------------


def run_stage1_evolution(args: argparse.Namespace, out_dir: Path) -> dict:
    """Run fast parallel complexifying evolution (3-5 voxels -> 5x5) with MAP-Elites."""
    stage1_dir = out_dir / "stage1_cpg"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    summary_path = stage1_dir / "stage1_history.json"
    if summary_path.exists() and not args.force_stage1:
        loaded = json.loads(summary_path.read_text())
        saved_env = loaded.get("env")
        if saved_env != args.env:
            raise ValueError(
                f"Stage 1 archive at {summary_path} is for env={saved_env!r}, "
                f"not --env {args.env!r}. Use a new --out directory or --force-stage1."
            )
        print(f"[resume] Loaded completed Stage 1 from {summary_path}")
        return loaded

    rng = np.random.default_rng(args.seed)
    shape = (args.grid_size, args.grid_size)
    workers = max(1, min(args.workers, os.cpu_count() or 4))

    archive: dict[tuple[int, int], dict] = {}
    behavior_history: list[list[float]] = []
    seen_init_hashes: set[str] = set()
    best_per_gen = []
    all_gen_best: list[dict] = []
    gen0_primitive: dict | None = None

    print(
        f"=== Stage 1: Complexifying CPG Evolution on {args.env} "
        f"({args.pop_size} pop x {args.generations} gens = {args.pop_size * args.generations:,} evals, "
        f"{workers} workers) ==="
    )
    t0 = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        population: list[dict] = []

        for gen in range(args.generations):
            progress = gen / max(args.generations - 1, 1)
            planned: list[dict] = []

            if gen == 0:
                for ind_idx in range(args.pop_size):
                    g = sample_primitive_genome(
                        rng,
                        shape=shape,
                        min_voxels=args.init_min_voxels,
                        max_voxels=args.init_max_voxels,
                        seen_hashes=seen_init_hashes,
                    )
                    seen_init_hashes.add(g["body_hash"])
                    planned.append(
                        {
                            "robot_id": f"g{gen:02d}_i{ind_idx:02d}",
                            "operator": "primitive",
                            "parent_id": None,
                            "n_changed_voxels": 0,
                            **g,
                        }
                    )
            else:
                # Keep top elites from global population + draw remaining parents from
                # 70% MAP-Elites archive (fitness-biased) + 30% novelty-biased parents.
                ranked_pop = sorted(
                    population, key=lambda x: x["metrics"]["fitness"], reverse=True
                )
                n_elites = min(args.elites, args.pop_size - 1)
                for ind_idx, el in enumerate(ranked_pop[:n_elites]):
                    planned.append(
                        {
                            "robot_id": f"g{gen:02d}_i{ind_idx:02d}",
                            "operator": "elite",
                            "parent_id": el["robot_id"],
                            "n_changed_voxels": 0,
                            "body": el["body"],
                            "body_hash": el["body_hash"],
                            "cpg": el["cpg"],
                            "_cached_metrics": el["metrics"],
                        }
                    )

                archive_list = sorted(
                    archive.values(),
                    key=lambda x: x["metrics"]["fitness"],
                    reverse=True,
                )
                novel_list = sorted(
                    population, key=lambda x: x.get("novelty", 0.0), reverse=True
                )

                for ind_idx in range(n_elites, args.pop_size):
                    u_draw = rng.random()
                    if u_draw < args.novelty_ratio and novel_list:
                        pool_src = novel_list[: max(3, len(novel_list) // 4)]
                        parent = pool_src[int(rng.integers(0, len(pool_src)))]
                    elif u_draw < args.novelty_ratio + 0.5 * (1.0 - args.novelty_ratio):
                        # Uniform MAP-Elites draw: gives larger-body niches equal refinement
                        parent = archive_list[int(rng.integers(0, len(archive_list)))]
                    else:
                        # Fitness-ranked draw over MAP-Elites specialists (exploitation)
                        k_arc = len(archive_list)
                        weights = np.arange(k_arc, 0, -1, dtype=np.float64)
                        weights /= weights.sum()
                        parent = archive_list[int(rng.choice(k_arc, p=weights))]

                    if len(archive_list) >= 2 and rng.random() < 0.14:
                        mate = archive_list[int(rng.integers(0, len(archive_list)))]
                        child, op, n_chg = crossover_genomes(parent, mate, rng=rng)
                    else:
                        child, op, n_chg = mutate_complex_genome(
                            parent, rng=rng, progress=progress
                        )
                    planned.append(
                        {
                            "robot_id": f"g{gen:02d}_i{ind_idx:02d}",
                            "operator": op,
                            "parent_id": parent["robot_id"],
                            "n_changed_voxels": n_chg,
                            **child,
                        }
                    )

            # Evaluate all non-elite individuals in parallel
            to_eval_idx = [
                i for i, spec in enumerate(planned) if "_cached_metrics" not in spec
            ]
            tasks = [
                (
                    planned[i],
                    args.env,
                    args.eval_seed,
                    args.w_speed,
                    args.w_energy,
                    args.w_jerk,
                    None,
                )
                for i in to_eval_idx
            ]
            eval_results = list(pool.map(_eval_cpg_worker, tasks))
            for i, metrics in zip(to_eval_idx, eval_results):
                planned[i]["metrics"] = metrics
            for spec in planned:
                if "_cached_metrics" in spec:
                    spec["metrics"] = spec.pop("_cached_metrics")

            # Compute behavioral novelty (curiosity dual) & update MAP-Elites archive
            b_arr = (
                np.array(behavior_history[-400:], dtype=np.float64)
                if behavior_history
                else np.empty((0, 3))
            )
            novelties = _compute_novelty_scores(planned, b_arr, k=5)
            for spec, nov in zip(planned, novelties):
                spec["novelty"] = round(float(nov), 4)
                m = spec["metrics"]
                behavior_history.append(
                    [m["distance"], m["max_height_gain"] * 2.5, m["n_voxels"] / 25.0]
                )
                niche = _niche_key(np.array(spec["body"], dtype=int))
                if (
                    niche not in archive
                    or m["fitness"] > archive[niche]["metrics"]["fitness"]
                ):
                    archive[niche] = spec

            population = planned
            best_ind = max(population, key=lambda x: x["metrics"]["fitness"])
            if gen == 0:
                gen0_primitive = best_ind

            m = best_ind["metrics"]
            fits = [x["metrics"]["fitness"] for x in population]
            vox_mean = float(np.mean([x["metrics"]["n_voxels"] for x in population]))
            best_per_gen.append(
                {
                    "generation": gen,
                    "best_robot_id": best_ind["robot_id"],
                    "best_body_hash": best_ind["body_hash"],
                    "best_fitness": m["fitness"],
                    "mean_fitness": round(float(np.mean(fits)), 4),
                    "best_return": m["det_return"],
                    "best_distance": m["distance"],
                    "best_max_height": m["max_height_gain"],
                    "best_steps": m["steps"],
                    "best_goal_reached": m["goal_reached"],
                    "best_cot": m["cost_of_transport"],
                    "best_n_voxels": m["n_voxels"],
                    "best_n_actuators": m["n_actuators"],
                    "mean_n_voxels": round(vox_mean, 2),
                    "archive_niches": len(archive),
                }
            )
            all_gen_best.append(best_ind)

            if gen % max(1, args.generations // 10) == 0 or gen == args.generations - 1:
                print(
                    f"  Gen {gen:02d}/{args.generations - 1:02d} | "
                    f"best={best_ind['robot_id']} fit={m['fitness']:6.2f} ret={m['det_return']:6.2f} "
                    f"h+={m['max_height_gain']:.2f} st={m['steps']:4.0f} goal={int(m['goal_reached'])} "
                    f"vox={m['n_voxels']:2d} act={m['n_actuators']:2d} | "
                    f"mean_fit={np.mean(fits):5.2f} mean_vox={vox_mean:4.1f} niches={len(archive):2d}/20"
                )

    elapsed_s = round(time.perf_counter() - t0, 1)

    # Extract Top-K distinct bodies across the MAP-Elites archive (sorted by fitness)
    unique_by_hash: dict[str, dict] = {}
    for rec in list(archive.values()) + all_gen_best:
        h = rec["body_hash"]
        if (
            h not in unique_by_hash
            or rec["metrics"]["fitness"] > unique_by_hash[h]["metrics"]["fitness"]
        ):
            unique_by_hash[h] = rec

    top_distinct = sorted(
        unique_by_hash.values(), key=lambda x: x["metrics"]["fitness"], reverse=True
    )

    # Render GIF of the best CPG creature
    cpg_champ = top_distinct[0]
    if args.save_cpg_gif:
        gif_out = stage1_dir / f"cpg_champion_{cpg_champ['robot_id']}.gif"
        _eval_cpg_worker(
            (
                cpg_champ,
                args.env,
                args.eval_seed,
                args.w_speed,
                args.w_energy,
                args.w_jerk,
                str(gif_out),
            )
        )

    pd.DataFrame(best_per_gen).to_csv(
        stage1_dir / "stage1_best_per_gen.csv", index=False
    )
    (stage1_dir / "cpg_champion_body.json").write_text(
        json.dumps(cpg_champ["body"], indent=2)
    )

    stage1_data = {
        "env": args.env,
        "elapsed_s": elapsed_s,
        "total_evals": args.pop_size * args.generations,
        "archive_niches": len(archive),
        "archive_grid": [
            {
                "size_bin": int(k[0]),
                "height_bin": int(k[1]),
                "robot_id": rec["robot_id"],
                "body_hash": rec["body_hash"],
                "body": rec["body"],
                "metrics": rec["metrics"],
            }
            for k, rec in sorted(archive.items())
        ],
        "gen0_best": gen0_primitive,
        "top_distinct": top_distinct[: max(5, args.ppo_top_k)],
        "best_per_gen_bodies": [
            {
                "generation": g_idx,
                "robot_id": rec["robot_id"],
                "body": rec["body"],
                "body_hash": rec["body_hash"],
                "metrics": rec["metrics"],
            }
            for g_idx, rec in enumerate(all_gen_best)
        ],
    }
    summary_path.write_text(json.dumps(stage1_data, indent=2))
    cm = cpg_champ["metrics"]
    print(
        f"\nStage 1 complete in {elapsed_s:.1f}s ({len(archive)}/20 niches filled)! "
        f"CPG Champion: {cpg_champ['robot_id']} | ret={cm['det_return']:.2f} "
        f"h+={cm['max_height_gain']:.2f} steps={cm['steps']:.0f} goal={cm['goal_reached']} "
        f"vox={cm['n_voxels']} act={cm['n_actuators']} cot={cm['cost_of_transport']}"
    )
    return stage1_data


# ---------------------------------------------------------------------------
# Stage 2: Deep RL PPO Brain Transfer (uses Enzo's `ppo.py` unchanged)
# ---------------------------------------------------------------------------


def run_stage2_ppo(
    args: argparse.Namespace, out_dir: Path, stage1_data: dict
) -> pd.DataFrame:
    """Train Enzo's PPO on the Top-K evolved Stage-1 bodies + Gen-0 primitive + walker."""
    torch.set_num_threads(1)
    stage2_dir = out_dir / "stage2_ppo"
    stage2_dir.mkdir(parents=True, exist_ok=True)

    ppo_kwargs = {
        "total_steps": args.ppo_steps,
        "update_freq": args.update_freq,
        "env_id": args.env,
        "lr": args.lr,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "entropy_beta": args.entropy_beta,
        "clip_epsilon": args.clip_epsilon,
        "ppo_epochs": args.ppo_epochs,
        "batch_size": args.batch_size,
        "norm_reward": args.norm_reward,
        "n_envs": args.n_envs,
        "vectorization": args.vectorization,
        "verbose": args.verbose_ppo,
    }
    if args.ppo_config and args.ppo_config.lower() != "none":
        overrides = json.loads(Path(args.ppo_config).read_text())
        ppo_kwargs.update(overrides)
        ppo_kwargs["env_id"] = args.env
        ppo_kwargs["total_steps"] = args.ppo_steps
    ppo_kwargs = _filter_ppo_kwargs(ppo_kwargs)

    # Select morphologically diverse Stage-2 candidates across MAP-Elites niches
    candidates: list[dict] = []
    added_hashes: set[str] = set()
    added_bodies: list[np.ndarray] = []

    def _body_diff(a: np.ndarray, b: np.ndarray) -> int:
        return int((a != b).sum())

    pool_cands = list(stage1_data.get("top_distinct", []))
    for cell in sorted(
        stage1_data.get("archive_grid", []),
        key=lambda x: x["metrics"]["fitness"],
        reverse=True,
    ):
        if all(cell["body_hash"] != r["body_hash"] for r in pool_cands):
            pool_cands.append(cell)

    def _add_cand(rec: dict, label_prefix: str) -> None:
        b = np.array(rec["body"], dtype=int)
        candidates.append(
            {
                "label": f"{label_prefix}_{rec['robot_id']}",
                "group": "evolved_complex",
                "body_hash": rec["body_hash"],
                "body": rec["body"],
                "cpg_return": rec["metrics"]["det_return"],
                "cpg_steps": rec["metrics"]["steps"],
            }
        )
        added_hashes.add(rec["body_hash"])
        added_bodies.append(b)

    # 1) Always take the overall #1 CPG champion
    if pool_cands and args.ppo_top_k >= 1:
        _add_cand(pool_cands[0], "cpg_top1")

    # 2) If ppo_top_k >= 2, include the best large-body specialist (>=14 voxels) if competitive
    if args.ppo_top_k >= 2 and pool_cands:
        best_fit = float(pool_cands[0]["metrics"]["fitness"])
        large_cands = [
            r
            for r in pool_cands
            if r["body_hash"] not in added_hashes
            and r["metrics"]["n_voxels"] >= 14
            and float(r["metrics"]["fitness"]) >= 0.55 * best_fit
        ]
        if large_cands:
            _add_cand(large_cands[0], "cpg_large")

    # 3) Fill remaining slots up to ppo_top_k with morphologically distinct top performers (diff >= 4)
    for rec in pool_cands:
        if len(candidates) >= args.ppo_top_k:
            break
        if rec["body_hash"] in added_hashes:
            continue
        b = np.array(rec["body"], dtype=int)
        if all(_body_diff(b, prev) >= 4 for prev in added_bodies):
            _add_cand(rec, f"cpg_top{len(candidates) + 1}")
    # Fallback if fewer than ppo_top_k had diff >= 4
    for rec in pool_cands:
        if len(candidates) >= args.ppo_top_k:
            break
        if rec["body_hash"] not in added_hashes:
            _add_cand(rec, f"cpg_top{len(candidates) + 1}")

    gen0_rec = stage1_data.get("gen0_best")
    if gen0_rec and gen0_rec["body_hash"] not in added_hashes:
        candidates.append(
            {
                "label": f"gen0_prim_{gen0_rec['robot_id']}",
                "group": "gen0_primitive",
                "body_hash": gen0_rec["body_hash"],
                "body": gen0_rec["body"],
                "cpg_return": gen0_rec["metrics"]["det_return"],
                "cpg_steps": gen0_rec["metrics"]["steps"],
            }
        )
        added_hashes.add(gen0_rec["body_hash"])

    if args.ppo_ref and args.ppo_ref.lower() != "none":
        ref_body = load_body(args.ppo_ref).astype(int)
        ref_name = Path(args.ppo_ref).stem
        candidates.append(
            {
                "label": f"ref_{ref_name}",
                "group": "hand_designed",
                "body_hash": canonical_body_hash(ref_body),
                "body": ref_body.tolist(),
                "cpg_return": None,
                "cpg_steps": None,
            }
        )

    print(
        f"\n=== Stage 2: Deep RL PPO Transfer on {args.env} "
        f"({len(candidates)} bodies x {len(args.ppo_seeds)} seeds @ {args.ppo_steps:,} steps) ==="
    )

    cfg_hash = hashlib.md5(json.dumps(ppo_kwargs, sort_keys=True).encode()).hexdigest()[
        :10
    ]

    run_rows = []
    for cand in candidates:
        body = np.array(cand["body"], dtype=int)
        for seed in args.ppo_seeds:
            run_dir = stage2_dir / f"{cand['label']}_s{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            eval_path = run_dir / "eval.json"

            resumed = None
            cfg_tag = args.ppo_config or "none"
            if eval_path.exists():
                rec = json.loads(eval_path.read_text())
                if (
                    rec.get("body_hash") == cand["body_hash"]
                    and rec.get("reval_steps") == args.ppo_steps
                    and rec.get("ppo_config") == cfg_tag
                    and rec.get("ppo_cfg_hash") == cfg_hash
                ):
                    resumed = rec

            if resumed is not None:
                rec = resumed
                tag = "resume"
            else:
                (run_dir / "body.json").write_text(json.dumps(cand["body"], indent=2))
                run_cfg = {
                    **ppo_kwargs,
                    "seed": int(seed),
                    "label": cand["label"],
                    "group": cand["group"],
                    "body_hash": cand["body_hash"],
                    "body": cand["body"],
                }
                (run_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))

                t0 = time.perf_counter()
                agent, rewards, *_ = train_agent(
                    **ppo_kwargs,
                    seed=int(seed),
                    out_dir=run_dir,
                    env_kwargs={"body": body},
                )
                train_time_s = round(time.perf_counter() - t0, 1)
                train_avg100 = (
                    round(float(np.mean(rewards[-100:])), 4) if rewards else None
                )
                metrics = evaluate_policy(
                    agent=agent,
                    body=body,
                    env_id=args.env,
                    episodes=args.eval_episodes,
                    seed=args.eval_seed,
                    w_speed=args.w_speed,
                    w_energy=args.w_energy,
                    w_jerk=args.w_jerk,
                )
                rec = {
                    "label": cand["label"],
                    "group": cand["group"],
                    "body_hash": cand["body_hash"],
                    "seed": int(seed),
                    "reval_steps": args.ppo_steps,
                    "ppo_config": cfg_tag,
                    "ppo_cfg_hash": cfg_hash,
                    "cpg_return": cand["cpg_return"],
                    "train_time_s": train_time_s,
                    "train_avg100": train_avg100,
                    "metrics": metrics,
                }
                eval_path.write_text(json.dumps(rec, indent=2))
                tag = "train "

            m = rec["metrics"]
            print(
                f"  [{tag}] {cand['label']:22s} s{seed} | "
                f"ret={m['det_return']:6.2f} (cpg={cand['cpg_return']}) "
                f"steps={m['steps']:5.0f}/{m['max_steps']} goal={int(m['goal_reached'])} "
                f"cot={m['cost_of_transport']} fit={m['fitness']:6.2f}"
            )
            run_rows.append(
                {
                    "label": cand["label"],
                    "group": cand["group"],
                    "body_hash": cand["body_hash"],
                    "seed": int(seed),
                    "reval_steps": rec.get("reval_steps", args.ppo_steps),
                    "cpg_return": cand["cpg_return"],
                    "train_time_s": rec.get("train_time_s", 0.0),
                    "train_avg100": rec.get("train_avg100"),
                    **m,
                }
            )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(stage2_dir / "ppo_runs.csv", index=False)

    summary_rows = []
    for cand in candidates:
        sub = runs_df[runs_df["label"] == cand["label"]]
        valid_cot = sub["cost_of_transport"].dropna()
        summary_rows.append(
            {
                "label": cand["label"],
                "group": cand["group"],
                "n_seeds": len(sub),
                "reval_steps": args.ppo_steps,
                "cpg_return": cand["cpg_return"],
                "det_return_mean": round(float(sub["det_return"].mean()), 3),
                "det_return_std": round(float(sub["det_return"].std(ddof=0)), 3),
                "steps_mean": round(float(sub["steps"].mean()), 1),
                "steps_std": round(float(sub["steps"].std(ddof=0)), 1),
                "avg_speed_mean": round(float(sub["avg_speed"].mean()), 5),
                "goal_rate": round(float(sub["goal_reached"].mean()), 3),
                "cot_mean": round(float(valid_cot.mean()), 2)
                if len(valid_cot)
                else None,
                "cot_std": round(float(valid_cot.std(ddof=0)), 2)
                if len(valid_cot)
                else None,
                "norm_effort_mean": round(float(sub["norm_effort"].mean()), 4),
                "n_voxels": int(sub["n_voxels"].iloc[0]),
                "n_actuators": int(sub["n_actuators"].iloc[0]),
                "fitness_mean": round(float(sub["fitness"].mean()), 3),
                "fitness_std": round(float(sub["fitness"].std(ddof=0)), 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(stage2_dir / "ppo_summary.csv", index=False)

    evo_df = summary_df[summary_df["group"] == "evolved_complex"]
    if len(evo_df):
        best_label = str(
            evo_df.sort_values("fitness_mean", ascending=False).iloc[0]["label"]
        )
        best_cand = next(c for c in candidates if c["label"] == best_label)
        (stage2_dir / "validated_champion_body.json").write_text(
            json.dumps(best_cand["body"], indent=2)
        )
        # Render GIF of the validated Stage-2 PPO champion's best seed
        best_seed_row = (
            runs_df[runs_df["label"] == best_label]
            .sort_values("fitness", ascending=False)
            .iloc[0]
        )
        best_seed = int(best_seed_row["seed"])
        best_model = stage2_dir / f"{best_label}_s{best_seed}" / "model.pt"
        if best_model.exists():
            best_body = np.array(best_cand["body"], dtype=int)
            tmp_env = make_env(args.env, {"body": best_body})
            try:
                s_dim = tmp_env.observation_space.shape[0]
                a_dim = tmp_env.action_space.shape[0]
            finally:
                tmp_env.close()
            champ_agent = PPOAgent(
                state_size=s_dim,
                action_size=a_dim,
                separate_critic=bool(ppo_kwargs.get("separate_critic", False)),
            )
            champ_agent.network.load_state_dict(
                torch.load(
                    best_model, map_location=champ_agent.device, weights_only=True
                )
            )
            evaluate_policy(
                agent=champ_agent,
                body=best_body,
                env_id=args.env,
                episodes=1,
                seed=args.eval_seed,
                w_speed=args.w_speed,
                w_energy=args.w_energy,
                w_jerk=args.w_jerk,
                gif_path=stage2_dir / "validated_champion.gif",
            )
        print(
            f"Validated Stage-2 PPO Champion: {best_label} -> "
            f"{stage2_dir / 'validated_champion_body.json'}"
        )

    print(
        "\n=== Stage 2 Deep RL Summary (CPG Reflex vs PPO Closed-Loop vs Hand-Designed) ==="
    )
    print(summary_df.to_string(index=False))
    return summary_df


def _validate_args(args: argparse.Namespace) -> None:
    if args.pop_size < 2:
        raise ValueError("--pop-size must be >= 2.")
    if args.generations < 1:
        raise ValueError("--generations must be >= 1.")
    if args.elites < 0 or args.elites >= args.pop_size:
        raise ValueError("--elites must satisfy 0 <= elites < pop_size.")
    if args.grid_size < 2:
        raise ValueError("--grid-size must be >= 2.")
    if (
        args.init_min_voxels < 3
        or args.init_max_voxels < args.init_min_voxels
        or args.init_max_voxels > args.grid_size**2
    ):
        raise ValueError("Invalid --init-min-voxels / --init-max-voxels bounds.")
    if args.workers < 1:
        raise ValueError("--workers must be >= 1.")
    if args.ppo_top_k < 0:
        raise ValueError("--ppo-top-k must be >= 0.")
    if args.ppo_steps < 1 or args.n_envs < 1 or args.eval_episodes < 1:
        raise ValueError("--ppo-steps, --n-envs, and --eval-episodes must be >= 1.")
    if not (0.0 <= args.novelty_ratio <= 1.0):
        raise ValueError("--novelty-ratio must be in [0.0, 1.0].")
    if len(set(args.ppo_seeds)) != len(args.ppo_seeds):
        raise ValueError("--ppo-seeds must contain unique seed values.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Two-stage bio-inspired EvoGym co-evolution: Complexifying CPG -> Deep RL PPO."
    )
    p.add_argument("--env", default="UpStepper-v0", help="EvoGym terrain id")
    p.add_argument("--out", required=True, help="Output directory (supports resume)")

    # Stage 1: Complexifying CPG + MAP-Elites + Behavioral Novelty
    p.add_argument("--pop-size", type=int, default=40)
    p.add_argument("--generations", type=int, default=50)
    p.add_argument("--elites", type=int, default=4)
    p.add_argument("--novelty-ratio", type=float, default=0.30)
    p.add_argument("--init-min-voxels", type=int, default=3)
    p.add_argument("--init-max-voxels", type=int, default=5)
    p.add_argument("--grid-size", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--save-cpg-gif", action="store_true")
    p.add_argument("--force-stage1", action="store_true")

    # Fitness & eval
    p.add_argument("--w-speed", type=float, default=5.0)
    p.add_argument("--w-energy", type=float, default=0.15)
    p.add_argument("--w-jerk", type=float, default=0.05)
    p.add_argument("--eval-episodes", type=int, default=1)
    p.add_argument("--eval-seed", type=int, default=0)

    # Stage 2: Deep RL PPO Brain Transfer
    p.add_argument("--ppo-top-k", type=int, default=3, help="0 = skip Stage 2 PPO")
    p.add_argument("--ppo-config", default="configs/ppo_best.json")
    p.add_argument("--ppo-steps", type=int, default=500_000)
    p.add_argument("--ppo-seeds", type=int, nargs="+", default=[31, 32, 33])
    p.add_argument("--ppo-ref", default="walker")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--vectorization", choices=["sync", "async"], default="async")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--entropy-beta", type=float, default=0.0)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--update-freq", type=int, default=2048)
    p.add_argument("--norm-reward", action="store_true")
    p.add_argument("--verbose-ppo", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    _validate_args(cli_args)
    out = Path(cli_args.out)
    out.mkdir(parents=True, exist_ok=True)
    s1 = run_stage1_evolution(cli_args, out)
    (out / "complex_config.json").write_text(json.dumps(vars(cli_args), indent=2))
    if cli_args.ppo_top_k > 0 and cli_args.ppo_seeds:
        run_stage2_ppo(cli_args, out, s1)
