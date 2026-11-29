"""Step 6 — Cross-Terrain Specialisation Matrix Runner.

Tests each terrain's evolved champion body (plus optional hand-designed reference)
across all target EvoGym terrains using the exact same PPO brain (`configs/ppo_best.json`),
reusing any matching multi-seed re-evaluation runs already computed during evolution.

Because different EvoGym terrains have different observation spaces (e.g. Walker-v0
has 74 dims, UpStepper-v0 / ObstacleTraverser-v0 have 86 dims, CaveCrawler-v0 has
96 dims), each (body, terrain) pair is trained from scratch with identical PPO
hyperparameters across multiple seeds so the matrix isolates **morphological
specialisation** cleanly.

Example:
    caffeinate -i uv run --python .venv/bin/python specialisation.py \\
        --champions \\
            Walker-v0=results/champion_walker_body.json \\
            UpStepper-v0=results/champion_upstepper_body.json \\
            ObstacleTraverser-v0=results/champion_obstacle_body.json \\
        --reuse-reval \\
            Walker-v0=runs/evo_walker_ppo_best_s31/reval \\
            UpStepper-v0=runs/evo_upstepper_ppo_best_s31/reval \\
            ObstacleTraverser-v0=runs/evo_obstacle_ppo_best_s31/reval \\
        --include-ref walker \\
        --ppo-config configs/ppo_best.json \\
        --steps 500000 --seeds 31 32 33 --n-envs 8 \\
        --out runs/specialisation_matrix \\
        --save-results results/step6_specialisation_matrix.csv
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evolve import _filter_ppo_kwargs, canonical_body_hash, evaluate_policy
from ppo import load_body, train_agent


def _parse_kv_pairs(items: list[str], flag_name: str) -> list[tuple[str, str]]:
    """Parse ['ENV=VALUE', ...] CLI arguments into ordered (key, value) pairs."""
    pairs: list[tuple[str, str]] = []
    for item in items:
        if "=" not in item:
            raise ValueError(
                f"Invalid {flag_name} entry '{item}': expected format ENV=PATH."
            )
        k, v = item.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k or not v:
            raise ValueError(
                f"Invalid {flag_name} entry '{item}': key and value must be non-empty."
            )
        pairs.append((k, v))
    return pairs


def _index_reval_cache(
    reuse_pairs: list[tuple[str, str]], target_steps: int
) -> dict[tuple[str, str, int], dict]:
    """Index existing reval/*/eval.json records by (env_id, body_hash, seed).

    Only accepts cached runs whose step budget matches `target_steps` exactly.
    """
    cache: dict[tuple[str, str, int], dict] = {}
    for env_id, dir_str in reuse_pairs:
        reval_dir = Path(dir_str)
        if not reval_dir.exists():
            print(f"[warn] --reuse-reval directory not found, skipping: {reval_dir}")
            continue
        for eval_path in sorted(reval_dir.glob("*/eval.json")):
            rec = json.loads(eval_path.read_text())
            rec_steps = rec.get("reval_steps")
            if rec_steps != target_steps:
                continue
            cfg_path = eval_path.parent / "config.json"
            if cfg_path.exists():
                cfg = json.loads(cfg_path.read_text())
                if cfg.get("env_id") and cfg["env_id"] != env_id:
                    print(
                        f"[warn] Skipping {eval_path}: config env_id='{cfg['env_id']}' != '{env_id}'."
                    )
                    continue
            bhash = rec.get("body_hash")
            seed = rec.get("seed")
            if bhash is None or seed is None or "metrics" not in rec:
                continue
            key = (env_id, str(bhash), int(seed))
            cache[key] = rec
    return cache


def _validate_args(args: argparse.Namespace) -> None:
    if not args.champions:
        raise ValueError("Provide at least one --champions ENV=BODY_JSON entry.")
    if args.steps < 1:
        raise ValueError("--steps must be >= 1.")
    if args.n_envs < 1:
        raise ValueError("--n-envs must be >= 1.")
    if args.eval_episodes < 1:
        raise ValueError("--eval-episodes must be >= 1.")
    if not args.seeds:
        raise ValueError("--seeds must contain at least one seed.")


def run_specialisation_matrix(args: argparse.Namespace) -> pd.DataFrame:
    """Evaluate every champion body (and optional reference) across all terrains."""
    _validate_args(args)
    torch.set_num_threads(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    champ_pairs = _parse_kv_pairs(args.champions, "--champions")
    reuse_pairs = _parse_kv_pairs(args.reuse_reval or [], "--reuse-reval")

    champ_envs = [env for env, _ in champ_pairs]
    if len(set(champ_envs)) != len(champ_envs):
        raise ValueError(f"Duplicate terrain keys in --champions: {champ_envs}")

    terrains = list(args.terrains) if args.terrains else champ_envs
    if len(set(terrains)) != len(terrains):
        raise ValueError(f"Duplicate entries in --terrains: {terrains}")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"Duplicate entries in --seeds: {args.seeds}")

    # Build ordered list of robot bodies (rows of the specialisation matrix)
    bodies: list[dict] = []
    for home_env, body_path in champ_pairs:
        body = load_body(body_path).astype(int)
        bodies.append(
            {
                "body_label": f"champ_{home_env}",
                "home_terrain": home_env,
                "group": "evolved",
                "body_path": body_path,
                "body_hash": canonical_body_hash(body),
                "body": body.tolist(),
            }
        )

    if args.include_ref and args.include_ref.lower() != "none":
        ref_body = load_body(args.include_ref).astype(int)
        ref_name = Path(args.include_ref).stem
        bodies.append(
            {
                "body_label": f"ref_{ref_name}",
                "home_terrain": "none",
                "group": "hand_designed",
                "body_path": args.include_ref,
                "body_hash": canonical_body_hash(ref_body),
                "body": ref_body.tolist(),
            }
        )

    ppo_kwargs = {
        "total_steps": args.steps,
        "update_freq": args.update_freq,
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
        ppo_kwargs["total_steps"] = args.steps
    ppo_kwargs = _filter_ppo_kwargs(ppo_kwargs)

    reval_cache = _index_reval_cache(reuse_pairs, target_steps=args.steps)
    matrix_cfg = {
        **vars(args),
        "terrains": terrains,
        "bodies": [{k: v for k, v in b.items() if k != "body"} for b in bodies],
        "effective_ppo_kwargs": ppo_kwargs,
        "reval_cache_entries": len(reval_cache),
    }
    (out_dir / "matrix_config.json").write_text(json.dumps(matrix_cfg, indent=2))

    print(
        f"=== Specialisation Matrix: {len(bodies)} bodies x {len(terrains)} terrains "
        f"x {len(args.seeds)} seeds @ {args.steps:,} steps "
        f"(reval cache: {len(reval_cache)} entries) ==="
    )

    run_rows = []
    t_start = time.perf_counter()

    for b_spec in bodies:
        body = np.array(b_spec["body"], dtype=int)
        for terrain in terrains:
            is_home = b_spec["home_terrain"] == terrain
            for seed in args.seeds:
                cell_dir = out_dir / f"{b_spec['body_label']}__on__{terrain}_s{seed}"
                cell_dir.mkdir(parents=True, exist_ok=True)
                eval_path = cell_dir / "eval.json"

                cache_key = (terrain, b_spec["body_hash"], int(seed))
                resumed_rec = None
                if eval_path.exists():
                    cand_rec = json.loads(eval_path.read_text())
                    if cand_rec.get("body_hash") == b_spec["body_hash"]:
                        resumed_rec = cand_rec
                    else:
                        print(
                            f"  [stale ] {b_spec['body_label']} on {terrain} s{seed}: "
                            f"body_hash changed ({cand_rec.get('body_hash')} -> {b_spec['body_hash']}); recomputing."
                        )

                if resumed_rec is not None:
                    rec = resumed_rec
                    cached_steps = rec.get("steps_budget")
                    if cached_steps is not None and cached_steps != args.steps:
                        print(
                            f"  [warn  ] {b_spec['body_label']} on {terrain} s{seed}: "
                            f"cached {cached_steps:,} steps (requested {args.steps:,}); reusing cached."
                        )
                    tag = "resume"
                elif cache_key in reval_cache:
                    (cell_dir / "body.json").write_text(
                        json.dumps(b_spec["body"], indent=2)
                    )
                    cached = reval_cache[cache_key]
                    rec = {
                        "body_label": b_spec["body_label"],
                        "home_terrain": b_spec["home_terrain"],
                        "group": b_spec["group"],
                        "body_hash": b_spec["body_hash"],
                        "terrain": terrain,
                        "is_home": is_home,
                        "seed": int(seed),
                        "steps_budget": args.steps,
                        "source": "reval_cache",
                        "train_time_s": 0.0,
                        "train_avg100": cached.get("train_avg100"),
                        "metrics": cached["metrics"],
                    }
                    eval_path.write_text(json.dumps(rec, indent=2))
                    tag = "cache "
                else:
                    (cell_dir / "body.json").write_text(
                        json.dumps(b_spec["body"], indent=2)
                    )
                    run_ppo = {**ppo_kwargs, "env_id": terrain}
                    run_cfg = {
                        **run_ppo,
                        "seed": int(seed),
                        "body_label": b_spec["body_label"],
                        "terrain": terrain,
                        "body_hash": b_spec["body_hash"],
                        "body": b_spec["body"],
                    }
                    (cell_dir / "config.json").write_text(json.dumps(run_cfg, indent=2))

                    t0 = time.perf_counter()
                    agent, rewards, *_ = train_agent(
                        **run_ppo,
                        seed=int(seed),
                        out_dir=cell_dir,
                        env_kwargs={"body": body},
                    )
                    train_time_s = round(time.perf_counter() - t0, 1)
                    train_avg100 = (
                        round(float(np.mean(rewards[-100:])), 4) if rewards else None
                    )
                    metrics = evaluate_policy(
                        agent=agent,
                        body=body,
                        env_id=terrain,
                        episodes=args.eval_episodes,
                        seed=args.eval_seed,
                        w_speed=args.w_speed,
                        w_energy=args.w_energy,
                        w_jerk=args.w_jerk,
                    )
                    rec = {
                        "body_label": b_spec["body_label"],
                        "home_terrain": b_spec["home_terrain"],
                        "group": b_spec["group"],
                        "body_hash": b_spec["body_hash"],
                        "terrain": terrain,
                        "is_home": is_home,
                        "seed": int(seed),
                        "steps_budget": args.steps,
                        "source": "trained",
                        "train_time_s": train_time_s,
                        "train_avg100": train_avg100,
                        "metrics": metrics,
                    }
                    eval_path.write_text(json.dumps(rec, indent=2))
                    tag = "train "

                m = rec["metrics"]
                star = "*" if is_home else " "
                print(
                    f"  [{tag}] {star} {b_spec['body_label']:26s} -> {terrain:20s} s{seed} | "
                    f"ret={m['det_return']:6.2f} steps={m['steps']:5.0f}/{m['max_steps']} "
                    f"goal={int(m['goal_reached'])} spd={m['avg_speed'] * 100:.2f} "
                    f"cot={m['cost_of_transport']} fit={m['fitness']:6.2f}"
                )
                run_rows.append(
                    {
                        "body_label": b_spec["body_label"],
                        "home_terrain": b_spec["home_terrain"],
                        "group": b_spec["group"],
                        "body_hash": b_spec["body_hash"],
                        "terrain": terrain,
                        "is_home": is_home,
                        "seed": int(seed),
                        "steps_budget": rec.get("steps_budget", args.steps),
                        "source": rec.get("source", "trained"),
                        "train_time_s": rec.get("train_time_s", 0.0),
                        "train_avg100": rec.get("train_avg100"),
                        **m,
                    }
                )

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(out_dir / "matrix_runs.csv", index=False)

    # Aggregate mean ± std per (body_label, terrain) cell
    summary_rows = []
    for b_spec in bodies:
        for terrain in terrains:
            sub = runs_df[
                (runs_df["body_label"] == b_spec["body_label"])
                & (runs_df["terrain"] == terrain)
            ]
            valid_cot = sub["cost_of_transport"].dropna()
            summary_rows.append(
                {
                    "body_label": b_spec["body_label"],
                    "home_terrain": b_spec["home_terrain"],
                    "group": b_spec["group"],
                    "terrain": terrain,
                    "is_home": b_spec["home_terrain"] == terrain,
                    "n_seeds": len(sub),
                    "steps_budget": int(sub["steps_budget"].iloc[0]),
                    "det_return_mean": round(float(sub["det_return"].mean()), 3),
                    "det_return_std": round(float(sub["det_return"].std(ddof=0)), 3),
                    "steps_mean": round(float(sub["steps"].mean()), 1),
                    "steps_std": round(float(sub["steps"].std(ddof=0)), 1),
                    "max_steps": int(sub["max_steps"].iloc[0]),
                    "avg_speed_mean": round(float(sub["avg_speed"].mean()), 5),
                    "avg_speed_std": round(float(sub["avg_speed"].std(ddof=0)), 5),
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

    # Normalize each terrain column relative to that terrain's own evolved specialist (diagonal = 100%).
    spec_speed = {}
    spec_return = {}
    spec_fitness = {}
    for terrain in terrains:
        diag = summary_df[(summary_df["terrain"] == terrain) & (summary_df["is_home"])]
        if len(diag):
            spec_speed[terrain] = float(diag["avg_speed_mean"].iloc[0])
            spec_return[terrain] = float(diag["det_return_mean"].iloc[0])
            spec_fitness[terrain] = float(diag["fitness_mean"].iloc[0])

    def _pct(val: float, ref: float | None) -> float | None:
        if ref is None or ref <= 1e-6:
            return None
        return round(100.0 * val / ref, 1)

    summary_df["norm_speed_pct"] = [
        _pct(row["avg_speed_mean"], spec_speed.get(row["terrain"]))
        for _, row in summary_df.iterrows()
    ]
    summary_df["norm_return_pct"] = [
        _pct(row["det_return_mean"], spec_return.get(row["terrain"]))
        for _, row in summary_df.iterrows()
    ]
    summary_df["norm_fitness_pct"] = [
        _pct(row["fitness_mean"], spec_fitness.get(row["terrain"]))
        for _, row in summary_df.iterrows()
    ]

    summary_df.to_csv(out_dir / "matrix_summary.csv", index=False)
    if args.save_results:
        dest = Path(args.save_results)
        dest.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(dest, index=False)

    # Save convenient 2D pivots
    row_order = [b["body_label"] for b in bodies]
    for metric, fname in [
        ("det_return_mean", "pivot_return.csv"),
        ("avg_speed_mean", "pivot_speed.csv"),
        ("norm_speed_pct", "pivot_norm_speed_pct.csv"),
        ("fitness_mean", "pivot_fitness.csv"),
    ]:
        piv = summary_df.pivot(
            index="body_label", columns="terrain", values=metric
        ).reindex(index=row_order, columns=terrains)
        piv.to_csv(out_dir / fname)

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"\nSpecialisation matrix complete in {total_min:.1f} min -> {out_dir}/")
    print("\n=== Specialisation Matrix (Normalized Pure Speed %, Diagonal = 100%) ===")
    print(
        summary_df.pivot(index="body_label", columns="terrain", values="norm_speed_pct")
        .reindex(index=row_order, columns=terrains)
        .to_string()
    )
    print("\n=== Specialisation Matrix (Deterministic Return Mean) ===")
    print(
        summary_df.pivot(
            index="body_label", columns="terrain", values="det_return_mean"
        )
        .reindex(index=row_order, columns=terrains)
        .to_string()
    )
    return summary_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Step 6 — Evaluate each terrain's champion across all EvoGym terrains."
    )
    p.add_argument(
        "--champions",
        nargs="+",
        required=True,
        help="List of TERRAIN=BODY_JSON pairs (e.g. Walker-v0=results/champion_walker_body.json)",
    )
    p.add_argument(
        "--terrains",
        nargs="+",
        default=None,
        help="Optional explicit list of terrain env IDs (defaults to the terrains in --champions)",
    )
    p.add_argument(
        "--include-ref",
        default="walker",
        help="Hand-designed reference robot to include as a baseline row ('none' to skip)",
    )
    p.add_argument(
        "--reuse-reval",
        nargs="*",
        default=[],
        help="Optional TERRAIN=REVAL_DIR pairs to reuse matching (body_hash, seed, steps) runs",
    )
    p.add_argument(
        "--out", required=True, help="Output directory (supports automatic resume)"
    )
    p.add_argument(
        "--save-results",
        default=None,
        help="Optional path to copy matrix_summary.csv (e.g. results/step6_specialisation_matrix.csv)",
    )

    # Evaluation & fitness weights (matched to evolve.py defaults)
    p.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33])
    p.add_argument("--w-speed", type=float, default=5.0)
    p.add_argument("--w-energy", type=float, default=0.5)
    p.add_argument("--w-jerk", type=float, default=0.25)
    p.add_argument("--eval-episodes", type=int, default=1)
    p.add_argument("--eval-seed", type=int, default=0)

    # Inner-loop PPO settings
    p.add_argument("--ppo-config", default="configs/ppo_best.json")
    p.add_argument("--steps", type=int, default=500_000)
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
    run_specialisation_matrix(parse_args())
