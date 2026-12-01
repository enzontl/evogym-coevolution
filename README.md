# EvoGym co-evolution

Deep Reinforcement Learning course project.

**Question:** starting from random shapeless bodies ("blobs"), does evolution find a soft robot that walks better than a hand-designed one, with the same brain (PPO)? And does the optimal shape depend on the terrain?

- Environment: [Evolution Gym](https://github.com/EvolutionGym/evogym) (MIT, NeurIPS 2021), main task `Walker-v0` (flat ground)
- Controller: PPO with continuous actions
- Body: genetic algorithm over 5×5 voxel robots, starting from random bodies

## Setup

EvoGym 2.0 requires **Python 3.10**.

```bash
uv venv -p 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Check the install:

```bash
python -c "import evogym.envs; print('ok')"
```

## Plan

| # | Step | Content |
|---|---|---|
| 1 | Continuous PPO | Adapt the course PPO to continuous actions (Gaussian policy), sanity-check on Pendulum |
| 2 | Baseline | PPO with course hyperparameters on a hand-designed robot; learning curves + GIF |
| 3 | Analysis | Identify what limits the baseline (slow, unstable, robot not moving…) |
| 4 | PPO optimisation | One change at a time, 3 seeds each: reward normalisation ❌, observation normalisation ✅ (learns ≈ 35 % faster), separate actor and critic ➖, smaller initial σ ❌. Best config: [`configs/ppo_best.json`](configs/ppo_best.json), use it with `evolve.py --ppo-config configs/ppo_best.json` (details in `notebooks/03_ppo_optimisation.ipynb`) |
| 5 | Body evolution | Genetic algorithm over 5×5 bodies starting from random blobs (8 robots × 10 generations, mutation-only, `configs/ppo_best.json` + 3-seed validation); evolved champion beats `walker` on pure speed (`396.3 ± 5.7` vs `434.0 ± 21.1` steps) and energy (`−36.7 %` CoT, 11 vs 17 muscles) — details in [`notebooks/05_body_evolution.ipynb`](notebooks/05_body_evolution.ipynb) |
| 6 | Terrains (extension) | Same evolution on other EvoGym terrains: stairs (`UpStepper-v0`), obstacles (`ObstacleTraverser-v0`), optionally `DownStepper-v0` or `CaveCrawler-v0`; specialisation matrix via [`specialisation.py`](specialisation.py) and [`notebooks/06_terrains_specialisation.ipynb`](notebooks/06_terrains_specialisation.ipynb) |
| 7 | Visuals | Custom renderer: chronophotographs of the champions, evolution frieze (best body per generation, from blob to final body), side-by-side race, GIFs, family tree |
| 8 | Presentation | Comparison table, what worked and what did not |

The hand-designed robot is only used to tune PPO on a fixed problem and as a human reference to beat; it is never part of the evolution.

## Architecture

```mermaid
flowchart LR
    A["Gen 0 Random Blobs (5x5)"] --> B["Inner Loop PPO (configs/ppo_best.json)"]
    B --> C["Organic Fitness (Speed + Energy / CoT)"]
    C --> D["Top-3 Selection & Annealing Mutation"]
    D --> B
    C --> E["3-Seed Validation (validated_champion_body.json)"]
    E --> F["Specialisation Matrix (specialisation.py)"]
```

## Running Terrains & Specialisation Matrix (Steps 5–6)

All runs support **automatic resume** (re-running the same `--out` directory skips completed robots) and export `reval/validated_champion_body.json` automatically after the 3-seed validation.

### 1. Evolve a terrain champion

**Stairs (`UpStepper-v0`):**

```bash
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning caffeinate -i \
uv run --python .venv/bin/python evolve.py \
  --env UpStepper-v0 --ppo-config configs/ppo_best.json \
  --pop-size 8 --generations 10 --elites 2 --survivors 3 \
  --mutation-rate 0.12 --mutation-rate-end 0.06 --steps 500000 --n-envs 8 \
  --w-speed 5.0 --w-energy 0.5 --w-jerk 0.25 --save-gen-gifs \
  --reval-top-k 3 --reval-seeds 31 32 33 --reval-ref walker \
  --seed 31 --out runs/evo_upstepper_ppo_best_s31
```

**Obstacles (`ObstacleTraverser-v0`):**

```bash
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning caffeinate -i \
uv run --python .venv/bin/python evolve.py \
  --env ObstacleTraverser-v0 --ppo-config configs/ppo_best.json \
  --pop-size 8 --generations 10 --elites 2 --survivors 3 \
  --mutation-rate 0.12 --mutation-rate-end 0.06 --steps 500000 --n-envs 8 \
  --w-speed 5.0 --w-energy 0.5 --w-jerk 0.25 --save-gen-gifs \
  --reval-top-k 3 --reval-seeds 31 32 33 --reval-ref walker \
  --seed 31 --out runs/evo_obstacle_ppo_best_s31
```

**Low-ceiling cave (`CaveCrawler-v0`):**

```bash
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning caffeinate -i \
uv run --python .venv/bin/python evolve.py \
  --env CaveCrawler-v0 --ppo-config configs/ppo_best.json \
  --pop-size 8 --generations 10 --elites 2 --survivors 3 \
  --mutation-rate 0.12 --mutation-rate-end 0.06 --steps 500000 --n-envs 8 \
  --w-speed 5.0 --w-energy 0.5 --w-jerk 0.25 --save-gen-gifs \
  --reval-top-k 3 --reval-seeds 31 32 33 --reval-ref walker \
  --seed 31 --out runs/evo_cavecrawler_ppo_best_s31
```

*(Any other EvoGym locomotion task such as `Walker-v0` or `DownStepper-v0` works with the same command by changing `--env` and `--out`. Once finished, copy `runs/evo_<terrain>_ppo_best_s31/reval/validated_champion_body.json` to `results/champion_<terrain>_body.json`.)*

### 2. Run the cross-terrain specialisation matrix

Each terrain's validated champion (plus the hand-designed `walker`) is trained from scratch with `configs/ppo_best.json` on every terrain across 3 seeds. Passing `--reuse-reval` automatically reuses the already-trained diagonal and `walker` runs:

```bash
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore::UserWarning caffeinate -i \
uv run --python .venv/bin/python specialisation.py \
  --champions \
    Walker-v0=results/champion_walker_body.json \
    ObstacleTraverser-v0=results/champion_obstacle_body.json \
    CaveCrawler-v0=results/champion_cavecrawler_body.json \
  --reuse-reval \
    Walker-v0=runs/evo_walker_ppo_best_s31/reval \
    ObstacleTraverser-v0=runs/evo_obstacle_ppo_best_s31/reval \
    CaveCrawler-v0=runs/evo_cavecrawler_ppo_best_s31/reval \
  --include-ref walker --ppo-config configs/ppo_best.json \
  --steps 500000 --seeds 31 32 33 --n-envs 8 \
  --out runs/specialisation_matrix \
  --save-results results/step6_specialisation_matrix.csv
```

## Project Map

| Path | Purpose |
|---|---|
| `ppo.py` | Continuous-action PPO controller (`TD6` + `--norm-obs`) |
| `configs/ppo_best.json` | Best PPO configuration from Step 4 |
| `evolve.py` | Mutation-only 5×5 genetic algorithm + 3-seed validation |
| `specialisation.py` | Cross-terrain specialisation matrix runner |
| `analysis.py` | Shared metrics & plotting helpers for PPO experiments |
| `results/` | Saved benchmark CSVs and validated champion body JSONs |
| `notebooks/` | Step-by-step analysis notebooks (`01` through `06`) |
