"""Overnight test: evolve.py, but each mutant starts from its parent's brain (Lamarckian warm start).

evolve.py and ppo.py are used unchanged: this script only wraps the `train_agent` call evolve.py makes.
Before PPO starts, the child's network copies every tensor of the parent's model.pt whose shape matches.
Hidden layer and critic always match; the input layer and the obs statistics only if the voxel count is
unchanged; actor and log sigma only if the number of muscles is unchanged. The rest stays freshly initialised.
Gen 0 has no parent, so it is copied from an existing run (--gen0-from) to compare from the same start.

    caffeinate -i .venv/bin/python evolve_inherit.py --gen0-from runs/evo_upstepper_rnd_s31 \
        --env UpStepper-v0 --generations 5 --steps 1000000 --ppo-config configs/ppo_best_rnd.json \
        --save-gen-gifs --reval-top-k 2 --reval-seeds 31 32 33 --reval-ref none --out runs/evo_upstepper_inherit_s31
"""
import functools
import json
import shutil
import sys
from pathlib import Path

import torch

import evolve
import ppo


def parent_model(ind_dir: Path):
    """model.pt of the parent of the individual trained in ind_dir (None for gen 0)."""
    gen_dir, out_dir = ind_dir.parent, ind_dir.parent.parent
    if not gen_dir.name.startswith("gen_") or not (gen_dir / "population.json").exists():
        return None  # re-evaluation runs: train from scratch, so they test the body alone
    gen = int(gen_dir.name.split("_")[1])
    spec = next(s for s in json.loads((gen_dir / "population.json").read_text())
                if s["ind_idx"] == int(ind_dir.name.split("_")[1]))
    if gen == 0 or not spec["parent_ids"]:
        return None
    pid = spec["parent_ids"][0]  # e.g. gen01_ind03 -> gen_01/ind_03/eval.json
    rec = json.loads((out_dir / f"gen_{pid[3:5]}" / f"ind_{pid[-2:]}" / "eval.json").read_text())
    return out_dir / rec["model_dir"] / "model.pt"


def inherit(net, path: Path) -> dict:
    """Copy every same-shape tensor from the parent state_dict into net; return what was copied."""
    parent = torch.load(path, map_location="cpu", weights_only=True)
    own = net.state_dict()
    copied = {k: v for k, v in parent.items() if k in own and own[k].shape == v.shape}
    own.update(copied)
    net.load_state_dict(own)
    return {"parent_model": str(path), "copied": sorted(copied), "fresh": sorted(set(own) - set(copied))}


_orig_train = ppo.train_agent
_orig_agent = ppo.PPOAgent


@functools.wraps(_orig_train)
def train_agent_inherit(*args, out_dir=None, **kwargs):
    src = parent_model(Path(out_dir)) if out_dir else None
    if src is None:
        return _orig_train(*args, out_dir=out_dir, **kwargs)

    class InheritingAgent(_orig_agent):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            info = inherit(self.network, src)
            (Path(out_dir) / "inherit.json").write_text(json.dumps(info, indent=2))
            print(f"  [inherit] {Path(out_dir).parent.name}/{Path(out_dir).name} <- {src.parent.parent.name}/{src.parent.name}: "
                  f"copied {len(info['copied'])}, fresh {info['fresh']}")

    ppo.PPOAgent = InheritingAgent  # train_agent builds its agent from this module global
    try:
        return _orig_train(*args, out_dir=out_dir, **kwargs)
    finally:
        ppo.PPOAgent = _orig_agent


def self_check():
    """Shapes that match are copied, others stay fresh."""
    import tempfile
    a, b = ppo.ActorCriticNetwork(10, 3), ppo.ActorCriticNetwork(12, 3)
    with tempfile.TemporaryDirectory() as d:
        torch.save(a.state_dict(), Path(d) / "m.pt")
        info = inherit(b, Path(d) / "m.pt")
    assert "shared.0.weight" in info["fresh"] and "shared.2.weight" in info["copied"] and "actor.weight" in info["copied"]
    assert torch.equal(a.shared[2].weight, b.shared[2].weight)


if __name__ == "__main__":
    self_check()
    argv = sys.argv[1:]
    src = None
    if "--gen0-from" in argv:
        i = argv.index("--gen0-from"); src = Path(argv[i + 1]); del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv
    args = evolve.parse_args()
    if src is not None and not (Path(args.out) / "gen_00").exists():
        shutil.copytree(src / "gen_00", Path(args.out) / "gen_00")  # same bodies, same brains: evolve.py resumes them
    evolve.train_agent = train_agent_inherit
    if args.reval_only:
        sys.exit("reval-only: use evolve.py directly")
    evolve.run_evolution(args)
