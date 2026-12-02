"""PPO with continuous actions (Gaussian policy), adapted from the course PPO (TD6).

Lines marked `# CHANGED` / `# ADDED` differ from the TD6 version (discrete actions, LunarLander).
Contents: ActorCriticNetwork, PPOAgent, to_env_action, RunningMeanStd, ROBOTS / load_body / make_env (EvoGym
bodies), make_vec_env, train_agent, test_agent.
Training runs n_envs copies of the environment in parallel (buffers are (T, n_envs)).

Command line (see `python ppo.py --help`):
    caffeinate -i python ppo.py --env Pendulum-v1 --steps 200000 --vectorization sync \\
        --norm-reward --seed 31 --out runs/pendulum_norm_s31
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class ActorCriticNetwork(nn.Module):
    log_std_max = None  # ADDED: set by train_agent(log_std_max=...); None = no cap (default, unchanged behaviour)

    def __init__(self, state_size, action_size, hidden_size=128, separate_critic=False, log_std_init=0.0):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_size)      # CHANGED: mean μ of a Gaussian, no softmax
        self.critic = nn.Linear(hidden_size, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), float(log_std_init)))  # ADDED: learned log σ (state-independent); 4d: start value
        # ADDED (step 4b): observation statistics, saved in model.pt with the weights. obs_count = 0 -> no normalisation.
        self.register_buffer("obs_mean", torch.zeros(state_size))
        self.register_buffer("obs_var", torch.ones(state_size))
        self.register_buffer("obs_count", torch.zeros(()))
        # ADDED (step 4c): optional separate trunk for the critic (created last, so the default network is unchanged)
        self.critic_shared = self._critic_trunk(state_size, hidden_size) if separate_critic else None

    @staticmethod
    def _critic_trunk(state_size, hidden_size):
        return nn.Sequential(nn.Linear(state_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size), nn.Tanh())

    def set_obs_stats(self, rms):
        """ADDED: copy a RunningMeanStd into the buffers (turns observation normalisation on)."""
        self.obs_mean.copy_(torch.as_tensor(rms.mean))
        self.obs_var.copy_(torch.as_tensor(rms.var))
        self.obs_count.fill_(rms.count)

    def load_state_dict(self, state_dict, strict=True):
        """ADDED: model.pt files saved before step 4b have no obs_* buffers -> keep them at 'no normalisation'."""
        state_dict = dict(state_dict)
        if self.critic_shared is None and "critic_shared.0.weight" in state_dict:
            # ADDED (4c): a model trained with --separate-critic. shortcut: inference only (the optimizer does not see this trunk)
            w = state_dict["critic_shared.0.weight"]
            self.critic_shared = self._critic_trunk(w.shape[1], w.shape[0]).to(w.device)
        for k, v in self.state_dict().items():
            if k.startswith("obs_"):
                state_dict.setdefault(k, v)
        return super().load_state_dict(state_dict, strict)

    def forward(self, x):
        if self.obs_count > 0:  # ADDED: x -> (x - mean) / std, clipped as in SB3's VecNormalize
            x = torch.clamp((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-8), -10.0, 10.0)
        features = self.shared(x)
        mean = self.actor(features)
        state_value = self.critic(features if self.critic_shared is None else self.critic_shared(x))  # CHANGED (4c)
        # The optional cap on log σ (log_std_max) is applied to the parameter after each optimizer step
        # (PPOAgent.cap_log_std), not here: a clamp in forward has zero gradient at the cap, which froze σ at 1.
        return mean, self.log_std.expand_as(mean), state_value  # CHANGED: (μ, log σ, V) instead of (probs, V)


class PPOAgent:
    def __init__(
        self, lr=3e-4, gamma=0.99, state_size=3, action_size=1,
        gae_lambda=0.95, entropy_beta=0.0, clip_epsilon=0.2, ppo_epochs=10, batch_size=64, separate_critic=False, log_std_init=0.0
    ):
        # Hyperparameters
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.entropy_beta = entropy_beta
        self.clip_epsilon = clip_epsilon
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size

        # Environment parameters
        self.state_size = state_size
        self.action_size = action_size  # CHANGED: number of action dimensions (was n_actions)

        # Tiny MLP: CPU is faster than MPS on a Mac
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Using device: {self.device}")

        self.network = ActorCriticNetwork(state_size, action_size, separate_critic=separate_critic,
                                           log_std_init=log_std_init).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.reset_memory()

    def reset_memory(self):
        """Clear rollout buffers."""
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.log_probs = []

    def cap_log_std(self):
        """ADDED: keep log σ <= network.log_std_max by projecting the parameter (gradients still flow below the cap).
        Actions are clipped to [-1, 1], so a larger σ only adds noise and makes the trained behaviour drift away
        from the mean action used at test time (seen with entropy + curiosity)."""
        if self.network.log_std_max is not None:
            with torch.no_grad():
                self.network.log_std.clamp_(max=self.network.log_std_max)

    def get_dist(self, states):
        """ADDED: Gaussian policy distribution and state values for a batch of states."""
        mean, log_std, value = self.network(states)
        return torch.distributions.Normal(mean, log_std.exp()), value

    def choose_action(self, states):
        """Sample one action per parallel env. states: (n_envs, state_size)."""
        state_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)  # CHANGED: batch of envs
        with torch.no_grad():
            dist, value = self.get_dist(state_tensor)    # CHANGED: Normal instead of Categorical
        action = dist.sample()                            # (n_envs, action_size)
        log_prob = dist.log_prob(action).sum(-1)          # CHANGED: sum over independent action dims -> (n_envs,)
        return action.cpu().numpy(), value.squeeze(-1).cpu().numpy(), log_prob.cpu().numpy()

    def get_value(self, states):
        """ADDED: V(s) for a batch of states (bootstrapping), shape (n_envs,)."""
        with torch.no_grad():
            return self.network(torch.as_tensor(states, dtype=torch.float32, device=self.device))[2].squeeze(-1).cpu().numpy()

    def store(self, state, action, reward, value, done, log_prob):
        """Store one step of all parallel envs (arrays of length n_envs).

        done marks termination OR time-limit truncation; the training loop adds the
        bootstrap value to time-limit rewards.
        """
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.log_probs.append(log_prob)

    def compute_gae(self, next_value):
        """Compute returns and advantages with GAE: same recursion as TD6, on (T, n_envs) arrays."""
        rewards = np.array(self.rewards, dtype=np.float32)                 # (T, n_envs)
        values = np.array(self.values + [next_value], dtype=np.float32)    # (T+1, n_envs)
        dones = np.array(self.dones, dtype=np.float32)                     # (T, n_envs)

        T = len(rewards)
        returns = np.zeros_like(rewards)
        advantages = np.zeros_like(rewards)

        gae = np.zeros(rewards.shape[1:], dtype=np.float32)  # CHANGED: one running GAE per env
        for t in reversed(range(T)):
            delta = rewards[t] + self.gamma * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return returns, advantages

    def update(self, next_value, extra_advantages=None):
        """Perform one PPO update step. ADDED: extra_advantages (T, n_envs), e.g. the curiosity advantages of
        RND's own value head, added to the task advantages (the critic still learns task returns only)."""
        if len(self.states) == 0:
            return {"actor_loss": 0.0, "critic_loss": 0.0}

        returns, advantages = self.compute_gae(next_value)
        if extra_advantages is not None:
            advantages = advantages + extra_advantages

        def flat(x):
            """ADDED: (T, n_envs, ...) -> (T * n_envs, ...); after this, the update is the TD6 one."""
            x = np.asarray(x, dtype=np.float32)
            return torch.as_tensor(x.reshape(-1, *x.shape[2:]), device=self.device)

        states = flat(self.states)            # (N, state_size)
        actions = flat(self.actions)          # CHANGED: (N, action_size) floats
        returns = flat(returns)               # (N,)
        advantages = flat(advantages)         # (N,)
        old_log_probs = flat(self.log_probs)  # (N,)

        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_actor_loss = 0
        total_critic_loss = 0
        updates = 0

        for _ in range(self.ppo_epochs):
            indices = torch.randperm(len(states))
            for start in range(0, len(states), self.batch_size):
                idx = indices[start:start + self.batch_size]

                batch_states = states[idx]
                batch_actions = actions[idx]
                batch_old_log_probs = old_log_probs[idx]
                batch_returns = returns[idx]
                batch_advantages = advantages[idx]

                dist, values = self.get_dist(batch_states)               # CHANGED: Normal
                log_probs = dist.log_prob(batch_actions).sum(-1)         # CHANGED: sum over action dims
                entropy = dist.entropy().sum(-1).mean()                  # CHANGED: sum over action dims

                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = F.mse_loss(values.squeeze(-1), batch_returns)

                loss = actor_loss + 0.5 * critic_loss - self.entropy_beta * entropy

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
                self.cap_log_std()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                updates += 1

        self.reset_memory()

        return {
            'actor_loss': total_actor_loss / updates,
            'critic_loss': total_critic_loss / updates
        }


def to_env_action(action, action_space):
    """ADDED: map a policy action in [-1, 1] to [low, high] of the environment."""
    a = np.clip(action, -1.0, 1.0)
    return action_space.low + (a + 1.0) * 0.5 * (action_space.high - action_space.low)


class RunningMeanStd:
    """ADDED: running mean / variance (parallel update formula)."""
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, *np.shape(self.mean))
        batch_mean, batch_var, batch_count = x.mean(0), x.var(0), x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total
        self.var = (self.var * self.count + batch_var * batch_count
                    + delta ** 2 * self.count * batch_count / total) / total
        self.count = total


class RND:
    """ADDED: curiosity bonus, Random Network Distillation (Burda et al. 2018). A predictor learns to copy a frozen
    random network; its error stays high on states the agent rarely reaches, whatever the task or terrain.
    Default: episodic bonus mixed into the task reward (simple version). With nonepisodic=True (paper version):
    curiosity has its own value head and its returns run across episode ends."""

    def __init__(self, state_size, lr=1e-4, out_size=64):
        def mlp(out=out_size):
            return nn.Sequential(nn.Linear(state_size, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                 nn.Linear(128, out))
        self.target, self.predictor = mlp(), mlp()
        self.target.requires_grad_(False)
        self.optimizer = optim.Adam(self.predictor.parameters(), lr=lr)
        self.obs_rms, self.err_rms = RunningMeanStd(shape=(state_size,)), RunningMeanStd()
        self.value = mlp(1)  # curiosity value head (paper version only)
        self.value_optimizer = optim.Adam(self.value.parameters(), lr=3e-4)

    def advantages(self, rewards, states, last_state, gamma=0.99, lam=0.95, epochs=4, batch_size=256):
        """Paper version: GAE of the curiosity rewards (T, n_envs) with NO episode cut, then fit the value head
        on those returns. Returns the curiosity advantages (T, n_envs)."""
        x = self._norm(states.reshape(-1, states.shape[-1]))
        with torch.no_grad():
            v = self.value(x).squeeze(-1).numpy().reshape(rewards.shape)
            v_last = self.value(self._norm(last_state)).squeeze(-1).numpy()
        adv, gae = np.zeros_like(rewards), np.zeros(rewards.shape[1])
        for t in reversed(range(len(rewards))):
            v_next = v[t + 1] if t + 1 < len(rewards) else v_last
            gae = rewards[t] + gamma * v_next - v[t] + gamma * lam * gae
            adv[t] = gae
        target = torch.as_tensor((adv + v).reshape(-1), dtype=torch.float32)
        for _ in range(epochs):
            for idx in torch.randperm(len(x)).split(batch_size):
                loss = F.mse_loss(self.value(x[idx]).squeeze(-1), target[idx])
                self.value_optimizer.zero_grad()
                loss.backward()
                self.value_optimizer.step()
        return adv

    def _norm(self, states):
        z = (states - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return torch.as_tensor(np.clip(z, -5.0, 5.0), dtype=torch.float32)

    def bonus(self, states, center=True):
        """Novelty of each state divided by its running std. center=True also removes the mean, so ending an
        episode early is not penalised (episodic version); the non-episodic version does not need it."""
        self.obs_rms.update(states)
        with torch.no_grad():
            x = self._norm(states)
            err = ((self.predictor(x) - self.target(x)) ** 2).mean(1).numpy()
        self.err_rms.update(err)
        return (err - (self.err_rms.mean if center else 0.0)) / np.sqrt(self.err_rms.var + 1e-8)

    def train(self, states, batch_size=256):
        """One pass of the predictor over a rollout; returns the mean prediction error."""
        x = self._norm(states.reshape(-1, states.shape[-1]))
        losses = []
        for idx in torch.randperm(len(x)).split(batch_size):
            loss = ((self.predictor(x[idx]) - self.target(x[idx])) ** 2).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses))


# Hand-designed EvoGym bodies. Voxels: 0 empty, 1 rigid, 2 soft, 3 horizontal actuator, 4 vertical actuator.
ROBOTS = {
    "walker": [[1, 1, 1, 1, 1],
               [3, 3, 3, 3, 3],
               [3, 3, 0, 3, 3],
               [4, 4, 0, 4, 4],
               [4, 4, 0, 4, 4]],
}


def load_body(robot):
    """ADDED: a body from its name in ROBOTS or from a JSON file containing a 2D list of voxels."""
    if robot in ROBOTS:
        return np.array(ROBOTS[robot])
    return np.array(json.loads(Path(robot).read_text()))


def make_env(env_id, env_kwargs=None, render_mode=None):
    """ADDED: one env. EvoGym envs (env_kwargs with a 'body') are registered by importing evogym.envs,
    which must happen inside each worker process too (otherwise 'Walker-v0 not found')."""
    env_kwargs = dict(env_kwargs or {})
    climb_bonus = env_kwargs.pop("climb_bonus", 0.0)
    if "body" in env_kwargs:
        import evogym.envs  # noqa: F401  registers the EvoGym tasks
        from evogym import get_full_connectivity
        env_kwargs["body"] = np.asarray(env_kwargs["body"])
        env_kwargs.setdefault("connections", get_full_connectivity(env_kwargs["body"]))
    env = gym.make(env_id, render_mode=render_mode, **env_kwargs)
    return ClimbBonus(env, climb_bonus) if climb_bonus else env


class ClimbBonus(gym.Wrapper):
    """ADDED (training only): + coef × Δh of the robot's centre of mass at each step (potential-based shaping:
    going up pays, going down costs, bouncing in place nets zero). EvoGym stairs reward only Δx, so lifting
    onto a step earns nothing until the robot is past it."""

    def __init__(self, env, coef):
        super().__init__(env)
        self.coef = coef

    def _height(self):
        sim = self.env.unwrapped
        return float(np.mean(sim.object_pos_at_time(sim.get_time(), "robot")[1]))

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.h = self._height()
        return out

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        h = self._height()
        info["task_reward"] = reward
        reward += self.coef * (h - self.h)
        self.h = h
        return obs, reward, terminated, truncated, info


def make_vec_env(env_id, n_envs, vectorization="async", env_kwargs=None):
    """ADDED: n copies of the env. 'async' = one process per env (slow envs like EvoGym),
    'sync' = all in this process (fast envs like Pendulum, where process overhead dominates).
    SAME_STEP autoreset: a finished env restarts in the same step() call and its last
    observation is returned in info["final_obs"]."""
    vec_cls = gym.vector.AsyncVectorEnv if vectorization == "async" else gym.vector.SyncVectorEnv
    return vec_cls([lambda: make_env(env_id, env_kwargs) for _ in range(n_envs)],
                   autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def train_agent(total_steps=200_000, update_freq=2048, env_id="Pendulum-v1",
                lr=3e-4, gamma=0.99, gae_lambda=0.95, entropy_beta=0.0,
                clip_epsilon=0.2, ppo_epochs=10, batch_size=64, seed=31,
                norm_reward=False, norm_obs=False, separate_critic=False, log_std_init=0.0, n_envs=8, vectorization="async", verbose=True,
                out_dir=None, save_every=25, env_kwargs=None, rnd_coef=0.0, rnd_nonepisodic=False,
                anneal_explore=False, log_std_max=None, keep_steps=()):
    """Train a PPO agent on n_envs parallel copies of the env.

    CHANGED vs TD6: the loop counts env steps (total_steps) instead of episodes, because the
    parallel envs finish their episodes at different times. Each rollout = update_freq
    transitions in total (update_freq // n_envs steps of every env), then one PPO update.
    If out_dir is given, logs and weights are saved there every `save_every` updates and at the end,
    plus a frozen copy model_<N>.pt once N steps are reached, for each N in keep_steps.
    """
    if total_steps < 1 or update_freq < n_envs:
        raise ValueError("total_steps must be positive and update_freq >= n_envs.")

    np.random.seed(seed)
    torch.manual_seed(seed)

    envs = make_vec_env(env_id, n_envs, vectorization, env_kwargs)
    action_space = envs.single_action_space
    state_size = envs.single_observation_space.shape[0]
    action_size = action_space.shape[0]   # CHANGED: continuous action dimensions
    if verbose:
        print(f"State size: {state_size}, Action size: {action_size}, bounds {action_space.low}..{action_space.high}, "
              f"{n_envs} envs ({vectorization})")

    agent = PPOAgent(state_size=state_size, action_size=action_size, lr=lr, gamma=gamma,
                     gae_lambda=gae_lambda, entropy_beta=entropy_beta, clip_epsilon=clip_epsilon,
                     ppo_epochs=ppo_epochs, batch_size=batch_size, separate_critic=separate_critic,
                     log_std_init=log_std_init)
    agent.network.log_std_max = log_std_max
    agent.cap_log_std()  # a log_std_init above the cap starts at the cap

    rewards_history, actor_loss_history, critic_loss_history = [], [], []
    std_history = []  # ADDED: policy σ after each update (exploration should shrink)

    reward_rms = RunningMeanStd() if norm_reward else None  # ADDED: std of the discounted return (shared)
    obs_rms = RunningMeanStd(shape=(state_size,)) if norm_obs else None  # ADDED (4b): observation statistics
    rnd = RND(state_size) if rnd_coef else None                          # ADDED: curiosity bonus
    disc_return = np.zeros(n_envs)                          # one discounted return per env
    ep_reward = np.zeros(n_envs)                            # raw episode return per env
    ep_length = np.zeros(n_envs, dtype=int)                 # ADDED: steps per episode (< limit = goal reached on EvoGym)
    length_history = []

    rollout_steps = update_freq // n_envs
    state, _ = envs.reset(seed=seed)  # env i is seeded with seed + i
    steps, next_log = 0, 50
    update_log, t0 = [], time.perf_counter()  # ADDED: one row per PPO update (saved as log.csv)
    pending = sorted(keep_steps) if out_dir else []  # ADDED: steps at which to keep a copy of the weights
    if pending:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    while steps < total_steps:
        # ADDED: anneal_explore -> full exploration for the first half, then entropy and curiosity fall linearly to 0
        scale = float(np.clip(2.0 - 2.0 * steps / total_steps, 0.0, 1.0)) if anneal_explore else 1.0
        agent.entropy_beta, rnd_now = entropy_beta * scale, rnd_coef * scale
        int_rewards = []
        for _ in range(rollout_steps):
            action, value, log_prob = agent.choose_action(state)
            next_state, reward, terminated, truncated, info = envs.step(to_env_action(action, action_space))  # CHANGED
            done = terminated | truncated

            # ADDED: reward normalisation (training signal only; ep_reward below stays raw)
            stored_reward = reward.astype(np.float64)
            if reward_rms is not None:
                disc_return = disc_return * agent.gamma + reward
                reward_rms.update(disc_return)
                stored_reward = reward / np.sqrt(reward_rms.var + 1e-8)
                disc_return[done] = 0.0

            if rnd is not None:  # ADDED: novelty of the state reached (its real last obs if the episode ended)
                reached = next_state.copy()
                if done.any():
                    reached[done] = np.stack(info["final_obs"][done])
                if rnd_nonepisodic:
                    int_rewards.append(rnd.bonus(reached, center=False))
                else:
                    stored_reward = stored_reward + rnd_now * rnd.bonus(reached)

            # Bootstrap a time limit from the episode's real last observation (info["final_obs"]),
            # not from next_state, which is already the first observation of the next episode.
            cut = truncated & ~terminated
            if cut.any():
                final_obs = np.stack(info["final_obs"][cut])
                stored_reward[cut] += agent.gamma * agent.get_value(final_obs)
            agent.store(state, action, stored_reward, value, done, log_prob)  # unclipped action stored

            ep_reward += reward
            ep_length += 1
            for i in np.flatnonzero(done):
                rewards_history.append(ep_reward[i])
                length_history.append(int(ep_length[i]))
                ep_reward[i], ep_length[i] = 0.0, 0
            state = next_state
            steps += n_envs

        rollout_states = np.asarray(agent.states)      # (T, n_envs, state_size), before update() clears the buffers
        extra_adv = (rnd_now * rnd.advantages(np.asarray(int_rewards), rollout_states, state)
                     if rnd is not None and rnd_nonepisodic else None)
        losses = agent.update(agent.get_value(state), extra_adv)  # GAE masks envs whose episode just ended
        if obs_rms is not None:
            # ADDED (4b): new stats only after the update, so a rollout and its update see the same normalisation
            obs_rms.update(rollout_states)
            agent.network.set_obs_stats(obs_rms)
        rnd_loss = rnd.train(rollout_states) if rnd is not None else np.nan
        actor_loss_history.append(losses["actor_loss"])
        critic_loss_history.append(losses["critic_loss"])
        std_history.append(agent.network.log_std.exp().mean().item())  # σ (already within the optional cap)
        update_log.append({"steps": steps, "episodes": len(rewards_history),
                           "avg100": float(np.mean(rewards_history[-100:])) if rewards_history else np.nan,
                           "actor_loss": losses["actor_loss"], "critic_loss": losses["critic_loss"],
                           "sigma": std_history[-1], "rnd_loss": rnd_loss,
                           "time_s": round(time.perf_counter() - t0, 1)})
        if out_dir and len(update_log) % save_every == 0:
            save_run(out_dir, agent, update_log, rewards_history, length_history)  # checkpoint: a crash keeps the progress
        while pending and steps >= pending[0]:  # ADDED: frozen copies to show learning progress
            torch.save(agent.network.state_dict(), Path(out_dir) / f"model_{pending.pop(0)}.pt")

        if verbose and len(rewards_history) >= next_log:
            print(f"Steps {steps:>8,} | Ep {len(rewards_history)}: Avg100 = {np.mean(rewards_history[-100:]):.1f}, "
                  f"sigma = {std_history[-1]:.3f}")
            next_log += 50

    envs.close()
    if out_dir:
        save_run(out_dir, agent, update_log, rewards_history, length_history)
    if verbose:
        print("Training complete!")
    return agent, rewards_history, actor_loss_history, critic_loss_history, std_history


def save_run(out_dir, agent, update_log, rewards_history, length_history=None):
    """ADDED: write log.csv (per update), episodes.csv (return and length per episode) and model.pt (network weights)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(update_log).to_csv(out / "log.csv", index=False)
    episodes = {"episode_return": rewards_history}
    if length_history is not None:
        episodes["length"] = length_history  # ADDED: episode length in steps
    pd.DataFrame(episodes).to_csv(out / "episodes.csv", index=False)
    torch.save(agent.network.state_dict(), out / "model.pt")


def test_agent(agent, env_id="Pendulum-v1", episodes=5, seed=0, env_kwargs=None, gif_path=None):
    """Run a trained PPO agent in test mode: action = mean μ (CHANGED: was argmax).
    ADDED: env_kwargs (EvoGym body) and gif_path (GIF of the first episode, default env renderer)."""
    env = make_env(env_id, env_kwargs, render_mode="rgb_array" if gif_path else None)
    totals, frames = [], []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        done, total_r = False, 0.0
        while not done:
            s_t = torch.as_tensor(state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                mean, _, _ = agent.network(s_t)
            state, r, terminated, truncated, _ = env.step(to_env_action(mean.squeeze(0).cpu().numpy(), env.action_space))
            done = terminated or truncated
            total_r += r
            if gif_path and ep == 0 and len(frames) < 500:
                frames.append(env.render()[::2, ::2])  # half resolution keeps the GIF small
        totals.append(total_r)
        print(f"Test Episode {ep+1}: {total_r:.2f}")
    env.close()
    if gif_path:
        import imageio
        imageio.mimsave(gif_path, frames[::2], duration=1 / 25, loop=0)
    return totals


def parse_args():
    p = argparse.ArgumentParser(description="Train continuous-action PPO (course TD6 defaults).")
    p.add_argument("--env", default="Pendulum-v1", help="Gymnasium env id")
    p.add_argument("--steps", type=int, default=200_000, help="total env steps (all envs together)")
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--vectorization", choices=["sync", "async"], default="async",
                   help="sync for fast envs (Pendulum), async for slow ones (EvoGym)")
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--entropy-beta", type=float, default=0.0)
    p.add_argument("--clip-epsilon", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--update-freq", type=int, default=2048, help="transitions per PPO update")
    p.add_argument("--robot", default=None,
                   help="EvoGym body: a name from ROBOTS (e.g. walker) or a JSON file with a 2D voxel list")
    p.add_argument("--norm-reward", action="store_true", help="optimisation: reward normalisation")
    p.add_argument("--norm-obs", action="store_true", help="optimisation: observation normalisation (inside the network)")
    p.add_argument("--separate-critic", action="store_true", help="optimisation: actor and critic without a shared trunk")
    p.add_argument("--log-std-init", type=float, default=0.0, help="optimisation: initial log σ (0 -> σ=1, -0.69 -> σ=0.5)")
    p.add_argument("--log-std-max", type=float, default=None, help="cap on log σ (0 -> σ <= 1); default: no cap")
    p.add_argument("--climb-bonus", type=float, default=0.0,
                   help="training only: + coef × height change of the robot at each step (EvoGym stairs reward only Δx)")
    p.add_argument("--rnd-coef", type=float, default=0.0,
                   help="curiosity: + coef × RND novelty (standardised) of each state reached; 0 = off")
    p.add_argument("--rnd-nonepisodic", action="store_true",
                   help="paper version of RND: own value head, curiosity returns not cut at episode ends")
    p.add_argument("--anneal-explore", action="store_true",
                   help="entropy and curiosity fall linearly to 0 over the second half of training")
    p.add_argument("--keep-steps", type=int, nargs="*", default=[],
                   help="also save model_<N>.pt once N steps are reached (to show learning progress)")
    p.add_argument("--out", required=True, help="output folder, e.g. runs/pendulum_norm_s31")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env_kwargs = {"body": load_body(args.robot)} if args.robot else None
    if args.climb_bonus:
        env_kwargs = {**(env_kwargs or {}), "climb_bonus": args.climb_bonus}
    config = {**vars(args), "body": env_kwargs["body"].tolist() if env_kwargs else None}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    torch.set_num_threads(1)  # tiny network; leave the cores to the env processes

    agent, rewards, *_ = train_agent(
        total_steps=args.steps, update_freq=args.update_freq, env_id=args.env, lr=args.lr,
        gamma=args.gamma, gae_lambda=args.gae_lambda, entropy_beta=args.entropy_beta,
        clip_epsilon=args.clip_epsilon, ppo_epochs=args.ppo_epochs, batch_size=args.batch_size,
        seed=args.seed, norm_reward=args.norm_reward, norm_obs=args.norm_obs, separate_critic=args.separate_critic, log_std_init=args.log_std_init, n_envs=args.n_envs,
        vectorization=args.vectorization, out_dir=out, env_kwargs=env_kwargs, rnd_coef=args.rnd_coef,
        rnd_nonepisodic=args.rnd_nonepisodic, anneal_explore=args.anneal_explore, log_std_max=args.log_std_max,
        keep_steps=args.keep_steps)
    print(f"Final avg (last 100 episodes): {np.mean(rewards[-100:]):.2f} | saved to {out}/")
