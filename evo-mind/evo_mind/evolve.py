"""
Fast GPU-Vectorized OpenAI-ES (Antithetic + CRN + Centered Rank + Adam)
for evolving evo-mind 4-in-1 plastic micro-brains and frozen-weight negative control.
Target runtime: < 60 seconds per run on RTX 4060 8GB.
"""
from __future__ import annotations
import os
import time
import torch
from evo_mind.env import HighVolatilityTMazeEnv, make_cue_pools
from evo_mind.brain import EvoMicroBrain


def centered_rank(fitness: torch.Tensor) -> torch.Tensor:
    n = fitness.numel()
    ranks = torch.empty_like(fitness)
    order = torch.argsort(fitness)
    ranks[order] = torch.linspace(-0.5, 0.5, n, device=fitness.device)
    return ranks


@torch.no_grad()
def rollout_batch(
    brain: EvoMicroBrain,
    env: HighVolatilityTMazeEnv,
    thetas: torch.Tensor,
    env_seed: int,
    shared_pairs: bool = True,
    reset_hidden_per_trial: bool = True,
) -> tuple[torch.Tensor, dict]:
    B = thetas.shape[0]
    params = brain.unpack_batch(thetas)
    state = brain.init_state(B)
    obs = env.reset(env_seed=env_seed, shared_pairs=shared_pairs)

    prev_outcome_reward = torch.zeros(B, device=brain.device)
    prev_is_outcome = torch.zeros(B, dtype=torch.bool, device=brain.device)
    prev_new_trial = torch.zeros(B, dtype=torch.bool, device=brain.device)

    total_food = torch.zeros(B, device=brain.device)
    total_poison = torch.zeros(B, device=brain.device)
    pauses_conf = torch.zeros(B, device=brain.device)
    pauses_std = torch.zeros(B, device=brain.device)
    trials_conf = torch.zeros(B, device=brain.device)
    trials_std = torch.zeros(B, device=brain.device)
    alive_steps = torch.zeros(B, device=brain.device)

    for _ in range(env.max_steps):
        actions, _, _ = brain.step(
            params,
            state,
            obs,
            mod_reward=prev_outcome_reward,
            is_outcome_mask=prev_is_outcome,
            reset_hidden_mask=prev_new_trial if reset_hidden_per_trial else None,
        )
        obs, _, done, info = env.step(actions)
        alive_steps += env.alive.float()
        total_food += info["chose_food"].float()
        total_poison += info["chose_poison"].float()
        pauses_conf += (info["act_pause"] & info["was_conflict"]).float()
        pauses_std += (info["act_pause"] & info["was_standard"]).float()
        done_trial = info["act_commit"] | info["act_abort"]
        trials_conf += (done_trial & info["was_conflict"]).float()
        trials_std += (done_trial & info["was_standard"]).float()

        prev_is_outcome = info["is_outcome_now"]
        prev_outcome_reward = env.last_reward.clone()
        prev_new_trial = info["new_trial_started"]
        if done:
            break

    fitness = env.cum_energy_gain
    stats = {
        "mean_energy_gain": float(env.cum_energy_gain.mean().item()),
        "mean_alive_steps": float(alive_steps.mean().item()),
        "acc": float((total_food.sum() / (total_food.sum() + total_poison.sum() + 1e-6)).item()),
        "pause_conf_rate": float((pauses_conf.sum() / (trials_conf.sum() + 1e-6)).item()),
        "pause_std_rate": float((pauses_std.sum() / (trials_std.sum() + 1e-6)).item()),
    }
    return fitness, stats


def train_es(
    name: str,
    plastic_enabled: bool = True,
    vte_enabled: bool = True,
    generations: int = 120,
    pop_size: int = 256,
    lr: float = 0.05,
    sigma_init: float = 0.10,
    sigma_min: float = 0.025,
    weight_decay: float = 0.002,
    seed: int = 42,
    reset_hidden_per_trial: bool = True,
    out_dir: str = "results",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    cue_train, _ = make_cue_pools(seed=42, device=device)

    brain = EvoMicroBrain(device=device, plastic_enabled=plastic_enabled, vte_enabled=vte_enabled)
    env = HighVolatilityTMazeEnv(
        batch_size=pop_size, cue_pool=cue_train, max_trials=40,
        min_swap_trials=5, max_swap_trials=8, device=device,
    )

    theta = brain.init_genome(seed=seed)
    m = torch.zeros_like(theta)
    v = torch.zeros_like(theta)
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    half = pop_size // 2
    rng = torch.Generator(device=device).manual_seed(seed + 1000)

    best_theta = theta.clone()
    best_eval = -1e9
    history = []
    t0 = time.perf_counter()

    for gen in range(1, generations + 1):
        sigma = max(sigma_min, sigma_init * (0.992 ** gen))
        noise = torch.randn(half, brain.total_params, generator=rng, device=device)
        thetas = torch.empty(pop_size, brain.total_params, device=device)
        thetas[0::2] = theta.unsqueeze(0) + sigma * noise
        thetas[1::2] = theta.unsqueeze(0) - sigma * noise

        fitness, st = rollout_batch(
            brain, env, thetas, env_seed=seed * 10000 + gen,
            shared_pairs=True, reset_hidden_per_trial=reset_hidden_per_trial,
        )

        ranked = centered_rank(fitness)
        grad = ((ranked[0::2] - ranked[1::2]).unsqueeze(-1) * noise).mean(dim=0) / sigma
        grad = grad - weight_decay * theta

        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * (grad * grad)
        m_hat = m / (1.0 - beta1 ** gen)
        v_hat = v / (1.0 - beta2 ** gen)
        theta = theta + lr * m_hat / (torch.sqrt(v_hat) + eps_adam)

        if st["mean_energy_gain"] > best_eval:
            best_eval = st["mean_energy_gain"]
            best_theta = theta.clone()

        if gen % 5 == 0 or gen == 1 or gen == generations:
            elapsed = time.perf_counter() - t0
            rec = {
                "gen": gen,
                "elapsed_s": round(elapsed, 2),
                "mean_energy_gain": round(st["mean_energy_gain"], 2),
                "acc": round(st["acc"], 4),
                "alive_steps": round(st["mean_alive_steps"], 1),
                "pause_conf": round(st["pause_conf_rate"], 3),
                "pause_std": round(st["pause_std_rate"], 3),
                "sigma": round(sigma, 4),
            }
            history.append(rec)
            print(
                f"[{name}] gen={gen:3d}/{generations} ({elapsed:5.1f}s) "
                f"gain={rec['mean_energy_gain']:7.2f} acc={rec['acc']:.3f} "
                f"alive={rec['alive_steps']:5.1f} pause(C/S)={rec['pause_conf']:.2f}/{rec['pause_std']:.2f}",
                flush=True,
            )

    ckpt_path = os.path.join(out_dir, f"{name}_seed{seed}.pt")
    torch.save(
        {
            "name": name,
            "seed": seed,
            "plastic_enabled": plastic_enabled,
            "vte_enabled": vte_enabled,
            "reset_hidden_per_trial": reset_hidden_per_trial,
            "theta": theta.cpu(),
            "best_theta": best_theta.cpu(),
            "history": history,
        },
        ckpt_path,
    )
    return ckpt_path, history


if __name__ == "__main__":
    print("=== Training 4-in-1 evo-mind v0.4 Champion (plastic=True, vte=True, fixed 40 trials) ===", flush=True)
    train_es("evo_mind_full", plastic_enabled=True, vte_enabled=True, generations=30, pop_size=512, lr=0.06, sigma_init=0.10, seed=42)
    print("=== Training Frozen Negative Control (plastic=False, fixed 40 trials) ===", flush=True)
    train_es("frozen_control", plastic_enabled=False, vte_enabled=True, generations=15, pop_size=512, lr=0.06, sigma_init=0.10, seed=42)
    from evo_mind.evaluate import run_full_audit
    run_full_audit()
