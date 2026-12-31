"""
Locked 3-Gate Falsification & Ablation Harness for evo-mind.
Evaluates exclusively on the strictly held-out unseen K_test=16 cue pool across 128 episodes.
"""
from __future__ import annotations
import json
import math
import os
import torch
from evo_mind.env import HighVolatilityTMazeEnv, make_cue_pools
from evo_mind.brain import EvoMicroBrain


@torch.no_grad()
def evaluate_agent(
    label: str,
    theta: torch.Tensor,
    plastic_enabled: bool = True,
    vte_enabled: bool = True,
    force_no_pause: bool = False,
    sever_vte: bool = False,
    freeze_plasticity: bool = False,
    reset_hidden_per_trial: bool = True,
    n_episodes: int = 128,
    max_trials: int | None = 40,
    max_steps: int = 210,
    eval_seed: int = 99999,
    use_endogenous_conflict: bool = False,
) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, cue_test = make_cue_pools(seed=42, device=device)

    brain = EvoMicroBrain(device=device, plastic_enabled=plastic_enabled, vte_enabled=vte_enabled)
    env = HighVolatilityTMazeEnv(
        batch_size=n_episodes, cue_pool=cue_test, max_steps=max_steps, max_trials=max_trials,
        min_swap_trials=5, max_swap_trials=8, device=device,
    )
    thetas = theta.to(device).unsqueeze(0).expand(n_episodes, -1).contiguous()
    params = brain.unpack_batch(thetas)
    state = brain.init_state(n_episodes)
    obs = env.reset(env_seed=eval_seed, shared_pairs=False)

    prev_outcome_reward = torch.zeros(n_episodes, device=device)
    prev_is_outcome = torch.zeros(n_episodes, dtype=torch.bool, device=device)
    prev_new_trial = torch.zeros(n_episodes, dtype=torch.bool, device=device)

    # Metrics accumulators
    dale_violations = 0
    sat_sum = 0.0
    dead_sum = 0.0
    steps_run = 0

    std_food = 0.0
    std_total = 0.0
    conf_food = 0.0
    conf_total = 0.0
    pause_std_sum = 0.0
    pause_conf_sum = 0.0
    std_trials_seen = 0.0
    conf_trials_seen = 0.0

    # Reversal tracking: accuracy by trials_since_swap k in 0..8 (only after >=1 swap)
    rev_food = torch.zeros(9, device=device)
    rev_total = torch.zeros(9, device=device)
    rev_food_std = torch.zeros(9, device=device)
    rev_total_std = torch.zeros(9, device=device)
    rev_food_conf = torch.zeros(9, device=device)
    rev_total_conf = torch.zeros(9, device=device)
    # Track per-episode TTC (first index after swap with 3 consecutive correct)
    consec_correct = torch.zeros(n_episodes, dtype=torch.long, device=device)
    ttc_recorded = torch.ones(n_episodes, dtype=torch.bool, device=device)  # becomes False on swap
    ttc_list = []
    last_swap_count = torch.zeros(n_episodes, dtype=torch.long, device=device)

    # VTE internal alternation tracking during pauses (compare FM/Act left-right preference across pause steps)
    prev_lr_sign = torch.zeros(n_episodes, device=device)
    had_prev_pause = torch.zeros(n_episodes, dtype=torch.bool, device=device)
    alt_conf_flips = 0.0
    alt_conf_pairs = 0.0
    alt_std_flips = 0.0
    alt_std_pairs = 0.0
    alive_steps = torch.zeros(n_episodes, device=device)

    for _ in range(env.max_steps):
        actions, logits, diag = brain.step(
            params,
            state,
            obs,
            mod_reward=prev_outcome_reward,
            is_outcome_mask=prev_is_outcome,
            force_no_pause=force_no_pause,
            sever_vte=sever_vte,
            freeze_plasticity=freeze_plasticity,
            reset_hidden_mask=prev_new_trial if reset_hidden_per_trial else None,
            use_endogenous_conflict=use_endogenous_conflict,
        )
        dale_violations += brain.verify_dale_law(diag["W_eff"])
        sat_sum += float(diag["sat_frac"].item())
        dead_sum += float(diag["dead_frac"].item())
        steps_run += 1

        # Current left vs right preference sign from logits[0] - logits[1] (driven by M_act + FM)
        lr_sign = torch.sign(logits[:, 0] - logits[:, 1])

        obs, _, done, info = env.step(actions)
        alive_steps += env.alive.float()

        # Pause & alternation metrics
        is_p_conf = info["act_pause"] & info["was_conflict"]
        is_p_std = info["act_pause"] & info["was_standard"]
        pause_conf_sum += float(is_p_conf.sum().item())
        pause_std_sum += float(is_p_std.sum().item())

        flipped = (lr_sign != prev_lr_sign) & (lr_sign != 0) & (prev_lr_sign != 0)
        alt_conf_flips += float((flipped & is_p_conf & had_prev_pause).sum().item())
        alt_conf_pairs += float((is_p_conf & had_prev_pause).sum().item())
        alt_std_flips += float((flipped & is_p_std & had_prev_pause).sum().item())
        alt_std_pairs += float((is_p_std & had_prev_pause).sum().item())

        prev_lr_sign = torch.where(info["act_pause"], lr_sign, prev_lr_sign)
        had_prev_pause = torch.where(info["act_pause"], torch.ones_like(had_prev_pause),
                                     torch.where(info["act_commit"] | info["act_abort"], torch.zeros_like(had_prev_pause), had_prev_pause))

        # Accuracy by trial type
        c_std = info["act_commit"] & info["was_standard"]
        c_conf = info["act_commit"] & info["was_conflict"]
        std_food += float((info["chose_food"] & c_std).sum().item())
        std_total += float(c_std.sum().item())
        conf_food += float((info["chose_food"] & c_conf).sum().item())
        conf_total += float(c_conf.sum().item())
        std_trials_seen += float(((info["act_commit"] | info["act_abort"]) & info["was_standard"]).sum().item())
        conf_trials_seen += float(((info["act_commit"] | info["act_abort"]) & info["was_conflict"]).sum().item())

        # Reversal tracking
        swapped_now = info["total_swaps"] > last_swap_count
        if swapped_now.any():
            ttc_recorded = torch.where(swapped_now, torch.zeros_like(ttc_recorded), ttc_recorded)
            consec_correct = torch.where(swapped_now, torch.zeros_like(consec_correct), consec_correct)
            last_swap_count = info["total_swaps"].clone()

        post_swap = info["total_swaps"] >= 1
        commit_post = info["act_commit"] & post_swap
        if commit_post.any():
            tss = info["trials_since_swap"]
            for k in range(9):
                mk = commit_post & (tss == k)
                if mk.any():
                    rev_food[k] += (info["chose_food"] & mk).float().sum()
                    rev_total[k] += mk.float().sum()
                    mk_s = mk & info["was_standard"]
                    mk_c = mk & info["was_conflict"]
                    rev_food_std[k] += (info["chose_food"] & mk_s).float().sum()
                    rev_total_std[k] += mk_s.float().sum()
                    rev_food_conf[k] += (info["chose_food"] & mk_c).float().sum()
                    rev_total_conf[k] += mk_c.float().sum()

            # Update consecutive correct for TTC
            consec_correct = torch.where(
                commit_post & info["chose_food"], consec_correct + 1,
                torch.where(commit_post & info["chose_poison"], torch.zeros_like(consec_correct), consec_correct),
            )
            reached = (~ttc_recorded) & (consec_correct >= 3)
            if reached.any():
                # TTC = number of trials after swap until 3 consecutive correct (subtract 2 for the streak start)
                vals = (tss[reached] - 2).clamp(min=0).cpu().tolist()
                ttc_list.extend(vals)
                ttc_recorded = ttc_recorded | reached

        prev_is_outcome = info["is_outcome_now"]
        prev_outcome_reward = env.last_reward.clone()
        prev_new_trial = info["new_trial_started"]
        if done:
            break

    rev_acc = [(float(rev_food[k].item() / rev_total[k].item()) if rev_total[k].item() > 0 else None) for k in range(9)]
    rec_3_8_num = float(rev_food[3:9].sum().item())
    rec_3_8_den = float(rev_total[3:9].sum().item())
    rec_3_8 = rec_3_8_num / max(1.0, rec_3_8_den)
    rec_std = float(rev_food_std[3:9].sum().item()) / max(1.0, float(rev_total_std[3:9].sum().item()))
    rec_conf = float(rev_food_conf[3:9].sum().item()) / max(1.0, float(rev_total_conf[3:9].sum().item()))
    active_plastic_edges = len(brain.export_plastic_edges(state, params, batch_idx=0))

    pause_conf = pause_conf_sum / max(1.0, conf_trials_seen)
    pause_std = pause_std_sum / max(1.0, std_trials_seen)
    pause_ratio = pause_conf / max(1e-4, pause_std)

    mean_ttc = (sum(ttc_list) / len(ttc_list)) if ttc_list else 99.0
    med_ttc = sorted(ttc_list)[len(ttc_list) // 2] if ttc_list else 99.0

    return {
        "label": label,
        "mean_energy_gain": round(float(env.cum_energy_gain.mean().item()), 2),
        "survival_rate": round(float(env.alive.float().mean().item()), 4),
        "mean_alive_steps": round(float(alive_steps.mean().item()), 1),
        "std_acc": round(std_food / max(1.0, std_total), 4),
        "conf_acc": round(conf_food / max(1.0, conf_total), 4),
        "overall_acc": round((std_food + conf_food) / max(1.0, std_total + conf_total), 4),
        "pause_conf": round(pause_conf, 3),
        "pause_std": round(pause_std, 3),
        "pause_ratio": round(pause_ratio, 3),
        "alt_conf_rate": round(alt_conf_flips / max(1.0, alt_conf_pairs), 4),
        "alt_std_rate": round(alt_std_flips / max(1.0, alt_std_pairs), 4),
        "rev_swap0_acc": round(rev_acc[0], 4) if rev_acc[0] is not None else None,
        "rev_swap1_acc": round(rev_acc[1], 4) if rev_acc[1] is not None else None,
        "rev_swap2_acc": round(rev_acc[2], 4) if rev_acc[2] is not None else None,
        "rev_recovery_3_8": round(rec_3_8, 4),
        "rev_rec_std": round(rec_std, 4),
        "rev_rec_conf": round(rec_conf, 4),
        "mean_ttc": round(mean_ttc, 2),
        "median_ttc": round(float(med_ttc), 2),
        "ttc_samples": len(ttc_list),
        "dale_violations": int(dale_violations),
        "active_plastic_edges": int(active_plastic_edges),
        "sat_frac": round(sat_sum / max(1, steps_run), 4),
        "dead_frac": round(dead_sum / max(1, steps_run), 4),
    }


def run_full_audit(out_dir: str = "results", seed: int = 42):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full_ckpt = torch.load(os.path.join(out_dir, f"evo_mind_full_seed{seed}.pt"), map_location="cpu", weights_only=False)
    frozen_ckpt = torch.load(os.path.join(out_dir, f"frozen_control_seed{seed}.pt"), map_location="cpu", weights_only=False)
    brain = EvoMicroBrain(device=device)
    prior_theta = brain.init_genome(seed=999).cpu()
    true_rand_theta = torch.randn(brain.total_params, generator=torch.Generator().manual_seed(999)) * 0.10

    champ = full_ckpt["best_theta"]
    frozen = frozen_ckpt["best_theta"]

    rows = [
        evaluate_agent("1_Champion_Intact", champ, plastic_enabled=True, vte_enabled=True, reset_hidden_per_trial=True),
        evaluate_agent("2a_Negative_Gen0Prior", prior_theta, plastic_enabled=True, vte_enabled=True, reset_hidden_per_trial=True),
        evaluate_agent("2b_Negative_TrueRandom", true_rand_theta, plastic_enabled=True, vte_enabled=True, reset_hidden_per_trial=True),
        evaluate_agent("3_Negative_FrozenEvolved", frozen, plastic_enabled=False, vte_enabled=True, reset_hidden_per_trial=True),
        evaluate_agent("4_AblationA_PlasticityFrozen", champ, plastic_enabled=True, vte_enabled=True, freeze_plasticity=True, reset_hidden_per_trial=True),
        evaluate_agent("5_AblationB_VTESevered", champ, plastic_enabled=True, vte_enabled=True, sever_vte=True, reset_hidden_per_trial=True),
        evaluate_agent("6_AblationC_ForcedNoPause", champ, plastic_enabled=True, vte_enabled=True, force_no_pause=True, reset_hidden_per_trial=True),
        evaluate_agent("7_LongHorizon_660NoReset", champ, plastic_enabled=True, vte_enabled=True, reset_hidden_per_trial=False, max_trials=None, max_steps=660),
        evaluate_agent("8_EndogenousConflict_NoObs22", champ, plastic_enabled=True, vte_enabled=True, reset_hidden_per_trial=True, use_endogenous_conflict=True),
    ]

    report = {"seed": seed, "results": rows}
    report_path = os.path.join(out_dir, f"eval_report_seed{seed}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== LOCKED 3-GATE FALSIFICATION AUDIT (UNSEEN K_test=16, 128 EPISODES) ===")
    for r in rows:
        print(
            f"{r['label']:28s} | gain={r['mean_energy_gain']:7.2f} surv={r['survival_rate']:.2f} "
            f"std={r['std_acc']:.3f} conf={r['conf_acc']:.3f} "
            f"rev(0/2/3-8)={r['rev_swap0_acc']}/{r['rev_swap2_acc']}/{r['rev_recovery_3_8']:.3f} "
            f"TTC={r['mean_ttc']:4.1f} P(C/S)={r['pause_conf']:.2f}/{r['pause_std']:.2f} "
            f"altC={r['alt_conf_rate']:.2f} dale_v={r['dale_violations']}"
        )
    return report


if __name__ == "__main__":
    run_full_audit()
