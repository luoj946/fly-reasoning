"""evo-mind v2.2: Online Three-Factor Dopamine-RPE Neuromodulated Dual-Pathway Biological Brain
(v09_48 + v15_128 = 176 Neurons, 232.4 KB <= 256 KB, dale_violations == 0, ZERO Gate Overfitting).

科学复盘 v2.1 的证伪发现 -> 升级至真正抗尺度漂移的生物三因子在线神经调质（Three-Factor Hebbian Eligibility × Dopamine RPE,
Frémaux & Gerstner 2016 + Aston-Jones & Cohen LC-NE 2005）：
1. 为什么 v2.1 的离线 GRPO 16 神经元门控在 uf250 / uf100 / 3-XORSAT 上反不如 Static5050？
   因为离线在小规模 N=30 (T=80) 上训练出的逆温度 tau 过热至 1.95（贪心过拟合），且 z-score 破坏了 v09 与 v15 原生进化出的校准增益。
2. v2.2 彻底抛弃离线门控过拟合与 z-score 失真，改用**纯连续时间三因子多巴胺-RPE 在线神经调质 ODE**（0 离线训练步、0 任务 ID、0 离散时钟）：
   - 保留两通路原生校准 logits：logits_t = tau_t * ((1 - g_t) * la_t + g_t * lb_t)
   - 每步执行动作 a_t 后，依据真实冲突能量变化 ΔE_t = E_{t-1} - E_t（相对近期能量基线的多巴胺预测误差 δ_t），
     结合“哪条通路更支持该动作”的资格迹 e_t = log p_B(a_t) - log p_A(a_t)，在线更新连续调质电位：
       m_t = (1 - λ) * m_{t-1} + η * tanh(δ_t * e_t),   g_t = sigmoid(m_t) ∈ (0, 1)
   - 蓝斑核 LC-NE 停滞去甲肾上腺素增益：tau_t = 1 / (1 + β * stagnation_t) ∈ [0.75, 1.0]（绝不过热 > 1.0，停滞时温和降温探索）。

严格四考场同种子冻结盲测（对比 v09 单体 / v15 单体 / Native_Static5050 消融 / v2.2 Dopamine-RPE）：
- Arena A: 官方 UBC SATLIB uf250-1065 (2^250, 64 题, T=1500)
- Arena B: 官方 UBC SATLIB uf100-430 (100 题, T=800)
- Arena C: 3-XORSAT N=20 & N=30 红队奇偶陷阱 (64 题, T=400)
- Arena D: 官方陶哲轩 Magma 4 大最硬 Boss（n=4 Eq543/Eq1571 & n=5 2.98e17 Eq14/Eq543, B=32, T=400）
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F

from rlvr_active_cortical_v13b import make_clause_active_propagator
from rlvr_dendritic_dual_v15 import DendriticDualCorticalBrain128, _make_static_prop
from rlvr_external_satlib_unsat_v12 import (
    load_cnf_folder,
    mutation_injection_audit as sat_mutation_audit,
)
from rlvr_grand_benchmark_v20 import _sat_step_with_unsat
from rlvr_graph_coupled_v13a import (
    build_clause_adj_norm,
    generate_planted_3xorsat,
    xorsat_mutation_audit,
    xorsat_verifier_features,
)
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain
from rlvr_tao_magma_v14 import (
    build_rook_adj_norm,
    compute_all_action_deltas,
    mutation_injection_audit as magma_mutation_audit,
)


@torch.no_grad()
def rollout_sat_or_xor_v22(
    domain: str,
    mode: str,  # "v09", "v15", "static5050", "dopamine_rpe"
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    vars_idx: torch.Tensor,
    signs_or_rhs: torch.Tensor,
    n_vars: int,
    max_steps: int,
    seed: int,
    init_assign: Optional[torch.Tensor] = None,
    rpe_eta: float = 0.25,
    rpe_decay: float = 0.03,
    lcne_beta: float = 0.12,
) -> Dict[str, Any]:
    device = vars_idx.device
    B, M, _ = vars_idx.shape
    N = n_vars

    if init_assign is not None:
        assign = init_assign.clone().to(device)
    else:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        assign = torch.randint(0, 2, (B, N), generator=gen, device=device, dtype=torch.bool)

    gen_s = torch.Generator(device=device)
    gen_s.manual_seed(int(seed) + 55557)

    use_a = mode in ("v09", "static5050", "dopamine_rpe")
    use_b = mode in ("v15", "static5050", "dopamine_rpe")

    prop_static = _make_static_prop(build_clause_adj_norm(vars_idx, N), N, k_colors=1) if use_b else None

    if use_a:
        ha_l = torch.zeros((B, N, brain_a.n_l), device=device)
        ha_h = torch.zeros((B, N, brain_a.n_h), device=device)
        sa_e = torch.zeros((B, N, brain_a.n_sync_e), device=device)
        sa_i = torch.zeros((B, N, brain_a.n_sync_i), device=device)
    if use_b:
        hb_l = torch.zeros((B, N, brain_b.n_l), device=device)
        hb_h = torch.zeros((B, N, brain_b.n_h), device=device)
        hb_lp = torch.zeros_like(hb_l)
        hb_hp = torch.zeros_like(hb_h)
        sb_e = torch.zeros((B, N, brain_b.n_sync_e), device=device)
        sb_i = torch.zeros((B, N, brain_b.n_sync_i), device=device)
        ub_r = torch.zeros((B, N, brain_b.n_i_l), device=device)

    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)
    m_gate = torch.zeros((B,), device=device)  # 连续多巴胺调质电位（0 -> g=0.5）

    if domain == "sat":
        n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vars_idx, signs_or_rhs)
    else:
        n_unsat, make, brk = xorsat_verifier_features(assign, vars_idx, signs_or_rhs)
        in_unsat = make > 0
        v_flat = vars_idx.reshape(B, M * 3)
        vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3).to(torch.long)
        unsat_c = (vals.sum(dim=-1) % 2) != signs_or_rhs.to(torch.long)

    best_e = n_unsat.clone()
    prev_e = n_unsat.to(torch.float32).clone()
    solved = n_unsat == 0
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    gate_sum = torch.zeros((B,), device=device)
    tau_sum = torch.zeros((B,), device=device)
    act_steps = torch.zeros((B,), device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        f0 = in_unsat.to(torch.float32)
        f1 = torch.clamp(make / 4.0, 0.0, 2.5)
        f2 = torch.clamp(brk / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make - brk) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency, 0.0, 2.0)
        f5 = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        f6 = stagnation.unsqueeze(1).expand(B, N)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        if use_a:
            la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
        if use_b:
            prop_act = make_clause_active_propagator(vars_idx, unsat_c, make)
            lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
                x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
            )

        has_u = in_unsat.any(dim=-1, keepdim=True)
        valid_mask = in_unsat | (~has_u)
        neg_inf = torch.full((B, N), -1e9, device=device)

        if mode == "v09":
            eff_logits = torch.where(valid_mask, la, neg_inf)
            g_t = torch.zeros((B,), device=device)
            tau_t = torch.ones((B,), device=device)
        elif mode == "v15":
            eff_logits = torch.where(valid_mask, lb, neg_inf)
            g_t = torch.ones((B,), device=device)
            tau_t = torch.ones((B,), device=device)
        elif mode == "static5050":
            # 原生校准 logits 直接 50/50 融合，零 z-score 失真
            eff_logits = torch.where(valid_mask, 0.5 * la + 0.5 * lb, neg_inf)
            g_t = torch.full((B,), 0.5, device=device)
            tau_t = torch.ones((B,), device=device)
        else:
            g_t = torch.sigmoid(m_gate)  # [B]
            tau_t = 1.0 / (1.0 + lcne_beta * stagnation)  # [B] ∈ [0.80, 1.00]
            blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb)
            eff_logits = torch.where(valid_mask, blended, neg_inf)

        probs = F.softmax(eff_logits, dim=-1)
        act = torch.multinomial(probs, num_samples=1, generator=gen_s).squeeze(-1)

        if mode == "dopamine_rpe":
            lpa = F.log_softmax(torch.where(valid_mask, la, neg_inf), dim=-1)[b_idx, act]
            lpb = F.log_softmax(torch.where(valid_mask, lb, neg_inf), dim=-1)[b_idx, act]
            elig = lpb - lpa  # >0 表示 System 2 (v15) 更主张该动作；<0 表示 System 1 (v09) 更主张

        af = active.to(torch.float32)
        gate_sum += g_t * af
        tau_sum += tau_t * af
        act_steps += af

        new_assign = assign.clone()
        new_assign[b_idx[active], act[active]] = ~new_assign[b_idx[active], act[active]]
        assign = new_assign

        recency = recency * 0.85
        recency[b_idx[active], act[active]] = 1.0

        if domain == "sat":
            n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vars_idx, signs_or_rhs)
        else:
            n_unsat, make, brk = xorsat_verifier_features(assign, vars_idx, signs_or_rhs)
            in_unsat = make > 0
            v_flat = vars_idx.reshape(B, M * 3)
            vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3).to(torch.long)
            unsat_c = (vals.sum(dim=-1) % 2) != signs_or_rhs.to(torch.long)

        cur_ef = n_unsat.to(torch.float32)
        if mode == "dopamine_rpe":
            # 多巴胺 RPE：能量下降为正奖励，能量上升或停滞为轻微负反馈
            delta_rpe = prev_e - cur_ef - 0.05
            m_new = (1.0 - rpe_decay) * m_gate + rpe_eta * torch.tanh(delta_rpe * elig)
            m_gate = torch.where(active, torch.clamp(m_new, -2.5, 2.5), m_gate)
        prev_e = cur_ef

        improved = active & (n_unsat < best_e)
        best_e = torch.minimum(best_e, n_unsat)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        m3 = active.view(B, 1, 1)
        if use_a:
            ha_l = torch.where(m3, ha_ln, ha_l)
            ha_h = torch.where(m3, ha_hn, ha_h)
            sa_e = torch.where(m3, sa_en, sa_e)
            sa_i = torch.where(m3, sa_in, sa_i)
        if use_b:
            hb_l = torch.where(m3, hb_ln, hb_l)
            hb_h = torch.where(m3, hb_hn, hb_h)
            hb_lp = torch.where(m3, hb_lpn, hb_lp)
            hb_hp = torch.where(m3, hb_hpn, hb_hp)
            sb_e = torch.where(m3, sb_en, sb_e)
            sb_i = torch.where(m3, sb_in, sb_i)
            ub_r = torch.where(m3, ub_rn, ub_r)

        newly = active & (n_unsat == 0)
        solve_step = torch.where(newly, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly

    denom = act_steps.clamp(min=1.0)
    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "solved_count": int(solved.sum().item()),
        "total": B,
        "mean_best_unsat": round(float(best_e.float().mean().item()), 3),
        "mean_steps_solved": round(float(solve_step[solved].float().mean().item()), 1) if solved.any() else float(max_steps),
        "mean_gate_g": round(float((gate_sum / denom).mean().item()), 4),
        "mean_tau": round(float((tau_sum / denom).mean().item()), 3),
    }


@torch.no_grad()
def rollout_magma_v22(
    mode: str,
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    rpe_eta: float = 0.25,
    rpe_decay: float = 0.03,
    lcne_beta: float = 0.12,
) -> Dict[str, Any]:
    B = batch_size
    N_cells = n * n
    K = n
    A = N_cells * K

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device, dtype=torch.long)

    use_a = mode in ("v09", "static5050", "dopamine_rpe")
    use_b = mode in ("v15", "static5050", "dopamine_rpe")

    adj_rook = build_rook_adj_norm(n, B, device) if use_b else None
    prop_static = _make_static_prop(adj_rook, N_cells, k_colors=K) if use_b else None

    if use_a:
        ha_l = torch.zeros((B, A, brain_a.n_l), device=device)
        ha_h = torch.zeros((B, A, brain_a.n_h), device=device)
        sa_e = torch.zeros((B, A, brain_a.n_sync_e), device=device)
        sa_i = torch.zeros((B, A, brain_a.n_sync_i), device=device)
    if use_b:
        hb_l = torch.zeros((B, A, brain_b.n_l), device=device)
        hb_h = torch.zeros((B, A, brain_b.n_h), device=device)
        hb_lp = torch.zeros_like(hb_l)
        hb_hp = torch.zeros_like(hb_h)
        sb_e = torch.zeros((B, A, brain_b.n_sync_e), device=device)
        sb_i = torch.zeros((B, A, brain_b.n_sync_i), device=device)
        ub_r = torch.zeros((B, A, brain_b.n_i_l), device=device)

    recency = torch.zeros((B, N_cells), device=device)
    stagnation = torch.zeros((B,), device=device)
    m_gate = torch.zeros((B,), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_e = cur_E.clone()
    prev_e = cur_E.to(torch.float32).clone()
    solved = (v1 == 0) & (v2 > 0)
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))
    gate_sum = torch.zeros((B,), device=device)
    tau_sum = torch.zeros((B,), device=device)
    act_steps = torch.zeros((B,), device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        delta_E = cand_E - cur_E.view(B, 1, 1)
        make_k = F.relu(-delta_E).to(torch.float32)
        break_k = F.relu(delta_E).to(torch.float32)
        cur_val = T.reshape(B, N_cells)
        val_grid = torch.arange(K, device=device).view(1, 1, K)
        valid_mask = (val_grid != cur_val.unsqueeze(-1)).reshape(B, A)

        f0 = valid_mask.to(torch.float32)
        f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N_cells, K).reshape(B, A), 0.0, 2.0)
        f5 = (cur_E.to(torch.float32) / max_norm).unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        if use_a:
            la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
        if use_b:
            cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
            adj_act = adj_rook * cell_active.transpose(1, 2)
            adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
            prop_act = _make_static_prop(adj_act, N_cells, k_colors=K)
            lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
                x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
            )

        neg_inf = torch.full((B, A), -1e9, device=device)
        if mode == "v09":
            eff_logits = torch.where(valid_mask, la, neg_inf)
            g_t = torch.zeros((B,), device=device)
            tau_t = torch.ones((B,), device=device)
        elif mode == "v15":
            eff_logits = torch.where(valid_mask, lb, neg_inf)
            g_t = torch.ones((B,), device=device)
            tau_t = torch.ones((B,), device=device)
        elif mode == "static5050":
            eff_logits = torch.where(valid_mask, 0.5 * la + 0.5 * lb, neg_inf)
            g_t = torch.full((B,), 0.5, device=device)
            tau_t = torch.ones((B,), device=device)
        else:
            g_t = torch.sigmoid(m_gate)
            tau_t = 1.0 / (1.0 + lcne_beta * stagnation)
            blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb)
            eff_logits = torch.where(valid_mask, blended, neg_inf)

        probs = F.softmax(eff_logits, dim=-1)
        act = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

        if mode == "dopamine_rpe":
            lpa = F.log_softmax(torch.where(valid_mask, la, neg_inf), dim=-1)[b_idx, act]
            lpb = F.log_softmax(torch.where(valid_mask, lb, neg_inf), dim=-1)[b_idx, act]
            elig = lpb - lpa

        af = active.to(torch.float32)
        gate_sum += g_t * af
        tau_sum += tau_t * af
        act_steps += af

        cell_act = act // K
        val_act = act % K
        r_act = cell_act // n
        c_act = cell_act % n
        T_new = T.clone()
        T_new[b_idx[active], r_act[active], c_act[active]] = val_act[active]
        T = T_new
        recency = recency * 0.85
        recency[b_idx[active], cell_act[active]] = 1.0

        cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
        cur_ef = cur_E.to(torch.float32)
        if mode == "dopamine_rpe":
            delta_rpe = (prev_e - cur_ef) - 0.05
            m_new = (1.0 - rpe_decay) * m_gate + rpe_eta * torch.tanh(delta_rpe * elig)
            m_gate = torch.where(active, torch.clamp(m_new, -2.5, 2.5), m_gate)
        prev_e = cur_ef

        improved = active & (cur_E < best_e)
        best_e = torch.minimum(best_e, cur_E)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        m3 = active.view(B, 1, 1)
        if use_a:
            ha_l = torch.where(m3, ha_ln, ha_l)
            ha_h = torch.where(m3, ha_hn, ha_h)
            sa_e = torch.where(m3, sa_en, sa_e)
            sa_i = torch.where(m3, sa_in, sa_i)
        if use_b:
            hb_l = torch.where(m3, hb_ln, hb_l)
            hb_h = torch.where(m3, hb_hn, hb_h)
            hb_lp = torch.where(m3, hb_lpn, hb_lp)
            hb_hp = torch.where(m3, hb_hpn, hb_hp)
            sb_e = torch.where(m3, sb_en, sb_e)
            sb_i = torch.where(m3, sb_in, sb_i)
            ub_r = torch.where(m3, ub_rn, ub_r)

        newly = active & (v1 == 0) & (v2 > 0)
        solve_step = torch.where(newly, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly

    denom = act_steps.clamp(min=1.0)
    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "min_energy": int(best_e.min().item()),
        "mean_best_energy": round(float(best_e.float().mean().item()), 2),
        "mean_steps_solved": round(float(solve_step[solved].float().mean().item()), 1) if solved.any() else float(max_steps),
        "mean_gate_g": round(float((gate_sum / denom).mean().item()), 4),
        "mean_tau": round(float((tau_sum / denom).mean().item()), 3),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    print(f"=== evo-mind v2.2: Online Three-Factor Dopamine-RPE Dual-Pathway Micro-Brain (176 Neurons, 232.4 KB) on {device} ===", flush=True)

    assert sat_mutation_audit(device)
    assert xorsat_mutation_audit(device)
    assert magma_mutation_audit(device)
    print("[Audit] SAT + 3-XORSAT + Tao Magma Mutation-Injection Audits PASSED.", flush=True)

    p_a = "results/v09_universal_weights.pt"
    p_b = "results/v15_dendritic_dual_128_weights.pt"
    total_bytes = os.path.getsize(p_a) + os.path.getsize(p_b)
    assert total_bytes <= 262144

    brain_a = DaleHRMCTMSATBrain().to(device)
    brain_a.load_state_dict(torch.load(p_a, map_location=device, weights_only=True))
    brain_a.eval()

    brain_b = DendriticDualCorticalBrain128().to(device)
    brain_b.load_state_dict(torch.load(p_b, map_location=device, weights_only=True))
    brain_b.eval()

    assert brain_a.count_dale_violations() == 0 and brain_b.count_dale_violations() == 0
    print(f"[Audit] Combined weight footprint = {total_bytes} bytes ({total_bytes / 1024:.1f} KB <= 256 KB), dale_violations = 0.", flush=True)

    modes = [
        ("v22_DopamineRPE_176", "dopamine_rpe"),
        ("Abl_NativeStatic5050", "static5050"),
        ("v09_Universal_48", "v09"),
        ("v15_DendriticDual_128", "v15"),
    ]
    results: Dict[str, Any] = {
        "version": "evo-mind v2.2 (Online Three-Factor Dopamine-RPE + LC-NE Dual-Pathway, 176 Neurons, 232.4 KB)",
        "device": str(device),
        "total_bytes": total_bytes,
        "dale_violations": 0,
        "arenas": {},
    }

    # --- Arena A: Official UBC SATLIB uf250-1065 (64 instances, T=1500) ---
    print("\n--- [Arena A] Official UBC SATLIB uf250-1065 (64 instances, N=250, T=1500) ---", flush=True)
    vi250, ls250, n250, _ = load_cnf_folder("data/satlib/uf250-1065", limit=64)
    vi250, ls250 = vi250.to(device), ls250.to(device)
    g250 = torch.Generator(device=device)
    g250.manual_seed(20270250)
    init250 = torch.randint(0, 2, (64, n250), generator=g250, device=device, dtype=torch.bool)

    res_250 = {}
    for name, m in modes:
        r = rollout_sat_or_xor_v22("sat", m, brain_a, brain_b, vi250, ls250, n250, 1500, seed=250, init_assign=init250)
        res_250[name] = r
        print(f"  {name:22s} | SR={r['solve_rate']:.4f} ({r['solved_count']:2d}/64) | meanBestE={r['mean_best_unsat']:.2f} | g={r['mean_gate_g']:.3f} | tau={r['mean_tau']:.2f}", flush=True)
    results["arenas"]["satlib_uf250_64_T1500"] = res_250

    # --- Arena B: Official UBC SATLIB uf100-430 (100 instances, T=800) ---
    print("\n--- [Arena B] Official UBC SATLIB uf100-430 (100 instances, N=100, T=800) ---", flush=True)
    vi100, ls100, n100, _ = load_cnf_folder("data/satlib/uf100-430", limit=100)
    vi100, ls100 = vi100.to(device), ls100.to(device)
    g100 = torch.Generator(device=device)
    g100.manual_seed(20270100)
    init100 = torch.randint(0, 2, (100, n100), generator=g100, device=device, dtype=torch.bool)

    res_100 = {}
    for name, m in modes:
        r = rollout_sat_or_xor_v22("sat", m, brain_a, brain_b, vi100, ls100, n100, 800, seed=100, init_assign=init100)
        res_100[name] = r
        print(f"  {name:22s} | SR={r['solve_rate']:.4f} ({r['solved_count']:2d}/100) | meanBestE={r['mean_best_unsat']:.2f} | g={r['mean_gate_g']:.3f} | tau={r['mean_tau']:.2f}", flush=True)
    results["arenas"]["satlib_uf100_100_T800"] = res_100

    # --- Arena C: 3-XORSAT Red-Team Parity Traps (N=20 & N=30, B=64, T=400) ---
    print("\n--- [Arena C] 3-XORSAT Red-Team Parity Traps (N=20 & N=30, B=64, T=400) ---", flush=True)
    res_xor = {}
    for nx in (20, 30):
        vx, rx, _ = generate_planted_3xorsat(64, nx, nx, seed=9000 + nx, device=device)
        res_xor[f"N{nx}"] = {}
        for name, m in modes:
            r = rollout_sat_or_xor_v22("xor", m, brain_a, brain_b, vx, rx, nx, 400, seed=9100 + nx)
            res_xor[f"N{nx}"][name] = r
            print(f"  XOR N={nx} {name:22s} | SR={r['solve_rate']:.4f} | meanBestE={r['mean_best_unsat']:.3f} | g={r['mean_gate_g']:.3f} | tau={r['mean_tau']:.2f}", flush=True)
    results["arenas"]["xorsat_N20_N30"] = res_xor

    # --- Arena D: Official Tao Magma Hard Bosses (n=4 & n=5 2.98e17, B=32, T=400) ---
    print("\n--- [Arena D] Official Tao Magma Hard Bosses (n=4 & n=5 2.98e17, B=32, T=400) ---", flush=True)
    bosses = [
        ("Eq543_not_Eq43_n4", 4, 543, 43, 400),
        ("Eq1571_not_Eq46_n4", 4, 1571, 46, 400),
        ("Eq14_not_Eq4512_n5", 5, 14, 4512, 400),
        ("Eq543_not_Eq43_n5", 5, 543, 43, 400),
    ]
    res_tao = {}
    for tname, n, e1, e2, ms in bosses:
        res_tao[tname] = {}
        row = []
        for name, m in modes:
            r = rollout_magma_v22(m, brain_a, brain_b, n, e1, e2, 32, ms, seed=5000 + e1, device=device)
            res_tao[tname][name] = r
            row.append(f"{name.split('_')[0]}={r['solve_rate']:.4f}(g={r['mean_gate_g']:.2f})")
        print(f"  {tname:20s} | " + " | ".join(row), flush=True)
    results["arenas"]["tao_magma_bosses"] = res_tao

    # Aggregate 8-task macro-average score across ALL 4 arenas
    macro = {}
    for name, _ in modes:
        scores = [
            res_250[name]["solve_rate"],
            res_100[name]["solve_rate"],
            res_xor["N20"][name]["solve_rate"],
            res_xor["N30"][name]["solve_rate"],
            res_tao["Eq543_not_Eq43_n4"][name]["solve_rate"],
            res_tao["Eq1571_not_Eq46_n4"][name]["solve_rate"],
            res_tao["Eq14_not_Eq4512_n5"][name]["solve_rate"],
            res_tao["Eq543_not_Eq43_n5"][name]["solve_rate"],
        ]
        macro[name] = round(sum(scores) / len(scores), 4)
    results["macro_8task_mean_sr"] = macro
    print(f"\n=== 8-Task Cross-Domain Macro Mean SR ===\n  {macro}", flush=True)

    results["total_wall_s"] = round(time.time() - t_all, 2)
    out_json = "results/v22_dopamine_rpe_dual_176.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved {out_json} in {results['total_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
