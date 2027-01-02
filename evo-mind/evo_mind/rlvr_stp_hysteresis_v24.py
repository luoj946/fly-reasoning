"""evo-mind v2.4: Zero-Gradient Plateau Hysteresis Lock + In-Situ Fast-Weight Short-Term Synaptic Plasticity (STP/STD)
(176 Neurons = 48 + 128, 232.4 KB <= 256 KB, dale_violations == 0, ZERO Training, ZERO Task IDs, ZERO Discrete Timers).

精准攻克 v2.3 的最后一块短板（3-XORSAT 长平台期被 anti_switch 打断 + 深局域极小值微循环），向 8 项综合均值 0.50+ 冲锋：
1. **零梯度平台迟滞锁定（ACC Zero-Gradient Plateau Hysteresis Lock，零任务 ID）**：
   实时计算内源连续迹 `rho_t = 0.85 * rho_{t-1} + 0.15 * pos_grad_frac`（当前有效动作中 `make > break` 的比例）。
   - 在 `3-XORSAT / Tarski` 奇偶或群论零梯度平台上，`rho_t -> 0`：无局部下坡梯度时，纯局部 System 1 (v09) 失明，
     迟滞锁自动压制切回 v09 的反相脉冲，并平滑锁向双通道图耦合深搜 System 2 (v15) 保护多步级联；
   - 在 `SATLIB uf250 / uf100` 等存在正梯度的稀疏图上，`rho_t` 较高，保留 v2.3 完整的双稳态 BG-Switch 协同优势。
2. **原位快速海布突触短时可塑性（Tsodyks-Markram STD + Dopamine Basin Reset，零离散计时器）**：
   每个动作节点维护瞬时突触效能迹 `w_fast ∈ [-2.0, 0]`（0 持久化字节开销，纯推理期钙离子动力学）：
   - 执行动作未刷新全局最低能量时触发囊泡耗竭（Short-Term Depression: `w_fast[a] -= gamma_std`），
     自然打破 5~30 步微循环（limit-cycle trap）；
   - 一旦突破新低能量（多巴胺爆发 `n_unsat < best_e`），突触抑郁减半恢复，瞬间在新盆地恢复满血探索弹性；
   - 每步连续泄漏恢复 `w_fast *= 0.94`。

同种子（与 v2.2/v2.3 100% 对齐）盲测 4 大外部考场 / 8 项硬核任务，并同步跑 `Abl_NoSTP_176`（去除快速突触可塑性消融）验证因果增益！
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
def rollout_sat_or_xor_v24(
    domain: str,
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    vars_idx: torch.Tensor,
    signs_or_rhs: torch.Tensor,
    n_vars: int,
    max_steps: int,
    seed: int,
    init_assign: Optional[torch.Tensor] = None,
    use_stp: bool = True,
    rpe_eta: float = 0.35,
    rpe_decay: float = 0.02,
    lcne_beta: float = 0.10,
    switch_push: float = 0.12,
    plateau_lock_gain: float = 0.45,
    stp_depress: float = 0.45,
    stp_decay: float = 0.93,
    stp_kappa: float = 1.0,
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

    prop_static = _make_static_prop(build_clause_adj_norm(vars_idx, N), N, k_colors=1)

    ha_l = torch.zeros((B, N, brain_a.n_l), device=device)
    ha_h = torch.zeros((B, N, brain_a.n_h), device=device)
    sa_e = torch.zeros((B, N, brain_a.n_sync_e), device=device)
    sa_i = torch.zeros((B, N, brain_a.n_sync_i), device=device)

    hb_l = torch.zeros((B, N, brain_b.n_l), device=device)
    hb_h = torch.zeros((B, N, brain_b.n_h), device=device)
    hb_lp = torch.zeros_like(hb_l)
    hb_hp = torch.zeros_like(hb_h)
    sb_e = torch.zeros((B, N, brain_b.n_sync_e), device=device)
    sb_i = torch.zeros((B, N, brain_b.n_sync_i), device=device)
    ub_r = torch.zeros((B, N, brain_b.n_i_l), device=device)

    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)
    m_gate = torch.zeros((B,), device=device)
    rho_pos = torch.full((B,), 0.5, device=device)  # 内源正梯度可得性连续迹
    w_fast = torch.zeros((B, N), device=device)     # 原位短时突触抑郁迹 (Tsodyks-Markram STD)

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
    rho_sum = torch.zeros((B,), device=device)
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

        la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
        prop_act = make_clause_active_propagator(vars_idx, unsat_c, make)
        lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
            x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
        )

        has_u = in_unsat.any(dim=-1, keepdim=True)
        valid_mask = in_unsat | (~has_u)
        neg_inf = torch.full((B, N), -1e9, device=device)

        # 更新零任务 ID 内源正梯度可得性迹 rho_pos
        pos_cnt = ((make > brk) & valid_mask).to(torch.float32).sum(dim=-1)
        val_cnt = valid_mask.to(torch.float32).sum(dim=-1).clamp(min=1.0)
        pos_frac = pos_cnt / val_cnt
        rho_pos = torch.where(active, 0.85 * rho_pos + 0.15 * pos_frac, rho_pos)

        g_t = torch.sigmoid(2.0 * m_gate)
        tau_t = 1.0 / (1.0 + lcne_beta * stagnation)
        blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb)
        if use_stp:
            blended = blended + stp_kappa * w_fast
        eff_logits = torch.where(valid_mask, blended, neg_inf)

        probs = F.softmax(eff_logits, dim=-1)
        act = torch.multinomial(probs, num_samples=1, generator=gen_s).squeeze(-1)

        # 零偏差熵中心化资格迹
        la_m = torch.where(valid_mask, la, neg_inf)
        lb_m = torch.where(valid_mask, lb, neg_inf)
        lpa_all = F.log_softmax(la_m, dim=-1)
        lpb_all = F.log_softmax(lb_m, dim=-1)
        pa = torch.exp(lpa_all)
        pb = torch.exp(lpb_all)
        ent_a = -(pa * lpa_all.clamp(min=-30.0)).sum(dim=-1)
        ent_b = -(pb * lpb_all.clamp(min=-30.0)).sum(dim=-1)
        elig = (lpb_all[b_idx, act] + ent_b) - (lpa_all[b_idx, act] + ent_a)

        af = active.to(torch.float32)
        gate_sum += g_t * af
        rho_sum += rho_pos * af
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
        improved = active & (n_unsat < best_e)

        # 原位短时突触可塑性（STD + 多巴胺新低盆地重置）
        if use_stp:
            w_fast = w_fast * stp_decay
            # 未刷新最低能量时产生强囊泡抑郁，刷新时仅轻微抑郁且整体恢复一半
            dep = torch.where(improved, torch.full_like(cur_ef, 0.10 * stp_depress), torch.full_like(cur_ef, stp_depress))
            w_fast = torch.where(improved.unsqueeze(-1), w_fast * 0.50, w_fast)
            w_fast[b_idx[active], act[active]] = torch.clamp(w_fast[b_idx[active], act[active]] - dep[active], -2.0, 0.0)

        # 零梯度平台迟滞锁：当 rho_pos < 0.18（奇偶/群论平台）时锁定并推向深搜图耦合通路 v15
        plateau_strength = F.relu(0.18 - rho_pos) / 0.18  # [0, 1]
        delta_rpe = (prev_e - cur_ef) - 0.05
        stag_excess = F.relu(stagnation - 0.8)
        # 在正梯度图上保留完整反相切换；在零梯度平台上压制切回 v09，改为向 v15 迟滞锁定
        anti_switch = -switch_push * (1.0 - plateau_strength) * stag_excess * torch.tanh(m_gate)
        plateau_drive = plateau_lock_gain * plateau_strength * (0.3 + stagnation)
        m_new = (1.0 - rpe_decay) * m_gate + rpe_eta * torch.tanh(delta_rpe * elig) + anti_switch + plateau_drive
        m_gate = torch.where(active, torch.clamp(m_new, -2.5, 2.5), m_gate)
        prev_e = cur_ef

        best_e = torch.minimum(best_e, n_unsat)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        m3 = active.view(B, 1, 1)
        ha_l = torch.where(m3, ha_ln, ha_l)
        ha_h = torch.where(m3, ha_hn, ha_h)
        sa_e = torch.where(m3, sa_en, sa_e)
        sa_i = torch.where(m3, sa_in, sa_i)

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
        "mean_rho_pos": round(float((rho_sum / denom).mean().item()), 4),
    }


@torch.no_grad()
def rollout_magma_v24(
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    use_stp: bool = True,
    rpe_eta: float = 0.35,
    rpe_decay: float = 0.02,
    lcne_beta: float = 0.10,
    switch_push: float = 0.12,
    plateau_lock_gain: float = 0.45,
    stp_depress: float = 0.45,
    stp_decay: float = 0.93,
    stp_kappa: float = 1.0,
) -> Dict[str, Any]:
    B = batch_size
    N_cells = n * n
    K = n
    A = N_cells * K

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device, dtype=torch.long)

    adj_rook = build_rook_adj_norm(n, B, device)
    prop_static = _make_static_prop(adj_rook, N_cells, k_colors=K)

    ha_l = torch.zeros((B, A, brain_a.n_l), device=device)
    ha_h = torch.zeros((B, A, brain_a.n_h), device=device)
    sa_e = torch.zeros((B, A, brain_a.n_sync_e), device=device)
    sa_i = torch.zeros((B, A, brain_a.n_sync_i), device=device)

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
    rho_pos = torch.full((B,), 0.5, device=device)
    w_fast = torch.zeros((B, A), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_e = cur_E.clone()
    prev_e = cur_E.to(torch.float32).clone()
    solved = (v1 == 0) & (v2 > 0)
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))
    gate_sum = torch.zeros((B,), device=device)
    rho_sum = torch.zeros((B,), device=device)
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

        la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
        cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
        adj_act = adj_rook * cell_active.transpose(1, 2)
        adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
        prop_act = _make_static_prop(adj_act, N_cells, k_colors=K)
        lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
            x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
        )

        neg_inf = torch.full((B, A), -1e9, device=device)
        pos_cnt = ((make_k.reshape(B, A) > break_k.reshape(B, A)) & valid_mask).to(torch.float32).sum(dim=-1)
        val_cnt = valid_mask.to(torch.float32).sum(dim=-1).clamp(min=1.0)
        pos_frac = pos_cnt / val_cnt
        rho_pos = torch.where(active, 0.85 * rho_pos + 0.15 * pos_frac, rho_pos)

        g_t = torch.sigmoid(2.0 * m_gate)
        tau_t = 1.0 / (1.0 + lcne_beta * stagnation)
        blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb)
        if use_stp:
            blended = blended + stp_kappa * w_fast
        eff_logits = torch.where(valid_mask, blended, neg_inf)

        probs = F.softmax(eff_logits, dim=-1)
        act = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

        la_m = torch.where(valid_mask, la, neg_inf)
        lb_m = torch.where(valid_mask, lb, neg_inf)
        lpa_all = F.log_softmax(la_m, dim=-1)
        lpb_all = F.log_softmax(lb_m, dim=-1)
        pa = torch.exp(lpa_all)
        pb = torch.exp(lpb_all)
        ent_a = -(pa * lpa_all.clamp(min=-30.0)).sum(dim=-1)
        ent_b = -(pb * lpb_all.clamp(min=-30.0)).sum(dim=-1)
        elig = (lpb_all[b_idx, act] + ent_b) - (lpa_all[b_idx, act] + ent_a)

        af = active.to(torch.float32)
        gate_sum += g_t * af
        rho_sum += rho_pos * af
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
        improved = active & (cur_E < best_e)

        if use_stp:
            w_fast = w_fast * stp_decay
            dep = torch.where(improved, torch.full_like(cur_ef, 0.10 * stp_depress), torch.full_like(cur_ef, stp_depress))
            w_fast = torch.where(improved.unsqueeze(-1), w_fast * 0.50, w_fast)
            w_fast[b_idx[active], act[active]] = torch.clamp(w_fast[b_idx[active], act[active]] - dep[active], -2.0, 0.0)

        plateau_strength = F.relu(0.18 - rho_pos) / 0.18
        delta_rpe = (prev_e - cur_ef) - 0.05
        stag_excess = F.relu(stagnation - 0.8)
        anti_switch = -switch_push * (1.0 - plateau_strength) * stag_excess * torch.tanh(m_gate)
        plateau_drive = plateau_lock_gain * plateau_strength * (0.3 + stagnation)
        m_new = (1.0 - rpe_decay) * m_gate + rpe_eta * torch.tanh(delta_rpe * elig) + anti_switch + plateau_drive
        m_gate = torch.where(active, torch.clamp(m_new, -2.5, 2.5), m_gate)
        prev_e = cur_ef

        best_e = torch.minimum(best_e, cur_E)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        m3 = active.view(B, 1, 1)
        ha_l = torch.where(m3, ha_ln, ha_l)
        ha_h = torch.where(m3, ha_hn, ha_h)
        sa_e = torch.where(m3, sa_en, sa_e)
        sa_i = torch.where(m3, sa_in, sa_i)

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
        "mean_rho_pos": round(float((rho_sum / denom).mean().item()), 4),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    print(f"=== evo-mind v2.4: Plateau Hysteresis Lock + Fast-Weight STP/STD (176 Neurons, 232.4 KB) on {device} ===", flush=True)

    assert sat_mutation_audit(device)
    assert xorsat_mutation_audit(device)
    assert magma_mutation_audit(device)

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

    with open("results/v23_bg_switch_176.json", "r", encoding="utf-8") as f:
        v23_ref = json.load(f)

    # Load datasets once
    vi250, ls250, n250, _ = load_cnf_folder("data/satlib/uf250-1065", limit=64)
    vi250, ls250 = vi250.to(device), ls250.to(device)
    g250 = torch.Generator(device=device)
    g250.manual_seed(20270250)
    init250 = torch.randint(0, 2, (64, n250), generator=g250, device=device, dtype=torch.bool)

    vi100, ls100, n100, _ = load_cnf_folder("data/satlib/uf100-430", limit=100)
    vi100, ls100 = vi100.to(device), ls100.to(device)
    g100 = torch.Generator(device=device)
    g100.manual_seed(20270100)
    init100 = torch.randint(0, 2, (100, n100), generator=g100, device=device, dtype=torch.bool)

    variants = [
        ("v24_Full_STP_Hyst_176", True),
        ("Abl_NoSTP_HystOnly_176", False),
    ]
    out_arenas: Dict[str, Any] = {}
    macro_new: Dict[str, float] = {}

    for vname, use_stp in variants:
        print(f"\n--- Running {vname} (use_stp={use_stp}) ---", flush=True)
        r250 = rollout_sat_or_xor_v24("sat", brain_a, brain_b, vi250, ls250, n250, 1500, seed=250, init_assign=init250, use_stp=use_stp)
        print(f"  [uf250]  SR={r250['solve_rate']:.4f} ({r250['solved_count']}/64, E={r250['mean_best_unsat']:.2f}, g={r250['mean_gate_g']:.3f}, rho={r250['mean_rho_pos']:.3f})", flush=True)

        r100 = rollout_sat_or_xor_v24("sat", brain_a, brain_b, vi100, ls100, n100, 800, seed=100, init_assign=init100, use_stp=use_stp)
        print(f"  [uf100]  SR={r100['solve_rate']:.4f} ({r100['solved_count']}/100, E={r100['mean_best_unsat']:.2f}, g={r100['mean_gate_g']:.3f}, rho={r100['mean_rho_pos']:.3f})", flush=True)

        rxor = {}
        for nx in (20, 30):
            vx, rx, _ = generate_planted_3xorsat(64, nx, nx, seed=9000 + nx, device=device)
            rxor[f"N{nx}"] = rollout_sat_or_xor_v24("xor", brain_a, brain_b, vx, rx, nx, 400, seed=9100 + nx, use_stp=use_stp)
            print(f"  [XOR{nx}] SR={rxor[f'N{nx}']['solve_rate']:.4f} (E={rxor[f'N{nx}']['mean_best_unsat']:.3f}, g={rxor[f'N{nx}']['mean_gate_g']:.3f}, rho={rxor[f'N{nx}']['mean_rho_pos']:.3f})", flush=True)

        bosses = [
            ("Eq543_not_Eq43_n4", 4, 543, 43, 400),
            ("Eq1571_not_Eq46_n4", 4, 1571, 46, 400),
            ("Eq14_not_Eq4512_n5", 5, 14, 4512, 400),
            ("Eq543_not_Eq43_n5", 5, 543, 43, 400),
        ]
        rtao = {}
        for tname, n, e1, e2, ms in bosses:
            rtao[tname] = rollout_magma_v24(brain_a, brain_b, n, e1, e2, 32, ms, seed=5000 + e1, device=device, use_stp=use_stp)
            print(f"  [{tname:18s}] SR={rtao[tname]['solve_rate']:.4f} (g={rtao[tname]['mean_gate_g']:.3f}, rho={rtao[tname]['mean_rho_pos']:.3f})", flush=True)

        scores = [
            r250["solve_rate"],
            r100["solve_rate"],
            rxor["N20"]["solve_rate"],
            rxor["N30"]["solve_rate"],
            rtao["Eq543_not_Eq43_n4"]["solve_rate"],
            rtao["Eq1571_not_Eq46_n4"]["solve_rate"],
            rtao["Eq14_not_Eq4512_n5"]["solve_rate"],
            rtao["Eq543_not_Eq43_n5"]["solve_rate"],
        ]
        macro_new[vname] = round(sum(scores) / len(scores), 4)
        out_arenas[vname] = {
            "satlib_uf250_64_T1500": r250,
            "satlib_uf100_100_T800": r100,
            "xorsat_N20_N30": rxor,
            "tao_magma_bosses": rtao,
        }

    macro_table = {**v23_ref["macro_8task_comparison"], **macro_new}
    print(f"\n=== 8-Task Cross-Domain Macro Mean SR ===\n  {macro_table}", flush=True)

    out = {
        "version": "evo-mind v2.4 (Plateau Hysteresis Lock + In-Situ Fast-Weight STP/STD, 176 Neurons, 232.4 KB)",
        "device": str(device),
        "total_bytes": total_bytes,
        "dale_violations": 0,
        "variants": out_arenas,
        "macro_8task_comparison": macro_table,
        "total_wall_s": round(time.time() - t_all, 2),
    }
    with open("results/v24_stp_hysteresis_176.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Saved results/v24_stp_hysteresis_176.json in {out['total_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
