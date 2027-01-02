"""evo-mind v2.6: Multi-Column Laterally Coupled Cortical Resonance + Fast-Weight STP/STD
(K=4 Shared-Weight Cortical Columns, 232.4 KB <= 256 KB, dale_violations == 0, ZERO Training, ZERO Task IDs, ZERO Discrete Timers).

神经科学灵感：新皮层平行皮层柱协同共振（Mountcastle 1997 / Hawkins Thousand Brains）：
4 个共享同一套 232.4 KB 冻结生物权重（v09 48 + v15 128 = 176 神经元）的皮层柱并行求解同一问题：
1. **异质皮层柱先验分化（Natural Column Diversity）**：
   Column 0,1 初始微偏 System 1（m_gate=-0.6），Column 2,3 初始微偏 System 2（m_gate=+0.6），
   全部柱子仍实时接受零偏差熵中心化多巴胺-RPE + Tsodyks-Markram 原位短时突触抑郁（STD）动态调制。
2. **双极横向皮层柱耦合（Lateral Cortical Coupling，纯连续电流，0 离散拷贝、0 遗传算子、0 离散计时器）**：
   - **抑制性拥挤排斥（GABAergic Crowd Repulsion）**：非领跑柱在停滞时，对与群体均值高度雷同的变量施加温和翻转推力，
     驱散群体坍缩、逼迫非领跑柱扇形探索正交能量盆地；
   - **兴奋性领跑牵引（Cortico-Cortical Elite Pull）**：当某柱能量显著高于当前最低能量领跑柱 k*（E_k >= E_k* + 2）时，
     来自领跑柱 k* 的长程皮层-皮层兴奋性反馈温和增强“与领跑柱分歧变量”的翻转电位，实现纯连续生物交叉共振。

严格同等算力（K=4 vs K=4）因果消融：
- `v26_Coupled4Col`（开启横向耦合） vs `Abl_Indep4Col`（完全相同 4 柱 + STD + 相同初始态，关闭横向耦合）
- 并在 `uf250-1065` 上正面对打同等 4 柱算力的经典 `ProbSAT_cb23_4Col`！
- 并在 `uf100 + uuf100` (128 题, K=4, T=800) 上冲击 FEM 自由能 UNSAT 诚实拒答新纪录（严守 FalseSAT == 0）！
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from rlvr_active_cortical_v13b import make_clause_active_propagator
from rlvr_dendritic_dual_v15 import DendriticDualCorticalBrain128, _make_static_prop
from rlvr_external_satlib_unsat_v12 import (
    best_f1_and_fpr,
    compute_auroc,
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
def run_cortical_columns_sat_or_xor(
    domain: str,
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    vars_idx: torch.Tensor,      # [F, M, 3]
    signs_or_rhs: torch.Tensor,  # [F, M, 3] or [F, M]
    n_vars: int,
    n_cols: int,
    max_steps: int,
    seed: int,
    lateral_coupling: bool = True,
    chunk_formulas: int = 32,
    elite_pull_gain: float = 0.35,
    crowd_repel_gain: float = 0.25,
) -> Dict[str, Any]:
    """分块运行 F 道公式 × K 个皮层柱（共享 232.4 KB 权重），返回按公式聚合的结果与 FEM 特征。"""
    device = vars_idx.device
    F_n, M, _ = vars_idx.shape
    K = n_cols
    N = n_vars

    solved_all, emin_all, emean_all, ufin_all, stag_all, smf_all, step_all = [], [], [], [], [], [], []

    for start in range(0, F_n, chunk_formulas):
        end = min(F_n, start + chunk_formulas)
        cf = end - start
        B = cf * K

        vi = vars_idx[start:end].unsqueeze(1).expand(cf, K, M, 3).reshape(B, M, 3).contiguous()
        if domain == "sat":
            sr = signs_or_rhs[start:end].unsqueeze(1).expand(cf, K, M, 3).reshape(B, M, 3).contiguous()
        else:
            sr = signs_or_rhs[start:end].unsqueeze(1).expand(cf, K, M).reshape(B, M).contiguous()

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + start * 97)
        assign = torch.randint(0, 2, (B, N), generator=gen, device=device, dtype=torch.bool)
        gen_s = torch.Generator(device=device)
        gen_s.manual_seed(int(seed) + start * 97 + 55557)

        prop_static = _make_static_prop(build_clause_adj_norm(vi, N), N, k_colors=1)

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
        w_fast = torch.zeros((B, N), device=device)

        # 异质皮层柱先验分化（K=4: [-0.6, -0.2, +0.2, +0.6]）
        col_init = torch.linspace(-0.6, 0.6, K, device=device).unsqueeze(0).expand(cf, K).reshape(B)
        m_gate = col_init.clone()

        if domain == "sat":
            n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vi, sr)
        else:
            n_unsat, make, brk = xorsat_verifier_features(assign, vi, sr)
            in_unsat = make > 0
            v_flat = vi.reshape(B, M * 3)
            vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3).to(torch.long)
            unsat_c = (vals.sum(dim=-1) % 2) != sr.to(torch.long)

        best_e = n_unsat.clone()
        prev_e = n_unsat.to(torch.float32).clone()
        solved = n_unsat == 0
        solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
        solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)
        late_stag_sum = torch.zeros((B,), device=device)
        late_start = int(max_steps * 0.75)

        b_idx = torch.arange(B, device=device)
        cf_idx = torch.arange(cf, device=device)

        for t in range(1, max_steps + 1):
            # 如果某道公式已有任意柱解出，则该公式所有柱可早停省算力（但 FEM UNSAT 需精确能量/熵，仍保持未解柱活跃直到本柱解出）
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
            prop_act = make_clause_active_propagator(vi, unsat_c, make)
            lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
                x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
            )

            has_u = in_unsat.any(dim=-1, keepdim=True)
            valid_mask = in_unsat | (~has_u)
            neg_inf = torch.full((B, N), -1e9, device=device)

            g_t = torch.sigmoid(2.0 * m_gate)
            tau_t = 1.0 / (1.0 + 0.10 * stagnation)
            blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb) + w_fast

            # 双极横向皮层柱耦合（仅当 lateral_coupling=True）
            if lateral_coupling and K > 1:
                a_grid = assign.view(cf, K, N)                        # [cf, K, N] bool
                e_grid = n_unsat.view(cf, K)                          # [cf, K]
                stag_grid = stagnation.view(cf, K)                    # [cf, K]
                min_e, leader_k = e_grid.min(dim=1)                   # [cf], [cf]
                leader_assign = a_grid[cf_idx, leader_k]              # [cf, N]

                # 1) 兴奋性领跑牵引：落后柱（E >= E_min + 2）向领跑柱分歧变量施加温和翻转推力
                gap = (e_grid - min_e.unsqueeze(1)).to(torch.float32) # [cf, K]
                pull_mask = F.relu(gap - 1.5).clamp(max=3.0) / 3.0    # [cf, K] ∈ [0, 1]
                disagree = (a_grid != leader_assign.unsqueeze(1)).to(torch.float32)
                elite_curr = elite_pull_gain * pull_mask.unsqueeze(-1) * disagree

                # 2) 抑制性拥挤排斥：非领跑且停滞柱，推开与群体高度一致的变量，防集体塌缩
                s_pm = a_grid.to(torch.float32) * 2.0 - 1.0           # [-1, +1]
                s_mean = s_pm.mean(dim=1, keepdim=True)               # [cf, 1, N]
                crowd_agree = F.relu(s_pm * s_mean - 0.5) * 2.0       # >0 当与群体高度雷同
                not_leader = (gap > 0.0).to(torch.float32)
                repel_w = not_leader * F.relu(stag_grid - 0.3).clamp(max=1.0)
                repel_curr = crowd_repel_gain * repel_w.unsqueeze(-1) * crowd_agree

                blended = blended + (elite_curr + repel_curr).reshape(B, N)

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

            new_assign = assign.clone()
            new_assign[b_idx[active], act[active]] = ~new_assign[b_idx[active], act[active]]
            assign = new_assign

            recency = recency * 0.85
            recency[b_idx[active], act[active]] = 1.0

            if domain == "sat":
                n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vi, sr)
            else:
                n_unsat, make, brk = xorsat_verifier_features(assign, vi, sr)
                in_unsat = make > 0
                v_flat = vi.reshape(B, M * 3)
                vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3).to(torch.long)
                unsat_c = (vals.sum(dim=-1) % 2) != sr.to(torch.long)

            cur_ef = n_unsat.to(torch.float32)
            improved = active & (n_unsat < best_e)

            # Tsodyks-Markram STD + 多巴胺新低重置
            w_fast = w_fast * 0.93
            dep = torch.where(improved, torch.full_like(cur_ef, 0.045), torch.full_like(cur_ef, 0.45))
            w_fast = torch.where(improved.unsqueeze(-1), w_fast * 0.50, w_fast)
            w_fast[b_idx[active], act[active]] = torch.clamp(w_fast[b_idx[active], act[active]] - dep[active], -2.0, 0.0)

            delta_rpe = (prev_e - cur_ef) - 0.05
            stag_excess = F.relu(stagnation - 0.8)
            anti_switch = -0.12 * stag_excess * torch.tanh(m_gate)
            m_new = 0.98 * m_gate + 0.35 * torch.tanh(delta_rpe * elig) + anti_switch
            m_gate = torch.where(active, torch.clamp(m_new, -2.5, 2.5), m_gate)
            prev_e = cur_ef

            best_e = torch.minimum(best_e, n_unsat)
            stagnation = torch.where(
                active,
                torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
                stagnation,
            )
            if t >= late_start:
                late_stag_sum += stagnation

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

        solved_all.append(solved.view(cf, K).any(dim=1).cpu().numpy())
        emin_all.append(best_e.view(cf, K).min(dim=1).values.float().cpu().numpy())
        emean_all.append(best_e.view(cf, K).float().mean(dim=1).cpu().numpy())
        ufin_all.append(n_unsat.view(cf, K).float().mean(dim=1).cpu().numpy())
        stag_all.append((late_stag_sum / max(1, max_steps - late_start + 1)).view(cf, K).mean(dim=1).cpu().numpy())
        step_all.append(solve_step.view(cf, K).min(dim=1).values.float().cpu().numpy())

        p_true = assign.view(cf, K, N).float().mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
        ent = -(p_true * torch.log2(p_true) + (1.0 - p_true) * torch.log2(1.0 - p_true))
        smf_all.append(ent.mean(dim=1).cpu().numpy())

    solved_f = np.concatenate(solved_all)
    e_min_f = np.concatenate(emin_all)
    e_mean_f = np.concatenate(emean_all)
    u_fin_f = np.concatenate(ufin_all)
    stag_f = np.concatenate(stag_all)
    s_mf_f = np.concatenate(smf_all)
    step_f = np.concatenate(step_all)

    return {
        "solved_f": solved_f,
        "e_min_f": e_min_f,
        "e_mean_f": e_mean_f,
        "u_fin_f": u_fin_f,
        "stag_f": stag_f,
        "s_mf_f": s_mf_f,
        "solve_rate": round(float(np.mean(solved_f)), 4),
        "solved_count": int(np.sum(solved_f)),
        "total": int(F_n),
        "mean_best_unsat": round(float(np.mean(e_min_f)), 3),
        "mean_steps_solved": round(float(np.mean(step_f[solved_f])), 1) if np.any(solved_f) else float(max_steps),
    }


@torch.no_grad()
def run_probsat_4col(
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    n_vars: int,
    n_cols: int,
    max_steps: int,
    seed: int,
) -> Dict[str, Any]:
    """同等 K=4 并行算力的经典 ProbSAT (cb=2.3) 对标基线。"""
    device = vars_idx.device
    F_n, M, _ = vars_idx.shape
    K = n_cols
    B = F_n * K
    vi = vars_idx.unsqueeze(1).expand(F_n, K, M, 3).reshape(B, M, 3).contiguous()
    sg = signs.unsqueeze(1).expand(F_n, K, M, 3).reshape(B, M, 3).contiguous()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.randint(0, 2, (B, n_vars), generator=gen, device=device, dtype=torch.bool)
    gen_s = torch.Generator(device=device)
    gen_s.manual_seed(int(seed) + 55557)

    n_unsat, _, _, brk, unsat_c = _sat_step_with_unsat(assign, vi, sg)
    best_e = n_unsat.clone()
    solved = n_unsat == 0
    b_idx = torch.arange(B, device=device)

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        u_f = unsat_c.to(torch.float32)
        has_u = u_f.sum(dim=-1, keepdim=True) > 0
        c_probs = torch.where(has_u, u_f, torch.ones_like(u_f))
        c_idx = torch.multinomial(c_probs, num_samples=1, generator=gen_s).squeeze(-1)
        c_vars = vi[b_idx, c_idx]
        c_brk = torch.gather(brk, 1, c_vars)
        w = torch.pow(1.0 + c_brk, -2.3)
        slot = torch.multinomial(w, num_samples=1, generator=gen_s).squeeze(-1)
        act = c_vars[b_idx, slot]

        new_assign = assign.clone()
        new_assign[b_idx[active], act[active]] = ~new_assign[b_idx[active], act[active]]
        assign = new_assign
        n_unsat, _, _, brk, unsat_c = _sat_step_with_unsat(assign, vi, sg)
        best_e = torch.minimum(best_e, n_unsat)
        solved = solved | (active & (n_unsat == 0))

    solved_f = solved.view(F_n, K).any(dim=1).cpu().numpy()
    e_min_f = best_e.view(F_n, K).min(dim=1).values.float().cpu().numpy()
    return {
        "solve_rate": round(float(np.mean(solved_f)), 4),
        "solved_count": int(np.sum(solved_f)),
        "total": int(F_n),
        "mean_best_unsat": round(float(np.mean(e_min_f)), 3),
    }


@torch.no_grad()
def run_cortical_columns_magma_n5(
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    n_groups: int,
    n_cols: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    lateral_coupling: bool = True,
    elite_pull_gain: float = 0.45,
) -> Dict[str, Any]:
    """在官方陶哲轩 n=5 (2.98e17) 上跑 n_groups × K=4 皮层柱横向耦合共振。"""
    cf = n_groups
    K = n_cols
    B = cf * K
    N_cells = n * n
    A = N_cells * n

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device, dtype=torch.long)

    adj_rook = build_rook_adj_norm(n, B, device)
    prop_static = _make_static_prop(adj_rook, N_cells, k_colors=n)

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
    w_fast = torch.zeros((B, A), device=device)
    m_gate = torch.linspace(-0.6, 0.6, K, device=device).unsqueeze(0).expand(cf, K).reshape(B).clone()

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_e = cur_E.clone()
    prev_e = cur_E.to(torch.float32).clone()
    solved = (v1 == 0) & (v2 > 0)

    b_idx = torch.arange(B, device=device)
    cf_idx = torch.arange(cf, device=device)
    max_norm = float(max(1, n ** 3))

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        delta_E = cand_E - cur_E.view(B, 1, 1)
        make_k = F.relu(-delta_E).to(torch.float32)
        break_k = F.relu(delta_E).to(torch.float32)
        cur_val = T.reshape(B, N_cells)
        val_grid = torch.arange(n, device=device).view(1, 1, n)
        valid_mask = (val_grid != cur_val.unsqueeze(-1)).reshape(B, A)

        f0 = valid_mask.to(torch.float32)
        f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N_cells, n).reshape(B, A), 0.0, 2.0)
        f5 = (cur_E.to(torch.float32) / max_norm).unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
        cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
        adj_act = adj_rook * cell_active.transpose(1, 2)
        adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
        prop_act = _make_static_prop(adj_act, N_cells, k_colors=n)
        lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
            x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
        )

        neg_inf = torch.full((B, A), -1e9, device=device)
        g_t = torch.sigmoid(2.0 * m_gate)
        tau_t = 1.0 / (1.0 + 0.10 * stagnation)
        blended = tau_t.unsqueeze(-1) * ((1.0 - g_t.unsqueeze(-1)) * la + g_t.unsqueeze(-1) * lb) + w_fast

        # 兴奋性领跑柱牵引：落后柱偏好把格子改为领跑柱的取值
        if lateral_coupling and K > 1:
            t_grid = T.reshape(cf, K, N_cells)
            e_grid = cur_E.view(cf, K)
            min_e, leader_k = e_grid.min(dim=1)
            leader_cells = t_grid[cf_idx, leader_k]  # [cf, N_cells]
            gap = (e_grid - min_e.unsqueeze(1)).to(torch.float32)
            pull_w = F.relu(gap - 2.0).clamp(max=10.0) / 10.0  # [cf, K]
            # 动作 (cell, val) 与领跑柱取值一致且不同于当前值时，给予温和兴奋性偏置
            match_leader = (val_grid.unsqueeze(0) == leader_cells.unsqueeze(1).unsqueeze(-1))  # [cf, 1, N_cells, n]
            elite_curr = elite_pull_gain * pull_w.view(cf, K, 1, 1) * match_leader.to(torch.float32)
            blended = blended + elite_curr.reshape(B, A)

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

        cell_act = act // n
        val_act = act % n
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

        w_fast = w_fast * 0.93
        dep = torch.where(improved, torch.full_like(cur_ef, 0.045), torch.full_like(cur_ef, 0.45))
        w_fast = torch.where(improved.unsqueeze(-1), w_fast * 0.50, w_fast)
        w_fast[b_idx[active], act[active]] = torch.clamp(w_fast[b_idx[active], act[active]] - dep[active], -2.0, 0.0)

        delta_rpe = (prev_e - cur_ef) - 0.05
        stag_excess = F.relu(stagnation - 0.8)
        anti_switch = -0.12 * stag_excess * torch.tanh(m_gate)
        m_new = 0.98 * m_gate + 0.35 * torch.tanh(delta_rpe * elig) + anti_switch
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

        solved = solved | (active & (v1 == 0) & (v2 > 0))

    grp_solved = solved.view(cf, K).any(dim=1)
    grp_emin = best_e.view(cf, K).min(dim=1).values
    return {
        "group_solve_rate": round(float(grp_solved.float().mean().item()), 4),
        "groups_solved": int(grp_solved.sum().item()),
        "total_groups": cf,
        "col_solve_rate": round(float(solved.float().mean().item()), 4),
        "mean_best_energy": round(float(grp_emin.float().mean().item()), 2),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    print(f"=== evo-mind v2.6: Multi-Column Laterally Coupled Cortical Resonance (K=4, 232.4 KB) on {device} ===", flush=True)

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

    results: Dict[str, Any] = {
        "version": "evo-mind v2.6 (K=4 Shared-Weight Laterally Coupled Cortical Columns + Fast-Weight STD, 232.4 KB)",
        "device": str(device),
        "total_bytes": total_bytes,
        "dale_violations": 0,
        "frontiers": {},
    }

    # --- Frontier 1: Official UBC SATLIB uf250-1065 (64 instances, K=4, T=1000) ---
    print("\n--- [Frontier 1] Official UBC SATLIB uf250-1065 (64 instances, K=4 cols, T=1000) ---", flush=True)
    vi250, ls250, n250, _ = load_cnf_folder("data/satlib/uf250-1065", limit=64)
    vi250, ls250 = vi250.to(device), ls250.to(device)

    r250_c = run_cortical_columns_sat_or_xor("sat", brain_a, brain_b, vi250, ls250, n250, 4, 1000, seed=2504, lateral_coupling=True, chunk_formulas=32)
    r250_i = run_cortical_columns_sat_or_xor("sat", brain_a, brain_b, vi250, ls250, n250, 4, 1000, seed=2504, lateral_coupling=False, chunk_formulas=32)
    r250_p = run_probsat_4col(vi250, ls250, n250, 4, 1000, seed=2504)
    results["frontiers"]["satlib_uf250_64_K4_T1000"] = {
        "v26_Coupled4Col": {k: v for k, v in r250_c.items() if not isinstance(v, np.ndarray)},
        "Abl_Indep4Col": {k: v for k, v in r250_i.items() if not isinstance(v, np.ndarray)},
        "ProbSAT_cb23_4Col": r250_p,
    }
    print(f"  v26_Coupled4Col  | SR={r250_c['solve_rate']:.4f} ({r250_c['solved_count']}/64) | meanBestE={r250_c['mean_best_unsat']:.2f}", flush=True)
    print(f"  Abl_Indep4Col    | SR={r250_i['solve_rate']:.4f} ({r250_i['solved_count']}/64) | meanBestE={r250_i['mean_best_unsat']:.2f}", flush=True)
    print(f"  ProbSAT_cb23_4Col| SR={r250_p['solve_rate']:.4f} ({r250_p['solved_count']}/64) | meanBestE={r250_p['mean_best_unsat']:.2f}", flush=True)

    # --- Frontier 2: Official UBC SATLIB uf100 + uuf100 FEM UNSAT (64+64=128, K=4, T=800) ---
    print("\n--- [Frontier 2] Official UBC SATLIB uf100 + uuf100 FEM UNSAT (128 formulas, K=4, T=800) ---", flush=True)
    vi_s100, ls_s100, n100, _ = load_cnf_folder("data/satlib/uf100-430", limit=64)
    vi_u100, ls_u100, _, _ = load_cnf_folder("data/satlib/uuf100-430", limit=64)
    vi_mix = torch.cat([vi_s100, vi_u100], dim=0).to(device)
    ls_mix = torch.cat([ls_s100, ls_u100], dim=0).to(device)
    labels_mix = np.array([0] * 64 + [1] * 64, dtype=np.int64)

    rfem = run_cortical_columns_sat_or_xor("sat", brain_a, brain_b, vi_mix, ls_mix, n100, 4, 800, seed=1004, lateral_coupling=True, chunk_formulas=32)
    solved_f = rfem["solved_f"]
    false_sat = int(np.sum(solved_f[labels_mix == 1]))
    assert false_sat == 0, f"CRITICAL: {false_sat} false SAT on official UNSAT!"
    cert_sat = float(np.mean(solved_f[labels_mix == 0]))
    raw_acc = float(np.mean((~solved_f).astype(np.int64) == labels_mix))
    fem_score = np.where(
        solved_f,
        -10.0,
        rfem["e_min_f"] + 0.35 * rfem["e_mean_f"] + 0.15 * rfem["u_fin_f"] + 0.30 * rfem["stag_f"] - 0.50 * rfem["s_mf_f"],
    )
    auroc = compute_auroc(labels_mix, fem_score)
    tstats = best_f1_and_fpr(labels_mix, fem_score)
    results["frontiers"]["fem_unsat_uf100_uuf100_K4_T800"] = {
        "cert_sat_on_sat": round(cert_sat, 4),
        "false_sat_on_unsat": false_sat,
        "raw_acc": round(raw_acc, 4),
        "fem_auroc": auroc,
        **tstats,
    }
    print(f"  v26_Coupled4Col | CertSAT={cert_sat:.4f} | FalseSAT={false_sat} | RawAcc={raw_acc:.4f} | AUROC={auroc:.4f} | Rec@5%FPR={tstats['unsat_recall_at_5pct_fpr']:.4f}", flush=True)

    # --- Frontier 3: 3-XORSAT N=20 & N=30 (32 formulas, K=4, T=400) ---
    print("\n--- [Frontier 3] 3-XORSAT Red-Team Parity Traps (32 formulas, K=4, T=400) ---", flush=True)
    xor_out = {}
    for nx in (20, 30):
        vx, rx, _ = generate_planted_3xorsat(32, nx, nx, seed=9000 + nx, device=device)
        rc = run_cortical_columns_sat_or_xor("xor", brain_a, brain_b, vx, rx, nx, 4, 400, seed=9400 + nx, lateral_coupling=True, chunk_formulas=32)
        ri = run_cortical_columns_sat_or_xor("xor", brain_a, brain_b, vx, rx, nx, 4, 400, seed=9400 + nx, lateral_coupling=False, chunk_formulas=32)
        xor_out[f"N{nx}"] = {
            "v26_Coupled4Col": {k: v for k, v in rc.items() if not isinstance(v, np.ndarray)},
            "Abl_Indep4Col": {k: v for k, v in ri.items() if not isinstance(v, np.ndarray)},
        }
        print(f"  XOR N={nx} | Coupled4Col={rc['solve_rate']:.4f} (E={rc['mean_best_unsat']:.2f}) | Indep4Col={ri['solve_rate']:.4f} (E={ri['mean_best_unsat']:.2f})", flush=True)
    results["frontiers"]["xorsat_32_K4_T400"] = xor_out

    # --- Frontier 4: Official Tao Magma n=5 (2.98e17, 16 groups x K=4 = 64 cols, T=400) ---
    print("\n--- [Frontier 4] Official Tao Magma n=5 (2.98e17, 16 groups x K=4 cols, T=400) ---", flush=True)
    mag_out = {}
    for tname, e1, e2 in [("Eq14_not_Eq4512_n5", 14, 4512), ("Eq543_not_Eq43_n5", 543, 43)]:
        rc = run_cortical_columns_magma_n5(brain_a, brain_b, 5, e1, e2, 16, 4, 400, seed=5400 + e1, device=device, lateral_coupling=True)
        ri = run_cortical_columns_magma_n5(brain_a, brain_b, 5, e1, e2, 16, 4, 400, seed=5400 + e1, device=device, lateral_coupling=False)
        mag_out[tname] = {"v26_Coupled4Col": rc, "Abl_Indep4Col": ri}
        print(f"  {tname:20s} | Coupled4Col grp={rc['group_solve_rate']:.4f} (col={rc['col_solve_rate']:.4f}) | Indep4Col grp={ri['group_solve_rate']:.4f} (col={ri['col_solve_rate']:.4f})", flush=True)
    results["frontiers"]["tao_magma_n5_K4_T400"] = mag_out

    results["total_wall_s"] = round(time.time() - t_all, 2)
    out_json = "results/v26_cortical_resonance_k4.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved {out_json} in {results['total_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
