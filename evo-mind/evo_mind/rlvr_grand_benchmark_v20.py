"""evo-mind v2.0: Stage 4 (Grand Finale) — Ultimate Frozen <= 256 KB Cross-Domain Stress Benchmark.

100% 冻结权重、零重训、零作弊、零外部求解器、严格戴尔定律 (dale_violations == 0) + 变异注入反证审计：
对比三代纯生物微脑（23 KB 48 神经元 v09 -> 95 KB 96 神经元 v13b -> 209.6 KB 128 神经元 v15）
vs 经典启发式基线（WalkSAT_p040 / ProbSAT_cb23 / SimAnnealing / MinConflicts_p020），正面对打三大终极外部考场：

1. Arena 1 — 官方 UBC SATLIB uf250-1065 (2^250 ≈ 1.81e75 搜索空间, 64 题, T=1500):
   从训练 N=20 纯零样本外推 12.5 倍至 N=250 真实相变硬 3-SAT。
2. Arena 2 — 官方 UBC SATLIB uf100 + uuf100 (64+64=128 题, R=8 副本, T=800) FEM 自由能 UNSAT 诚实拒答:
   零 UNSAT 训练，严守 false_sat_on_unsat == 0，实测 CertSAT / RawAcc / FEM_AUROC / Rec@5%FPR。
3. Arena 3 — 官方陶哲轩 Equational Theories n=5 (5^25 = 2.98e17 凯莱表空间, 4 题, B=32, T=400):
   Eq14 ⊬ Eq4512, Eq387 ⊬ Eq46, Eq381 ⊬ Eq43, Eq543 (Tarski) ⊬ Eq43，
   并自动导出 100% 独立复核的 Lean 4 `by decide` 机验反例文件 results/v20_tao_magma_n5_lean4.lean。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rlvr_active_cortical_v13b import (
    ActiveCorticalDaleBrain96,
    make_clause_active_propagator,
)
from rlvr_dendritic_dual_v15 import DendriticDualCorticalBrain128, _make_static_prop
from rlvr_external_satlib_unsat_v12 import (
    best_f1_and_fpr,
    compute_auroc,
    load_cnf_folder,
    mutation_injection_audit as sat_mutation_audit,
    sat_verifier,
)
from rlvr_graph_coupled_v13a import build_clause_adj_norm
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain
from rlvr_tao_magma_v14 import (
    LEAN_EQ_EXPR,
    build_rook_adj_norm,
    compute_all_action_deltas,
    magma_counterexample_energy,
    mutation_injection_audit as magma_mutation_audit,
)


def _sat_step_with_unsat(
    assign: torch.Tensor, vars_idx: torch.Tensor, signs: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (n_unsat [B], in_unsat [B,N], make [B,N], brk [B,N], unsat_c [B,M])。"""
    B, N = assign.shape
    M = vars_idx.shape[1]
    device = assign.device

    v_flat = vars_idx.reshape(B, M * 3)
    vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3)
    lit_true = vals == (signs == 1)
    sat_cnt = lit_true.sum(dim=-1)
    unsat_c = sat_cnt == 0
    n_unsat = unsat_c.sum(dim=-1)

    make = torch.zeros((B, N), device=device, dtype=torch.float32)
    brk = torch.zeros((B, N), device=device, dtype=torch.float32)

    u_exp = unsat_c.unsqueeze(-1).expand(B, M, 3).to(torch.float32)
    make.scatter_add_(1, v_flat, u_exp.reshape(B, M * 3))

    crit = ((sat_cnt == 1).unsqueeze(-1) & lit_true).to(torch.float32)
    brk.scatter_add_(1, v_flat, crit.reshape(B, M * 3))

    return n_unsat, (make > 0), make, brk, unsat_c


@torch.no_grad()
def run_sat_solver(
    mode: str,
    brain: Optional[torch.nn.Module],
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    n_vars: int,
    max_steps: int,
    seed: int,
    init_assign: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """统一 SAT 求解内核（支持 v09 / v13b / v15 / walksat / probsat），返回单轨或副本汇总所需张量。"""
    device = vars_idx.device
    B, M, _ = vars_idx.shape
    N = n_vars

    if init_assign is not None:
        assign = init_assign.clone().to(device)
    else:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        assign = torch.randint(0, 2, (B, N), generator=gen, device=device, dtype=torch.bool)

    gen_step = torch.Generator(device=device)
    gen_step.manual_seed(int(seed) + 99991)

    is_v15 = isinstance(brain, DendriticDualCorticalBrain128)
    is_v13b = isinstance(brain, ActiveCorticalDaleBrain96)
    is_v09 = isinstance(brain, DaleHRMCTMSATBrain)

    prop_static = None
    if is_v15:
        adj_static = build_clause_adj_norm(vars_idx, N)
        prop_static = _make_static_prop(adj_static, N, k_colors=1)

    if brain is not None:
        h_l = torch.zeros((B, N, brain.n_l), device=device)
        h_h = torch.zeros((B, N, brain.n_h), device=device)
        sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
        sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
        if is_v15 or is_v13b:
            h_l_prev = torch.zeros_like(h_l)
            h_h_prev = torch.zeros_like(h_h)
            u_reb = torch.zeros((B, N, brain.n_i_l), device=device)

    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vars_idx, signs)
    best_unsat = n_unsat.clone()
    solved = n_unsat == 0
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    late_stag_sum = torch.zeros((B,), device=device)
    late_start = int(max_steps * 0.75)
    b_idx = torch.arange(B, device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        if mode == "walksat":
            u_f = unsat_c.to(torch.float32)
            has_u = u_f.sum(dim=-1, keepdim=True) > 0
            c_probs = torch.where(has_u, u_f, torch.ones_like(u_f))
            c_idx = torch.multinomial(c_probs, num_samples=1, generator=gen_step).squeeze(-1)
            c_vars = vars_idx[b_idx, c_idx]  # [B, 3]
            c_brk = torch.gather(brk, 1, c_vars)  # [B, 3]
            # 以 p=0.40 随机选子句内变量，否则选最小 break
            rand_mask = torch.rand((B,), generator=gen_step, device=device) < 0.40
            rand_slot = torch.randint(0, 3, (B,), generator=gen_step, device=device)
            # 最小 break（加极小随机抖动打破平局）
            jitter = torch.rand((B, 3), generator=gen_step, device=device) * 1e-4
            min_slot = torch.argmin(c_brk + jitter, dim=-1)
            slot = torch.where(rand_mask, rand_slot, min_slot)
            act = c_vars[b_idx, slot]
        elif mode == "probsat":
            u_f = unsat_c.to(torch.float32)
            has_u = u_f.sum(dim=-1, keepdim=True) > 0
            c_probs = torch.where(has_u, u_f, torch.ones_like(u_f))
            c_idx = torch.multinomial(c_probs, num_samples=1, generator=gen_step).squeeze(-1)
            c_vars = vars_idx[b_idx, c_idx]
            c_brk = torch.gather(brk, 1, c_vars)
            # Balint & Schöning ProbSAT polynomial: (1 + break)^(-cb), cb=2.3
            w = torch.pow(1.0 + c_brk, -2.3)
            slot = torch.multinomial(w, num_samples=1, generator=gen_step).squeeze(-1)
            act = c_vars[b_idx, slot]
        else:
            assert brain is not None
            f0 = in_unsat.to(torch.float32)
            f1 = torch.clamp(make / 4.0, 0.0, 2.5)
            f2 = torch.clamp(brk / 4.0, 0.0, 2.5)
            f3 = torch.clamp((make - brk) / 4.0, 0.0, 2.5)
            f4 = torch.clamp(recency, 0.0, 2.0)
            f5 = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
            f6 = stagnation.unsqueeze(1).expand(B, N)
            x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

            if is_v15:
                prop_act = make_clause_active_propagator(vars_idx, unsat_c, make)
                logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
                    x,
                    h_l,
                    h_h,
                    h_l_prev,
                    h_h_prev,
                    sync_e,
                    sync_i,
                    u_reb,
                    prop_active=prop_act,
                    prop_static=prop_static,
                )
            elif is_v13b:
                prop_act = make_clause_active_propagator(vars_idx, unsat_c, make)
                logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
                    x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb, propagate_fn=prop_act
                )
            else:
                assert is_v09
                logits, h_l_n, h_h_n, se_n, si_n = brain.step(x, h_l, h_h, sync_e, sync_i)

            has_u = in_unsat.any(dim=-1, keepdim=True)
            eff_logits = torch.where(in_unsat | (~has_u), logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            act = torch.multinomial(probs, num_samples=1, generator=gen_step).squeeze(-1)

            m3 = active.view(B, 1, 1)
            h_l = torch.where(m3, h_l_n, h_l)
            h_h = torch.where(m3, h_h_n, h_h)
            sync_e = torch.where(m3, se_n, sync_e)
            sync_i = torch.where(m3, si_n, sync_i)
            if is_v15 or is_v13b:
                h_l_prev = torch.where(m3, h_lp_n, h_l_prev)
                h_h_prev = torch.where(m3, h_hp_n, h_h_prev)
                u_reb = torch.where(m3, ur_n, u_reb)

        new_assign = assign.clone()
        new_assign[b_idx[active], act[active]] = ~new_assign[b_idx[active], act[active]]
        assign = new_assign

        recency = recency * 0.85
        recency[b_idx[active], act[active]] = 1.0

        n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vars_idx, signs)
        improved = active & (n_unsat < best_unsat)
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )
        if t >= late_start:
            late_stag_sum += stagnation

        newly_solved = active & (n_unsat == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

    return {
        "assign": assign,
        "solved": solved,
        "best_unsat": best_unsat,
        "n_unsat": n_unsat,
        "solve_step": solve_step,
        "late_stag": late_stag_sum / max(1, max_steps - late_start + 1),
    }


@torch.no_grad()
def eval_fem_unsat_arena(
    mode: str,
    brain: Optional[torch.nn.Module],
    var_idx: torch.Tensor,   # [F, M, 3]
    lit_sign: torch.Tensor,  # [F, M, 3]
    labels: np.ndarray,      # [F] 0=SAT, 1=UNSAT
    n_vars: int,
    replicas: int,
    max_steps: int,
    seed: int,
    chunk_formulas: int = 32,
) -> Dict[str, Any]:
    """分块并行评估 F 道公式 * R 条副本的 FEM 自由能 UNSAT 判别（零 UNSAT 训练）。"""
    F_n, M, _ = var_idx.shape
    R = replicas
    device = var_idx.device

    solved_all, emin_all, emean_all, ufin_all, stag_all, smf_all = [], [], [], [], [], []
    for start in range(0, F_n, chunk_formulas):
        end = min(F_n, start + chunk_formulas)
        cf = end - start
        vi_c = var_idx[start:end].unsqueeze(1).expand(cf, R, M, 3).reshape(cf * R, M, 3).contiguous()
        ls_c = lit_sign[start:end].unsqueeze(1).expand(cf, R, M, 3).reshape(cf * R, M, 3).contiguous()

        out = run_sat_solver(mode, brain, vi_c, ls_c, n_vars, max_steps, seed=seed + start * 13)
        solved_all.append(out["solved"].view(cf, R).any(dim=1).cpu().numpy())
        emin_all.append(out["best_unsat"].view(cf, R).min(dim=1).values.float().cpu().numpy())
        emean_all.append(out["best_unsat"].view(cf, R).float().mean(dim=1).cpu().numpy())
        ufin_all.append(out["n_unsat"].view(cf, R).float().mean(dim=1).cpu().numpy())
        stag_all.append(out["late_stag"].view(cf, R).mean(dim=1).cpu().numpy())

        p_true = out["assign"].view(cf, R, n_vars).float().mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
        ent = -(p_true * torch.log2(p_true) + (1.0 - p_true) * torch.log2(1.0 - p_true))
        smf_all.append(ent.mean(dim=1).cpu().numpy())

    solved_f = np.concatenate(solved_all)
    e_min_f = np.concatenate(emin_all)
    e_mean_f = np.concatenate(emean_all)
    u_fin_f = np.concatenate(ufin_all)
    stag_f = np.concatenate(stag_all)
    s_mf_f = np.concatenate(smf_all)

    # 绝对红线：官方 UNSAT 公式上绝不允许出现 1 例假阳性 SAT
    false_sat_on_unsat = int(np.sum(solved_f[labels == 1]))
    assert false_sat_on_unsat == 0, f"CRITICAL: {false_sat_on_unsat} false SAT on official UNSAT!"

    cert_sat_on_sat = float(np.mean(solved_f[labels == 0]))
    # 朴素判别（解出=SAT，未解出=UNSAT）
    raw_pred = (~solved_f).astype(np.int64)
    raw_acc = float(np.mean(raw_pred == labels))

    fem_score = np.where(
        solved_f,
        -10.0,
        e_min_f + 0.35 * e_mean_f + 0.15 * u_fin_f + 0.30 * stag_f - 0.50 * s_mf_f,
    )
    auroc = compute_auroc(labels, fem_score)
    thr_stats = best_f1_and_fpr(labels, fem_score)
    return {
        "cert_sat_on_sat": round(cert_sat_on_sat, 4),
        "false_sat_on_unsat": false_sat_on_unsat,
        "raw_acc": round(raw_acc, 4),
        "fem_auroc": auroc,
        **thr_stats,
        "sat_mean_e_min": round(float(np.mean(e_min_f[labels == 0])), 3),
        "unsat_mean_e_min": round(float(np.mean(e_min_f[labels == 1])), 3),
        "sat_mean_s_mf": round(float(np.mean(s_mf_f[labels == 0])), 4),
        "unsat_mean_s_mf": round(float(np.mean(s_mf_f[labels == 1])), 4),
    }


@torch.no_grad()
def run_magma_n5_solver(
    mode: str,
    brain: Optional[torch.nn.Module],
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int,
    max_steps: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """官方陶哲轩 n=5 (5^25 = 2.98e17) Magma 反例求解器（支持 v15 / v13b / v09 / sa / minconf）。"""
    B = batch_size
    N_cells = n * n
    K = n
    A = N_cells * K

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device, dtype=torch.long)

    is_v15 = isinstance(brain, DendriticDualCorticalBrain128)
    is_v13b = isinstance(brain, ActiveCorticalDaleBrain96)
    is_v09 = isinstance(brain, DaleHRMCTMSATBrain)

    adj_rook = build_rook_adj_norm(n, B, device)
    prop_static = _make_static_prop(adj_rook, N_cells, k_colors=K) if is_v15 else None

    if brain is not None:
        h_l = torch.zeros((B, A, brain.n_l), device=device)
        h_h = torch.zeros((B, A, brain.n_h), device=device)
        sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
        sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
        if is_v15 or is_v13b:
            h_l_prev = torch.zeros_like(h_l)
            h_h_prev = torch.zeros_like(h_h)
            u_reb = torch.zeros((B, A, brain.n_i_l), device=device)

    recency = torch.zeros((B, N_cells), device=device)
    stagnation = torch.zeros((B,), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_E = cur_E.clone()
    best_table = T.clone()
    solved = (v1 == 0) & (v2 > 0)
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        delta_E = cand_E - cur_E.view(B, 1, 1)
        make_k = F.relu(-delta_E).to(torch.float32)
        break_k = F.relu(delta_E).to(torch.float32)

        cur_val = T.reshape(B, N_cells)
        val_grid = torch.arange(K, device=device).view(1, 1, K)
        valid_act = (val_grid != cur_val.unsqueeze(-1)).reshape(B, A)

        if mode == "minconf":
            # 20% 随机探索，80% 最小冲突（带随机平局打破）
            rand_m = torch.rand((B,), generator=gen, device=device) < 0.20
            rand_p = valid_act.to(torch.float32)
            rand_a = torch.multinomial(rand_p, num_samples=1, generator=gen).squeeze(-1)
            score = torch.where(valid_act, delta_E.reshape(B, A).to(torch.float32), torch.full((B, A), 1e9, device=device))
            jitter = torch.rand((B, A), generator=gen, device=device) * 1e-3
            best_a = torch.argmin(score + jitter, dim=-1)
            action = torch.where(rand_m, rand_a, best_a)
        elif mode == "sa":
            temp = 2.5 * ((0.15 / 2.5) ** (t / float(max_steps)))
            sa_logits = torch.where(valid_act, -delta_E.reshape(B, A) / temp, torch.full((B, A), -1e9, device=device))
            probs = F.softmax(sa_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        else:
            assert brain is not None
            f0 = valid_act.to(torch.float32)
            f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
            f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
            f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
            f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N_cells, K).reshape(B, A), 0.0, 2.0)
            f5 = (cur_E.to(torch.float32) / max_norm).unsqueeze(1).expand(B, A)
            f6 = stagnation.unsqueeze(1).expand(B, A)
            x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

            if is_v15 or is_v13b:
                cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
                adj_act = adj_rook * cell_active.transpose(1, 2)
                adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
                prop_act = _make_static_prop(adj_act, N_cells, k_colors=K)
                if is_v15:
                    logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
                        x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb,
                        prop_active=prop_act, prop_static=prop_static,
                    )
                else:
                    logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
                        x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb,
                        propagate_fn=prop_act,
                    )
            else:
                assert is_v09
                logits, h_l_n, h_h_n, se_n, si_n = brain.step(x, h_l, h_h, sync_e, sync_i)

            eff_logits = torch.where(valid_act, logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

            m3 = active.view(B, 1, 1)
            h_l = torch.where(m3, h_l_n, h_l)
            h_h = torch.where(m3, h_h_n, h_h)
            sync_e = torch.where(m3, se_n, sync_e)
            sync_i = torch.where(m3, si_n, sync_i)
            if is_v15 or is_v13b:
                h_l_prev = torch.where(m3, h_lp_n, h_l_prev)
                h_h_prev = torch.where(m3, h_hp_n, h_h_prev)
                u_reb = torch.where(m3, ur_n, u_reb)

        cell_act = action // K
        val_act = action % K
        r_act = cell_act // n
        c_act = cell_act % n

        T_new = T.clone()
        T_new[b_idx[active], r_act[active], c_act[active]] = val_act[active]
        T = T_new

        recency = recency * 0.85
        recency[b_idx[active], cell_act[active]] = 1.0

        cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
        improved = active & (cur_E < best_E)
        best_E = torch.minimum(best_E, cur_E)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )
        newly_solved = active & (v1 == 0) & (v2 > 0)
        if bool(newly_solved.any().item()):
            best_table = torch.where(newly_solved.view(B, 1, 1), T, best_table)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

    witness_table = None
    if bool(solved.any().item()):
        idx0 = int(torch.nonzero(solved, as_tuple=False)[0].item())
        w_t = best_table[idx0 : idx0 + 1]
        e_chk, v1_chk, v2_chk = magma_counterexample_energy(w_t, eq_premise, eq_conclusion)
        assert int(e_chk.item()) == 0 and int(v1_chk.item()) == 0 and int(v2_chk.item()) > 0
        witness_table = w_t[0].cpu().tolist()

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "any_solved": bool(solved.any().item()),
        "min_energy": int(best_E.min().item()),
        "mean_best_energy": round(float(best_E.float().mean().item()), 2),
        "mean_steps_solved": round(float(solve_step[solved].float().mean().item()), 1) if solved.any() else float(max_steps),
        "witness_table": witness_table,
    }


def export_lean4_n5(witnesses: List[Dict[str, Any]], out_path: str) -> None:
    lines = [
        "-- Auto-generated by evo-mind v2.0 (Frozen <= 256 KB Biological Dale-Safe Micro-Brain)",
        "-- Terence Tao Equational Theories Project (teorth/equational_theories) n=5 (5^25 = 2.98e17) Counterexamples",
        "-- Every theorem below is directly machine-checkable in Lean 4 via `by decide`.",
        "",
    ]
    for w in witnesses:
        name = w["task"]
        n = w["n"]
        e1, e2 = w["eq_premise"], w["eq_conclusion"]
        tbl = w["table"]
        q1, expr1 = LEAN_EQ_EXPR[e1]
        q2, expr2 = LEAN_EQ_EXPR[e2]
        lines.append(f"-- Discovered zero-shot by {w['solver']}")
        lines.append(f"namespace {name}")
        lines.append(f"def op (a b : Fin {n}) : Fin {n} :=")
        lines.append("  match a.val, b.val with")
        for r in range(n):
            for c in range(n):
                lines.append(f"  | {r}, {c} => ⟨{tbl[r][c]}, by decide⟩")
        lines.append("  | _, _ => ⟨0, by decide⟩")
        lines.append("")
        lines.append(f"theorem counterexample_Eq{e1}_not_Eq{e2} :")
        lines.append(f"    (∀ {q1.format(n=n)}, {expr1}) ∧ ¬(∀ {q2.format(n=n)}, {expr2}) := by")
        lines.append("  decide")
        lines.append(f"end {name}")
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    print(f"=== evo-mind v2.0 Grand Finale: Ultimate Frozen <= 256 KB Cross-Domain Benchmark on {device} ===", flush=True)

    # 0. Mandatory Anti-Cheat & Biological Constraint Audits
    assert sat_mutation_audit(device), "SAT Mutation-Injection Audit FAILED!"
    assert magma_mutation_audit(device), "Magma Mutation-Injection Audit FAILED!"
    print("[Audit] SAT & Tao Magma Mutation-Injection Anti-Cheat PASSED.", flush=True)

    ckpt_paths = {
        "v09_Universal_48": "results/v09_universal_weights.pt",
        "v13b_ActiveCortical_96": "results/v13b_active_cortical_96_weights.pt",
        "v15_DendriticDual_128": "results/v15_dendritic_dual_128_weights.pt",
    }
    sizes = {k: os.path.getsize(p) for k, p in ckpt_paths.items()}
    for k, sz in sizes.items():
        assert sz <= 262144, f"{k} exceeds 256 KB limit: {sz} bytes"

    brain_v09 = DaleHRMCTMSATBrain().to(device)
    brain_v09.load_state_dict(torch.load(ckpt_paths["v09_Universal_48"], map_location=device, weights_only=True))
    brain_v09.eval()

    brain_v13b = ActiveCorticalDaleBrain96().to(device)
    brain_v13b.load_state_dict(torch.load(ckpt_paths["v13b_ActiveCortical_96"], map_location=device, weights_only=True))
    brain_v13b.eval()

    brain_v15 = DendriticDualCorticalBrain128().to(device)
    brain_v15.load_state_dict(torch.load(ckpt_paths["v15_DendriticDual_128"], map_location=device, weights_only=True))
    brain_v15.eval()

    dale_v = {
        "v09_Universal_48": int(brain_v09.count_dale_violations()),
        "v13b_ActiveCortical_96": int(brain_v13b.count_dale_violations()),
        "v15_DendriticDual_128": int(brain_v15.count_dale_violations()),
    }
    for k, dv in dale_v.items():
        assert dv == 0, f"Dale violation in {k}: {dv}"
    print(f"[Audit] Frozen checkpoints <= 256 KB & dale_violations == 0: {sizes}", flush=True)

    results: Dict[str, Any] = {
        "version": "evo-mind v2.0 Grand Finale (100% Frozen <= 256 KB Cross-Domain Stress Benchmark)",
        "device": str(device),
        "checkpoint_bytes": sizes,
        "dale_violations": dale_v,
        "mutation_audits_passed": {"sat": True, "magma": True},
        "arena1_satlib_uf250": {},
        "arena2_fem_unsat_uf100_uuf100": {},
        "arena3_tao_magma_n5": {},
    }

    # ==================== ARENA 1: Official UBC SATLIB uf250-1065 (N=250, 12.5x Scale Jump!) ====================
    print("\n--- [Arena 1] Official UBC SATLIB uf250-1065 (64 instances, N=250, M=1065, T=1500) ---", flush=True)
    vi250, ls250, n250, m250 = load_cnf_folder("data/satlib/uf250-1065", limit=64)
    vi250, ls250 = vi250.to(device), ls250.to(device)
    gen_init = torch.Generator(device=device)
    gen_init.manual_seed(20270250)
    init250 = torch.randint(0, 2, (64, n250), generator=gen_init, device=device, dtype=torch.bool)

    sat_solvers = [
        ("v15_DendriticDual_128", "brain", brain_v15),
        ("v13b_ActiveCortical_96", "brain", brain_v13b),
        ("v09_Universal_48", "brain", brain_v09),
        ("ProbSAT_cb23", "probsat", None),
        ("WalkSAT_p040", "walksat", None),
    ]
    for name, mode, br in sat_solvers:
        t0 = time.time()
        out = run_sat_solver(mode, br, vi250, ls250, n250, max_steps=1500, seed=250, init_assign=init250)
        dt = time.time() - t0
        sr = float(out["solved"].float().mean().item())
        mean_bu = float(out["best_unsat"].float().mean().item())
        min_bu = int(out["best_unsat"].min().item())
        ms = float(out["solve_step"][out["solved"]].float().mean().item()) if out["solved"].any() else 1500.0
        results["arena1_satlib_uf250"][name] = {
            "solve_rate": round(sr, 4),
            "solved_count": int(out["solved"].sum().item()),
            "total": 64,
            "mean_best_unsat": round(mean_bu, 2),
            "min_best_unsat": min_bu,
            "mean_steps_solved": round(ms, 1),
            "wall_s": round(dt, 2),
        }
        print(f"  {name:24s} | SR={sr:.4f} ({int(out['solved'].sum().item()):2d}/64) | meanBestE={mean_bu:.2f} | minE={min_bu} | steps={ms:.1f} | {dt:.1f}s", flush=True)

    # ==================== ARENA 2: Official UBC SATLIB uf100 + uuf100 FEM UNSAT Detection ====================
    print("\n--- [Arena 2] Official UBC SATLIB uf100 + uuf100 (64+64=128, R=8, T=800) FEM UNSAT ---", flush=True)
    vi_s100, ls_s100, n100, _ = load_cnf_folder("data/satlib/uf100-430", limit=64)
    vi_u100, ls_u100, _, _ = load_cnf_folder("data/satlib/uuf100-430", limit=64)
    vi_mix = torch.cat([vi_s100, vi_u100], dim=0).to(device)
    ls_mix = torch.cat([ls_s100, ls_u100], dim=0).to(device)
    labels_mix = np.array([0] * 64 + [1] * 64, dtype=np.int64)

    fem_solvers = [
        ("v15_DendriticDual_128", "brain", brain_v15),
        ("v13b_ActiveCortical_96", "brain", brain_v13b),
        ("v09_Universal_48", "brain", brain_v09),
        ("WalkSAT_p040", "walksat", None),
    ]
    for name, mode, br in fem_solvers:
        t0 = time.time()
        res_fem = eval_fem_unsat_arena(
            mode, br, vi_mix, ls_mix, labels_mix, n_vars=n100, replicas=8, max_steps=800, seed=1008, chunk_formulas=32
        )
        dt = time.time() - t0
        res_fem["wall_s"] = round(dt, 2)
        results["arena2_fem_unsat_uf100_uuf100"][name] = res_fem
        print(
            f"  {name:24s} | CertSAT={res_fem['cert_sat_on_sat']:.4f} | FalseSAT={res_fem['false_sat_on_unsat']} | "
            f"RawAcc={res_fem['raw_acc']:.4f} | AUROC={res_fem['fem_auroc']:.4f} | Rec@5%FPR={res_fem['unsat_recall_at_5pct_fpr']:.4f} | {dt:.1f}s",
            flush=True,
        )

    # ==================== ARENA 3: Official Tao Equational Theories n=5 (5^25 = 2.98e17) ====================
    print("\n--- [Arena 3] Official Tao Equational Theories n=5 (5^25 = 2.98e17, B=32, T=400) ---", flush=True)
    TAO_N5 = [
        ("Eq14_not_Eq4512_n5", 5, 14, 4512, 400),
        ("Eq387_not_Eq46_n5", 5, 387, 46, 400),
        ("Eq381_not_Eq43_n5", 5, 381, 43, 400),
        ("Eq543_not_Eq43_n5", 5, 543, 43, 400),
    ]
    magma_solvers = [
        ("v15_DendriticDual_128", "brain", brain_v15),
        ("v13b_ActiveCortical_96", "brain", brain_v13b),
        ("v09_Universal_48", "brain", brain_v09),
        ("SimAnnealing", "sa", None),
        ("MinConflicts_p020", "minconf", None),
    ]
    lean_witnesses: List[Dict[str, Any]] = []
    magma_summary_rates: Dict[str, List[float]] = {s[0]: [] for s in magma_solvers}
    magma_summary_solved: Dict[str, int] = {s[0]: 0 for s in magma_solvers}

    for task_name, n, e1, e2, max_s in TAO_N5:
        t_rec: Dict[str, Any] = {"n": n, "search_space": int(n ** (n * n)), "eq_premise": e1, "eq_conclusion": e2}
        saved_w = False
        row_s = []
        for s_name, s_mode, s_br in magma_solvers:
            r = run_magma_n5_solver(s_mode, s_br, n, e1, e2, batch_size=32, max_steps=max_s, seed=5000 + e1, device=device)
            w_tbl = r.pop("witness_table")
            t_rec[s_name] = r
            magma_summary_rates[s_name].append(r["solve_rate"])
            if r["any_solved"]:
                magma_summary_solved[s_name] += 1
            row_s.append(f"{s_name.split('_')[0]}={r['solve_rate']:.2f}(E={r['min_energy']})")
            if (not saved_w) and s_mode == "brain" and (w_tbl is not None):
                lean_witnesses.append({
                    "task": task_name, "n": n, "eq_premise": e1, "eq_conclusion": e2, "solver": s_name, "table": w_tbl
                })
                saved_w = True
        results["arena3_tao_magma_n5"][task_name] = t_rec
        print(f"  {task_name:20s} | " + " | ".join(row_s), flush=True)

    results["arena3_tao_magma_n5_summary"] = {
        s_name: {
            "tasks_solved": magma_summary_solved[s_name],
            "total_tasks": len(TAO_N5),
            "mean_solve_rate": round(float(np.mean(magma_summary_rates[s_name])), 4),
        }
        for s_name, _, _ in magma_solvers
    }

    lean_path = "results/v20_tao_magma_n5_lean4.lean"
    export_lean4_n5(lean_witnesses, lean_path)
    results["lean4_n5_witnesses_exported"] = len(lean_witnesses)
    results["lean4_n5_path"] = lean_path
    results["total_wall_s"] = round(time.time() - t_all, 2)

    out_json = "results/v20_grand_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved {out_json} & {lean_path} ({len(lean_witnesses)} Lean 4 n=5 witnesses) in {results['total_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
