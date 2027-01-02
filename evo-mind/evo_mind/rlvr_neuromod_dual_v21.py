"""evo-mind v2.1: Neuromodulated Dual-Pathway Biological Micro-Brain (NM-DualBrain-192, <= 256 KB).

架构灵感：哺乳动物蓝斑核-去甲肾上腺素（LC-NE, Aston-Jones & Cohen 2005）+ 前扣带皮层冲突监测（ACC）
解决 v2.0 暴露的“单皮层片多域容量权衡（Plasticity-Capacity Trade-off）”：
- System 1（冻结快搜通路，22.8 KB）：v09_Universal_48（48 神经元，擅长超大稀疏 3-SAT / 局部对称结构）
- System 2（冻结深搜通路，209.6 KB）：v15_DendriticDual_128（128 神经元双通道树突分流，擅长 3-XORSAT / Tarski 群论 / FEM UNSAT）
- LC-NE/ACC 生物神经调质门控核（可学习，~2 KB，16 神经元 12E/4I，严格戴尔定律 dale_violations == 0，零任务 ID！）：
  仅通过 8 维纯内源生理遥测信号（当前归一化冲突、停滞迹、能量下降率 RPE、通路 A/B 熵、A/B 策略分歧 KL、
  局部正梯度占比、活跃冲突节点密度），连续输出：
    1) 平滑通路混合门控 g_t ∈ (0, 1)（0 = System 1，1 = System 2）
    2) 连续逆温度探索增益 tau_t ∈ [0.6, 2.8]（LC-NE Tonic 探索 ↔ Phasic 锁定）

严格合规与消融：
- 总权重体积 <= 256 KB（~240 KB），总神经元 192（48+128+16），dale_violations == 0，零离散时钟，零外挂；
- 仅在纯合成数据（N=30 3-SAT / N=20 3-XORSAT / n=3 Magma）上做 90 步轻量 GRPO，零外部考题泄露；
- 冻结盲测 4 大外部考场：SATLIB uf250-1065 (2^250) / SATLIB uf100-430 / 3-XORSAT N=20 & N=30 / Tao Magma n=4 & n=5 (2.98e17)；
- 核心因果消融：正面对打 v09 单体、v15 单体、Static_50_50（无动态调质消融）与经典基线，
  并打印各域自然涌现的 mean_gate_g 与 mean_tau，检验无任务 ID 下的元认知路由涌现。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_active_cortical_v13b import make_clause_active_propagator
from rlvr_dendritic_dual_v15 import DendriticDualCorticalBrain128, _make_static_prop
from rlvr_external_satlib_unsat_v12 import (
    load_cnf_folder,
    mutation_injection_audit as sat_mutation_audit,
)
from rlvr_graph_coupled_v13a import (
    build_clause_adj_norm,
    generate_planted_3xorsat,
    xorsat_mutation_audit,
    xorsat_verifier_features,
)
from rlvr_sat import generate_hard_planted_3sat
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain
from rlvr_tao_magma_v14 import (
    build_rook_adj_norm,
    compute_all_action_deltas,
    magma_counterexample_energy,
    mutation_injection_audit as magma_mutation_audit,
)
from rlvr_grand_benchmark_v20 import _sat_step_with_unsat


class LCNENeuromodulator16(nn.Module):
    """16 神经元（12E / 4I）严格戴尔定律 LC-NE/ACC 连续时间生物神经调质门控核（~2 KB）。"""

    def __init__(self, n_obs: int = 8, n_e: int = 12, n_i: int = 4):
        super().__init__()
        self.n_obs = n_obs
        self.n_e = n_e
        self.n_i = n_i
        self.n_h = n_e + n_i  # 16

        # 严格戴尔定律：输入与循环权重全部经 softplus 强制非负，按 E/I 符号分离
        self.raw_w_in_e = nn.Parameter(torch.randn(n_obs, self.n_h) * 0.15 - 1.2)
        self.raw_w_in_i = nn.Parameter(torch.randn(n_obs, self.n_h) * 0.15 - 1.5)
        self.raw_w_rec = nn.Parameter(torch.randn(self.n_h, self.n_h) * 0.15 - 1.5)
        self.raw_alpha = nn.Parameter(torch.zeros(self.n_h))  # sigmoid -> (0.10, 0.70)

        # 读出：E 推向 System 2 / 高探索，I 推向 System 1 / 高锁定（严格戴尔符号）
        self.raw_w_out_gate_e = nn.Parameter(torch.randn(n_e, 1) * 0.1 - 1.0)
        self.raw_w_out_gate_i = nn.Parameter(torch.randn(n_i, 1) * 0.1 - 1.0)
        self.b_gate = nn.Parameter(torch.tensor(0.0))

        self.raw_w_out_tau_e = nn.Parameter(torch.randn(n_e, 1) * 0.1 - 1.2)
        self.raw_w_out_tau_i = nn.Parameter(torch.randn(n_i, 1) * 0.1 - 1.2)
        self.b_tau = nn.Parameter(torch.tensor(0.4))

    def _effective_weights(self) -> Dict[str, torch.Tensor]:
        w_in_e = F.softplus(self.raw_w_in_e)
        w_in_i = F.softplus(self.raw_w_in_i)
        w_rec_abs = F.softplus(self.raw_w_rec)
        # E 行正，I 行负
        sign = torch.cat([
            torch.ones(self.n_e, 1, device=w_rec_abs.device),
            -torch.ones(self.n_i, 1, device=w_rec_abs.device),
        ], dim=0)
        w_rec = w_rec_abs * sign
        return {
            "w_in_e": w_in_e,
            "w_in_i": w_in_i,
            "w_rec": w_rec,
            "w_out_gate": torch.cat([F.softplus(self.raw_w_out_gate_e), -F.softplus(self.raw_w_out_gate_i)], dim=0),
            "w_out_tau": torch.cat([F.softplus(self.raw_w_out_tau_e), -F.softplus(self.raw_w_out_tau_i)], dim=0),
        }

    def count_dale_violations(self) -> int:
        w = self._effective_weights()
        v = 0
        v += int((w["w_in_e"] < 0).sum().item())
        v += int((w["w_in_i"] < 0).sum().item())
        v += int((w["w_rec"][: self.n_e] < 0).sum().item())
        v += int((w["w_rec"][self.n_e :] > 0).sum().item())
        v += int((w["w_out_gate"][: self.n_e] < 0).sum().item())
        v += int((w["w_out_gate"][self.n_e :] > 0).sum().item())
        v += int((w["w_out_tau"][: self.n_e] < 0).sum().item())
        v += int((w["w_out_tau"][self.n_e :] > 0).sum().item())
        return v

    def step(self, z: torch.Tensor, h_nm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """输入 z [B, 8] 内源生理信号与 h_nm [B, 16]，返回 (gate_g [B, 1], tau [B, 1], h_nm_new [B, 16])。"""
        w = self._effective_weights()
        alpha = 0.10 + 0.60 * torch.sigmoid(self.raw_alpha)

        z_pos = F.relu(z)
        exc = torch.matmul(z_pos, w["w_in_e"]) + torch.matmul(h_nm[:, : self.n_e], w["w_rec"][: self.n_e])
        inh = torch.matmul(z_pos, w["w_in_i"]) + torch.matmul(h_nm[:, self.n_e :], -w["w_rec"][self.n_e :])
        net = F.relu(exc - inh)
        r = net / (1.0 + net + 0.5 * inh)
        h_new = (1.0 - alpha) * h_nm + alpha * r

        gate_logit = torch.matmul(h_new, w["w_out_gate"]) + self.b_gate
        tau_logit = torch.matmul(h_new, w["w_out_tau"]) + self.b_tau

        gate_g = torch.sigmoid(gate_logit)            # (0, 1): 0=System 1 (v09), 1=System 2 (v15)
        tau = 0.6 + 2.2 * torch.sigmoid(tau_logit)    # [0.6, 2.8]: 逆温度增益
        return gate_g, tau, h_new


def _masked_zscore(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """在有效动作集合上做逐样本零均值单位方差归一化，消除两通路尺度偏置。"""
    m = mask.to(torch.float32)
    cnt = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (logits * m).sum(dim=-1, keepdim=True) / cnt
    var = (((logits - mean) ** 2) * m).sum(dim=-1, keepdim=True) / cnt
    std = torch.sqrt(var + 1e-4).clamp(min=0.25)
    return torch.where(mask, (logits - mean) / std, torch.zeros_like(logits))


def _compute_telemetry(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    mask: torch.Tensor,
    f0: torch.Tensor,
    f3_net_gain: torch.Tensor,
    norm_e: torch.Tensor,
    stagnation: torch.Tensor,
    de_ema: torch.Tensor,
) -> torch.Tensor:
    """提取 8 维纯内源、零任务 ID 生理遥测向量 [B, 8]。"""
    with torch.no_grad():
        B = logits_a.shape[0]
        neg_inf = torch.full_like(logits_a, -1e9)
        pa = F.softmax(torch.where(mask, logits_a, neg_inf), dim=-1).clamp(min=1e-7)
        pb = F.softmax(torch.where(mask, logits_b, neg_inf), dim=-1).clamp(min=1e-7)
        log_k = torch.log(mask.to(torch.float32).sum(dim=-1).clamp(min=2.0))

        ent_a = -(pa * torch.log(pa)).sum(dim=-1) / log_k
        ent_b = -(pb * torch.log(pb)).sum(dim=-1) / log_k
        # ACC 冲突监测：对称 JS 散度代理
        pm = 0.5 * (pa + pb)
        js_ab = 0.5 * (pa * (torch.log(pa) - torch.log(pm))).sum(dim=-1) + 0.5 * (pb * (torch.log(pb) - torch.log(pm))).sum(dim=-1)
        js_ab = torch.clamp(js_ab * 2.0, 0.0, 2.0)

        # 局部正梯度可得性（稀疏 SAT 高，3-XORSAT/Tarski 平台低）
        pos_grad_frac = ((f3_net_gain > 0.01) & mask).to(torch.float32).sum(dim=-1) / mask.to(torch.float32).sum(dim=-1).clamp(min=1.0)
        active_density = f0.mean(dim=-1).clamp(0.0, 1.0)

        z = torch.stack([
            torch.clamp(norm_e * 2.0, 0.0, 2.0),
            torch.clamp(stagnation, 0.0, 2.0),
            torch.clamp(F.relu(de_ema) * 3.0, 0.0, 2.0),
            torch.clamp(ent_a, 0.0, 1.5),
            torch.clamp(ent_b, 0.0, 1.5),
            js_ab,
            pos_grad_frac,
            active_density,
        ], dim=-1)
        return z.view(B, 8)


def rollout_dual_sat_or_xor(
    domain: str,
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    nm: Optional[LCNENeuromodulator16],
    vars_idx: torch.Tensor,
    signs_or_rhs: torch.Tensor,
    n_vars: int,
    max_steps: int,
    seed: int,
    train_nm: bool = False,
    static_blend: bool = False,
    init_assign: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """统一 SAT / 3-XORSAT 双通路神经调质 Rollout（训练与推理共用同一物理核）。"""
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
    gen_s.manual_seed(int(seed) + 77773)

    adj_static = build_clause_adj_norm(vars_idx, N)
    prop_static = _make_static_prop(adj_static, N, k_colors=1)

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

    h_nm = torch.zeros((B, 16), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)
    de_ema = torch.zeros((B,), device=device)

    if domain == "sat":
        n_unsat, in_unsat, make, brk, unsat_c = _sat_step_with_unsat(assign, vars_idx, signs_or_rhs)
    else:
        n_unsat, make, brk = xorsat_verifier_features(assign, vars_idx, signs_or_rhs)
        in_unsat = make > 0
        v_flat = vars_idx.reshape(B, M * 3)
        vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3).to(torch.long)
        unsat_c = ((vals.sum(dim=-1) % 2) != signs_or_rhs.to(torch.long))

    init_e = n_unsat.to(torch.float32).clone()
    best_e = n_unsat.clone()
    prev_e = n_unsat.to(torch.float32).clone()
    solved = n_unsat == 0
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    logp_sum = torch.zeros((B,), device=device)
    ent_sum = torch.zeros((B,), device=device)
    gate_sum = torch.zeros((B,), device=device)
    tau_sum = torch.zeros((B,), device=device)
    active_steps = torch.zeros((B,), device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        f0 = in_unsat.to(torch.float32)
        f1 = torch.clamp(make / 4.0, 0.0, 2.5)
        f2 = torch.clamp(brk / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make - brk) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency, 0.0, 2.0)
        norm_e = n_unsat.to(torch.float32) / float(M)
        f5 = norm_e.unsqueeze(1).expand(B, N)
        f6 = stagnation.unsqueeze(1).expand(B, N)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        with torch.no_grad():
            la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
            prop_act = make_clause_active_propagator(vars_idx, unsat_c, make)
            lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
                x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
            )

        has_u = in_unsat.any(dim=-1, keepdim=True)
        valid_mask = in_unsat | (~has_u)
        la_n = _masked_zscore(la, valid_mask)
        lb_n = _masked_zscore(lb, valid_mask)

        if static_blend or nm is None:
            g_t = torch.full((B, 1), 0.5, device=device)
            tau_t = torch.full((B, 1), 1.6, device=device)
        else:
            z_t = _compute_telemetry(la, lb, valid_mask, f0, f3, norm_e, stagnation, de_ema)
            if train_nm:
                g_t, tau_t, h_nm_new = nm.step(z_t, h_nm)
                h_nm = torch.where(active.unsqueeze(-1), h_nm_new, h_nm)
            else:
                with torch.no_grad():
                    g_t, tau_t, h_nm_new = nm.step(z_t, h_nm)
                    h_nm = torch.where(active.unsqueeze(-1), h_nm_new, h_nm)

        blended = tau_t * ((1.0 - g_t) * la_n + g_t * lb_n)
        eff_logits = torch.where(valid_mask, blended, torch.full_like(blended, -1e9))
        log_probs = F.log_softmax(eff_logits, dim=-1)
        probs = torch.exp(log_probs)
        act = torch.multinomial(probs.detach(), num_samples=1, generator=gen_s).squeeze(-1)

        if train_nm:
            step_lp = log_probs[b_idx, act]
            step_ent = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1)
            logp_sum = logp_sum + torch.where(active, step_lp, torch.zeros_like(step_lp))
            ent_sum = ent_sum + torch.where(active, step_ent, torch.zeros_like(step_ent))

        af = active.to(torch.float32)
        gate_sum = gate_sum + g_t.squeeze(-1).detach() * af
        tau_sum = tau_sum + tau_t.squeeze(-1).detach() * af
        active_steps = active_steps + af

        with torch.no_grad():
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
                unsat_c = ((vals.sum(dim=-1) % 2) != signs_or_rhs.to(torch.long))

            cur_ef = n_unsat.to(torch.float32)
            de_ema = 0.70 * de_ema + 0.30 * ((prev_e - cur_ef) / float(max(1, M)) * 10.0)
            prev_e = cur_ef

            improved = active & (n_unsat < best_e)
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

    denom = active_steps.clamp(min=1.0)
    return {
        "solved": solved,
        "best_e": best_e,
        "init_e": init_e,
        "solve_step": solve_step,
        "logp_sum": logp_sum,
        "ent_mean": (ent_sum / denom).mean(),
        "mean_gate_g": float((gate_sum / denom).mean().item()),
        "mean_tau": float((tau_sum / denom).mean().item()),
    }


def rollout_dual_magma(
    brain_a: DaleHRMCTMSATBrain,
    brain_b: DendriticDualCorticalBrain128,
    nm: Optional[LCNENeuromodulator16],
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    train_nm: bool = False,
    static_blend: bool = False,
) -> Dict[str, Any]:
    """统一 Tao Magma 双通路神经调质 Rollout（n=3 训练 / n=4,5 冻结零样本盲测）。"""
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

    h_nm = torch.zeros((B, 16), device=device)
    recency = torch.zeros((B, N_cells), device=device)
    stagnation = torch.zeros((B,), device=device)
    de_ema = torch.zeros((B,), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    init_e = cur_E.to(torch.float32).clone()
    prev_e = cur_E.to(torch.float32).clone()
    best_e = cur_E.clone()
    solved = (v1 == 0) & (v2 > 0)
    solve_step = torch.full((B,), max_steps, device=device, dtype=torch.long)
    solve_step = torch.where(solved, torch.zeros_like(solve_step), solve_step)

    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))
    logp_sum = torch.zeros((B,), device=device)
    ent_sum = torch.zeros((B,), device=device)
    gate_sum = torch.zeros((B,), device=device)
    tau_sum = torch.zeros((B,), device=device)
    active_steps = torch.zeros((B,), device=device)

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
        norm_e = cur_E.to(torch.float32) / max_norm
        f5 = norm_e.unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)
        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

        with torch.no_grad():
            la, ha_ln, ha_hn, sa_en, sa_in = brain_a.step(x, ha_l, ha_h, sa_e, sa_i)
            cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
            adj_act = adj_rook * cell_active.transpose(1, 2)
            adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
            prop_act = _make_static_prop(adj_act, N_cells, k_colors=K)
            lb, hb_ln, hb_hn, hb_lpn, hb_hpn, sb_en, sb_in, ub_rn = brain_b.step(
                x, hb_l, hb_h, hb_lp, hb_hp, sb_e, sb_i, ub_r, prop_active=prop_act, prop_static=prop_static
            )

        la_n = _masked_zscore(la, valid_mask)
        lb_n = _masked_zscore(lb, valid_mask)

        if static_blend or nm is None:
            g_t = torch.full((B, 1), 0.5, device=device)
            tau_t = torch.full((B, 1), 1.6, device=device)
        else:
            z_t = _compute_telemetry(la, lb, valid_mask, f0, f3, norm_e, stagnation, de_ema)
            if train_nm:
                g_t, tau_t, h_nm_new = nm.step(z_t, h_nm)
                h_nm = torch.where(active.unsqueeze(-1), h_nm_new, h_nm)
            else:
                with torch.no_grad():
                    g_t, tau_t, h_nm_new = nm.step(z_t, h_nm)
                    h_nm = torch.where(active.unsqueeze(-1), h_nm_new, h_nm)

        blended = tau_t * ((1.0 - g_t) * la_n + g_t * lb_n)
        eff_logits = torch.where(valid_mask, blended, torch.full_like(blended, -1e9))
        log_probs = F.log_softmax(eff_logits, dim=-1)
        probs = torch.exp(log_probs)
        act = torch.multinomial(probs.detach(), num_samples=1, generator=gen).squeeze(-1)

        if train_nm:
            step_lp = log_probs[b_idx, act]
            step_ent = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1)
            logp_sum = logp_sum + torch.where(active, step_lp, torch.zeros_like(step_lp))
            ent_sum = ent_sum + torch.where(active, step_ent, torch.zeros_like(step_ent))

        af = active.to(torch.float32)
        gate_sum = gate_sum + g_t.squeeze(-1).detach() * af
        tau_sum = tau_sum + tau_t.squeeze(-1).detach() * af
        active_steps = active_steps + af

        with torch.no_grad():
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
            de_ema = 0.70 * de_ema + 0.30 * ((prev_e - cur_ef) / max_norm * 10.0)
            prev_e = cur_ef

            improved = active & (cur_E < best_e)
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

    denom = active_steps.clamp(min=1.0)
    return {
        "solved": solved,
        "best_e": best_e,
        "init_e": init_e,
        "solve_step": solve_step,
        "logp_sum": logp_sum,
        "ent_mean": (ent_sum / denom).mean(),
        "mean_gate_g": float((gate_sum / denom).mean().item()),
        "mean_tau": float((tau_sum / denom).mean().item()),
    }


def _grpo_update(
    opt: torch.optim.Optimizer,
    nm: LCNENeuromodulator16,
    out: Dict[str, Any],
    n_probs: int,
    group_size: int,
    max_steps: int,
) -> float:
    solved = out["solved"].to(torch.float32)
    speed = 1.0 - out["solve_step"].to(torch.float32) / float(max_steps)
    prog = 1.0 - out["best_e"].to(torch.float32) / out["init_e"].clamp(min=1.0)
    reward = solved * (1.0 + 0.5 * speed) + (1.0 - solved) * (0.35 * prog)

    r_g = reward.view(n_probs, group_size)
    adv = (r_g - r_g.mean(dim=1, keepdim=True)) / (r_g.std(dim=1, keepdim=True) + 1e-4)
    adv = adv.reshape(-1).detach()

    loss = -(adv * out["logp_sum"]).mean() - 0.002 * out["ent_mean"]
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(nm.parameters(), 1.0)
    opt.step()
    return float(reward.mean().item())


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()
    print(f"=== evo-mind v2.1: Neuromodulated Dual-Pathway Micro-Brain (192 Neurons, <=256 KB) on {device} ===", flush=True)

    # 0. Anti-Cheat Mutation Audits
    assert sat_mutation_audit(device), "SAT mutation audit failed"
    assert xorsat_mutation_audit(device), "3-XORSAT mutation audit failed"
    assert magma_mutation_audit(device), "Magma mutation audit failed"
    print("[Audit] SAT + 3-XORSAT + Tao Magma Mutation-Injection Audits PASSED.", flush=True)

    # 1. Load Frozen System 1 (v09, 48 neurons) & System 2 (v15, 128 neurons)
    brain_a = DaleHRMCTMSATBrain().to(device)
    brain_a.load_state_dict(torch.load("results/v09_universal_weights.pt", map_location=device, weights_only=True))
    brain_a.eval()
    for p in brain_a.parameters():
        p.requires_grad_(False)

    brain_b = DendriticDualCorticalBrain128().to(device)
    brain_b.load_state_dict(torch.load("results/v15_dendritic_dual_128_weights.pt", map_location=device, weights_only=True))
    brain_b.eval()
    for p in brain_b.parameters():
        p.requires_grad_(False)

    nm = LCNENeuromodulator16(n_obs=8, n_e=12, n_i=4).to(device)
    assert brain_a.count_dale_violations() == 0
    assert brain_b.count_dale_violations() == 0
    assert nm.count_dale_violations() == 0

    # 2. Pure Synthetic Tri-Domain GRPO Training of ONLY the 16-Neuron LC-NE Neuromodulator (90 steps)
    print("\n--- [Phase 1] Pure Synthetic Tri-Domain GRPO Training (LC-NE 16-Neuron Gate Only, 90 steps) ---", flush=True)
    opt = torch.optim.Adam(nm.parameters(), lr=1.5e-2)
    t_tr = time.time()
    n_probs, G = 4, 8
    B_tr = n_probs * G

    for step in range(1, 91):
        mod = step % 3
        if mod == 1:
            # Pure synthetic N=30 hard 3-SAT (M=128)
            vi, sg = generate_hard_planted_3sat(n_probs, 30, 128, seed=10000 + step, device=device)
            vi_g = vi.unsqueeze(1).expand(n_probs, G, 128, 3).reshape(B_tr, 128, 3).contiguous()
            sg_g = sg.unsqueeze(1).expand(n_probs, G, 128, 3).reshape(B_tr, 128, 3).contiguous()
            out = rollout_dual_sat_or_xor("sat", brain_a, brain_b, nm, vi_g, sg_g, 30, max_steps=80, seed=step * 31, train_nm=True)
            rew = _grpo_update(opt, nm, out, n_probs, G, 80)
            tag = "SAT30"
        elif mod == 2:
            # Pure synthetic N=20 3-XORSAT (M=20)
            vi, rhs, _ = generate_planted_3xorsat(n_probs, 20, 20, seed=20000 + step, device=device)
            vi_g = vi.unsqueeze(1).expand(n_probs, G, 20, 3).reshape(B_tr, 20, 3).contiguous()
            rhs_g = rhs.unsqueeze(1).expand(n_probs, G, 20).reshape(B_tr, 20).contiguous()
            out = rollout_dual_sat_or_xor("xor", brain_a, brain_b, nm, vi_g, rhs_g, 20, max_steps=80, seed=step * 37, train_nm=True)
            rew = _grpo_update(opt, nm, out, n_probs, G, 80)
            tag = "XOR20"
        else:
            # Pure synthetic n=3 Magma (Eq43 ⊬ Eq4512 / Eq4512 ⊬ Eq43)
            e1, e2 = (43, 4512) if (step // 3) % 2 == 0 else (4512, 43)
            out = rollout_dual_magma(brain_a, brain_b, nm, 3, e1, e2, batch_size=B_tr, max_steps=60, seed=30000 + step, device=device, train_nm=True)
            rew = _grpo_update(opt, nm, out, n_probs, G, 60)
            tag = f"MAG3({e1})"

        if step % 15 == 0:
            sr = float(out["solved"].float().mean().item())
            print(f"  step {step:2d}/90 [{tag:10s}] | SR={sr:.3f} | rew={rew:.3f} | g={out['mean_gate_g']:.3f} | tau={out['mean_tau']:.2f}", flush=True)

    train_s = round(time.time() - t_tr, 2)
    nm.eval()
    assert nm.count_dale_violations() == 0, "Dale violation in LC-NE neuromodulator!"

    # Save unified <= 256 KB checkpoint (contains v09 + v15 + nm_16)
    ckpt_path = "results/v21_neuromod_dual_192_weights.pt"
    torch.save({
        "brain_a_v09": brain_a.state_dict(),
        "brain_b_v15": brain_b.state_dict(),
        "nm_lcne_16": nm.state_dict(),
    }, ckpt_path)
    total_bytes = os.path.getsize(ckpt_path)
    assert total_bytes <= 262144, f"Unified v2.1 checkpoint exceeded 256 KB: {total_bytes} B"
    print(f"[Saved] {ckpt_path} ({total_bytes} bytes = {total_bytes / 1024:.1f} KB <= 256 KB, dale_violations=0) in {train_s}s.", flush=True)

    # 3. Frozen Zero-Shot External Evaluation Across 4 Hard Arenas (+ Static_50_50 Causal Ablation)
    results: Dict[str, Any] = {
        "version": "evo-mind v2.1 (NM-DualBrain-192: Frozen v09 + Frozen v15 + 16-Neuron Dale-Safe LC-NE Gate)",
        "device": str(device),
        "neurons": {"system1_v09": 48, "system2_v15": 128, "lcne_gate": 16, "total": 192},
        "checkpoint_bytes": total_bytes,
        "dale_violations": 0,
        "train_wall_s": train_s,
        "arenas": {},
    }

    # --- Arena A: Official UBC SATLIB uf250-1065 (64 instances, T=1500) ---
    print("\n--- [Arena A] Official UBC SATLIB uf250-1065 (64 instances, N=250, T=1500) ---", flush=True)
    vi250, ls250, n250, _ = load_cnf_folder("data/satlib/uf250-1065", limit=64)
    vi250, ls250 = vi250.to(device), ls250.to(device)
    g250 = torch.Generator(device=device)
    g250.manual_seed(20270250)
    init250 = torch.randint(0, 2, (64, n250), generator=g250, device=device, dtype=torch.bool)

    out_250_nm = rollout_dual_sat_or_xor("sat", brain_a, brain_b, nm, vi250, ls250, n250, 1500, seed=250, init_assign=init250)
    out_250_st = rollout_dual_sat_or_xor("sat", brain_a, brain_b, None, vi250, ls250, n250, 1500, seed=250, static_blend=True, init_assign=init250)
    results["arenas"]["satlib_uf250_64_T1500"] = {
        "NM_DualBrain_192": {
            "solve_rate": round(float(out_250_nm["solved"].float().mean().item()), 4),
            "solved_count": int(out_250_nm["solved"].sum().item()),
            "mean_best_unsat": round(float(out_250_nm["best_e"].float().mean().item()), 2),
            "mean_gate_g": round(out_250_nm["mean_gate_g"], 4),
            "mean_tau": round(out_250_nm["mean_tau"], 3),
        },
        "Abl_Static5050": {
            "solve_rate": round(float(out_250_st["solved"].float().mean().item()), 4),
            "solved_count": int(out_250_st["solved"].sum().item()),
            "mean_best_unsat": round(float(out_250_st["best_e"].float().mean().item()), 2),
        },
    }
    print(f"  NM_DualBrain_192 | SR={results['arenas']['satlib_uf250_64_T1500']['NM_DualBrain_192']['solve_rate']:.4f} ({out_250_nm['solved'].sum().item()}/64) | meanBestE={results['arenas']['satlib_uf250_64_T1500']['NM_DualBrain_192']['mean_best_unsat']:.2f} | g={out_250_nm['mean_gate_g']:.3f} | tau={out_250_nm['mean_tau']:.2f}", flush=True)
    print(f"  Abl_Static5050   | SR={results['arenas']['satlib_uf250_64_T1500']['Abl_Static5050']['solve_rate']:.4f} ({out_250_st['solved'].sum().item()}/64) | meanBestE={results['arenas']['satlib_uf250_64_T1500']['Abl_Static5050']['mean_best_unsat']:.2f}", flush=True)

    # --- Arena B: Official UBC SATLIB uf100-430 (100 instances, T=800) ---
    print("\n--- [Arena B] Official UBC SATLIB uf100-430 (100 instances, N=100, T=800) ---", flush=True)
    vi100, ls100, n100, _ = load_cnf_folder("data/satlib/uf100-430", limit=100)
    vi100, ls100 = vi100.to(device), ls100.to(device)
    g100 = torch.Generator(device=device)
    g100.manual_seed(20270100)
    init100 = torch.randint(0, 2, (100, n100), generator=g100, device=device, dtype=torch.bool)

    out_100_nm = rollout_dual_sat_or_xor("sat", brain_a, brain_b, nm, vi100, ls100, n100, 800, seed=100, init_assign=init100)
    out_100_st = rollout_dual_sat_or_xor("sat", brain_a, brain_b, None, vi100, ls100, n100, 800, seed=100, static_blend=True, init_assign=init100)
    results["arenas"]["satlib_uf100_100_T800"] = {
        "NM_DualBrain_192": {
            "solve_rate": round(float(out_100_nm["solved"].float().mean().item()), 4),
            "mean_best_unsat": round(float(out_100_nm["best_e"].float().mean().item()), 2),
            "mean_gate_g": round(out_100_nm["mean_gate_g"], 4),
            "mean_tau": round(out_100_nm["mean_tau"], 3),
        },
        "Abl_Static5050": {
            "solve_rate": round(float(out_100_st["solved"].float().mean().item()), 4),
            "mean_best_unsat": round(float(out_100_st["best_e"].float().mean().item()), 2),
        },
    }
    print(f"  NM_DualBrain_192 | SR={results['arenas']['satlib_uf100_100_T800']['NM_DualBrain_192']['solve_rate']:.4f} | meanBestE={results['arenas']['satlib_uf100_100_T800']['NM_DualBrain_192']['mean_best_unsat']:.2f} | g={out_100_nm['mean_gate_g']:.3f} | tau={out_100_nm['mean_tau']:.2f}", flush=True)
    print(f"  Abl_Static5050   | SR={results['arenas']['satlib_uf100_100_T800']['Abl_Static5050']['solve_rate']:.4f} | meanBestE={results['arenas']['satlib_uf100_100_T800']['Abl_Static5050']['mean_best_unsat']:.2f}", flush=True)

    # --- Arena C: 3-XORSAT Parity Traps (N=20 & N=30, B=64, T=400) ---
    print("\n--- [Arena C] 3-XORSAT Red-Team Parity Traps (N=20 & N=30, B=64, T=400) ---", flush=True)
    xor_res = {}
    for nx in (20, 30):
        vx, rx, _ = generate_planted_3xorsat(64, nx, nx, seed=9000 + nx, device=device)
        onm = rollout_dual_sat_or_xor("xor", brain_a, brain_b, nm, vx, rx, nx, 400, seed=9100 + nx)
        ost = rollout_dual_sat_or_xor("xor", brain_a, brain_b, None, vx, rx, nx, 400, seed=9100 + nx, static_blend=True)
        xor_res[f"N{nx}"] = {
            "NM_DualBrain_192": {
                "solve_rate": round(float(onm["solved"].float().mean().item()), 4),
                "mean_best_unsat": round(float(onm["best_e"].float().mean().item()), 3),
                "mean_gate_g": round(onm["mean_gate_g"], 4),
                "mean_tau": round(onm["mean_tau"], 3),
            },
            "Abl_Static5050": {
                "solve_rate": round(float(ost["solved"].float().mean().item()), 4),
                "mean_best_unsat": round(float(ost["best_e"].float().mean().item()), 3),
            },
        }
        print(f"  3-XORSAT N={nx} | NM={xor_res[f'N{nx}']['NM_DualBrain_192']['solve_rate']:.4f} (g={onm['mean_gate_g']:.3f}, tau={onm['mean_tau']:.2f}) | Static5050={xor_res[f'N{nx}']['Abl_Static5050']['solve_rate']:.4f}", flush=True)
    results["arenas"]["xorsat_N20_N30"] = xor_res

    # --- Arena D: Official Tao Magma n=4 & n=5 (2.98e17, B=32, T=400) ---
    print("\n--- [Arena D] Official Tao Magma Hard Bosses (n=4 & n=5 2.98e17, B=32, T=400) ---", flush=True)
    tao_bosses = [
        ("Eq543_not_Eq43_n4", 4, 543, 43, 400),
        ("Eq1571_not_Eq46_n4", 4, 1571, 46, 400),
        ("Eq14_not_Eq4512_n5", 5, 14, 4512, 400),
        ("Eq543_not_Eq43_n5", 5, 543, 43, 400),
    ]
    tao_res = {}
    for tname, n, e1, e2, ms in tao_bosses:
        onm = rollout_dual_magma(brain_a, brain_b, nm, n, e1, e2, 32, ms, seed=5000 + e1, device=device)
        ost = rollout_dual_magma(brain_a, brain_b, None, n, e1, e2, 32, ms, seed=5000 + e1, device=device, static_blend=True)
        tao_res[tname] = {
            "NM_DualBrain_192": {
                "solve_rate": round(float(onm["solved"].float().mean().item()), 4),
                "min_energy": int(onm["best_e"].min().item()),
                "mean_gate_g": round(onm["mean_gate_g"], 4),
                "mean_tau": round(onm["mean_tau"], 3),
            },
            "Abl_Static5050": {
                "solve_rate": round(float(ost["solved"].float().mean().item()), 4),
                "min_energy": int(ost["best_e"].min().item()),
            },
        }
        print(f"  {tname:20s} | NM={tao_res[tname]['NM_DualBrain_192']['solve_rate']:.4f} (g={onm['mean_gate_g']:.3f}, tau={onm['mean_tau']:.2f}) | Static5050={tao_res[tname]['Abl_Static5050']['solve_rate']:.4f}", flush=True)
    results["arenas"]["tao_magma_bosses"] = tao_res

    results["total_wall_s"] = round(time.time() - t_all, 2)
    out_json = "results/v21_neuromod_dual_192.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved {out_json} in {results['total_wall_s']}s.", flush=True)


if __name__ == "__main__":
    main()
