"""evo-mind v1.5: Stage 3 (Left Foot) — 128-Neuron Dual-Channel Dendritic-Shunting Cortical Sheet
+ Learnable Asymmetric Time-Constant Spectrum + Tri-Domain GRPO Co-Training + Perturbation Audit.

融合 v1.3a / v1.3b / v1.4 三代一手指引的终极底层微脑升级（<= 200 KB，dale_violations == 0，零离散时钟，零外挂）：
1. 128 神经元双尺度 E/I 皮层片：f_L = 96 (72E / 24I) + f_H = 32 (24E / 8I)。
2. 双通道严格戴尔图耦合：同时并行接入【活跃冲突边通道 w_act】与【静态拓扑边通道 w_stat】，
   兼顾 DIMACS/SATLIB 抗串扰与 3-XORSAT/Magma 奇偶/拉丁方级联感知。
3. DendriNet Gain-Load Alignment 树突分流抑制（Divisive Shunting）：
   r = ReLU(I_exc - I_inh) / (1 + ReLU(I_exc - I_inh) + gamma_shunt * I_inh) ∈ [0, 1)，
   在不同图度数（deg=3..25）下自动压缩增益、抑制高阻挫饱和。
4. 破除人工对称偏见：每个神经元拥有独立可学习的非对称连续生物时间常数谱 alpha_l ∈ (0.15, 0.95)、
   alpha_h ∈ (0.02, 0.30)，叠加 PLSB 相位超前动量 + RWTA 抑制后反跳。
5. 三域联合 GRPO-RLVR（零外部泄露：仅合成 N=20 3-SAT + N=18 3-XORSAT + n=3 Magma）
   -> 冻结权重盲测 4 大外部考场（SATLIB uf50/100 + DIMACS + 3-XORSAT N=20/30 + Tao Magma n=4/5 2.98e17）
   + 2% 突触权重高斯微扰鲁棒性审计。
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_active_cortical_v13b import (
    ActiveCorticalDaleBrain96,
    make_clause_active_propagator,
    make_edge_active_propagator,
)
from rlvr_external_dimacs_color_v11 import (
    graph_kcolor_verifier,
    load_dimacs_col,
    mutation_injection_audit as dimacs_mutation_audit,
)
from rlvr_graph_coupled_v13a import (
    build_clause_adj_norm,
    build_edge_adj_norm,
    generate_planted_3xorsat,
    xorsat_mutation_audit,
    xorsat_verifier_features,
)
from rlvr_sat import generate_hard_planted_3sat, verifier_step_features
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain
from rlvr_sat_v07_goedel_selfplay import load_satlib_dimacs
from rlvr_tao_magma_v14 import (
    build_rook_adj_norm,
    compute_all_action_deltas,
    magma_counterexample_energy,
    mutation_injection_audit as magma_mutation_audit,
)


class DendriticDualCorticalBrain128(nn.Module):
    """128 神经元双通道树突分流 + 非对称时间常数谱 + PLSB + RWTA 严格戴尔定律微脑。"""

    def __init__(
        self,
        n_in: int = 7,
        n_e_l: int = 72,
        n_i_l: int = 24,
        n_e_h: int = 24,
        n_i_h: int = 8,
        k_ticks: int = 3,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_e_l = n_e_l
        self.n_i_l = n_i_l
        self.n_l = n_e_l + n_i_l  # 96

        self.n_e_h = n_e_h
        self.n_i_h = n_i_h
        self.n_h = n_e_h + n_i_h  # 32

        self.k_ticks = k_ticks
        self.n_sync_e = n_e_l // 2  # 36
        self.n_sync_i = n_i_l // 2  # 12

        def _ei_init(n_e: int, n_i: int, out_dim: int, base_e: float = -2.5, base_i: float = -1.4) -> torch.Tensor:
            w_e = torch.randn(n_e, out_dim) * 0.22 + base_e
            w_i = torch.randn(n_i, out_dim) * 0.22 + base_i
            return torch.cat([w_e, w_i], dim=0)

        # --- 快环 f_L 突触（双通道图耦合：活跃 w_act_l + 静态 w_stat_l） ---
        self.raw_w_in_l = nn.Parameter(torch.randn(n_in, self.n_l) * 0.30 - 0.90)
        self.raw_w_rec_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.6, -1.4))
        self.raw_w_act_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.8, -1.6))
        self.raw_w_stat_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.9, -1.7))
        self.raw_w_glob_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -3.0, -1.8))
        self.raw_w_h2l = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_l, -2.7, -1.6))
        self.raw_w_reb_l = nn.Parameter(torch.randn(n_i_l, self.n_l) * 0.25 - 2.6)
        self.bias_l = nn.Parameter(torch.zeros(self.n_l))

        # --- 慢环 f_H 突触（双通道图耦合：活跃 w_act_h + 静态 w_stat_h） ---
        self.raw_w_in_h = nn.Parameter(torch.randn(n_in, self.n_h) * 0.28 - 1.0)
        self.raw_w_l2h = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_h, -2.6, -1.4))
        self.raw_w_rec_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.6, -1.4))
        self.raw_w_act_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.8, -1.6))
        self.raw_w_stat_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.9, -1.7))
        self.raw_w_glob_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -3.0, -1.8))
        self.bias_h = nn.Parameter(torch.zeros(self.n_h))

        # --- DendriNet 树突分流抑制增益（非负） ---
        self.raw_shunt_l = nn.Parameter(torch.full((self.n_l,), -0.8))
        self.raw_shunt_h = nn.Parameter(torch.full((self.n_h,), -0.8))

        # --- 非对称可学习连续生物时间常数谱（打破人工对称偏见） ---
        # 快环初始化分布于 ~0.25..0.88，慢环初始化分布于 ~0.04..0.24
        init_al = torch.linspace(-1.4, 1.4, self.n_l)
        init_ah = torch.linspace(-1.6, 1.0, self.n_h)
        self.raw_alpha_l = nn.Parameter(init_al)
        self.raw_alpha_h = nn.Parameter(init_ah)

        # --- PLSB 相位超前时间常数 ---
        self.raw_tau_lead_l = nn.Parameter(torch.full((self.n_l,), -0.8))
        self.raw_tau_lead_h = nn.Parameter(torch.full((self.n_h,), -1.2))

        # --- 严格戴尔读出层 ---
        self.raw_w_out_l = nn.Parameter(torch.cat([torch.randn(n_e_l) * 0.25 - 1.3, torch.randn(n_i_l) * 0.25 - 0.5]))
        self.raw_w_out_h = nn.Parameter(torch.cat([torch.randn(n_e_h) * 0.25 - 1.6, torch.randn(n_i_h) * 0.25 - 0.8]))
        self.raw_w_sync_e = nn.Parameter(torch.randn(self.n_sync_e) * 0.25 - 1.7)
        self.raw_w_sync_i = nn.Parameter(torch.randn(self.n_sync_i) * 0.25 - 0.9)
        self.raw_w_out_reb = nn.Parameter(torch.randn(n_i_l) * 0.25 - 1.9)
        self.raw_gain = nn.Parameter(torch.tensor(1.0))

        sign_l = torch.cat([torch.ones(n_e_l), -torch.ones(n_i_l)])
        sign_h = torch.cat([torch.ones(n_e_h), -torch.ones(n_i_h)])
        self.register_buffer("sign_l", sign_l)
        self.register_buffer("sign_h", sign_h)

    def dale_weights(self) -> Dict[str, torch.Tensor]:
        inv_l = 1.0 / (self.n_l ** 0.5)
        inv_h = 1.0 / (self.n_h ** 0.5)
        inv_i = 1.0 / (self.n_i_l ** 0.5)
        return {
            "w_in_l": F.softplus(self.raw_w_in_l),
            "w_rec_l": F.softplus(self.raw_w_rec_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_act_l": F.softplus(self.raw_w_act_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_stat_l": F.softplus(self.raw_w_stat_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_glob_l": F.softplus(self.raw_w_glob_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_h2l": F.softplus(self.raw_w_h2l) * self.sign_h.unsqueeze(1) * inv_h,
            "w_reb_l": F.softplus(self.raw_w_reb_l) * inv_i,
            "w_in_h": F.softplus(self.raw_w_in_h),
            "w_l2h": F.softplus(self.raw_w_l2h) * self.sign_l.unsqueeze(1) * inv_l,
            "w_rec_h": F.softplus(self.raw_w_rec_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_act_h": F.softplus(self.raw_w_act_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_stat_h": F.softplus(self.raw_w_stat_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_glob_h": F.softplus(self.raw_w_glob_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_out_l": F.softplus(self.raw_w_out_l) * self.sign_l,
            "w_out_h": F.softplus(self.raw_w_out_h) * self.sign_h,
            "w_sync_e": F.softplus(self.raw_w_sync_e),
            "w_sync_i": -F.softplus(self.raw_w_sync_i),
            "w_out_reb": F.softplus(self.raw_w_out_reb) * inv_i,
            "shunt_l": F.softplus(self.raw_shunt_l),
            "shunt_h": F.softplus(self.raw_shunt_h),
            "alpha_l": 0.15 + 0.80 * torch.sigmoid(self.raw_alpha_l),
            "alpha_h": 0.02 + 0.28 * torch.sigmoid(self.raw_alpha_h),
            "tau_lead_l": torch.sigmoid(self.raw_tau_lead_l),
            "tau_lead_h": torch.sigmoid(self.raw_tau_lead_h),
        }

    def count_dale_violations(self) -> int:
        w = self.dale_weights()
        v = 0
        v += int((w["w_in_l"] < 0).sum().item()) + int((w["w_in_h"] < 0).sum().item())
        v += int((w["w_reb_l"] < 0).sum().item()) + int((w["w_out_reb"] < 0).sum().item())
        v += int((w["shunt_l"] < 0).sum().item()) + int((w["shunt_h"] < 0).sum().item())
        for k in ("w_rec_l", "w_act_l", "w_stat_l", "w_glob_l", "w_l2h"):
            v += int((w[k][: self.n_e_l] < 0).sum().item()) + int((w[k][self.n_e_l :] > 0).sum().item())
        for k in ("w_h2l", "w_rec_h", "w_act_h", "w_stat_h", "w_glob_h"):
            v += int((w[k][: self.n_e_h] < 0).sum().item()) + int((w[k][self.n_e_h :] > 0).sum().item())
        v += int((w["w_out_l"][: self.n_e_l] < 0).sum().item()) + int((w["w_out_l"][self.n_e_l :] > 0).sum().item())
        v += int((w["w_out_h"][: self.n_e_h] < 0).sum().item()) + int((w["w_out_h"][self.n_e_h :] > 0).sum().item())
        v += int((w["w_sync_e"] < 0).sum().item()) + int((w["w_sync_i"] > 0).sum().item())
        return v

    @staticmethod
    def _split_ei_matmul(h: torch.Tensor, w: torch.Tensor, n_e: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """将严格戴尔矩阵乘法拆分为非负兴奋电流 I_exc >= 0 与非负抑制载荷 I_inh >= 0（供树突分流使用）。"""
        i_exc = torch.matmul(h[..., :n_e], w[:n_e])
        i_inh = torch.matmul(h[..., n_e:], -w[n_e:])  # -w[n_e:] >= 0
        return i_exc, i_inh

    def step(
        self,
        x: torch.Tensor,
        h_l: torch.Tensor,
        h_h: torch.Tensor,
        h_l_prev: torch.Tensor,
        h_h_prev: torch.Tensor,
        sync_e: torch.Tensor,
        sync_i: torch.Tensor,
        u_reb: torch.Tensor,
        prop_active=None,
        prop_static=None,
        ablate_dual_graph: bool = False,
        ablate_shunting: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.dale_weights()
        alpha_l = w["alpha_l"]
        alpha_h = w["alpha_h"]
        shunt_l = torch.zeros_like(w["shunt_l"]) if ablate_shunting else w["shunt_l"]
        shunt_h = torch.zeros_like(w["shunt_h"]) if ablate_shunting else w["shunt_h"]

        in_l_exc = torch.matmul(x, w["w_in_l"]) + F.relu(self.bias_l)
        in_l_inh = F.relu(-self.bias_l)
        in_h_exc = torch.matmul(x, w["w_in_h"]) + F.relu(self.bias_h)
        in_h_inh = F.relu(-self.bias_h)

        for tick_i in range(self.k_ticks):
            if self.k_ticks > 2 and tick_i == self.k_ticks - 2:
                h_l, h_h = h_l.detach(), h_h.detach()
                h_l_prev, h_h_prev = h_l_prev.detach(), h_h_prev.detach()
                sync_e, sync_i, u_reb = sync_e.detach(), sync_i.detach(), u_reb.detach()

            # PLSB 一阶相位超前动量（严格非负）
            h_l_eff = torch.clamp(h_l + w["tau_lead_l"] * (h_l - h_l_prev), 0.0, 1.5)
            h_h_eff = torch.clamp(h_h + w["tau_lead_h"] * (h_h - h_h_prev), 0.0, 1.5)

            # --- 快环 f_L 兴奋/抑制电流分离与 DendriNet 树突分流 ---
            rec_e, rec_i = self._split_ei_matmul(h_l_eff, w["w_rec_l"], self.n_e_l)
            glob_e, glob_i = self._split_ei_matmul(h_l_eff.mean(dim=1, keepdim=True), w["w_glob_l"], self.n_e_l)
            h2l_e, h2l_i = self._split_ei_matmul(h_h_eff, w["w_h2l"], self.n_e_h)
            reb_e = torch.matmul(F.relu(u_reb - h_l[..., self.n_e_l :]), w["w_reb_l"])

            exc_l = in_l_exc + rec_e + glob_e + h2l_e + reb_e
            inh_l = in_l_inh + rec_i + glob_i + h2l_i
            if not ablate_dual_graph:
                if prop_active is not None:
                    ae, ai = self._split_ei_matmul(prop_active(h_l_eff), w["w_act_l"], self.n_e_l)
                    exc_l = exc_l + ae
                    inh_l = inh_l + ai
                if prop_static is not None:
                    se, si = self._split_ei_matmul(prop_static(h_l_eff), w["w_stat_l"], self.n_e_l)
                    exc_l = exc_l + se
                    inh_l = inh_l + si

            net_l = F.relu(exc_l - inh_l)
            r_l_sat = net_l / (1.0 + net_l + shunt_l * inh_l)  # DendriNet Divisive Shunting [0, 1)
            h_l_new = (1.0 - alpha_l) * h_l + alpha_l * r_l_sat

            # --- 慢环 f_H 兴奋/抑制电流分离与 DendriNet 树突分流 ---
            l2h_e, l2h_i = self._split_ei_matmul(h_l_eff, w["w_l2h"], self.n_e_l)
            rh_e, rh_i = self._split_ei_matmul(h_h_eff, w["w_rec_h"], self.n_e_h)
            gh_e, gh_i = self._split_ei_matmul(h_h_eff.mean(dim=1, keepdim=True), w["w_glob_h"], self.n_e_h)
            exc_h = in_h_exc + l2h_e + rh_e + gh_e
            inh_h = in_h_inh + l2h_i + rh_i + gh_i
            if not ablate_dual_graph:
                if prop_active is not None:
                    ahe, ahi = self._split_ei_matmul(prop_active(h_h_eff), w["w_act_h"], self.n_e_h)
                    exc_h = exc_h + ahe
                    inh_h = inh_h + ahi
                if prop_static is not None:
                    she, shi = self._split_ei_matmul(prop_static(h_h_eff), w["w_stat_h"], self.n_e_h)
                    exc_h = exc_h + she
                    inh_h = inh_h + shi

            net_h = F.relu(exc_h - inh_h)
            r_h_sat = net_h / (1.0 + net_h + shunt_h * inh_h)
            h_h_new = (1.0 - alpha_h) * h_h + alpha_h * r_h_sat

            h_l_prev, h_h_prev = h_l, h_h
            h_l, h_h = h_l_new, h_h_new

            e_a = h_l[..., : self.n_sync_e]
            e_b = h_l[..., self.n_sync_e : self.n_e_l]
            i_a = h_l[..., self.n_e_l : self.n_e_l + self.n_sync_i]
            i_b = h_l[..., self.n_e_l + self.n_sync_i : self.n_l]
            sync_e = 0.70 * sync_e + 0.30 * (e_a * e_b)
            sync_i = 0.70 * sync_i + 0.30 * (i_a * i_b)
            u_reb = 0.85 * u_reb + 0.15 * h_l[..., self.n_e_l :]

        raw_logit = (
            torch.matmul(h_l, w["w_out_l"])
            + torch.matmul(h_h, w["w_out_h"])
            + torch.matmul(sync_e, w["w_sync_e"])
            + torch.matmul(sync_i, w["w_sync_i"])
            + torch.matmul(F.relu(u_reb - h_l[..., self.n_e_l :]), w["w_out_reb"])
        )
        gain = F.softplus(self.raw_gain) + 0.5
        logits = torch.clamp(gain * raw_logit, -15.0, 15.0)
        return logits, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb


def _make_static_prop(adj_norm: torch.Tensor, n_nodes: int, k_colors: int = 1):
    def _prop(h: torch.Tensor) -> torch.Tensor:
        if k_colors == 1:
            return torch.bmm(adj_norm, h)
        B, A, H = h.shape
        return torch.bmm(adj_norm, h.view(B, n_nodes, k_colors * H)).view(B, A, H)
    return _prop


# ============================ 4 域统一 Rollout 内核（共享同一微脑） ============================
def rollout_sat_v15(
    brain: DendriticDualCorticalBrain128,
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    record_logprobs: bool = False,
    ablate_dual_graph: bool = False,
    ablate_shunting: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device
    adj_stat = build_clause_adj_norm(vars_idx, N)
    prop_stat = _make_static_prop(adj_stat, N, 1)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5
    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    h_lp, h_hp = torch.zeros_like(h_l), torch.zeros_like(h_h)
    se = torch.zeros((B, N, brain.n_sync_e), device=device)
    si = torch.zeros((B, N, brain.n_sync_i), device=device)
    ur = torch.zeros((B, N, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt, _ = verifier_step_features(assign, vars_idx, signs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    step_logps, step_ents, step_rews, step_actives = [], [], [], []

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 12 == 1):
            h_l, h_h, h_lp, h_hp = h_l.detach(), h_h.detach(), h_lp.detach(), h_hp.detach()
            se, si, ur = se.detach(), si.detach(), ur.detach()

        lit_vals = torch.gather(assign.unsqueeze(1).expand(B, M, N), dim=2, index=vars_idx)
        unsat_mask = (lit_vals == signs).sum(dim=-1) == 0
        prop_act = make_clause_active_propagator(vars_idx, unsat_mask, make_cnt)

        x = torch.stack([
            (make_cnt > 0).to(torch.float32),
            torch.clamp(make_cnt / 4.0, 0.0, 2.5),
            torch.clamp(break_cnt / 4.0, 0.0, 2.5),
            torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5),
            torch.clamp(recency, 0.0, 2.0),
            (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N),
            stagnation.unsqueeze(1).expand(B, N),
        ], dim=-1)

        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_lp, h_hp, se, si, ur,
            prop_active=prop_act, prop_static=prop_stat,
            ablate_dual_graph=ablate_dual_graph, ablate_shunting=ablate_shunting,
        )
        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        eff_logits = torch.where(in_err | (~has_err), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        prev_unsat = n_unsat
        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        m3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l, h_h = torch.where(m3, h_l_n, h_l), torch.where(m3, h_h_n, h_h)
        h_lp, h_hp = torch.where(m3, h_lp_n, h_lp), torch.where(m3, h_hp_n, h_hp)
        se, si, ur = torch.where(m3, se_n, se), torch.where(m3, si_n, si), torch.where(m3, ur_n, ur)
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt, _ = verifier_step_features(assign, vars_idx, signs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))
        newly_solved = active & (n_unsat == 0)
        solved = solved | newly_solved

        if record_logprobs:
            act_f = active.to(torch.float32)
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            r_t = (0.15 * (prev_unsat - n_unsat).to(torch.float32) + 3.0 * newly_solved.to(torch.float32) - 0.01) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {"solved": solved, "best_unsat": best_unsat, "step_logps": step_logps, "step_ents": step_ents, "step_rews": step_rews, "step_actives": step_actives}


def rollout_xorsat_v15(
    brain: DendriticDualCorticalBrain128,
    vars_idx: torch.Tensor,
    rhs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    record_logprobs: bool = False,
    ablate_dual_graph: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device
    adj_stat = build_clause_adj_norm(vars_idx, N)
    prop_stat = _make_static_prop(adj_stat, N, 1)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5
    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    h_lp, h_hp = torch.zeros_like(h_l), torch.zeros_like(h_h)
    se = torch.zeros((B, N, brain.n_sync_e), device=device)
    si = torch.zeros((B, N, brain.n_sync_i), device=device)
    ur = torch.zeros((B, N, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    step_logps, step_ents, step_rews, step_actives = [], [], [], []

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 12 == 1):
            h_l, h_h, h_lp, h_hp = h_l.detach(), h_h.detach(), h_lp.detach(), h_hp.detach()
            se, si, ur = se.detach(), si.detach(), ur.detach()

        v0 = torch.gather(assign, 1, vars_idx[:, :, 0])
        v1 = torch.gather(assign, 1, vars_idx[:, :, 1])
        v2 = torch.gather(assign, 1, vars_idx[:, :, 2])
        unsat_mask = (v0 ^ v1 ^ v2) != rhs
        prop_act = make_clause_active_propagator(vars_idx, unsat_mask, make_cnt)

        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        valid = in_err | (~has_err)
        x = torch.stack([
            in_err.to(torch.float32),
            torch.clamp(make_cnt / 4.0, 0.0, 2.5),
            torch.clamp(break_cnt / 4.0, 0.0, 2.5),
            torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5),
            torch.clamp(recency, 0.0, 2.0),
            (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N),
            stagnation.unsqueeze(1).expand(B, N),
        ], dim=-1)

        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_lp, h_hp, se, si, ur,
            prop_active=prop_act, prop_static=prop_stat,
            ablate_dual_graph=ablate_dual_graph,
        )
        eff_logits = torch.where(valid, logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        prev_unsat = n_unsat
        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        m3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l, h_h = torch.where(m3, h_l_n, h_l), torch.where(m3, h_h_n, h_h)
        h_lp, h_hp = torch.where(m3, h_lp_n, h_lp), torch.where(m3, h_hp_n, h_hp)
        se, si, ur = torch.where(m3, se_n, se), torch.where(m3, si_n, si), torch.where(m3, ur_n, ur)
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))
        newly_solved = active & (n_unsat == 0)
        solved = solved | newly_solved

        if record_logprobs:
            act_f = active.to(torch.float32)
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            r_t = (0.18 * (prev_unsat - n_unsat).to(torch.float32) + 3.5 * newly_solved.to(torch.float32) - 0.01) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {"solved": solved, "best_unsat": best_unsat, "step_logps": step_logps, "step_ents": step_ents, "step_rews": step_rews, "step_actives": step_actives}


def rollout_magma_v15(
    brain: DendriticDualCorticalBrain128,
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int,
    max_steps: int,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    B, N_cells, K = batch_size, n * n, n
    A = N_cells * K
    adj_rook = build_rook_adj_norm(n, B, device)
    prop_stat = _make_static_prop(adj_rook, N_cells, K)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device)

    h_l = torch.zeros((B, A, brain.n_l), device=device)
    h_h = torch.zeros((B, A, brain.n_h), device=device)
    h_lp, h_hp = torch.zeros_like(h_l), torch.zeros_like(h_h)
    se = torch.zeros((B, A, brain.n_sync_e), device=device)
    si = torch.zeros((B, A, brain.n_sync_i), device=device)
    ur = torch.zeros((B, A, brain.n_i_l), device=device)
    recency = torch.zeros((B, N_cells), device=device)
    stagnation = torch.zeros((B,), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_E = cur_E.clone()
    solved = (v1 == 0) & (v2 > 0)
    val_grid = torch.arange(K, device=device).view(1, 1, K)
    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))
    step_logps, step_ents, step_rews, step_actives = [], [], [], []

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 10 == 1):
            h_l, h_h, h_lp, h_hp = h_l.detach(), h_h.detach(), h_lp.detach(), h_hp.detach()
            se, si, ur = se.detach(), si.detach(), ur.detach()

        valid_act = (val_grid != T.view(B, N_cells).unsqueeze(-1)).reshape(B, A)
        delta_E = (cand_E - cur_E.view(B, 1, 1)).to(torch.float32)
        make_k = F.relu(-delta_E)
        break_k = F.relu(delta_E)

        cell_act_m = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)
        adj_act = adj_rook * cell_act_m.transpose(1, 2)
        adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)
        prop_act = _make_static_prop(adj_act, N_cells, K)

        x = torch.stack([
            valid_act.to(torch.float32),
            torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp(recency.unsqueeze(-1).expand(B, N_cells, K).reshape(B, A), 0.0, 2.0),
            (cur_E.to(torch.float32) / max_norm).unsqueeze(1).expand(B, A),
            stagnation.unsqueeze(1).expand(B, A),
        ], dim=-1)

        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_lp, h_hp, se, si, ur,
            prop_active=prop_act, prop_static=prop_stat,
        )
        eff_logits = torch.where(valid_act, logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        prev_E = cur_E
        cell_act = action // K
        val_act = action % K
        T_new = T.clone()
        T_new[b_idx[active], (cell_act // n)[active], (cell_act % n)[active]] = val_act[active]
        T = T_new
        recency = recency * 0.85
        recency[b_idx[active], cell_act[active]] = 1.0

        m3 = active.view(B, 1, 1)
        h_l, h_h = torch.where(m3, h_l_n, h_l), torch.where(m3, h_h_n, h_h)
        h_lp, h_hp = torch.where(m3, h_lp_n, h_lp), torch.where(m3, h_hp_n, h_hp)
        se, si, ur = torch.where(m3, se_n, se), torch.where(m3, si_n, si), torch.where(m3, ur_n, ur)

        cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
        improved = active & (cur_E < best_E)
        best_E = torch.minimum(best_E, cur_E)
        stagnation = torch.where(active, torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)), stagnation)
        newly_solved = active & (v1 == 0) & (v2 > 0)
        solved = solved | newly_solved

        if record_logprobs:
            act_f = active.to(torch.float32)
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            r_t = (0.12 * (prev_E - cur_E).to(torch.float32) + 3.0 * newly_solved.to(torch.float32) - 0.01) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {
        "solved": solved,
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "min_energy": int(best_E.min().item()),
        "step_logps": step_logps, "step_ents": step_ents, "step_rews": step_rews, "step_actives": step_actives,
    }


@torch.no_grad()
def rollout_kcolor_v15(
    brain: DendriticDualCorticalBrain128,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    k_colors: int,
    max_steps: int,
    seed: int = 0,
) -> Dict[str, Any]:
    B, E = edge_u.shape
    N, K = n_nodes, k_colors
    A = N * K
    device = edge_u.device
    adj_stat = build_edge_adj_norm(edge_u, edge_v, N)
    prop_stat = _make_static_prop(adj_stat, N, K)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    colors = torch.randint(0, K, (B, N), generator=gen, device=device)

    h_l = torch.zeros((B, A, brain.n_l), device=device)
    h_h = torch.zeros((B, A, brain.n_h), device=device)
    h_lp, h_hp = torch.zeros_like(h_l), torch.zeros_like(h_h)
    se = torch.zeros((B, A, brain.n_sync_e), device=device)
    si = torch.zeros((B, A, brain.n_sync_i), device=device)
    ur = torch.zeros((B, A, brain.n_i_l), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
    best_conf = n_conf.clone()
    solved = (n_conf == 0)
    c_grid = torch.arange(K, device=device).view(1, 1, K)
    b_idx = torch.arange(B, device=device)

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        cu = torch.gather(colors, 1, edge_u)
        cv = torch.gather(colors, 1, edge_v)
        prop_act = make_edge_active_propagator(edge_u, edge_v, cu == cv, cur_conf, N, K)

        valid_act = ((cur_conf > 0).unsqueeze(-1) & (c_grid != colors.unsqueeze(-1))).reshape(B, A)
        make_k = cur_conf.unsqueeze(-1).expand(B, N, K)
        break_k = nbr_cnt
        x = torch.stack([
            valid_act.to(torch.float32),
            torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5),
            torch.clamp(recency.unsqueeze(-1).expand(B, N, K).reshape(B, A), 0.0, 2.0),
            (n_conf.to(torch.float32) / float(max(1, E))).unsqueeze(1).expand(B, A),
            stagnation.unsqueeze(1).expand(B, A),
        ], dim=-1)

        logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
            x, h_l, h_h, h_lp, h_hp, se, si, ur,
            prop_active=prop_act, prop_static=prop_stat,
        )
        has_valid = valid_act.any(dim=-1, keepdim=True)
        eff_logits = torch.where(valid_act | (~has_valid), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        node_act = action // K
        col_act = action % K
        new_colors = colors.clone()
        new_colors[b_idx[active], node_act[active]] = col_act[active]
        colors = new_colors
        recency = recency * 0.85
        recency[b_idx[active], node_act[active]] = 1.0

        n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
        improved = active & (n_conf < best_conf)
        best_conf = torch.minimum(best_conf, n_conf)
        stagnation = torch.where(active, torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)), stagnation)

        m3 = active.view(B, 1, 1)
        h_l, h_h = torch.where(m3, h_l_n, h_l), torch.where(m3, h_h_n, h_h)
        h_lp, h_hp = torch.where(m3, h_lp_n, h_lp), torch.where(m3, h_hp_n, h_hp)
        se, si, ur = torch.where(m3, se_n, se), torch.where(m3, si_n, si), torch.where(m3, ur_n, ur)
        solved = solved | (active & (n_conf == 0))

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "any_solved": bool(solved.any().item()),
        "min_conflicts": int(best_conf.min().item()),
    }


def _grpo_step(opt, brain, out, n_groups: int, group_size: int, gamma: float = 0.92) -> None:
    T_run = len(out["step_rews"])
    if T_run == 0:
        return
    rews = torch.stack(out["step_rews"], dim=0)
    lps = torch.stack(out["step_logps"], dim=0)
    ents = torch.stack(out["step_ents"], dim=0)
    acts = torch.stack(out["step_actives"], dim=0)
    returns = torch.zeros_like(rews)
    g_acc = torch.zeros((n_groups * group_size,), device=rews.device)
    for t in range(T_run - 1, -1, -1):
        g_acc = rews[t] + gamma * g_acc
        returns[t] = g_acc
    r_grp = returns.view(T_run, n_groups, group_size)
    adv = (r_grp - r_grp.mean(dim=2, keepdim=True)) / (r_grp.std(dim=2, keepdim=True) + 1e-4)
    adv_flat = adv.reshape(T_run, -1).detach()
    denom = acts.sum().clamp(min=1.0)
    loss = -(adv_flat * lps * acts).sum() / denom - 0.015 * (ents * acts).sum() / denom
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
    opt.step()


def train_v15_tridomain(device: torch.device, n_iters: int = 180) -> Tuple[DendriticDualCorticalBrain128, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = DendriticDualCorticalBrain128().to(device)
    assert brain.count_dale_violations() == 0
    lr = 0.010
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    val_sat_v, val_sat_s = generate_hard_planted_3sat(96, 20, 85, device, seed=80000)
    val_xor_v, val_xor_r, _ = generate_planted_3xorsat(64, 20, 20, device, seed=81000)
    best_score = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    n_groups, g_size = 48, 6  # B = 288

    for it in range(1, n_iters + 1):
        mod = it % 10
        if mod in (1, 2, 4, 6, 8):
            # 50% Synthetic 3-SAT (N=20, M=85)
            v_idx, sgn = generate_hard_planted_3sat(n_groups, 20, 85, device, seed=10000 + it)
            out = rollout_sat_v15(
                brain, v_idx.repeat_interleave(g_size, 0), sgn.repeat_interleave(g_size, 0),
                max_steps=100, seed=20000 + it * 17, record_logprobs=True
            )
            _grpo_step(opt, brain, out, n_groups, g_size)
        elif mod in (3, 7, 9):
            # 30% Synthetic 3-XORSAT (N=18, M=18)
            xv, xrhs, _ = generate_planted_3xorsat(n_groups, 18, 18, device, seed=30000 + it)
            out = rollout_xorsat_v15(
                brain, xv.repeat_interleave(g_size, 0), xrhs.repeat_interleave(g_size, 0),
                max_steps=100, seed=40000 + it * 19, record_logprobs=True
            )
            _grpo_step(opt, brain, out, n_groups, g_size)
        else:
            # 20% Synthetic n=3 Magma (Eq4512 ⊬ Eq43)
            out = rollout_magma_v15(
                brain, 3, 4512, 43, batch_size=128, max_steps=60, seed=50000 + it * 23, device=device, record_logprobs=True
            )
            _grpo_step(opt, brain, out, 16, 8)
        sched.step()

        if it % 20 == 0 or it == n_iters:
            with torch.no_grad():
                vs = float(rollout_sat_v15(brain, val_sat_v, val_sat_s, 120, seed=90000 + it)["solved"].float().mean().item())
                vx = float(rollout_xorsat_v15(brain, val_xor_v, val_xor_r, 200, seed=91000 + it)["solved"].float().mean().item())
                score = 0.6 * vs + 0.4 * vx
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}
            elapsed = time.time() - t0
            history.append({"iter": it, "val_sat": round(vs, 4), "val_xor": round(vx, 4), "score": round(score, 4), "t": round(elapsed, 1)})
            print(f"[v1.5 Train] iter={it:3d}/{n_iters} val_sat={vs:.4f} val_xor={vx:.4f} best={best_score:.4f} t={elapsed:.1f}s", flush=True)

    brain.load_state_dict(best_state)
    assert brain.count_dale_violations() == 0
    return brain, {"best_val_score": round(best_score, 4), "train_time_s": round(time.time() - t0, 2), "history": history}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== evo-mind v1.5 Stage 3: 128-Neuron Dual-Channel Dendritic-Shunting Cortical Sheet on {device} ===", flush=True)

    assert dimacs_mutation_audit(device) and xorsat_mutation_audit(device) and magma_mutation_audit(device)
    print("[Audit] SAT/DIMACS/3-XORSAT/Tao-Magma Mutation-Injection Anti-Cheat ALL PASSED.", flush=True)

    os.makedirs("results", exist_ok=True)
    w_path = "results/v15_dendritic_dual_128_weights.pt"
    if "--eval-only" in sys.argv and os.path.exists(w_path):
        brain = DendriticDualCorticalBrain128().to(device)
        brain.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        train_info = {"loaded_checkpoint": w_path}
    else:
        brain, train_info = train_v15_tridomain(device, n_iters=180)
        torch.save(brain.state_dict(), w_path)

    w_bytes = os.path.getsize(w_path)
    assert brain.count_dale_violations() == 0
    w_dict = brain.dale_weights()
    alpha_l_rng = [round(float(w_dict["alpha_l"].min()), 3), round(float(w_dict["alpha_l"].max()), 3)]
    alpha_h_rng = [round(float(w_dict["alpha_h"].min()), 3), round(float(w_dict["alpha_h"].max()), 3)]
    print(f"[Ready] {w_path} ({w_bytes} bytes, dale_violations=0, alpha_l={alpha_l_rng}, alpha_h={alpha_h_rng})", flush=True)

    results: Dict[str, Any] = {
        "version": "evo-mind v1.5 (128-neuron Dual-Channel Dendritic Shunting + Asymmetric Spectrum + Tri-Domain)",
        "device": str(device),
        "weights_bytes": w_bytes,
        "dale_violations": brain.count_dale_violations(),
        "learned_alpha_l_range": alpha_l_rng,
        "learned_alpha_h_range": alpha_h_rng,
        "train_info": train_info,
        "satlib": {},
        "robustness_2pct_noise": {},
        "dimacs": {},
        "xorsat": {},
        "tao_magma": {},
    }

    # 1. Official UBC SATLIB + Dual Ablations + 2% Weight Perturbation Robustness Audit
    print("\n--- Benchmark 1: Official UBC SATLIB + 2% Perturbation Robustness ---", flush=True)
    with torch.no_grad():
        for name, folder, count, max_s in (("uf50-218", "data/satlib/uf50-218", 200, 400), ("uf100-430", "data/satlib/uf100-430", 100, 800)):
            v_idx, sgn, _, _ = load_satlib_dimacs(folder, count, device)
            r_full = rollout_sat_v15(brain, v_idx, sgn, max_s, seed=777)
            r_nog = rollout_sat_v15(brain, v_idx, sgn, max_s, seed=777, ablate_dual_graph=True)
            r_nosh = rollout_sat_v15(brain, v_idx, sgn, max_s, seed=777, ablate_shunting=True)
            entry = {
                "v15_Full_128": round(float(r_full["solved"].float().mean().item()), 4),
                "v15_Abl_NoDualGraph": round(float(r_nog["solved"].float().mean().item()), 4),
                "v15_Abl_NoShunting": round(float(r_nosh["solved"].float().mean().item()), 4),
            }
            results["satlib"][name] = entry
            print(f"[SATLIB {name}] {entry}", flush=True)

            if name == "uf100-430":
                # 2% Gaussian weight perturbation audit (still dale_violations == 0!)
                noisy_brain = copy.deepcopy(brain)
                g_noise = torch.Generator(device=device).manual_seed(2027)
                for p in noisy_brain.parameters():
                    scale = p.std().clamp(min=1e-3) if p.numel() > 1 else p.abs().clamp(min=1e-3)
                    p.add_(torch.randn(p.shape, generator=g_noise, device=device) * (0.02 * scale))
                assert noisy_brain.count_dale_violations() == 0
                r_noisy = rollout_sat_v15(noisy_brain, v_idx, sgn, max_s, seed=777)
                results["robustness_2pct_noise"] = {
                    "uf100_clean": entry["v15_Full_128"],
                    "uf100_2pct_noise": round(float(r_noisy["solved"].float().mean().item()), 4),
                    "dale_violations_after_noise": noisy_brain.count_dale_violations(),
                }
                print(f"[Robustness 2% Noise] {results['robustness_2pct_noise']}", flush=True)

    # 2. Red-Team 3-XORSAT Parity Trap (N=20, N=30, B=64, T=400)
    print("\n--- Benchmark 2: Red-Team 3-XORSAT Parity Trap (B=64, T=400) ---", flush=True)
    with torch.no_grad():
        for n_v, n_c in ((20, 20), (30, 30)):
            xv, xrhs, _ = generate_planted_3xorsat(64, n_v, n_c, device, seed=5000 + n_v)
            r_full = rollout_xorsat_v15(brain, xv, xrhs, 400, seed=321)
            r_nog = rollout_xorsat_v15(brain, xv, xrhs, 400, seed=321, ablate_dual_graph=True)
            entry = {
                "v15_Full_128": round(float(r_full["solved"].float().mean().item()), 4),
                "v15_meanE": round(float(r_full["best_unsat"].float().mean().item()), 3),
                "v15_Abl_NoDualGraph": round(float(r_nog["solved"].float().mean().item()), 4),
            }
            results["xorsat"][f"3xorsat_N{n_v}_M{n_c}"] = entry
            print(f"[3xorsat_N{n_v}_M{n_c}] {entry}", flush=True)

    # 3. Official DIMACS COLOR02 Hard Subset (Zero-Shot, B=32)
    print("\n--- Benchmark 3: Official DIMACS COLOR02 Hard Subset (Zero-Shot, B=32) ---", flush=True)
    for fname, chi, max_s in [
        ("queen5_5.col", 5, 500), ("queen6_6.col", 7, 600), ("queen7_7.col", 7, 800),
        ("queen8_8.col", 9, 1000), ("le450_5a.col", 5, 1000), ("le450_5b.col", 5, 1000),
    ]:
        n_nodes, edges = load_dimacs_col(os.path.join("data/dimacs_color", fname))
        eu = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(32, -1)
        ev = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(32, -1)
        r_c = rollout_kcolor_v15(brain, eu, ev, n_nodes, chi, max_s, seed=123)
        results["dimacs"][fname] = {"chi": chi, "v15_Full_128": r_c}
        print(f"[DIMACS {fname:12s} χ={chi}] {r_c}", flush=True)

    # 4. Official Tao Equational Theories Hard Magma Suite (n=4 4.29B + NEW n=5 2.98e17!)
    print("\n--- Benchmark 4: Official Tao Magma Hard Suite (n=4 4.29B + n=5 2.98e17) ---", flush=True)
    with torch.no_grad():
        for t_name, n_m, e1, e2, max_s in [
            ("Eq168_not_Eq43_n4", 4, 168, 43, 400),
            ("Eq543_not_Eq43_n4", 4, 543, 43, 400),
            ("Eq1571_not_Eq46_n4", 4, 1571, 46, 400),
            ("Eq14_not_Eq4512_n5", 5, 14, 4512, 400),
            ("Eq387_not_Eq46_n5", 5, 387, 46, 400),
        ]:
            r_m = rollout_magma_v15(brain, n_m, e1, e2, batch_size=32, max_steps=max_s, seed=2027 + e1, device=device)
            entry = {"n": n_m, "search_space": int(n_m ** (n_m * n_m)), "solve_rate": r_m["solve_rate"], "min_energy": r_m["min_energy"]}
            results["tao_magma"][t_name] = entry
            print(f"[Tao {t_name:20s} n={n_m}] {entry}", flush=True)

    out_path = "results/v15_dendritic_dual_128.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
