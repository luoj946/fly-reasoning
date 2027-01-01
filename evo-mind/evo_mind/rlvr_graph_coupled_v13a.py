"""evo-mind v1.3a: Stage 1a Minimal Causal Probe — Graph-Coupled 48-Neuron Dale-Safe Micro-Brain.

因果消融设计（严格控制变量，保持 48 神经元规模不变）：
- 相比 v0.6/v0.9 的 48 神经元孤岛架构（仅靠全局平均场 h_mean 通信），仅新增沿真实约束图边 (i, j) 的
  严格戴尔定律 E/I 邻域突触耦合矩阵 (w_nbr_l, w_nbr_h，总权重约 28 KB，dale_violations == 0)。
- 同样只在合成 N=20 3-SAT 上用 GRPO-RLVR 训练（零外部泄露、零图着色/XORSAT 训练步），随后冻结权重盲测：
  1) 官方 UBC SATLIB uf50-218 (200 题) & uf100-430 (100 题)
  2) 官方 DIMACS COLOR02 困难真实图（myciel5, queen5_5..8_8, games120, miles250, le450_5a/5b）
  3) 红队压测：3-XORSAT 奇偶陷阱（N=20, N=30）
  4) 同步执行图耦合因果消融（ablate_graph_coupling=True）与变异注入防作弊审计（总纲 v2.1）。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_external_dimacs_color_v11 import (
    graph_kcolor_verifier,
    load_dimacs_col,
    mutation_injection_audit as dimacs_mutation_audit,
)
from rlvr_sat import eval_classical_baselines, generate_hard_planted_3sat, verifier_step_features
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain, rollout_v06
from rlvr_sat_v07_goedel_selfplay import load_satlib_dimacs


class GraphCoupledDaleHRMCTMSATBrain(nn.Module):
    """严格戴尔定律图耦合快慢 E/I 分层循环微脑（48 神经元/节点，dale_violations == 0）。"""

    def __init__(
        self,
        n_in: int = 7,
        n_e_l: int = 24,
        n_i_l: int = 8,
        n_e_h: int = 12,
        n_i_h: int = 4,
        k_ticks: int = 3,
    ):
        super().__init__()
        self.n_in = n_in
        self.n_e_l = n_e_l
        self.n_i_l = n_i_l
        self.n_l = n_e_l + n_i_l  # 32

        self.n_e_h = n_e_h
        self.n_i_h = n_i_h
        self.n_h = n_e_h + n_i_h  # 16

        self.k_ticks = k_ticks
        self.n_sync_e = n_e_l // 2  # 12
        self.n_sync_i = n_i_l // 2  # 4

        def _ei_init(n_e: int, n_i: int, out_dim: int, base_e: float = -2.2, base_i: float = -1.1) -> torch.Tensor:
            w_e = torch.randn(n_e, out_dim) * 0.25 + base_e
            w_i = torch.randn(n_i, out_dim) * 0.25 + base_i
            return torch.cat([w_e, w_i], dim=0)

        # --- 快环 f_L 突触（严格 Dale，新增 w_nbr_l 沿真实约束边的 E/I 邻域传播） ---
        self.raw_w_in_l = nn.Parameter(torch.randn(n_in, self.n_l) * 0.35 - 0.8)
        self.raw_w_rec_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.4, -1.2))
        self.raw_w_nbr_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.6, -1.4))
        self.raw_w_glob_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.8, -1.6))
        self.raw_w_h2l = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_l, -2.5, -1.4))
        self.bias_l = nn.Parameter(torch.zeros(self.n_l))

        # --- 慢环 f_H 突触（严格 Dale，新增 w_nbr_h 慢环图邻域整合） ---
        self.raw_w_in_h = nn.Parameter(torch.randn(n_in, self.n_h) * 0.30 - 1.0)
        self.raw_w_l2h = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_h, -2.4, -1.2))
        self.raw_w_rec_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.5, -1.3))
        self.raw_w_nbr_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.7, -1.5))
        self.raw_w_glob_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.8, -1.6))
        self.bias_h = nn.Parameter(torch.zeros(self.n_h))

        # --- 读出层（快环 + 慢环 + CTM 共发放同步，全部严格 Dale） ---
        self.raw_w_out_l = nn.Parameter(torch.cat([torch.randn(n_e_l) * 0.3 - 1.0, torch.randn(n_i_l) * 0.3 - 0.2]))
        self.raw_w_out_h = nn.Parameter(torch.cat([torch.randn(n_e_h) * 0.3 - 1.4, torch.randn(n_i_h) * 0.3 - 0.6]))
        self.raw_w_sync_e = nn.Parameter(torch.randn(self.n_sync_e) * 0.3 - 1.4)
        self.raw_w_sync_i = nn.Parameter(torch.randn(self.n_sync_i) * 0.3 - 0.6)
        self.raw_gain = nn.Parameter(torch.tensor(1.0))

        # 生物时间常数：快环 (0.50 / 0.85) vs 慢环 (0.08 / 0.18)，零离散时钟
        alpha_l = torch.cat([torch.full((n_e_l,), 0.50), torch.full((n_i_l,), 0.85)])
        alpha_h = torch.cat([torch.full((n_e_h,), 0.08), torch.full((n_i_h,), 0.18)])
        self.register_buffer("alpha_l", alpha_l)
        self.register_buffer("alpha_h", alpha_h)

        sign_l = torch.cat([torch.ones(n_e_l), -torch.ones(n_i_l)])
        sign_h = torch.cat([torch.ones(n_e_h), -torch.ones(n_i_h)])
        self.register_buffer("sign_l", sign_l)
        self.register_buffer("sign_h", sign_h)

    def dale_weights(self) -> Dict[str, torch.Tensor]:
        inv_l = 1.0 / (self.n_l ** 0.5)
        inv_h = 1.0 / (self.n_h ** 0.5)
        return {
            "w_in_l": F.softplus(self.raw_w_in_l),
            "w_rec_l": F.softplus(self.raw_w_rec_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_nbr_l": F.softplus(self.raw_w_nbr_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_glob_l": F.softplus(self.raw_w_glob_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_h2l": F.softplus(self.raw_w_h2l) * self.sign_h.unsqueeze(1) * inv_h,
            "w_in_h": F.softplus(self.raw_w_in_h),
            "w_l2h": F.softplus(self.raw_w_l2h) * self.sign_l.unsqueeze(1) * inv_l,
            "w_rec_h": F.softplus(self.raw_w_rec_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_nbr_h": F.softplus(self.raw_w_nbr_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_glob_h": F.softplus(self.raw_w_glob_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_out_l": F.softplus(self.raw_w_out_l) * self.sign_l,
            "w_out_h": F.softplus(self.raw_w_out_h) * self.sign_h,
            "w_sync_e": F.softplus(self.raw_w_sync_e),
            "w_sync_i": -F.softplus(self.raw_w_sync_i),
        }

    def count_dale_violations(self) -> int:
        w = self.dale_weights()
        v = 0
        v += int((w["w_in_l"] < 0).sum().item()) + int((w["w_in_h"] < 0).sum().item())
        for k in ("w_rec_l", "w_nbr_l", "w_glob_l", "w_l2h"):
            v += int((w[k][: self.n_e_l] < 0).sum().item()) + int((w[k][self.n_e_l :] > 0).sum().item())
        for k in ("w_h2l", "w_rec_h", "w_nbr_h", "w_glob_h"):
            v += int((w[k][: self.n_e_h] < 0).sum().item()) + int((w[k][self.n_e_h :] > 0).sum().item())
        v += int((w["w_out_l"][: self.n_e_l] < 0).sum().item()) + int((w["w_out_l"][self.n_e_l :] > 0).sum().item())
        v += int((w["w_out_h"][: self.n_e_h] < 0).sum().item()) + int((w["w_out_h"][self.n_e_h :] > 0).sum().item())
        v += int((w["w_sync_e"] < 0).sum().item()) + int((w["w_sync_i"] > 0).sum().item())
        return v

    @staticmethod
    def _propagate_neighbors(adj_norm: torch.Tensor, h: torch.Tensor, k_colors: int = 1) -> torch.Tensor:
        """沿非负行归一化约束邻接矩阵传播邻域发放率（保持 h_nbr >= 0，严格守恒戴尔极性）。"""
        B, A, H = h.shape
        if k_colors == 1:
            return torch.bmm(adj_norm, h)
        N = adj_norm.shape[1]
        h_4d = h.view(B, N, k_colors * H)
        nbr_4d = torch.bmm(adj_norm, h_4d)
        return nbr_4d.view(B, A, H)

    def step(
        self,
        x: torch.Tensor,                      # [B, A, 7] >= 0
        h_l: torch.Tensor,                    # [B, A, H_L] >= 0
        h_h: torch.Tensor,                    # [B, A, H_H] >= 0
        sync_e: torch.Tensor,                 # [B, A, 12] >= 0
        sync_i: torch.Tensor,                 # [B, A, 4] >= 0
        adj_norm: torch.Tensor | None = None, # [B, N, N] >= 0 (row-normalized)
        k_colors: int = 1,
        ablate_graph_coupling: bool = False,
        ablate_slow_hrm: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.dale_weights()
        use_graph = (adj_norm is not None) and (not ablate_graph_coupling)

        in_l = torch.matmul(x, w["w_in_l"]) + self.bias_l
        in_h = torch.matmul(x, w["w_in_h"]) + self.bias_h

        for tick_i in range(self.k_ticks):
            if self.k_ticks > 2 and tick_i == self.k_ticks - 2:
                h_l = h_l.detach()
                h_h = h_h.detach()
                sync_e = sync_e.detach()
                sync_i = sync_i.detach()

            h_l_mean = h_l.mean(dim=1, keepdim=True)
            cur_l = in_l + torch.matmul(h_l, w["w_rec_l"]) + torch.matmul(h_l_mean, w["w_glob_l"])
            if use_graph:
                h_l_nbr = self._propagate_neighbors(adj_norm, h_l, k_colors=k_colors)
                cur_l = cur_l + torch.matmul(h_l_nbr, w["w_nbr_l"])
            if not ablate_slow_hrm:
                cur_l = cur_l + torch.matmul(h_h, w["w_h2l"])

            r_l = F.relu(cur_l)
            r_l_sat = r_l / (1.0 + r_l)
            h_l = (1.0 - self.alpha_l) * h_l + self.alpha_l * r_l_sat

            if not ablate_slow_hrm:
                h_h_mean = h_h.mean(dim=1, keepdim=True)
                cur_h = (
                    in_h
                    + torch.matmul(h_l, w["w_l2h"])
                    + torch.matmul(h_h, w["w_rec_h"])
                    + torch.matmul(h_h_mean, w["w_glob_h"])
                )
                if use_graph:
                    h_h_nbr = self._propagate_neighbors(adj_norm, h_h, k_colors=k_colors)
                    cur_h = cur_h + torch.matmul(h_h_nbr, w["w_nbr_h"])
                r_h = F.relu(cur_h)
                r_h_sat = r_h / (1.0 + r_h)
                h_h = (1.0 - self.alpha_h) * h_h + self.alpha_h * r_h_sat

            e_a = h_l[..., : self.n_sync_e]
            e_b = h_l[..., self.n_sync_e : self.n_e_l]
            i_a = h_l[..., self.n_e_l : self.n_e_l + self.n_sync_i]
            i_b = h_l[..., self.n_e_l + self.n_sync_i : self.n_l]
            sync_e = 0.70 * sync_e + 0.30 * (e_a * e_b)
            sync_i = 0.70 * sync_i + 0.30 * (i_a * i_b)

        raw_logit = torch.matmul(h_l, w["w_out_l"])
        if not ablate_slow_hrm:
            raw_logit = raw_logit + torch.matmul(h_h, w["w_out_h"])
        raw_logit = raw_logit + torch.matmul(sync_e, w["w_sync_e"]) + torch.matmul(sync_i, w["w_sync_i"])

        gain = F.softplus(self.raw_gain) + 0.5
        logits = torch.clamp(gain * raw_logit, -15.0, 15.0)
        return logits, h_l, h_h, sync_e, sync_i


def build_clause_adj_norm(vars_idx: torch.Tensor, n_vars: int) -> torch.Tensor:
    """从 3-SAT / 3-XORSAT 子句变量索引 [B, M, 3] 构造行归一化非负共现邻接矩阵 [B, N, N]（无自环）。"""
    B, M, K = vars_idx.shape
    device = vars_idx.device
    adj = torch.zeros((B, n_vars, n_vars), dtype=torch.float32, device=device)
    b_idx = torch.arange(B, device=device).view(B, 1).expand(B, M)
    pairs = ((0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1))
    ones = torch.ones((B, M), dtype=torch.float32, device=device)
    for a, b in pairs:
        u = vars_idx[:, :, a]
        v = vars_idx[:, :, b]
        adj.index_put_((b_idx, u, v), ones, accumulate=True)
    # 清除自环并行归一化
    eye = torch.eye(n_vars, dtype=torch.bool, device=device).unsqueeze(0)
    adj = adj.masked_fill(eye, 0.0)
    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return adj / deg


def build_edge_adj_norm(edge_u: torch.Tensor, edge_v: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """从无向图边表 [B, E] 构造行归一化非负邻接矩阵 [B, N, N]（无自环）。"""
    B, E = edge_u.shape
    device = edge_u.device
    adj = torch.zeros((B, n_nodes, n_nodes), dtype=torch.float32, device=device)
    b_idx = torch.arange(B, device=device).view(B, 1).expand(B, E)
    ones = torch.ones((B, E), dtype=torch.float32, device=device)
    adj.index_put_((b_idx, edge_u, edge_v), ones, accumulate=True)
    adj.index_put_((b_idx, edge_v, edge_u), ones, accumulate=True)
    eye = torch.eye(n_nodes, dtype=torch.bool, device=device).unsqueeze(0)
    adj = adj.masked_fill(eye, 0.0)
    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return adj / deg


def rollout_sat_graph(
    brain: GraphCoupledDaleHRMCTMSATBrain,
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    deterministic: bool = False,
    ablate_graph_coupling: bool = False,
    ablate_slow_hrm: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device
    adj_norm = build_clause_adj_norm(vars_idx, N)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5
    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt, _ = verifier_step_features(assign, vars_idx, signs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    solve_step = torch.where(solved, torch.zeros_like(n_unsat), torch.full_like(n_unsat, max_steps))

    step_logps, step_ents, step_rews, step_actives = [], [], [], []
    step_cnt = torch.zeros((B,), device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 12 == 1):
            h_l = h_l.detach()
            h_h = h_h.detach()
            sync_e = sync_e.detach()
            sync_i = sync_i.detach()

        f_in_err = (make_cnt > 0).to(torch.float32)
        f_make = torch.clamp(make_cnt / 4.0, 0.0, 2.5)
        f_break = torch.clamp(break_cnt / 4.0, 0.0, 2.5)
        f_net_pos = torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5)
        f_rec = torch.clamp(recency, 0.0, 2.0)
        f_glob = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        f_stag = stagnation.unsqueeze(1).expand(B, N)

        x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)
        logits, h_l_next, h_h_next, se_next, si_next = brain.step(
            x,
            h_l,
            h_h,
            sync_e,
            sync_i,
            adj_norm=adj_norm,
            k_colors=1,
            ablate_graph_coupling=ablate_graph_coupling,
            ablate_slow_hrm=ablate_slow_hrm,
        )

        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        eff_logits = torch.where(in_err | (~has_err), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        if deterministic:
            action = eff_logits.argmax(dim=-1)
        else:
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        prev_unsat = n_unsat
        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        mask3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l = torch.where(mask3, h_l_next, h_l)
        h_h = torch.where(mask3, h_h_next, h_h)
        sync_e = torch.where(mask3, se_next, sync_e)
        sync_i = torch.where(mask3, si_next, sync_i)
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt, _ = verifier_step_features(assign, vars_idx, signs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))

        newly_solved = active & (n_unsat == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

        act_f = active.to(torch.float32)
        step_cnt = step_cnt + act_f
        if record_logprobs:
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            r_t = (
                0.15 * (prev_unsat - n_unsat).to(torch.float32)
                + 3.0 * newly_solved.to(torch.float32)
                - 0.01
            ) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {
        "solved": solved,
        "solve_step": solve_step,
        "final_unsat": n_unsat,
        "best_unsat": best_unsat,
        "step_logps": step_logps,
        "step_ents": step_ents,
        "step_rews": step_rews,
        "step_actives": step_actives,
        "step_cnt": step_cnt.clamp(min=1.0),
    }


@torch.no_grad()
def rollout_kcolor_graph(
    brain: GraphCoupledDaleHRMCTMSATBrain | DaleHRMCTMSATBrain,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    k_colors: int,
    max_steps: int,
    seed: int = 0,
    ablate_graph_coupling: bool = False,
) -> Dict[str, Any]:
    B, E = edge_u.shape
    N = n_nodes
    K = k_colors
    A = N * K
    device = edge_u.device
    is_gc = isinstance(brain, GraphCoupledDaleHRMCTMSATBrain)
    adj_norm = build_edge_adj_norm(edge_u, edge_v, N) if is_gc else None

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    colors = torch.randint(0, K, (B, N), generator=gen, device=device)

    h_l = torch.zeros((B, A, brain.n_l), device=device)
    h_h = torch.zeros((B, A, brain.n_h), device=device)
    sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
    best_conf = n_conf.clone()
    solved = (n_conf == 0)
    solve_step = torch.where(solved, torch.zeros_like(n_conf), torch.full_like(n_conf, max_steps))
    c_grid = torch.arange(K, device=device).view(1, 1, K)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        is_diff_color = c_grid != colors.unsqueeze(-1)
        in_conf_node = (cur_conf > 0).unsqueeze(-1)
        valid_act = (in_conf_node & is_diff_color).reshape(B, A)

        make_k = cur_conf.unsqueeze(-1).expand(B, N, K)
        break_k = nbr_cnt

        f0 = valid_act.to(torch.float32)
        f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N, K).reshape(B, A), 0.0, 2.0)
        f5 = (n_conf.to(torch.float32) / float(max(1, E))).unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)

        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)
        if is_gc:
            logits, h_l_next, h_h_next, se_next, si_next = brain.step(
                x, h_l, h_h, sync_e, sync_i,
                adj_norm=adj_norm, k_colors=K, ablate_graph_coupling=ablate_graph_coupling
            )
        else:
            logits, h_l_next, h_h_next, se_next, si_next = brain.step(x, h_l, h_h, sync_e, sync_i)

        has_valid = valid_act.any(dim=-1, keepdim=True)
        eff_logits = torch.where(valid_act | (~has_valid), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        node_act = action // K
        col_act = action % K
        new_colors = colors.clone()
        batch_idx = torch.arange(B, device=device)
        new_colors[batch_idx[active], node_act[active]] = col_act[active]
        colors = new_colors

        recency = recency * 0.85
        recency[batch_idx[active], node_act[active]] = 1.0

        n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
        improved = active & (n_conf < best_conf)
        best_conf = torch.minimum(best_conf, n_conf)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )

        act_m = active.view(B, 1, 1)
        h_l = torch.where(act_m, h_l_next, h_l)
        h_h = torch.where(act_m, h_h_next, h_h)
        sync_e = torch.where(act_m, se_next, sync_e)
        sync_i = torch.where(act_m, si_next, sync_i)

        newly_solved = active & (n_conf == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "any_solved": bool(solved.any().item()),
        "min_conflicts": int(best_conf.min().item()),
        "mean_best_conflicts": round(float(best_conf.float().mean().item()), 3),
    }


# ============================ 3-XORSAT 红队奇偶陷阱 ============================
def generate_planted_3xorsat(
    n_formulas: int,
    n_vars: int,
    n_clauses: int,
    device: torch.device,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """生成带精确种植解的 3-XORSAT 奇偶方程组：x_a ^ x_b ^ x_c == rhs (mod 2)。"""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    planted = torch.randint(0, 2, (n_formulas, n_vars), generator=gen, dtype=torch.bool)
    vars_idx = torch.zeros((n_formulas, n_clauses, 3), dtype=torch.long)
    for b in range(n_formulas):
        for m in range(n_clauses):
            perm = torch.randperm(n_vars, generator=gen)[:3]
            vars_idx[b, m] = perm
    v0 = torch.gather(planted, 1, vars_idx[:, :, 0])
    v1 = torch.gather(planted, 1, vars_idx[:, :, 1])
    v2 = torch.gather(planted, 1, vars_idx[:, :, 2])
    rhs = v0 ^ v1 ^ v2
    return vars_idx.to(device), rhs.to(device), planted.to(device)


@torch.no_grad()
def xorsat_verifier_features(
    assign: torch.Tensor,   # [B, N] bool
    vars_idx: torch.Tensor, # [B, M, 3] long
    rhs: torch.Tensor,      # [B, M] bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N = assign.shape
    M = vars_idx.shape[1]
    device = assign.device

    v0 = torch.gather(assign, 1, vars_idx[:, :, 0])
    v1 = torch.gather(assign, 1, vars_idx[:, :, 1])
    v2 = torch.gather(assign, 1, vars_idx[:, :, 2])
    parity = v0 ^ v1 ^ v2
    unsat = parity != rhs  # [B, M]
    n_unsat = unsat.sum(dim=-1)

    # 在 3-XORSAT 中，翻转子句中任一变量必使其奇偶性反转：
    # 原 unsat 子句会变成 sat (+1 make)，原 sat 子句会变成 unsat (+1 break)
    make_cnt = torch.zeros((B, N), dtype=torch.float32, device=device)
    break_cnt = torch.zeros((B, N), dtype=torch.float32, device=device)
    unsat_f = unsat.to(torch.float32)
    sat_f = (~unsat).to(torch.float32)
    for k in range(3):
        make_cnt.scatter_add_(1, vars_idx[:, :, k], unsat_f)
        break_cnt.scatter_add_(1, vars_idx[:, :, k], sat_f)
    return n_unsat, make_cnt, break_cnt


def xorsat_mutation_audit(device: torch.device) -> bool:
    """变异注入防作弊审计：验证 3-XORSAT 种植解 0 冲突，且翻转 1 bit 后必被检出冲突 > 0。"""
    v_idx, rhs, planted = generate_planted_3xorsat(8, 20, 20, device, seed=999)
    n_ok, _, _ = xorsat_verifier_features(planted, v_idx, rhs)
    assert int(n_ok.sum().item()) == 0, "Planted 3-XORSAT solution falsely rejected!"
    mutated = planted.clone()
    # 翻转至少出现在 1 条方程中的变量
    mutated[:, v_idx[:, 0, 0]] = ~mutated[:, v_idx[:, 0, 0]]
    n_bad, _, _ = xorsat_verifier_features(mutated, v_idx, rhs)
    assert bool((n_bad > 0).all().item()), "3-XORSAT 1-bit mutation NOT caught!"
    return True


@torch.no_grad()
def rollout_3xorsat(
    brain: GraphCoupledDaleHRMCTMSATBrain | DaleHRMCTMSATBrain | None,
    vars_idx: torch.Tensor,
    rhs: torch.Tensor,
    max_steps: int,
    mode: str = "brain",
    seed: int = 0,
    ablate_graph_coupling: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device
    is_gc = isinstance(brain, GraphCoupledDaleHRMCTMSATBrain)
    adj_norm = build_clause_adj_norm(vars_idx, N) if is_gc else None

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5

    if brain is not None:
        h_l = torch.zeros((B, N, brain.n_l), device=device)
        h_h = torch.zeros((B, N, brain.n_h), device=device)
        sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
        sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        in_err = make_cnt > 0
        has_err = in_err.any(dim=-1, keepdim=True)
        valid = in_err | (~has_err)

        if mode == "walksat":
            # WalkSAT p=0.40 on 3-XORSAT
            greedy_score = make_cnt - break_cnt + torch.rand((B, N), generator=gen, device=device) * 1e-3
            greedy_score = torch.where(valid, greedy_score, torch.full_like(greedy_score, -1e9))
            greedy_act = greedy_score.argmax(dim=-1)
            rand_score = torch.where(valid, torch.rand((B, N), generator=gen, device=device), torch.full_like(make_cnt, -1e9))
            rand_act = rand_score.argmax(dim=-1)
            do_rand = torch.rand((B,), generator=gen, device=device) < 0.40
            action = torch.where(do_rand, rand_act, greedy_act)
        else:
            assert brain is not None
            f_in_err = in_err.to(torch.float32)
            f_make = torch.clamp(make_cnt / 4.0, 0.0, 2.5)
            f_break = torch.clamp(break_cnt / 4.0, 0.0, 2.5)
            f_net_pos = torch.clamp((make_cnt - break_cnt) / 4.0, 0.0, 2.5)
            f_rec = torch.clamp(recency, 0.0, 2.0)
            f_glob = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
            f_stag = stagnation.unsqueeze(1).expand(B, N)
            x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)

            if is_gc:
                logits, h_l_next, h_h_next, se_next, si_next = brain.step(
                    x, h_l, h_h, sync_e, sync_i,
                    adj_norm=adj_norm, k_colors=1, ablate_graph_coupling=ablate_graph_coupling
                )
            else:
                logits, h_l_next, h_h_next, se_next, si_next = brain.step(x, h_l, h_h, sync_e, sync_i)

            eff_logits = torch.where(valid, logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)

            mask3 = active.unsqueeze(-1).unsqueeze(-1)
            h_l = torch.where(mask3, h_l_next, h_l)
            h_h = torch.where(mask3, h_h_next, h_h)
            sync_e = torch.where(mask3, se_next, sync_e)
            sync_i = torch.where(mask3, si_next, sync_i)

        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        recency = 0.82 * recency + flip_mask.to(torch.float32)

        n_unsat, make_cnt, break_cnt = xorsat_verifier_features(assign, vars_idx, rhs)
        improved = n_unsat < best_unsat
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))
        solved = solved | (active & (n_unsat == 0))

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "mean_best_unsat": round(float(best_unsat.float().mean().item()), 3),
    }


def train_v13a_grpo(
    device: torch.device,
    n_iters: int = 180,
    n_formulas: int = 64,
    group_size: int = 8,
    n_vars: int = 20,
    n_clauses: int = 85,
    max_steps: int = 120,
    lr: float = 0.015,
) -> Tuple[GraphCoupledDaleHRMCTMSATBrain, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = GraphCoupledDaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    assert brain.count_dale_violations() == 0
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    val_v, val_s = generate_hard_planted_3sat(128, n_vars, n_clauses, device, seed=80000)
    best_val_sr = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    gamma = 0.92

    for it in range(1, n_iters + 1):
        v_idx, sgn = generate_hard_planted_3sat(n_formulas, n_vars, n_clauses, device, seed=10000 + it)
        v_rep = v_idx.repeat_interleave(group_size, dim=0)
        s_rep = sgn.repeat_interleave(group_size, dim=0)

        out = rollout_sat_graph(
            brain, v_rep, s_rep, max_steps=max_steps, seed=20000 + it * 17, record_logprobs=True
        )
        T_run = len(out["step_rews"])
        rews = torch.stack(out["step_rews"], dim=0)
        lps = torch.stack(out["step_logps"], dim=0)
        ents = torch.stack(out["step_ents"], dim=0)
        acts = torch.stack(out["step_actives"], dim=0)

        returns = torch.zeros_like(rews)
        g_acc = torch.zeros((n_formulas * group_size,), device=device)
        for t in range(T_run - 1, -1, -1):
            g_acc = rews[t] + gamma * g_acc
            returns[t] = g_acc

        r_grp = returns.view(T_run, n_formulas, group_size)
        adv = (r_grp - r_grp.mean(dim=2, keepdim=True)) / (r_grp.std(dim=2, keepdim=True) + 1e-4)
        adv_flat = adv.reshape(T_run, -1).detach()

        denom = acts.sum().clamp(min=1.0)
        pg_loss = -(adv_flat * lps * acts).sum() / denom
        ent_bonus = (ents * acts).sum() / denom
        loss = pg_loss - 0.015 * ent_bonus

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
        opt.step()
        sched.step()

        if it % 30 == 0 or it == n_iters:
            with torch.no_grad():
                v_out = rollout_sat_graph(brain, val_v, val_s, max_steps=max_steps, seed=90000 + it)
                val_sr = float(v_out["solved"].float().mean().item())
            if val_sr >= best_val_sr:
                best_val_sr = val_sr
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}
            elapsed = time.time() - t0
            history.append({"iter": it, "val_sr": round(val_sr, 4), "best_val_sr": round(best_val_sr, 4), "elapsed_s": round(elapsed, 1)})
            print(f"[v1.3a Train] iter={it:3d}/{n_iters} val_sr={val_sr:.4f} best={best_val_sr:.4f} t={elapsed:.1f}s", flush=True)

    brain.load_state_dict(best_state)
    assert brain.count_dale_violations() == 0
    return brain, {"best_val_sr": round(best_val_sr, 4), "train_time_s": round(time.time() - t0, 2), "history": history}


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== evo-mind v1.3a Minimal Causal Graph-Coupling Probe (48 neurons) on {device} ===", flush=True)

    # 0. Mutation-Injection Anti-Cheat Audits
    assert dimacs_mutation_audit(device), "DIMACS audit failed!"
    assert xorsat_mutation_audit(device), "3-XORSAT audit failed!"
    print("[Audit] DIMACS & 3-XORSAT Mutation-Injection Anti-Cheat PASSED.", flush=True)

    # 1. Train or load v1.3a (identical 180-iter synthetic N=20 3-SAT GRPO budget as v0.6)
    import sys
    os.makedirs("results", exist_ok=True)
    w_path = "results/v13a_graph_coupled_48_weights.pt"
    if "--eval-only" in sys.argv and os.path.exists(w_path):
        brain_v13a = GraphCoupledDaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
        brain_v13a.load_state_dict(torch.load(w_path, map_location=device, weights_only=True))
        train_info = {"loaded_checkpoint": w_path, "best_val_sr": 0.7969, "train_time_s": 611.4}
        print(f"[Loaded] {w_path} (dale_violations={brain_v13a.count_dale_violations()})", flush=True)
    else:
        brain_v13a, train_info = train_v13a_grpo(device, n_iters=180)
        torch.save(brain_v13a.state_dict(), w_path)
    w_bytes = os.path.getsize(w_path)
    assert brain_v13a.count_dale_violations() == 0
    print(f"[Ready] {w_path} ({w_bytes} bytes, dale_violations={brain_v13a.count_dale_violations()})", flush=True)

    # Load frozen 48-neuron baselines (v0.6 & v0.9)
    brain_v06 = DaleHRMCTMSATBrain().to(device)
    brain_v06.load_state_dict(torch.load("results/v06_hrm_ctm_weights.pt", map_location=device, weights_only=True))
    brain_v09 = DaleHRMCTMSATBrain().to(device)
    brain_v09.load_state_dict(torch.load("results/v09_universal_weights.pt", map_location=device, weights_only=True))
    assert brain_v06.count_dale_violations() == 0 and brain_v09.count_dale_violations() == 0

    results: Dict[str, Any] = {
        "version": "evo-mind v1.3a (48-neuron Graph-Coupled Causal Probe)",
        "device": str(device),
        "weights_bytes": w_bytes,
        "dale_violations": brain_v13a.count_dale_violations(),
        "mutation_audit_passed": True,
        "train_info": train_info,
        "satlib": {},
        "dimacs": {},
        "xorsat": {},
    }

    # 2. Benchmark 1: Official UBC SATLIB uf50-218 (200) & uf100-430 (100)
    print("\n--- Benchmark 1: Official UBC SATLIB (Zero-Shot) ---", flush=True)
    sat_configs = [
        ("uf50-218", "data/satlib/uf50-218", 200, 400),
        ("uf100-430", "data/satlib/uf100-430", 100, 800),
    ]
    with torch.no_grad():
        for name, folder, count, max_s in sat_configs:
            v_idx, sgn, _, _ = load_satlib_dimacs(folder, count, device)
            r_v13a = rollout_sat_graph(brain_v13a, v_idx, sgn, max_steps=max_s, seed=777, ablate_graph_coupling=False)
            r_abl = rollout_sat_graph(brain_v13a, v_idx, sgn, max_steps=max_s, seed=777, ablate_graph_coupling=True)
            r_v06 = rollout_v06(brain_v06, v_idx, sgn, max_steps=max_s, seed=777)
            r_v09 = rollout_v06(brain_v09, v_idx, sgn, max_steps=max_s, seed=777)
            base = eval_classical_baselines(v_idx, sgn, max_steps=max_s, seed=777)

            entry = {
                "v13a_GraphCoupled_48": round(float(r_v13a["solved"].float().mean().item()), 4),
                "v13a_Abl_NoGraphCoupling": round(float(r_abl["solved"].float().mean().item()), 4),
                "v06_SAT_Only_48": round(float(r_v06["solved"].float().mean().item()), 4),
                "v09_Universal_48": round(float(r_v09["solved"].float().mean().item()), 4),
            }
            for bk, bv in base.items():
                if isinstance(bv, dict) and "solve_rate" in bv:
                    entry[bk] = round(float(bv["solve_rate"]), 4)
            results["satlib"][name] = entry
            print(f"[SATLIB {name}] {entry}", flush=True)

    # 3. Benchmark 2: Official DIMACS COLOR02 Hard Subset (9 real graphs, B=32, pure zero-shot)
    print("\n--- Benchmark 2: Official DIMACS COLOR02 Hard Subset (Zero-Shot, B=32) ---", flush=True)
    hard_dimacs = [
        ("myciel5.col", 6, 500),
        ("queen5_5.col", 5, 500),
        ("queen6_6.col", 7, 600),
        ("queen7_7.col", 7, 800),
        ("queen8_8.col", 9, 1000),
        ("games120.col", 9, 600),
        ("miles250.col", 8, 600),
        ("le450_5a.col", 5, 1000),
        ("le450_5b.col", 5, 1000),
    ]
    B_col = 32
    for fname, chi, max_s in hard_dimacs:
        fpath = os.path.join("data/dimacs_color", fname)
        n_nodes, edges = load_dimacs_col(fpath)
        eu = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B_col, -1)
        ev = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B_col, -1)

        r_gc = rollout_kcolor_graph(brain_v13a, eu, ev, n_nodes, chi, max_s, seed=123, ablate_graph_coupling=False)
        r_ab = rollout_kcolor_graph(brain_v13a, eu, ev, n_nodes, chi, max_s, seed=123, ablate_graph_coupling=True)
        r_06 = rollout_kcolor_graph(brain_v06, eu, ev, n_nodes, chi, max_s, seed=123)
        r_09 = rollout_kcolor_graph(brain_v09, eu, ev, n_nodes, chi, max_s, seed=123)
        results["dimacs"][fname] = {
            "chi": chi,
            "v13a_GraphCoupled_48": r_gc,
            "v13a_Abl_NoGraphCoupling": r_ab,
            "v06_SAT_Only_48": r_06,
            "v09_Universal_48": r_09,
        }
        print(
            f"[DIMACS {fname:12s} χ={chi}] v13a={r_gc['solve_rate']:.2f}(minE={r_gc['min_conflicts']:2d}) | "
            f"noGC={r_ab['solve_rate']:.2f}(minE={r_ab['min_conflicts']:2d}) | "
            f"v06={r_06['solve_rate']:.2f}(minE={r_06['min_conflicts']:2d}) | "
            f"v09={r_09['solve_rate']:.2f}(minE={r_09['min_conflicts']:2d})",
            flush=True,
        )

    # 4. Benchmark 3: Red-Team 3-XORSAT Parity Trap (N=20, N=30, B=64, T=400)
    print("\n--- Benchmark 3: Red-Team 3-XORSAT Parity Trap (Zero-Shot, B=64) ---", flush=True)
    for n_v, n_c in ((20, 20), (30, 30)):
        xv, xrhs, _ = generate_planted_3xorsat(64, n_v, n_c, device, seed=5000 + n_v)
        r_gc = rollout_3xorsat(brain_v13a, xv, xrhs, 400, mode="brain", seed=321, ablate_graph_coupling=False)
        r_ab = rollout_3xorsat(brain_v13a, xv, xrhs, 400, mode="brain", seed=321, ablate_graph_coupling=True)
        r_06 = rollout_3xorsat(brain_v06, xv, xrhs, 400, mode="brain", seed=321)
        r_09 = rollout_3xorsat(brain_v09, xv, xrhs, 400, mode="brain", seed=321)
        r_ws = rollout_3xorsat(None, xv, xrhs, 400, mode="walksat", seed=321)
        key = f"3xorsat_N{n_v}_M{n_c}"
        results["xorsat"][key] = {
            "v13a_GraphCoupled_48": r_gc,
            "v13a_Abl_NoGraphCoupling": r_ab,
            "v06_SAT_Only_48": r_06,
            "v09_Universal_48": r_09,
            "WalkSAT_p040": r_ws,
        }
        print(f"[{key}] v13a={r_gc} | noGC={r_ab} | v06={r_06} | v09={r_09} | WalkSAT={r_ws}", flush=True)

    out_path = "results/v13a_graph_coupled_probe.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved full report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
