"""evo-mind v0.6: HRM (Two-Timescale Fast/Slow Hierarchy) + CTM (Multi-Tick Deliberation & Synchronization)
on Strict Dale-Safe E/I Micro-Brain via Pure GRPO-RLVR (3-SAT Phase Transition).

核心升级（相对 v0.5 的第一块“他山之玉”严格对照实验）：
1. 移植 HRM (sapientinc/HRM) 的快慢双时间尺度分层循环：
   - 快环 f_L (24 E / 8 I, alpha_E=0.50, alpha_I=0.85)：负责局部子句冲突评估与即时动作竞争。
   - 慢环 f_H (12 E / 4 I, alpha_E=0.08, alpha_I=0.18，~6x 更慢，零离散时钟)：持续整合全局冲突趋势，
     通过自顶向下突触 W_H2L 调控快环策略与宏观回溯节奏。
2. 移植 CTM (SakanaAI/continuous-thought-machines) 的内部多拍沉思 + 神经元同步读出：
   - 每次真正翻转变量前，微脑在内部时间轴上推进 K_ticks=3 拍快慢 E/I 动力学与全局侧抑制，
     让各变量先在内部完成多轮竞争与冲突传播再出手。
   - 维护连续指数神经元共发放同步迹 S_EE (E-E 兴奋性同步 >=0) 与 S_II (I-I 抑制性同步 >=0)，
     以严格戴尔符号读出直接参与翻转 logit。
3. 严格零违规与公平对照：
   - dale_violations == 0（全部突触矩阵经 softplus * dale_sign 强约束）。
   - 仅在 N=20, M=85 (α=4.25) 上纯 GRPO-RLVR 训练（零监督、零求解器），随后在完全相同的盲测集
     (Unseen N=20 / OOD N=30 / OOD N=50) + 新增极限盲测 OOD N=100 (2^100 ≈ 1.26e30) 上零调参硬刚
     WalkSAT / ProbSAT / Greedy / Gen0，并执行 5 组因果消融（去慢环 HRM / 去多拍与同步 CTM / 去禁忌迹 / 去循环 / Gen0）。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_sat import (
    eval_classical_baselines,
    generate_hard_planted_3sat,
    verifier_step_features,
)


class DaleHRMCTMSATBrain(nn.Module):
    """严格戴尔定律两级快慢 E/I 分层循环 + 多拍内部沉思与共发放同步微脑（48 神经元/变量，dale_violations = 0）。"""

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
        # 同步配对数：12 对 E-E 兴奋性共发放 + 4 对 I-I 抑制性共发放（总 16 维严格分符号）
        self.n_sync_e = n_e_l // 2  # 12
        self.n_sync_i = n_i_l // 2  # 4

        # --- 精确皮层 E/I 平衡初始化（E:I = 3:1，故抑制突触初始略强，防止 Naka-Rushton 饱和） ---
        def _ei_init(n_e: int, n_i: int, out_dim: int, base_e: float = -2.2, base_i: float = -1.1) -> torch.Tensor:
            w_e = torch.randn(n_e, out_dim) * 0.25 + base_e
            w_i = torch.randn(n_i, out_dim) * 0.25 + base_i
            return torch.cat([w_e, w_i], dim=0)

        # --- 快环 f_L 突触（严格 Dale） ---
        self.raw_w_in_l = nn.Parameter(torch.randn(n_in, self.n_l) * 0.35 - 0.8)
        self.raw_w_rec_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.4, -1.2))
        self.raw_w_glob_l = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_l, -2.8, -1.6))
        self.raw_w_h2l = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_l, -2.5, -1.4))
        self.bias_l = nn.Parameter(torch.zeros(self.n_l))

        # --- 慢环 f_H 突触（严格 Dale） ---
        self.raw_w_in_h = nn.Parameter(torch.randn(n_in, self.n_h) * 0.30 - 1.0)
        self.raw_w_l2h = nn.Parameter(_ei_init(n_e_l, n_i_l, self.n_h, -2.4, -1.2))
        self.raw_w_rec_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.5, -1.3))
        self.raw_w_glob_h = nn.Parameter(_ei_init(n_e_h, n_i_h, self.n_h, -2.8, -1.6))
        self.bias_h = nn.Parameter(torch.zeros(self.n_h))

        # --- 读出层（快环 + 慢环 + CTM 共发放同步，全部严格 Dale） ---
        self.raw_w_out_l = nn.Parameter(torch.cat([torch.randn(n_e_l) * 0.3 - 1.0, torch.randn(n_i_l) * 0.3 - 0.2]))
        self.raw_w_out_h = nn.Parameter(torch.cat([torch.randn(n_e_h) * 0.3 - 1.4, torch.randn(n_i_h) * 0.3 - 0.6]))
        self.raw_w_sync_e = nn.Parameter(torch.randn(self.n_sync_e) * 0.3 - 1.4)
        self.raw_w_sync_i = nn.Parameter(torch.randn(self.n_sync_i) * 0.3 - 0.6)
        self.raw_gain = nn.Parameter(torch.tensor(1.0))

        # 生物时间常数：快环 (0.50 / 0.85) vs 慢环 (0.08 / 0.18)，零离散时钟！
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
            "w_glob_l": F.softplus(self.raw_w_glob_l) * self.sign_l.unsqueeze(1) * inv_l,
            "w_h2l": F.softplus(self.raw_w_h2l) * self.sign_h.unsqueeze(1) * inv_h,
            "w_in_h": F.softplus(self.raw_w_in_h),
            "w_l2h": F.softplus(self.raw_w_l2h) * self.sign_l.unsqueeze(1) * inv_l,
            "w_rec_h": F.softplus(self.raw_w_rec_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_glob_h": F.softplus(self.raw_w_glob_h) * self.sign_h.unsqueeze(1) * inv_h,
            "w_out_l": F.softplus(self.raw_w_out_l) * self.sign_l,
            "w_out_h": F.softplus(self.raw_w_out_h) * self.sign_h,
            "w_sync_e": F.softplus(self.raw_w_sync_e),       # >= 0 (E-E co-firing)
            "w_sync_i": -F.softplus(self.raw_w_sync_i),      # <= 0 (I-I co-firing)
        }

    def count_dale_violations(self) -> int:
        w = self.dale_weights()
        v = 0
        v += int((w["w_in_l"] < 0).sum().item()) + int((w["w_in_h"] < 0).sum().item())
        for k in ("w_rec_l", "w_glob_l", "w_l2h"):
            v += int((w[k][: self.n_e_l] < 0).sum().item()) + int((w[k][self.n_e_l :] > 0).sum().item())
        for k in ("w_h2l", "w_rec_h", "w_glob_h"):
            v += int((w[k][: self.n_e_h] < 0).sum().item()) + int((w[k][self.n_e_h :] > 0).sum().item())
        v += int((w["w_out_l"][: self.n_e_l] < 0).sum().item()) + int((w["w_out_l"][self.n_e_l :] > 0).sum().item())
        v += int((w["w_out_h"][: self.n_e_h] < 0).sum().item()) + int((w["w_out_h"][self.n_e_h :] > 0).sum().item())
        v += int((w["w_sync_e"] < 0).sum().item()) + int((w["w_sync_i"] > 0).sum().item())
        return v

    def step(
        self,
        x: torch.Tensor,          # [B, N, 7] >= 0
        h_l: torch.Tensor,        # [B, N, H_L] >= 0
        h_h: torch.Tensor,        # [B, N, H_H] >= 0
        sync_e: torch.Tensor,     # [B, N, 12] >= 0
        sync_i: torch.Tensor,     # [B, N, 4] >= 0
        ablate_recurrent: bool = False,
        ablate_slow_hrm: bool = False,
        ablate_ctm_ticks_sync: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.dale_weights()
        ticks = 1 if ablate_ctm_ticks_sync else self.k_ticks

        in_l = torch.matmul(x, w["w_in_l"]) + self.bias_l
        in_h = torch.matmul(x, w["w_in_h"]) + self.bias_h

        for tick_i in range(ticks):
            # HRM 风格局部截断梯度：前序沉思拍推进完整动力学，最后两拍保持端到端反传，避免深层梯度消失
            if ticks > 2 and tick_i == ticks - 2:
                h_l = h_l.detach()
                h_h = h_h.detach()
                sync_e = sync_e.detach()
                sync_i = sync_i.detach()
            cur_l = in_l
            if not ablate_recurrent:
                h_l_mean = h_l.mean(dim=1, keepdim=True)
                cur_l = cur_l + torch.matmul(h_l, w["w_rec_l"]) + torch.matmul(h_l_mean, w["w_glob_l"])
                if not ablate_slow_hrm:
                    cur_l = cur_l + torch.matmul(h_h, w["w_h2l"])
            r_l = F.relu(cur_l)
            r_l_sat = r_l / (1.0 + r_l)  # Naka-Rushton [0, 1)
            h_l = (1.0 - self.alpha_l) * h_l + self.alpha_l * r_l_sat

            if not ablate_slow_hrm:
                cur_h = in_h
                if not ablate_recurrent:
                    h_h_mean = h_h.mean(dim=1, keepdim=True)
                    cur_h = (
                        cur_h
                        + torch.matmul(h_l, w["w_l2h"])
                        + torch.matmul(h_h, w["w_rec_h"])
                        + torch.matmul(h_h_mean, w["w_glob_h"])
                    )
                r_h = F.relu(cur_h)
                r_h_sat = r_h / (1.0 + r_h)
                h_h = (1.0 - self.alpha_h) * h_h + self.alpha_h * r_h_sat

            # CTM 神经元共发放同步迹（连续指数平滑，E-E 与 I-I 严格分离）
            e_a = h_l[..., : self.n_sync_e]
            e_b = h_l[..., self.n_sync_e : self.n_e_l]
            i_a = h_l[..., self.n_e_l : self.n_e_l + self.n_sync_i]
            i_b = h_l[..., self.n_e_l + self.n_sync_i : self.n_l]
            sync_e = 0.70 * sync_e + 0.30 * (e_a * e_b)
            sync_i = 0.70 * sync_i + 0.30 * (i_a * i_b)

        raw_logit = torch.matmul(h_l, w["w_out_l"])
        if not ablate_slow_hrm:
            raw_logit = raw_logit + torch.matmul(h_h, w["w_out_h"])
        if not ablate_ctm_ticks_sync:
            raw_logit = raw_logit + torch.matmul(sync_e, w["w_sync_e"]) + torch.matmul(sync_i, w["w_sync_i"])

        gain = F.softplus(self.raw_gain) + 0.5
        logits = torch.clamp(gain * raw_logit, -15.0, 15.0)
        return logits, h_l, h_h, sync_e, sync_i


def rollout_v06(
    brain: DaleHRMCTMSATBrain,
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    deterministic: bool = False,
    focus_broken_clauses: bool = True,
    ablate_recurrent: bool = False,
    ablate_slow_hrm: bool = False,
    ablate_ctm_ticks_sync: bool = False,
    ablate_tabu: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device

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

    step_logps = []
    step_ents = []
    step_rews = []
    step_actives = []
    step_cnt = torch.zeros((B,), device=device)
    backtrack_flips = torch.zeros((B,), device=device)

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
        f_glob = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        if ablate_tabu:
            f_rec = torch.zeros_like(recency)
            f_stag = torch.zeros_like(f_glob)
        else:
            f_rec = torch.clamp(recency, 0.0, 2.0)
            f_stag = stagnation.unsqueeze(1).expand(B, N)

        x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)
        logits, h_l_next, h_h_next, se_next, si_next = brain.step(
            x,
            h_l,
            h_h,
            sync_e,
            sync_i,
            ablate_recurrent=ablate_recurrent,
            ablate_slow_hrm=ablate_slow_hrm,
            ablate_ctm_ticks_sync=ablate_ctm_ticks_sync,
        )

        if focus_broken_clauses:
            in_err = make_cnt > 0
            has_err = in_err.any(dim=-1, keepdim=True)
            eff_logits = torch.where(in_err | (~has_err), logits, torch.full_like(logits, -1e9))
        else:
            eff_logits = logits

        probs = F.softmax(eff_logits, dim=-1)
        if deterministic:
            action = eff_logits.argmax(dim=-1)
        else:
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)

        chosen_make = make_cnt.gather(1, action.unsqueeze(1)).squeeze(1)
        chosen_break = break_cnt.gather(1, action.unsqueeze(1)).squeeze(1)
        backtrack_flips = backtrack_flips + ((chosen_break > chosen_make) & active).to(torch.float32)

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
        "backtrack_flips": backtrack_flips,
    }


def train_v06_grpo(
    device: torch.device,
    n_iters: int = 180,
    n_formulas: int = 64,
    group_size: int = 8,
    n_vars: int = 20,
    n_clauses: int = 85,
    max_steps: int = 120,
    lr: float = 0.015,
) -> Tuple[DaleHRMCTMSATBrain, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    val_v, val_s = generate_hard_planted_3sat(128, n_vars, n_clauses, device, seed=80000)
    best_val_sr = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    total_verifier_steps = 0
    gamma = 0.92

    for it in range(1, n_iters + 1):
        v_idx, sgn = generate_hard_planted_3sat(n_formulas, n_vars, n_clauses, device, seed=10000 + it)
        v_rep = v_idx.repeat_interleave(group_size, dim=0)
        s_rep = sgn.repeat_interleave(group_size, dim=0)

        out = rollout_v06(
            brain,
            v_rep,
            s_rep,
            max_steps=max_steps,
            seed=20000 + it * 17,
            deterministic=False,
            focus_broken_clauses=True,
            record_logprobs=True,
        )
        total_verifier_steps += int(out["step_cnt"].sum().item())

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
        loss = pg_loss - 0.025 * ent_bonus

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.5)
        opt.step()
        sched.step()

        if it % 20 == 0 or it == n_iters:
            with torch.no_grad():
                vo = rollout_v06(brain, val_v, val_s, max_steps=160, seed=80777, focus_broken_clauses=True)
                vsr = float(vo["solved"].to(torch.float32).mean().item())
            if vsr > best_val_sr:
                best_val_sr = vsr
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

        solved_f = out["solved"].to(torch.float32)
        if it in (1, 5, 10, 25, 50, 80, 120, 150, n_iters):
            sr = float(solved_f.mean().item())
            ms = float(out["solve_step"][out["solved"]].to(torch.float32).mean().item()) if out["solved"].any() else float(max_steps)
            bt = float(out["backtrack_flips"].mean().item())
            rec = {
                "iter": it,
                "train_solve_rate": round(sr, 4),
                "mean_steps": round(ms, 2),
                "mean_backtracks": round(bt, 2),
                "verifier_steps_cum": total_verifier_steps,
                "elapsed_s": round(time.time() - t0, 2),
            }
            history.append(rec)
            print(
                f"  [v0.6 HRM+CTM iter {it:3d}/{n_iters}] solve={sr:.4f} | steps={ms:5.1f} | "
                f"backtracks={bt:4.1f} | cum_steps={total_verifier_steps:,} ({rec['elapsed_s']}s)",
                flush=True,
            )

    brain.load_state_dict(best_state)
    return brain, {
        "train_wall_s": round(time.time() - t0, 2),
        "total_verifier_steps": total_verifier_steps,
        "best_val_solve_rate": round(best_val_sr, 4),
        "history": history,
        "dale_violations": brain.count_dale_violations(),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RLVR-SAT v0.6 HRM+CTM] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    torch.manual_seed(42)
    gen0_brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)

    brain, train_info = train_v06_grpo(device=device)
    assert brain.count_dale_violations() == 0, "Dale's Law violated!"

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(brain.state_dict(), os.path.join(out_dir, "v06_hrm_ctm_weights.pt"))

    # 锁定盲测集：完全复用 v0.5 的 90001 / 90002 / 90003 + 新增极限盲测 OOD N=100 (2^100, seed 90004)
    suites = [
        ("Unseen_N20_M85", 256, 20, 85, 200, 90001),
        ("OOD_ZeroShot_N30_M128", 256, 30, 128, 350, 90002),
        ("OOD_ZeroShot_N50_M213", 128, 50, 213, 600, 90003),
        ("OOD_ZeroShot_N100_M426", 128, 100, 426, 1200, 90004),
    ]

    eval_results: Dict[str, Any] = {}
    for name, B, N, M, T, seed in suites:
        v_idx, sgn = generate_hard_planted_3sat(B, N, M, device, seed=seed)
        baselines = eval_classical_baselines(v_idx, sgn, max_steps=T, seed=seed + 777)

        conds = [
            ("RLVR_v06_HRM_CTM_Intact", brain, False, False, False, False),
            ("Ablation_NoSlowHRM", brain, False, True, False, False),
            ("Ablation_NoCTM_SingleTick", brain, False, False, True, False),
            ("Ablation_NoTabuTrace", brain, False, False, False, True),
            ("Ablation_NoRecurrent", brain, True, False, False, False),
            ("Negative_Gen0_Untrained", gen0_brain, False, False, False, False),
        ]
        brain_res = {}
        for cname, model, ab_rec, ab_hrm, ab_ctm, ab_tabu in conds:
            with torch.no_grad():
                out = rollout_v06(
                    model,
                    v_idx,
                    sgn,
                    max_steps=T,
                    seed=seed + 777,
                    deterministic=False,
                    ablate_recurrent=ab_rec,
                    ablate_slow_hrm=ab_hrm,
                    ablate_ctm_ticks_sync=ab_ctm,
                    ablate_tabu=ab_tabu,
                    record_logprobs=False,
                )
            solved = out["solved"]
            brain_res[cname] = {
                "solve_rate": round(float(solved.to(torch.float32).mean().item()), 4),
                "mean_steps_solved": round(float(out["solve_step"][solved].to(torch.float32).mean().item()), 2) if solved.any() else float(T),
                "mean_final_unsat": round(float(out["final_unsat"].to(torch.float32).mean().item()), 3),
                "mean_backtracks": round(float(out["backtrack_flips"].mean().item()), 2),
            }

        eval_results[name] = {
            "n_instances": B,
            "n_vars": N,
            "n_clauses": M,
            "alpha": round(M / N, 2),
            "max_steps": T,
            "brain": brain_res,
            "baselines": baselines,
        }
        b_int = brain_res["RLVR_v06_HRM_CTM_Intact"]
        print(
            f"\n[{name} α={M/N:.2f}, B={B}, T={T}]\n"
            f"  RLVR_v06_HRM_CTM_Intact  : solve={b_int['solve_rate']:.4f} (steps={b_int['mean_steps_solved']}, backtracks={b_int['mean_backtracks']})\n"
            f"  Ablation_NoSlowHRM       : solve={brain_res['Ablation_NoSlowHRM']['solve_rate']:.4f}\n"
            f"  Ablation_NoCTM_1Tick     : solve={brain_res['Ablation_NoCTM_SingleTick']['solve_rate']:.4f}\n"
            f"  Ablation_NoTabuTrace     : solve={brain_res['Ablation_NoTabuTrace']['solve_rate']:.4f}\n"
            f"  Ablation_NoRecurrent     : solve={brain_res['Ablation_NoRecurrent']['solve_rate']:.4f}\n"
            f"  Negative_Gen0_Untrained  : solve={brain_res['Negative_Gen0_Untrained']['solve_rate']:.4f}\n"
            f"  Baseline_Greedy          : solve={baselines['GreedyHillClimb']['solve_rate']:.4f}\n"
            f"  Baseline_WalkSAT_040     : solve={baselines['WalkSAT_p040']['solve_rate']:.4f} (steps={baselines['WalkSAT_p040']['mean_steps_solved']})\n"
            f"  Baseline_ProbSAT_23      : solve={baselines['ProbSAT_cb23']['solve_rate']:.4f} (steps={baselines['ProbSAT_cb23']['mean_steps_solved']})",
            flush=True,
        )

    payload = {
        "version": "evo-mind v0.6 (HRM Fast/Slow Hierarchy + CTM Multi-Tick & Sync, Strict Dale-Safe)",
        "architecture": {
            "n_in": 7,
            "fast_L": {"n_e": 24, "n_i": 8, "alpha_e": 0.50, "alpha_i": 0.85},
            "slow_H": {"n_e": 12, "n_i": 4, "alpha_e": 0.08, "alpha_i": 0.18},
            "ctm_internal_ticks": 3,
            "ctm_sync_pairs": {"e_e": 12, "i_i": 4},
            "dale_violations": brain.count_dale_violations(),
            "zero_supervised_teacher": True,
            "zero_solver_calls": True,
            "zero_discrete_timers": True,
        },
        "train": train_info,
        "blind_eval": eval_results,
    }
    out_path = os.path.join(out_dir, "v06_rlvr_sat_hrm_ctm.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
