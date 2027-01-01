"""evo-mind v0.5: Pure RLVR (Reinforcement Learning with Verifiable Rewards) on Strict Dale-Safe E/I Brain.

核心目标：
- 将经典 NP-Complete 形式化验证器（Barthel 零极性偏差相变临界 3-SAT，α = m/n ≈ 4.25）的精确报错与
  通过信号直接作为强化学习奖励（GRPO 组内相对优势，零监督教师、零求解器作弊），在 RTX 4060 GPU 上
  通过数百万步验证器试错，把「构造反例/满足赋值、权衡子句冲突、跳出死胡同回溯」直接焊进严格遵守
  戴尔定律（24 E / 8 I, dale_violations == 0）的脉冲/发放率循环微脑权重中。
- 仅在 n=20 (m=85) 上训练，随后在完全未见的 n=20 / n=30 (2^30) / n=50 (2^50) 盲测公式集上零调参
  硬刚 Random / Greedy / WalkSAT / ProbSAT，并执行三重因果消融（Gen0 未训练 / 切断循环记忆 / 切断回溯迹）。
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ────────────────────────────────────────────────────────── 1. Barthel 零偏差相变 3-SAT 确定性验证器（GPU 向量化）
@torch.no_grad()
def generate_hard_planted_3sat(
    batch_size: int,
    n_vars: int,
    n_clauses: int,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成 Barthel (2002) 零极性偏差硬随机可满足 3-SAT 公式（P(k=1)=0.65, P(k=2)=0.20, P(k=3)=0.15）。

    数学性质：每个变量的期望正/负文字出现次数严格相等（E[2k-3] = -0.65 + 0.20 + 0.45 = 0.00），
    不存在简单多数表决捷径；同时 100% 保证存在至少一个满足解（解永不泄露给大脑）。
    返回:
      vars_idx: [B, M, 3] long, 每个子句的 3 个互异变量索引 (0..N-1)
      signs:    [B, M, 3] bool, True 表示正文字 x_i，False 表示负文字 ¬x_i
    """
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    # 隐藏满足解 x* ∈ {False, True}^N（仅用于构造公式，不暴露给任何求解器或大脑）
    planted = torch.rand((batch_size, n_vars), generator=gen, device=device) < 0.5

    # 为每个子句采样 3 个互异变量（通过随机打分 topk 实现全 GPU 并行无放回采样）
    scores = torch.rand((batch_size, n_clauses, n_vars), generator=gen, device=device)
    vars_idx = torch.topk(scores, k=3, dim=-1).indices  # [B, M, 3]

    # 取出每个文字位对应的 planted 真值
    planted_exp = planted.unsqueeze(1).expand(batch_size, n_clauses, n_vars)
    p_vals = torch.gather(planted_exp, dim=2, index=vars_idx)  # [B, M, 3] bool

    # 按 Barthel 零偏差分布采样每条子句中与 planted 一致的文字数 k ∈ {1, 2, 3}
    u = torch.rand((batch_size, n_clauses), generator=gen, device=device)
    k_match = torch.where(u < 0.65, 1, torch.where(u < 0.85, 2, 3))  # [B, M]

    # 随机排列 3 个文字槽位，前 k_match 个与 planted 一致，其余取反
    perm_scores = torch.rand((batch_size, n_clauses, 3), generator=gen, device=device)
    rank = perm_scores.argsort(dim=-1).argsort(dim=-1)  # [B, M, 3] in {0, 1, 2}
    agree = rank < k_match.unsqueeze(-1)  # [B, M, 3] bool
    signs = torch.where(agree, p_vals, ~p_vals)  # True => x_i, False => ~x_i
    return vars_idx, signs


@torch.no_grad()
def verifier_step_features(
    assign: torch.Tensor,      # [B, N] bool
    vars_idx: torch.Tensor,    # [B, M, 3] long
    signs: torch.Tensor,       # [B, M, 3] bool
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """确定性 3-SAT 验证器前向校验：返回 (n_unsat [B], make_cnt [B, N], break_cnt [B, N], unsat_deg [B, N])。

    纯确定性子句校验器（等价于编译器报错信息）：
    - n_unsat: 当前违约子句总数（0 表示已构造出合法反例/满足赋值 QED）
    - make_cnt[i]: 若翻转变量 i，当前违约子句中将立刻修复的数量
    - break_cnt[i]: 若翻转变量 i，当前已满足子句中将被破坏的数量（唯一真文字被翻毁）
    - unsat_deg[i]: 当前包含变量 i 的违约子句数（报错参与度）
    """
    B, N = assign.shape
    M = vars_idx.shape[1]

    lit_vals = torch.gather(assign.unsqueeze(1).expand(B, M, N), dim=2, index=vars_idx)  # [B, M, 3]
    lit_sat = (lit_vals == signs)  # [B, M, 3] bool
    sat_cnt = lit_sat.sum(dim=-1)  # [B, M] in {0, 1, 2, 3}

    is_unsat = (sat_cnt == 0)  # [B, M]
    n_unsat = is_unsat.sum(dim=-1)  # [B]

    # 若子句违约（sat_cnt == 0），翻转其中任意一个变量都会让该子句满足 => make += 1 & unsat_deg += 1
    unsat_f = is_unsat.unsqueeze(-1).expand(B, M, 3).to(torch.float32)
    flat_idx = vars_idx.reshape(B, M * 3)
    make_cnt = torch.zeros((B, N), device=assign.device, dtype=torch.float32)
    make_cnt.scatter_add_(1, flat_idx, unsat_f.reshape(B, M * 3))
    unsat_deg = make_cnt  # 在 3-SAT 中每条子句 3 变量互异，故 make_cnt == unsat_deg

    # 若子句恰好只有 1 个真文字（sat_cnt == 1），翻转该唯一真文字将破坏该子句 => break += 1
    is_critical = (sat_cnt == 1).unsqueeze(-1) & lit_sat  # [B, M, 3]
    break_cnt = torch.zeros((B, N), device=assign.device, dtype=torch.float32)
    break_cnt.scatter_add_(1, flat_idx, is_critical.to(torch.float32).reshape(B, M * 3))

    return n_unsat, make_cnt, break_cnt, unsat_deg


# ────────────────────────────────────────────────────────── 2. 严格 Dale 律 E/I 循环微脑（零离散时钟）
class DaleRLVRSATBrain(nn.Module):
    """共享单变量 E/I 脉冲发放率微环路 + 全局平均场侧抑制（严格戴尔定律：24 E / 8 I，dale_violations = 0）。

    结构正交性：
    - 输入层 W_in >= 0（纯兴奋性感觉传入，接收 6 维非负验证器报错与连续回溯/受挫迹）
    - 循环层 W_rec（前 24 列 E >= 0，后 8 列 I <= 0）+ 全局语境耦合 W_glob（同符号约束）
    - 输出层 w_out_E >= 0, w_out_I >= 0：logit_i = w_out_E · h_E - w_out_I · h_I
    - 零样本尺寸泛化：同一组权重可直接无缝部署到任意变量数 N=20 / 30 / 50！
    """

    def __init__(self, n_in: int = 7, n_e: int = 24, n_i: int = 8):
        super().__init__()
        self.n_in = n_in
        self.n_e = n_e
        self.n_i = n_i
        self.n_h = n_e + n_i

        # 使用可学习底层实参 + 前向严格 softplus 投影保证 100% Dale-safe（0 违规）
        self.raw_w_in = nn.Parameter(torch.randn(n_in, self.n_h) * 0.4 - 0.3)
        self.raw_w_rec = nn.Parameter(torch.randn(self.n_h, self.n_h) * 0.2 - 1.5)
        self.raw_w_glob = nn.Parameter(torch.randn(self.n_h, self.n_h) * 0.2 - 2.0)
        self.bias = nn.Parameter(torch.zeros(self.n_h))
        self.raw_w_out = nn.Parameter(torch.randn(self.n_h) * 0.4 - 0.2)
        self.raw_gain = nn.Parameter(torch.tensor(1.0))

        # 生物时间常数：抑制性中间神经元更快（alpha_I > alpha_E）
        alpha = torch.cat([torch.full((n_e,), 0.45), torch.full((n_i,), 0.80)])
        self.register_buffer("alpha", alpha)
        dale_sign = torch.cat([torch.ones(n_e), -torch.ones(n_i)])
        self.register_buffer("dale_sign", dale_sign)

    def dale_weights(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w_in = F.softplus(self.raw_w_in)
        w_rec = F.softplus(self.raw_w_rec) * self.dale_sign.unsqueeze(1)   # [H, H]: row j has sign of presynaptic j
        w_glob = F.softplus(self.raw_w_glob) * self.dale_sign.unsqueeze(1)
        w_out = F.softplus(self.raw_w_out) * self.dale_sign                # [H]: E >= 0, I <= 0
        return w_in, w_rec, w_glob, w_out

    def count_dale_violations(self) -> int:
        w_in, w_rec, w_glob, w_out = self.dale_weights()
        v = 0
        v += int((w_in < 0).sum().item())
        v += int((w_rec[: self.n_e] < 0).sum().item()) + int((w_rec[self.n_e :] > 0).sum().item())
        v += int((w_glob[: self.n_e] < 0).sum().item()) + int((w_glob[self.n_e :] > 0).sum().item())
        v += int((w_out[: self.n_e] < 0).sum().item()) + int((w_out[self.n_e :] > 0).sum().item())
        return v

    def step(
        self,
        x: torch.Tensor,          # [B, N, 6] >= 0
        h: torch.Tensor,          # [B, N, H] >= 0
        ablate_recurrent: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        w_in, w_rec, w_glob, w_out = self.dale_weights()
        cur = torch.matmul(x, w_in) + self.bias
        if not ablate_recurrent:
            h_mean = h.mean(dim=1, keepdim=True)  # [B, 1, H] 全局侧抑制与冲突场
            cur = cur + torch.matmul(h, w_rec) + torch.matmul(h_mean, w_glob)
        r = F.relu(cur)
        r_sat = r / (1.0 + r)  # 生物 Naka-Rushton 发放率饱和 [0, 1)，杜绝循环爆炸
        h_new = (1.0 - self.alpha) * h + self.alpha * r_sat
        gain = F.softplus(self.raw_gain) + 0.5
        logits = torch.clamp(gain * torch.matmul(h_new, w_out), -15.0, 15.0)  # [B, N]
        return logits, h_new


# ────────────────────────────────────────────────────────── 3. 纯 RLVR（GRPO） rollout 与训练循环
def rollout_brain(
    brain: DaleRLVRSATBrain,
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
    deterministic: bool = False,
    focus_broken_clauses: bool = True,
    ablate_recurrent: bool = False,
    ablate_tabu: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    """在确定性 3-SAT 验证器中运行 Dale-safe 循环大脑（与 WalkSAT/ProbSAT 同等报错聚焦或无掩码自由选择）。"""
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.rand((B, N), generator=gen, device=device) < 0.5
    h = torch.zeros((B, N, brain.n_h), device=device)
    recency = torch.zeros((B, N), device=device)       # 连续指数衰减禁忌迹（防止死胡同往复）
    stagnation = torch.zeros((B,), device=device)      # 连续指数衰减受挫迹（类似章鱼胺不确定性）

    n_unsat, make_cnt, break_cnt, _ = verifier_step_features(assign, vars_idx, signs)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    solve_step = torch.where(solved, torch.zeros_like(n_unsat), torch.full_like(n_unsat, max_steps))

    step_logps = []
    step_ents = []
    step_rews = []
    step_actives = []
    step_cnt = torch.zeros((B,), device=device)
    backtrack_flips = torch.zeros((B,), device=device)  # 主动接受临时变差（break > make）以跳出死胡同的次数

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and (t % 16 == 1):
            h = h.detach()

        # 构造 7 维非负验证器报错与连续回溯特征（零求解器提示、零动作掩码）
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

        x = torch.stack([f_in_err, f_make, f_break, f_net_pos, f_rec, f_glob, f_stag], dim=-1)  # [B, N, 7]
        logits, h_next = brain.step(x, h, ablate_recurrent=ablate_recurrent)

        # 与 WalkSAT / ProbSAT 公平对齐：仅在验证器报错涉及的变量上聚焦（无求解器启发式）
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

        # 统计主动回溯动作（选择了 break > make 的翻转以跳出局部极小）
        chosen_make = make_cnt.gather(1, action.unsqueeze(1)).squeeze(1)
        chosen_break = break_cnt.gather(1, action.unsqueeze(1)).squeeze(1)
        backtrack_flips = backtrack_flips + ((chosen_break > chosen_make) & active).to(torch.float32)

        # 仅在未解出的实例上执行翻转与状态更新
        prev_unsat = n_unsat
        flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
        assign = assign ^ flip_mask
        h = torch.where(active.unsqueeze(-1).unsqueeze(-1), h_next, h)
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
            # 纯验证器即时步奖励：每消除 1 条违约子句 +0.15，完全通过验证器 +3.0，每步时间代价 -0.01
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


# ────────────────────────────────────────────────────────── 4. 经典外部对照基线（在同一锁定公式上评测）
@torch.no_grad()
def eval_classical_baselines(
    vars_idx: torch.Tensor,
    signs: torch.Tensor,
    max_steps: int,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    B, M, _ = vars_idx.shape
    N = int(vars_idx.max().item()) + 1
    device = vars_idx.device
    results: Dict[str, Dict[str, float]] = {}

    for name in ("RandomFlip", "GreedyHillClimb", "WalkSAT_p040", "ProbSAT_cb23"):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        assign = torch.rand((B, N), generator=gen, device=device) < 0.5
        n_unsat, make_cnt, break_cnt, unsat_deg = verifier_step_features(assign, vars_idx, signs)
        solved = (n_unsat == 0)
        solve_step = torch.where(solved, torch.zeros_like(n_unsat), torch.full_like(n_unsat, max_steps))

        for t in range(1, max_steps + 1):
            active = ~solved
            if not bool(active.any().item()):
                break

            if name == "RandomFlip":
                action = torch.randint(0, N, (B,), generator=gen, device=device)
            elif name == "GreedyHillClimb":
                # 确定性最速下降：选 (make - break) 最大的变量（遇死胡同无法逃逸）
                gain = make_cnt - break_cnt
                # 若无严格正增益，仍只能选最大增益并在局部极小震荡
                action = gain.argmax(dim=-1)
            elif name == "WalkSAT_p040":
                # 经典 WalkSAT：仅在违约子句涉及的变量中选择；0.40 概率随机漫步，0.60 概率选最小 break
                in_unsat = unsat_deg > 0
                rand_u = torch.rand((B, N), generator=gen, device=device)
                # 随机漫步候选（仅限违约变量）
                rand_scores = torch.where(in_unsat, rand_u, torch.full_like(rand_u, -1.0))
                act_rand = rand_scores.argmax(dim=-1)
                # 贪心候选（最小 break，打破平局用微小随机）
                greedy_scores = torch.where(in_unsat, -break_cnt + 1e-3 * rand_u, torch.full_like(break_cnt, -1e6))
                act_greedy = greedy_scores.argmax(dim=-1)
                # 若存在 break==0 的免费修复，优先走免费修复
                has_free = (in_unsat & (break_cnt == 0)).any(dim=-1)
                use_rand = (torch.rand((B,), generator=gen, device=device) < 0.40) & (~has_free)
                action = torch.where(use_rand, act_rand, act_greedy)
            else:
                # ProbSAT (Balint & Schöning, 2012): P(flip i) ∝ (1 + break_i)^(-cb), cb=2.3, 仅限违约变量
                in_unsat = unsat_deg > 0
                w = torch.where(in_unsat, torch.pow(1.0 + break_cnt, -2.3), torch.zeros_like(break_cnt))
                w_sum = w.sum(dim=-1, keepdim=True)
                probs = torch.where(w_sum > 0, w / w_sum.clamp(min=1e-9), torch.full_like(w, 1.0 / N))
                action = torch.multinomial(probs, num_samples=1).squeeze(-1)

            flip_mask = F.one_hot(action, num_classes=N).bool() & active.unsqueeze(1)
            assign = assign ^ flip_mask
            n_unsat, make_cnt, break_cnt, unsat_deg = verifier_step_features(assign, vars_idx, signs)
            newly_solved = active & (n_unsat == 0)
            solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
            solved = solved | newly_solved

        results[name] = {
            "solve_rate": round(float(solved.to(torch.float32).mean().item()), 4),
            "mean_steps_solved": round(float(solve_step[solved].to(torch.float32).mean().item()), 2) if solved.any() else float(max_steps),
            "mean_final_unsat": round(float(n_unsat.to(torch.float32).mean().item()), 3),
        }
    return results


def train_rlvr_grpo(
    device: torch.device,
    n_iters: int = 180,
    n_formulas: int = 64,
    group_size: int = 8,
    n_vars: int = 20,
    n_clauses: int = 85,
    max_steps: int = 120,
    lr: float = 0.015,
) -> Tuple[DaleRLVRSATBrain, Dict[str, Any]]:
    """纯验证器奖励逐拍折扣 GRPO-RLVR 训练（百万步级 GPU 并行试错，零监督标签）。"""
    torch.manual_seed(42)
    brain = DaleRLVRSATBrain(n_in=7, n_e=24, n_i=8).to(device)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    # 独立验证集（仅用于选最优检查点，与盲测 90001/90002/90003 严格隔离）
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

        out = rollout_brain(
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

        # 计算逐拍折扣回报 G_t（融合即时违约消解与最终 QED 通过奖励）并在同题 8 条轨迹内标准化
        T_run = len(out["step_rews"])
        rews = torch.stack(out["step_rews"], dim=0)       # [T, B]
        lps = torch.stack(out["step_logps"], dim=0)       # [T, B]
        ents = torch.stack(out["step_ents"], dim=0)       # [T, B]
        acts = torch.stack(out["step_actives"], dim=0)    # [T, B]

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
                vo = rollout_brain(brain, val_v, val_s, max_steps=160, seed=80777, focus_broken_clauses=True)
                vsr = float(vo["solved"].to(torch.float32).mean().item())
            if vsr > best_val_sr:
                best_val_sr = vsr
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

        solved_f = out["solved"].to(torch.float32)
        if it in (1, 10, 25, 50, 80, 120, 150, n_iters):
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
                f"  [RLVR iter {it:3d}/{n_iters}] solve={sr:.4f} | steps={ms:5.1f} | "
                f"backtracks={bt:4.1f} | cum_verifier_steps={total_verifier_steps:,} ({rec['elapsed_s']}s)",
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
    print(f"[RLVR-SAT v0.5] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    # 保存 Gen0 未训练基线脑（用于因果对比）
    torch.manual_seed(42)
    gen0_brain = DaleRLVRSATBrain(n_in=7, n_e=24, n_i=8).to(device)

    # 纯验证器奖励 GRPO 训练（仅在 n=20, m=85 上练）
    brain, train_info = train_rlvr_grpo(device=device)
    assert brain.count_dale_violations() == 0, "Dale's Law violated!"

    # 锁定盲测集（种子 90001 / 90002 / 90003，与训练集严格隔离，零调参！）
    suites = [
        ("Unseen_N20_M85", 256, 20, 85, 200, 90001),
        ("OOD_ZeroShot_N30_M128", 256, 30, 128, 350, 90002),
        ("OOD_ZeroShot_N50_M213", 128, 50, 213, 600, 90003),
    ]
    eval_results: Dict[str, Any] = {}
    for name, B, N, M, T, seed in suites:
        v_idx, sgn = generate_hard_planted_3sat(B, N, M, device, seed=seed)
        baselines = eval_classical_baselines(v_idx, sgn, max_steps=T, seed=seed + 777)

        conds = [
            ("RLVR_DaleBrain_Intact", brain, False, False),
            ("Ablation_NoRecurrent", brain, True, False),
            ("Ablation_NoTabuTrace", brain, False, True),
            ("Negative_Gen0_Untrained", gen0_brain, False, False),
        ]
        brain_res = {}
        for cname, model, ab_rec, ab_tabu in conds:
            with torch.no_grad():
                out = rollout_brain(
                    model,
                    v_idx,
                    sgn,
                    max_steps=T,
                    seed=seed + 777,
                    deterministic=False,
                    ablate_recurrent=ab_rec,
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
        b_int = brain_res["RLVR_DaleBrain_Intact"]
        print(
            f"\n[{name} α={M/N:.2f}, B={B}, T={T}]\n"
            f"  RLVR_DaleBrain_Intact : solve={b_int['solve_rate']:.4f} (steps={b_int['mean_steps_solved']}, backtracks={b_int['mean_backtracks']})\n"
            f"  Ablation_NoRecurrent  : solve={brain_res['Ablation_NoRecurrent']['solve_rate']:.4f}\n"
            f"  Ablation_NoTabuTrace  : solve={brain_res['Ablation_NoTabuTrace']['solve_rate']:.4f}\n"
            f"  Negative_Gen0_Untrain : solve={brain_res['Negative_Gen0_Untrained']['solve_rate']:.4f}\n"
            f"  Baseline_Greedy       : solve={baselines['GreedyHillClimb']['solve_rate']:.4f}\n"
            f"  Baseline_WalkSAT_040  : solve={baselines['WalkSAT_p040']['solve_rate']:.4f} (steps={baselines['WalkSAT_p040']['mean_steps_solved']})\n"
            f"  Baseline_ProbSAT_23   : solve={baselines['ProbSAT_cb23']['solve_rate']:.4f} (steps={baselines['ProbSAT_cb23']['mean_steps_solved']})",
            flush=True,
        )

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_path = os.path.join(root_dir, "results", "v05_rlvr_sat.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "version": "evo_mind_v0.5_rlvr_sat",
        "device": str(device),
        "architecture": {"n_in": 7, "n_e": 24, "n_i": 8, "dale_violations": brain.count_dale_violations()},
        "training": train_info,
        "evaluation": eval_results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
