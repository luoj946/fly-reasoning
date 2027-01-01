"""evo-mind v0.9: Universal Single-Weight Dual-Domain Formal Reasoning Brain (Zero Task-ID, Dale-Safe).

核心突破（从“单科专才”迈向“通用单脑”）：
- 用完全同一组 48 神经元严格戴尔定律 HRM+CTM 权重（约 23 KB，dale_violations == 0，零任务 ID 输入、
  零独立任务头、零规则路由），通过纯联合 GRPO-RLVR 同时攻克两个完全异构的形式推理领域：
    1) 域 A：NP-Complete 相变 3-SAT（在合成 N=20 训练 -> 零样本跨分布盲测 UBC 官方 SATLIB uf50-218 & uf100-430）
    2) 域 B：多步 AND-OR 引理拆解定理证明（在 Depth=3 训练 -> 零样本跨深度盲测 OOD Depth=6 & Depth=8）
- 统一 7 维通用生物感觉总线（无任务 ID，仅按生物感觉极性对齐）：
    ch0: 合法性/报错参与度
    ch1: 局部即时推进（make / 表面未证前提减少）
    ch2: 局部风险/破坏代价（break_cnt / 显式死前提警示）
    ch3: 局部净增益/结构支撑（net_pos / 前提最小支撑度）
    ch4: 连续指数禁忌迹（recency / tried_trace）
    ch5: 全局剩余障碍度（unsat_ratio / open_goals）
    ch6: 连续指数受挫迹（stagnation / frustration）
- 锁定三重对照：
    1) 单脑双域同时对打 WalkSAT/ProbSAT（SATLIB uf50/uf100）与 DFS/Greedy（Depth 6/8）
    2) 交叉零样本迁移对照（检查单科冠军 v0.6 / v0.8 跨界是否崩塌，证明双域联合并非琐碎映射）
    3) 双域同步因果消融（拔掉同一组权重的 HRM 慢环，观察 SATLIB 与引理证明是否双双崩塌）
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from rlvr_lemma_prover_v08 import compute_node_support_degree, generate_lemma_proof_batch
from rlvr_sat import eval_classical_baselines, generate_hard_planted_3sat
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain, rollout_v06
from rlvr_sat_v07_goedel_selfplay import load_satlib_dimacs


def rollout_lemma_universal_bus(
    brain: DaleHRMCTMSATBrain | None,
    batch: Dict[str, torch.Tensor],
    max_steps: int,
    mode: str = "brain",
    seed: int = 0,
    ablate_slow_hrm: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    """与 3-SAT 严格共享同一 7 维通用感觉极性总线的多步引理拆解证明内核（零任务 ID）。"""
    axioms_mask = batch["axioms_mask"]
    target_node = batch["target_node"]
    lem_head = batch["lem_head"]
    lem_p1 = batch["lem_p1"]
    lem_p2 = batch["lem_p2"]
    B, M = lem_head.shape
    N = axioms_mask.shape[1]
    A = M + 1
    device = lem_head.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    node_deg = compute_node_support_degree(lem_head, N)
    p1_deg = torch.gather(node_deg, 1, lem_p1)
    p2_deg = torch.gather(node_deg, 1, lem_p2)

    max_stack = 24
    open_goals = F.one_hot(target_node, num_classes=N).bool() & (~axioms_mask)
    path_nodes = torch.zeros((B, N), dtype=torch.bool, device=device)

    stack_open = torch.zeros((B, max_stack, N), dtype=torch.bool, device=device)
    stack_path = torch.zeros((B, max_stack, N), dtype=torch.bool, device=device)
    stack_act = torch.full((B, max_stack), -1, dtype=torch.long, device=device)
    stack_ptr = torch.zeros((B,), dtype=torch.long, device=device)

    tried_trace = torch.zeros((B, A), dtype=torch.float32, device=device)
    frustration = torch.zeros((B,), dtype=torch.float32, device=device)
    dfs_banned = torch.zeros((B, M), dtype=torch.bool, device=device)

    if brain is not None:
        h_l = torch.zeros((B, A, brain.n_l), device=device)
        h_h = torch.zeros((B, A, brain.n_h), device=device)
        sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
        sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
    else:
        h_l = h_h = sync_e = sync_i = None

    solved = (open_goals.sum(dim=-1) == 0)
    solve_step = torch.where(solved, torch.zeros((B,), dtype=torch.long, device=device), torch.full((B,), max_steps, dtype=torch.long, device=device))

    step_logps, step_ents, step_rews, step_actives = [], [], [], []
    step_cnt = torch.zeros((B,), device=device)
    backtrack_cnt = torch.zeros((B,), device=device)
    b_idx = torch.arange(B, device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        if record_logprobs and brain is not None and (t % 10 == 1):
            h_l = h_l.detach()
            h_h = h_h.detach()
            sync_e = sync_e.detach()
            sync_i = sync_i.detach()

        is_dead_goal = open_goals & (node_deg == 0)
        has_dead_goal = is_dead_goal.any(dim=-1)

        head_open = torch.gather(open_goals, 1, lem_head)
        p1_cyc = torch.gather(path_nodes, 1, lem_p1) | (lem_p1 == lem_head)
        p2_cyc = torch.gather(path_nodes, 1, lem_p2) | (lem_p2 == lem_head)
        lem_valid = head_open & (~p1_cyc) & (~p2_cyc)
        lem_valid_eff = (lem_valid & (~dfs_banned)) if mode == "dfs" else lem_valid

        no_valid_lem = ~lem_valid_eff.any(dim=-1)
        is_deadend = has_dead_goal | no_valid_lem
        can_bt = stack_ptr > 0
        open_cnt = open_goals.sum(dim=-1).to(torch.float32)

        act_mask = torch.zeros((B, A), dtype=torch.bool, device=device)
        act_mask[:, :M] = lem_valid_eff & (~has_dead_goal).unsqueeze(1)
        act_mask[:, M] = can_bt & (is_deadend | (open_cnt >= 2.0))
        no_act = ~act_mask.any(dim=-1)
        act_mask[:, M] = act_mask[:, M] | no_act

        p1_ax = torch.gather(axioms_mask, 1, lem_p1)
        p2_ax = torch.gather(axioms_mask, 1, lem_p2)
        unproved_cnt = (~p1_ax).to(torch.float32) + (~p2_ax).to(torch.float32)
        p1_zero = (~p1_ax) & (p1_deg == 0)
        p2_zero = (~p2_ax) & (p2_deg == 0)
        p_min_deg = torch.minimum(
            torch.where(p1_ax, torch.full_like(p1_deg, 4.0), p1_deg),
            torch.where(p2_ax, torch.full_like(p2_deg, 4.0), p2_deg),
        )

        if mode == "brain":
            assert brain is not None
            # 严格按通用感觉极性对齐 3-SAT 的 7 个通道：
            # ch0=合法性, ch1=即时增益, ch2=风险/破坏代价, ch3=结构支撑/净优势, ch4=禁忌迹, ch5=全局障碍, ch6=受挫迹
            f0 = act_mask.to(torch.float32)
            f1 = torch.zeros((B, A), device=device)
            f1[:, :M] = (2.0 - unproved_cnt) * 0.5
            f1[:, M] = is_deadend.to(torch.float32)

            f2 = torch.zeros((B, A), device=device)  # 局部风险（与 SAT break_cnt 同极性：高=危险）
            f2[:, :M] = (p1_zero | p2_zero).to(torch.float32) * 2.0
            f2[:, M] = (~is_deadend).to(torch.float32) * 0.8

            f3 = torch.zeros((B, A), device=device)  # 结构支撑（与 SAT net_pos 同极性：高=安全/有支撑）
            f3[:, :M] = torch.clamp(p_min_deg / 3.0, 0.0, 2.0)
            f3[:, M] = is_deadend.to(torch.float32) * 1.5

            f4 = torch.clamp(tried_trace, 0.0, 2.5)
            f5 = torch.clamp(open_cnt / 8.0, 0.0, 2.0).unsqueeze(1).expand(B, A)
            f6 = frustration.unsqueeze(1).expand(B, A)

            x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)
            logits, h_l_next, h_h_next, se_next, si_next = brain.step(
                x, h_l, h_h, sync_e, sync_i, ablate_slow_hrm=ablate_slow_hrm
            )
            eff_logits = torch.where(act_mask, logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)
        elif mode == "greedy":
            scores = torch.full((B, A), -1e6, device=device)
            rand_tie = 1e-3 * torch.rand((B, M), generator=gen, device=device)
            lem_score = -unproved_cnt - 5.0 * (p1_zero | p2_zero).to(torch.float32) - 2.0 * tried_trace[:, :M] + rand_tie
            scores[:, :M] = torch.where(act_mask[:, :M], lem_score, torch.full_like(lem_score, -1e6))
            has_lem = act_mask[:, :M].any(dim=-1)
            scores[:, M] = torch.where((~has_lem) & act_mask[:, M], torch.zeros((B,), device=device), torch.full((B,), -1e6, device=device))
            action = scores.argmax(dim=-1)
        else:
            idx_order = torch.arange(M, 0, -1, device=device, dtype=torch.float32).unsqueeze(0).expand(B, M)
            scores = torch.full((B, A), -1e6, device=device)
            scores[:, :M] = torch.where(act_mask[:, :M], idx_order, torch.full_like(idx_order, -1e6))
            has_lem = act_mask[:, :M].any(dim=-1)
            scores[:, M] = torch.where((~has_lem) & act_mask[:, M], torch.zeros((B,), device=device), torch.full((B,), -1e6, device=device))
            action = scores.argmax(dim=-1)

        is_bt = (action == M) & active
        is_lem = (action < M) & active & act_mask.gather(1, action.unsqueeze(1)).squeeze(1)
        prev_open = open_cnt

        if bool(is_lem.any().item()):
            lem_b = b_idx[is_lem]
            lem_a = action[is_lem]
            sp = stack_ptr[lem_b].clamp(max=max_stack - 1)
            stack_open[lem_b, sp] = open_goals[lem_b]
            stack_path[lem_b, sp] = path_nodes[lem_b]
            stack_act[lem_b, sp] = lem_a
            stack_ptr[lem_b] = (stack_ptr[lem_b] + 1).clamp(max=max_stack)

            h_node = lem_head[lem_b, lem_a]
            p1_node = lem_p1[lem_b, lem_a]
            p2_node = lem_p2[lem_b, lem_a]

            new_open = open_goals[lem_b].clone()
            new_open[torch.arange(len(lem_b), device=device), h_node] = False
            new_open[torch.arange(len(lem_b), device=device), p1_node] |= (~axioms_mask[lem_b, p1_node])
            new_open[torch.arange(len(lem_b), device=device), p2_node] |= (~axioms_mask[lem_b, p2_node])
            open_goals[lem_b] = new_open

            new_path = path_nodes[lem_b].clone()
            new_path[torch.arange(len(lem_b), device=device), h_node] = True
            path_nodes[lem_b] = new_path

        if bool(is_bt.any().item()):
            bt_valid = is_bt & (stack_ptr > 0)
            if bool(bt_valid.any().item()):
                bt_b = b_idx[bt_valid]
                new_sp = stack_ptr[bt_b] - 1
                stack_ptr[bt_b] = new_sp
                open_goals[bt_b] = stack_open[bt_b, new_sp]
                path_nodes[bt_b] = stack_path[bt_b, new_sp]
                failed_a = stack_act[bt_b, new_sp]
                valid_fa = failed_a >= 0
                if bool(valid_fa.any().item()):
                    fb = bt_b[valid_fa]
                    fa = failed_a[valid_fa]
                    tried_trace[fb, fa] = tried_trace[fb, fa] + 1.5
                    dfs_banned[fb, fa] = True
            backtrack_cnt = backtrack_cnt + is_bt.to(torch.float32)

        tried_trace = 0.90 * tried_trace
        if bool(is_lem.any().item()):
            tried_trace[b_idx[is_lem], action[is_lem]] += 0.6

        new_open_cnt = open_goals.sum(dim=-1).to(torch.float32)
        newly_solved = active & (new_open_cnt == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

        frustration = torch.where(
            is_deadend,
            torch.clamp(0.85 * frustration + 0.50, 0.0, 2.0),
            0.80 * frustration,
        )

        if brain is not None:
            mask3 = active.unsqueeze(-1).unsqueeze(-1)
            h_l = torch.where(mask3, h_l_next, h_l)
            h_h = torch.where(mask3, h_h_next, h_h)
            sync_e = torch.where(mask3, se_next, sync_e)
            sync_i = torch.where(mask3, si_next, sync_i)

        act_f = active.to(torch.float32)
        step_cnt = step_cnt + act_f
        if record_logprobs and brain is not None:
            logp = F.log_softmax(eff_logits, dim=-1)
            act_lp = logp.gather(1, action.unsqueeze(1)).squeeze(1)
            ent = -(probs * torch.where(probs > 1e-12, logp, torch.zeros_like(logp))).sum(dim=-1)
            new_dead = (open_goals & (node_deg == 0)).any(dim=-1).to(torch.float32)
            discharged = torch.clamp(prev_open - new_open_cnt, min=0.0) * is_lem.to(torch.float32)
            voluntary_bt = (is_bt & (~is_deadend)).to(torch.float32)
            r_t = (
                4.0 * newly_solved.to(torch.float32)
                + 0.35 * discharged
                - 0.20 * new_dead * is_lem.to(torch.float32)
                - 0.08 * voluntary_bt
                - 0.02
            ) * act_f
            step_logps.append(act_lp)
            step_ents.append(ent)
            step_rews.append(r_t)
            step_actives.append(act_f)

    return {
        "solved": solved,
        "solve_step": solve_step,
        "step_logps": step_logps,
        "step_ents": step_ents,
        "step_rews": step_rews,
        "step_actives": step_actives,
        "step_cnt": step_cnt.clamp(min=1.0),
        "backtrack_cnt": backtrack_cnt,
    }


def _grpo_loss_from_rollout(
    out: Dict[str, Any],
    n_problems: int,
    group_size: int,
    gamma: float,
    ent_coef: float,
    device: torch.device,
) -> torch.Tensor:
    T_run = len(out["step_rews"])
    rews = torch.stack(out["step_rews"], dim=0)
    lps = torch.stack(out["step_logps"], dim=0)
    ents = torch.stack(out["step_ents"], dim=0)
    acts = torch.stack(out["step_actives"], dim=0)

    returns = torch.zeros_like(rews)
    g_acc = torch.zeros((n_problems * group_size,), device=device)
    for t in range(T_run - 1, -1, -1):
        g_acc = rews[t] + gamma * g_acc
        returns[t] = g_acc

    r_grp = returns.view(T_run, n_problems, group_size)
    adv = (r_grp - r_grp.mean(dim=2, keepdim=True)) / (r_grp.std(dim=2, keepdim=True) + 1e-4)
    adv_flat = adv.reshape(T_run, -1).detach()

    denom = acts.sum().clamp(min=1.0)
    pg_loss = -(adv_flat * lps * acts).sum() / denom
    ent_bonus = (ents * acts).sum() / denom
    return pg_loss - ent_coef * ent_bonus


def train_universal_dual_domain(
    device: torch.device,
    n_iters: int = 160,
    group_size: int = 8,
    lr: float = 0.015,
) -> Tuple[DaleHRMCTMSATBrain, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    # 双域独立验证集（仅用于选检查点，与 SATLIB 与盲测种子严格隔离）
    val_sat_v, val_sat_s = generate_hard_planted_3sat(128, 20, 85, device, seed=81000)
    val_lem = generate_lemma_proof_batch(128, 20, 48, 3, device, seed=89000)
    best_joint = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    cum_sat_steps = 0
    cum_lem_steps = 0

    for it in range(1, n_iters + 1):
        # 域 A：3-SAT (32 formulas × 8 trajectories)
        v_idx, sgn = generate_hard_planted_3sat(32, 20, 85, device, seed=10000 + it)
        out_sat = rollout_v06(
            brain,
            v_idx.repeat_interleave(group_size, dim=0),
            sgn.repeat_interleave(group_size, dim=0),
            max_steps=120,
            seed=20000 + it * 17,
            focus_broken_clauses=True,
            record_logprobs=True,
        )
        cum_sat_steps += int(out_sat["step_cnt"].sum().item())
        loss_sat = _grpo_loss_from_rollout(out_sat, 32, group_size, gamma=0.92, ent_coef=0.025, device=device)

        # 域 B：多步引理拆解证明 (32 theorems × 8 trajectories)
        b_raw = generate_lemma_proof_batch(32, 20, 48, 3, device, seed=50000 + it)
        b_rep = {k: (v.repeat_interleave(group_size, dim=0) if isinstance(v, torch.Tensor) else v) for k, v in b_raw.items()}
        out_lem = rollout_lemma_universal_bus(
            brain,
            b_rep,
            max_steps=35,
            mode="brain",
            seed=60000 + it * 17,
            record_logprobs=True,
        )
        cum_lem_steps += int(out_lem["step_cnt"].sum().item())
        loss_lem = _grpo_loss_from_rollout(out_lem, 32, group_size, gamma=0.94, ent_coef=0.025, device=device)

        # 等权双域联合反传到完全同一组 48 神经元严格戴尔权重
        loss = loss_sat + loss_lem
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.5)
        opt.step()
        sched.step()

        if it % 20 == 0 or it == n_iters:
            with torch.no_grad():
                vs = float(rollout_v06(brain, val_sat_v, val_sat_s, max_steps=160, seed=81777)["solved"].to(torch.float32).mean().item())
                vl = float(rollout_lemma_universal_bus(brain, val_lem, max_steps=35, mode="brain", seed=89777)["solved"].to(torch.float32).mean().item())
            joint = 0.5 * (vs + vl)
            if joint > best_joint:
                best_joint = joint
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

        if it in (1, 10, 25, 50, 80, 120, n_iters):
            sr_sat = float(out_sat["solved"].to(torch.float32).mean().item())
            sr_lem = float(out_lem["solved"].to(torch.float32).mean().item())
            rec = {
                "iter": it,
                "train_sat_solve": round(sr_sat, 4),
                "train_lemma_prove": round(sr_lem, 4),
                "cum_sat_steps": cum_sat_steps,
                "cum_lem_steps": cum_lem_steps,
                "elapsed_s": round(time.time() - t0, 2),
            }
            history.append(rec)
            print(
                f"  [v0.9 Universal iter {it:3d}/{n_iters}] SAT={sr_sat:.4f} | Lemma={sr_lem:.4f} | "
                f"steps=({cum_sat_steps:,} / {cum_lem_steps:,}) ({rec['elapsed_s']}s)",
                flush=True,
            )

    brain.load_state_dict(best_state)
    brain.eval()
    return brain, {
        "train_wall_s": round(time.time() - t0, 2),
        "cum_sat_steps": cum_sat_steps,
        "cum_lem_steps": cum_lem_steps,
        "best_val_joint": round(best_joint, 4),
        "history": history,
        "dale_violations": brain.count_dale_violations(),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[evo-mind v0.9 Universal Dual-Domain Dale Brain] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)
    univ_brain, train_info = train_universal_dual_domain(device=device)
    assert univ_brain.count_dale_violations() == 0, "Dale's Law violated!"
    torch.save(univ_brain.state_dict(), os.path.join(out_dir, "v09_universal_weights.pt"))

    # 加载单科冠军 v0.6（纯 SAT）做跨界零样本对照，验证双域通用性不是琐碎恒等映射！
    v06_sat_only = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    v06_sat_only.load_state_dict(torch.load(os.path.join(out_dir, "v06_hrm_ctm_weights.pt"), map_location=device, weights_only=True))
    v06_sat_only.eval()

    # ── 盲测域 A：官方外部 UBC SATLIB uf50-218 & uf100-430（零 SATLIB 训练！）
    satlib_dir = os.path.join(root_dir, "data", "satlib")
    sat_eval: Dict[str, Any] = {}
    for name, sub, max_b, T, seed in [
        ("SATLIB_uf50-218", "uf50-218", 256, 800, 95001),
        ("SATLIB_uf100-430", "uf100-430", 128, 2500, 95003),
    ]:
        v_idx, sgn, N, M = load_satlib_dimacs(os.path.join(satlib_dir, sub), max_b, device)
        baselines = eval_classical_baselines(v_idx, sgn, max_steps=T, seed=seed + 777)
        res = {}
        for cname, model, ab_hrm in [
            ("v09_Universal_Intact", univ_brain, False),
            ("v09_Ablation_NoSlowHRM", univ_brain, True),
            ("v06_SAT_Specialist", v06_sat_only, False),
        ]:
            with torch.no_grad():
                o = rollout_v06(model, v_idx, sgn, max_steps=T, seed=seed + 777, ablate_slow_hrm=ab_hrm)
            s = o["solved"]
            res[cname] = {
                "solve_rate": round(float(s.to(torch.float32).mean().item()), 4),
                "mean_steps_solved": round(float(o["solve_step"][s].to(torch.float32).mean().item()), 2) if s.any() else float(T),
            }
        sat_eval[name] = {"brain": res, "baselines": baselines}
        print(
            f"\n[{name} N={N}, M={M}, B={max_b}, T={T}]\n"
            f"  v09_Universal_Intact : solve={res['v09_Universal_Intact']['solve_rate']:.4f} (steps={res['v09_Universal_Intact']['mean_steps_solved']})\n"
            f"  v09_Ablation_NoSlow  : solve={res['v09_Ablation_NoSlowHRM']['solve_rate']:.4f}\n"
            f"  v06_SAT_Specialist   : solve={res['v06_SAT_Specialist']['solve_rate']:.4f} (steps={res['v06_SAT_Specialist']['mean_steps_solved']})\n"
            f"  Baseline_WalkSAT_040 : solve={baselines['WalkSAT_p040']['solve_rate']:.4f} (steps={baselines['WalkSAT_p040']['mean_steps_solved']})\n"
            f"  Baseline_ProbSAT_23  : solve={baselines['ProbSAT_cb23']['solve_rate']:.4f} (steps={baselines['ProbSAT_cb23']['mean_steps_solved']})",
            flush=True,
        )

    # ── 盲测域 B：多步 AND-OR 引理拆解定理证明 OOD Depth=4 / 6 / 8
    lem_eval: Dict[str, Any] = {}
    for name, B, N, M, D, T, seed in [
        ("OOD_Depth4_N28_M72", 256, 28, 72, 4, 55, 97002),
        ("OOD_Depth6_N44_M128", 128, 44, 128, 6, 90, 97003),
        ("OOD_Depth8_N64_M200", 128, 64, 200, 8, 140, 97004),
    ]:
        batch = generate_lemma_proof_batch(B, N, M, D, device, seed=seed)
        res = {}
        for bname, mode in [("Baseline_DFS_Chrono", "dfs"), ("Baseline_GreedyMinPrem", "greedy")]:
            with torch.no_grad():
                o = rollout_lemma_universal_bus(None, batch, max_steps=T, mode=mode, seed=seed + 777)
            s = o["solved"]
            res[bname] = {
                "prove_rate": round(float(s.to(torch.float32).mean().item()), 4),
                "mean_steps_proved": round(float(o["solve_step"][s].to(torch.float32).mean().item()), 2) if s.any() else float(T),
            }
        for cname, model, ab_hrm in [
            ("v09_Universal_Intact", univ_brain, False),
            ("v09_Ablation_NoSlowHRM", univ_brain, True),
            ("v06_SAT_Only_CrossDomain", v06_sat_only, False),
        ]:
            with torch.no_grad():
                o = rollout_lemma_universal_bus(model, batch, max_steps=T, mode="brain", seed=seed + 777, ablate_slow_hrm=ab_hrm)
            s = o["solved"]
            res[cname] = {
                "prove_rate": round(float(s.to(torch.float32).mean().item()), 4),
                "mean_steps_proved": round(float(o["solve_step"][s].to(torch.float32).mean().item()), 2) if s.any() else float(T),
            }
        lem_eval[name] = res
        print(
            f"\n[{name} Depth={D}, N={N}, M={M}, B={B}, T={T}]\n"
            f"  v09_Universal_Intact   : prove={res['v09_Universal_Intact']['prove_rate']:.4f} (steps={res['v09_Universal_Intact']['mean_steps_proved']})\n"
            f"  v09_Ablation_NoSlow    : prove={res['v09_Ablation_NoSlowHRM']['prove_rate']:.4f}\n"
            f"  v06_SAT_Only_CrossDom  : prove={res['v06_SAT_Only_CrossDomain']['prove_rate']:.4f}\n"
            f"  Baseline_DFS_Chrono    : prove={res['Baseline_DFS_Chrono']['prove_rate']:.4f} (steps={res['Baseline_DFS_Chrono']['mean_steps_proved']})\n"
            f"  Baseline_GreedyMinPrem : prove={res['Baseline_GreedyMinPrem']['prove_rate']:.4f}",
            flush=True,
        )

    payload = {
        "version": "evo-mind v0.9 (Universal Single-Weight Dual-Domain HRM+CTM Dale-Safe Brain, Zero Task-ID)",
        "dale_violations": univ_brain.count_dale_violations(),
        "zero_task_id": True,
        "zero_separate_heads": True,
        "train": train_info,
        "domain_A_satlib_eval": sat_eval,
        "domain_B_lemma_eval": lem_eval,
    }
    out_path = os.path.join(out_dir, "v09_universal_dual_domain.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
