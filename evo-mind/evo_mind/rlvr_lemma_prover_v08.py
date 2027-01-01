"""evo-mind v0.8: Multi-Step AND-OR Lemma-Decomposition Theorem Prover via Pure GRPO-RLVR
on Strict Dale-Safe HRM+CTM Micro-Brain (48 Neurons/Action, dale_violations == 0).

他山之玉 #3（DeepSeek-Prover-V2 范式：多步引理拆解 + 欺骗性死胡同陷阱 + 栈回溯证明内核）：
1. 环境（100% GPU 向量化确定性证明内核，零求解器提示、零监督证明轨迹）：
   - 每道定理给定公理集合 A、目标定理 G_target，以及 M 条形式化引理 L_j: (p1 ∧ p2 -> head)。
   - 真实证明是一棵多层 AND-OR 证明树（需要连续 4–8 层引理拆解，每条引理把当前子目标拆成 1–2 个新子目标）。
   - 故意注入大量「欺骗性死胡同陷阱引理」：它们在局部看起来更短（例如 1 个前提已经是公理、另 1 个前提却通向
     2–3 步后的不可证死胡同或循环），专门诱捕贪心启发式与盲目深度优先搜索。
   - 当状态陷入死胡同（存在无可用非循环引理的开放子目标）时，证明内核返回编译器报错，大脑必须主动触发
     BACKTRACK（回溯栈顶状态）并抑制已失败分支，改走正确引理链，直到开放子目标数归零（QED）。
2. 大脑架构：
   - 直接复用 v0.6 的严格戴尔定律 HRM 快慢双环（24E/8I 快环 + 12E/4I 慢环）+ CTM 3 拍内部沉思与共发放同步
     （dale_violations == 0，零离散时钟），证明同一套生物微脑架构可跨任务从 3-SAT 迁移到多步引理拆解证明！
3. 锁定盲测与因果消融（仅在 Depth=4, N=24, M=64 训练，零调参泛化到 Depth=6/8 大图）：
   - 对照基线：RandomTactic / GreedyMinPremise / DFS_Chronological（经典深度优先回溯）
   - 因果消融：Ablation_NoSlowHRM / Ablation_NoCTM_1Tick / Ablation_NoTabuTrace / Negative_Gen0_Untrained
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain


@torch.no_grad()
def generate_lemma_proof_batch(
    batch_size: int,
    n_nodes: int,
    n_lemmas: int,
    proof_depth: int,
    device: torch.device,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """生成带欺骗性死胡同陷阱的多步 AND-OR 引理拆解定理批次（保证 100% 存在合法证明，解永不泄露）。

    节点布局（随后对全部节点 ID 做随机置换，彻底杜绝任何节点编号位置捷径！）：
      - 底层公理节点：n_axioms 个（初始已知为真）
      - 真实证明 DAG 节点：按 depth = 1..proof_depth 分层构造，每层节点由下层 2 个节点经真实引理推出
      - 死胡同陷阱子图：若干不可证死节点（0 条支撑引理）及 1–2 跳伪支撑陷阱节点
      - 目标定理 target_node：最高层的唯一目标节点
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # 在 CPU 上快速构造精确 DAG 结构（B <= 256 仅需 ~30ms），再一次性搬上 GPU
    axioms_mask = torch.zeros((batch_size, n_nodes), dtype=torch.bool)
    target_node = torch.zeros((batch_size,), dtype=torch.long)
    lem_head = torch.zeros((batch_size, n_lemmas), dtype=torch.long)
    lem_p1 = torch.zeros((batch_size, n_lemmas), dtype=torch.long)
    lem_p2 = torch.zeros((batch_size, n_lemmas), dtype=torch.long)

    n_axioms = max(4, n_nodes // 5)
    n_dead = max(4, n_nodes // 5)

    for b in range(batch_size):
        perm = torch.randperm(n_nodes, generator=gen).tolist()
        axioms = perm[:n_axioms]
        dead_leaves = perm[n_axioms : n_axioms + n_dead]
        rest = perm[n_axioms + n_dead :]

        # 把 rest 划成 proof_depth 层真实节点 + 若干陷阱中间节点
        n_real_pool = max(proof_depth, int(len(rest) * 0.6))
        real_pool = rest[:n_real_pool]
        trap_mid = rest[n_real_pool:]

        layers: List[List[int]] = [axioms]
        # 最后 1 个留给 target，前面均匀分给 proof_depth - 1 个中间层
        inner_nodes = real_pool[:-1]
        tgt = real_pool[-1]
        per_layer = max(1, len(inner_nodes) // max(1, proof_depth - 1))
        idx = 0
        for d in range(1, proof_depth):
            nxt = inner_nodes[idx : idx + per_layer] if d < proof_depth - 1 else inner_nodes[idx:]
            if not nxt:
                nxt = [inner_nodes[-1]]
            layers.append(nxt)
            idx += per_layer
        layers.append([tgt])

        rules: List[Tuple[int, int, int]] = []
        # 1) 构造真实可证引理链（每层节点至少有一条来自前层的双前提引理）
        provable_so_far = list(axioms)
        for d in range(1, len(layers)):
            prev_layer = layers[d - 1]
            for node in layers[d]:
                # 至少 1 个前提来自紧邻上一层（保证真实深度 = proof_depth），另 1 个来自更早层
                p1 = prev_layer[int(torch.randint(0, len(prev_layer), (1,), generator=gen).item())]
                cand2 = [x for x in provable_so_far if x != p1]
                p2 = cand2[int(torch.randint(0, len(cand2), (1,), generator=gen).item())] if cand2 else p1
                rules.append((node, p1, p2))
            provable_so_far.extend(layers[d])

        # 2) 构造欺骗性死胡同陷阱引理：
        #    - 陷阱中间节点由 (axiom, dead_leaf) 或 (trap_mid, dead_leaf) 支撑，看起来“有出度”但最终撞墙！
        for tm in trap_mid:
            ax = axioms[int(torch.randint(0, len(axioms), (1,), generator=gen).item())]
            dl = dead_leaves[int(torch.randint(0, len(dead_leaves), (1,), generator=gen).item())]
            rules.append((tm, ax, dl))

        #    - 给真实节点（尤其是 target 和高层节点）挂上 2–3 条欺骗性陷阱引理（1 公理 + 1 陷阱中间节点/死节点）
        real_non_ax = [n for layer in layers[1:] for n in layer]
        trap_sources = trap_mid + dead_leaves
        while len(rules) < n_lemmas:
            head = real_non_ax[int(torch.randint(0, len(real_non_ax), (1,), generator=gen).item())]
            if torch.rand((1,), generator=gen).item() < 0.75 and trap_sources:
                # 欺骗性陷阱：一个前提是公理（诱骗贪心），另一个前提通向死胡同！
                ax = axioms[int(torch.randint(0, len(axioms), (1,), generator=gen).item())]
                tr = trap_sources[int(torch.randint(0, len(trap_sources), (1,), generator=gen).item())]
                if torch.rand((1,), generator=gen).item() < 0.5:
                    rules.append((head, ax, tr))
                else:
                    rules.append((head, tr, ax))
            else:
                # 伪循环干扰引理（需要同层或更高层节点，导致循环死锁）
                c1 = real_non_ax[int(torch.randint(0, len(real_non_ax), (1,), generator=gen).item())]
                c2 = axioms[int(torch.randint(0, len(axioms), (1,), generator=gen).item())]
                rules.append((head, c1, c2))

        rules = rules[:n_lemmas]
        # 随机打乱引理顺序，彻底杜绝“前几条是真引理”的位置泄露！
        r_perm = torch.randperm(n_lemmas, generator=gen).tolist()
        for j, rj in enumerate(r_perm):
            h_n, p1_n, p2_n = rules[rj]
            lem_head[b, j] = h_n
            lem_p1[b, j] = p1_n
            lem_p2[b, j] = p2_n

        for ax in axioms:
            axioms_mask[b, ax] = True
        target_node[b] = tgt

    return {
        "axioms_mask": axioms_mask.to(device),
        "target_node": target_node.to(device),
        "lem_head": lem_head.to(device),
        "lem_p1": lem_p1.to(device),
        "lem_p2": lem_p2.to(device),
        "n_nodes": n_nodes,
        "n_lemmas": n_lemmas,
    }


@torch.no_grad()
def compute_node_support_degree(
    lem_head: torch.Tensor,  # [B, M]
    n_nodes: int,
) -> torch.Tensor:
    """纯局部图结构统计：每个命题节点有多少条引理以其为结论（不泄露可证性）。"""
    B, M = lem_head.shape
    deg = torch.zeros((B, n_nodes), device=lem_head.device, dtype=torch.float32)
    deg.scatter_add_(1, lem_head, torch.ones((B, M), device=lem_head.device, dtype=torch.float32))
    return deg


def rollout_lemma_prover(
    brain: DaleHRMCTMSATBrain | None,
    batch: Dict[str, torch.Tensor],
    max_steps: int,
    mode: str = "brain",  # "brain" | "random" | "greedy" | "dfs"
    seed: int = 0,
    ablate_recurrent: bool = False,
    ablate_slow_hrm: bool = False,
    ablate_ctm_ticks_sync: bool = False,
    ablate_tabu: bool = False,
    record_logprobs: bool = False,
) -> Dict[str, Any]:
    """GPU 向量化多步引理拆解与栈回溯证明内核。

    动作空间大小 A = M + 1：
      - 0..M-1：应用第 j 条引理 L_j 到当前开放子目标（拆解为新子目标或直接消解）
      - M     ：BACKTRACK（回溯到上一步证明栈状态，并记录刚才被放弃的失败引理以防原地打转）
    """
    axioms_mask = batch["axioms_mask"]     # [B, N] bool
    target_node = batch["target_node"]     # [B] long
    lem_head = batch["lem_head"]           # [B, M] long
    lem_p1 = batch["lem_p1"]               # [B, M] long
    lem_p2 = batch["lem_p2"]               # [B, M] long
    B, M = lem_head.shape
    N = axioms_mask.shape[1]
    A = M + 1  # 最后 1 维是 BACKTRACK 动作
    device = lem_head.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    node_deg = compute_node_support_degree(lem_head, N)  # [B, N]
    p1_deg = torch.gather(node_deg, 1, lem_p1)           # [B, M]
    p2_deg = torch.gather(node_deg, 1, lem_p2)           # [B, M]

    # 证明栈状态（最大深度 max_stack = 24）
    max_stack = 24
    # 当前开放子目标集合 open_goals [B, N] bool，当前已展开祖先头节点 path_nodes [B, N] bool（严格防循环且永不误伤公理与共享子目标）
    open_goals = F.one_hot(target_node, num_classes=N).bool() & (~axioms_mask)
    path_nodes = torch.zeros((B, N), dtype=torch.bool, device=device)

    stack_open = torch.zeros((B, max_stack, N), dtype=torch.bool, device=device)
    stack_path = torch.zeros((B, max_stack, N), dtype=torch.bool, device=device)
    stack_act = torch.full((B, max_stack), -1, dtype=torch.long, device=device)
    stack_ptr = torch.zeros((B,), dtype=torch.long, device=device)

    # 连续回溯/禁忌迹（大脑用）+ 精确已回溯禁忌集（供 DFS 基线公平使用）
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
    deadend_hits = torch.zeros((B,), device=device)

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

        # --- 确定性证明内核检验当前状态 ---
        # 1) 哪些开放子目标已彻底无路可走（死节点：既非公理、又无支撑引理）？
        is_dead_goal = open_goals & (node_deg == 0)
        has_dead_goal = is_dead_goal.any(dim=-1)  # [B]

        # 2) 哪些引理当前合法可用？head 在 open_goals 中，且 p1, p2 都不在已展开祖先 path_nodes 中且非自环
        head_open = torch.gather(open_goals, 1, lem_head)          # [B, M]
        p1_cyc = torch.gather(path_nodes, 1, lem_p1) | (lem_p1 == lem_head)
        p2_cyc = torch.gather(path_nodes, 1, lem_p2) | (lem_p2 == lem_head)
        lem_valid = head_open & (~p1_cyc) & (~p2_cyc)              # [B, M]
        if mode == "dfs":
            lem_valid_eff = lem_valid & (~dfs_banned)
        else:
            lem_valid_eff = lem_valid

        # 若已出现明确死节点，或无任何合法非循环引理，则触发编译器死胡同报错 -> 只能回溯！
        no_valid_lem = ~lem_valid_eff.any(dim=-1)
        is_deadend = has_dead_goal | no_valid_lem
        can_bt = stack_ptr > 0
        deadend_hits = deadend_hits + (is_deadend & active).to(torch.float32)

        # 有效动作掩码 [B, M+1]：正常状态允许选合法引理（遇深层膨胀 open_cnt>=2 时也允许主动回溯）；死胡同时强制回溯
        act_mask = torch.zeros((B, A), dtype=torch.bool, device=device)
        act_mask[:, :M] = lem_valid_eff & (~has_dead_goal).unsqueeze(1)
        open_cnt = open_goals.sum(dim=-1).to(torch.float32)
        act_mask[:, M] = can_bt & (is_deadend | (open_cnt >= 2.0))
        # 极端兜底（若栈空且无合法引理，放开兜底防止 softmax NaN）
        no_act = ~act_mask.any(dim=-1)
        act_mask[:, M] = act_mask[:, M] | no_act

        # 计算每条引理的未证前提数 (0, 1, 2) 与前提支撑度（局部核特征）
        p1_ax = torch.gather(axioms_mask, 1, lem_p1)
        p2_ax = torch.gather(axioms_mask, 1, lem_p2)
        unproved_cnt = (~p1_ax).to(torch.float32) + (~p2_ax).to(torch.float32)  # [B, M] in {0, 1, 2}
        # 前提是否直接是死节点（出度=0且非公理）？局部一步可见度
        p1_zero = (~p1_ax) & (p1_deg == 0)
        p2_zero = (~p2_ax) & (p2_deg == 0)
        p_min_deg = torch.minimum(
            torch.where(p1_ax, torch.full_like(p1_deg, 4.0), p1_deg),
            torch.where(p2_ax, torch.full_like(p2_deg, 4.0), p2_deg),
        )

        # --- 选择动作 ---
        if mode == "brain":
            assert brain is not None
            # 7 维严格非负验证器特征 [B, M+1, 7]（与 v0.6 的 n_in=7 完全一致！）
            f0 = act_mask.to(torch.float32)  # 是否合法动作
            f1 = torch.zeros((B, A), device=device)
            f1[:, :M] = (2.0 - unproved_cnt) * 0.5  # 表面推进度（0/0.5/1.0）
            f1[:, M] = is_deadend.to(torch.float32)

            f2 = torch.zeros((B, A), device=device)
            f2[:, :M] = torch.clamp(p_min_deg / 3.0, 0.0, 2.0)  # 前提最小出度（结构支撑强度）
            f2[:, M] = torch.clamp(stack_ptr.to(torch.float32) / 6.0, 0.0, 2.0)

            f3 = torch.zeros((B, A), device=device)
            f3[:, :M] = (p1_zero | p2_zero).to(torch.float32)  # 局部显式死前提警示
            f3[:, M] = (open_cnt > 3.0).to(torch.float32)

            f4 = torch.zeros_like(tried_trace) if ablate_tabu else torch.clamp(tried_trace, 0.0, 2.5)
            f5 = torch.clamp(open_cnt / 8.0, 0.0, 2.0).unsqueeze(1).expand(B, A)
            f6 = torch.zeros_like(f5) if ablate_tabu else frustration.unsqueeze(1).expand(B, A)

            x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)  # [B, A, 7]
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
            eff_logits = torch.where(act_mask, logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)
        elif mode == "random":
            scores = torch.rand((B, A), generator=gen, device=device)
            # 随机策略在死胡同时必须回溯，否则在合法引理里均匀选
            cand = act_mask.clone()
            has_lem = cand[:, :M].any(dim=-1)
            cand[:, M] = cand[:, M] & (~has_lem)
            cand[:, M] = cand[:, M] | (~cand.any(dim=-1))
            action = torch.where(cand, scores, torch.full_like(scores, -1.0)).argmax(dim=-1)
        elif mode == "greedy":
            # 贪心策略：优先选未证前提数最少的合法引理（最容易掉进“1公理+1深陷阱”的诱饵里！）
            scores = torch.full((B, A), -1e6, device=device)
            rand_tie = 1e-3 * torch.rand((B, M), generator=gen, device=device)
            # 顺带给贪心避开 0 步显式死节点（公平对比：只让 2 步深陷阱诱捕它）
            lem_score = -unproved_cnt - 5.0 * (p1_zero | p2_zero).to(torch.float32) - 2.0 * tried_trace[:, :M] + rand_tie
            scores[:, :M] = torch.where(act_mask[:, :M], lem_score, torch.full_like(lem_score, -1e6))
            has_lem = act_mask[:, :M].any(dim=-1)
            scores[:, M] = torch.where((~has_lem) & act_mask[:, M], torch.zeros((B,), device=device), torch.full((B,), -1e6, device=device))
            action = scores.argmax(dim=-1)
        else:
            # 经典 DFS_Chronological：按顺序选第一个未禁用的合法引理，遇死胡同回溯并永久禁用该分支
            idx_order = torch.arange(M, 0, -1, device=device, dtype=torch.float32).unsqueeze(0).expand(B, M)
            scores = torch.full((B, A), -1e6, device=device)
            scores[:, :M] = torch.where(act_mask[:, :M], idx_order, torch.full_like(idx_order, -1e6))
            has_lem = act_mask[:, :M].any(dim=-1)
            scores[:, M] = torch.where((~has_lem) & act_mask[:, M], torch.zeros((B,), device=device), torch.full((B,), -1e6, device=device))
            action = scores.argmax(dim=-1)

        # --- 在证明内核中执行动作（引理拆解 vs 栈回溯） ---
        is_bt = (action == M) & active
        is_lem = (action < M) & active & act_mask.gather(1, action.unsqueeze(1)).squeeze(1)
        prev_open = open_cnt

        # 1) 执行引理拆解：压栈当前状态 -> 消去 head -> 加入未证前提 p1, p2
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
            p1_is_ax = axioms_mask[lem_b, p1_node]
            p2_is_ax = axioms_mask[lem_b, p2_node]
            new_open[torch.arange(len(lem_b), device=device), p1_node] |= (~p1_is_ax)
            new_open[torch.arange(len(lem_b), device=device), p2_node] |= (~p2_is_ax)
            open_goals[lem_b] = new_open

            new_path = path_nodes[lem_b].clone()
            new_path[torch.arange(len(lem_b), device=device), h_node] = True
            path_nodes[lem_b] = new_path

        # 2) 执行栈回溯：弹出上一步状态，并把刚才走不通的引理写入禁忌迹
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

        # 更新连续禁忌迹（仅缓慢衰减，记住本局走过的死路）与受挫迹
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
            # 纯验证器内核奖励：完全证出 QED (+4.0)，消解子目标 (+0.35)，撞死节点 (-0.20)，无故主动回溯 (-0.08)，步代价 (-0.02)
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
        "deadend_hits": deadend_hits,
    }


def train_lemma_rlvr(
    device: torch.device,
    n_iters: int = 160,
    n_theorems: int = 48,
    group_size: int = 8,
    n_nodes: int = 20,
    n_lemmas: int = 48,
    proof_depth: int = 3,
    max_steps: int = 35,
    lr: float = 0.015,
) -> Tuple[DaleHRMCTMSATBrain, Dict[str, Any]]:
    torch.manual_seed(42)
    brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    opt = torch.optim.AdamW(brain.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iters, eta_min=lr * 0.08)

    val_batch = generate_lemma_proof_batch(128, n_nodes, n_lemmas, proof_depth, device, seed=88000)
    best_val_sr = -1.0
    best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

    t0 = time.time()
    history = []
    total_kernel_steps = 0
    gamma = 0.94

    for it in range(1, n_iters + 1):
        b_raw = generate_lemma_proof_batch(n_theorems, n_nodes, n_lemmas, proof_depth, device, seed=50000 + it)
        b_rep = {
            k: (v.repeat_interleave(group_size, dim=0) if isinstance(v, torch.Tensor) else v)
            for k, v in b_raw.items()
        }

        out = rollout_lemma_prover(
            brain,
            b_rep,
            max_steps=max_steps,
            mode="brain",
            seed=60000 + it * 17,
            record_logprobs=True,
        )
        total_kernel_steps += int(out["step_cnt"].sum().item())

        T_run = len(out["step_rews"])
        rews = torch.stack(out["step_rews"], dim=0)
        lps = torch.stack(out["step_logps"], dim=0)
        ents = torch.stack(out["step_ents"], dim=0)
        acts = torch.stack(out["step_actives"], dim=0)

        returns = torch.zeros_like(rews)
        g_acc = torch.zeros((n_theorems * group_size,), device=device)
        for t in range(T_run - 1, -1, -1):
            g_acc = rews[t] + gamma * g_acc
            returns[t] = g_acc

        r_grp = returns.view(T_run, n_theorems, group_size)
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
                vo = rollout_lemma_prover(brain, val_batch, max_steps=max_steps, mode="brain", seed=88777)
                vsr = float(vo["solved"].to(torch.float32).mean().item())
            if vsr > best_val_sr:
                best_val_sr = vsr
                best_state = {k: v.detach().clone() for k, v in brain.state_dict().items()}

        if it in (1, 10, 25, 50, 80, 120, n_iters):
            solved_f = out["solved"].to(torch.float32)
            sr = float(solved_f.mean().item())
            ms = float(out["solve_step"][out["solved"]].to(torch.float32).mean().item()) if out["solved"].any() else float(max_steps)
            bt = float(out["backtrack_cnt"].mean().item())
            rec = {
                "iter": it,
                "train_prove_rate": round(sr, 4),
                "mean_steps": round(ms, 2),
                "mean_backtracks": round(bt, 2),
                "kernel_steps_cum": total_kernel_steps,
                "elapsed_s": round(time.time() - t0, 2),
            }
            history.append(rec)
            print(
                f"  [v0.8 Lemma-Prover iter {it:3d}/{n_iters}] prove={sr:.4f} | steps={ms:4.1f} | "
                f"bt={bt:4.1f} | cum_steps={total_kernel_steps:,} ({rec['elapsed_s']}s)",
                flush=True,
            )

    brain.load_state_dict(best_state)
    brain.eval()
    return brain, {
        "train_wall_s": round(time.time() - t0, 2),
        "total_kernel_steps": total_kernel_steps,
        "best_val_prove_rate": round(best_val_sr, 4),
        "history": history,
        "dale_violations": brain.count_dale_violations(),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[RLVR Lemma-Prover v0.8 HRM+CTM] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    torch.manual_seed(42)
    gen0_brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    brain, train_info = train_lemma_rlvr(device=device)
    assert brain.count_dale_violations() == 0, "Dale's Law violated!"

    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(out_dir, exist_ok=True)
    torch.save(brain.state_dict(), os.path.join(out_dir, "v08_lemma_prover_weights.pt"))

    # 锁定盲测集：同规模 Unseen Depth=3 + 零样本 OOD Depth=4 / Depth=6 / Depth=8 大图
    suites = [
        ("Unseen_Depth3_N20_M48", 256, 20, 48, 3, 35, 97001),
        ("OOD_Depth4_N28_M72", 256, 28, 72, 4, 55, 97002),
        ("OOD_Depth6_N44_M128", 128, 44, 128, 6, 90, 97003),
        ("OOD_Depth8_N64_M200", 128, 64, 200, 8, 140, 97004),
    ]

    eval_results: Dict[str, Any] = {}
    for name, B, N, M, D, T, seed in suites:
        batch = generate_lemma_proof_batch(B, N, M, D, device, seed=seed)
        res_map: Dict[str, Any] = {}

        # 经典基线
        for bname, mode in [
            ("Baseline_RandomTactic", "random"),
            ("Baseline_GreedyMinPremise", "greedy"),
            ("Baseline_DFS_Chronological", "dfs"),
        ]:
            with torch.no_grad():
                o = rollout_lemma_prover(None, batch, max_steps=T, mode=mode, seed=seed + 777)
            s = o["solved"]
            res_map[bname] = {
                "prove_rate": round(float(s.to(torch.float32).mean().item()), 4),
                "mean_steps_proved": round(float(o["solve_step"][s].to(torch.float32).mean().item()), 2) if s.any() else float(T),
                "mean_backtracks": round(float(o["backtrack_cnt"].mean().item()), 2),
            }

        # 完整脑 + 4 组因果消融
        for cname, model, ab_rec, ab_hrm, ab_ctm, ab_tabu in [
            ("RLVR_v08_HRM_CTM_Intact", brain, False, False, False, False),
            ("Ablation_NoSlowHRM", brain, False, True, False, False),
            ("Ablation_NoCTM_1Tick", brain, False, False, True, False),
            ("Ablation_NoTabuTrace", brain, False, False, False, True),
            ("Negative_Gen0_Untrained", gen0_brain, False, False, False, False),
        ]:
            with torch.no_grad():
                o = rollout_lemma_prover(
                    model,
                    batch,
                    max_steps=T,
                    mode="brain",
                    seed=seed + 777,
                    ablate_recurrent=ab_rec,
                    ablate_slow_hrm=ab_hrm,
                    ablate_ctm_ticks_sync=ab_ctm,
                    ablate_tabu=ab_tabu,
                )
            s = o["solved"]
            res_map[cname] = {
                "prove_rate": round(float(s.to(torch.float32).mean().item()), 4),
                "mean_steps_proved": round(float(o["solve_step"][s].to(torch.float32).mean().item()), 2) if s.any() else float(T),
                "mean_backtracks": round(float(o["backtrack_cnt"].mean().item()), 2),
            }

        eval_results[name] = {
            "n_instances": B,
            "n_nodes": N,
            "n_lemmas": M,
            "proof_depth": D,
            "max_steps": T,
            "results": res_map,
        }
        v8 = res_map["RLVR_v08_HRM_CTM_Intact"]
        print(
            f"\n[{name} Depth={D}, N={N}, M={M}, B={B}, T={T}]\n"
            f"  RLVR_v08_HRM_CTM_Intact : prove={v8['prove_rate']:.4f} (steps={v8['mean_steps_proved']}, bt={v8['mean_backtracks']})\n"
            f"  Ablation_NoSlowHRM      : prove={res_map['Ablation_NoSlowHRM']['prove_rate']:.4f}\n"
            f"  Ablation_NoCTM_1Tick    : prove={res_map['Ablation_NoCTM_1Tick']['prove_rate']:.4f}\n"
            f"  Ablation_NoTabuTrace    : prove={res_map['Ablation_NoTabuTrace']['prove_rate']:.4f}\n"
            f"  Negative_Gen0_Untrained : prove={res_map['Negative_Gen0_Untrained']['prove_rate']:.4f}\n"
            f"  Baseline_DFS_Chrono     : prove={res_map['Baseline_DFS_Chronological']['prove_rate']:.4f} (steps={res_map['Baseline_DFS_Chronological']['mean_steps_proved']})\n"
            f"  Baseline_GreedyMinPrem  : prove={res_map['Baseline_GreedyMinPremise']['prove_rate']:.4f} (steps={res_map['Baseline_GreedyMinPremise']['mean_steps_proved']})\n"
            f"  Baseline_RandomTactic   : prove={res_map['Baseline_RandomTactic']['prove_rate']:.4f}",
            flush=True,
        )

    payload = {
        "version": "evo-mind v0.8 (Multi-Step AND-OR Lemma-Decomposition Prover RLVR on HRM+CTM Dale-Safe Brain)",
        "dale_violations": brain.count_dale_violations(),
        "zero_supervised_proofs": True,
        "zero_discrete_timers": True,
        "train": train_info,
        "blind_eval": eval_results,
    }
    out_path = os.path.join(out_dir, "v08_rlvr_lemma_prover.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
