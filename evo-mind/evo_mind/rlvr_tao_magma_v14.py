"""evo-mind v1.4: Stage 2 (Right Foot) — Terence Tao Equational Theories Finite n x n Magma
Cayley-Table Counterexample Arena (PURE ZERO-SHOT, Lean 4 Exportable, Mutation-Injection Audited).

严格对齐总纲 v2.1 与陶哲轩 Equational Theories Project (arXiv:2512.07087, teorth/equational_theories)：
- 每一个任务都是真实代数公理蕴含的反证题 E1 ⊬ E2：
  寻找有限 Magma 凯莱表 T ∈ {0..n-1}^{n x n}（a ◇ b = T[a, b]），严格满足：
    1) 对所有变量赋值，E1(T) 100% 成立（viol_E1 == 0）
    2) 至少存在一组变量赋值使 E2(T) 失效（viol_E2 >= 1）
- 全部 8 道考题均取自 teorth/equational_theories 官方编号公理（Eq 14, 43, 46, 168, 381, 387, 543, 1571, 4512），
  搜索空间从 3^9 = 19,683 跃升至 4^16 = 4,294,967,296（42.9 亿张凯莱表！）。
- 纯零样本冻结权重压测（0 步 Magma 训练，无任务 ID，沿用完全相同的 7 维生物感觉极性总线）：
  v09_Universal_48 (23 KB) / v13a_StaticGraph_48 (29 KB) / v13b_ActiveCortical_96 (95 KB)
  vs 经典基线 RandomWalk / MinConflicts_p020 / SimAnnealing。
- 自动导出标准 Lean 4 `by decide` 机验反例文件：results/v14_tao_magma_lean4_counterexamples.lean。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F

from rlvr_active_cortical_v13b import ActiveCorticalDaleBrain96
from rlvr_graph_coupled_v13a import GraphCoupledDaleHRMCTMSATBrain
from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain


# ============================ 官方陶哲轩 Equational Theories 向量化公理核 ============================
def _op(T: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """批量凯莱表查表：T [B, n, n], a/b [B, ...] -> [B, ...]。"""
    B, n, _ = T.shape
    flat_T = T.reshape(B, n * n)
    idx = (a * n + b).reshape(B, -1)
    return torch.gather(flat_T, 1, idx).reshape(a.shape)


def eval_equation_violations(T: torch.Tensor, eq_id: int) -> torch.Tensor:
    """严格确定性计算每张 n x n 凯莱表 T [B, n, n] 对官方 Equation `eq_id` 的违约元组数 [B]。"""
    B, n, _ = T.shape
    device = T.device
    rng = torch.arange(n, device=device)

    if eq_id == 43:
        # Equation 43: x ◇ y = y ◇ x (Commutative)
        return (T != T.transpose(1, 2)).sum(dim=(1, 2))

    if eq_id == 46:
        # Equation 46: x ◇ y = z ◇ w (Constant table)
        ref = T[:, 0:1, 0:1]
        return (T != ref).sum(dim=(1, 2))

    if eq_id == 14:
        # Equation 14 (2001 Putnam A1): x = y ◇ (x ◇ y)
        x, y = torch.meshgrid(rng, rng, indexing="ij")
        x = x.unsqueeze(0).expand(B, n, n)
        y = y.unsqueeze(0).expand(B, n, n)
        rhs = _op(T, y, _op(T, x, y))
        return (x != rhs).sum(dim=(1, 2))

    if eq_id == 387:
        # Equation 387 (MathOverflow): x ◇ y = (y ◇ y) ◇ x
        x, y = torch.meshgrid(rng, rng, indexing="ij")
        x = x.unsqueeze(0).expand(B, n, n)
        y = y.unsqueeze(0).expand(B, n, n)
        lhs = _op(T, x, y)
        rhs = _op(T, _op(T, y, y), x)
        return (lhs != rhs).sum(dim=(1, 2))

    if eq_id in (4512, 168, 381, 543, 1571):
        # 3-variable laws: iterate over all n^3 triples (x, y, z)
        x, y, z = torch.meshgrid(rng, rng, rng, indexing="ij")
        x = x.unsqueeze(0).expand(B, n, n, n)
        y = y.unsqueeze(0).expand(B, n, n, n)
        z = z.unsqueeze(0).expand(B, n, n, n)
        if eq_id == 4512:
            # Equation 4512 (Associative): x ◇ (y ◇ z) = (x ◇ y) ◇ z
            lhs = _op(T, x, _op(T, y, z))
            rhs = _op(T, _op(T, x, y), z)
        elif eq_id == 168:
            # Equation 168 (Knuth Central Groupoid): x = (y ◇ x) ◇ (x ◇ z)
            lhs = x
            rhs = _op(T, _op(T, y, x), _op(T, x, z))
        elif eq_id == 381:
            # Equation 381 (1978 Putnam A4): x ◇ y = (x ◇ z) ◇ y
            lhs = _op(T, x, y)
            rhs = _op(T, _op(T, x, z), y)
        elif eq_id == 543:
            # Equation 543 (Tarski 1938 Abelian Group): x = y ◇ (z ◇ (x ◇ (y ◇ z)))
            lhs = x
            rhs = _op(T, y, _op(T, z, _op(T, x, _op(T, y, z))))
        elif eq_id == 1571:
            # Equation 1571 (Mendelsohn-Padmanabhan Exp-2 Abelian Group): x = (y ◇ z) ◇ (y ◇ (x ◇ z))
            lhs = x
            rhs = _op(T, _op(T, y, z), _op(T, y, _op(T, x, z)))
        return (lhs != rhs).sum(dim=(1, 2, 3))

    raise ValueError(f"Unknown eq_id: {eq_id}")


@torch.no_grad()
def magma_counterexample_energy(T: torch.Tensor, eq_premise: int, eq_conclusion: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 (total_energy, viol_E1, viol_E2)。total_energy == 0 当且仅当严格满足 E1 ∧ ¬E2。"""
    v1 = eval_equation_violations(T, eq_premise)
    v2 = eval_equation_violations(T, eq_conclusion)
    # 若 E2 尚未被破坏（v2 == 0），施加 1 个单位能量惩罚；一旦 v2 >= 1 则惩罚为 0
    pen_e2 = (v2 == 0).to(torch.long) * 4
    energy = v1 + pen_e2
    return energy, v1, v2


@torch.no_grad()
def compute_all_action_deltas(T: torch.Tensor, eq_premise: int, eq_conclusion: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """精确评估将每个格子 (r, c) 改为每个候选值 v ∈ {0..n-1} 后的严格确定性能量变化。
    返回: cur_E [B], v1 [B], v2 [B], cand_E [B, n*n, n]
    """
    B, n, _ = T.shape
    N_cells = n * n
    A = N_cells * n
    cur_E, v1, v2 = magma_counterexample_energy(T, eq_premise, eq_conclusion)

    # 构造全部 A = n^3 个单格扰动候选表 [B*A, n, n]
    T_exp = T.unsqueeze(1).expand(B, A, n, n).reshape(B * A, n, n).clone()
    a_ids = torch.arange(A, device=T.device)
    cells = a_ids // n
    vals = a_ids % n
    rows = cells // n
    cols = cells % n

    b_rep = torch.arange(B * A, device=T.device)
    rows_rep = rows.unsqueeze(0).expand(B, A).reshape(-1)
    cols_rep = cols.unsqueeze(0).expand(B, A).reshape(-1)
    vals_rep = vals.unsqueeze(0).expand(B, A).reshape(-1)
    T_exp[b_rep, rows_rep, cols_rep] = vals_rep

    cand_E_flat, _, _ = magma_counterexample_energy(T_exp, eq_premise, eq_conclusion)
    cand_E = cand_E_flat.view(B, N_cells, n)
    return cur_E, v1, v2, cand_E


def build_rook_adj_norm(n: int, B: int, device: torch.device) -> torch.Tensor:
    """n x n 凯莱表的自然行列共现图（Rook's Graph，同同行或同列格子互连，无自环，行归一化非负）。"""
    N = n * n
    adj = torch.zeros((N, N), dtype=torch.float32, device=device)
    for r1 in range(n):
        for c1 in range(n):
            i = r1 * n + c1
            for r2 in range(n):
                for c2 in range(n):
                    j = r2 * n + c2
                    if i != j and (r1 == r2 or c1 == c2):
                        adj[i, j] = 1.0
    adj = adj / adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return adj.unsqueeze(0).expand(B, N, N)


def mutation_injection_audit(device: torch.device) -> bool:
    """总纲 v2.1 第四节·第 6 条：变异注入反证审计。
    1) 构造已知真反例：
       - Tarski Eq 543 (Z_4 减法 x - y mod 4) 严格满足 Eq 543 且违约 Eq 43 (交换律)
       - Knuth Central Groupoid Eq 168 (n=4 标准凯莱表) 严格满足 Eq 168 且违约 Eq 43
    2) 注入单格变异（破坏 1 个元素）-> 严格断言验证器检出 viol_E1 > 0 且 energy > 0。
    """
    # 1. Tarski Eq 543 on Z_4: T[x, y] = (x - y) % 4
    t_543 = torch.tensor([[[(x - y) % 4 for y in range(4)] for x in range(4)]], dtype=torch.long, device=device)
    e0, v1, v2 = magma_counterexample_energy(t_543, 543, 43)
    assert int(v1.item()) == 0 and int(v2.item()) > 0 and int(e0.item()) == 0, "Valid Eq543 counterexample rejected!"
    t_543_mut = t_543.clone()
    t_543_mut[0, 1, 2] = (t_543_mut[0, 1, 2] + 1) % 4
    e1, v1_m, _ = magma_counterexample_energy(t_543_mut, 543, 43)
    assert int(v1_m.item()) > 0 and int(e1.item()) > 0, "Eq543 1-cell mutation NOT caught!"

    # 2. Knuth Central Groupoid Eq 168 on n=4: T[(a,b), (c,d)] = (b, c)
    t_168 = torch.zeros((1, 4, 4), dtype=torch.long, device=device)
    for x in range(4):
        a, b = x // 2, x % 2
        for y in range(4):
            c, d = y // 2, y % 2
            t_168[0, x, y] = b * 2 + c
    e0_k, v1_k, v2_k = magma_counterexample_energy(t_168, 168, 43)
    assert int(v1_k.item()) == 0 and int(v2_k.item()) > 0 and int(e0_k.item()) == 0, "Valid Eq168 counterexample rejected!"
    t_168_mut = t_168.clone()
    t_168_mut[0, 0, 1] = (t_168_mut[0, 0, 1] + 1) % 4
    e1_k, v1_km, _ = magma_counterexample_energy(t_168_mut, 168, 43)
    assert int(v1_km.item()) > 0 and int(e1_k.item()) > 0, "Eq168 1-cell mutation NOT caught!"
    return True


@torch.no_grad()
def rollout_magma_solver(
    mode: str,
    brain: DaleHRMCTMSATBrain | GraphCoupledDaleHRMCTMSATBrain | ActiveCorticalDaleBrain96 | None,
    n: int,
    eq_premise: int,
    eq_conclusion: int,
    batch_size: int = 32,
    max_steps: int = 300,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    B = batch_size
    N_cells = n * n
    K = n
    A = N_cells * K

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    T = torch.randint(0, n, (B, n, n), generator=gen, device=device)

    is_gc = isinstance(brain, GraphCoupledDaleHRMCTMSATBrain)
    is_ac = isinstance(brain, ActiveCorticalDaleBrain96)
    adj_rook = build_rook_adj_norm(n, B, device) if (is_gc or is_ac) else None

    if brain is not None:
        h_l = torch.zeros((B, A, brain.n_l), device=device)
        h_h = torch.zeros((B, A, brain.n_h), device=device)
        sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
        sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
        if is_ac:
            h_l_prev = torch.zeros_like(h_l)
            h_h_prev = torch.zeros_like(h_h)
            u_reb = torch.zeros((B, A, brain.n_i_l), device=device)
    recency = torch.zeros((B, N_cells), device=device)
    stagnation = torch.zeros((B,), device=device)

    cur_E, v1, v2, cand_E = compute_all_action_deltas(T, eq_premise, eq_conclusion)
    best_E = cur_E.clone()
    solved = (v1 == 0) & (v2 > 0)
    solve_step = torch.where(solved, torch.zeros_like(cur_E), torch.full_like(cur_E, max_steps))
    best_table = T.clone()
    val_grid = torch.arange(K, device=device).view(1, 1, K)
    b_idx = torch.arange(B, device=device)
    max_norm = float(max(1, n ** 3))

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        T_flat = T.view(B, N_cells)
        valid_act = (val_grid != T_flat.unsqueeze(-1)).reshape(B, A)  # 不选原值
        delta_E = (cand_E - cur_E.view(B, 1, 1)).to(torch.float32)    # <0 表示改善，>0 表示恶化
        make_k = F.relu(-delta_E)
        break_k = F.relu(delta_E)

        if mode == "random":
            scores = torch.where(valid_act, torch.rand((B, A), generator=gen, device=device), torch.full((B, A), -1e9, device=device))
            action = scores.argmax(dim=-1)
        elif mode == "minconf":
            # 80% 贪心选最小能量动作，20% 随机扰动
            greedy_s = -delta_E.reshape(B, A) + torch.rand((B, A), generator=gen, device=device) * 1e-3
            greedy_s = torch.where(valid_act, greedy_s, torch.full_like(greedy_s, -1e9))
            g_act = greedy_s.argmax(dim=-1)
            r_s = torch.where(valid_act, torch.rand((B, A), generator=gen, device=device), torch.full((B, A), -1e9, device=device))
            r_act = r_s.argmax(dim=-1)
            do_rand = torch.rand((B,), generator=gen, device=device) < 0.20
            action = torch.where(do_rand, r_act, g_act)
        elif mode == "sa":
            # 经典模拟退火（温度线性/指数退火 2.5 -> 0.15）
            temp = 2.5 * ((0.15 / 2.5) ** (t / float(max_steps)))
            sa_logits = torch.where(valid_act, -delta_E.reshape(B, A) / temp, torch.full((B, A), -1e9, device=device))
            probs = F.softmax(sa_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)
        else:
            assert brain is not None
            # 严格对齐 7 维通用生物感觉极性总线（0 任务 ID）
            f0 = valid_act.to(torch.float32)
            f1 = torch.clamp(make_k.reshape(B, A) / 4.0, 0.0, 2.5)
            f2 = torch.clamp(break_k.reshape(B, A) / 4.0, 0.0, 2.5)
            f3 = torch.clamp((make_k - break_k).reshape(B, A) / 4.0, 0.0, 2.5)
            f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N_cells, K).reshape(B, A), 0.0, 2.0)
            f5 = (cur_E.to(torch.float32) / max_norm).unsqueeze(1).expand(B, A)
            f6 = stagnation.unsqueeze(1).expand(B, A)
            x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)

            if is_ac:
                # 在 Rook 邻接图上传播（仅门控当前有改善/恶化敏感度的活跃格子）
                cell_active = (make_k.sum(dim=-1) > 0).to(torch.float32).unsqueeze(-1)  # [B, N_cells, 1]
                adj_act = adj_rook * cell_active.transpose(1, 2)
                adj_act = adj_act / adj_act.sum(dim=-1, keepdim=True).clamp(min=1.0)

                def _prop(h: torch.Tensor) -> torch.Tensor:
                    h_n = h.view(B, N_cells, K * h.shape[-1])
                    return torch.bmm(adj_act, h_n).view(B, A, h.shape[-1])

                logits, h_l_n, h_h_n, h_lp_n, h_hp_n, se_n, si_n, ur_n = brain.step(
                    x, h_l, h_h, h_l_prev, h_h_prev, sync_e, sync_i, u_reb, propagate_fn=_prop
                )
            elif is_gc:
                logits, h_l_n, h_h_n, se_n, si_n = brain.step(
                    x, h_l, h_h, sync_e, sync_i, adj_norm=adj_rook, k_colors=K
                )
            else:
                logits, h_l_n, h_h_n, se_n, si_n = brain.step(x, h_l, h_h, sync_e, sync_i)

            eff_logits = torch.where(valid_act, logits, torch.full_like(logits, -1e9))
            probs = F.softmax(eff_logits, dim=-1)
            action = torch.multinomial(probs, num_samples=1).squeeze(-1)

            m3 = active.view(B, 1, 1)
            h_l = torch.where(m3, h_l_n, h_l)
            h_h = torch.where(m3, h_h_n, h_h)
            sync_e = torch.where(m3, se_n, sync_e)
            sync_i = torch.where(m3, si_n, sync_i)
            if is_ac:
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
        # 终极独立复核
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


LEAN_EQ_EXPR: Dict[int, Tuple[str, str]] = {
    14: ("(x y : Fin {n})", "x = op y (op x y)"),
    43: ("(x y : Fin {n})", "op x y = op y x"),
    46: ("(x y z w : Fin {n})", "op x y = op z w"),
    168: ("(x y z : Fin {n})", "x = op (op y x) (op x z)"),
    381: ("(x y z : Fin {n})", "op x y = op (op x z) y"),
    387: ("(x y : Fin {n})", "op x y = op (op y y) x"),
    543: ("(x y z : Fin {n})", "x = op y (op z (op x (op y z)))"),
    1571: ("(x y z : Fin {n})", "x = op (op y z) (op y (op x z))"),
    4512: ("(x y z : Fin {n})", "op x (op y z) = op (op x y) z"),
}


def export_lean4_counterexamples(witnesses: List[Dict[str, Any]], out_path: str) -> None:
    lines = [
        "-- Auto-generated by evo-mind v1.4 (Pure Zero-Shot Biological Dale-Safe Micro-Brain)",
        "-- Terence Tao Equational Theories Project (teorth/equational_theories) Finite Magma Counterexamples",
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
    print(f"=== evo-mind v1.4 Stage 2: Tao Equational Theories Magma Counterexample Arena on {device} ===", flush=True)

    assert mutation_injection_audit(device), "Magma Mutation-Injection Audit FAILED!"
    print("[Audit] Tarski Eq543 & Knuth Eq168 Mutation-Injection Anti-Cheat PASSED.", flush=True)

    # Load frozen zero-shot biological micro-brains (0 training steps on Magma!)
    brain_v09 = DaleHRMCTMSATBrain().to(device)
    brain_v09.load_state_dict(torch.load("results/v09_universal_weights.pt", map_location=device, weights_only=True))
    brain_v13a = GraphCoupledDaleHRMCTMSATBrain().to(device)
    brain_v13a.load_state_dict(torch.load("results/v13a_graph_coupled_48_weights.pt", map_location=device, weights_only=True))
    brain_v13b = ActiveCorticalDaleBrain96().to(device)
    brain_v13b.load_state_dict(torch.load("results/v13b_active_cortical_96_weights.pt", map_location=device, weights_only=True))
    assert brain_v09.count_dale_violations() == 0
    assert brain_v13a.count_dale_violations() == 0
    assert brain_v13b.count_dale_violations() == 0

    # 8 Official Tao Equational Theories Counterexample Problems (Easy -> 4.29 Billion Hard!)
    TAO_SUITE = [
        ("Eq43_not_Eq4512_n3", 3, 43, 4512, 200),      # Commutative ⊬ Associative (3^9 = 19,683)
        ("Eq4512_not_Eq43_n3", 3, 4512, 43, 250),      # Associative ⊬ Commutative (3^9)
        ("Eq14_not_Eq4512_n4", 4, 14, 4512, 300),      # Putnam 2001 A1 ⊬ Associative (4^16 = 4.29B)
        ("Eq387_not_Eq46_n4", 4, 387, 46, 300),        # MathOverflow Eq387 ⊬ Constant (4^16 = 4.29B)
        ("Eq381_not_Eq43_n4", 4, 381, 43, 300),        # Putnam 1978 A4 ⊬ Commutative (4^16 = 4.29B)
        ("Eq168_not_Eq43_n4", 4, 168, 43, 400),        # Knuth Central Groupoid ⊬ Commutative (4^16 = 4.29B)
        ("Eq543_not_Eq43_n4", 4, 543, 43, 400),        # Tarski 1938 Abelian Group ⊬ Commutative (4^16 = 4.29B)
        ("Eq1571_not_Eq46_n4", 4, 1571, 46, 400),      # Mendelsohn-Padmanabhan Exp-2 Group ⊬ Constant (4^16 = 4.29B)
    ]

    solvers = [
        ("v09_Universal_48", "brain", brain_v09),
        ("v13a_StaticGraph_48", "brain", brain_v13a),
        ("v13b_ActiveCortical_96", "brain", brain_v13b),
        ("MinConflicts_p020", "minconf", None),
        ("SimAnnealing", "sa", None),
        ("RandomWalk", "random", None),
    ]

    results: Dict[str, Any] = {
        "version": "evo-mind v1.4 (Tao Equational Theories Magma Counterexample Arena, Pure Zero-Shot)",
        "device": str(device),
        "mutation_audit_passed": True,
        "tasks": {},
        "summary": {},
    }
    lean_witnesses: List[Dict[str, Any]] = []
    solved_counts = {s[0]: 0 for s in solvers}
    mean_rates = {s[0]: [] for s in solvers}

    t0 = time.time()
    for task_name, n, e1, e2, max_s in TAO_SUITE:
        task_res: Dict[str, Any] = {"n": n, "search_space": int(n ** (n * n)), "eq_premise": e1, "eq_conclusion": e2, "max_steps": max_s}
        brain_witness_saved = False
        row_strs = []
        for s_name, s_mode, s_brain in solvers:
            r = rollout_magma_solver(
                s_mode, s_brain, n, e1, e2, batch_size=32, max_steps=max_s, seed=2027 + e1, device=device
            )
            w_tbl = r.pop("witness_table")
            task_res[s_name] = r
            if r["any_solved"]:
                solved_counts[s_name] += 1
            mean_rates[s_name].append(r["solve_rate"])
            row_strs.append(f"{s_name.split('_')[0]}={r['solve_rate']:.2f}(E={r['min_energy']})")

            if (not brain_witness_saved) and s_mode == "brain" and (w_tbl is not None):
                lean_witnesses.append({"task": task_name, "n": n, "eq_premise": e1, "eq_conclusion": e2, "solver": s_name, "table": w_tbl})
                brain_witness_saved = True

        results["tasks"][task_name] = task_res
        print(f"[{task_name:20s} n={n} ({n**(n*n):>10,d})] " + " | ".join(row_strs), flush=True)

    for s_name, _, _ in solvers:
        results["summary"][s_name] = {
            "tasks_solved": f"{solved_counts[s_name]}/{len(TAO_SUITE)}",
            "mean_solve_rate": round(sum(mean_rates[s_name]) / len(TAO_SUITE), 4),
        }
    results["total_time_s"] = round(time.time() - t0, 2)
    results["lean4_witnesses_exported"] = len(lean_witnesses)

    os.makedirs("results", exist_ok=True)
    json_path = "results/v14_tao_magma_counterexamples.json"
    lean_path = "results/v14_tao_magma_lean4_counterexamples.lean"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    export_lean4_counterexamples(lean_witnesses, lean_path)

    print("\n=== SUMMARY (8 Official Tao Equational Theories Tasks) ===", flush=True)
    for k, v in results["summary"].items():
        print(f"  {k:24s}: solved={v['tasks_solved']} | mean_sr={v['mean_solve_rate']:.4f}", flush=True)
    print(f"[DONE] Saved {json_path} & {lean_path} ({len(lean_witnesses)} Lean 4 witnesses) in {results['total_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
