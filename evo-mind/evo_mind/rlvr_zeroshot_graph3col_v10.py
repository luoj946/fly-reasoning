"""evo-mind v1.0: Pure Zero-Shot 3rd-Domain Generalization Test — NP-Complete Graph 3-Coloring
(ZERO Training on Graph Coloring, Frozen 23 KB v0.9 Universal Brain Weights, dale_violations == 0).

终极“横向通用性”试金石：
- 不做哪怕 1 步图着色训练、不做任何超参微调！直接加载冻结的 v0.9 通用单脑权重（仅在 N=20 3-SAT 与 Depth=3
  引理证明上练过，一生从未见过任何一张图着色问题）以及 v0.6 纯 SAT 权重，接上完全相同的 7 维通用生物感觉总线，
  零样本直面全新第三异构 NP-Complete 领域——相变临界图 3-着色（Graph 3-Coloring，平均度 d ≈ 4.67）：
    1) Graph3Col_N30  (N=30,  E=70,  状态空间 3^30  ≈ 2.0×10^14, B=256, T=300)
    2) Graph3Col_N60  (N=60,  E=140, 状态空间 3^60  ≈ 4.2×10^28, B=128, T=800)
    3) Graph3Col_N100 (N=100, E=233, 状态空间 3^100 ≈ 5.1×10^47, B=128, T=1500)
- 同图同种子正面对打经典 CSP / 图着色局部搜索算法：
    GreedyColor / MinConflicts (p=0.20 & p=0.40) / ProbColor (cb=2.3) / Gen0 未训练脑 / v0.9 去慢环因果消融。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain


@torch.no_grad()
def generate_hard_3colorable_graphs(
    batch_size: int,
    n_nodes: int,
    n_edges: int,
    device: torch.device,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """生成均衡 3-可着色相变硬随机图（平均度 2E/N ≈ 4.67，隐藏 3 色划分永不暴露给大脑或求解器）。

    返回:
      edge_u: [B, E] long
      edge_v: [B, E] long (u != v, 且隐藏颜色不同，保证 100% 存在合法 3-着色)
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    edge_u = torch.zeros((batch_size, n_edges), dtype=torch.long)
    edge_v = torch.zeros((batch_size, n_edges), dtype=torch.long)

    for b in range(batch_size):
        # 均衡 3 色隐藏划分（随机打乱节点）
        perm = torch.randperm(n_nodes, generator=gen).tolist()
        colors = [0] * n_nodes
        for idx, node in enumerate(perm):
            colors[node] = idx % 3

        # 枚举所有跨色候选边并无放回均匀采样 n_edges 条（保证无重边、无自环、精确度分布）
        cands = []
        for u in range(n_nodes):
            cu = colors[u]
            for v in range(u + 1, n_nodes):
                if colors[v] != cu:
                    cands.append((u, v))
        sel = torch.randperm(len(cands), generator=gen)[:n_edges].tolist()
        for e_i, ci in enumerate(sel):
            u, v = cands[ci]
            edge_u[b, e_i] = u
            edge_v[b, e_i] = v

    return edge_u.to(device), edge_v.to(device)


@torch.no_grad()
def graph_color_verifier(
    colors: torch.Tensor,   # [B, N] long in {0, 1, 2}
    edge_u: torch.Tensor,   # [B, E] long
    edge_v: torch.Tensor,   # [B, E] long
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """确定性图 3-着色验证器：返回 (n_conflict_edges [B], cur_node_conf [B, N], cand_conf [B, N, 3])。

    - n_conflict_edges: 当前同色冲突边总数（0 表示已找到合法 3-着色 QED）
    - cur_node_conf[v]: 节点 v 当前连着多少条同色冲突边（若改色则全部消除 => make）
    - cand_conf[v, c]:  若把节点 v 改成颜色 c，将与多少个邻居发生同色冲突（=> break）
    """
    B, N = colors.shape
    E = edge_u.shape[1]
    device = colors.device

    cu = torch.gather(colors, 1, edge_u)  # [B, E]
    cv = torch.gather(colors, 1, edge_v)  # [B, E]
    is_conf = (cu == cv)                  # [B, E]
    n_conf_edges = is_conf.sum(dim=-1)    # [B]

    # 统计每个节点在每种颜色 c ∈ {0, 1, 2} 下的邻居数 nbr_color_cnt [B, N, 3]
    nbr_cnt = torch.zeros((B, N, 3), device=device, dtype=torch.float32)
    one_v = F.one_hot(cv, num_classes=3).to(torch.float32)  # [B, E, 3]
    one_u = F.one_hot(cu, num_classes=3).to(torch.float32)  # [B, E, 3]
    nbr_cnt.scatter_add_(1, edge_u.unsqueeze(-1).expand(B, E, 3), one_v)
    nbr_cnt.scatter_add_(1, edge_v.unsqueeze(-1).expand(B, E, 3), one_u)

    cur_node_conf = torch.gather(nbr_cnt, 2, colors.unsqueeze(-1)).squeeze(-1)  # [B, N]
    return n_conf_edges, cur_node_conf, nbr_cnt


@torch.no_grad()
def rollout_graph3col_brain(
    brain: DaleHRMCTMSATBrain,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    max_steps: int,
    seed: int = 0,
    ablate_slow_hrm: bool = False,
) -> Dict[str, float]:
    """零样本运行冻结的 48 神经元严格戴尔微脑求解图 3-着色（完全复用统一 7 维通用感觉总线）。"""
    B, E = edge_u.shape
    N = n_nodes
    A = N * 3  # 每个动作是 (节点 v, 目标色 c)
    device = edge_u.device

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    colors = torch.randint(0, 3, (B, N), generator=gen, device=device)

    h_l = torch.zeros((B, A, brain.n_l), device=device)
    h_h = torch.zeros((B, A, brain.n_h), device=device)
    sync_e = torch.zeros((B, A, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, A, brain.n_sync_i), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_conf, cur_conf, nbr_cnt = graph_color_verifier(colors, edge_u, edge_v)
    best_conf = n_conf.clone()
    solved = (n_conf == 0)
    solve_step = torch.where(solved, torch.zeros_like(n_conf), torch.full_like(n_conf, max_steps))
    backtracks = torch.zeros((B,), device=device)
    c_grid = torch.arange(3, device=device).view(1, 1, 3)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        # 合法动作：仅聚焦当前有冲突的节点，且新颜色 != 当前颜色
        is_diff_color = c_grid != colors.unsqueeze(-1)              # [B, N, 3]
        in_conf_node = (cur_conf > 0).unsqueeze(-1)                 # [B, N, 1]
        valid_act = (in_conf_node & is_diff_color).reshape(B, A)    # [B, 3N]

        make_3 = cur_conf.unsqueeze(-1).expand(B, N, 3)             # [B, N, 3]
        break_3 = nbr_cnt                                           # [B, N, 3]

        # 严格映射至与 3-SAT & 引理证明完全一致的 7 维通用感觉总线（零任务 ID、零调参！）
        f0 = valid_act.to(torch.float32)
        f1 = torch.clamp(make_3.reshape(B, A) / 4.0, 0.0, 2.5)
        f2 = torch.clamp(break_3.reshape(B, A) / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make_3 - break_3).reshape(B, A) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency.unsqueeze(-1).expand(B, N, 3).reshape(B, A), 0.0, 2.0)
        f5 = (n_conf.to(torch.float32) / float(E)).unsqueeze(1).expand(B, A)
        f6 = stagnation.unsqueeze(1).expand(B, A)

        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)       # [B, 3N, 7]
        logits, h_l_next, h_h_next, se_next, si_next = brain.step(
            x, h_l, h_h, sync_e, sync_i, ablate_slow_hrm=ablate_slow_hrm
        )
        has_valid = valid_act.any(dim=-1, keepdim=True)
        eff_logits = torch.where(valid_act | (~has_valid), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        action = torch.multinomial(probs, num_samples=1).squeeze(-1)  # in 0..3N-1

        node_act = action // 3
        col_act = action % 3

        ch_make = make_3.reshape(B, A).gather(1, action.unsqueeze(1)).squeeze(1)
        ch_break = break_3.reshape(B, A).gather(1, action.unsqueeze(1)).squeeze(1)
        backtracks = backtracks + ((ch_break > ch_make) & active).to(torch.float32)

        # 仅在未解出实例上改色
        b_idx = torch.arange(B, device=device)
        new_colors = colors.clone()
        new_colors[b_idx, node_act] = torch.where(active, col_act, colors[b_idx, node_act])
        colors = new_colors

        mask3 = active.unsqueeze(-1).unsqueeze(-1)
        h_l = torch.where(mask3, h_l_next, h_l)
        h_h = torch.where(mask3, h_h_next, h_h)
        sync_e = torch.where(mask3, se_next, sync_e)
        sync_i = torch.where(mask3, si_next, sync_i)

        node_mask = F.one_hot(node_act, num_classes=N).to(torch.float32) * active.unsqueeze(1).to(torch.float32)
        recency = 0.82 * recency + node_mask

        n_conf, cur_conf, nbr_cnt = graph_color_verifier(colors, edge_u, edge_v)
        improved = n_conf < best_conf
        best_conf = torch.minimum(best_conf, n_conf)
        stagnation = torch.where(improved, 0.35 * stagnation, torch.clamp(0.92 * stagnation + 0.12, 0.0, 2.0))

        newly_solved = active & (n_conf == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

    return {
        "solve_rate": round(float(solved.to(torch.float32).mean().item()), 4),
        "mean_steps_solved": round(float(solve_step[solved].to(torch.float32).mean().item()), 2) if solved.any() else float(max_steps),
        "mean_final_conflicts": round(float(n_conf.to(torch.float32).mean().item()), 3),
        "mean_backtracks": round(float(backtracks.mean().item()), 2),
    }


@torch.no_grad()
def eval_classical_coloring_baselines(
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    max_steps: int,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    B, E = edge_u.shape
    N = n_nodes
    A = N * 3
    device = edge_u.device
    c_grid = torch.arange(3, device=device).view(1, 1, 3)
    results: Dict[str, Dict[str, float]] = {}

    for name in ("GreedyColor", "MinConflicts_p020", "MinConflicts_p040", "ProbColor_cb23"):
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        colors = torch.randint(0, 3, (B, N), generator=gen, device=device)
        n_conf, cur_conf, nbr_cnt = graph_color_verifier(colors, edge_u, edge_v)
        solved = (n_conf == 0)
        solve_step = torch.where(solved, torch.zeros_like(n_conf), torch.full_like(n_conf, max_steps))
        b_idx = torch.arange(B, device=device)

        for t in range(1, max_steps + 1):
            active = ~solved
            if not bool(active.any().item()):
                break

            valid = ((cur_conf > 0).unsqueeze(-1) & (c_grid != colors.unsqueeze(-1))).reshape(B, A)
            make_f = cur_conf.unsqueeze(-1).expand(B, N, 3).reshape(B, A)
            break_f = nbr_cnt.reshape(B, A)
            rand_u = torch.rand((B, A), generator=gen, device=device)

            if name == "GreedyColor":
                gain = torch.where(valid, make_f - break_f + 1e-4 * rand_u, torch.full_like(make_f, -1e6))
                action = gain.argmax(dim=-1)
            elif name in ("MinConflicts_p020", "MinConflicts_p040"):
                p_noise = 0.20 if name.endswith("020") else 0.40
                act_rand = torch.where(valid, rand_u, torch.full_like(rand_u, -1.0)).argmax(dim=-1)
                act_greedy = torch.where(valid, -break_f + 1e-3 * rand_u, torch.full_like(break_f, -1e6)).argmax(dim=-1)
                has_free = (valid & (break_f == 0)).any(dim=-1)
                use_rand = (torch.rand((B,), generator=gen, device=device) < p_noise) & (~has_free)
                action = torch.where(use_rand, act_rand, act_greedy)
            else:
                w = torch.where(valid, torch.pow(1.0 + break_f, -2.3), torch.zeros_like(break_f))
                w_sum = w.sum(dim=-1, keepdim=True)
                probs = torch.where(w_sum > 0, w / w_sum.clamp(min=1e-9), torch.full_like(w, 1.0 / A))
                action = torch.multinomial(probs, num_samples=1).squeeze(-1)

            node_act = action // 3
            col_act = action % 3
            new_colors = colors.clone()
            new_colors[b_idx, node_act] = torch.where(active, col_act, colors[b_idx, node_act])
            colors = new_colors

            n_conf, cur_conf, nbr_cnt = graph_color_verifier(colors, edge_u, edge_v)
            newly_solved = active & (n_conf == 0)
            solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
            solved = solved | newly_solved

        results[name] = {
            "solve_rate": round(float(solved.to(torch.float32).mean().item()), 4),
            "mean_steps_solved": round(float(solve_step[solved].to(torch.float32).mean().item()), 2) if solved.any() else float(max_steps),
            "mean_final_conflicts": round(float(n_conf.to(torch.float32).mean().item()), 3),
        }
    return results


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(root_dir, "results")

    v09_brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    v09_brain.load_state_dict(torch.load(os.path.join(out_dir, "v09_universal_weights.pt"), map_location=device, weights_only=True))
    v09_brain.eval()

    v06_brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    v06_brain.load_state_dict(torch.load(os.path.join(out_dir, "v06_hrm_ctm_weights.pt"), map_location=device, weights_only=True))
    v06_brain.eval()

    torch.manual_seed(42)
    gen0_brain = DaleHRMCTMSATBrain(n_in=7, n_e_l=24, n_i_l=8, n_e_h=12, n_i_h=4, k_ticks=3).to(device)
    gen0_brain.eval()

    assert v09_brain.count_dale_violations() == 0 and v06_brain.count_dale_violations() == 0
    print(f"[evo-mind v1.0 PURE ZERO-SHOT Graph 3-Coloring] Device={device} (ZERO training on Graph Coloring!)", flush=True)

    suites = [
        ("ZeroShot_Graph3Col_N30_E70", 256, 30, 70, 300, 99001),
        ("ZeroShot_Graph3Col_N60_E140", 128, 60, 140, 800, 99002),
        ("ZeroShot_Graph3Col_N100_E233", 128, 100, 233, 1500, 99003),
    ]

    all_res: Dict[str, Any] = {}
    for name, B, N, E, T, seed in suites:
        eu, ev = generate_hard_3colorable_graphs(B, N, E, device, seed=seed)
        baselines = eval_classical_coloring_baselines(eu, ev, N, max_steps=T, seed=seed + 777)

        b_res = {
            "v09_Universal_ZeroShot": rollout_graph3col_brain(v09_brain, eu, ev, N, T, seed=seed + 777, ablate_slow_hrm=False),
            "v09_Ablation_NoSlowHRM": rollout_graph3col_brain(v09_brain, eu, ev, N, T, seed=seed + 777, ablate_slow_hrm=True),
            "v06_SAT_Only_ZeroShot": rollout_graph3col_brain(v06_brain, eu, ev, N, T, seed=seed + 777, ablate_slow_hrm=False),
            "Negative_Gen0_Untrained": rollout_graph3col_brain(gen0_brain, eu, ev, N, T, seed=seed + 777, ablate_slow_hrm=False),
        }
        all_res[name] = {
            "n_instances": B,
            "n_nodes": N,
            "n_edges": E,
            "avg_degree": round(2.0 * E / N, 2),
            "max_steps": T,
            "brain": b_res,
            "baselines": baselines,
        }
        v9 = b_res["v09_Universal_ZeroShot"]
        v6 = b_res["v06_SAT_Only_ZeroShot"]
        print(
            f"\n[{name} avg_deg={2*E/N:.2f}, B={B}, T={T}]\n"
            f"  v09_Universal_ZeroShot : solve={v9['solve_rate']:.4f} (steps={v9['mean_steps_solved']}, bt={v9['mean_backtracks']})\n"
            f"  v09_Ablation_NoSlowHRM : solve={b_res['v09_Ablation_NoSlowHRM']['solve_rate']:.4f}\n"
            f"  v06_SAT_Only_ZeroShot  : solve={v6['solve_rate']:.4f} (steps={v6['mean_steps_solved']})\n"
            f"  Negative_Gen0_Untrain  : solve={b_res['Negative_Gen0_Untrained']['solve_rate']:.4f}\n"
            f"  Baseline_MinConf_p020  : solve={baselines['MinConflicts_p020']['solve_rate']:.4f} (steps={baselines['MinConflicts_p020']['mean_steps_solved']})\n"
            f"  Baseline_MinConf_p040  : solve={baselines['MinConflicts_p040']['solve_rate']:.4f} (steps={baselines['MinConflicts_p040']['mean_steps_solved']})\n"
            f"  Baseline_ProbColor_23  : solve={baselines['ProbColor_cb23']['solve_rate']:.4f} (steps={baselines['ProbColor_cb23']['mean_steps_solved']})\n"
            f"  Baseline_GreedyColor   : solve={baselines['GreedyColor']['solve_rate']:.4f}",
            flush=True,
        )

    payload = {
        "version": "evo-mind v1.0 (PURE ZERO-SHOT 3rd-Domain NP-Complete Graph 3-Coloring Test)",
        "training_steps_on_graph_coloring": 0,
        "dale_violations": v09_brain.count_dale_violations(),
        "wall_s": round(time.time() - t0, 2),
        "results": all_res,
    }
    out_path = os.path.join(out_dir, "v10_zeroshot_graph3col.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path} ({payload['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
