"""evo-mind v1.1: Official External Third-Party Benchmark — DIMACS COLOR02 Real .col Graph k-Coloring
(PURE ZERO-SHOT: 0 Training Steps on Graph Coloring, Frozen 23 KB Dale-Safe Weights, dale_violations == 0).

严格遵循总纲 v2.1 第四节·第 6 条（外部真源 + 变异注入防作弊审计）：
1. 外部真源：15 张人类运筹学界标准 DIMACS COLOR02 真实 `.col` 图（myciel3..5, queen5_5..8_8,
   anna, david, huck, jean, games120, miles250, le450_5a/5b），均以其公认精确色数 k = χ(G) 严格考核
   （严格要求 conflicts == 0 才算合法着色，彻底杜绝 2026 OpenReview 揭露的“带冲突伪着色”作弊口径）。
2. 变异注入反证：开跑前主动破坏合法着色（制造 1 条同色冲突边），硬断言确定性验证器必须检出冲突 > 0。
3. 零样本冻结权重对比：v06_SAT_Only (23 KB)、v09_Universal (23 KB)、v09_Ablation_NoSlowHRM、
   Negative_Gen0_Untrained vs 经典基线 DSATUR / MinConflicts_p020 / ProbColor_cb23。
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain

# 公认 DIMACS COLOR02 精确色数 χ(G)
DIMACS_SUITE: List[Tuple[str, int, int]] = [
    # (filename, chi(G), max_steps)
    ("myciel3.col", 4, 300),
    ("myciel4.col", 5, 400),
    ("myciel5.col", 6, 500),
    ("queen5_5.col", 5, 500),
    ("queen6_6.col", 7, 600),
    ("queen7_7.col", 7, 800),
    ("queen8_8.col", 9, 1000),
    ("jean.col", 10, 500),
    ("huck.col", 11, 500),
    ("david.col", 11, 500),
    ("anna.col", 11, 600),
    ("games120.col", 9, 600),
    ("miles250.col", 8, 600),
    ("le450_5a.col", 5, 1000),
    ("le450_5b.col", 5, 1000),
]


def load_dimacs_col(path: str) -> Tuple[int, List[Tuple[int, int]]]:
    n_nodes = 0
    edge_set = set()
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("c"):
                continue
            parts = line.split()
            if parts[0] == "p" and len(parts) >= 4:
                n_nodes = int(parts[2])
            elif parts[0] == "e" and len(parts) >= 3:
                u = int(parts[1]) - 1
                v = int(parts[2]) - 1
                if u != v:
                    a, b = (u, v) if u < v else (v, u)
                    edge_set.add((a, b))
                    n_nodes = max(n_nodes, b + 1)
    edges = sorted(edge_set)
    return n_nodes, edges


@torch.no_grad()
def graph_kcolor_verifier(
    colors: torch.Tensor,   # [B, N] long in 0..K-1
    edge_u: torch.Tensor,   # [B, E] long
    edge_v: torch.Tensor,   # [B, E] long
    k_colors: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N = colors.shape
    E = edge_u.shape[1]
    device = colors.device

    cu = torch.gather(colors, 1, edge_u)
    cv = torch.gather(colors, 1, edge_v)
    n_conf_edges = (cu == cv).sum(dim=-1)

    nbr_cnt = torch.zeros((B, N, k_colors), device=device, dtype=torch.float32)
    one_v = F.one_hot(cv, num_classes=k_colors).to(torch.float32)
    one_u = F.one_hot(cu, num_classes=k_colors).to(torch.float32)
    nbr_cnt.scatter_add_(1, edge_u.unsqueeze(-1).expand(B, E, k_colors), one_v)
    nbr_cnt.scatter_add_(1, edge_v.unsqueeze(-1).expand(B, E, k_colors), one_u)

    cur_node_conf = torch.gather(nbr_cnt, 2, colors.unsqueeze(-1)).squeeze(-1)
    return n_conf_edges, cur_node_conf, nbr_cnt


def dsatur_baseline(n_nodes: int, edges: List[Tuple[int, int]], k_target: int) -> Dict[str, Any]:
    """经典确定性 DSATUR 图着色启发式算法。"""
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    deg = [len(adj[i]) for i in range(n_nodes)]
    color = [-1] * n_nodes
    sat_sets: List[set] = [set() for _ in range(n_nodes)]

    for _ in range(n_nodes):
        best_v = -1
        best_key = (-1, -1)
        for v in range(n_nodes):
            if color[v] == -1:
                key = (len(sat_sets[v]), deg[v])
                if key > best_key:
                    best_key = key
                    best_v = v
        used = sat_sets[best_v]
        c = 0
        while c in used:
            c += 1
        color[best_v] = c
        for nb in adj[best_v]:
            if color[nb] == -1:
                sat_sets[nb].add(c)

    n_used = max(color) + 1 if color else 0
    # 严格复核无冲突
    conf = sum(1 for u, v in edges if color[u] == color[v])
    assert conf == 0
    return {"colors_used": n_used, "solved_at_chi": bool(n_used <= k_target)}


def mutation_injection_audit(device: torch.device) -> bool:
    """总纲第四节·第 6 条：变异注入反证，确认验证器严格拦截任何 1 条同色冲突边。"""
    # K3 三角形：合法 3-着色 [0, 1, 2] -> 注入变异 [0, 0, 2]
    eu = torch.tensor([[0, 1, 0]], dtype=torch.long, device=device)
    ev = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
    valid_c = torch.tensor([[0, 1, 2]], dtype=torch.long, device=device)
    mutated_c = torch.tensor([[0, 0, 2]], dtype=torch.long, device=device)
    n_valid, _, _ = graph_kcolor_verifier(valid_c, eu, ev, 3)
    n_mut, _, _ = graph_kcolor_verifier(mutated_c, eu, ev, 3)
    assert int(n_valid.item()) == 0, "Valid coloring falsely rejected!"
    assert int(n_mut.item()) == 1, "Mutation injection NOT caught by verifier!"
    return True


@torch.no_grad()
def rollout_kcolor_brain(
    brain: DaleHRMCTMSATBrain,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    k_colors: int,
    max_steps: int,
    seed: int = 0,
    ablate_slow_hrm: bool = False,
) -> Dict[str, Any]:
    B, E = edge_u.shape
    N = n_nodes
    K = k_colors
    A = N * K
    device = edge_u.device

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
        logits, h_l_next, h_h_next, se_next, si_next = brain.step(
            x, h_l, h_h, sync_e, sync_i, ablate_slow_hrm=ablate_slow_hrm
        )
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
        "mean_steps_solved": round(float(solve_step[solved].float().mean().item()), 2) if solved.any() else float(max_steps),
    }


@torch.no_grad()
def rollout_kcolor_baseline(
    mode: str,
    edge_u: torch.Tensor,
    edge_v: torch.Tensor,
    n_nodes: int,
    k_colors: int,
    max_steps: int,
    seed: int = 0,
    noise_p: float = 0.20,
    cb: float = 2.3,
) -> Dict[str, Any]:
    B, E = edge_u.shape
    N = n_nodes
    K = k_colors
    device = edge_u.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    colors = torch.randint(0, K, (B, N), generator=gen, device=device)

    n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
    best_conf = n_conf.clone()
    solved = (n_conf == 0)
    solve_step = torch.where(solved, torch.zeros_like(n_conf), torch.full_like(n_conf, max_steps))
    c_grid = torch.arange(K, device=device).view(1, 1, K)
    batch_idx = torch.arange(B, device=device)

    for t in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break

        # 随机选一个冲突节点
        conf_mask = (cur_conf > 0).to(torch.float32)
        has_conf = conf_mask.sum(dim=-1, keepdim=True) > 0
        node_probs = torch.where(has_conf, conf_mask, torch.ones_like(conf_mask))
        node_act = torch.multinomial(node_probs, num_samples=1).squeeze(-1)  # [B]

        # 取出该节点各候选色冲突数
        node_nbr = nbr_cnt[batch_idx, node_act]  # [B, K]
        cur_c = colors[batch_idx, node_act]      # [B]
        diff_mask = torch.arange(K, device=device).view(1, K) != cur_c.unsqueeze(1)

        if mode == "minconf":
            # 以 1-noise_p 选最小冲突色，noise_p 随机选其他色
            rand_u = torch.rand((B,), generator=gen, device=device)
            scores = torch.where(diff_mask, -node_nbr + 1e-4 * torch.rand((B, K), generator=gen, device=device), torch.full_like(node_nbr, -1e9))
            greedy_c = scores.argmax(dim=-1)
            rand_c = torch.multinomial(diff_mask.to(torch.float32), num_samples=1).squeeze(-1)
            col_act = torch.where(rand_u < noise_p, rand_c, greedy_c)
        elif mode == "probcolor":
            weights = torch.pow(node_nbr + 1.0, -cb)
            weights = torch.where(diff_mask, weights, torch.zeros_like(weights))
            col_act = torch.multinomial(weights + 1e-12, num_samples=1).squeeze(-1)
        else:
            raise ValueError(mode)

        new_colors = colors.clone()
        new_colors[batch_idx[active], node_act[active]] = col_act[active]
        colors = new_colors

        n_conf, cur_conf, nbr_cnt = graph_kcolor_verifier(colors, edge_u, edge_v, K)
        best_conf = torch.minimum(best_conf, n_conf)
        newly_solved = active & (n_conf == 0)
        solve_step = torch.where(newly_solved, torch.full_like(solve_step, t), solve_step)
        solved = solved | newly_solved

    return {
        "solve_rate": round(float(solved.float().mean().item()), 4),
        "any_solved": bool(solved.any().item()),
        "min_conflicts": int(best_conf.min().item()),
        "mean_best_conflicts": round(float(best_conf.float().mean().item()), 3),
        "mean_steps_solved": round(float(solve_step[solved].float().mean().item()), 2) if solved.any() else float(max_steps),
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert mutation_injection_audit(device), "Mutation injection audit failed!"
    print(f"[v1.1 DIMACS COLOR02] device={device} | Mutation-Injection Audit: PASSED", flush=True)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    col_dir = os.path.join(root, "data", "dimacs_color")
    out_json = os.path.join(root, "results", "v11_external_dimacs_color.json")

    v06_brain = DaleHRMCTMSATBrain().to(device)
    v06_brain.load_state_dict(torch.load(os.path.join(root, "results", "v06_hrm_ctm_weights.pt"), map_location=device, weights_only=True))
    v06_brain.eval()

    v09_brain = DaleHRMCTMSATBrain().to(device)
    v09_brain.load_state_dict(torch.load(os.path.join(root, "results", "v09_universal_weights.pt"), map_location=device, weights_only=True))
    v09_brain.eval()

    gen0_brain = DaleHRMCTMSATBrain().to(device)
    gen0_brain.eval()

    dale_v = int(v06_brain.count_dale_violations() + v09_brain.count_dale_violations())
    assert dale_v == 0, f"Dale violations detected: {dale_v}"

    B = 32  # 32 并行随机起点
    records: List[Dict[str, Any]] = []
    solved_counts = {k: 0 for k in ("v06_SAT_Only", "v09_Universal", "v09_NoSlowHRM", "Gen0", "DSATUR", "MinConf_p020", "ProbColor_cb23")}
    rate_sums = {k: 0.0 for k in ("v06_SAT_Only", "v09_Universal", "v09_NoSlowHRM", "Gen0", "MinConf_p020", "ProbColor_cb23")}

    for idx, (fname, chi, max_steps) in enumerate(DIMACS_SUITE):
        fpath = os.path.join(col_dir, fname)
        if not os.path.exists(fpath):
            continue
        n_nodes, edges = load_dimacs_col(fpath)
        if not edges:
            continue
        eu_1 = torch.tensor([e[0] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B, -1).contiguous()
        ev_1 = torch.tensor([e[1] for e in edges], dtype=torch.long, device=device).unsqueeze(0).expand(B, -1).contiguous()
        seed = 11000 + idx

        ds = dsatur_baseline(n_nodes, edges, chi)
        r_v06 = rollout_kcolor_brain(v06_brain, eu_1, ev_1, n_nodes, chi, max_steps, seed=seed)
        r_v09 = rollout_kcolor_brain(v09_brain, eu_1, ev_1, n_nodes, chi, max_steps, seed=seed)
        r_abl = rollout_kcolor_brain(v09_brain, eu_1, ev_1, n_nodes, chi, max_steps, seed=seed, ablate_slow_hrm=True)
        r_g0 = rollout_kcolor_brain(gen0_brain, eu_1, ev_1, n_nodes, chi, max_steps, seed=seed)
        r_mc = rollout_kcolor_baseline("minconf", eu_1, ev_1, n_nodes, chi, max_steps, seed=seed, noise_p=0.20)
        r_pc = rollout_kcolor_baseline("probcolor", eu_1, ev_1, n_nodes, chi, max_steps, seed=seed, cb=2.3)

        solved_counts["v06_SAT_Only"] += int(r_v06["any_solved"])
        solved_counts["v09_Universal"] += int(r_v09["any_solved"])
        solved_counts["v09_NoSlowHRM"] += int(r_abl["any_solved"])
        solved_counts["Gen0"] += int(r_g0["any_solved"])
        solved_counts["DSATUR"] += int(ds["solved_at_chi"])
        solved_counts["MinConf_p020"] += int(r_mc["any_solved"])
        solved_counts["ProbColor_cb23"] += int(r_pc["any_solved"])

        for k, r in (("v06_SAT_Only", r_v06), ("v09_Universal", r_v09), ("v09_NoSlowHRM", r_abl), ("Gen0", r_g0), ("MinConf_p020", r_mc), ("ProbColor_cb23", r_pc)):
            rate_sums[k] += r["solve_rate"]

        rec = {
            "graph": fname,
            "V": n_nodes,
            "E": len(edges),
            "chi": chi,
            "max_steps": max_steps,
            "DSATUR": ds,
            "v06_SAT_Only": r_v06,
            "v09_Universal": r_v09,
            "v09_NoSlowHRM": r_abl,
            "Gen0": r_g0,
            "MinConf_p020": r_mc,
            "ProbColor_cb23": r_pc,
        }
        records.append(rec)
        print(
            f"[{fname:<13} V={n_nodes:3d} E={len(edges):4d} chi={chi:2d}] "
            f"v06={r_v06['solve_rate']:.2f}(minE={r_v06['min_conflicts']}) "
            f"v09={r_v09['solve_rate']:.2f}(minE={r_v09['min_conflicts']}) "
            f"NoSlow={r_abl['solve_rate']:.2f} Gen0={r_g0['solve_rate']:.2f} | "
            f"DSATUR={ds['colors_used']}({'OK' if ds['solved_at_chi'] else 'NO'}) "
            f"MinConf={r_mc['solve_rate']:.2f}(minE={r_mc['min_conflicts']}) "
            f"ProbCol={r_pc['solve_rate']:.2f}(minE={r_pc['min_conflicts']})",
            flush=True,
        )

    n_g = len(records)
    mean_rates = {k: round(v / max(1, n_g), 4) for k, v in rate_sums.items()}
    print(f"\n[SUMMARY {n_g} Official DIMACS COLOR02 Graphs (0 training steps, strict conflicts==0)]", flush=True)
    print(f"  Graphs Solved (out of {n_g}): {solved_counts}", flush=True)
    print(f"  Mean Solve Rate (B={B} restarts): {mean_rates}", flush=True)

    out = {
        "version": "evo-mind v1.1 (Official External DIMACS COLOR02 Zero-Shot k-Coloring)",
        "training_steps_on_graph_coloring": 0,
        "dale_violations": dale_v,
        "mutation_injection_audit_passed": True,
        "restarts_B": B,
        "wall_s": round(time.time() - t0, 2),
        "solved_graphs_out_of_n": solved_counts,
        "mean_solve_rate": mean_rates,
        "instances": records,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_json} ({out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
