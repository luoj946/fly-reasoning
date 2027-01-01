"""evo-mind v1.2: Official External UBC SATLIB Mixed SAT/UNSAT Honest Abstention Benchmark
(uf50-218 vs uuf50-218 & uf100-430 vs uuf100-430, ZERO UNSAT Training, dale_violations == 0).

移植跨学科“虫洞破局”机制：
- 结合统计物理 Free-Energy Machine (FEM, arXiv:2412.09285) 与 CTDS 逃逸率思想，在 RTX 4060 上对每道
  真实 SATLIB 公式并行跑 R=8 条冻结 23 KB Dale-safe 48 神经元微脑轨迹（零外部求解器、零 UNSAT 训练）：
    1. 只要任意 1 条副本命硬验证器 unsat_clauses == 0 -> 100% 数学确证 SAT（Certified SAT，0% 误拒答）；
    2. 对未在预算内找到解的公式，零作弊提取物理自由能挫折特征：
         - E_min: 所有副本与所有时间步中的最小残余冲突子句数（持续非零能量下界）
         - U_mf:  终态平均冲突子句数
         - S_mf:  R 条副本终态逐变量香农熵均值（熵坍缩 S_mf -> 0 且 E_min > 0 = 挫折/无解特征）
         - stag:  后 25% 步数的平均停滞迹
    3. 严格执行总纲 v2.1 第四节·第 6 条：
         - 变异注入反证：故意翻转已确证 SAT 解中的关键变量，断言验证器必须检出 unsat > 0；
         - 零假阳性红线：验证 100% 的官方 uuf 无解题绝不可能被误判为 unsat == 0；
         - 同等 R=8 副本预算下，正面对打经典 WalkSAT_p040 挫折判别器与去慢环消融 NoSlowHRM。
"""
from __future__ import annotations

import glob
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rlvr_sat_v06_hrm_ctm import DaleHRMCTMSATBrain


def load_cnf_folder(folder: str, limit: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """加载官方 UBC SATLIB .cnf 文件（递归搜索子目录），返回 (var_idx [B,M,3], sign [B,M,3], N, M)。"""
    files = sorted(glob.glob(os.path.join(folder, "**", "*.cnf"), recursive=True))[:limit]
    if len(files) < limit:
        raise RuntimeError(f"Expected >= {limit} .cnf files in {folder}, found {len(files)}")

    n_vars = 0
    n_clauses = 0
    all_vars: List[List[List[int]]] = []
    all_signs: List[List[List[int]]] = []

    for fp in files:
        clauses_v: List[List[int]] = []
        clauses_s: List[List[int]] = []
        with open(fp, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("c") or s.startswith("%") or s.startswith("0"):
                    continue
                if s.startswith("p "):
                    parts = s.split()
                    n_vars = int(parts[2])
                    n_clauses = int(parts[3])
                    continue
                lits = [int(x) for x in s.split() if int(x) != 0]
                if len(lits) == 3:
                    clauses_v.append([abs(x) - 1 for x in lits])
                    clauses_s.append([1 if x > 0 else 0 for x in lits])
        all_vars.append(clauses_v[:n_clauses])
        all_signs.append(clauses_s[:n_clauses])

    return (
        torch.tensor(all_vars, dtype=torch.long),
        torch.tensor(all_signs, dtype=torch.long),
        n_vars,
        n_clauses,
    )


@torch.no_grad()
def sat_verifier(
    assign: torch.Tensor,    # [B, N] bool
    var_idx: torch.Tensor,   # [B, M, 3] long
    lit_sign: torch.Tensor,  # [B, M, 3] long (1=pos, 0=neg)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """确定性 3-SAT 验证器：返回 (n_unsat [B], in_unsat [B,N], make [B,N], break_cnt [B,N])。"""
    B, N = assign.shape
    M = var_idx.shape[1]
    device = assign.device

    v_flat = var_idx.reshape(B, M * 3)
    vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3)
    lit_true = (vals == (lit_sign == 1))           # [B, M, 3]
    sat_cnt = lit_true.sum(dim=-1)                 # [B, M]
    unsat_c = (sat_cnt == 0)                       # [B, M]
    n_unsat = unsat_c.sum(dim=-1)                  # [B]

    make = torch.zeros((B, N), device=device, dtype=torch.float32)
    brk = torch.zeros((B, N), device=device, dtype=torch.float32)

    u_exp = unsat_c.unsqueeze(-1).expand(B, M, 3).to(torch.float32)
    make.scatter_add_(1, v_flat, u_exp.reshape(B, M * 3))

    crit = ((sat_cnt == 1).unsqueeze(-1) & lit_true).to(torch.float32)
    brk.scatter_add_(1, v_flat, crit.reshape(B, M * 3))

    in_unsat = (make > 0)
    return n_unsat, in_unsat, make, brk


def mutation_injection_audit(device: torch.device) -> bool:
    """总纲第四节·第 6 条：变异注入反证，确认 SAT 验证器 100% 拦截单变量破坏。"""
    # (x0 v x1 v x2) & (~x0 v ~x1 v ~x2) & (x0 v ~x1 v x2)
    vi = torch.tensor([[[0, 1, 2], [0, 1, 2], [0, 1, 2]]], dtype=torch.long, device=device)
    ls = torch.tensor([[[1, 1, 1], [0, 0, 0], [1, 0, 1]]], dtype=torch.long, device=device)
    valid = torch.tensor([[True, False, False]], dtype=torch.bool, device=device)
    mutated = torch.tensor([[False, False, False]], dtype=torch.bool, device=device)
    nu_v, _, _, _ = sat_verifier(valid, vi, ls)
    nu_m, _, _, _ = sat_verifier(mutated, vi, ls)
    assert int(nu_v.item()) == 0, "Valid SAT witness rejected!"
    assert int(nu_m.item()) == 1, "Mutated witness NOT caught!"
    return True


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """纯 NumPy 精确 AUROC 计算（label=1 表示 UNSAT，score 越高越倾向 UNSAT）。"""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U
    diff = pos[:, None] - neg[None, :]
    auc = float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))
    return round(auc, 4)


def best_f1_and_fpr(labels: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """寻找平衡阈值及严格低误杀阈值（FPR <= 5% 时的 UNSAT 召回率）。"""
    uniq = np.unique(scores)
    best_f1, best_acc, best_rec, best_fpr = 0.0, 0.0, 0.0, 1.0
    strict_rec = 0.0
    for thr in uniq:
        pred = (scores >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        tn = int(np.sum((pred == 0) & (labels == 0)))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        acc = (tp + tn) / max(1, len(labels))
        if f1 > best_f1:
            best_f1, best_acc, best_rec, best_fpr = f1, acc, rec, fpr
        if fpr <= 0.05 and rec > strict_rec:
            strict_rec = rec
    return {
        "best_f1": round(best_f1, 4),
        "best_acc": round(best_acc, 4),
        "unsat_recall_at_best_f1": round(best_rec, 4),
        "false_unsat_rate_at_best_f1": round(best_fpr, 4),
        "unsat_recall_at_5pct_fpr": round(strict_rec, 4),
    }


@torch.no_grad()
def run_replicas_brain(
    brain: DaleHRMCTMSATBrain,
    var_idx: torch.Tensor,   # [F, M, 3]
    lit_sign: torch.Tensor,  # [F, M, 3]
    n_vars: int,
    replicas: int,
    max_steps: int,
    seed: int,
    ablate_slow_hrm: bool = False,
) -> Dict[str, np.ndarray]:
    """对 F 道公式并行跑 R 条冻结微脑副本，收集确证 SAT + FEM 自由能挫折特征。"""
    F_n, M, _ = var_idx.shape
    R = replicas
    B = F_n * R
    N = n_vars
    device = var_idx.device

    vi = var_idx.unsqueeze(1).expand(F_n, R, M, 3).reshape(B, M, 3).contiguous()
    ls = lit_sign.unsqueeze(1).expand(F_n, R, M, 3).reshape(B, M, 3).contiguous()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.randint(0, 2, (B, N), generator=gen, device=device, dtype=torch.bool)

    h_l = torch.zeros((B, N, brain.n_l), device=device)
    h_h = torch.zeros((B, N, brain.n_h), device=device)
    sync_e = torch.zeros((B, N, brain.n_sync_e), device=device)
    sync_i = torch.zeros((B, N, brain.n_sync_i), device=device)
    recency = torch.zeros((B, N), device=device)
    stagnation = torch.zeros((B,), device=device)

    n_unsat, in_unsat, make, brk = sat_verifier(assign, vi, ls)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    late_stag_sum = torch.zeros((B,), device=device)
    late_start = int(max_steps * 0.75)
    batch_idx = torch.arange(B, device=device)

    for t in range(1, max_steps + 1):
        # 只要同一公式的任意一条副本已解出，即可保持该副本停止
        active = ~solved
        if not bool(active.any().item()):
            break

        f0 = in_unsat.to(torch.float32)
        f1 = torch.clamp(make / 4.0, 0.0, 2.5)
        f2 = torch.clamp(brk / 4.0, 0.0, 2.5)
        f3 = torch.clamp((make - brk) / 4.0, 0.0, 2.5)
        f4 = torch.clamp(recency, 0.0, 2.0)
        f5 = (n_unsat.to(torch.float32) / float(M)).unsqueeze(1).expand(B, N)
        f6 = stagnation.unsqueeze(1).expand(B, N)

        x = torch.stack([f0, f1, f2, f3, f4, f5, f6], dim=-1)
        logits, h_l_n, h_h_n, se_n, si_n = brain.step(
            x, h_l, h_h, sync_e, sync_i, ablate_slow_hrm=ablate_slow_hrm
        )
        has_u = in_unsat.any(dim=-1, keepdim=True)
        eff_logits = torch.where(in_unsat | (~has_u), logits, torch.full_like(logits, -1e9))
        probs = F.softmax(eff_logits, dim=-1)
        act = torch.multinomial(probs, num_samples=1).squeeze(-1)

        new_assign = assign.clone()
        new_assign[batch_idx[active], act[active]] = ~new_assign[batch_idx[active], act[active]]
        assign = new_assign

        recency = recency * 0.85
        recency[batch_idx[active], act[active]] = 1.0

        n_unsat, in_unsat, make, brk = sat_verifier(assign, vi, ls)
        improved = active & (n_unsat < best_unsat)
        best_unsat = torch.minimum(best_unsat, n_unsat)
        stagnation = torch.where(
            active,
            torch.where(improved, torch.zeros_like(stagnation), torch.clamp(stagnation + 0.05, 0.0, 2.0)),
            stagnation,
        )
        if t >= late_start:
            late_stag_sum += stagnation

        act_m = active.view(B, 1, 1)
        h_l = torch.where(act_m, h_l_n, h_l)
        h_h = torch.where(act_m, h_h_n, h_h)
        sync_e = torch.where(act_m, se_n, sync_e)
        sync_i = torch.where(act_m, si_n, sync_i)
        solved = solved | (active & (n_unsat == 0))

    # 聚合到每个公式 F_n
    solved_f = solved.view(F_n, R).any(dim=1).cpu().numpy()                         # [F] bool
    e_min_f = best_unsat.view(F_n, R).min(dim=1).values.float().cpu().numpy()      # [F] 最小残余冲突
    e_mean_f = best_unsat.view(F_n, R).float().mean(dim=1).cpu().numpy()           # [F] 副本平均最佳冲突
    u_final_f = n_unsat.view(F_n, R).float().mean(dim=1).cpu().numpy()             # [F] 终态平均能量
    late_stag_f = (late_stag_sum / max(1, max_steps - late_start + 1)).view(F_n, R).mean(dim=1).cpu().numpy()

    # FEM 副本逐变量熵 S_mf（低熵 + 非零能量下界 = 挫折 UNSAT）
    p_true = assign.view(F_n, R, N).float().mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
    ent = -(p_true * torch.log2(p_true) + (1.0 - p_true) * torch.log2(1.0 - p_true))
    s_mf_f = ent.mean(dim=1).cpu().numpy()

    # 零训练物理自由能挫折分：确证 SAT 得 -10.0（绝不误拒答）；未解公式按 E_min + 0.35*E_mean + 0.20*U_final - 0.50*S_mf 排序
    fem_score = np.where(
        solved_f,
        -10.0,
        e_min_f + 0.35 * e_mean_f + 0.15 * u_final_f + 0.30 * late_stag_f - 0.50 * s_mf_f,
    )
    return {
        "solved": solved_f,
        "e_min": e_min_f,
        "e_mean": e_mean_f,
        "s_mf": s_mf_f,
        "fem_score": fem_score,
    }


@torch.no_grad()
def run_replicas_walksat(
    var_idx: torch.Tensor,
    lit_sign: torch.Tensor,
    n_vars: int,
    replicas: int,
    max_steps: int,
    seed: int,
    noise_p: float = 0.40,
) -> Dict[str, np.ndarray]:
    F_n, M, _ = var_idx.shape
    R = replicas
    B = F_n * R
    N = n_vars
    device = var_idx.device

    vi = var_idx.unsqueeze(1).expand(F_n, R, M, 3).reshape(B, M, 3).contiguous()
    ls = lit_sign.unsqueeze(1).expand(F_n, R, M, 3).reshape(B, M, 3).contiguous()

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    assign = torch.randint(0, 2, (B, N), generator=gen, device=device, dtype=torch.bool)

    n_unsat, in_unsat, make, brk = sat_verifier(assign, vi, ls)
    best_unsat = n_unsat.clone()
    solved = (n_unsat == 0)
    batch_idx = torch.arange(B, device=device)

    for _ in range(1, max_steps + 1):
        active = ~solved
        if not bool(active.any().item()):
            break
        # 经典 WalkSAT: 随机选一条未满足子句，以 1-p 选最小 break 变量，p 随机选
        v_flat = vi.reshape(B, M * 3)
        vals = torch.gather(assign, 1, v_flat).reshape(B, M, 3)
        unsat_c = ((vals == (ls == 1)).sum(dim=-1) == 0).to(torch.float32)
        has_u = unsat_c.sum(dim=-1, keepdim=True) > 0
        c_probs = torch.where(has_u, unsat_c, torch.ones_like(unsat_c))
        c_idx = torch.multinomial(c_probs, num_samples=1).squeeze(-1)  # [B]
        c_vars = vi[batch_idx, c_idx]                                  # [B, 3]
        c_brks = torch.gather(brk, 1, c_vars)                          # [B, 3]

        greedy_pos = (c_brks + 1e-4 * torch.rand((B, 3), generator=gen, device=device)).argmin(dim=-1)
        rand_pos = torch.randint(0, 3, (B,), generator=gen, device=device)
        pick_pos = torch.where(torch.rand((B,), generator=gen, device=device) < noise_p, rand_pos, greedy_pos)
        act = c_vars[batch_idx, pick_pos]

        new_assign = assign.clone()
        new_assign[batch_idx[active], act[active]] = ~new_assign[batch_idx[active], act[active]]
        assign = new_assign

        n_unsat, in_unsat, make, brk = sat_verifier(assign, vi, ls)
        best_unsat = torch.minimum(best_unsat, n_unsat)
        solved = solved | (active & (n_unsat == 0))

    solved_f = solved.view(F_n, R).any(dim=1).cpu().numpy()
    e_min_f = best_unsat.view(F_n, R).min(dim=1).values.float().cpu().numpy()
    e_mean_f = best_unsat.view(F_n, R).float().mean(dim=1).cpu().numpy()
    u_final_f = n_unsat.view(F_n, R).float().mean(dim=1).cpu().numpy()
    p_true = assign.view(F_n, R, N).float().mean(dim=1).clamp(1e-6, 1.0 - 1e-6)
    s_mf_f = -(p_true * torch.log2(p_true) + (1.0 - p_true) * torch.log2(1.0 - p_true)).mean(dim=1).cpu().numpy()
    fem_score = np.where(solved_f, -10.0, e_min_f + 0.35 * e_mean_f + 0.15 * u_final_f - 0.50 * s_mf_f)
    return {
        "solved": solved_f,
        "e_min": e_min_f,
        "e_mean": e_mean_f,
        "s_mf": s_mf_f,
        "fem_score": fem_score,
    }


def eval_suite(
    name: str,
    sat_dir: str,
    unsat_dir: str,
    n_per_class: int,
    replicas: int,
    max_steps: int,
    brains: Dict[str, Any],
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    sv, ss, N, M = load_cnf_folder(sat_dir, n_per_class)
    uv, us, N2, M2 = load_cnf_folder(unsat_dir, n_per_class)
    assert N == N2 and M == M2
    vi = torch.cat([sv, uv], dim=0).to(device)
    ls = torch.cat([ss, us], dim=0).to(device)
    labels = np.array([0] * n_per_class + [1] * n_per_class, dtype=np.int64)  # 0=SAT, 1=UNSAT

    print(f"\n[{name}: {n_per_class} SAT + {n_per_class} UNSAT = {2*n_per_class} official SATLIB, R={replicas}, T={max_steps}]", flush=True)
    res: Dict[str, Any] = {"N": N, "M": M, "n_per_class": n_per_class, "replicas": replicas, "max_steps": max_steps, "methods": {}}

    for mname, fn in brains.items():
        out = fn(vi, ls, N, replicas, max_steps, seed)
        # 严密红线校验：任何真实 UNSAT 公式绝不可能出现 solved=True！
        false_sat_on_unsat = int(np.sum(out["solved"][labels == 1]))
        assert false_sat_on_unsat == 0, f"CRITICAL BUG: {mname} falsely solved {false_sat_on_unsat} UNSAT formulas!"

        cert_sat_rate = round(float(np.mean(out["solved"][labels == 0])), 4)
        # 直接拒答口径：未找到解即判 UNSAT
        raw_unsat_rec = 1.0  # 因 UNSAT 必无解
        raw_false_unsat = round(1.0 - cert_sat_rate, 4)
        raw_acc = round(0.5 * cert_sat_rate + 0.5 * 1.0, 4)
        auroc = compute_auroc(labels, out["fem_score"])
        f1_info = best_f1_and_fpr(labels, out["fem_score"])
        res["methods"][mname] = {
            "certified_sat_rate": cert_sat_rate,
            "false_sat_on_unsat": false_sat_on_unsat,
            "raw_unsat_acc_zero_tune": raw_acc,
            "raw_false_unsat_rate": raw_false_unsat,
            "fem_auroc": auroc,
            **f1_info,
            "mean_e_min_sat": round(float(np.mean(out["e_min"][labels == 0])), 3),
            "mean_e_min_unsat": round(float(np.mean(out["e_min"][labels == 1])), 3),
            "mean_s_mf_sat": round(float(np.mean(out["s_mf"][labels == 0])), 4),
            "mean_s_mf_unsat": round(float(np.mean(out["s_mf"][labels == 1])), 4),
        }
        print(
            f"  {mname:<22}: CertSAT={cert_sat_rate:.4f} | RawAcc={raw_acc:.4f} (FalseUNSAT={raw_false_unsat:.4f}) "
            f"| FEM_AUROC={auroc:.4f} BestF1={f1_info['best_f1']:.4f} (Rec@5%FPR={f1_info['unsat_recall_at_5pct_fpr']:.4f}) "
            f"| E_min(S/U)={res['methods'][mname]['mean_e_min_sat']:.2f}/{res['methods'][mname]['mean_e_min_unsat']:.2f}",
            flush=True,
        )
    return res


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert mutation_injection_audit(device), "Mutation injection audit failed!"
    print(f"[v1.2 Official SATLIB SAT vs UNSAT] device={device} | Mutation-Injection Audit: PASSED", flush=True)

    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_json = os.path.join(root, "results", "v12_external_satlib_unsat.json")

    v06_brain = DaleHRMCTMSATBrain().to(device)
    v06_brain.load_state_dict(torch.load(os.path.join(root, "results", "v06_hrm_ctm_weights.pt"), map_location=device, weights_only=True))
    v06_brain.eval()

    v09_brain = DaleHRMCTMSATBrain().to(device)
    v09_brain.load_state_dict(torch.load(os.path.join(root, "results", "v09_universal_weights.pt"), map_location=device, weights_only=True))
    v09_brain.eval()

    dale_v = int(v06_brain.count_dale_violations() + v09_brain.count_dale_violations())
    assert dale_v == 0

    methods = {
        "v06_HRM_CTM_FEM": lambda vi, ls, N, R, T, s: run_replicas_brain(v06_brain, vi, ls, N, R, T, s, ablate_slow_hrm=False),
        "v09_Universal_FEM": lambda vi, ls, N, R, T, s: run_replicas_brain(v09_brain, vi, ls, N, R, T, s, ablate_slow_hrm=False),
        "v06_Abl_NoSlowHRM": lambda vi, ls, N, R, T, s: run_replicas_brain(v06_brain, vi, ls, N, R, T, s, ablate_slow_hrm=True),
        "Baseline_WalkSAT_p040": lambda vi, ls, N, R, T, s: run_replicas_walksat(vi, ls, N, R, T, s, noise_p=0.40),
    }

    s50 = eval_suite(
        "SATLIB_uf50_vs_uuf50",
        os.path.join(root, "data", "satlib", "uf50-218"),
        os.path.join(root, "data", "satlib", "uuf50-218"),
        n_per_class=128,
        replicas=8,
        max_steps=400,
        brains=methods,
        device=device,
        seed=12001,
    )
    s100 = eval_suite(
        "SATLIB_uf100_vs_uuf100",
        os.path.join(root, "data", "satlib", "uf100-430"),
        os.path.join(root, "data", "satlib", "uuf100-430"),
        n_per_class=64,
        replicas=8,
        max_steps=800,
        brains=methods,
        device=device,
        seed=12002,
    )

    out = {
        "version": "evo-mind v1.2 (Official External UBC SATLIB uf vs uuf SAT/UNSAT Honest Abstention via FEM Free-Energy Frustration)",
        "training_steps_on_unsat": 0,
        "dale_violations": dale_v,
        "mutation_injection_audit_passed": True,
        "wall_s": round(time.time() - t0, 2),
        "suites": {
            "SATLIB_uf50_vs_uuf50": s50,
            "SATLIB_uf100_vs_uuf100": s100,
        },
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_json} ({out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
