"""v0.10 验收脚本：外部不可控随机基准 — 三臂概率反转学习（PRL-3, p=0.80/0.20）。

在 100% 只读 166k FlyWire 连接组（`weights.npz` MD5 不变）与零规则（`rules=[]`, `watchdogs=[]`）
条件下，仅挂载 3 条严格 Dale-safe E→E 边（`P90.S0 -> P93.SetA/B/C`，初始权重完全对称 `[5.0, 5.0, 5.0]`），
利用相位 PPL1 温和厌恶 LTD + 相位 PAM 惩罚豁免奖赏 LTP（Punishment-Omission LTP）+ 连续 OU 突触电导涨落
与局域 GABAergic 侧抑制，直接在 90 试次（3 块 × 30 试次，2 次静默反转）外部随机环境中与 4 个经典外部算法
（Random / WSLS / Q-Learning / Bayesian HMM Oracle）在完全相同的锁定随机奖惩矩阵上同台对比。

验收矩阵（P0–P3）：
  - P0: 零规则与完整性门禁（MD5 不变、`rules=0`、`watchdogs=0`、`3` 边 `≤ 256`、对称初值、Dale 违规 `0`）
  - P1: Held-out 3 臂轮换平衡测试（S11/S22/S33，起始最优臂分别覆盖 A/B/C，共 270 试次）
  - P2: 三重因果消融（在 S22 上对比：P2a v0.9 确定性参数崩塌 / P2b 关闭 PAM 奖赏 LTP / P2c 冻结可塑性）
  - P3: 盲测未见种子 + AMP004 背景神经噪声（S44/55/66/77/88，5 局共 450 试次，零调参）
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.runtime.plastic_overlay import build_prl3_v10_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    read_W,
)
from src.runtime.prl3_env import PRL3Env, PRL3EnvBridge, eval_external_baselines

OUT_JSON = os.path.join(ROOT, "results", "v10_prl3_external_benchmark.json")
ZERO_RULE_PRL_PROG = WorkflowProgram(name="prl3_zero_rule_v10", steps=6400, rules=[], watchdogs=[])


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_prl3_session(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    arm_seq: Tuple[int, int, int],
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    lr_punish: float = 0.65,
    lr_rebound: float = 0.15,
    lr_reward: float = 0.45,
    w_decay: float = 0.04,
    plasticity_enabled: bool = True,
    tag: str = "v10_full",
) -> Dict[str, Any]:
    env = PRL3Env(n_trials=90, block_len=30, p_high=0.80, p_low=0.20, arm_seq=arm_seq, seed=seed)
    bridge = PRL3EnvBridge(env, next_trial_delay=26)
    ov = build_prl3_v10_overlay(
        W_csr,
        rt.isa,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=lr_reward,
        w_decay=w_decay,
        syn_noise_seed=seed,
        plasticity_enabled=plasticity_enabled,
    )
    t0 = time.time()
    rt.run(
        ZERO_RULE_PRL_PROG,
        noise_amp=noise_amp,
        noise_hz=noise_hz,
        seed=seed,
        env_bridge=bridge,
        plastic_overlay=ov,
    )
    dt = time.time() - t0
    m = env.metrics()
    baselines = eval_external_baselines(env, algo_seed=seed)
    print(
        f"  [{tag} S{seed} seq={arm_seq} amp={noise_amp}] "
        f"trials={m['completed_trials']}/90 opt={m['optimal_rate']:.4f} "
        f"rev15={m['post_rev_recovery_15']:.4f} nsw={m['noise_switch_rate']:.4f} "
        f"(WSLS={baselines['WSLS']['optimal_rate']:.4f}, Q={baselines['QLearning']['optimal_rate']:.4f}, "
        f"HMM={baselines['BayesianHMMOracle']['optimal_rate']:.4f}) [{dt:.1f}s]",
        flush=True,
    )
    return {
        "tag": tag,
        "seed": seed,
        "arm_seq": list(arm_seq),
        "noise_amp": noise_amp,
        "wall_s": round(dt, 2),
        "brain_metrics": m,
        "baselines": baselines,
        "overlay": {
            "n_edges": ov.n_edges,
            "dale_violations": ov.dale_violations,
            "total_plastic_updates": ov.total_plastic_updates,
            "total_ltd_updates": ov.total_ltd_updates,
            "final_weights": ov.summary()["final_weights"],
        },
    }


def aggregate_sessions(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mean_key(lst: List[Dict[str, Any]], k: str) -> float:
        return round(float(np.mean([x[k] for x in lst])), 4)

    brain_list = [s["brain_metrics"] for s in sessions]
    out: Dict[str, Any] = {
        "n_sessions": len(sessions),
        "total_trials": sum(x["completed_trials"] for x in brain_list),
        "FlyBrain_v010": {
            "optimal_rate": mean_key(brain_list, "optimal_rate"),
            "reward_rate": mean_key(brain_list, "reward_rate"),
            "post_rev_recovery_15": mean_key(brain_list, "post_rev_recovery_15"),
            "noise_switch_rate": mean_key(brain_list, "noise_switch_rate"),
            "dale_violations": sum(s["overlay"]["dale_violations"] for s in sessions),
        },
    }
    for bname in ("Random", "WSLS", "QLearning", "BayesianHMMOracle"):
        blist = [s["baselines"][bname] for s in sessions]
        out[bname] = {
            "optimal_rate": mean_key(blist, "optimal_rate"),
            "reward_rate": mean_key(blist, "reward_rate"),
            "post_rev_recovery_15": mean_key(blist, "post_rev_recovery_15"),
            "noise_switch_rate": mean_key(blist, "noise_switch_rate"),
        }
    return out


def main() -> None:
    t_start = time.time()
    weights_path = os.path.join(DEFAULT_BASELINE_DIR, "weights.npz")
    md5_before = file_md5(weights_path)
    W_csr = read_W(DEFAULT_BASELINE_DIR)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)

    ov_probe = build_prl3_v10_overlay(W_csr, rt.isa)
    p0 = {
        "weights_md5": md5_before,
        "weights_md5_ok": md5_before == EXPECTED_MD5,
        "weights_nnz_ok": int(W_csr.nnz) == EXPECTED_NNZ,
        "n_rules": len(ZERO_RULE_PRL_PROG.rules),
        "n_watchdogs": len(ZERO_RULE_PRL_PROG.watchdogs),
        "n_edges": ov_probe.n_edges,
        "symmetric_init": bool(np.allclose(ov_probe.w, ov_probe.w[0])),
        "dale_violations": ov_probe.dale_violations,
        "continuous_traces_only": True,
        "passed": bool(
            md5_before == EXPECTED_MD5
            and int(W_csr.nnz) == EXPECTED_NNZ
            and len(ZERO_RULE_PRL_PROG.rules) == 0
            and len(ZERO_RULE_PRL_PROG.watchdogs) == 0
            and ov_probe.n_edges == 3
            and bool(np.allclose(ov_probe.w, ov_probe.w[0]))
            and ov_probe.dale_violations == 0
        ),
    }
    print(f"[P0] passed={p0['passed']} rules={p0['n_rules']} edges={p0['n_edges']} symmetric={p0['symmetric_init']}", flush=True)

    # P1: Held-out counterbalanced 3 sessions (Clean)
    print("[P1] Held-out Counterbalanced PRL-3 (S11/S22/S33, Clean):", flush=True)
    p1_specs = [(11, (0, 1, 2)), (22, (1, 2, 0)), (33, (2, 0, 1))]
    p1_runs = [run_prl3_session(rt, W_csr, s, seq, tag="P1_heldout") for s, seq in p1_specs]
    p1_agg = aggregate_sessions(p1_runs)
    print(
        f"[P1 Summary] FlyBrain={p1_agg['FlyBrain_v010']['optimal_rate']:.4f} "
        f"(nsw={p1_agg['FlyBrain_v010']['noise_switch_rate']:.4f}) vs "
        f"WSLS={p1_agg['WSLS']['optimal_rate']:.4f}, Q={p1_agg['QLearning']['optimal_rate']:.4f}, "
        f"HMM={p1_agg['BayesianHMMOracle']['optimal_rate']:.4f}",
        flush=True,
    )

    # P2: 3-Way Causal Ablations on S22 (arm_seq=(1,2,0))
    print("[P2] 3-Way Causal Ablations on S22 (arm_seq=(1,2,0)):", flush=True)
    p2a_det = run_prl3_session(
        rt, W_csr, 22, (1, 2, 0),
        lr_punish=2.00, lr_rebound=1.60, lr_reward=0.0, w_decay=0.0,
        tag="P2a_v09_det_collapse",
    )
    p2b_no_pam = run_prl3_session(
        rt, W_csr, 22, (1, 2, 0),
        lr_punish=0.65, lr_rebound=0.15, lr_reward=0.0, w_decay=0.04,
        tag="P2b_no_pam_ltp",
    )
    p2c_frozen = run_prl3_session(
        rt, W_csr, 22, (1, 2, 0),
        plasticity_enabled=False,
        tag="P2c_frozen",
    )
    s22_full_opt = p1_runs[1]["brain_metrics"]["optimal_rate"]
    p2 = {
        "full_s22_optimal_rate": s22_full_opt,
        "p2a_v09_deterministic": p2a_det,
        "p2b_no_pam_ltp": p2b_no_pam,
        "p2c_frozen": p2c_frozen,
        "all_ablations_degraded": bool(
            p2a_det["brain_metrics"]["optimal_rate"] < s22_full_opt
            and p2b_no_pam["brain_metrics"]["optimal_rate"] < s22_full_opt
            and p2c_frozen["brain_metrics"]["optimal_rate"] < s22_full_opt
        ),
    }
    print(
        f"[P2 Summary] Full={s22_full_opt:.4f} | v09_det={p2a_det['brain_metrics']['optimal_rate']:.4f} | "
        f"no_PAM={p2b_no_pam['brain_metrics']['optimal_rate']:.4f} | "
        f"frozen={p2c_frozen['brain_metrics']['optimal_rate']:.4f} | degraded={p2['all_ablations_degraded']}",
        flush=True,
    )

    # P3: Blind Unseen 5 sessions + AMP004 Background Neural Noise (zero tuning!)
    print("[P3] Blind Unseen PRL-3 + AMP004 Neural Noise (S44..S88, ZERO TUNING):", flush=True)
    p3_specs = [
        (44, (0, 2, 1)),
        (55, (1, 0, 2)),
        (66, (2, 1, 0)),
        (77, (0, 1, 2)),
        (88, (2, 0, 1)),
    ]
    p3_runs = [
        run_prl3_session(rt, W_csr, s, seq, noise_amp=0.04, noise_hz=NOISE_HZ, tag="P3_unseen_amp004")
        for s, seq in p3_specs
    ]
    p3_agg = aggregate_sessions(p3_runs)
    print(
        f"[P3 Summary] FlyBrain(AMP004)={p3_agg['FlyBrain_v010']['optimal_rate']:.4f} "
        f"(rev15={p3_agg['FlyBrain_v010']['post_rev_recovery_15']:.4f}, nsw={p3_agg['FlyBrain_v010']['noise_switch_rate']:.4f}) vs "
        f"Random={p3_agg['Random']['optimal_rate']:.4f}, WSLS={p3_agg['WSLS']['optimal_rate']:.4f}, "
        f"Q={p3_agg['QLearning']['optimal_rate']:.4f}, HMM={p3_agg['BayesianHMMOracle']['optimal_rate']:.4f}",
        flush=True,
    )

    md5_after = file_md5(weights_path)
    out = {
        "version": "v0.10_prl3_external_benchmark",
        "elapsed_s": round(time.time() - t_start, 2),
        "weights_md5_unchanged": md5_before == md5_after == EXPECTED_MD5,
        "P0_integrity": p0,
        "P1_heldout_clean": {"summary": p1_agg, "sessions": p1_runs},
        "P2_causal_ablations": p2,
        "P3_blind_unseen_amp004": {"summary": p3_agg, "sessions": p3_runs},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"Saved: {OUT_JSON} (elapsed={out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
