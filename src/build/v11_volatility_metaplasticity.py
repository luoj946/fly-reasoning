"""v0.11 验收脚本：非平稳波动率自适应章鱼胺（OA）元可塑性（PRL-3-Vol, p=0.75/0.25）。

在 100% 只读 166k FlyWire 连接组（`weights.npz` MD5 不变）与零规则（`rules=[]`, `watchdogs=[]`）
条件下，仍仅使用 3 条全对称 Dale-safe E→E 边（`P90.S0 -> P93.SetA/B/C`），新增慢速连续章鱼胺
不确定性迹 `meta_u(t) ∈ [0, 1]`（连续指数衰减 `τ = 1500 ms`，零离散时钟），按因果序（先使用当前
`meta_u` 计算学习率增益 `1 + meta_gain * max(0, meta_u - 0.30)`，再以相位意外惩罚/奖赏更新 `meta_u`）
在未知波动率切换（稳态 60 试次 ↔ 高波动 6×15=90 试次，p=0.75/0.25）下自适应调节有效学习率。

验收矩阵（M0–M2）：
  - M0: 零规则与对称完整性门禁（MD5 不变、`rules=0`、`watchdogs=0`、`3` 边对称、Dale 违规 `0`）
  - M1: Held-out 双向波动率切换对照（S11 SV + S22 VS，300 试次 Clean）：
        Full v0.11 章鱼胺元可塑性 vs Static_Slow（关闭元可塑性 `meta_gain=0`）vs Static_Fast
  - M2: 盲测未见种子 + AMP004 背景神经噪声（S44 SV / S55 VS / S66 SV / S77 VS，600 试次，零调参）：
        对阵 WSLS / Q_Slow(0.20) / Q_Mid(0.35) / Q_Fast(0.65) / 分层贝叶斯波动率上界，并直接读出脑内
        `mean(meta_u_volatile) / mean(meta_u_stable)` 神经调制比。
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

from src.runtime.plastic_overlay import build_prl3_vol_v11_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    read_W,
)
from src.runtime.prl3_env import PRL3EnvBridge, PRL3VolEnv, eval_vol_external_baselines

OUT_JSON = os.path.join(ROOT, "results", "v11_volatility_metaplasticity.json")
ZERO_RULE_VOL_PROG = WorkflowProgram(name="prl3_vol_v11", steps=10200, rules=[], watchdogs=[])


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_vol_session(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    mode: str,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    lr_punish: float = 0.42,
    lr_rebound: float = 0.08,
    lr_reward: float = 0.35,
    meta_gain: float = 6.0,
    tag: str = "v11_meta",
) -> Dict[str, Any]:
    env = PRL3VolEnv(mode=mode, p_high=0.75, p_low=0.25, seed=seed)
    bridge = PRL3EnvBridge(env, next_trial_delay=26)
    ov = build_prl3_vol_v11_overlay(
        W_csr,
        rt.isa,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        lr_reward=lr_reward,
        meta_gain=meta_gain,
        syn_noise_seed=seed,
    )
    t0 = time.time()
    rt.run(
        ZERO_RULE_VOL_PROG,
        noise_amp=noise_amp,
        noise_hz=noise_hz,
        seed=seed,
        env_bridge=bridge,
        plastic_overlay=ov,
    )
    dt = time.time() - t0
    m = env.metrics()
    baselines = eval_vol_external_baselines(env, algo_seed=seed)

    # 计算脑内章鱼胺迹 meta_u 在稳态段 vs 高波动段的真实均值
    u_stable, u_volatile = 0.0, 0.0
    if ov.meta_u_history:
        n_u = min(len(ov.meta_u_history), len(env.stable_mask))
        u_vals = np.array([x[1] for x in ov.meta_u_history[:n_u]], dtype=np.float64)
        sm = env.stable_mask[:n_u]
        u_stable = round(float(np.mean(u_vals[sm])) if np.any(sm) else 0.0, 4)
        u_volatile = round(float(np.mean(u_vals[~sm])) if np.any(~sm) else 0.0, 4)

    print(
        f"  [{tag} S{seed} {mode} amp={noise_amp}] trials={m['completed_trials']}/150 "
        f"Total={m['optimal_rate']:.4f} (Stab={m['stable_opt']:.4f}, Vol={m['volatile_opt']:.4f}) "
        f"u(S/V)={u_stable:.2f}/{u_volatile:.2f} | "
        f"Q_fast={baselines['Q_Fast_065']['optimal_rate']:.4f} Bayes={baselines['BayesianVolOracle']['optimal_rate']:.4f} [{dt:.1f}s]",
        flush=True,
    )
    return {
        "tag": tag,
        "seed": seed,
        "mode": mode,
        "noise_amp": noise_amp,
        "wall_s": round(dt, 2),
        "brain_metrics": m,
        "meta_u_stable": u_stable,
        "meta_u_volatile": u_volatile,
        "baselines": baselines,
        "dale_violations": ov.dale_violations,
        "total_plastic_updates": ov.total_plastic_updates,
    }


def agg(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    def mk(lst: List[Dict[str, Any]], k: str) -> float:
        return round(float(np.mean([x[k] for x in lst])), 4)

    bl = [s["brain_metrics"] for s in sessions]
    out: Dict[str, Any] = {
        "n_sessions": len(sessions),
        "total_trials": sum(x["completed_trials"] for x in bl),
        "FlyBrain": {
            "optimal_rate": mk(bl, "optimal_rate"),
            "stable_opt": mk(bl, "stable_opt"),
            "volatile_opt": mk(bl, "volatile_opt"),
            "noise_switch_rate": mk(bl, "noise_switch_rate"),
            "meta_u_stable": round(float(np.mean([s["meta_u_stable"] for s in sessions])), 4),
            "meta_u_volatile": round(float(np.mean([s["meta_u_volatile"] for s in sessions])), 4),
            "dale_violations": sum(s["dale_violations"] for s in sessions),
        },
    }
    for bn in ("WSLS", "Q_Slow_020", "Q_Mid_035", "Q_Fast_065", "BayesianVolOracle"):
        b = [s["baselines"][bn] for s in sessions]
        out[bn] = {
            "optimal_rate": mk(b, "optimal_rate"),
            "stable_opt": mk(b, "stable_opt"),
            "volatile_opt": mk(b, "volatile_opt"),
        }
    return out


def main() -> None:
    t_start = time.time()
    weights_path = os.path.join(DEFAULT_BASELINE_DIR, "weights.npz")
    md5_before = file_md5(weights_path)
    W_csr = read_W(DEFAULT_BASELINE_DIR)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)

    ov_probe = build_prl3_vol_v11_overlay(W_csr, rt.isa)
    m0 = {
        "weights_md5": md5_before,
        "weights_md5_ok": md5_before == EXPECTED_MD5,
        "weights_nnz_ok": int(W_csr.nnz) == EXPECTED_NNZ,
        "n_rules": len(ZERO_RULE_VOL_PROG.rules),
        "n_watchdogs": len(ZERO_RULE_VOL_PROG.watchdogs),
        "n_edges": ov_probe.n_edges,
        "symmetric_init": bool(np.allclose(ov_probe.w, ov_probe.w[0])),
        "dale_violations": ov_probe.dale_violations,
        "continuous_traces_only": True,
        "passed": bool(
            md5_before == EXPECTED_MD5
            and int(W_csr.nnz) == EXPECTED_NNZ
            and len(ZERO_RULE_VOL_PROG.rules) == 0
            and len(ZERO_RULE_VOL_PROG.watchdogs) == 0
            and ov_probe.n_edges == 3
            and bool(np.allclose(ov_probe.w, ov_probe.w[0]))
            and ov_probe.dale_violations == 0
        ),
    }
    print(f"[M0] passed={m0['passed']} rules={m0['n_rules']} edges={m0['n_edges']} symmetric={m0['symmetric_init']}", flush=True)

    # M1: Held-out Counterbalanced (S11 SV + S22 VS) — Full Meta vs Static_Slow vs Static_Fast
    print("[M1] Held-out Counterbalanced PRL-3-Vol (S11 SV + S22 VS, Clean):", flush=True)
    m1_specs = [(11, "SV"), (22, "VS")]
    m1_meta = [run_vol_session(rt, W_csr, s, m, tag="M1_meta_OA") for s, m in m1_specs]
    m1_slow = [run_vol_session(rt, W_csr, s, m, meta_gain=0.0, tag="M1_static_slow") for s, m in m1_specs]
    m1_fast = [
        run_vol_session(rt, W_csr, s, m, lr_punish=1.10, lr_rebound=0.25, lr_reward=0.70, meta_gain=0.0, tag="M1_static_fast")
        for s, m in m1_specs
    ]
    m1_agg_meta = agg(m1_meta)
    m1_agg_slow = agg(m1_slow)
    m1_agg_fast = agg(m1_fast)
    print(
        f"[M1 Summary] Meta_OA={m1_agg_meta['FlyBrain']['optimal_rate']:.4f} "
        f"(S={m1_agg_meta['FlyBrain']['stable_opt']:.4f}, V={m1_agg_meta['FlyBrain']['volatile_opt']:.4f}) | "
        f"Static_Slow={m1_agg_slow['FlyBrain']['optimal_rate']:.4f} "
        f"(S={m1_agg_slow['FlyBrain']['stable_opt']:.4f}, V={m1_agg_slow['FlyBrain']['volatile_opt']:.4f}) | "
        f"Static_Fast={m1_agg_fast['FlyBrain']['optimal_rate']:.4f} "
        f"(S={m1_agg_fast['FlyBrain']['stable_opt']:.4f}, V={m1_agg_fast['FlyBrain']['volatile_opt']:.4f})",
        flush=True,
    )

    # M2: Blind Unseen 4 sessions + AMP004 Background Neural Noise (S44 SV, S55 VS, S66 SV, S77 VS, ZERO TUNING)
    print("[M2] Blind Unseen PRL-3-Vol + AMP004 Neural Noise (S44..S77, 600 trials, ZERO TUNING):", flush=True)
    m2_specs = [(44, "SV"), (55, "VS"), (66, "SV"), (77, "VS")]
    m2_runs = [
        run_vol_session(rt, W_csr, s, m, noise_amp=0.04, noise_hz=NOISE_HZ, tag="M2_unseen_amp004")
        for s, m in m2_specs
    ]
    m2_agg = agg(m2_runs)
    print(
        f"[M2 Summary] FlyBrain_Meta(AMP004)={m2_agg['FlyBrain']['optimal_rate']:.4f} "
        f"(S={m2_agg['FlyBrain']['stable_opt']:.4f}, V={m2_agg['FlyBrain']['volatile_opt']:.4f}, "
        f"u_S/V={m2_agg['FlyBrain']['meta_u_stable']:.3f}/{m2_agg['FlyBrain']['meta_u_volatile']:.3f}) | "
        f"WSLS={m2_agg['WSLS']['optimal_rate']:.4f}, Q_Slow={m2_agg['Q_Slow_020']['optimal_rate']:.4f}, "
        f"Q_Mid={m2_agg['Q_Mid_035']['optimal_rate']:.4f}, Q_Fast={m2_agg['Q_Fast_065']['optimal_rate']:.4f}, "
        f"BayesVol={m2_agg['BayesianVolOracle']['optimal_rate']:.4f}",
        flush=True,
    )

    md5_after = file_md5(weights_path)
    out = {
        "version": "v0.11_volatility_metaplasticity",
        "elapsed_s": round(time.time() - t_start, 2),
        "weights_md5_unchanged": md5_before == md5_after == EXPECTED_MD5,
        "M0_integrity": m0,
        "M1_heldout_ablation": {
            "meta_OA": {"summary": m1_agg_meta, "sessions": m1_meta},
            "static_slow": {"summary": m1_agg_slow, "sessions": m1_slow},
            "static_fast": {"summary": m1_agg_fast, "sessions": m1_fast},
        },
        "M2_blind_unseen_amp004": {"summary": m2_agg, "sessions": m2_runs},
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(f"Saved: {OUT_JSON} (elapsed={out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
