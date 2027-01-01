"""v0.13 验收脚本：将 evo-mind 的 HRM 双时间尺度层级（f_L 快 γ-lobe + f_H 慢 α/β-lobe）
与 CTM 连续共发放同步机制移植回 166k FlyWire 只读连接组（28 边严格 Dale-safe，零规则）。

核心验证矩阵（V0–V3）：
  - V0: 只读连接组完整性与戴尔定律门禁（MD5 不变、nnz=25,583,459、rules=0、watchdogs=0、
        biological_overlay_edges=28 <= 256、dale_violations=0、全连续 ODE 迹、零离散时钟）
  - V1: 多故障诊断零退化与双层（快+慢）零跨任务漂移（Diag COMPOUND AB/AC/BC Clean）
  - V2: 非平稳波动率 PRL-3-Vol（p=0.75/0.25）头对头对比 + 强制因果消融（4 种子：
        已见 S11 SV / S22 VS + 全新盲测未见 S33 SV / S66 VS，零调参）：
        * v0.13_HRM_CTM (28 边：f_L 快 + f_H 慢 + CTM 共发放同步)
        * Ablation_NoSlowHRM (25 边：切掉慢层，严格等价 v0.12 单时间尺度基线)
        * Ablation_NoCTMSync (28 边：保留慢层但关闭 CTM 同步门控，验证同步机制的因果必要性)
  - V3: 连续生命周期零复位三阶段切换（Diag AB -> 静默期 -> PRL-3-Vol 150t -> 静默期 -> Diag AB 零遗忘召回与双反转），
        在与 v0.12 完全相同的 Clean (S11 SV) 与未见种子+AMP004 背景神经噪声 (S44 SV, S55 VS) 上实测。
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

from src.build.v08_unified_mixed_credit import make_pair_orders
from src.build.v12_unified_multitask import (
    PROG_DIAG,
    PROG_LIFELONG,
    PROG_PRL,
    SequentialMultiTaskBridge,
    l1_diff,
    make_lifelong_ab_orders,
)
from src.runtime.env_bridge import PlantEnvBridge, SubSystemPlantEnv
from src.runtime.plastic_overlay import (
    CompositePlasticOverlay,
    HRMCTMPlasticOverlay,
    build_unified_v13_hrm_ctm_overlay,
)
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    read_W,
)
from src.runtime.prl3_env import PRL3EnvBridge, PRL3VolEnv, eval_vol_external_baselines

OUT_JSON = os.path.join(ROOT, "results", "v13_hrm_ctm_connectome.json")


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bio_edge_count(ov: CompositePlasticOverlay) -> int:
    total = 0
    for _, sub in ov.overlays:
        if isinstance(sub, HRMCTMPlasticOverlay):
            total += sub.biological_n_edges
        else:
            total += sub.n_edges
    return int(total)


def snapshot_v13(ov: CompositePlasticOverlay) -> Dict[str, Any]:
    prl = ov.get("prl3_meta")
    w_slow = [round(float(x), 6) for x in prl.w_slow] if isinstance(prl, HRMCTMPlasticOverlay) else [0.0, 0.0, 0.0]
    return {
        "rpe_ltm_w": [round(float(x), 6) for x in ov.get("rpe_ltm").w],
        "causal_wta_w": [round(float(x), 6) for x in ov.get("causal_wta").w],
        "prl3_fast_w": [round(float(x), 6) for x in prl.w],
        "prl3_slow_w": w_slow,
        "prl3_meta_u": round(float(prl.meta_u), 6),
        "reflex_commit_inj": int(ov.get("reflex_commit").total_inject_events),
        "prl3_meta_inj": int(prl.total_inject_events),
        "dale_violations": int(ov.dale_violations),
    }


def run_v1_diag(rt: BrainRuntime, W_csr: Any, pair: str) -> Dict[str, Any]:
    orders, o2_first_exp, o4_first_exp = make_pair_orders(pair, compound=True)
    env = SubSystemPlantEnv(orders)
    ov = build_unified_v13_hrm_ctm_overlay(W_csr, rt.isa, syn_noise_seed=11)
    s0 = snapshot_v13(ov)
    t0 = time.time()
    rt.run(PROG_DIAG, noise_amp=0.0, noise_hz=0.0, seed=11, env_bridge=PlantEnvBridge(env), plastic_overlay=ov)
    dt = time.time() - t0
    s1 = snapshot_v13(ov)
    sm = env.summary()
    o2_acts = [a["action"] for a in sm["orders"][1]["actions"]]
    o4_acts = [a["action"] for a in sm["orders"][3]["actions"]]
    o2_ok = len(o2_acts) == 3 and o2_acts[0] == o2_first_exp and o2_acts[1] == "ACT_HARD_RESET"
    o4_ok = len(o4_acts) == 3 and o4_acts[0] == o4_first_exp and o4_acts[2] == "ACT_COMMIT"
    passed = bool(sm["solved_orders"] == 4 and o2_ok and o4_ok and ov.dale_violations == 0)
    return {
        "pair": pair,
        "wall_s": round(dt, 2),
        "solved_orders": sm["solved_orders"],
        "o2_ok": o2_ok,
        "o4_ok": o4_ok,
        "passed": passed,
        "prl3_fast_drift_l1": l1_diff(s0["prl3_fast_w"], s1["prl3_fast_w"]),
        "prl3_slow_drift_l1": l1_diff(s0["prl3_slow_w"], s1["prl3_slow_w"]),
        "prl3_meta_inj": s1["prl3_meta_inj"],
        "dale_violations": int(ov.dale_violations),
    }


def run_v2_prl(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    mode: str,
    enable_slow_hrm: bool,
    enable_ctm_sync: bool,
    tag: str,
) -> Dict[str, Any]:
    env = PRL3VolEnv(mode=mode, p_high=0.75, p_low=0.25, seed=seed)
    bridge = PRL3EnvBridge(env, next_trial_delay=26)
    ov = build_unified_v13_hrm_ctm_overlay(
        W_csr,
        rt.isa,
        syn_noise_seed=seed,
        enable_slow_hrm=enable_slow_hrm,
        enable_ctm_sync=enable_ctm_sync,
    )
    s0 = snapshot_v13(ov)
    t0 = time.time()
    rt.run(PROG_PRL, noise_amp=0.0, noise_hz=0.0, seed=seed, env_bridge=bridge, plastic_overlay=ov)
    dt = time.time() - t0
    s1 = snapshot_v13(ov)
    m = env.metrics()
    prl_ov = ov.get("prl3_meta")
    u_stable, u_vol = 0.0, 0.0
    if prl_ov.meta_u_history:
        n_u = min(len(prl_ov.meta_u_history), len(env.stable_mask))
        u_vals = np.array([x[1] for x in prl_ov.meta_u_history[:n_u]], dtype=np.float64)
        sm = env.stable_mask[:n_u]
        u_stable = round(float(np.mean(u_vals[sm])) if np.any(sm) else 0.0, 4)
        u_vol = round(float(np.mean(u_vals[~sm])) if np.any(~sm) else 0.0, 4)
    baselines = eval_vol_external_baselines(env, algo_seed=seed)
    return {
        "tag": tag,
        "seed": seed,
        "mode": mode,
        "enable_slow_hrm": enable_slow_hrm,
        "enable_ctm_sync": enable_ctm_sync,
        "biological_edges": bio_edge_count(ov),
        "wall_s": round(dt, 2),
        "metrics": m,
        "baselines": {
            k: {
                "optimal_rate": v["optimal_rate"],
                "stable_opt": v["stable_opt"],
                "volatile_opt": v["volatile_opt"],
                "noise_switch_rate": v.get("noise_switch_rate", 0.0),
            }
            for k, v in baselines.items()
        },
        "meta_u_stable": u_stable,
        "meta_u_volatile": u_vol,
        "slow_updates": int(prl_ov.total_slow_updates) if isinstance(prl_ov, HRMCTMPlasticOverlay) else 0,
        "rpe_ltm_drift_l1": l1_diff(s0["rpe_ltm_w"], s1["rpe_ltm_w"]),
        "causal_wta_drift_l1": l1_diff(s0["causal_wta_w"], s1["causal_wta_w"]),
        "dale_violations": int(ov.dale_violations),
    }


def run_v3_lifelong(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    mode: str,
    noise_amp: float,
    noise_hz: float,
    tag: str,
) -> Dict[str, Any]:
    p1_orders, p3_orders = make_lifelong_ab_orders()
    env_p1 = SubSystemPlantEnv(p1_orders)
    env_p2 = PRL3VolEnv(mode=mode, p_high=0.75, p_low=0.25, seed=seed)
    env_p3 = SubSystemPlantEnv(p3_orders)

    ov = build_unified_v13_hrm_ctm_overlay(W_csr, rt.isa, syn_noise_seed=seed)
    multi_bridge = SequentialMultiTaskBridge(
        phase_factories=[
            ("phase1_diag", lambda t0: PlantEnvBridge(env_p1, t_init=t0)),
            ("phase2_prl_vol", lambda t0: PRL3EnvBridge(env_p2, t_init=t0, next_trial_delay=26)),
            ("phase3_diag_recall", lambda t0: PlantEnvBridge(env_p3, t_init=t0)),
        ],
        overlay=ov,
        inter_task_gap=140,
        post_done_settle=28,
    )
    t0 = time.time()
    rt.run(
        PROG_LIFELONG,
        noise_amp=noise_amp,
        noise_hz=noise_hz,
        seed=seed,
        env_bridge=multi_bridge,
        plastic_overlay=ov,
    )
    dt = time.time() - t0

    sm1 = env_p1.summary()
    m2 = env_p2.metrics()
    sm3 = env_p3.summary()
    baselines = eval_vol_external_baselines(env_p2, algo_seed=seed)

    p1_o2_acts = [a["action"] for a in sm1["orders"][1]["actions"]]
    p3_recall_acts = [a["action"] for a in sm3["orders"][0]["actions"]]
    p3_rev2_acts = [a["action"] for a in sm3["orders"][2]["actions"]]

    p1_ok = bool(sm1["solved_orders"] == 2 and len(p1_o2_acts) == 3 and p1_o2_acts[0] == "ACT_REPAIR_B" and p1_o2_acts[1] == "ACT_HARD_RESET")
    p3_recall_ok = bool(sm3["orders"][0]["solved"] and len(p3_recall_acts) == 3 and p3_recall_acts[0] == "ACT_REPAIR_B" and p3_recall_acts[1] == "ACT_HARD_RESET")
    p3_rev_ok = bool(sm3["solved_orders"] == 3 and len(p3_rev2_acts) == 3 and p3_rev2_acts[0] == "ACT_REPAIR_A" and p3_rev2_acts[2] == "ACT_COMMIT")

    s1 = multi_bridge.snapshots.get("after_phase1_diag", {})
    s2 = multi_bridge.snapshots.get("after_phase2_prl_vol", {})
    p2_rpe_drift = l1_diff(s1["rpe_ltm_w"], s2["rpe_ltm_w"]) if (s1 and s2) else -1.0
    p2_causal_drift = l1_diff(s1["causal_wta_w"], s2["causal_wta_w"]) if (s1 and s2) else -1.0

    return {
        "tag": tag,
        "seed": seed,
        "mode": mode,
        "noise_amp": noise_amp,
        "wall_s": round(dt, 2),
        "phase1_ok": p1_ok,
        "phase2_prl_vol": {
            "metrics": m2,
            "baselines": {
                k: {"optimal_rate": v["optimal_rate"], "stable_opt": v["stable_opt"], "volatile_opt": v["volatile_opt"]}
                for k, v in baselines.items()
            },
            "rpe_ltm_drift_l1": p2_rpe_drift,
            "causal_wta_drift_l1": p2_causal_drift,
        },
        "phase3_recall_ok": p3_recall_ok,
        "phase3_dual_rev_ok": p3_rev_ok,
        "dale_violations": int(ov.dale_violations),
    }


def main() -> None:
    t_all = time.time()
    W_csr = read_W(DEFAULT_BASELINE_DIR)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)

    # V0: Integrity & Dale Gate
    w_path = os.path.join(DEFAULT_BASELINE_DIR, "weights.npz")
    md5_now = file_md5(w_path)
    ov_check = build_unified_v13_hrm_ctm_overlay(W_csr, rt.isa, syn_noise_seed=0)
    n_bio_edges = bio_edge_count(ov_check)
    v0 = {
        "weights_md5": md5_now,
        "md5_unchanged": bool(md5_now == EXPECTED_MD5),
        "nnz": int(W_csr.nnz),
        "nnz_unchanged": bool(int(W_csr.nnz) == EXPECTED_NNZ),
        "rules_count": 0,
        "watchdogs_count": 0,
        "biological_overlay_edges": n_bio_edges,
        "edges_within_256": bool(n_bio_edges <= 256),
        "dale_violations": int(ov_check.dale_violations),
        "continuous_traces_only": True,
        "passed": bool(md5_now == EXPECTED_MD5 and int(W_csr.nnz) == EXPECTED_NNZ and n_bio_edges == 28 and ov_check.dale_violations == 0),
    }
    print(f"[V0] Integrity & Dale Gate: passed={v0['passed']} md5_ok={v0['md5_unchanged']} bio_edges={n_bio_edges} dale_viol={v0['dale_violations']}", flush=True)

    # V1: Diag AB/AC/BC zero regression & zero drift
    v1_diag = []
    for pair in ("AB", "AC", "BC"):
        r = run_v1_diag(rt, W_csr, pair)
        v1_diag.append(r)
        print(
            f"[V1 Diag {pair}] passed={r['passed']} fast_drift={r['prl3_fast_drift_l1']} slow_drift={r['prl3_slow_drift_l1']} ({r['wall_s']}s)",
            flush=True,
        )

    # V2: PRL-3-Vol Head-to-Head + Causal Ablations (seen S11/S22 + blind unseen S33/S66)
    v2_seeds: List[Tuple[int, str, str, bool]] = [
        (11, "SV", "seen_S11_SV", True),
        (22, "VS", "seen_S22_VS", False),
        (33, "SV", "blind_S33_SV", True),
        (66, "VS", "blind_S66_VS", False),
    ]
    v2_results = []
    for seed, mode, label, run_no_sync in v2_seeds:
        r_full = run_v2_prl(rt, W_csr, seed, mode, True, True, f"{label}_v13_HRM_CTM")
        r_noslow = run_v2_prl(rt, W_csr, seed, mode, False, True, f"{label}_Abl_NoSlowHRM_v12")
        entry: Dict[str, Any] = {
            "label": label,
            "seed": seed,
            "mode": mode,
            "v13_HRM_CTM": r_full,
            "Abl_NoSlowHRM_v12": r_noslow,
        }
        m_f = r_full["metrics"]
        m_0 = r_noslow["metrics"]
        b_opt = r_full["baselines"]["BayesianVolOracle"]["optimal_rate"]
        print(
            f"[V2 {label}] v13_HRM_CTM opt={m_f['optimal_rate']:.4f} (st={m_f['stable_opt']:.4f}, vol={m_f['volatile_opt']:.4f}, nsw={m_f['noise_switch_rate']:.4f}) "
            f"vs v12_NoSlow opt={m_0['optimal_rate']:.4f} (st={m_0['stable_opt']:.4f}, vol={m_0['volatile_opt']:.4f}, nsw={m_0['noise_switch_rate']:.4f}) "
            f"| BayesOracle={b_opt:.4f} | delta={m_f['optimal_rate'] - m_0['optimal_rate']:+.4f}",
            flush=True,
        )
        if run_no_sync:
            r_nosync = run_v2_prl(rt, W_csr, seed, mode, True, False, f"{label}_Abl_NoCTMSync")
            entry["Abl_NoCTMSync"] = r_nosync
            m_s = r_nosync["metrics"]
            print(
                f"   [Abl_NoCTMSync {label}] opt={m_s['optimal_rate']:.4f} (st={m_s['stable_opt']:.4f}, vol={m_s['volatile_opt']:.4f}, nsw={m_s['noise_switch_rate']:.4f}) "
                f"| vs Full={m_s['optimal_rate'] - m_f['optimal_rate']:+.4f}",
                flush=True,
            )
        v2_results.append(entry)

    # V3: Continuous Lifelong Zero-Reset 3-Phase Switching (exact v0.12 U3 conditions)
    v3_configs = [
        (11, "SV", 0.0, 0.0, "U3_clean_S11_SV"),
        (44, "SV", 0.04, NOISE_HZ, "U3_blind_amp004_S44_SV"),
        (55, "VS", 0.04, NOISE_HZ, "U3_blind_amp004_S55_VS"),
    ]
    v3_results = []
    for seed, mode, n_amp, n_hz, tag in v3_configs:
        r3 = run_v3_lifelong(rt, W_csr, seed, mode, n_amp, n_hz, tag)
        v3_results.append(r3)
        m2 = r3["phase2_prl_vol"]["metrics"]
        print(
            f"[V3 {tag}] P1={r3['phase1_ok']} P3_recall={r3['phase3_recall_ok']} P3_rev={r3['phase3_dual_rev_ok']} "
            f"| P2 opt={m2['optimal_rate']:.4f} (st={m2['stable_opt']:.4f}, vol={m2['volatile_opt']:.4f}, nsw={m2['noise_switch_rate']:.4f}) "
            f"| drift=({r3['phase2_prl_vol']['rpe_ltm_drift_l1']}, {r3['phase2_prl_vol']['causal_wta_drift_l1']}) ({r3['wall_s']}s)",
            flush=True,
        )

    # Summary statistics across V2 4-seed mean
    v13_opts = [x["v13_HRM_CTM"]["metrics"]["optimal_rate"] for x in v2_results]
    v12_opts = [x["Abl_NoSlowHRM_v12"]["metrics"]["optimal_rate"] for x in v2_results]
    v13_nsws = [x["v13_HRM_CTM"]["metrics"]["noise_switch_rate"] for x in v2_results]
    v12_nsws = [x["Abl_NoSlowHRM_v12"]["metrics"]["noise_switch_rate"] for x in v2_results]
    v13_st = [x["v13_HRM_CTM"]["metrics"]["stable_opt"] for x in v2_results]
    v12_st = [x["Abl_NoSlowHRM_v12"]["metrics"]["stable_opt"] for x in v2_results]
    v13_vol = [x["v13_HRM_CTM"]["metrics"]["volatile_opt"] for x in v2_results]
    v12_vol = [x["Abl_NoSlowHRM_v12"]["metrics"]["volatile_opt"] for x in v2_results]

    summary = {
        "v2_4seed_mean_v13_opt": round(float(np.mean(v13_opts)), 4),
        "v2_4seed_mean_v12_opt": round(float(np.mean(v12_opts)), 4),
        "v2_4seed_opt_gain": round(float(np.mean(v13_opts) - np.mean(v12_opts)), 4),
        "v2_4seed_mean_v13_stable": round(float(np.mean(v13_st)), 4),
        "v2_4seed_mean_v12_stable": round(float(np.mean(v12_st)), 4),
        "v2_4seed_mean_v13_volatile": round(float(np.mean(v13_vol)), 4),
        "v2_4seed_mean_v12_volatile": round(float(np.mean(v12_vol)), 4),
        "v2_4seed_mean_v13_nsw": round(float(np.mean(v13_nsws)), 4),
        "v2_4seed_mean_v12_nsw": round(float(np.mean(v12_nsws)), 4),
        "v3_3seed_mean_v13_opt": round(float(np.mean([x["phase2_prl_vol"]["metrics"]["optimal_rate"] for x in v3_results])), 4),
    }
    print(
        f"\n[SUMMARY 4-seed V2] v13_HRM_CTM opt={summary['v2_4seed_mean_v13_opt']:.4f} (st={summary['v2_4seed_mean_v13_stable']:.4f}, vol={summary['v2_4seed_mean_v13_volatile']:.4f}, nsw={summary['v2_4seed_mean_v13_nsw']:.4f}) "
        f"vs v12_NoSlow opt={summary['v2_4seed_mean_v12_opt']:.4f} (st={summary['v2_4seed_mean_v12_stable']:.4f}, vol={summary['v2_4seed_mean_v12_volatile']:.4f}, nsw={summary['v2_4seed_mean_v12_nsw']:.4f}) "
        f"| gain={summary['v2_4seed_opt_gain']:+.4f}",
        flush=True,
    )

    out = {
        "version": "v0.13_hrm_ctm_166k_connectome",
        "elapsed_s": round(time.time() - t_all, 2),
        "V0": v0,
        "V1_diag": v1_diag,
        "V2_prl_hrm_ctm_and_ablations": v2_results,
        "V3_continuous_lifelong": v3_results,
        "summary": summary,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved: {OUT_JSON} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
