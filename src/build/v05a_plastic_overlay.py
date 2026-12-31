"""v0.5a 验收脚本：只读 FlyWire 连接组上的稀疏三因子可塑突触覆盖层（SparsePlasticOverlay / ΔW_mb）。

在只读 `data/fly-data-diagloop-p95-p99/`（MD5 锁定不变）上运行极简工作流 `plastic_overlay_v05a.flydsl`
（删除全部 8 条升级/巩固/标签/LTM 软规则，仅保留基础感觉运动反射），执行 T0–T6 证伪矩阵：
  - T0: 只读 weights.npz MD5 不变 + Dale 定律 0 违规 + ||ΔW_mb||_1 / ||W_frozen||_1 审计
  - T1: Clean 2/2 异构选择性记忆闭环（STUB_A->NORM_B->STUB_A & STUB_B->NORM_C->STUB_B）
  - T2: AMP004 6/6 噪声稳健性（seeds 11/22/33）
  - T3: AMP006 6/6 强噪声压力测试（seeds 11/22/33）
  - T4: 强制因果消融（ΔW_mb ≡ 0 / plasticity_enabled=False）：验证二访加速完全消失
  - T5: 健康/普通单故障零串扰回归（||ΔW_mb||_1 == 0, LTM == 0, 无误触发 ACT_HARD_RESET）
  - T6: 1000-tick 强噪声癫痫稳定性测试（满权重 ΔW_mb 下无失控放电）
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.runtime.dsl_compiler import compile_file
from src.runtime.env_bridge import PlantEnvBridge, SubSystemPlantEnv, WorkOrder
from src.runtime.plastic_overlay import build_p92_to_p91_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    read_W,
)

TOPO_DIR = DEFAULT_BASELINE_DIR
EXPECTED_TOPO_MD5 = EXPECTED_MD5
EXPECTED_TOPO_NNZ = EXPECTED_NNZ

DSL_PATH = os.path.join(ROOT, "programs", "plastic_overlay_v05a.flydsl")
JSON_PATH = os.path.join(ROOT, "programs", "plastic_overlay_v05a.json")
OUT_JSON = os.path.join(ROOT, "results", "v05a_plastic_overlay.json")

SCENARIOS = [
    (
        "SEL_A_NORM_B_A",
        [
            WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("NORMAL_B",  (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
            WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        ],
        "ACT_REPAIR_A", "ACT_REPAIR_B", "P92.F1",
    ),
    (
        "SEL_B_NORM_C_B",
        [
            WorkOrder("STUB_B_V1", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
            WorkOrder("NORMAL_C",  (("A", 1), ("B", 1), ("C", 0)), stubborn=()),
            WorkOrder("STUB_B_V2", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
        ],
        "ACT_REPAIR_B", "ACT_REPAIR_C", "P92.F2",
    ),
]


def run_selective_trial(
    rt: BrainRuntime,
    W_csr: Any,
    prog: WorkflowProgram,
    sname: str,
    orders_tpl: List[WorkOrder],
    stub_rep: str,
    norm_rep: str,
    exp_chan: str,
    nlabel: str,
    amp: float,
    hz: float,
    seed: int,
    plasticity_enabled: bool = True,
) -> Dict[str, Any]:
    orders = [WorkOrder(o.order_id, o.init_state, stubborn=o.stubborn) for o in orders_tpl]
    env = SubSystemPlantEnv(orders)
    br = PlantEnvBridge(env)
    ov = build_p92_to_p91_overlay(W_csr, rt.isa, plasticity_enabled=plasticity_enabled)
    tr = rt.run(prog, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br, plastic_overlay=ov)
    sm = br.summary()
    ov_sum = ov.summary()
    if len(sm["orders"]) < 3:
        return {
            "case": sname, "noise": nlabel, "seed": seed, "plasticity_enabled": plasticity_enabled,
            "ok": False, "dur1": None, "dur2_norm": None, "dur3_revisit": None, "speedup_pct": None,
            "acts1": [], "acts2": [], "acts3": [], "overlay": ov_sum, "idle": tr.idle, "dt": round(tr.dt, 3),
        }
    od1, od2, od3 = sm["orders"][:3]
    a1 = [a["action"] for a in od1["actions"]]
    a2 = [a["action"] for a in od2["actions"]]
    a3 = [a["action"] for a in od3["actions"]]
    d1 = (od1["t_solved"] - od1["t_start"]) if od1["t_solved"] is not None else None
    d2 = (od2["t_solved"] - od2["t_start"]) if od2["t_solved"] is not None else None
    d3 = (od3["t_solved"] - od3["t_start"]) if od3["t_solved"] is not None else None
    speedup = round(100.0 * (1.0 - d3 / d1), 1) if (d1 and d3) else None

    # 验证目标通道权重增强且非目标通道权重保持 0
    fw = ov_sum["final_weights"]
    exp_w = [v for k, v in fw.items() if k.startswith(exp_chan + "->")]
    off_w = [v for k, v in fw.items() if not k.startswith(exp_chan + "->")]

    if plasticity_enabled:
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and (stub_rep in a1 and "ACT_HARD_RESET" in a1)
            and (norm_rep in a2 and "ACT_HARD_RESET" not in a2 and "ACT_COMMIT" in a2)
            and (stub_rep not in a3 and "ACT_HARD_RESET" in a3 and "ACT_COMMIT" in a3)
            and (d1 is not None and d3 is not None and d3 < d1)
            and (ov_sum["dale_violations"] == 0)
            and (min(exp_w) >= 1.5 and max(off_w) == 0.0)
            and (amp > 0 or tr.idle == 0)
        )
    else:
        # 消融对照：关闭可塑性后必须丧失二访免试错加速（O3 必须重新经历 stub_rep 试错）
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and (stub_rep in a3 and "ACT_HARD_RESET" in a3)
            and (ov_sum["l1_norm"] == 0.0)
            and (ov_sum["total_inject_events"] == 0)
        )

    return {
        "case": sname,
        "noise": nlabel,
        "seed": seed,
        "plasticity_enabled": plasticity_enabled,
        "ok": ok,
        "dur1": d1,
        "dur2_norm": d2,
        "dur3_revisit": d3,
        "speedup_pct": speedup,
        "acts1": a1,
        "acts2": a2,
        "acts3": a3,
        "overlay": ov_sum,
        "idle": tr.idle,
        "dt": round(tr.dt, 3),
    }


def main() -> int:
    t0 = time.time()
    os.environ["FLY_DATA"] = TOPO_DIR
    prog = compile_file(DSL_PATH, JSON_PATH)

    rt = BrainRuntime(
        baseline_dir=TOPO_DIR,
        expected_md5=EXPECTED_TOPO_MD5,
        expected_nnz=EXPECTED_TOPO_NNZ,
    )
    W_csr = read_W(TOPO_DIR)
    w_frozen_l1 = float(np.sum(np.abs(W_csr.data)))
    base_before = rt.verify_baseline_integrity()
    rt.validate(prog, strict=True)
    print(f"[T0 Integrity] md5={base_before['md5_current']} nnz={base_before['nnz']} ||W_frozen||_1={w_frozen_l1:.2f} ok={base_before['ok']}")

    report: Dict[str, Any] = {
        "version": "v0.5a",
        "topology_dir": "data/fly-data-diagloop-h2",
        "w_frozen_l1": round(w_frozen_l1, 2),
        "integrity_before": base_before,
        "tests": {},
    }

    # T1: Clean 2/2
    t1_runs = []
    for sc in SCENARIOS:
        r = run_selective_trial(rt, W_csr, prog, *sc, "Clean", 0.0, 0.0, 11, plasticity_enabled=True)
        t1_runs.append(r)
        print(f"  [T1 Clean] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) speedup={r['speedup_pct']}% a2={r['acts2']} a3={r['acts3']} w_l1={r['overlay']['l1_norm']}")
    report["tests"]["T1_clean"] = {"passed": sum(x["ok"] for x in t1_runs), "total": len(t1_runs), "runs": t1_runs}

    # T2: AMP004 6/6
    t2_runs = []
    for sc in SCENARIOS:
        for s in (11, 22, 33):
            r = run_selective_trial(rt, W_csr, prog, *sc, f"AMP004_S{s}", 0.04, NOISE_HZ, s, plasticity_enabled=True)
            t2_runs.append(r)
            print(f"  [T2 AMP004] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} S{s} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) speedup={r['speedup_pct']}% a2={r['acts2']} a3={r['acts3']}")
    report["tests"]["T2_amp004"] = {"passed": sum(x["ok"] for x in t2_runs), "total": len(t2_runs), "runs": t2_runs}

    # T3: AMP006 6/6 stress test
    t3_runs = []
    for sc in SCENARIOS:
        for s in (11, 22, 33):
            r = run_selective_trial(rt, W_csr, prog, *sc, f"AMP006_S{s}", 0.06, NOISE_HZ, s, plasticity_enabled=True)
            t3_runs.append(r)
            print(f"  [T3 AMP006] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} S{s} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) speedup={r['speedup_pct']}% a2={r['acts2']} a3={r['acts3']}")
    report["tests"]["T3_amp006"] = {"passed": sum(x["ok"] for x in t3_runs), "total": len(t3_runs), "runs": t3_runs}

    # T4: Mandatory Ablation (ΔW_mb ≡ 0)
    t4_runs = []
    for sc in SCENARIOS:
        r = run_selective_trial(rt, W_csr, prog, *sc, "Clean_Ablation", 0.0, 0.0, 11, plasticity_enabled=False)
        t4_runs.append(r)
        print(f"  [T4 Ablation ΔW≡0] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) a3={r['acts3']} w_l1={r['overlay']['l1_norm']}")
    report["tests"]["T4_ablation_zero_plasticity"] = {"passed": sum(x["ok"] for x in t4_runs), "total": len(t4_runs), "runs": t4_runs}

    # T5: Zero-Crosstalk Regression (Healthy + Single Normal Fault, Clean + AMP004)
    prog_short = WorkflowProgram.from_dict({**prog.to_dict(), "steps": 240})
    t5_runs = []
    for cname, st, amp, seed in [
        ("HEALTHY_Clean", (("A", 1), ("B", 1), ("C", 1)), 0.0, 11),
        ("HEALTHY_AMP004", (("A", 1), ("B", 1), ("C", 1)), 0.04, 11),
        ("FAULT_A_Clean", (("A", 0), ("B", 1), ("C", 1)), 0.0, 11),
        ("FAULT_A_AMP004", (("A", 0), ("B", 1), ("C", 1)), 0.04, 11),
    ]:
        env = SubSystemPlantEnv([WorkOrder(cname, st)])
        br = PlantEnvBridge(env)
        ov = build_p92_to_p91_overlay(W_csr, rt.isa, plasticity_enabled=True)
        tr = rt.run(prog_short, noise_amp=amp, noise_hz=(NOISE_HZ if amp > 0 else 0.0), seed=seed, env_bridge=br, plastic_overlay=ov)
        sm = br.summary()
        od = sm["orders"][0]
        acts = [a["action"] for a in od["actions"]]
        ltm_cnt = len(tr.times.get(rt.isa.node("P99.LTM"), []))
        ov_sum = ov.summary()
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and ("ACT_HARD_RESET" not in acts)
            and ltm_cnt == 0
            and ov_sum["l1_norm"] == 0.0
            and ov_sum["dale_violations"] == 0
            and (amp > 0 or tr.idle == 0)
        )
        t5_runs.append({"case": cname, "ok": ok, "t_solved": od["t_solved"], "actions": acts, "ltm_cnt": ltm_cnt, "w_l1": ov_sum["l1_norm"], "idle": tr.idle})
        print(f"  [T5 Crosstalk] [{'PASS' if ok else 'FAIL'}] {cname} t={od['t_solved']} acts={acts} LTM={ltm_cnt} w_l1={ov_sum['l1_norm']} idle={tr.idle}")
    report["tests"]["T5_zero_crosstalk"] = {"passed": sum(x["ok"] for x in t5_runs), "total": len(t5_runs), "runs": t5_runs}

    # T6: 1,000-tick Seizure Stability under AMP006 + NOISE_HZ=1.2 with fully potentiated ΔW_mb
    prog_1000 = WorkflowProgram.from_dict({**prog.to_dict(), "steps": 1000})
    ov_max = build_p92_to_p91_overlay(W_csr, rt.isa, plasticity_enabled=False)
    ov_max.reset(rt.isa)
    ov_max.w[:] = ov_max.w_max
    # Wrap reset so BrainRuntime.run preserves saturated w_max
    _orig_reset = ov_max.reset
    def _keep_max_reset(isa):
        _orig_reset(isa)
        ov_max.w[:] = ov_max.w_max
    ov_max.reset = _keep_max_reset
    tr_1000 = rt.run(prog_1000, noise_amp=0.06, noise_hz=NOISE_HZ, seed=11, plastic_overlay=ov_max)
    mean_sp = round(tr_1000.total / 1000.0, 2)
    t6_ok = (tr_1000.total < 200000) and (ov_max.dale_violations == 0)
    report["tests"]["T6_seizure_1000ticks"] = {
        "ok": t6_ok,
        "steps": 1000,
        "total_spikes": tr_1000.total,
        "mean_spikes_per_tick": mean_sp,
        "w_l1_max": round(ov_max.l1_norm(), 4),
        "w_l1_ratio_pct": round(100.0 * ov_max.l1_norm() / w_frozen_l1, 5),
        "dale_violations": ov_max.dale_violations,
    }
    print(f"  [T6 Seizure 1000t] [{'PASS' if t6_ok else 'FAIL'}] total={tr_1000.total} mean={mean_sp}/tick ||ΔW||_1={ov_max.l1_norm():.2f} ({100.0*ov_max.l1_norm()/w_frozen_l1:.5f}%)")

    base_after = rt.verify_baseline_integrity()
    report["integrity_after"] = base_after
    report["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"[Done] Saved {OUT_JSON} in {report['elapsed_s']}s | md5_ok={base_after['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
