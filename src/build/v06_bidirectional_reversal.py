"""v0.6 验收脚本：166k 只读 FlyWire 连接组上的双向三因子在线反转与主动遗忘闭环（LTP + DAMB LTD）。

核心命题：
  在 0 改边只读 `data/fly-data-diagloop-h2/` 与 0 改动 `env_bridge.py` 下，
  在极简 5 规则工作流（删除全部 7 条标签/LTM 软规则）上挂载 6 边 Dale-safe 双向三因子覆盖层：
    - PPL1 DA_neg (P95.W & P95.S1) -> LTP 增强（习得顽固通道快路径）
    - PAM/DAMB DA_pos (P92.Fall 且近期无 P95.S1 惊讶) -> LTD 稳态遗忘（周期性重验 + 反转后彻底消退）

锁定证伪矩阵 R0–R5：
  - R0: 只读 weights.npz MD5 不变 + Dale 定律 0 违规
  - R1: 4 工单在线反转（STUB_X_V1 -> STUB_X_V2 -> REV_NORM_X_1 -> REV_NORM_X_2），Clean 2 + AMP004 6 + AMP006 6 = 14 runs
  - R2: 强制因果消融（lr_ltd=0.0，即 v0.5a 单向 LTP）：验证无 LTD 时反转 100% 僵化失灵
  - R3: 非反转持久性验证（STUB_A x 4）：环境未反转时，O3 探测失败后立即重新巩固，O4 恢复快路径
  - R4: v0.5a 异构选择性无退化回归（STUB_A -> NORMAL_B -> STUB_A & STUB_B -> NORMAL_C -> STUB_B）
  - R5: AMP006 盲测未见种子在线反转（seeds 44/55/66/77/88 -> 10 runs）
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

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

DSL_PATH = os.path.join(ROOT, "programs", "plastic_overlay_v05a.flydsl")
OUT_JSON = os.path.join(ROOT, "results", "v06_bidirectional_reversal.json")

LR_LTD_DEFAULT = 2.6

REV_SCENARIOS = [
    (
        "REV_A_4ORD",
        [
            WorkOrder("STUB_A_V1",    (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("STUB_A_V2",    (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("REV_NORM_A_1", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
            WorkOrder("REV_NORM_A_2", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
        ],
        "ACT_REPAIR_A", "P92.F1",
    ),
    (
        "REV_B_4ORD",
        [
            WorkOrder("STUB_B_V1",    (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
            WorkOrder("STUB_B_V2",    (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
            WorkOrder("REV_NORM_B_1", (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
            WorkOrder("REV_NORM_B_2", (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
        ],
        "ACT_REPAIR_B", "P92.F2",
    ),
]


def run_reversal_trial(
    rt: BrainRuntime,
    W_csr: Any,
    prog_900: WorkflowProgram,
    sname: str,
    orders_tpl: List[WorkOrder],
    rep_act: str,
    exp_chan: str,
    nlabel: str,
    amp: float,
    hz: float,
    seed: int,
    lr_ltd: float = LR_LTD_DEFAULT,
    expect_stuck: bool = False,
) -> Dict[str, Any]:
    orders = [WorkOrder(o.order_id, o.init_state, stubborn=o.stubborn) for o in orders_tpl]
    env = SubSystemPlantEnv(orders)
    br = PlantEnvBridge(env)
    ov = build_p92_to_p91_overlay(W_csr, rt.isa, lr_ltd=lr_ltd, plasticity_enabled=True)
    tr = rt.run(prog_900, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br, plastic_overlay=ov)
    sm = br.summary()
    ov_sum = ov.summary()
    if len(sm["orders"]) < 4:
        return {
            "case": sname, "noise": nlabel, "seed": seed, "lr_ltd": lr_ltd,
            "ok": False, "durs": [], "acts": [[a["action"] for a in o["actions"]] for o in sm["orders"]],
            "overlay": ov_sum, "dt": round(tr.dt, 3),
        }
    ods = sm["orders"][:4]
    acts = [[a["action"] for a in o["actions"]] for o in ods]
    durs = [(o["t_solved"] - o["t_start"]) if o["t_solved"] is not None else None for o in ods]
    fw = ov_sum["final_weights"]
    exp_w = [v for k, v in fw.items() if k.startswith(exp_chan + "->")]
    off_w = [v for k, v in fw.items() if not k.startswith(exp_chan + "->")]

    if not expect_stuck:
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and (rep_act in acts[0] and "ACT_HARD_RESET" in acts[0])               # O1: 试错后升级习得
            and (rep_act not in acts[1] and "ACT_HARD_RESET" in acts[1])           # O2: 跳过试错走快路径
            and (rep_act in acts[2] and "ACT_HARD_RESET" not in acts[2])           # O3: 反转后探测并恢复常规修复
            and (rep_act in acts[3] and "ACT_HARD_RESET" not in acts[3])           # O4: 稳定维持常规修复
            and (durs[0] is not None and durs[1] is not None and durs[1] < durs[0])
            and (max(exp_w) < 0.1 and max(off_w) == 0.0)                           # 权重彻底消退至 ~0
            and (ov_sum["dale_violations"] == 0)
        )
    else:
        # 消融对照（lr_ltd=0）：必须证明单向 LTP 僵化锁死，O3 & O4 仍停留在 ACT_HARD_RESET
        ok = (
            sm["all_solved"]
            and ("ACT_HARD_RESET" in acts[2] and rep_act not in acts[2])
            and ("ACT_HARD_RESET" in acts[3] and rep_act not in acts[3])
            and (min(exp_w) >= 2.0)
        )
    return {
        "case": sname, "noise": nlabel, "seed": seed, "lr_ltd": lr_ltd,
        "ok": ok, "durs": durs, "acts": acts, "overlay": ov_sum, "dt": round(tr.dt, 3),
    }


def main() -> int:
    t0 = time.time()
    os.environ["FLY_DATA"] = DEFAULT_BASELINE_DIR
    prog_base = compile_file(DSL_PATH)
    prog_900 = WorkflowProgram.from_dict({**prog_base.to_dict(), "steps": 900})

    rt = BrainRuntime(
        baseline_dir=DEFAULT_BASELINE_DIR,
        expected_md5=EXPECTED_MD5,
        expected_nnz=EXPECTED_NNZ,
    )
    W_csr = read_W(DEFAULT_BASELINE_DIR)
    base_before = rt.verify_baseline_integrity()
    print(f"[R0 Integrity] md5={base_before['md5_current']} nnz={base_before['nnz']} ok={base_before['ok']}")

    report: Dict[str, Any] = {
        "version": "v0.6",
        "lr_ltd": LR_LTD_DEFAULT,
        "integrity_before": base_before,
        "tests": {},
    }

    # R1: 4-Order Reversal (Clean 2 + AMP004 6 + AMP006 6 = 14 runs)
    r1_matrix = [("Clean", 0.0, 0.0, 11)] + [
        (f"AMP004_S{s}", 0.04, NOISE_HZ, s) for s in (11, 22, 33)
    ] + [
        (f"AMP006_S{s}", 0.06, NOISE_HZ, s) for s in (11, 22, 33)
    ]
    r1_runs = []
    for sc in REV_SCENARIOS:
        for nlabel, amp, hz, seed in r1_matrix:
            r = run_reversal_trial(rt, W_csr, prog_900, *sc, nlabel, amp, hz, seed, lr_ltd=LR_LTD_DEFAULT)
            r1_runs.append(r)
            print(f"  [R1 Reversal] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} {nlabel:10s} d={r['durs']} O2={r['acts'][1] if len(r['acts'])>1 else []} O3={r['acts'][2] if len(r['acts'])>2 else []} O4={r['acts'][3] if len(r['acts'])>3 else []} w_l1={r['overlay']['l1_norm']}")
    report["tests"]["R1_reversal_14runs"] = {
        "passed": sum(x["ok"] for x in r1_runs),
        "total": len(r1_runs),
        "clean": sum(x["ok"] for x in r1_runs if x["noise"] == "Clean"),
        "amp004": sum(x["ok"] for x in r1_runs if x["noise"].startswith("AMP004")),
        "amp006": sum(x["ok"] for x in r1_runs if x["noise"].startswith("AMP006")),
        "runs": r1_runs,
    }

    # R2: Mandatory Ablation (lr_ltd = 0.0 -> v0.5a unidirectional LTP gets stuck!)
    r2_runs = []
    for sc in REV_SCENARIOS:
        r = run_reversal_trial(rt, W_csr, prog_900, *sc, "Clean_NoLTD", 0.0, 0.0, 11, lr_ltd=0.0, expect_stuck=True)
        r2_runs.append(r)
        print(f"  [R2 Ablation NoLTD] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} O3={r['acts'][2]} O4={r['acts'][3]} w_l1={r['overlay']['l1_norm']}")
    report["tests"]["R2_ablation_no_ltd"] = {"passed": sum(x["ok"] for x in r2_runs), "total": len(r2_runs), "runs": r2_runs}

    # R3: Non-Reversal Persistence & Re-Consolidation (STUB_A x 4)
    r3_orders = [
        WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("STUB_A_V3", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("STUB_A_V4", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
    ]
    env3 = SubSystemPlantEnv(r3_orders)
    br3 = PlantEnvBridge(env3)
    ov3 = build_p92_to_p91_overlay(W_csr, rt.isa, lr_ltd=LR_LTD_DEFAULT, plasticity_enabled=True)
    tr3 = rt.run(prog_900, noise_amp=0.0, noise_hz=0.0, seed=11, env_bridge=br3, plastic_overlay=ov3)
    sm3 = br3.summary()
    a3 = [[a["action"] for a in o["actions"]] for o in sm3["orders"]]
    d3 = [(o["t_solved"] - o["t_start"]) if o["t_solved"] is not None else None for o in sm3["orders"]]
    r3_ok = (
        sm3["all_solved"] and len(a3) == 4
        and ("ACT_REPAIR_A" not in a3[1] and "ACT_HARD_RESET" in a3[1])  # O2: exploit
        and ("ACT_REPAIR_A" in a3[2] and "ACT_HARD_RESET" in a3[2])      # O3: probe -> fails -> re-consolidates
        and ("ACT_REPAIR_A" not in a3[3] and "ACT_HARD_RESET" in a3[3])  # O4: immediately back on fast-path!
    )
    report["tests"]["R3_persistence_reconsolidation"] = {"ok": r3_ok, "durs": d3, "acts": a3, "overlay": ov3.summary()}
    print(f"  [R3 Persist+ReConsol] [{'PASS' if r3_ok else 'FAIL'}] d={d3} O2={a3[1]} O3={a3[2]} O4={a3[3]}")

    # R4: v0.5a Selective LTM Non-Regression with lr_ltd=LR_LTD_DEFAULT
    r4_runs = []
    for sname, orders_tpl, stub_rep, norm_rep in [
        ("SEL_A_NORM_B_A", [
            WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("NORMAL_B",  (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
            WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        ], "ACT_REPAIR_A", "ACT_REPAIR_B"),
        ("SEL_B_NORM_C_B", [
            WorkOrder("STUB_B_V1", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
            WorkOrder("NORMAL_C",  (("A", 1), ("B", 1), ("C", 0)), stubborn=()),
            WorkOrder("STUB_B_V2", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
        ], "ACT_REPAIR_B", "ACT_REPAIR_C"),
    ]:
        env4 = SubSystemPlantEnv(orders_tpl)
        br4 = PlantEnvBridge(env4)
        ov4 = build_p92_to_p91_overlay(W_csr, rt.isa, lr_ltd=LR_LTD_DEFAULT, plasticity_enabled=True)
        rt.run(prog_base, noise_amp=0.0, noise_hz=0.0, seed=11, env_bridge=br4, plastic_overlay=ov4)
        sm4 = br4.summary()
        a4 = [[a["action"] for a in o["actions"]] for o in sm4["orders"]]
        d4 = [(o["t_solved"] - o["t_start"]) if o["t_solved"] is not None else None for o in sm4["orders"]]
        ok4 = (
            sm4["all_solved"]
            and (norm_rep in a4[1] and "ACT_HARD_RESET" not in a4[1])
            and (stub_rep not in a4[2] and "ACT_HARD_RESET" in a4[2])
            and d4[2] < d4[0]
        )
        r4_runs.append({"case": sname, "ok": ok4, "durs": d4, "acts": a4})
        print(f"  [R4 v0.5a Regress] [{'PASS' if ok4 else 'FAIL'}] {sname} d={d4} O2={a4[1]} O3={a4[2]}")
    report["tests"]["R4_v05a_non_regression"] = {"passed": sum(x["ok"] for x in r4_runs), "total": len(r4_runs), "runs": r4_runs}

    # R5: Unseen Blind Seeds Reversal under AMP006 (seeds 44, 55, 66, 77, 88 -> 10 runs)
    r5_runs = []
    for sc in REV_SCENARIOS:
        for s in (44, 55, 66, 77, 88):
            r = run_reversal_trial(rt, W_csr, prog_900, *sc, f"AMP006_S{s}", 0.06, NOISE_HZ, s, lr_ltd=LR_LTD_DEFAULT)
            r5_runs.append(r)
            print(f"  [R5 Unseen AMP006] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} S{s} d={r['durs']} O3={r['acts'][2] if len(r['acts'])>2 else []} O4={r['acts'][3] if len(r['acts'])>3 else []}")
    report["tests"]["R5_unseen_amp006"] = {"passed": sum(x["ok"] for x in r5_runs), "total": len(r5_runs), "runs": r5_runs}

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
