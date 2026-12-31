"""v0.5b 验收脚本：WIN=12 施密特双阈值迟滞抗噪桥接（0 改边，0 修改 env_bridge.py）。

严格 R9 单变量对照：
  - Baseline v1.0 (`programs/selective_ltm_agent.flydsl`)：传统单阈值 `θ_on=1`（无迟滞/无不应期）
  - v0.5b Schmitt (`programs/selective_ltm_agent_v05b.flydsl`)：高频锁存器 WIN=12 施密特迟滞 + P90.S0 交接期不应期保护

测试矩阵：
  1. DSL 无损往返校验 + 只读 `weights.npz` MD5 完整性校验
  2. Clean (2 runs) + AMP004 (6 runs, seeds 11/22/33) 回归与延迟对比
  3. AMP006 Held-out (6 runs, seeds 11/22/33) v1.0 vs v0.5b 对照
  4. AMP006 Unseen (10 runs, seeds 44/55/66/77/88) v1.0 vs v0.5b 盲测对照（防过拟合）
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.runtime.dsl_compiler import compile_file, verify_roundtrip
from src.runtime.env_bridge import PlantEnvBridge, SubSystemPlantEnv, WorkOrder
from src.runtime.primitive_router import BrainRuntime, DEFAULT_BASELINE_DIR, NOISE_HZ, WorkflowProgram

SEL_V1_DSL = os.path.join(ROOT, "programs", "selective_ltm_agent.flydsl")
SEL_V05B_DSL = os.path.join(ROOT, "programs", "selective_ltm_agent_v05b.flydsl")
SEL_V05B_JSON = os.path.join(ROOT, "programs", "selective_ltm_agent_v05b.json")
OUT_JSON = os.path.join(ROOT, "results", "v05b_schmitt_amp006.json")

SCENARIOS = [
    (
        "SEL_A_NORM_B_A",
        [
            WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("NORMAL_B",  (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
            WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        ],
        "ACT_REPAIR_A", "ACT_REPAIR_B", "P94.SX", ("P96.SP", "P96.SA"),
    ),
    (
        "SEL_B_NORM_C_B",
        [
            WorkOrder("STUB_B_V1", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
            WorkOrder("NORMAL_C",  (("A", 1), ("B", 1), ("C", 0)), stubborn=()),
            WorkOrder("STUB_B_V2", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)),
        ],
        "ACT_REPAIR_B", "ACT_REPAIR_C", "P96.SP", ("P94.SX", "P96.SA"),
    ),
]


def eval_suite2_run(
    rt: BrainRuntime,
    prog: WorkflowProgram,
    sname: str,
    orders_tpl: List[WorkOrder],
    stub_rep: str,
    norm_rep: str,
    exp_tag: str,
    off_tags: Tuple[str, ...],
    nlabel: str,
    amp: float,
    hz: float,
    seed: int,
) -> Dict[str, Any]:
    orders = [WorkOrder(o.order_id, o.init_state, stubborn=o.stubborn) for o in orders_tpl]
    env = SubSystemPlantEnv(orders)
    br = PlantEnvBridge(env)
    tr = rt.run(prog, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
    sm = br.summary()
    od1, od2, od3 = sm["orders"]
    a1 = [a["action"] for a in od1["actions"]]
    a2 = [a["action"] for a in od2["actions"]]
    a3 = [a["action"] for a in od3["actions"]]
    d1 = (od1["t_solved"] - od1["t_start"]) if od1["t_solved"] is not None else None
    d2 = (od2["t_solved"] - od2["t_start"]) if od2["t_solved"] is not None else None
    d3 = (od3["t_solved"] - od3["t_start"]) if od3["t_solved"] is not None else None
    ltm_cnt = len(tr.times.get(rt.isa.node("P99.LTM"), []))
    tag_cnt = len(tr.times.get(rt.isa.node(exp_tag), []))
    off_cnt = sum(len(tr.times.get(rt.isa.node(ot), [])) for ot in off_tags)
    ok = (
        sm["all_solved"]
        and sm["invalid_commits"] == 0
        and (stub_rep in a1 and "ACT_HARD_RESET" in a1)
        and (norm_rep in a2 and "ACT_HARD_RESET" not in a2 and "ACT_COMMIT" in a2)
        and (stub_rep not in a3 and "ACT_HARD_RESET" in a3 and "ACT_COMMIT" in a3)
        and ltm_cnt >= 50 and tag_cnt >= 50 and (amp > 0 or off_cnt == 0)
        and (d1 is not None and d3 is not None and d3 < d1)
        and (amp > 0 or tr.idle == 0)
    )
    return {
        "case": sname,
        "noise": nlabel,
        "seed": seed,
        "ok": ok,
        "dur1": d1,
        "dur2_norm": d2,
        "dur3_revisit": d3,
        "acts1": a1,
        "acts2": a2,
        "acts3": a3,
        "ltm_cnt": ltm_cnt,
        "tag_cnt": tag_cnt,
        "off_tag_cnt": off_cnt,
        "idle": tr.idle,
        "dt": round(tr.dt, 3),
    }


def main() -> int:
    t0 = time.time()
    prog_v1 = compile_file(SEL_V1_DSL)
    prog_v05b = compile_file(SEL_V05B_DSL, SEL_V05B_JSON)

    rt = BrainRuntime(DEFAULT_BASELINE_DIR)
    base_init = rt.verify_baseline_integrity()
    vrep_v1 = rt.validate(prog_v1, strict=True)
    vrep_v05b = rt.validate(prog_v05b, strict=True)
    ok_rt_v05b, _, jl, dl = verify_roundtrip(prog_v05b)
    print(f"[Integrity] md5={base_init['md5_current']} nnz={base_init['nnz']} ok={base_init['ok']}")
    print(f"[DSL v0.5b] validate={vrep_v05b.ok} roundtrip={ok_rt_v05b} lines={jl}->{dl}")

    report: Dict[str, Any] = {
        "version": "v0.5b",
        "baseline_integrity_before": base_init,
        "dsl_roundtrip_ok": ok_rt_v05b,
        "groups": {},
    }

    # 1. Clean (2) + AMP004 (6) on both v1.0 and v0.5b
    clean_amp004_matrix = [("Clean", 0.0, 0.0, 11)] + [
        (f"AMP004_S{s}", 0.04, NOISE_HZ, s) for s in (11, 22, 33)
    ]
    for label, prog in [("v1_0_clean_amp004", prog_v1), ("v05b_clean_amp004", prog_v05b)]:
        runs = []
        for sc in SCENARIOS:
            for nlabel, amp, hz, seed in clean_amp004_matrix:
                runs.append(eval_suite2_run(rt, prog, *sc, nlabel, amp, hz, seed))
        passed = sum(1 for r in runs if r["ok"])
        clean_p = sum(1 for r in runs if r["noise"] == "Clean" and r["ok"])
        a4_p = sum(1 for r in runs if r["noise"].startswith("AMP004") and r["ok"])
        report["groups"][label] = {"passed": passed, "total": len(runs), "clean": clean_p, "amp004": a4_p, "runs": runs}
        print(f"[{label}] Total {passed}/{len(runs)} (Clean {clean_p}/2, AMP004 {a4_p}/6)")

    # Latency comparison on Clean + AMP004
    v1_r = report["groups"]["v1_0_clean_amp004"]["runs"]
    v5_r = report["groups"]["v05b_clean_amp004"]["runs"]
    lat_deltas = []
    for r1, r5 in zip(v1_r, v5_r):
        if r1["ok"] and r5["ok"]:
            for k in ("dur1", "dur2_norm", "dur3_revisit"):
                lat_deltas.append(r5[k] - r1[k])
    max_lat_delta = max(lat_deltas) if lat_deltas else None
    avg_lat_delta = round(sum(lat_deltas) / len(lat_deltas), 2) if lat_deltas else None
    report["latency_delta_clean_amp004"] = {"avg_ticks": avg_lat_delta, "max_ticks": max_lat_delta}
    print(f"[Latency Delta v0.5b - v1.0 on Clean+AMP004] avg={avg_lat_delta} ticks, max={max_lat_delta} ticks")

    # 2. AMP006 Held-out (seeds 11, 22, 33 -> 6 runs)
    amp006_s3 = [(f"AMP006_S{s}", 0.06, NOISE_HZ, s) for s in (11, 22, 33)]
    for label, prog in [("v1_0_amp006_s3", prog_v1), ("v05b_amp006_s3", prog_v05b)]:
        runs = []
        for sc in SCENARIOS:
            for nlabel, amp, hz, seed in amp006_s3:
                r = eval_suite2_run(rt, prog, *sc, nlabel, amp, hz, seed)
                runs.append(r)
                print(f"  [{label}] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} {nlabel} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) a2={r['acts2']} a3={r['acts3']}")
        passed = sum(1 for r in runs if r["ok"])
        report["groups"][label] = {"passed": passed, "total": len(runs), "runs": runs}
        print(f"[{label}] {passed}/{len(runs)}")

    # 3. AMP006 Unseen blind seeds (44, 55, 66, 77, 88 -> 10 runs)
    amp006_unseen = [(f"AMP006_S{s}", 0.06, NOISE_HZ, s) for s in (44, 55, 66, 77, 88)]
    for label, prog in [("v1_0_amp006_unseen", prog_v1), ("v05b_amp006_unseen", prog_v05b)]:
        runs = []
        for sc in SCENARIOS:
            for nlabel, amp, hz, seed in amp006_unseen:
                r = eval_suite2_run(rt, prog, *sc, nlabel, amp, hz, seed)
                runs.append(r)
                print(f"  [{label}] [{'PASS' if r['ok'] else 'FAIL'}] {r['case']} {nlabel} d=({r['dur1']},{r['dur2_norm']},{r['dur3_revisit']}) a2={r['acts2']} a3={r['acts3']}")
        passed = sum(1 for r in runs if r["ok"])
        report["groups"][label] = {"passed": passed, "total": len(runs), "runs": runs}
        print(f"[{label}] {passed}/{len(runs)}")

    base_after = rt.verify_baseline_integrity()
    report["baseline_integrity_after"] = base_after
    report["elapsed_s"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(f"[Done] Saved {OUT_JSON} in {report['elapsed_s']}s | md5_ok={base_after['ok']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
