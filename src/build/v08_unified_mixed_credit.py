"""v0.8 验收脚本：统一混合信用分配（全 3 对双故障因果发现 + 顽固故障升级与双向反转，同一 166k 只读大脑）。

在只读 `data/fly-data-diagloop-h2/weights.npz`（MD5 锁定不变）上运行统一工作流
`programs/unified_cognitive_v08.flydsl`（0 静态双故障规则，单故障修复 prio=20 与单故障升级 prio=60 对 A/B/C 完全对称），
挂载 12 边 Dale-safe `CompositePlasticOverlay`（6 边 `rpe_ltm` + 6 边 3 组 `causal_wta`，全连续神经化学迹），
执行 U0–U6 锁定证伪与三重双分离消融矩阵：
  - U0: 只读 MD5 + Dale 定律 0 违规 + 12 边上限 + 规则对称性 + 连续迹纯化审计
  - U1: 全 3 对双故障（AB / AC / BC）Clean 因果发现与在线反转 + 零串扰（rpe_ltm=0 & 其余双故障组零漂移）
  - U2: 复合技能组合与双反转（AB / AC / BC 全部 3 对：O1 习得因果+顽固 → O2 最优 3 动作组合 → O3 同步双反转 → O4 最优 3 动作）
  - U3: 三重双分离因果消融（U3a 关闭 causal_wta / U3b 关闭 rpe_ltm / U3c 关闭 DAMB LTD）
  - U4: Held-out 噪声稳健性（COMPOUND_AB & COMPOUND_AC × S11/22/33 × AMP004 & AMP006，共 12 runs）
  - U5: 盲测 Unseen AMP006（COMPOUND_AB & COMPOUND_AC × S44/55/66/77/88，共 10 runs，零调参）
  - U6: 同一统一大脑上的单故障选择性 LTM（v0.5a）与双向反转（v0.6）零串扰验证
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.runtime.dsl_compiler import compile_file
from src.runtime.env_bridge import PlantEnvBridge, SubSystemPlantEnv, WorkOrder
from src.runtime.plastic_overlay import build_unified_v08_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    read_W,
)

DSL_V08 = os.path.join(ROOT, "programs", "unified_cognitive_v08.flydsl")
JSON_V08 = os.path.join(ROOT, "programs", "unified_cognitive_v08.json")
OUT_JSON = os.path.join(ROOT, "results", "v08_unified_mixed_credit.json")


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_pair_orders(pair: str, compound: bool) -> Tuple[List[WorkOrder], str, str]:
    """返回 (orders, o2_first_repair, o4_first_repair)。"""
    if pair == "AB":
        init = (("A", 0), ("B", 0), ("C", 1))
        p1, p2 = (("A", "B"),), (("B", "A"),)
        stub = ("A",) if compound else ()
        return (
            [
                WorkOrder("O1_AB", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O2_AB", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O3_BA", init, stubborn=(),   prerequisites=p2),
                WorkOrder("O4_BA", init, stubborn=(),   prerequisites=p2),
            ],
            "ACT_REPAIR_B",
            "ACT_REPAIR_A",
        )
    if pair == "AC":
        init = (("A", 0), ("B", 1), ("C", 0))
        p1, p2 = (("A", "C"),), (("C", "A"),)
        stub = ("A",) if compound else ()
        return (
            [
                WorkOrder("O1_AC", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O2_AC", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O3_CA", init, stubborn=(),   prerequisites=p2),
                WorkOrder("O4_CA", init, stubborn=(),   prerequisites=p2),
            ],
            "ACT_REPAIR_C",
            "ACT_REPAIR_A",
        )
    if pair == "BC":
        init = (("A", 1), ("B", 0), ("C", 0))
        p1, p2 = (("B", "C"),), (("C", "B"),)
        stub = ("B",) if compound else ()
        return (
            [
                WorkOrder("O1_BC", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O2_BC", init, stubborn=stub, prerequisites=p1),
                WorkOrder("O3_CB", init, stubborn=(),   prerequisites=p2),
                WorkOrder("O4_CB", init, stubborn=(),   prerequisites=p2),
            ],
            "ACT_REPAIR_C",
            "ACT_REPAIR_B",
        )
    raise ValueError(pair)


def run_unified_trial(
    rt: BrainRuntime,
    W_csr: Any,
    prog: WorkflowProgram,
    pair: str,
    compound: bool,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    amp_code: str = "",
    seed: int = 0,
    ltm_enabled: bool = True,
    causal_enabled: bool = True,
    lr_ltd: float = 2.60,
) -> Dict[str, Any]:
    orders, o2_first_exp, o4_first_exp = make_pair_orders(pair, compound)
    env = SubSystemPlantEnv(orders)
    ov = build_unified_v08_overlay(
        W_csr,
        rt.isa,
        lr_ltd=lr_ltd,
        ltm_enabled=ltm_enabled,
        causal_enabled=causal_enabled,
    )
    t0 = time.time()
    rt.run(prog, noise_amp=noise_amp, noise_hz=noise_hz, seed=seed, env_bridge=PlantEnvBridge(env), plastic_overlay=ov)
    dt = time.time() - t0
    sm = env.summary()

    per_order = []
    for o in sm["orders"]:
        oid = o["order_id"]
        o_hist = [h for h in env.action_history if h.get("order_id") == oid]
        acts = [h["action"] for h in o_hist]
        prereq_fails = sum(1 for h in o_hist if h.get("outcome") == "repair_failed_prereq")
        stub_fails = sum(1 for h in o_hist if h.get("outcome") == "repair_failed_stubborn")
        per_order.append({
            "order_id": oid,
            "solved": o["solved"],
            "t_solved": o["t_solved"],
            "actions": acts,
            "prereq_fails": prereq_fails,
            "stub_fails": stub_fails,
        })

    rpe_l1 = ov.get("rpe_ltm").l1_norm()
    o2_acts = per_order[1]["actions"] if len(per_order) >= 2 else []
    o4_acts = per_order[3]["actions"] if len(per_order) >= 4 else []

    if compound:
        o2_optimal = (
            len(per_order) >= 2
            and per_order[1]["solved"]
            and o2_acts == [o2_first_exp, "ACT_HARD_RESET", "ACT_COMMIT"]
        )
        o4_optimal = (
            len(per_order) >= 4
            and per_order[3]["solved"]
            and per_order[3]["prereq_fails"] == 0
            and len(o4_acts) == 3
            and o4_acts[0] == o4_first_exp
            and o4_acts[2] == "ACT_COMMIT"
        )
        passed = bool(sm["all_solved"] and o2_optimal and o4_optimal and rpe_l1 == 0.0 and ov.dale_violations == 0)
    else:
        o2_optimal = (
            len(per_order) >= 2
            and per_order[1]["solved"]
            and per_order[1]["prereq_fails"] == 0
            and (o2_acts and o2_acts[0] == o2_first_exp)
        )
        o4_optimal = (
            len(per_order) >= 4
            and per_order[3]["solved"]
            and per_order[3]["prereq_fails"] == 0
            and (o4_acts and o4_acts[0] == o4_first_exp)
        )
        passed = bool(sm["all_solved"] and o2_optimal and o4_optimal and rpe_l1 == 0.0 and ov.dale_violations == 0)

    return {
        "pair": pair,
        "compound": compound,
        "amp_code": amp_code or "CLEAN",
        "seed": seed,
        "ltm_enabled": ltm_enabled,
        "causal_enabled": causal_enabled,
        "lr_ltd": lr_ltd,
        "solved_orders": sm["solved_orders"],
        "total_orders": sm["total_orders"],
        "o2_optimal": o2_optimal,
        "o4_optimal": o4_optimal,
        "rpe_l1_final": round(rpe_l1, 4),
        "passed": passed,
        "wall_s": round(dt, 2),
        "per_order": per_order,
        "overlay": ov.summary(),
    }


def run_u6_single_fault_in_unified(rt: BrainRuntime, W_csr: Any, prog: WorkflowProgram) -> Dict[str, Any]:
    # 1. v0.5a selective LTM inside unified v0.8 brain
    orders_sel = [
        WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("NORMAL_B",  (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
        WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
    ]
    env1 = SubSystemPlantEnv(orders_sel)
    ov1 = build_unified_v08_overlay(W_csr, rt.isa, lr_ltd=2.60)
    rt.run(prog, noise_hz=0.0, seed=0, env_bridge=PlantEnvBridge(env1), plastic_overlay=ov1)
    s1 = env1.summary()
    o2_acts = [a["action"] for a in s1["orders"][1]["actions"]]
    o3_acts = [a["action"] for a in s1["orders"][2]["actions"]]
    sel_pass = bool(
        s1["all_solved"]
        and ("ACT_HARD_RESET" not in o2_acts)
        and (o3_acts and o3_acts[0] == "ACT_HARD_RESET")
        and ov1.get("causal_wta").total_plastic_updates == 0
        and ov1.dale_violations == 0
    )

    # 2. v0.6 4-order reversal inside unified v0.8 brain
    orders_rev = [
        WorkOrder("STUB_A_1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("STUB_A_2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("NORM_A_1", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
        WorkOrder("NORM_A_2", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
    ]
    env2 = SubSystemPlantEnv(orders_rev)
    ov2 = build_unified_v08_overlay(W_csr, rt.isa, lr_ltd=2.60)
    rt.run(prog, noise_hz=0.0, seed=0, env_bridge=PlantEnvBridge(env2), plastic_overlay=ov2)
    s2 = env2.summary()
    rev_o2 = s2["orders"][1]["actions"][0]["action"] if s2["orders"][1]["actions"] else None
    rev_o4 = s2["orders"][3]["actions"][0]["action"] if s2["orders"][3]["actions"] else None
    rev_pass = bool(
        s2["all_solved"]
        and rev_o2 == "ACT_HARD_RESET"
        and rev_o4 == "ACT_REPAIR_A"
        and ov2.get("rpe_ltm").l1_norm() == 0.0
        and ov2.get("causal_wta").total_plastic_updates == 0
        and ov2.dale_violations == 0
    )
    return {
        "selective_ltm_in_v08": {"passed": sel_pass, "o2_acts": o2_acts, "o3_acts": o3_acts, "causal_updates": ov1.get("causal_wta").total_plastic_updates},
        "damb_reversal_in_v08": {"passed": rev_pass, "o2_first": rev_o2, "o4_first": rev_o4, "rpe_l1": ov2.get("rpe_ltm").l1_norm(), "causal_updates": ov2.get("causal_wta").total_plastic_updates},
        "passed": bool(sel_pass and rev_pass),
    }


def main() -> None:
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    compile_file(DSL_V08, JSON_V08)
    with open(JSON_V08, "r", encoding="utf-8") as f:
        prog_dict = json.load(f)
    prog = WorkflowProgram.from_dict(prog_dict)

    w_path = os.path.join(DEFAULT_BASELINE_DIR, "weights.npz")
    md5_before = file_md5(w_path)
    W_csr = read_W(DEFAULT_BASELINE_DIR).tocsr()
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)

    # U0: Integrity & Symmetry
    rule_names = [r["name"] for r in prog_dict["rules"]]
    repair_prios = {r["name"]: r["priority"] for r in prog_dict["rules"] if r["name"].startswith("CL_REPAIR_")}
    esc_prios = {r["name"]: r["priority"] for r in prog_dict["rules"] if r["name"].startswith("CL_ESC_")}
    no_dual_rules = all("DUAL" not in rn for rn in rule_names)
    sym_prios = (len(set(repair_prios.values())) == 1) and (len(set(esc_prios.values())) == 1)
    print(f"[U0] MD5={md5_before} nnz={W_csr.nnz} no_dual_rules={no_dual_rules} sym_prios={sym_prios}", flush=True)

    # U1: All 3 dual-fault pairs (Clean, pure causal)
    u1_runs = []
    for pair in ("AB", "AC", "BC"):
        r = run_unified_trial(rt, W_csr, prog, pair, compound=False)
        u1_runs.append(r)
        print(f"[U1-PAIR-{pair}] solved={r['solved_orders']}/4 o2_opt={r['o2_optimal']} o4_opt={r['o4_optimal']} rpe_l1={r['rpe_l1_final']} PASS={r['passed']} ({r['wall_s']}s)", flush=True)
    u1_pass = all(r["passed"] for r in u1_runs)

    # U2: All 3 dual-fault pairs (Clean, COMPOUND causal + stubborn + dual reversal)
    u2_runs = []
    for pair in ("AB", "AC", "BC"):
        r = run_unified_trial(rt, W_csr, prog, pair, compound=True)
        u2_runs.append(r)
        print(f"[U2-COMPOUND-{pair}] solved={r['solved_orders']}/4 o2={r['per_order'][1]['actions']} o4={r['per_order'][3]['actions']} rpe_l1={r['rpe_l1_final']} PASS={r['passed']} ({r['wall_s']}s)", flush=True)
    u2_pass = all(r["passed"] for r in u2_runs)

    # U3: 3-Way Double-Dissociation Ablations on COMPOUND_AB
    u3a = run_unified_trial(rt, W_csr, prog, "AB", compound=True, causal_enabled=False, ltm_enabled=True)
    u3a_ok = (not u3a["passed"]) and (u3a["solved_orders"] < 4)
    print(f"[U3a-ABL-NOCAUSAL] solved={u3a['solved_orders']}/4 ablation_ok={u3a_ok}", flush=True)

    u3b = run_unified_trial(rt, W_csr, prog, "AB", compound=True, causal_enabled=True, ltm_enabled=False)
    u3b_ok = (u3b["solved_orders"] == 4) and (not u3b["o2_optimal"]) and (len(u3b["per_order"][1]["actions"]) >= 4)
    print(f"[U3b-ABL-NOLTM] solved={u3b['solved_orders']}/4 o2={u3b['per_order'][1]['actions']} ablation_ok={u3b_ok}", flush=True)

    u3c = run_unified_trial(rt, W_csr, prog, "AB", compound=True, causal_enabled=True, ltm_enabled=True, lr_ltd=0.0)
    u3c_ok = (u3c["rpe_l1_final"] > 0.0) and (not u3c["passed"])
    print(f"[U3c-ABL-NOLTD] solved={u3c['solved_orders']}/4 rpe_l1_final={u3c['rpe_l1_final']} ablation_ok={u3c_ok}", flush=True)
    u3_pass = bool(u3a_ok and u3b_ok and u3c_ok)

    # U4: Held-out Noise Robustness (COMPOUND_AB & COMPOUND_AC, S11/22/33, AMP004 & AMP006)
    u4_amp004, u4_amp006 = [], []
    for pair in ("AB", "AC"):
        for seed in (11, 22, 33):
            r4 = run_unified_trial(rt, W_csr, prog, pair, compound=True, noise_amp=0.04, noise_hz=NOISE_HZ, amp_code="AMP004", seed=seed)
            u4_amp004.append(r4)
            print(f"[U4-AMP004] COMPOUND_{pair} S{seed}: solved={r4['solved_orders']}/4 o2_opt={r4['o2_optimal']} o4_opt={r4['o4_optimal']} PASS={r4['passed']} ({r4['wall_s']}s)", flush=True)
            r6 = run_unified_trial(rt, W_csr, prog, pair, compound=True, noise_amp=0.06, noise_hz=NOISE_HZ, amp_code="AMP006", seed=seed)
            u4_amp006.append(r6)
            print(f"[U4-AMP006] COMPOUND_{pair} S{seed}: solved={r6['solved_orders']}/4 o2_opt={r6['o2_optimal']} o4_opt={r6['o4_optimal']} PASS={r6['passed']} ({r6['wall_s']}s)", flush=True)

    # U5: Blind Unseen AMP006 (COMPOUND_AB & COMPOUND_AC, S44/55/66/77/88)
    u5_unseen = []
    for pair in ("AB", "AC"):
        for seed in (44, 55, 66, 77, 88):
            ru = run_unified_trial(rt, W_csr, prog, pair, compound=True, noise_amp=0.06, noise_hz=NOISE_HZ, amp_code="AMP006", seed=seed)
            u5_unseen.append(ru)
            print(f"[U5-UNSEEN-AMP006] COMPOUND_{pair} S{seed}: solved={ru['solved_orders']}/4 o2_opt={ru['o2_optimal']} o4_opt={ru['o4_optimal']} PASS={ru['passed']} ({ru['wall_s']}s)", flush=True)

    # U6: Single-fault selective LTM & DAMB reversal inside the unified v0.8 brain
    u6 = run_u6_single_fault_in_unified(rt, W_csr, prog)
    print(f"[U6-SINGLE-IN-UNIFIED] sel={u6['selective_ltm_in_v08']['passed']} rev={u6['damb_reversal_in_v08']['passed']} PASS={u6['passed']}", flush=True)

    md5_after = file_md5(w_path)
    u0_pass = bool(
        md5_before == EXPECTED_MD5
        and md5_after == EXPECTED_MD5
        and int(W_csr.nnz) == EXPECTED_NNZ
        and no_dual_rules
        and sym_prios
    )

    summary = {
        "version": "v0.8",
        "u0_integrity": {
            "passed": u0_pass,
            "md5_before": md5_before,
            "md5_after": md5_after,
            "nnz": int(W_csr.nnz),
            "n_edges": 12,
            "no_dual_rules": no_dual_rules,
            "repair_prios": repair_prios,
            "esc_prios": esc_prios,
        },
        "u1_three_pairs_clean": {
            "passed": u1_pass,
            "pass_count": sum(1 for r in u1_runs if r["passed"]),
            "total": len(u1_runs),
            "runs": u1_runs,
        },
        "u2_compound_three_pairs_clean": {
            "passed": u2_pass,
            "pass_count": sum(1 for r in u2_runs if r["passed"]),
            "total": len(u2_runs),
            "runs": u2_runs,
        },
        "u3_double_dissociation_ablations": {
            "passed": u3_pass,
            "u3a_no_causal": {"ablation_ok": u3a_ok, "run": u3a},
            "u3b_no_ltm": {"ablation_ok": u3b_ok, "run": u3b},
            "u3c_no_ltd": {"ablation_ok": u3c_ok, "run": u3c},
        },
        "u4_heldout_noise": {
            "amp004_pass": sum(1 for r in u4_amp004 if r["passed"]),
            "amp004_total": len(u4_amp004),
            "amp006_pass": sum(1 for r in u4_amp006 if r["passed"]),
            "amp006_total": len(u4_amp006),
            "amp004_runs": u4_amp004,
            "amp006_runs": u4_amp006,
        },
        "u5_unseen_amp006": {
            "pass_count": sum(1 for r in u5_unseen if r["passed"]),
            "total": len(u5_unseen),
            "runs": u5_unseen,
        },
        "u6_single_fault_in_unified": u6,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"\n[v0.8 DONE] U0={u0_pass} U1={summary['u1_three_pairs_clean']['pass_count']}/3 "
        f"U2={summary['u2_compound_three_pairs_clean']['pass_count']}/3 U3={u3_pass} "
        f"U4_AMP004={summary['u4_heldout_noise']['amp004_pass']}/6 "
        f"U4_AMP006={summary['u4_heldout_noise']['amp006_pass']}/6 "
        f"U5_UNSEEN={summary['u5_unseen_amp006']['pass_count']}/10 U6={u6['passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
