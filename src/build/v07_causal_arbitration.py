"""v0.7 验收脚本：连续神经化学迹纯化 + 双故障因果前置发现与在线极性反转（Causal Arbitration on Read-Only h2）。

在只读 `data/fly-data-diagloop-h2/weights.npz`（MD5 锁定不变）上运行零静态双故障优先级规则
`programs/causal_arbitration_v07.flydsl`（删除全部 `CL_DUAL_*` 规则，单故障 `CL_REPAIR_A/B/C` 对等 `prio=20`），
由 2 条 Dale-safe E→E 动作门控三因子可塑突触（`P92.SC -> P93.SetA/SetB`，受 `P92.SA|P92.SB` 局域分流抑制与
侧抑制竞争，零离散整数时钟）承担隐藏因果顺序发现与在线极性反转，执行 T0–T6 锁定证伪矩阵：
  - T0: 只读 weights.npz MD5 不变 + Dale 定律 0 违规 + 连续神经化学迹纯化审计（0 离散时钟）
  - T1: Clean 4/4 双向因果发现与在线极性反转 + 通道置换/初始权重镜像不变性（4 组）
  - T2: 强制因果消融 #1（plasticity_enabled=False）：验证冻结可塑性后完全无法发现/反转不兼容极性
  - T3: 强制因果消融 #2（lr_punish=0.0, lr_rebound=0.0）：验证切断多巴胺惩罚/拮抗信号后无法反转
  - T4: Held-out 噪声稳健性（AMP004 6/6 + AMP006 6/6，seeds 11/22/33，双向）
  - T5: 盲测 Unseen AMP006（seeds 44/55/66/77/88，双向共 10 runs，零调参）
  - T6: 连续迹纯化后 v0.5a（选择性 LTM）与 v0.6（双向反转）Clean 零退化回归验证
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
from src.runtime.plastic_overlay import build_causal_dual_fault_overlay, build_p92_to_p91_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    read_W,
)


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

DSL_V07 = os.path.join(ROOT, "programs", "causal_arbitration_v07.flydsl")
JSON_V07 = os.path.join(ROOT, "programs", "causal_arbitration_v07.json")
JSON_V05A = os.path.join(ROOT, "programs", "plastic_overlay_v05a.json")
OUT_JSON = os.path.join(ROOT, "results", "v07_causal_arbitration.json")


def make_causal_orders(direction: str) -> List[WorkOrder]:
    if direction == "A_REQ_B_TO_B_REQ_A":
        return [
            WorkOrder("O1_A_REQ_B", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("A", "B"),)),
            WorkOrder("O2_A_REQ_B", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("A", "B"),)),
            WorkOrder("O3_B_REQ_A", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("B", "A"),)),
            WorkOrder("O4_B_REQ_A", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("B", "A"),)),
        ]
    elif direction == "B_REQ_A_TO_A_REQ_B":
        return [
            WorkOrder("O1_B_REQ_A", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("B", "A"),)),
            WorkOrder("O2_B_REQ_A", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("B", "A"),)),
            WorkOrder("O3_A_REQ_B", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("A", "B"),)),
            WorkOrder("O4_A_REQ_B", (("A", 0), ("B", 0), ("C", 1)), prerequisites=(("A", "B"),)),
        ]
    raise ValueError(direction)


def run_causal_trial(
    rt: BrainRuntime,
    W_csr: Any,
    prog: WorkflowProgram,
    direction: str,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    amp_code: str = "",
    seed: int = 0,
    w_init_pair: Tuple[float, float] = (1.50, 1.00),
    plasticity_enabled: bool = True,
    lr_punish: float = 2.00,
    lr_rebound: float = 1.60,
) -> Dict[str, Any]:
    orders = make_causal_orders(direction)
    env = SubSystemPlantEnv(orders)
    bridge = PlantEnvBridge(env)
    overlay = build_causal_dual_fault_overlay(
        W_csr,
        rt.isa,
        w_init_pair=w_init_pair,
        lr_punish=lr_punish,
        lr_rebound=lr_rebound,
        plasticity_enabled=plasticity_enabled,
    )
    t0 = time.time()
    rt.run(prog, noise_amp=noise_amp, noise_hz=noise_hz, seed=seed, env_bridge=bridge, plastic_overlay=overlay)
    dt = time.time() - t0
    summ = env.summary()

    # 检查每个工单的前置失败次数与首动动作
    per_order = []
    for o in summ["orders"]:
        oid = o["order_id"]
        o_hist = [h for h in env.action_history if h.get("order_id") == oid]
        prereq_fails = sum(1 for h in o_hist if h.get("outcome") == "repair_failed_prereq")
        first_act = o_hist[0]["action"] if o_hist else None
        per_order.append({
            "order_id": oid,
            "solved": o["solved"],
            "t_solved": o["t_solved"],
            "first_action": first_act,
            "prereq_fails": prereq_fails,
            "n_actions": len(o["actions"]),
        })

    # 验收判据：4/4 工单全部解决，且 O2（固化验证）与 O4（反转后固化验证）均 0 次前置失败
    o2_clean = (len(per_order) >= 2 and per_order[1]["solved"] and per_order[1]["prereq_fails"] == 0)
    o4_clean = (len(per_order) >= 4 and per_order[3]["solved"] and per_order[3]["prereq_fails"] == 0)
    passed = bool(summ["all_solved"] and o2_clean and o4_clean and overlay.dale_violations == 0)

    return {
        "direction": direction,
        "amp_code": amp_code or "CLEAN",
        "seed": seed,
        "w_init_pair": list(w_init_pair),
        "plasticity_enabled": plasticity_enabled,
        "lr_punish": lr_punish,
        "lr_rebound": lr_rebound,
        "solved_orders": summ["solved_orders"],
        "total_orders": summ["total_orders"],
        "o2_zero_fail": o2_clean,
        "o4_zero_fail": o4_clean,
        "passed": passed,
        "wall_s": round(dt, 2),
        "per_order": per_order,
        "overlay": overlay.summary(),
        "w_history": overlay.w_history,
    }


def run_regression_v05a_v06(rt: BrainRuntime, W_csr: Any) -> Dict[str, Any]:
    with open(JSON_V05A, "r", encoding="utf-8") as f:
        d = json.load(f)
    prog_v05a = WorkflowProgram.from_dict(d)
    d_v06 = dict(d)
    d_v06["steps"] = 900
    prog_v06 = WorkflowProgram.from_dict(d_v06)

    # v0.5a SEL_A_NORM_B_A
    orders_05a = [
        WorkOrder("STUB_A_V1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("NORMAL_B",  (("A", 1), ("B", 0), ("C", 1)), stubborn=()),
        WorkOrder("STUB_A_V2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
    ]
    env1 = SubSystemPlantEnv(orders_05a)
    ov1 = build_p92_to_p91_overlay(W_csr, rt.isa, lr=0.20, lr_ltd=0.0)
    rt.run(prog_v05a, noise_hz=0.0, seed=0, env_bridge=PlantEnvBridge(env1), plastic_overlay=ov1)
    s1 = env1.summary()
    v05a_o2_acts = [a["action"] for a in s1["orders"][1]["actions"]]
    v05a_o3_acts = [a["action"] for a in s1["orders"][2]["actions"]]
    v05a_pass = bool(
        s1["all_solved"]
        and ("ACT_HARD_RESET" not in v05a_o2_acts)
        and (v05a_o3_acts and v05a_o3_acts[0] == "ACT_HARD_RESET")
        and ov1.dale_violations == 0
    )

    # v0.6 REV_A (STUB_A x 2 -> NORM_A x 2)
    orders_06 = [
        WorkOrder("STUB_A_1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("STUB_A_2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        WorkOrder("NORM_A_1", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
        WorkOrder("NORM_A_2", (("A", 0), ("B", 1), ("C", 1)), stubborn=()),
    ]
    env2 = SubSystemPlantEnv(orders_06)
    ov2 = build_p92_to_p91_overlay(W_csr, rt.isa, lr=0.20, lr_ltd=2.6)
    rt.run(prog_v06, noise_hz=0.0, seed=0, env_bridge=PlantEnvBridge(env2), plastic_overlay=ov2)
    s2 = env2.summary()
    v06_o2_first = s2["orders"][1]["actions"][0]["action"] if s2["orders"][1]["actions"] else None
    v06_o4_first = s2["orders"][3]["actions"][0]["action"] if s2["orders"][3]["actions"] else None
    v06_pass = bool(
        s2["all_solved"]
        and v06_o2_first == "ACT_HARD_RESET"
        and v06_o4_first == "ACT_REPAIR_A"
        and ov2.l1_norm() == 0.0
        and ov2.dale_violations == 0
    )

    return {
        "v05a_clean_sel_a": {"passed": v05a_pass, "solved": s1["solved_orders"], "o2_acts": v05a_o2_acts, "o3_acts": v05a_o3_acts, "w_l1": ov1.l1_norm()},
        "v06_clean_rev_a": {"passed": v06_pass, "solved": s2["solved_orders"], "o2_first": v06_o2_first, "o4_first": v06_o4_first, "w_l1": ov2.l1_norm()},
        "passed": bool(v05a_pass and v06_pass),
    }


def main() -> None:
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    compile_file(DSL_V07, JSON_V07)
    with open(JSON_V07, "r", encoding="utf-8") as f:
        prog_dict = json.load(f)
    prog = WorkflowProgram.from_dict(prog_dict)

    w_path = os.path.join(DEFAULT_BASELINE_DIR, "weights.npz")
    md5_before = file_md5(w_path)
    W_csr = read_W(DEFAULT_BASELINE_DIR).tocsr()
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)

    # T0: Read-only connectome + rule symmetry + continuous-trace purification check
    rule_names = [r["name"] for r in prog_dict["rules"]]
    repair_prios = {r["name"]: r["priority"] for r in prog_dict["rules"] if r["name"].startswith("CL_REPAIR_")}
    no_dual_rules = all("DUAL" not in rn for rn in rule_names)
    sym_prios = len(set(repair_prios.values())) == 1
    with open(os.path.join(ROOT, "src", "runtime", "plastic_overlay.py"), "r", encoding="utf-8") as f:
        po_src = f.read()
    zero_discrete_timers = ("last_inhib_t" not in po_src) and ("last_inject_inhib_t" not in po_src) and ("last_surprise_t" not in po_src)

    print(f"[T0] MD5={md5_before} nnz={W_csr.nnz} no_dual_rules={no_dual_rules} sym_prios={sym_prios} ({repair_prios}) zero_discrete_timers={zero_discrete_timers}", flush=True)

    # T1: Clean 4/4 bidirectional + initial-weight mirror (channel permutation invariance)
    t1_runs = []
    for direction in ("A_REQ_B_TO_B_REQ_A", "B_REQ_A_TO_A_REQ_B"):
        for w_pair in ((1.50, 1.00), (1.00, 1.50)):
            r = run_causal_trial(rt, W_csr, prog, direction, w_init_pair=w_pair)
            t1_runs.append(r)
            print(f"[T1] {direction} w_init={w_pair}: solved={r['solved_orders']}/4 o2_0f={r['o2_zero_fail']} o4_0f={r['o4_zero_fail']} PASS={r['passed']} ({r['wall_s']}s)", flush=True)
    t1_pass = all(r["passed"] for r in t1_runs)

    # T2: Mandatory Ablation #1 (plasticity_enabled=False)
    t2_runs = []
    for direction in ("A_REQ_B_TO_B_REQ_A", "B_REQ_A_TO_A_REQ_B"):
        r = run_causal_trial(rt, W_csr, prog, direction, plasticity_enabled=False)
        ablation_ok = (not r["passed"]) and (r["solved_orders"] < 4) and (r["overlay"]["total_plastic_updates"] == 0)
        r["ablation_verified"] = ablation_ok
        t2_runs.append(r)
        print(f"[T2-ABL-FREEZE] {direction}: solved={r['solved_orders']}/4 updates={r['overlay']['total_plastic_updates']} ablation_ok={ablation_ok}", flush=True)
    t2_pass = all(r["ablation_verified"] for r in t2_runs)

    # T3: Mandatory Ablation #2 (DA_neg decoupled: lr_punish=0.0, lr_rebound=0.0)
    t3_runs = []
    for direction in ("A_REQ_B_TO_B_REQ_A", "B_REQ_A_TO_A_REQ_B"):
        r = run_causal_trial(rt, W_csr, prog, direction, lr_punish=0.0, lr_rebound=0.0)
        ablation_ok = (not r["passed"]) and (r["solved_orders"] < 4) and (r["overlay"]["total_plastic_updates"] == 0)
        r["ablation_verified"] = ablation_ok
        t3_runs.append(r)
        print(f"[T3-ABL-NODA] {direction}: solved={r['solved_orders']}/4 updates={r['overlay']['total_plastic_updates']} ablation_ok={ablation_ok}", flush=True)
    t3_pass = all(r["ablation_verified"] for r in t3_runs)

    # T4: Held-out Noise Robustness (AMP004 + AMP006, seeds 11/22/33, both directions)
    t4_amp004, t4_amp006 = [], []
    for direction in ("A_REQ_B_TO_B_REQ_A", "B_REQ_A_TO_A_REQ_B"):
        for seed in (11, 22, 33):
            r4 = run_causal_trial(rt, W_csr, prog, direction, noise_amp=0.04, noise_hz=NOISE_HZ, amp_code="AMP004", seed=seed)
            t4_amp004.append(r4)
            print(f"[T4-AMP004] {direction} S{seed}: solved={r4['solved_orders']}/4 o2_0f={r4['o2_zero_fail']} o4_0f={r4['o4_zero_fail']} PASS={r4['passed']} ({r4['wall_s']}s)", flush=True)
            r6 = run_causal_trial(rt, W_csr, prog, direction, noise_amp=0.06, noise_hz=NOISE_HZ, amp_code="AMP006", seed=seed)
            t4_amp006.append(r6)
            print(f"[T4-AMP006] {direction} S{seed}: solved={r6['solved_orders']}/4 o2_0f={r6['o2_zero_fail']} o4_0f={r6['o4_zero_fail']} PASS={r6['passed']} ({r6['wall_s']}s)", flush=True)

    # T5: Blind Unseen AMP006 (seeds 44/55/66/77/88, both directions)
    t5_unseen = []
    for direction in ("A_REQ_B_TO_B_REQ_A", "B_REQ_A_TO_A_REQ_B"):
        for seed in (44, 55, 66, 77, 88):
            ru = run_causal_trial(rt, W_csr, prog, direction, noise_amp=0.06, noise_hz=NOISE_HZ, amp_code="AMP006", seed=seed)
            t5_unseen.append(ru)
            print(f"[T5-UNSEEN-AMP006] {direction} S{seed}: solved={ru['solved_orders']}/4 o2_0f={ru['o2_zero_fail']} o4_0f={ru['o4_zero_fail']} PASS={ru['passed']} ({ru['wall_s']}s)", flush=True)

    # T6: Continuous-trace purification non-regression on v0.5a & v0.6
    t6_reg = run_regression_v05a_v06(rt, W_csr)
    print(f"[T6-REGRESSION] v0.5a={t6_reg['v05a_clean_sel_a']['passed']} v0.6={t6_reg['v06_clean_rev_a']['passed']} PASS={t6_reg['passed']}", flush=True)

    md5_after = file_md5(w_path)
    t0_pass = bool(
        md5_before == EXPECTED_MD5
        and md5_after == EXPECTED_MD5
        and int(W_csr.nnz) == EXPECTED_NNZ
        and no_dual_rules
        and sym_prios
        and zero_discrete_timers
    )

    summary = {
        "version": "v0.7",
        "t0_integrity": {
            "passed": t0_pass,
            "md5_before": md5_before,
            "md5_after": md5_after,
            "nnz": int(W_csr.nnz),
            "no_dual_rules": no_dual_rules,
            "symmetric_repair_prios": repair_prios,
            "zero_discrete_timers": zero_discrete_timers,
        },
        "t1_clean_bidirectional_and_mirror": {
            "passed": t1_pass,
            "pass_count": sum(1 for r in t1_runs if r["passed"]),
            "total": len(t1_runs),
            "runs": t1_runs,
        },
        "t2_ablation_freeze": {
            "passed": t2_pass,
            "runs": t2_runs,
        },
        "t3_ablation_no_da": {
            "passed": t3_pass,
            "runs": t3_runs,
        },
        "t4_heldout_noise": {
            "amp004_pass": sum(1 for r in t4_amp004 if r["passed"]),
            "amp004_total": len(t4_amp004),
            "amp006_pass": sum(1 for r in t4_amp006 if r["passed"]),
            "amp006_total": len(t4_amp006),
            "amp004_runs": t4_amp004,
            "amp006_runs": t4_amp006,
        },
        "t5_unseen_amp006": {
            "pass_count": sum(1 for r in t5_unseen if r["passed"]),
            "total": len(t5_unseen),
            "runs": t5_unseen,
        },
        "t6_regression_v05a_v06": t6_reg,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"\n[v0.7 DONE] T0={t0_pass} T1={summary['t1_clean_bidirectional_and_mirror']['pass_count']}/4 "
        f"T2={t2_pass} T3={t3_pass} "
        f"T4_AMP004={summary['t4_heldout_noise']['amp004_pass']}/6 "
        f"T4_AMP006={summary['t4_heldout_noise']['amp006_pass']}/6 "
        f"T5_UNSEEN={summary['t5_unseen_amp006']['pass_count']}/10 "
        f"T6_REG={t6_reg['passed']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
