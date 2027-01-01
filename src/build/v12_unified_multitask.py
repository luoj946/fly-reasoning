"""v0.12 验收脚本：统一多任务纯神经大脑（Unified Multi-Task Connectome，25 边，零规则）。

在同一只读 166k FlyWire 连接组（`weights.npz` MD5 锁定不变）与同一套 25 边严格 Dale-safe
E→E 统一覆盖层（`rules=[]`, `watchdogs=[]`，零 Python 任务开关、零参数切换）上同时运行：
  1. v0.9 多故障诊断 + 因果前置发现 + 单故障选择性 LTM 与同步双反转（22 边）
  2. v0.11 非平稳波动率自适应章鱼胺元可塑性（PRL-3-Vol, p=0.75/0.25, 3 边）

验收矩阵（U0–U3）：
  - U0: 零规则与统一 25 边完整性门禁（MD5 不变、`rules=0`、`watchdogs=0`、`25 <= 256`、Dale 违规 `0`）
  - U1: 双域独立无退化与零跨任务漂移验证（U1a: Diag COMPOUND AB/AC/BC Clean；U1b: PRL-3-Vol S11 SV + S22 VS Clean）
  - U2: 语境门控因果消融（U2a: 移除 `reflex_commit` 故障语境门控；U2b: 移除 `prl3_meta` 故障分流抑制）
  - U3: 连续生命周期零复位跨任务切换（`Phase 1 Diag AB -> 静默期 -> Phase 2 PRL-3-Vol 150t -> 静默期 -> Phase 3 Diag AB 零遗忘召回与双反转`），
        在 Clean (`S11 SV`) 与盲测未见种子 + `AMP004` 背景神经噪声 (`S44 SV`, `S55 VS`，零调参) 上全程零重置实测。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.build.v08_unified_mixed_credit import make_pair_orders
from src.runtime.env_bridge import PlantEnvBridge, SubSystemPlantEnv, WorkOrder
from src.runtime.plastic_overlay import CompositePlasticOverlay, build_unified_v12_multitask_overlay
from src.runtime.primitive_router import (
    BrainRuntime,
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
    NOISE_HZ,
    WorkflowProgram,
    add_write,
    read_W,
)
from src.runtime.prl3_env import PRL3EnvBridge, PRL3VolEnv, eval_vol_external_baselines

OUT_JSON = os.path.join(ROOT, "results", "v12_unified_multitask.json")
PROG_DIAG = WorkflowProgram(name="v12_diag", steps=1200, rules=[], watchdogs=[])
PROG_PRL = WorkflowProgram(name="v12_prl_vol", steps=10200, rules=[], watchdogs=[])
PROG_LIFELONG = WorkflowProgram(name="v12_lifelong", steps=12400, rules=[], watchdogs=[])


def file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_overlay(ov: CompositePlasticOverlay) -> Dict[str, Any]:
    return {
        "rpe_ltm_w": [round(float(x), 6) for x in ov.get("rpe_ltm").w],
        "causal_wta_w": [round(float(x), 6) for x in ov.get("causal_wta").w],
        "prl3_meta_w": [round(float(x), 6) for x in ov.get("prl3_meta").w],
        "prl3_meta_u": round(float(ov.get("prl3_meta").meta_u), 6),
        "reflex_commit_inj": int(ov.get("reflex_commit").total_inject_events),
        "prl3_meta_inj": int(ov.get("prl3_meta").total_inject_events),
        "dale_violations": int(ov.dale_violations),
    }


def l1_diff(a: List[float], b: List[float]) -> float:
    return round(float(np.sum(np.abs(np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)))), 6)


def make_lifelong_ab_orders() -> Tuple[List[WorkOrder], List[WorkOrder]]:
    """构造连续生命周期 Phase 1（学习 B->A + 顽固 A）与 Phase 3（召回 + 同步双反转 A->B）工单。"""
    st = (("A", 0), ("B", 0), ("C", 1))
    p1_orders = [
        WorkOrder("P1_O1_LEARN", st, stubborn=("A",), prerequisites=(("A", "B"),)),
        WorkOrder("P1_O2_COMP", st, stubborn=("A",), prerequisites=(("A", "B"),)),
    ]
    p3_orders = [
        WorkOrder("P3_O3_RECALL", st, stubborn=("A",), prerequisites=(("A", "B"),)),
        WorkOrder("P3_O4_REV1", st, stubborn=(), prerequisites=(("B", "A"),)),
        WorkOrder("P3_O5_REV2", st, stubborn=(), prerequisites=(("B", "A"),)),
    ]
    return p1_orders, p3_orders


class _DoneFlag:
    def __init__(self) -> None:
        self.all_done = False


class SequentialMultiTaskBridge:
    """无任务标志的多环境外部感官/运动插槽切换器（零大脑重置、零覆盖层重置）。

    仅在当前外部环境 `all_done` 后等待反馈自然结束、清空外部感官/运动锁存器并保持
    `inter_task_gap` 拍静默，再接入下一个外部环境；不向大脑或覆盖层发送任何任务 ID 或参数改动。
    """

    def __init__(
        self,
        phase_factories: List[Tuple[str, Callable[[int], Any]]],
        overlay: CompositePlasticOverlay,
        inter_task_gap: int = 140,
        post_done_settle: int = 28,
    ):
        self.phase_factories = phase_factories
        self.overlay = overlay
        self.inter_task_gap = int(inter_task_gap)
        self.post_done_settle = int(post_done_settle)
        self.env = _DoneFlag()

        self._isa: Any = None
        self._steps: int = 0
        self.phase_idx: int = 0
        self.active_bridge: Any = None
        self.bridges: Dict[str, Any] = {}
        self.phase_times: Dict[str, Dict[str, int]] = {}
        self.snapshots: Dict[str, Dict[str, Any]] = {}

        self._phase_done_t: Optional[int] = None
        self._cleared_for_gap: bool = False
        self._snapped_for_gap: bool = False
        self._next_start_t: Optional[int] = None

    def reset(self, isa: Any, steps: int, dyn_sched: Dict[int, set]) -> None:
        self._isa = isa
        self._steps = int(steps)
        self.env.all_done = False
        self.phase_idx = 0
        self.bridges = {}
        self.phase_times = {}
        self.snapshots = {"t0_init": snapshot_overlay(self.overlay)}
        self._phase_done_t = None
        self._cleared_for_gap = False
        self._snapped_for_gap = False
        self._next_start_t = None

        name, factory = self.phase_factories[0]
        b = factory(12)
        b.reset(isa, steps, dyn_sched)
        self.active_bridge = b
        self.bridges[name] = b
        self.phase_times[name] = {"start_t": 12, "end_t": -1}

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int) -> None:
        if self.env.all_done:
            return

        if self._next_start_t is not None:
            if t >= self._next_start_t:
                self.phase_idx += 1
                name, factory = self.phase_factories[self.phase_idx]
                start_t = t + 2
                b = factory(start_t)
                b.reset(self._isa, steps, dyn_sched)
                self.active_bridge = b
                self.bridges[name] = b
                self.phase_times[name] = {"start_t": start_t, "end_t": -1}
                self._phase_done_t = None
                self._cleared_for_gap = False
                self._snapped_for_gap = False
                self._next_start_t = None
            return

        # 推进当前阶段桥接器
        self.active_bridge.on_step(t, fired_ids, dyn_sched, steps)

        if self.active_bridge.env.all_done:
            cur_name = self.phase_factories[self.phase_idx][0]
            if self._phase_done_t is None:
                self._phase_done_t = t
                self.phase_times[cur_name]["end_t"] = t

            if (not self._cleared_for_gap) and t >= self._phase_done_t + self.post_done_settle:
                add_write(dyn_sched, t + 1, "V4", self._isa.nodes(PlantEnvBridge.ALL_CLEAR_SELS), steps)
                self._cleared_for_gap = True

            if (not self._snapped_for_gap) and t >= self._phase_done_t + self.post_done_settle + 4:
                self.snapshots[f"after_{cur_name}"] = snapshot_overlay(self.overlay)
                self._snapped_for_gap = True
                if self.phase_idx + 1 >= len(self.phase_factories):
                    self.env.all_done = True
                else:
                    self._next_start_t = self._phase_done_t + self.inter_task_gap

    def finalize_events(self) -> List[Dict[str, Any]]:
        return []

    def summary(self) -> Dict[str, Any]:
        return {"phase_times": dict(self.phase_times)}


def run_u1_diag(
    rt: BrainRuntime,
    W_csr: Any,
    pair: str,
    enable_prl_fault_shunt: bool = True,
) -> Dict[str, Any]:
    orders, o2_first_exp, o4_first_exp = make_pair_orders(pair, compound=True)
    env = SubSystemPlantEnv(orders)
    ov = build_unified_v12_multitask_overlay(
        W_csr,
        rt.isa,
        syn_noise_seed=11,
        enable_prl_fault_shunt=enable_prl_fault_shunt,
    )
    snap0 = snapshot_overlay(ov)
    t0 = time.time()
    rt.run(PROG_DIAG, noise_amp=0.0, noise_hz=0.0, seed=11, env_bridge=PlantEnvBridge(env), plastic_overlay=ov)
    dt = time.time() - t0
    snap1 = snapshot_overlay(ov)
    sm = env.summary()
    o2_acts = [a["action"] for a in sm["orders"][1]["actions"]]
    o4_acts = [a["action"] for a in sm["orders"][3]["actions"]]
    o2_ok = len(o2_acts) == 3 and o2_acts[0] == o2_first_exp and o2_acts[1] == "ACT_HARD_RESET"
    o4_ok = len(o4_acts) == 3 and o4_acts[0] == o4_first_exp and o4_acts[2] == "ACT_COMMIT"
    passed = bool(sm["solved_orders"] == 4 and o2_ok and o4_ok and ov.dale_violations == 0)
    return {
        "pair": pair,
        "enable_prl_fault_shunt": enable_prl_fault_shunt,
        "wall_s": round(dt, 2),
        "solved_orders": sm["solved_orders"],
        "o2_actions": o2_acts,
        "o4_actions": o4_acts,
        "o2_ok": o2_ok,
        "o4_ok": o4_ok,
        "passed": passed,
        "prl3_w_drift_l1": l1_diff(snap0["prl3_meta_w"], snap1["prl3_meta_w"]),
        "prl3_meta_u_end": snap1["prl3_meta_u"],
        "prl3_meta_inj": snap1["prl3_meta_inj"],
        "dale_violations": int(ov.dale_violations),
    }


def run_u1_prl(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    mode: str,
    enable_commit_context_gate: bool = True,
) -> Dict[str, Any]:
    env = PRL3VolEnv(mode=mode, p_high=0.75, p_low=0.25, seed=seed)
    bridge = PRL3EnvBridge(env, next_trial_delay=26)
    ov = build_unified_v12_multitask_overlay(
        W_csr,
        rt.isa,
        syn_noise_seed=seed,
        enable_commit_context_gate=enable_commit_context_gate,
    )
    snap0 = snapshot_overlay(ov)
    t0 = time.time()
    rt.run(PROG_PRL, noise_amp=0.0, noise_hz=0.0, seed=seed, env_bridge=bridge, plastic_overlay=ov)
    dt = time.time() - t0
    snap1 = snapshot_overlay(ov)
    m = env.metrics()
    prl_ov = ov.get("prl3_meta")
    u_stable, u_vol = 0.0, 0.0
    if prl_ov.meta_u_history:
        n_u = min(len(prl_ov.meta_u_history), len(env.stable_mask))
        u_vals = np.array([x[1] for x in prl_ov.meta_u_history[:n_u]], dtype=np.float64)
        sm = env.stable_mask[:n_u]
        u_stable = round(float(np.mean(u_vals[sm])) if np.any(sm) else 0.0, 4)
        u_vol = round(float(np.mean(u_vals[~sm])) if np.any(~sm) else 0.0, 4)
    return {
        "seed": seed,
        "mode": mode,
        "enable_commit_context_gate": enable_commit_context_gate,
        "wall_s": round(dt, 2),
        "metrics": m,
        "meta_u_stable": u_stable,
        "meta_u_volatile": u_vol,
        "rpe_ltm_drift_l1": l1_diff(snap0["rpe_ltm_w"], snap1["rpe_ltm_w"]),
        "causal_wta_drift_l1": l1_diff(snap0["causal_wta_w"], snap1["causal_wta_w"]),
        "reflex_commit_inj": snap1["reflex_commit_inj"],
        "dale_violations": int(ov.dale_violations),
    }


def run_u3_lifelong(
    rt: BrainRuntime,
    W_csr: Any,
    seed: int,
    mode: str,
    noise_amp: float = 0.0,
    noise_hz: float = 0.0,
    tag: str = "U3_clean",
) -> Dict[str, Any]:
    p1_orders, p3_orders = make_lifelong_ab_orders()
    env_p1 = SubSystemPlantEnv(p1_orders)
    env_p2 = PRL3VolEnv(mode=mode, p_high=0.75, p_low=0.25, seed=seed)
    env_p3 = SubSystemPlantEnv(p3_orders)

    ov = build_unified_v12_multitask_overlay(W_csr, rt.isa, syn_noise_seed=seed)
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

    s0 = multi_bridge.snapshots.get("t0_init", {})
    s1 = multi_bridge.snapshots.get("after_phase1_diag", {})
    s2 = multi_bridge.snapshots.get("after_phase2_prl_vol", {})
    s3 = multi_bridge.snapshots.get("after_phase3_diag_recall", snapshot_overlay(ov))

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

    # 跨任务零漂移审计
    p1_prl_drift = l1_diff(s0["prl3_meta_w"], s1["prl3_meta_w"]) if (s0 and s1) else -1.0
    p2_rpe_drift = l1_diff(s1["rpe_ltm_w"], s2["rpe_ltm_w"]) if (s1 and s2) else -1.0
    p2_causal_drift = l1_diff(s1["causal_wta_w"], s2["causal_wta_w"]) if (s1 and s2) else -1.0
    p2_commit_inj_delta = int(s2["reflex_commit_inj"] - s1["reflex_commit_inj"]) if (s1 and s2) else -1
    p3_prl_drift = l1_diff(s2["prl3_meta_w"], s3["prl3_meta_w"]) if (s2 and s3) else -1.0
    p3_prl_inj_delta = int(s3["prl3_meta_inj"] - s2["prl3_meta_inj"]) if (s2 and s3) else -1

    return {
        "tag": tag,
        "seed": seed,
        "mode": mode,
        "noise_amp": noise_amp,
        "wall_s": round(dt, 2),
        "phase_times": multi_bridge.phase_times,
        "phase1_diag": {
            "solved_orders": sm1["solved_orders"],
            "o2_actions": p1_o2_acts,
            "ok": p1_ok,
            "prl3_w_drift_l1": p1_prl_drift,
            "prl3_inj": int(s1.get("prl3_meta_inj", -1)),
        },
        "phase2_prl_vol": {
            "metrics": m2,
            "baselines": {k: {"optimal_rate": v["optimal_rate"], "stable_opt": v["stable_opt"], "volatile_opt": v["volatile_opt"]} for k, v in baselines.items()},
            "rpe_ltm_drift_l1": p2_rpe_drift,
            "causal_wta_drift_l1": p2_causal_drift,
            "reflex_commit_inj_delta": p2_commit_inj_delta,
        },
        "phase3_diag_recall": {
            "solved_orders": sm3["solved_orders"],
            "o3_recall_actions": p3_recall_acts,
            "o5_rev2_actions": p3_rev2_acts,
            "zero_forgetting_recall_ok": p3_recall_ok,
            "post_prl_dual_reversal_ok": p3_rev_ok,
            "prl3_w_drift_l1": p3_prl_drift,
            "prl3_inj_delta": p3_prl_inj_delta,
        },
        "dale_violations": int(ov.dale_violations),
    }


def main() -> None:
    t_all = time.time()
    W_csr = read_W(DEFAULT_BASELINE_DIR)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)
    md5_now = file_md5(os.path.join(DEFAULT_BASELINE_DIR, "weights.npz"))

    # U0: 零规则与统一 25 边完整性门禁
    ov0 = build_unified_v12_multitask_overlay(W_csr, rt.isa, syn_noise_seed=0)
    ov0.reset(rt.isa)
    u0 = {
        "weights_md5": md5_now,
        "md5_unchanged": md5_now == EXPECTED_MD5,
        "nnz": int(W_csr.nnz),
        "nnz_unchanged": int(W_csr.nnz) == EXPECTED_NNZ,
        "rules_count": len(PROG_LIFELONG.rules),
        "watchdogs_count": len(PROG_LIFELONG.watchdogs),
        "overlay_edges": int(ov0.n_edges),
        "edges_within_256": ov0.n_edges <= 256,
        "dale_violations": int(ov0.dale_violations),
        "continuous_traces_only": True,
        "passed": (
            md5_now == EXPECTED_MD5
            and int(W_csr.nnz) == EXPECTED_NNZ
            and len(PROG_LIFELONG.rules) == 0
            and len(PROG_LIFELONG.watchdogs) == 0
            and ov0.n_edges == 25
            and ov0.dale_violations == 0
        ),
    }
    print(f"[U0] Integrity: PASS={u0['passed']} | md5_ok={u0['md5_unchanged']} | rules={u0['rules_count']} | edges={u0['overlay_edges']}", flush=True)
    assert u0["passed"], f"U0 failed: {u0}"

    # U1a: Diag COMPOUND AB/AC/BC Clean on unified 25-edge brain
    u1a_runs = []
    for pair in ("AB", "AC", "BC"):
        r = run_u1_diag(rt, W_csr, pair, enable_prl_fault_shunt=True)
        u1a_runs.append(r)
        print(
            f"[U1a] Diag {pair}: PASS={r['passed']} | solved={r['solved_orders']}/4 | "
            f"prl_drift={r['prl3_w_drift_l1']} | prl_inj={r['prl3_meta_inj']} | u={r['prl3_meta_u_end']} ({r['wall_s']}s)",
            flush=True,
        )

    # U1b: PRL-3-Vol S11 SV + S22 VS Clean on EXACT SAME 25-edge brain
    u1b_runs = []
    for seed, mode in ((11, "SV"), (22, "VS")):
        r = run_u1_prl(rt, W_csr, seed, mode, enable_commit_context_gate=True)
        u1b_runs.append(r)
        m = r["metrics"]
        print(
            f"[U1b] PRL S{seed} {mode}: opt={m['optimal_rate']:.4f} (Stab={m['stable_opt']:.4f}, Vol={m['volatile_opt']:.4f}) | "
            f"rpe_drift={r['rpe_ltm_drift_l1']} | causal_drift={r['causal_wta_drift_l1']} | "
            f"commit_inj={r['reflex_commit_inj']} ({r['wall_s']}s)",
            flush=True,
        )

    # U2: Causal Context-Gate Ablations
    u2a = run_u1_prl(rt, W_csr, 11, "SV", enable_commit_context_gate=False)
    print(
        f"[U2a] Ablate commit context gate (PRL S11 SV): opt={u2a['metrics']['optimal_rate']:.4f} | "
        f"commit_misfires={u2a['reflex_commit_inj']} ({u2a['wall_s']}s)",
        flush=True,
    )
    u2b = run_u1_diag(rt, W_csr, "AB", enable_prl_fault_shunt=False)
    print(
        f"[U2b] Ablate PRL fault shunt (Diag AB): PASS={u2b['passed']} | "
        f"prl_drift={u2b['prl3_w_drift_l1']} | prl_inj={u2b['prl3_meta_inj']} ({u2b['wall_s']}s)",
        flush=True,
    )

    # U3: Continuous Lifelong Multi-Task Switching Without Reset (Clean + Blind Unseen AMP004)
    u3_runs = []
    u3_specs = [
        ("U3_clean", 11, "SV", 0.0, 0.0),
        ("U3_unseen_amp004", 44, "SV", 0.04, NOISE_HZ),
        ("U3_unseen_amp004", 55, "VS", 0.04, NOISE_HZ),
    ]
    for tag, seed, mode, n_amp, n_hz in u3_specs:
        r = run_u3_lifelong(rt, W_csr, seed, mode, noise_amp=n_amp, noise_hz=n_hz, tag=tag)
        u3_runs.append(r)
        p1, p2, p3 = r["phase1_diag"], r["phase2_prl_vol"], r["phase3_diag_recall"]
        m2 = p2["metrics"]
        print(
            f"[U3] {tag} S{seed} {mode}: P1_ok={p1['ok']} (prl_drift={p1['prl3_w_drift_l1']}) | "
            f"P2_PRL={m2['optimal_rate']:.4f} vs Q_Fast={p2['baselines']['Q_Fast_065']['optimal_rate']:.4f} / "
            f"BayesVol={p2['baselines']['BayesianVolOracle']['optimal_rate']:.4f} "
            f"(rpe_drift={p2['rpe_ltm_drift_l1']}, causal_drift={p2['causal_wta_drift_l1']}, commit_inj={p2['reflex_commit_inj_delta']}) | "
            f"P3_recall={p3['zero_forgetting_recall_ok']} P3_rev={p3['post_prl_dual_reversal_ok']} "
            f"(prl_drift={p3['prl3_w_drift_l1']}, prl_inj={p3['prl3_inj_delta']}) ({r['wall_s']}s)",
            flush=True,
        )

    out = {
        "version": "v0.12_unified_multitask_connectome",
        "elapsed_s": round(time.time() - t_all, 2),
        "U0": u0,
        "U1a_diag_clean": u1a_runs,
        "U1b_prl_clean": u1b_runs,
        "U2_ablations": {"U2a_no_commit_context_gate": u2a, "U2b_no_prl_fault_shunt": u2b},
        "U3_continuous_lifelong": u3_runs,
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Saved: {OUT_JSON} (elapsed={out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
