"""P114（8e / v0.113.0）：端到端认知任务闭环智能体基准（0 改边）。

基于只读冻结基线 `data/fly-data-diagloop-h2/` 与 `BrainRuntime(..., env_bridge=...)`，
在「笨感官 + 笨执行器」约束下验证冻结大脑（P92 诊断 / P95 惊讶预测误差 / P93 常规运动缓冲 /
P91 升级运动核 / P90 提交核）+ WorkflowRouter 在线闭环决策能力：

基准套件
--------
1. Suite 1（单工单全故障谱闭环，28 runs）：
   Healthy (1,1,1)、Fault A (0,1,1)、Fault B (1,0,1)、Fault C (1,1,0) × Clean / AMP004 / AMP006。
   验证 P92 物理诊断 -> 运动核输出 -> 环境真实修复 -> 传感器回馈 -> P92.Fall -> COMMIT 全链路闭环，
   同时锁定 P94/P96/P97/P99 为静默金丝雀（Clean 下 idle == 0）。

2. Suite 2（顽固故障二阶惊讶升级闭环，14 runs）：
   Stubborn A、Stubborn B × Clean / AMP004 / AMP006。
   首次常规修复失败后，环境仅机械编码「预期=1 vs 观测=0」到 P95，由冻结大脑 P95 物理电路计算
   预测误差 SUR -> W，抑制低阶常规修复并触发高阶升级规则写入 P91.Z -> ACT_HARD_RESET 强力修复 -> COMMIT。

3. Suite 3（动态复合压力闭环，14 runs）：
   - 3a 运行中突发二次故障：初始缺 A，执行 ACT_REPAIR_A 后 16 拍外部环境动态拉低 B，验证不断电转修 B；
   - 3b 内部运动通道丢包 + 看门狗自愈：叠加 FaultInjector 屏蔽 P93.SelA_S，验证 WD_REPAIR_A 重传恢复闭环。

4. Suite 4（零重启连续 3 工单流，7 runs）：
   单次 540 拍连续仿真，环境连续派发 Fault A -> Fault C -> Fault B 三个工单，每单 COMMIT 后自动清场
   并派发下一工单，全程大脑不 reset，验证 3/3 连续闭环求解（Clean / AMP004 / AMP006）。
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.runtime import (
    DEFAULT_BASELINE_DIR,
    NOISE_HZ,
    SEEDS_5,
    Action,
    BrainRuntime,
    CompoundRule,
    Cond,
    EnvPerturbation,
    ExecutionTrace,
    FaultInjector,
    FaultSpec,
    PlantEnvBridge,
    SubSystemPlantEnv,
    WatchdogRule,
    WorkOrder,
    WorkflowProgram,
    load_program,
    save_program,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(ROOT, "results", "p114_stdout.txt")
REPORT_PATH = os.path.join(ROOT, "results", "p114_closed_loop_report.json")
PROG_AGENT_PATH = os.path.join(ROOT, "programs", "closed_loop_diag_agent.json")

SEEDS_3 = SEEDS_5[:3]   # (11, 22, 33)

_LOG_FH = None


def open_log() -> None:
    global _LOG_FH
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _LOG_FH = open(LOG_PATH, "w", encoding="utf-8", newline="\n")


def close_log() -> None:
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def log(s: str = "") -> None:
    print(s, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(s + "\n")
        _LOG_FH.flush()


def hr(ch: str = "-", n: int = 116) -> None:
    log(ch * n)


# ────────────────────────────────────────────────────────── 闭环智能体声明式程序
def build_closed_loop_agent_program(steps: int = 240) -> WorkflowProgram:
    """声明式闭环诊断修复智能体工作流（0 改边，支持多轮复用与惊讶升级）。"""
    return WorkflowProgram(
        name="CLOSED_LOOP_DIAG_AGENT",
        version="1.0",
        description=(
            "冻结大脑端到端闭环诊断与修复智能体：P92 三态物理诊断 -> P93 互斥修复运动槽 / "
            "P90 提交核 / P95 惊讶预测误差升级 P91 强力重置核 + 看门狗容错自愈（P94/P96/P97/P99 金丝雀隔离）"
        ),
        steps=steps,
        idle_modules=("P94", "P96", "P97", "P99"),
        stimuli=(),
        rules=(
            # 最高优先级：三子系统全部健康（P92.Fall，物理周期 ~17 拍/脉冲）-> 写入提交运动核 P90.S0
            CompoundRule(
                name="CL_COMMIT",
                all_of=(Cond("P92.Fall", min_spikes=2, window=35),),
                forbid_any=(Cond("P90.S0", min_spikes=1, window=14),),
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=1),),
                priority=100,
                mutex_group="ACTUATOR",
                mutex_cooldown=20,
                max_fires=6,
                cooldown=35,
                min_t=15,
            ),
            # 次高优先级：P95 预测误差/惊讶（P95.W）-> 升级触发强力重置核 P91.Z
            CompoundRule(
                name="CL_ESCALATE_HARD_RESET",
                all_of=(Cond("P95.W", min_spikes=3, window=15),),
                forbid_any=(
                    Cond("P92.Fall", min_spikes=1, window=30),
                    Cond("P91.Z", min_spikes=1, window=36),
                ),
                actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), "V1", delay=1),),
                priority=60,
                mutex_group="ACTUATOR",
                mutex_cooldown=20,
                max_fires=2,
                cooldown=55,
                min_t=20,
            ),
            # 常规修复 A：P92.F1(B&C) 稳定达标且无 Fall / 无 P95.W 惊讶升级
            CompoundRule(
                name="CL_REPAIR_A",
                all_of=(Cond("P92.F1", min_spikes=2, window=35),),
                forbid_any=(
                    Cond("P92.Fall", min_spikes=1, window=30),
                    Cond("P95.W", min_spikes=1, window=30),
                    Cond("P93.SA", min_spikes=1, window=16),
                    Cond("P90.S0", min_spikes=1, window=16),
                ),
                actions=(Action("write", ("P93.SelA_S",), "V1", delay=1),),
                priority=20,
                mutex_group="ACTUATOR",
                mutex_cooldown=20,
                max_fires=6,
                cooldown=55,
                min_t=15,
            ),
            # 常规修复 B：P92.F2(A&C) 稳定达标且无 Fall / 无 P95.W 惊讶升级
            CompoundRule(
                name="CL_REPAIR_B",
                all_of=(Cond("P92.F2", min_spikes=2, window=35),),
                forbid_any=(
                    Cond("P92.Fall", min_spikes=1, window=30),
                    Cond("P95.W", min_spikes=1, window=30),
                    Cond("P93.SB", min_spikes=1, window=16),
                    Cond("P90.S0", min_spikes=1, window=16),
                ),
                actions=(Action("write", ("P93.SelB_S",), "V1", delay=1),),
                priority=20,
                mutex_group="ACTUATOR",
                mutex_cooldown=20,
                max_fires=6,
                cooldown=55,
                min_t=15,
            ),
            # 常规修复 C：P92.F3(A&B) 稳定达标且无 Fall / 无 P95.W 惊讶升级
            CompoundRule(
                name="CL_REPAIR_C",
                all_of=(Cond("P92.F3", min_spikes=2, window=35),),
                forbid_any=(
                    Cond("P92.Fall", min_spikes=1, window=30),
                    Cond("P95.W", min_spikes=1, window=30),
                    Cond("P93.SC", min_spikes=1, window=16),
                    Cond("P90.S0", min_spikes=1, window=16),
                ),
                actions=(Action("write", ("P93.SelC_S",), "V1", delay=1),),
                priority=20,
                mutex_group="ACTUATOR",
                mutex_cooldown=20,
                max_fires=6,
                cooldown=55,
                min_t=15,
            ),
        ),
        watchdogs=(
            # 若 CL_REPAIR_A 下发后遭遇通道丢包导致 P93.SA 未亮，超时自动重传
            WatchdogRule(
                name="WD_REPAIR_A",
                watch_rule="CL_REPAIR_A",
                timeout=34,
                expect_sym="P93.SA",
                mode="event",
                expect_min_spikes=2,
                expect_window=34,
                forbid_any=(
                    Cond("P92.Fall", min_spikes=1, window=30),
                    Cond("P95.W", min_spikes=1, window=30),
                ),
                actions=(Action("write", ("P93.SelA_S",), "V1", delay=1),),
                max_retries=2,
                cooldown=35,
            ),
            # 若 CL_COMMIT 下发后 P90.S0 未亮，超时自动重传
            WatchdogRule(
                name="WD_COMMIT",
                watch_rule="CL_COMMIT",
                timeout=34,
                expect_sym="P90.S0",
                mode="event",
                expect_min_spikes=2,
                expect_window=34,
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=1),),
                max_retries=1,
                cooldown=35,
            ),
        ),
    )


def clone_with_steps(prog: WorkflowProgram, steps: int) -> WorkflowProgram:
    d = prog.to_dict()
    d["steps"] = int(steps)
    return WorkflowProgram.from_dict(d)


def noise_matrix() -> List[Tuple[str, float, float, int]]:
    out: List[Tuple[str, float, float, int]] = [("Clean", 0.0, 0.0, 11)]
    for s in SEEDS_3:
        out.append((f"AMP004_S{s}", 0.04, NOISE_HZ, s))
    for s in SEEDS_3:
        out.append((f"AMP006_S{s}", 0.06, NOISE_HZ, s))
    return out


# ────────────────────────────────────────────────────────── 验收主流程
def run_episode(
    rt: BrainRuntime,
    prog: WorkflowProgram,
    orders: Sequence[WorkOrder],
    amp: float,
    hz: float,
    seed: int,
    fault_injector: Optional[FaultInjector] = None,
) -> Tuple[ExecutionTrace, Dict[str, Any]]:
    env = SubSystemPlantEnv(orders)
    bridge = PlantEnvBridge(env)
    tr = rt.run(
        prog,
        noise_amp=amp,
        noise_hz=hz,
        seed=seed,
        fault_injector=fault_injector,
        env_bridge=bridge,
    )
    return tr, bridge.summary()


def main() -> int:
    open_log()
    t_all0 = time.time()
    hr("=")
    log("P114（8e / v0.113.0）：冻结大脑端到端认知任务闭环基准（0 改边）")
    hr("=")

    rt = BrainRuntime(baseline_dir=DEFAULT_BASELINE_DIR)
    log(
        f"[INIT] 基线加载完成 ({rt.load_dt:.2f}s) | n={rt.n_neurons:,} nnz={rt.nnz:,} "
        f"md5={rt.md5_initial} | ISA ports={len(rt.isa.symbols())}"
    )

    # 1. 落盘闭环智能体程序并全量静态校验 13 份 programs/*.json
    base_prog = build_closed_loop_agent_program(steps=240)
    save_program(base_prog, PROG_AGENT_PATH)
    log(f"[PROG] 已保存声明式闭环程序 -> {os.path.relpath(PROG_AGENT_PATH, ROOT)}")

    prog_files = sorted(glob.glob(os.path.join(ROOT, "programs", "*.json")))
    static_ok = 0
    for pf in prog_files:
        p = load_program(pf)
        rep = rt.validate(p, strict=False)
        if rep.ok:
            static_ok += 1
        else:
            log(f"  [STATIC FAIL] {os.path.basename(pf)}: {rep.errors}")
    log(f"[STATIC] programs/*.json 全量静态校验: {static_ok}/{len(prog_files)} PASS")
    assert static_ok == len(prog_files), "存在静态校验失败的程序"

    report: Dict[str, Any] = {
        "version": "v0.113.0",
        "node": "8e/P114",
        "baseline": rt.verify_baseline_integrity(),
        "static_validation": {"passed": static_ok, "total": len(prog_files)},
        "suites": {},
    }

    total_pass = 0
    total_runs = 0
    matrix = noise_matrix()

    # ────────────────── Suite 1: 单工单全故障谱闭环 (28 runs)
    hr("-")
    log("Suite 1: 单工单全故障谱闭环（Healthy / Fault A / Fault B / Fault C × Clean + AMP004×3 + AMP006×3）")
    hr("-")
    s1_cases = [
        ("S1_HEALTHY", WorkOrder("O_HEALTHY", (("A", 1), ("B", 1), ("C", 1))), (), ("ACT_COMMIT",)),
        ("S1_FAULT_A", WorkOrder("O_FAULT_A", (("A", 0), ("B", 1), ("C", 1))), ("ACT_REPAIR_A",), ("ACT_COMMIT",)),
        ("S1_FAULT_B", WorkOrder("O_FAULT_B", (("A", 1), ("B", 0), ("C", 1))), ("ACT_REPAIR_B",), ("ACT_COMMIT",)),
        ("S1_FAULT_C", WorkOrder("O_FAULT_C", (("A", 1), ("B", 1), ("C", 0))), ("ACT_REPAIR_C",), ("ACT_COMMIT",)),
    ]
    prog_s1 = clone_with_steps(base_prog, 220)
    s1_records = []
    s1_pass = 0
    for cname, order, must_acts, must_end in s1_cases:
        for tag, amp, hz, seed in matrix:
            tr, summ = run_episode(rt, prog_s1, [order], amp, hz, seed)
            acts = [a["action"] for a in summ["orders"][0]["actions"]]
            idle_ok = (tr.idle == 0) if amp == 0.0 else (tr.count("P99.LTM") == 0)
            ok = (
                summ["all_solved"]
                and summ["invalid_commits"] == 0
                and all(a in acts for a in must_acts)
                and all(a in acts for a in must_end)
                and idle_ok
            )
            total_runs += 1
            if ok:
                total_pass += 1
                s1_pass += 1
            t_sol = summ["orders"][0]["t_solved"]
            log(
                f"  [{'PASS' if ok else 'FAIL'}] {cname:<11} | {tag:<10} | "
                f"solved={summ['all_solved']} t_sol={str(t_sol):>4} idle={tr.idle:>3} "
                f"P99.LTM={tr.count('P99.LTM')} acts={acts} dt={tr.dt:.2f}s"
            )
            s1_records.append({
                "case": cname, "noise": tag, "ok": ok, "t_solved": t_sol,
                "idle": tr.idle, "p99_ltm": tr.count("P99.LTM"), "actions": acts, "dt": round(tr.dt, 3),
            })
    log(f"  => Suite 1 汇总: {s1_pass}/{len(s1_records)} PASS")
    report["suites"]["suite1_single_spectrum"] = {"passed": s1_pass, "total": len(s1_records), "runs": s1_records}

    # ────────────────── Suite 2: 顽固故障二阶惊讶升级闭环 (14 runs)
    hr("-")
    log("Suite 2: 顽固故障二阶惊讶升级闭环（REPAIR 失败 -> P95.SUR/W 惊讶 -> P91.Z HARD_RESET -> COMMIT）")
    hr("-")
    s2_cases = [
        ("S2_STUBBORN_A", WorkOrder("O_STUB_A", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)), "ACT_REPAIR_A"),
        ("S2_STUBBORN_B", WorkOrder("O_STUB_B", (("A", 1), ("B", 0), ("C", 1)), stubborn=("B",)), "ACT_REPAIR_B"),
    ]
    prog_s2 = clone_with_steps(base_prog, 280)
    s2_records = []
    s2_pass = 0
    for cname, order, first_rep in s2_cases:
        for tag, amp, hz, seed in matrix:
            tr, summ = run_episode(rt, prog_s2, [order], amp, hz, seed)
            acts = [a["action"] for a in summ["orders"][0]["actions"]]
            p95_w = tr.count("P95.W")
            p91_z = tr.count("P91.Z")
            idle_ok = (tr.idle == 0) if amp == 0.0 else (tr.count("P99.LTM") == 0)
            ok = (
                summ["all_solved"]
                and summ["invalid_commits"] == 0
                and first_rep in acts
                and "ACT_HARD_RESET" in acts
                and "ACT_COMMIT" in acts
                and p95_w >= 3
                and p91_z >= 2
                and idle_ok
            )
            total_runs += 1
            if ok:
                total_pass += 1
                s2_pass += 1
            t_sol = summ["orders"][0]["t_solved"]
            log(
                f"  [{'PASS' if ok else 'FAIL'}] {cname:<14} | {tag:<10} | "
                f"solved={summ['all_solved']} t_sol={str(t_sol):>4} P95.W={p95_w:>3} P91.Z={p91_z:>3} "
                f"idle={tr.idle:>3} acts={acts} dt={tr.dt:.2f}s"
            )
            s2_records.append({
                "case": cname, "noise": tag, "ok": ok, "t_solved": t_sol,
                "p95_w": p95_w, "p91_z": p91_z, "idle": tr.idle, "actions": acts, "dt": round(tr.dt, 3),
            })
    log(f"  => Suite 2 汇总: {s2_pass}/{len(s2_records)} PASS")
    report["suites"]["suite2_stubborn_surprise"] = {"passed": s2_pass, "total": len(s2_records), "runs": s2_records}

    # ────────────────── Suite 3: 动态复合压力闭环 (14 runs)
    hr("-")
    log("Suite 3: 动态复合压力闭环（3a 运行中突发二次故障 A->B | 3b 内部通道丢包 + 看门狗自愈闭环）")
    hr("-")
    prog_s3a = clone_with_steps(base_prog, 340)
    order_s3a = WorkOrder(
        "O_PERT_AB",
        (("A", 0), ("B", 1), ("C", 1)),
        perturbations=(EnvPerturbation(subsystem="B", new_value=0, trigger="after_action", after_action="ACT_REPAIR_A", delay=14),),
    )
    prog_s3b = clone_with_steps(base_prog, 280)
    order_s3b = WorkOrder("O_DROP_A", (("A", 0), ("B", 1), ("C", 1)))

    s3_records = []
    s3_pass = 0
    # 3a: 运行中突发二次故障
    for tag, amp, hz, seed in matrix:
        tr, summ = run_episode(rt, prog_s3a, [order_s3a], amp, hz, seed)
        acts = [a["action"] for a in summ["orders"][0]["actions"]]
        pfired = summ["orders"][0]["perturbations_fired"]
        idle_ok = (tr.idle == 0) if amp == 0.0 else (tr.count("P99.LTM") == 0)
        ok = (
            summ["all_solved"]
            and pfired == 1
            and "ACT_REPAIR_A" in acts
            and "ACT_REPAIR_B" in acts
            and "ACT_COMMIT" in acts
            and idle_ok
        )
        total_runs += 1
        if ok:
            total_pass += 1
            s3_pass += 1
        t_sol = summ["orders"][0]["t_solved"]
        log(
            f"  [{'PASS' if ok else 'FAIL'}] {'S3a_PERT_A2B':<14} | {tag:<10} | "
            f"solved={summ['all_solved']} t_sol={str(t_sol):>4} pert={pfired} "
            f"idle={tr.idle:>3} acts={acts} dt={tr.dt:.2f}s"
        )
        s3_records.append({
            "case": "S3a_PERT_A2B", "noise": tag, "ok": ok, "t_solved": t_sol,
            "perturbations_fired": pfired, "idle": tr.idle, "actions": acts, "dt": round(tr.dt, 3),
        })

    # 3b: 内部通道丢包 + 看门狗自愈闭环
    for tag, amp, hz, seed in matrix:
        fi = FaultInjector([
            FaultSpec(
                name="DROP_MOTOR_REPAIR_A",
                kind="channel_drop",
                t_start=45,
                duration=30,
                targets=("P93.SelA_S",),
                scope="dyn",
            )
        ])
        tr, summ = run_episode(rt, prog_s3b, [order_s3b], amp, hz, seed, fault_injector=fi)
        acts = [a["action"] for a in summ["orders"][0]["actions"]]
        wd_hits = [w for _, w in tr.retry_log]
        drop_hits = sum(ev["affected_steps"] for ev in tr.fault_events)
        idle_ok = (tr.idle == 0) if amp == 0.0 else (tr.count("P99.LTM") == 0)
        ok = (
            summ["all_solved"]
            and summ["invalid_commits"] == 0
            and drop_hits > 0
            and "WD_REPAIR_A" in wd_hits
            and "ACT_REPAIR_A" in acts
            and "ACT_COMMIT" in acts
            and idle_ok
        )
        total_runs += 1
        if ok:
            total_pass += 1
            s3_pass += 1
        t_sol = summ["orders"][0]["t_solved"]
        log(
            f"  [{'PASS' if ok else 'FAIL'}] {'S3b_DROP_WD':<14} | {tag:<10} | "
            f"solved={summ['all_solved']} t_sol={str(t_sol):>4} drop={drop_hits:>2} wd={wd_hits} "
            f"idle={tr.idle:>3} acts={acts} dt={tr.dt:.2f}s"
        )
        s3_records.append({
            "case": "S3b_DROP_WD", "noise": tag, "ok": ok, "t_solved": t_sol,
            "drop_hits": drop_hits, "watchdogs": wd_hits, "idle": tr.idle, "actions": acts, "dt": round(tr.dt, 3),
        })
    log(f"  => Suite 3 汇总: {s3_pass}/{len(s3_records)} PASS")
    report["suites"]["suite3_dynamic_stress"] = {"passed": s3_pass, "total": len(s3_records), "runs": s3_records}

    # ────────────────── Suite 4: 零重启连续 3 工单流 (7 runs)
    hr("-")
    log("Suite 4: 零重启连续 3 工单流（Fault A -> Fault C -> Fault B，单次 560 拍连续仿真，大脑零 reset）")
    hr("-")
    prog_s4 = clone_with_steps(base_prog, 560)
    orders_s4 = [
        WorkOrder("O1_FAULT_A", (("A", 0), ("B", 1), ("C", 1))),
        WorkOrder("O2_FAULT_C", (("A", 1), ("B", 1), ("C", 0))),
        WorkOrder("O3_FAULT_B", (("A", 1), ("B", 0), ("C", 1))),
    ]
    s4_records = []
    s4_pass = 0
    for tag, amp, hz, seed in matrix:
        tr, summ = run_episode(rt, prog_s4, orders_s4, amp, hz, seed)
        per_order = [
            f"{o['order_id']}:{'OK' if o['solved'] else 'NO'}@{o['t_solved']}"
            for o in summ["orders"]
        ]
        all_acts = [a["action"] for o in summ["orders"] for a in o["actions"]]
        idle_ok = (tr.idle == 0) if amp == 0.0 else (tr.count("P99.LTM") == 0)
        ok = (
            summ["all_solved"]
            and summ["solved_orders"] == 3
            and summ["invalid_commits"] == 0
            and idle_ok
        )
        total_runs += 1
        if ok:
            total_pass += 1
            s4_pass += 1
        log(
            f"  [{'PASS' if ok else 'FAIL'}] {'S4_STREAM_3X':<14} | {tag:<10} | "
            f"solved={summ['solved_orders']}/3 [{', '.join(per_order)}] "
            f"idle={tr.idle:>3} dt={tr.dt:.2f}s"
        )
        s4_records.append({
            "case": "S4_STREAM_3X", "noise": tag, "ok": ok,
            "solved_orders": summ["solved_orders"], "orders": summ["orders"],
            "idle": tr.idle, "actions": all_acts, "dt": round(tr.dt, 3),
        })
    log(f"  => Suite 4 汇总: {s4_pass}/{len(s4_records)} PASS")
    report["suites"]["suite4_continuous_3orders"] = {"passed": s4_pass, "total": len(s4_records), "runs": s4_records}

    # ────────────────── 向后兼容性回归（P112 + P113，env_bridge=None）
    hr("-")
    log("Compatibility: P112 (prog3_self_heal_chain) & P113 (concurrent_3lane) 零回归校验")
    hr("-")
    compat_records = []
    compat_pass = 0
    for pname in ("prog3_self_heal_chain.json", "concurrent_3lane.json"):
        p_path = os.path.join(ROOT, "programs", pname)
        tr = rt.run(p_path, noise_amp=0.0, noise_hz=0.0, seed=11)
        if pname == "prog3_self_heal_chain.json":
            ok = tr.count("P97.FAIL") >= 1 and tr.idle == 0
        else:
            ok = tr.count("P90.S0") >= 5 and tr.count("P92.Fall") >= 5 and tr.count("P94.A2") >= 5 and tr.idle == 0
        total_runs += 1
        if ok:
            total_pass += 1
            compat_pass += 1
        log(f"  [{'PASS' if ok else 'FAIL'}] {pname:<28} | idle={tr.idle} fires={len(tr.rule_events)} dt={tr.dt:.2f}s")
        compat_records.append({"program": pname, "ok": ok, "idle": tr.idle, "fires": len(tr.rule_events), "dt": round(tr.dt, 3)})
    report["compatibility"] = {"passed": compat_pass, "total": len(compat_records), "runs": compat_records}

    # ────────────────── 后置基线完整性校验与总汇
    integ = rt.verify_baseline_integrity()
    elapsed = time.time() - t_all0
    report["baseline_post"] = integ
    report["summary"] = {
        "total_passed": total_pass,
        "total_runs": total_runs,
        "all_pass": (total_pass == total_runs) and integ["ok"],
        "elapsed_s": round(elapsed, 2),
    }

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    hr("=")
    log(
        f"P114 总验收结果: {total_pass}/{total_runs} PASS | "
        f"基线完整={integ['ok']} (md5={integ['md5_current']}) | 总耗时={elapsed:.1f}s"
    )
    log(f"报告已落盘: {os.path.relpath(REPORT_PATH, ROOT)}")
    hr("=")
    close_log()
    return 0 if report["summary"]["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
