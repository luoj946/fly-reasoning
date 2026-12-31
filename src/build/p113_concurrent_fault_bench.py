"""P113（8d / v0.112.0）：多任务并发调度、动态故障注入与吞吐上限基准（0 改边）。

基准套件
--------
1. Suite 1（3-Lane 异步并发隔离基准）：
   在单次 420 拍仿真中，错峰派发 3 条硬件互不重叠的任务流：
   - Lane A (t0=15): P95(惊讶) -> P91(双槽 AND) -> P90(归档锁存)
   - Lane B (t0=40): P92(三槽缺槽自检 F1 -> 补写 SA -> Fall)
   - Lane C (t0=70): P93(三槽缺槽自检 F1 -> 补写 SA -> Fall) -> 物理联锁 P94(SE2 -> A2)
   同时锁定 P96/P97/P99 为静默金丝雀模块（Clean 下 idle == 0），覆盖 Clean / AMP004 / AMP006。

2. Suite 2（动态故障注入与多看门狗协同自愈基准）：
   基于 `FaultInjector` 在 0 改边前提下向 3-Lane 并发流注入：
   - F1 定向通道丢包（屏蔽 Lane A 的 P91 写窗，验证 WD_LA_P91 重传 + Lane B/C 零受扰）；
   - F2 双路并发槽位擦除（同时擦除 Lane B 的 P92.SA 与 Lane C 的 P94.SE2，验证双 keepalive 协同自愈）；
   - F3 三路联合故障风暴 + 金丝雀伪脉冲（3 路并发故障 + P96.ZD 伪脉冲抗扰）；
   - F4 随机复合故障压力测试（5 个确定性故障种子 × Clean/AMP004/AMP006 = 15 runs）。

3. Suite 3（共享总线互斥争用 + 故障恢复基准）：
   高优流（Lane A）与低优流（Lane B）经 mutex_group 竞争共享归档槽 P90.S0，
   高优流在赢得互斥锁后遭遇定向通道丢包，验证互斥锁保持 + 看门狗兜底恢复（Clean / AMP004 / AMP006）。

4. Suite 4（双通道多波次复用吞吐上限扫描）：
   在单次长时程仿真中，P91 与 P92 两条可擦写流水线并发执行 5 波次 `SET -> DETECT -> AUTO-RESET`，
   扫描周期 T_period ∈ {140, 100, 75, 55, 40}，实测完成率、端到端延迟与物理饱和悬崖。
"""
from __future__ import annotations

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
    ExecutionTrace,
    FaultInjector,
    FaultSpec,
    StimulusOp,
    WatchdogRule,
    WorkflowProgram,
    sample_random_faults,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(ROOT, "results", "p113_stdout.txt")
REPORT_PATH = os.path.join(ROOT, "results", "p113_concurrent_bench.json")
PROG_3LANE_PATH = os.path.join(ROOT, "programs", "concurrent_3lane.json")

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


# ────────────────────────────────────────────────────────── 工作流程序构造
def build_concurrent_3lane_program(steps: int = 420) -> WorkflowProgram:
    """3-Lane 异步并发调度工作流（带全链路双模式看门狗与 P96/P97/P99 金丝雀隔离）。"""
    return WorkflowProgram(
        name="CONCURRENT_3LANE",
        description="3-Lane 硬件独立并发流（P95->P91->P90 | P92 自检修补 | P93->P94 物理联锁）+ 协同看门狗自愈",
        steps=steps,
        idle_modules=("P96", "P97", "P99"),
        stimuli=(
            # Lane A (t0=15): P95 预测误差 -> W 锁存
            StimulusOp("write", 15, ("P95.Sel1_S", "P95.Sel2_S"), "V1"),
            StimulusOp("pulse", 31, ("P95.ZD",)),
            StimulusOp("write", 32, ("P95.Sel2_R",), "V4"),
            # Lane B (t0=40): P92 缺 SA，触发 F1
            StimulusOp("write", 40, ("P92.SelB_S", "P92.SelC_S"), "V4"),
            # Lane C (t0=70): P93 缺 SA + P94.SY 预置，触发 F1
            StimulusOp("write", 70, ("P93.SelB_S", "P93.SelC_S", "P94.SelY_S"), "V1"),
        ),
        rules=(
            # Lane A
            CompoundRule(
                name="LA_R1_P95W_to_P91",
                all_of=(Cond("P95.W", min_spikes=3, window=15),),
                actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), "V1", delay=2),),
                priority=10,
            ),
            CompoundRule(
                name="LA_R2_P91Z_to_P90",
                all_of=(Cond("P91.Z", min_spikes=2, window=35),),
                after_rules=("LA_R1_P95W_to_P91",),
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=2),),
                priority=10,
            ),
            # Lane B
            CompoundRule(
                name="LB_R1_F1_fix_SA",
                all_of=(Cond("P92.F1", min_spikes=2, window=25),),
                forbid_any=(Cond("P92.Fall", min_spikes=1, window=40),),
                actions=(Action("write", ("P92.SelA_S",), "V4", delay=2),),
                priority=8,
            ),
            # Lane C
            CompoundRule(
                name="LC_R1_F1_fix_SA",
                all_of=(Cond("P93.F1", min_spikes=2, window=25),),
                forbid_any=(Cond("P93.Fall", min_spikes=1, window=40),),
                actions=(Action("write", ("P93.SelA_S",), "V4", delay=2),),
                priority=8,
            ),
            CompoundRule(
                name="LC_R2_Fall_arm_A2",
                all_of=(Cond("P93.Fall", min_spikes=1, window=20),),
                actions=(Action("write", ("P94.SelY_S",), "V1", delay=1),),
                priority=7,
            ),
        ),
        watchdogs=(
            # Lane A: event 模式监控 P91.Z + keepalive 模式监控 P90.S0
            WatchdogRule(
                name="WD_LA_P91",
                watch_rule="LA_R1_P95W_to_P91",
                expect_sym="P91.Z",
                mode="event",
                timeout=45,
                expect_min_spikes=2,
                expect_window=35,
                max_retries=4,
                cooldown=45,
                actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), "V1", delay=1),),
            ),
            WatchdogRule(
                name="WD_LA_P90",
                watch_rule="LA_R2_P91Z_to_P90",
                expect_sym="P90.S0",
                mode="keepalive",
                timeout=35,
                expect_min_spikes=5,
                expect_window=20,
                max_retries=5,
                cooldown=35,
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=1),),
            ),
            # Lane B: keepalive 监控 P92.Fall
            WatchdogRule(
                name="WD_LB_Fall",
                watch_rule="LB_R1_F1_fix_SA",
                expect_sym="P92.Fall",
                mode="keepalive",
                timeout=50,
                expect_min_spikes=2,
                expect_window=35,
                max_retries=5,
                cooldown=45,
                actions=(Action("write", ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), "V4", delay=1),),
            ),
            # Lane C: keepalive 监控 P94.A2（绑定在 P93.Fall 哨兵规则上，避免噪声早发跳过修补分支导致看门狗未布防）
            WatchdogRule(
                name="WD_LC_A2",
                watch_rule="LC_R2_Fall_arm_A2",
                expect_sym="P94.A2",
                mode="keepalive",
                timeout=35,
                expect_min_spikes=2,
                expect_window=35,
                max_retries=5,
                cooldown=45,
                actions=(Action("write", ("P94.SelY_S", "P94.SelE2_S"), "V1", delay=1),),
            ),
        ),
    )


def build_mutex_fault_program(steps: int = 360) -> WorkflowProgram:
    """共享归档槽 P90 互斥争用 + 高优通道丢包看门狗恢复程序。"""
    return WorkflowProgram(
        name="MUTEX_FAULT_RECOVERY",
        description="高优 Lane A 与低优 Lane B 竞争共享归档槽 P90，高优遭遇通道丢包后由看门狗兜底恢复",
        steps=steps,
        idle_modules=("P93", "P94", "P96", "P97", "P99"),
        stimuli=(
            # 同时启动 P95 与 P92，让两条流在相近时间竞争 P90
            StimulusOp("write", 15, ("P95.Sel1_S", "P95.Sel2_S"), "V1"),
            StimulusOp("pulse", 31, ("P95.ZD",)),
            StimulusOp("write", 32, ("P95.Sel2_R",), "V4"),
            StimulusOp("write", 25, ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), "V4"),
        ),
        rules=(
            CompoundRule(
                name="R_HIGH_P95_to_P90",
                all_of=(Cond("P95.W", min_spikes=3, window=15),),
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=2),),
                priority=20,
                mutex_group="ARCHIVE_BUS",
                mutex_cooldown=400,
            ),
            CompoundRule(
                name="R_LOW_P92_to_P91",
                all_of=(Cond("P92.Fall", min_spikes=2, window=35),),
                actions=(Action("write", ("P91.SelA_S", "P91.SelB_S"), "V1", delay=2),),
                priority=5,
                mutex_group="ARCHIVE_BUS",
                mutex_cooldown=400,
            ),
        ),
        watchdogs=(
            WatchdogRule(
                name="WD_HIGH_P90",
                watch_rule="R_HIGH_P95_to_P90",
                expect_sym="P90.S0",
                mode="keepalive",
                timeout=45,
                expect_min_spikes=5,
                expect_window=20,
                max_retries=4,
                cooldown=40,
                actions=(Action("write", ("P90.Sel0_S",), "V1", delay=1),),
            ),
        ),
    )


def build_multiwave_program(period: int, n_waves: int = 5) -> Tuple[WorkflowProgram, List[int], List[int]]:
    """构造 P91 + P92 双通道多波次复用吞吐压测程序（SET -> DETECT -> AUTO-RESET）。"""
    t_starts_p91 = [20 + w * period for w in range(n_waves)]
    t_starts_p92 = [35 + w * period for w in range(n_waves)]
    steps = max(t_starts_p92[-1] + period + 40, 260)

    stimuli: List[StimulusOp] = []
    for t0 in t_starts_p91:
        stimuli.append(StimulusOp("write", t0, ("P91.SelA_S", "P91.SelB_S"), "V1"))
    for t0 in t_starts_p92:
        stimuli.append(StimulusOp("write", t0, ("P92.SelA_S", "P92.SelB_S", "P92.SelC_S"), "V4"))

    # 每波检测到输出放电后立即自动擦除，为下一波清场
    reset_cd = max(20, int(period * 0.65))
    rules = (
        CompoundRule(
            name="WAVE_RESET_P91",
            all_of=(Cond("P91.Z", min_spikes=1, window=12),),
            actions=(Action("write", ("P91.SelA_R", "P91.SelB_R"), "V4", delay=2),),
            max_fires=n_waves,
            cooldown=reset_cd,
            priority=10,
        ),
        CompoundRule(
            name="WAVE_RESET_P92",
            all_of=(Cond("P92.Fall", min_spikes=1, window=12),),
            actions=(Action("write", ("P92.SelA_R", "P92.SelB_R", "P92.SelC_R"), "V4", delay=2),),
            max_fires=n_waves,
            cooldown=reset_cd,
            priority=10,
        ),
    )
    prog = WorkflowProgram(
        name=f"MULTIWAVE_T{period}",
        description=f"P91+P92 双通道 {n_waves} 波次并发复用压测（period={period}）",
        steps=steps,
        idle_modules=("P90", "P93", "P94", "P95", "P96", "P97", "P99"),
        stimuli=tuple(stimuli),
        rules=rules,
    )
    return prog, t_starts_p91, t_starts_p92


# ────────────────────────────────────────────────────────── 评估函数
def eval_3lane(
    tr: ExecutionTrace,
    check_idle: bool = False,
    require_wd: Sequence[str] = (),
    forbid_wd: Sequence[str] = (),
) -> Tuple[bool, Dict[str, Any]]:
    t_w95 = tr.first_t("P95.W")
    t_z91 = tr.first_t("P91.Z")
    t_s0 = tr.first_t("P90.S0")
    s0_late = tr.cnt_win("P90.S0", tr.steps - 60, tr.steps)
    lane_a_ok = (
        None not in (t_w95, t_z91, t_s0)
        and t_w95 < t_z91 < t_s0
        and s0_late >= 50
    )

    t_f1_92 = tr.first_t("P92.F1")
    t_fall_92 = tr.first_t("P92.Fall")
    fall92_late = tr.cnt_win("P92.Fall", tr.steps - 80, tr.steps)
    lane_b_ok = (
        None not in (t_f1_92, t_fall_92)
        and t_f1_92 < t_fall_92
        and fall92_late >= 2
    )

    t_f1_93 = tr.first_t("P93.F1")
    t_fall_93 = tr.first_t("P93.Fall")
    t_se2_94 = tr.first_t("P94.SE2")
    a2_94_late = tr.cnt_win("P94.A2", tr.steps - 80, tr.steps)
    lane_c_ok = (
        None not in (t_f1_93, t_fall_93, t_se2_94)
        and t_f1_93 < t_fall_93 < t_se2_94
        and a2_94_late >= 2
    )

    idle_ok = (tr.idle == 0) if check_idle else True
    wd_names_fired = {nm for _, nm in tr.retry_log}
    req_ok = all(w in wd_names_fired for w in require_wd)
    forb_ok = all(w not in wd_names_fired for w in forbid_wd)

    ok = lane_a_ok and lane_b_ok and lane_c_ok and idle_ok and req_ok and forb_ok
    return ok, {
        "laneA": f"W={t_w95}->Z={t_z91}->S0={t_s0}(late={s0_late})",
        "laneB": f"F1={t_f1_92}->Fall={t_fall_92}(late={fall92_late})",
        "laneC": f"F1={t_f1_93}->Fall={t_fall_93}->SE2={t_se2_94}(A2_late={a2_94_late})",
        "idle": tr.idle,
        "retries": tr.retry_log,
        "faults": [
            {"name": e["name"], "kind": e["kind"], "hits": e["affected_steps"], "t": (e["first_hit_t"], e["last_hit_t"])}
            for e in tr.fault_events
        ],
    }


def eval_mutex_fault(tr: ExecutionTrace) -> Tuple[bool, Dict[str, Any]]:
    s0_late = tr.cnt_win("P90.S0", tr.steps - 60, tr.steps)
    z91_all = tr.count("P91.Z")
    fc = tr.fire_counts
    wd_fired = any(nm == "WD_HIGH_P90" for _, nm in tr.retry_log)
    fault_hit = any(e["affected_steps"] > 0 for e in tr.fault_events)
    ok = (
        fc.get("R_HIGH_P95_to_P90", 0) == 1
        and fc.get("R_LOW_P92_to_P91", 0) == 0
        and len(tr.blocked_mutex) > 0
        and fault_hit
        and wd_fired
        and s0_late >= 50
        and z91_all == 0
    )
    return ok, {
        "S0_late": s0_late,
        "Z91": z91_all,
        "blocked_mutex": len(tr.blocked_mutex),
        "fault_hit": fault_hit,
        "retries": tr.retry_log,
    }


def eval_multiwave(
    tr: ExecutionTrace,
    t_starts_p91: Sequence[int],
    t_starts_p92: Sequence[int],
    period: int,
) -> Dict[str, Any]:
    """统计双通道各波次完成情况与端到端响应延迟。"""
    def check_lane(sym: str, starts: Sequence[int]) -> Tuple[int, List[Optional[int]]]:
        spikes = tr.spikes(sym)
        lats: List[Optional[int]] = []
        done = 0
        for i, t0 in enumerate(starts):
            hi = starts[i + 1] if i + 1 < len(starts) else t0 + period
            hit = next((t for t in spikes if t0 + 5 <= t < hi), None)
            if hit is not None:
                done += 1
                lats.append(hit - t0)
            else:
                lats.append(None)
        return done, lats

    d91, l91 = check_lane("P91.Z", t_starts_p91)
    d92, l92 = check_lane("P92.Fall", t_starts_p92)
    total_waves = len(t_starts_p91) + len(t_starts_p92)
    done_waves = d91 + d92
    valid_lats = [x for x in (l91 + l92) if x is not None]
    valid_lats.sort()
    p50 = valid_lats[len(valid_lats) // 2] if valid_lats else None
    pmax = valid_lats[-1] if valid_lats else None
    span = max(t_starts_p92[-1] + period - t_starts_p91[0], 1)
    throughput_per_1k = round(done_waves * 1000.0 / span, 2)
    return {
        "period": period,
        "steps": tr.steps,
        "done_p91": d91,
        "done_p92": d92,
        "done_total": done_waves,
        "target_total": total_waves,
        "completion_rate": round(done_waves / total_waves, 4),
        "throughput_waves_per_1k": throughput_per_1k,
        "lat_p50": p50,
        "lat_max": pmax,
        "lats_p91": l91,
        "lats_p92": l92,
        "resets_fired": dict(tr.fire_counts),
        "idle": tr.idle,
        "dt": round(tr.dt, 2),
    }


# ────────────────────────────────────────────────────────── 主验收流程
def main() -> int:
    open_log()
    t_all = time.time()
    hr("=")
    log("P113（8d / v0.112.0）：多任务并发调度、动态故障注入与吞吐上限基准（0 改边）")
    hr("=")

    rt = BrainRuntime(DEFAULT_BASELINE_DIR)
    log(
        f"[Runtime] baseline={rt.baseline_dir} | n={rt.n_neurons:,} | nnz={rt.nnz:,} "
        f"| md5={rt.md5_initial} | ports={len(rt.isa.symbols())} | load={rt.load_dt:.2f}s"
    )

    prog_3lane = build_concurrent_3lane_program(steps=420)
    rep_3lane = rt.validate(prog_3lane, strict=True)
    prog_3lane.to_json()
    with open(PROG_3LANE_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(prog_3lane.to_json(indent=2) + "\n")
    log(f"[Program] Saved & validated {PROG_3LANE_PATH} (ok={rep_3lane.ok}, warnings={len(rep_3lane.warnings)})")

    prog_mutex = build_mutex_fault_program(steps=360)
    rt.validate(prog_mutex, strict=True)

    summary: Dict[str, Any] = {
        "version": "v0.112.0",
        "experiment": "P113_8d_concurrent_fault_bench",
        "baseline": rt.verify_baseline_integrity(),
        "suite1_3lane_isolation": {},
        "suite2_fault_injection": {},
        "suite3_mutex_fault": {},
        "suite4_throughput_sweep": {},
    }

    total_pass = 0
    total_runs = 0

    # =========================================================================
    # Suite 1: 3-Lane 异步并发隔离基准（Clean + AMP004 + AMP006）
    # =========================================================================
    hr()
    log("[Suite 1] 3-Lane 异步并发隔离基准（Clean 1 + AMP004 5 + AMP006 5 = 11 runs）")
    hr()
    s1_results: Dict[str, Any] = {}
    for label, amp, seeds in [
        ("Clean", 0.0, [11]),
        ("AMP004", 0.04, SEEDS_5),
        ("AMP006", 0.06, SEEDS_5),
    ]:
        passed = 0
        runs = []
        for sd in seeds:
            tr = rt.run(prog_3lane, noise_amp=amp, noise_hz=NOISE_HZ if amp > 0 else 0.0, seed=sd)
            ok, info = eval_3lane(tr, check_idle=(amp == 0.0))
            total_runs += 1
            if ok:
                passed += 1
                total_pass += 1
            runs.append({"seed": sd, "ok": ok, "dt": round(tr.dt, 2), **info})
            log(
                f"  [{label:6s} s={sd:2d}] {'PASS' if ok else 'FAIL'} dt={tr.dt:.2f}s "
                f"idle={info['idle']} | A:{info['laneA']} | B:{info['laneB']} | C:{info['laneC']} | wd={len(info['retries'])}"
            )
        s1_results[label] = {"passed": passed, "total": len(seeds), "runs": runs}
    summary["suite1_3lane_isolation"] = s1_results

    # =========================================================================
    # Suite 2: 动态故障注入与多看门狗协同自愈基准
    # =========================================================================
    hr()
    log("[Suite 2] 动态故障注入与多看门狗协同自愈基准（F1/F2/F3 定向故障 + F4 随机复合故障）")
    hr()
    s2_results: Dict[str, Any] = {"deterministic": {}, "randomized": {}}

    det_cases = [
        (
            "F1_LaneA_ChannelDrop",
            [FaultSpec("DROP_LA_P91", "channel_drop", t_start=45, duration=48, targets=("P91.SelA_S", "P91.SelB_S"), scope="dyn")],
            ("WD_LA_P91",),
            ("WD_LB_Fall", "WD_LC_A2"),
        ),
        (
            "F2_DualLane_SlotErase",
            [
                FaultSpec("ERASE_LB_SA", "slot_reset", t_start=130, targets=("P92.SelA_R",), val_key="V4"),
                FaultSpec("ERASE_LC_SY", "slot_reset", t_start=145, targets=("P94.SelY_R",), val_key="V4"),
            ],
            ("WD_LB_Fall", "WD_LC_A2"),
            ("WD_LA_P91",),
        ),
        (
            "F3_TripleStorm_Spurious",
            [
                FaultSpec("DROP_LA_P91", "channel_drop", t_start=45, duration=45, targets=("P91.SelA_S", "P91.SelB_S"), scope="dyn"),
                FaultSpec("ERASE_LB_SA", "slot_reset", t_start=140, targets=("P92.SelA_R",), val_key="V4"),
                FaultSpec("ERASE_LC_SY", "slot_reset", t_start=155, targets=("P94.SelY_R",), val_key="V4"),
                FaultSpec("SPUR_P99_REV", "spurious_pulse", t_start=100, duration=1, targets=("P99.REV",)),
            ],
            ("WD_LA_P91", "WD_LB_Fall", "WD_LC_A2"),
            (),
        ),
    ]

    for cname, specs, req_wd, forb_wd in det_cases:
        c_rec: Dict[str, Any] = {}
        for label, amp, seeds in [
            ("Clean", 0.0, [11]),
            ("AMP004", 0.04, SEEDS_5[:3]),
            ("AMP006", 0.06, SEEDS_5[:3]),
        ]:
            passed = 0
            runs = []
            for sd in seeds:
                inj = FaultInjector(specs)
                tr = rt.run(
                    prog_3lane,
                    noise_amp=amp,
                    noise_hz=NOISE_HZ if amp > 0 else 0.0,
                    seed=sd,
                    fault_injector=inj,
                )
                # F3 注入了 P99.REV 单拍伪脉冲，检查 P99.LTM 必须仍为 0（防误触发）
                ok, info = eval_3lane(
                    tr,
                    check_idle=(amp == 0.0 and cname != "F3_TripleStorm_Spurious"),
                    require_wd=req_wd if amp == 0.0 else (),
                    forbid_wd=forb_wd if amp == 0.0 else (),
                )
                if cname == "F3_TripleStorm_Spurious":
                    p99_ltm = tr.count("P99.LTM")
                    info["P99_LTM"] = p99_ltm
                    ok = ok and (p99_ltm == 0)
                total_runs += 1
                if ok:
                    passed += 1
                    total_pass += 1
                runs.append({"seed": sd, "ok": ok, "dt": round(tr.dt, 2), **info})
                log(
                    f"  [{cname:23s} | {label:6s} s={sd:2d}] {'PASS' if ok else 'FAIL'} "
                    f"wd={len(info['retries'])} faults={[ (f['name'], f['hits']) for f in info['faults'] ]}"
                )
            c_rec[label] = {"passed": passed, "total": len(seeds), "runs": runs}
        s2_results["deterministic"][cname] = c_rec

    # F4: 随机复合故障池（每次随机抽取 2 个不同通道/槽位故障 + 随机时刻抖动）
    random_pool = [
        {"name": "DROP_LA_P91", "kind": "channel_drop", "t_lo": 45, "t_hi": 55, "duration": 42, "targets": ["P91.SelA_S", "P91.SelB_S"], "scope": "dyn"},
        {"name": "ERASE_LA_S0", "kind": "slot_reset", "t_lo": 150, "t_hi": 230, "targets": ["P90.Sel0_R"], "val_key": "V4"},
        {"name": "ERASE_LB_SA", "kind": "slot_reset", "t_lo": 120, "t_hi": 210, "targets": ["P92.SelA_R"], "val_key": "V4"},
        {"name": "ERASE_LC_SY", "kind": "slot_reset", "t_lo": 140, "t_hi": 220, "targets": ["P94.SelY_R"], "val_key": "V4"},
        {"name": "SPUR_P99_REV", "kind": "spurious_pulse", "t_lo": 80, "t_hi": 240, "duration": 1, "targets": ["P99.REV"]},
    ]
    fault_seeds = [101, 202, 303, 404, 505]
    for label, amp in [("Clean", 0.0), ("AMP004", 0.04), ("AMP006", 0.06)]:
        passed = 0
        runs = []
        for idx, fsd in enumerate(fault_seeds):
            brain_seed = SEEDS_5[idx]
            specs = sample_random_faults(fsd, random_pool, k=2)
            inj = FaultInjector(specs)
            tr = rt.run(
                prog_3lane,
                noise_amp=amp,
                noise_hz=NOISE_HZ if amp > 0 else 0.0,
                seed=brain_seed,
                fault_injector=inj,
            )
            ok, info = eval_3lane(tr, check_idle=False)
            p99_ltm = tr.count("P99.LTM")
            ok = ok and (p99_ltm == 0)
            info["P99_LTM"] = p99_ltm
            total_runs += 1
            if ok:
                passed += 1
                total_pass += 1
            runs.append({"fault_seed": fsd, "brain_seed": brain_seed, "ok": ok, "dt": round(tr.dt, 2), **info})
            log(
                f"  [F4_Random2 | {label:6s} fs={fsd} bs={brain_seed:2d}] {'PASS' if ok else 'FAIL'} "
                f"wd={len(info['retries'])} faults={[f['name'] for f in info['faults']]}"
            )
        s2_results["randomized"][label] = {"passed": passed, "total": len(fault_seeds), "runs": runs}
    summary["suite2_fault_injection"] = s2_results

    # =========================================================================
    # Suite 3: 共享总线互斥争用 + 高优通道丢包恢复
    # =========================================================================
    hr()
    log("[Suite 3] 共享总线互斥争用 + 高优通道丢包恢复（Clean 1 + AMP004 3 + AMP006 3 = 7 runs）")
    hr()
    s3_results: Dict[str, Any] = {}
    mutex_specs = [
        FaultSpec("DROP_HIGH_P90", "channel_drop", t_start=45, duration=45, targets=("P90.Sel0_S",), scope="dyn"),
    ]
    for label, amp, seeds in [
        ("Clean", 0.0, [11]),
        ("AMP004", 0.04, SEEDS_5[:3]),
        ("AMP006", 0.06, SEEDS_5[:3]),
    ]:
        passed = 0
        runs = []
        for sd in seeds:
            inj = FaultInjector(mutex_specs)
            tr = rt.run(
                prog_mutex,
                noise_amp=amp,
                noise_hz=NOISE_HZ if amp > 0 else 0.0,
                seed=sd,
                fault_injector=inj,
            )
            ok, info = eval_mutex_fault(tr)
            total_runs += 1
            if ok:
                passed += 1
                total_pass += 1
            runs.append({"seed": sd, "ok": ok, "dt": round(tr.dt, 2), **info})
            log(
                f"  [MUTEX_FAULT | {label:6s} s={sd:2d}] {'PASS' if ok else 'FAIL'} "
                f"S0_late={info['S0_late']} Z91={info['Z91']} blocked={info['blocked_mutex']} wd={len(info['retries'])}"
            )
        s3_results[label] = {"passed": passed, "total": len(seeds), "runs": runs}
    summary["suite3_mutex_fault"] = s3_results

    # =========================================================================
    # Suite 4: 双通道多波次复用与吞吐上限压测（period 扫描）
    # =========================================================================
    hr()
    log("[Suite 4] 双通道多波次复用与吞吐上限扫描（P91+P92 × 5 waves, T_period ∈ {100, 60, 40, 30, 24, 20}）")
    hr()
    periods = [100, 60, 40, 30, 24, 20]
    s4_results: Dict[str, Any] = {}
    for label, amp, sd in [("Clean", 0.0, 11), ("AMP004", 0.04, 11), ("AMP006", 0.06, 11)]:
        rows = []
        for per in periods:
            prog_mw, st91, st92 = build_multiwave_program(period=per, n_waves=5)
            tr = rt.run(prog_mw, noise_amp=amp, noise_hz=NOISE_HZ if amp > 0 else 0.0, seed=sd)
            rec = eval_multiwave(tr, st91, st92, per)
            rows.append(rec)
            log(
                f"  [MW {label:6s} T={per:3d}] done={rec['done_total']:2d}/{rec['target_total']} "
                f"(P91={rec['done_p91']}/5 P92={rec['done_p92']}/5) "
                f"rate={rec['completion_rate']*100:5.1f}% thr={rec['throughput_waves_per_1k']:5.2f}/1k "
                f"lat_p50={rec['lat_p50']} lat_max={rec['lat_max']} idle={rec['idle']} dt={rec['dt']:.2f}s"
            )
        s4_results[label] = rows
    summary["suite4_throughput_sweep"] = s4_results

    # 基线完整性终检
    integrity = rt.verify_baseline_integrity()
    summary["baseline_final"] = integrity
    elapsed = time.time() - t_all
    summary["totals"] = {
        "assertion_passed": total_pass,
        "assertion_total": total_runs,
        "throughput_sweep_runs": len(periods) * 3,
        "elapsed_s": round(elapsed, 2),
        "baseline_ok": integrity["ok"],
    }

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    hr("=")
    log(
        f"P113 总汇：验收断言 {total_pass}/{total_runs} PASS | 吞吐扫描 {len(periods)*3} runs "
        f"| 基线完整性={'OK' if integrity['ok'] else 'FAIL'} (md5={integrity['md5_current']}) "
        f"| 总耗时={elapsed:.1f}s"
    )
    log(f"审计报告已导出：{REPORT_PATH}")
    hr("=")
    close_log()
    return 0 if (total_pass == total_runs and integrity["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
