"""P112（8c / v0.111.0）：独立运行时封装与声明式程序引擎全量验收（0 改边）

验收目标
--------
1. 验证 `src/runtime/primitive_router.py` 完全独立（不依赖 p110/p111），只读加载冻结基线
   `data/fly-data-diagloop-h2/`（n=166,700, nnz=25,583,459, md5 严格前后双校验，109 端口）；
2. 验证静态端口与依赖校验器（8 项负例/告警单元测试 + 11 份 JSON 声明式程序无损往返与静态校验）；
3. 验证 JSON 声明式程序引擎在 Clean（11 runs）、AMP004（25 runs）、AMP006（25 runs）下
   全量回归 61/61 ALL PASS（涵盖 Prog-1..4、优先级仲裁、AND 门控与跨全脑 9 模块 ALL9_WORKFLOW）；
4. 导出结构化轨迹审计报告至 `results/p112_audit_report.json`，总验收日志写入 `results/p112_stdout.txt`。
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

from src.runtime.primitive_router import (
    DEFAULT_BASELINE_DIR,
    NOISE_HZ,
    SEEDS_5,
    Action,
    BrainRuntime,
    CompoundRule,
    Cond,
    ExecutionTrace,
    ProgramValidationError,
    StimulusOp,
    WatchdogRule,
    WorkflowProgram,
    load_program,
    validate_program,
)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROG_DIR = os.path.join(ROOT, "programs")
LOG_PATH = os.path.join(ROOT, "results", "p112_stdout.txt")
AUDIT_PATH = os.path.join(ROOT, "results", "p112_audit_report.json")

_LOG_FH = None


def open_log():
    global _LOG_FH
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    _LOG_FH = open(LOG_PATH, "w", encoding="utf-8", newline="\n")


def close_log():
    global _LOG_FH
    if _LOG_FH is not None:
        _LOG_FH.close()
        _LOG_FH = None


def log(s: str = ""):
    print(s, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(s + "\n")
        _LOG_FH.flush()


def hr(ch: str = "-", n: int = 116):
    log(ch * n)


def ppath(filename: str) -> str:
    return os.path.join(PROG_DIR, filename)


# ────────────────────────────────────────────────────────── 评估函数（基于 ExecutionTrace）
def eval_blank(tr: ExecutionTrace) -> Tuple[bool, Dict[str, Any]]:
    return tr.total == 0, {"total": tr.total, "dt": round(tr.dt, 2)}


def eval_prog1(tr: ExecutionTrace, check_idle: bool = True) -> Tuple[bool, Dict[str, Any]]:
    t_w95 = tr.first_t("P95.W")
    t_z91 = tr.first_t("P91.Z")
    t_f92 = tr.first_t("P92.Fall")
    t_s0 = tr.first_t("P90.S0")
    s0_late = tr.cnt_win("P90.S0", tr.steps - 40, tr.steps)
    order_ok = (
        None not in (t_w95, t_z91, t_f92, t_s0)
        and t_w95 < t_z91 < t_f92 < t_s0
    )
    rules_ok = all(
        tr.fire_counts.get(k, 0) == 1
        for k in ("R1_P95W_to_P91", "R2_P91Z_to_P92", "R3_P92Fall_to_P90")
    )
    idle_ok = (tr.idle == 0) if check_idle else True
    ok = order_ok and (s0_late == 40) and rules_ok and idle_ok
    return ok, {
        "W95": t_w95, "Z91": t_z91, "F92": t_f92, "S0": t_s0,
        "S0_late": s0_late, "idle": tr.idle, "rules": tr.fire_log,
    }


def eval_prog2(tr: ExecutionTrace, missing_slot: str) -> Tuple[bool, Dict[str, Any]]:
    t_fall = tr.first_t("P93.Fall")
    t_se2 = tr.first_t("P94.SE2")
    a2_late = tr.cnt_win("P94.A2", tr.steps - 80, tr.steps)
    fc = tr.fire_counts
    if missing_slot == "SA":
        branch_ok = (fc.get("R_F1_fix_SA", 0) == 1 and fc.get("R_F2_fix_SB", 0) == 0)
    else:
        branch_ok = (fc.get("R_F2_fix_SB", 0) == 1 and fc.get("R_F1_fix_SA", 0) == 0)
    ok = (t_fall is not None and t_se2 is not None and t_fall < t_se2 and a2_late >= 3 and branch_ok)
    return ok, {
        "Fall93": t_fall, "SE2_94": t_se2, "A2_94_late": a2_late,
        "retries": tr.retry_log, "rules": tr.fire_log,
    }


def eval_prog3(tr: ExecutionTrace) -> Tuple[bool, Dict[str, Any]]:
    d3 = tr.spikes("P97.D3")
    t_w95 = tr.first_t("P95.W")
    t_fall = tr.first_t("P93.Fall")
    t_p1 = tr.first_t("P99.P1")
    t_ltm = tr.first_t("P99.LTM")
    a2_94_pre = tr.cnt_win("P94.A2", 0, t_ltm + 1) if t_ltm is not None else 0
    a2_94_post = tr.cnt_win("P94.A2", t_ltm + 3, tr.steps) if t_ltm is not None else -1
    d3_post = tr.cnt_win("P97.D3", t_ltm + 1, tr.steps) if t_ltm is not None else -1
    a2_97_post = tr.cnt_win("P97.A2", t_ltm + 1, tr.steps) if t_ltm is not None else 0

    rules_ok = all(
        tr.fire_counts.get(k, 0) == 1
        for k in ("R1_P95W_arm_STM_and_R2", "R2_P1_trigger_R3", "R3_LTM_verify_R4")
    )
    chain_ok = (
        None not in (t_w95, t_fall, t_p1, t_ltm)
        and t_w95 < t_fall < t_p1 < t_ltm
        and len(d3) >= 3
    )
    func_ok = (a2_94_pre >= 2 and a2_94_post == 0 and d3_post == 0 and a2_97_post >= 3)
    ok = rules_ok and chain_ok and func_ok
    return ok, {
        "W95": t_w95, "D3": d3, "Fall93": t_fall, "P1": t_p1, "LTM": t_ltm,
        "A2_94": f"{a2_94_pre}/{a2_94_post}", "A2_97": a2_97_post, "d3_post": d3_post,
        "retries": tr.retry_log, "rules": tr.fire_log,
    }


def eval_prog4(tr: ExecutionTrace, policy: str) -> Tuple[bool, Dict[str, Any]]:
    s0_late = tr.cnt_win("P90.S0", tr.steps - 80, tr.steps)
    s0_all = tr.count("P90.S0")
    z91_late = tr.cnt_win("P91.Z", tr.steps - 80, tr.steps)
    z91_all = tr.count("P91.Z")
    if policy == "A_CONSERVATIVE":
        ok = (s0_late == 80 and z91_all == 0)
    else:
        ok = (s0_all == 0 and z91_late >= 4)
    return ok, {
        "S0": f"{s0_all}/{s0_late}", "Z91": f"{z91_all}/{z91_late}", "rules": tr.fire_log,
    }


def eval_priority_arbit(tr: ExecutionTrace) -> Tuple[bool, Dict[str, Any]]:
    s0_late = tr.cnt_win("P90.S0", tr.steps - 80, tr.steps)
    z91_all = tr.count("P91.Z")
    fc = tr.fire_counts
    ok = (
        fc.get("R_HIGH_winner_P90", 0) == 1
        and fc.get("R_LOW_conflict_P91", 0) == 0
        and len(tr.blocked_mutex) > 0
        and s0_late == 80
        and z91_all == 0
    )
    return ok, {
        "S0_late": s0_late, "Z91": z91_all,
        "blocked_mutex": len(tr.blocked_mutex), "rules": tr.fire_log,
    }


def eval_and_gate(tr: ExecutionTrace, expect_fire: bool) -> Tuple[bool, Dict[str, Any]]:
    s0_all = tr.count("P90.S0")
    s0_late = tr.cnt_win("P90.S0", tr.steps - 60, tr.steps)
    fired = tr.fire_counts.get("R_AND_P95W_and_P91Z_to_P90", 0)
    if expect_fire:
        ok = (fired == 1 and s0_late == 60)
    else:
        ok = (fired == 0 and s0_all == 0)
    return ok, {"fired": fired, "S0": f"{s0_all}/{s0_late}", "rules": tr.fire_log}


def eval_all9(tr: ExecutionTrace) -> Tuple[bool, Dict[str, Any]]:
    t_w95 = tr.first_t("P95.W")
    t_z91 = tr.first_t("P91.Z")
    t_f92 = tr.first_t("P92.Fall")
    r2_ts = [t for t, nm in tr.fire_log if nm == "R2_AND_auth_loop5_heal"]
    t_r2 = r2_ts[0] if r2_ts else 0
    f93_after_r2 = [t for t in tr.spikes("P93.Fall") if t > t_r2]
    t_f93 = f93_after_r2[0] if f93_after_r2 else None
    t_p1 = tr.first_t("P99.P1")
    t_ltm = tr.first_t("P99.LTM")
    t_s0 = tr.first_t("P90.S0")

    a2_94_pre = tr.cnt_win("P94.A2", 0, t_ltm + 1) if t_ltm is not None else 0
    a2_94_post = tr.cnt_win("P94.A2", t_ltm + 3, tr.steps) if t_ltm is not None else -1
    d3_post = tr.cnt_win("P97.D3", t_ltm + 1, tr.steps) if t_ltm is not None else -1
    a2_97_post = tr.cnt_win("P97.A2", t_ltm + 1, tr.steps) if t_ltm is not None else 0
    s0_late = tr.cnt_win("P90.S0", tr.steps - 40, tr.steps)

    fc = tr.fire_counts
    rules_ok = (
        fc.get("R1_LOW_noise_conflict", 0) == 0
        and fc.get("R1_P95_fanout_P91_P92", 0) == 1
        and fc.get("R2_AND_auth_loop5_heal", 0) == 1
        and fc.get("R3_P1_trigger_R3", 0) == 1
        and fc.get("R4_LTM_verify_R4", 0) == 1
        and fc.get("R5_AND_NOT_archive_P90", 0) == 1
    )
    order_ok = (
        None not in (t_w95, t_z91, t_f92, t_f93, t_p1, t_ltm, t_s0)
        and t_w95 < min(t_z91, t_f92)
        and max(t_z91, t_f92) < t_f93 < t_p1 < t_ltm < t_s0
    )
    func_ok = (a2_94_pre >= 2 and a2_94_post == 0 and d3_post == 0 and a2_97_post >= 3 and s0_late == 40)
    ok = rules_ok and order_ok and func_ok
    return ok, {
        "W95": t_w95, "Z91": t_z91, "F92": t_f92, "F93": t_f93,
        "P1": t_p1, "LTM": t_ltm, "S0": t_s0, "S0_late": s0_late,
        "A2_94": f"{a2_94_pre}/{a2_94_post}", "A2_97": a2_97_post, "d3_post": d3_post,
        "retries": tr.retry_log, "blocked": len(tr.blocked_mutex),
    }


# ────────────────────────────────────────────────────────── 静态校验器单元测试
def run_static_validation_suite(rt: BrainRuntime) -> Tuple[bool, Dict[str, Any]]:
    hr("-")
    log("[2/5] 静态端口/依赖校验器单元测试 + JSON 无损往返测试")
    hr("-")

    isa = rt.isa
    neg_results: List[Dict[str, Any]] = []
    all_ok = True

    def check_neg(case_name: str, prog: WorkflowProgram, expect_codes: Tuple[str, ...]):
        nonlocal all_ok
        rep = validate_program(prog, isa, strict=False)
        codes = {e.code for e in rep.errors}
        hit_exc = False
        try:
            validate_program(prog, isa, strict=True)
        except ProgramValidationError:
            hit_exc = True
        ok = (not rep.ok) and hit_exc and set(expect_codes).issubset(codes)
        all_ok = all_ok and ok
        neg_results.append({
            "case": case_name, "ok": ok, "expected": list(expect_codes), "actual": sorted(codes),
        })
        log(f"  [{'PASS' if ok else 'FAIL'}] {case_name:<26} expect={list(expect_codes)} actual={sorted(codes)}")

    # 1. 未知符号端口
    check_neg(
        "NEG_UNKNOWN_SYMBOL",
        WorkflowProgram(
            name="bad_sym", steps=100,
            rules=(CompoundRule("R1", (Cond("P95.NO_SUCH_PORT"),), (Action("write", ("P90.BAD_SEL",), "V1"),)),),
        ),
        ("UNKNOWN_SYMBOL",),
    )

    # 2. 非法动作类型与通道名
    check_neg(
        "NEG_BAD_ACTION_AND_VAL",
        WorkflowProgram(
            name="bad_act", steps=100,
            rules=(
                CompoundRule("R1", (Cond("P95.W"),), (Action("invalid_op", ("P90.Sel0_S",), "V1"),)),
                CompoundRule("R2", (Cond("P95.W"),), (Action("write", ("P90.Sel0_S",), "V99"),)),
            ),
        ),
        ("INVALID_ACTION_KIND", "INVALID_VAL_KEY"),
    )

    # 3. 重复规则名
    check_neg(
        "NEG_DUPLICATE_RULE",
        WorkflowProgram(
            name="dup_rule", steps=100,
            rules=(
                CompoundRule("R_DUP", (Cond("P95.W"),), (Action("write", ("P90.Sel0_S",), "V1"),)),
                CompoundRule("R_DUP", (Cond("P91.Z"),), (Action("write", ("P90.Sel0_S",), "V1"),)),
            ),
        ),
        ("DUPLICATE_RULE",),
    )

    # 4. 不存在的 after_rules 前置引用
    check_neg(
        "NEG_MISSING_AFTER_RULE",
        WorkflowProgram(
            name="missing_dep", steps=100,
            rules=(
                CompoundRule("R1", (Cond("P95.W"),), (Action("write", ("P90.Sel0_S",), "V1"),), after_rules=("R_GHOST",)),
            ),
        ),
        ("MISSING_AFTER_RULE",),
    )

    # 5. after_rules DAG 环路检测（A -> B -> A）
    check_neg(
        "NEG_DEPENDENCY_CYCLE",
        WorkflowProgram(
            name="dep_cycle", steps=100,
            rules=(
                CompoundRule("R_A", (Cond("P95.W"),), (Action("write", ("P90.Sel0_S",), "V1"),), after_rules=("R_B",)),
                CompoundRule("R_B", (Cond("P91.Z"),), (Action("write", ("P90.Sel0_S",), "V1"),), after_rules=("R_A",)),
            ),
        ),
        ("DEPENDENCY_CYCLE",),
    )

    # 6. 看门狗非法引用与非法模式
    check_neg(
        "NEG_BAD_WATCHDOG",
        WorkflowProgram(
            name="bad_wd", steps=100,
            rules=(CompoundRule("R1", (Cond("P95.W"),), (Action("write", ("P90.Sel0_S",), "V1"),)),),
            watchdogs=(
                WatchdogRule(
                    name="WD1", watch_rule="R_NONE", timeout=30, expect_sym="P90.S0",
                    mode="bogus_mode", actions=(Action("write", ("P90.Sel0_S",), "V1"),),
                ),
            ),
        ),
        ("MISSING_WATCH_RULE", "INVALID_WD_MODE"),
    )

    # 7. 刺激越界与非法模块名
    check_neg(
        "NEG_STIM_RANGE_AND_MOD",
        WorkflowProgram(
            name="bad_stim", steps=100,
            idle_modules=("P999",),
            stimuli=(StimulusOp("pulse", t0=120, targets=("P95.ZD",)),),
        ),
        ("STIM_OUT_OF_RANGE", "UNKNOWN_MODULE"),
    )

    # 8. 非选择器写入静态告警（应放行 ok=True 且产生 NON_SELECTOR_WRITE warning）
    warn_prog = WorkflowProgram(
        name="warn_non_sel", steps=100,
        rules=(CompoundRule("R1", (Cond("P95.W"),), (Action("write", ("P90.S0",), "V1"),)),),
    )
    wrep = validate_program(warn_prog, isa, strict=True)
    warn_ok = wrep.ok and any(w.code == "NON_SELECTOR_WRITE" for w in wrep.warnings)
    all_ok = all_ok and warn_ok
    neg_results.append({
        "case": "WARN_NON_SELECTOR_WRITE",
        "ok": warn_ok,
        "warnings": [w.code for w in wrep.warnings],
    })
    log(f"  [{'PASS' if warn_ok else 'FAIL'}] {'WARN_NON_SELECTOR_WRITE':<26} ok={wrep.ok} warnings={[w.code for w in wrep.warnings]}")

    # 9. 11 份标准 JSON 程序加载 + 静态校验 + 无损往返
    json_files = sorted(f for f in os.listdir(PROG_DIR) if f.endswith(".json"))
    json_results: List[Dict[str, Any]] = []
    for jf in json_files:
        fp = ppath(jf)
        prog = load_program(fp)
        rep = rt.validate(prog, strict=False)
        roundtrip_ok = (WorkflowProgram.from_json(prog.to_json()).to_dict() == prog.to_dict())
        ok = rep.ok and (len(rep.warnings) == 0) and roundtrip_ok
        all_ok = all_ok and ok
        json_results.append({
            "file": jf, "name": prog.name, "steps": prog.steps,
            "rules": len(prog.rules), "watchdogs": len(prog.watchdogs),
            "valid": rep.ok, "warnings": len(rep.warnings), "roundtrip": roundtrip_ok, "ok": ok,
        })
        log(
            f"  [{'PASS' if ok else 'FAIL'}] JSON {jf:<32} name={prog.name:<22} "
            f"rules={len(prog.rules)} wd={len(prog.watchdogs)} roundtrip={roundtrip_ok}"
        )

    return all_ok, {
        "ok": all_ok,
        "negative_and_warning_cases": neg_results,
        "json_programs": json_results,
    }


# ────────────────────────────────────────────────────────── 主验收流程
def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P112（8c / v0.111.0）：独立运行时封装与声明式程序引擎全量验收（0 改边）")
    log(f"只读冻结基线: {DEFAULT_BASELINE_DIR}")
    hr("=")

    # 1. 初始化独立运行时并校验基线
    rt = BrainRuntime(baseline_dir=DEFAULT_BASELINE_DIR, device="cpu")
    log(
        f"[1/5] 独立运行时加载 PASS: n={rt.n_neurons:,}  nnz={rt.nnz:,}  "
        f"md5={rt.md5_initial}  load_dt={rt.load_dt:.2f}s"
    )
    log(
        f"      PrimitiveISA 符号端口: {len(rt.isa.sym_to_id)}（9 套原语 + {len(rt.isa.inh_map)} APL INH）"
        f"  分布={rt.isa.port_summary()}"
    )

    # 2. 静态校验与 JSON 往返测试
    static_ok, static_report = run_static_validation_suite(rt)

    # 3. Clean 全量声明式回归（11 runs）
    hr("-")
    log("[3/5] Clean 全量声明式回归（amp=0.00, seed=11，全部直接由 JSON 加载执行，11 runs）")
    hr("-")

    clean_specs = [
        ("1_BLANK", "blank_baseline.json", lambda tr: eval_blank(tr)),
        ("2_PROG1_SOFT_WIRE", "prog1_soft_wire.json", lambda tr: eval_prog1(tr, check_idle=True)),
        ("3_RETRY_PROG2A", "prog2a_diag_fix_sa.json", lambda tr: eval_prog2(tr, "SA")),
        ("4_RETRY_PROG2B", "prog2b_diag_fix_sb.json", lambda tr: eval_prog2(tr, "SB")),
        ("5_RETRY_PROG3", "prog3_self_heal_chain.json", lambda tr: eval_prog3(tr)),
        ("6A_PROG4A_CONSERVATIVE", "prog4a_policy_conservative.json", lambda tr: eval_prog4(tr, "A_CONSERVATIVE")),
        ("6B_PROG4B_AGGRESSIVE", "prog4b_policy_aggressive.json", lambda tr: eval_prog4(tr, "B_AGGRESSIVE")),
        ("7_PRIORITY_ARBIT", "priority_arbit.json", lambda tr: eval_priority_arbit(tr)),
        ("8A_AND_GATE_NEG", "and_gate_neg.json", lambda tr: eval_and_gate(tr, False)),
        ("8B_AND_GATE_POS", "and_gate_pos.json", lambda tr: eval_and_gate(tr, True)),
        ("9_ALL9_WORKFLOW", "all9_workflow.json", lambda tr: eval_all9(tr)),
    ]

    clean_pass = 0
    audit_traces: Dict[str, Any] = {}
    for label, fname, ev_fn in clean_specs:
        tr = rt.run(ppath(fname), noise_amp=0.0, noise_hz=0.0, seed=11)
        ok, info = ev_fn(tr)
        if ok:
            clean_pass += 1
        log(f"  [{'PASS' if ok else 'FAIL'}] {label:<24} dt={tr.dt:.2f}s  {info}")
        if label in ("2_PROG1_SOFT_WIRE", "7_PRIORITY_ARBIT", "9_ALL9_WORKFLOW"):
            audit_traces[f"CLEAN_{label}"] = tr.to_audit_dict()

    # 4. 跨 5 seed 抗噪回归（amp=0.04 & amp=0.06，共 50 runs）
    hr("-")
    log("[4/5] 跨 5 seed 抗噪声明式回归（amp=0.04 & amp=0.06, noise_hz=1.2, seeds=[11,22,33,44,55], 50 runs）")
    hr("-")

    noise_specs = [
        ("PROG1", "prog1_soft_wire.json", lambda tr: eval_prog1(tr, check_idle=False)),
        ("RETRY_PROG2A", "prog2a_diag_fix_sa.json", lambda tr: eval_prog2(tr, "SA")),
        ("RETRY_PROG2B", "prog2b_diag_fix_sb.json", lambda tr: eval_prog2(tr, "SB")),
        ("RETRY_PROG3", "prog3_self_heal_chain.json", lambda tr: eval_prog3(tr)),
        ("ALL9_WORKFLOW", "all9_workflow.json", lambda tr: eval_all9(tr)),
    ]

    noise_summary: Dict[str, Dict[str, int]] = {}
    for amp in (0.04, 0.06):
        amp_key = f"AMP{int(round(amp * 100)):03d}"
        noise_summary[amp_key] = {}
        log(f"  >> 噪声档位 {amp_key} (noise_amp={amp}, noise_hz={NOISE_HZ})")
        for label, fname, ev_fn in noise_specs:
            p_cnt = 0
            retry_notes = []
            for seed in SEEDS_5:
                tr = rt.run(ppath(fname), noise_amp=amp, noise_hz=NOISE_HZ, seed=seed)
                ok, info = ev_fn(tr)
                if ok:
                    p_cnt += 1
                if tr.retry_log:
                    retry_notes.append(f"S{seed}:{tr.retry_log}")
                if amp == 0.06 and (
                    (label == "RETRY_PROG2B" and seed == 11)
                    or (label == "RETRY_PROG3" and seed == 22)
                    or (label == "ALL9_WORKFLOW" and seed in (11, 22, 55))
                ):
                    audit_traces[f"{amp_key}_{label}_S{seed}"] = tr.to_audit_dict()
                if not ok:
                    log(f"     [FAIL] {amp_key} {label} S{seed}: {info}")
            noise_summary[amp_key][label] = p_cnt
            r_str = "  retries=" + "; ".join(retry_notes) if retry_notes else ""
            log(f"     [{'PASS' if p_cnt == 5 else 'FAIL'}] {label:<16} {p_cnt}/5{r_str}")

    # 5. 导出结构化审计报告与后置基线只读双校验
    hr("-")
    integrity = rt.verify_baseline_integrity()
    amp004_pass = sum(noise_summary["AMP004"].values())
    amp006_pass = sum(noise_summary["AMP006"].values())
    sim_pass = clean_pass + amp004_pass + amp006_pass
    sim_total = len(clean_specs) + 25 + 25
    all_pass = static_ok and integrity["ok"] and (sim_pass == sim_total)

    audit_payload = {
        "node": "P112 (8c / v0.111.0)",
        "elapsed_s": round(time.time() - t_all, 2),
        "all_pass": all_pass,
        "baseline": integrity,
        "isa_ports": {
            "total_symbols": len(rt.isa.sym_to_id),
            "apl_inh_count": len(rt.isa.inh_map),
            "by_module": rt.isa.port_summary(),
        },
        "static_validation": static_report,
        "regression_summary": {
            "clean": f"{clean_pass}/{len(clean_specs)}",
            "amp004": f"{amp004_pass}/25",
            "amp006": f"{amp006_pass}/25",
            "total_sim_runs": f"{sim_pass}/{sim_total}",
            "by_noise_and_program": noise_summary,
        },
        "audit_traces": audit_traces,
    }
    with open(AUDIT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(audit_payload, fh, ensure_ascii=False, indent=2)

    log(f"[5/5] 结构化轨迹审计报告已落盘: {AUDIT_PATH}（含 {len(audit_traces)} 条代表性全轨迹）")
    log(
        f"      只读后置校验 {'PASS' if integrity['ok'] else 'FAIL'}: "
        f"md5={integrity['md5_current']}（0 改边锁定）"
    )
    hr("=")
    log(
        f"P112（8c / v0.111.0）总验收汇总: "
        f"Static={'PASS' if static_ok else 'FAIL'}  "
        f"Clean={clean_pass}/{len(clean_specs)}  "
        f"AMP004={amp004_pass}/25  "
        f"AMP006={amp006_pass}/25  "
        f"SimTotal={sim_pass}/{sim_total}  "
        f"Elapsed={time.time() - t_all:.1f}s  "
        f"-> {'ALL PASS ✓' if all_pass else 'FAILED ✗'}"
    )
    hr("=")
    close_log()
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
