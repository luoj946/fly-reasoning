"""P116（8g / v0.115.0）：7 模块全硬件闭环 + 异构选择性 LTM 检索 + fly-cli 一体化工具链验收基准。

三大套件
--------
1. Suite 1（方向 3，0 改边）：`fly_cli` 六子命令（info/compile/decompile/validate/run/audit）端到端验收
   + 全量 15 份声明式程序静态校验与 DSL↔JSON 往返校验。
2. Suite 2（方向 2，0 改边，冻结基线 `data/fly-data-diagloop-h2/`）：
   - 2a `SEL_A_NORM_B_A`（`STUB_A_VISIT1 -> NORMAL_B -> STUB_A_VISIT2`，7 runs）：
     验证 `P99.LTM + P94.SX` 锁存、`NORMAL_B` 零误触发 `ACT_HARD_RESET`、`STUB_A_VISIT2` 跳过试错加速；
   - 2b `SEL_B_NORM_C_B`（`STUB_B_VISIT1 -> NORMAL_C -> STUB_B_VISIT2`，7 runs）：
     验证 B/C 通道对称性（`P94.SY` 锁存、`NORMAL_C` 常规修复、`STUB_B_VISIT2` 跳过试错加速）。
3. Suite 3（方向 1，独立物理拓扑 `data/fly-data-diagloop-p95-p99/`，子进程隔离加载）：
   - 在冻结基线 `h2` 克隆体上新增 4 条物理桥边：`P95.W -> P91.SetA/SetB`、`P95.W -> P99.SetM`、`P91.Z -> P99.REV`
     （`w=2.2`，`nnz = 25,583,463`），原基线 `h2` 0 改边只读锁定；
   - 3a（14 runs）：同时删除 `CL_ESCALATE_HARD_RESET` 与 `CL_CONSOLIDATE_LTM` 两条软路由规则，
     验证纯硬件级惊讶升级 + 纯硬件级 `P99.LTM` 巩固 + 二访快路径加速；
   - 3b（5 runs）：健康/单故障/P112 `prog3` 零串扰回归。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

from scipy import sparse

from src.runtime import (
    DEFAULT_BASELINE_DIR,
    NOISE_HZ,
    SEEDS_5,
    BrainRuntime,
    PlantEnvBridge,
    SubSystemPlantEnv,
    WorkOrder,
    WorkflowProgram,
    compile_file,
    load_program,
    md5_file,
    read_W,
    verify_roundtrip,
)
from src.tools import load_json_if_exists, render_audit_html, trace_to_audit_dict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG_PATH = os.path.join(ROOT, "results", "p116_stdout.txt")
REPORT_PATH = os.path.join(ROOT, "results", "p116_report.json")
AUDIT_HTML_PATH = os.path.join(ROOT, "results", "p116_trace_audit.html")
SEL_DSL_PATH = os.path.join(ROOT, "programs", "selective_ltm_agent.flydsl")
SEL_JSON_PATH = os.path.join(ROOT, "programs", "selective_ltm_agent.json")
P95_P99_TOPO_DIR = os.path.join(ROOT, "data", "fly-data-diagloop-p95-p99")

W_BRIDGE = 2.2
SEEDS_3 = SEEDS_5[:3]  # (11, 22, 33)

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


def hr(ch: str = "-", n: int = 112) -> None:
    log(ch * n)


def noise_matrix() -> List[Tuple[str, float, float, int]]:
    out = [("Clean", 0.0, 0.0, 11)]
    for s in SEEDS_3:
        out.append((f"AMP004_S{s}", 0.04, NOISE_HZ, s))
    for s in SEEDS_3:
        out.append((f"AMP006_S{s}", 0.06, NOISE_HZ, s))
    return out


def build_phys7_topology(src_dir: str, dst_dir: str, rt_ref: BrainRuntime) -> Dict[str, Any]:
    """克隆冻结基线至独立目录，新增 4 条物理桥边构建 7 模块全硬件自愈+巩固拓扑。"""
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(dst_dir, fn)
        if os.path.isfile(sp) and fn != "weights.npz":
            shutil.copy2(sp, dp)

    W_csr = read_W(src_dir)
    W = W_csr.tolil()

    def find_set_node(slot_nid: int) -> int:
        a, b = int(W_csr.indptr[slot_nid]), int(W_csr.indptr[slot_nid + 1])
        cands = [int(W_csr.indices[k]) for k in range(a, b) if abs(float(W_csr.data[k]) - 60.0) < 1e-6]
        assert len(cands) == 1, f"slot {slot_nid} expected 1 Set node, got {cands}"
        return cands[0]

    p95w = rt_ref.isa.node("P95.W")
    p91z = rt_ref.isa.node("P91.Z")
    set_a = find_set_node(rt_ref.isa.node("P91.SA"))
    set_b = find_set_node(rt_ref.isa.node("P91.SB"))
    set_m = find_set_node(rt_ref.isa.node("P99.STM"))
    rev99 = rt_ref.isa.node("P99.REV")

    specs = [
        ("P95.W", p95w, "P91.SetA", set_a, W_BRIDGE),
        ("P95.W", p95w, "P91.SetB", set_b, W_BRIDGE),
        ("P95.W", p95w, "P99.SetM", set_m, W_BRIDGE),
        ("P91.Z", p91z, "P99.REV",  rev99, W_BRIDGE),
    ]
    added_edges = []
    for pre_name, pre_id, post_name, post_id, w_new in specs:
        prev = float(W[post_id, pre_id])
        W[post_id, pre_id] = w_new
        added_edges.append({
            "pre": f"{pre_name}({pre_id})",
            "post": f"{post_name}({post_id})",
            "prev_w": prev,
            "new_w": w_new,
        })

    W_out = W.tocsr()
    out_w_path = os.path.join(dst_dir, "weights.npz")
    with open(out_w_path, "wb") as fh:
        sparse.save_npz(fh, W_out)
    new_md5 = md5_file(out_w_path)
    return {
        "dst_dir": dst_dir,
        "nnz_before": int(W_csr.nnz),
        "nnz_after": int(W_out.nnz),
        "delta_nnz": int(W_out.nnz - W_csr.nnz),
        "md5": new_md5,
        "added_edges": added_edges,
    }


def make_phys7_hw_program(base_prog: WorkflowProgram, steps: int = 480) -> WorkflowProgram:
    """移除 CL_ESCALATE_HARD_RESET 与 CL_CONSOLIDATE_LTM 两条软路由规则，完全交由硬件桥边驱动。"""
    d = base_prog.to_dict()
    d["name"] = "PHYS7_HW_ESCALATE_AND_LTM"
    d["steps"] = int(steps)
    d["rules"] = [
        r for r in d["rules"]
        if r["name"] not in ("CL_ESCALATE_HARD_RESET", "CL_CONSOLIDATE_LTM")
    ]
    return WorkflowProgram.from_dict(d)


def run_suite3_worker(out_json_path: str, expected_md5: str, expected_nnz: int) -> int:
    """独立子进程执行 Suite 3（隔离加载 data/fly-data-diagloop-p95-p99）。"""
    os.environ["FLY_DATA"] = P95_P99_TOPO_DIR
    rt7 = BrainRuntime(
        baseline_dir=P95_P99_TOPO_DIR,
        expected_md5=expected_md5,
        expected_nnz=expected_nnz,
    )
    prog_ltm_base = load_program(os.path.join(ROOT, "programs", "dual_fault_ltm_agent.json"))
    prog_hw7 = make_phys7_hw_program(prog_ltm_base, steps=480)
    rt7.validate(prog_hw7, strict=True)

    worker_traces: List[Dict[str, Any]] = []

    # 3a: 14 runs（STUB_A / STUB_B 两轮跨工单，纯硬件升级 + 纯硬件 LTM 巩固 + 二访快路径）
    s3a_runs = []
    s3a_pass = 0
    for cname, st, stub, exp_rep in [
        ("PHYS7_STUB_A", (("A", 0), ("B", 1), ("C", 1)), ("A",), "ACT_REPAIR_A"),
        ("PHYS7_STUB_B", (("A", 1), ("B", 0), ("C", 1)), ("B",), "ACT_REPAIR_B"),
    ]:
        for nlabel, amp, hz, seed in noise_matrix():
            env = SubSystemPlantEnv([
                WorkOrder(f"{cname}_V1", st, stubborn=stub),
                WorkOrder(f"{cname}_V2", st, stubborn=stub),
            ])
            br = PlantEnvBridge(env)
            tr = rt7.run(prog_hw7, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
            sm = br.summary()
            od1, od2 = sm["orders"][0], sm["orders"][1]
            acts1 = [a["action"] for a in od1["actions"]]
            acts2 = [a["action"] for a in od2["actions"]]
            dur1 = (od1["t_solved"] - od1["t_start"]) if od1["t_solved"] is not None else None
            dur2 = (od2["t_solved"] - od2["t_start"]) if od2["t_solved"] is not None else None
            speedup = round(100.0 * (1.0 - dur2 / dur1), 1) if (dur1 and dur2) else None
            p95w = tr.times.get(rt7.isa.node("P95.W"), [])
            p91z = tr.times.get(rt7.isa.node("P91.Z"), [])
            stm = tr.times.get(rt7.isa.node("P99.STM"), [])
            p1 = tr.times.get(rt7.isa.node("P99.P1"), [])
            ltm = tr.times.get(rt7.isa.node("P99.LTM"), [])
            ok = (
                sm["all_solved"]
                and sm["invalid_commits"] == 0
                and (exp_rep in acts1 and "ACT_HARD_RESET" in acts1)
                and (exp_rep not in acts2 and "ACT_HARD_RESET" in acts2 and "ACT_COMMIT" in acts2)
                and ("CL_ESCALATE_HARD_RESET" not in tr.fire_counts)
                and ("CL_CONSOLIDATE_LTM" not in tr.fire_counts)
                and len(p95w) >= 3 and len(p91z) >= 2 and len(stm) >= 3 and len(p1) >= 3 and len(ltm) >= 50
                and (dur1 is not None and dur2 is not None and dur2 < dur1)
                and (amp > 0 or tr.idle == 0)
            )
            if ok:
                s3a_pass += 1
            s3a_runs.append({
                "case": cname, "noise": nlabel, "ok": ok,
                "dur1": dur1, "dur2": dur2, "speedup_pct": speedup,
                "p95w_first": p95w[0] if p95w else None,
                "p91z_first": p91z[0] if p91z else None,
                "stm_first": stm[0] if stm else None,
                "p1_first": p1[0] if p1 else None,
                "ltm_first": ltm[0] if ltm else None,
                "ltm_cnt": len(ltm),
                "acts1": acts1, "acts2": acts2, "idle": tr.idle, "dt": round(tr.dt, 3),
            })
            if cname == "PHYS7_STUB_A" and nlabel in ("Clean", "AMP006_S11"):
                worker_traces.append(trace_to_audit_dict(
                    tr,
                    label=f"Suite 3a · PHYS7 HW Escalate+LTM ({nlabel})",
                    notes=f"NO soft escalate/consolidate! P95.W@{p95w[0] if p95w else None}->P91.Z@{p91z[0] if p91z else None}->LTM@{ltm[0] if ltm else None}, dur {dur1}->{dur2} (-{speedup}%)",
                ))

    # 3b: 5 runs 零串扰回归
    prog_short = make_phys7_hw_program(prog_ltm_base, steps=240)
    s3b_runs = []
    s3b_pass = 0
    for cname, st, amp, seed in [
        ("PHYS7_HEALTHY_Clean", (("A", 1), ("B", 1), ("C", 1)), 0.0, 11),
        ("PHYS7_HEALTHY_AMP004", (("A", 1), ("B", 1), ("C", 1)), 0.04, 11),
        ("PHYS7_FAULT_A_Clean", (("A", 0), ("B", 1), ("C", 1)), 0.0, 11),
        ("PHYS7_FAULT_A_AMP004", (("A", 0), ("B", 1), ("C", 1)), 0.04, 11),
    ]:
        env = SubSystemPlantEnv([WorkOrder(cname, st)])
        br = PlantEnvBridge(env)
        tr = rt7.run(prog_short, noise_amp=amp, noise_hz=(NOISE_HZ if amp > 0 else 0.0), seed=seed, env_bridge=br)
        sm = br.summary()
        od = sm["orders"][0]
        acts = [a["action"] for a in od["actions"]]
        ltm_cnt = len(tr.times.get(rt7.isa.node("P99.LTM"), []))
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and ("ACT_HARD_RESET" not in acts)
            and ltm_cnt == 0
            and (amp > 0 or tr.idle == 0)
        )
        if ok:
            s3b_pass += 1
        s3b_runs.append({"case": cname, "ok": ok, "t_solved": od["t_solved"], "actions": acts, "ltm_cnt": ltm_cnt, "idle": tr.idle})

    p_prog3 = load_program(os.path.join(ROOT, "programs", "prog3_self_heal_chain.json"))
    tr_p3 = rt7.run(p_prog3, noise_amp=0.0, noise_hz=0.0, seed=11)
    ltm_p3 = tr_p3.times.get(rt7.isa.node("P99.LTM"), [])
    ok_p3 = len(ltm_p3) >= 10
    if ok_p3:
        s3b_pass += 1
    s3b_runs.append({"case": "PHYS7_PROG3_Clean", "ok": ok_p3, "p99_ltm_cnt": len(ltm_p3)})

    with open(out_json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({
            "s3a_pass": s3a_pass, "s3a_runs": s3a_runs,
            "s3b_pass": s3b_pass, "s3b_runs": s3b_runs,
            "audit_traces": worker_traces,
        }, fh, ensure_ascii=False)
    return 0


def main() -> int:
    open_log()
    t_all = time.time()
    hr("=")
    log("P116 (8g / v0.115.0) 全栈验收：fly-cli 工具链 + 异构选择性 LTM 检索 + 7 模块全硬件自愈巩固闭环")
    hr("=")

    # 0. 编译选择性 LTM 程序并加载只读基线
    prog_sel = compile_file(SEL_DSL_PATH, SEL_JSON_PATH)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)
    base_init = rt.verify_baseline_integrity()
    log(f"[Baseline h2] ok={base_init['ok']} n={base_init['n_neurons']} nnz={base_init['nnz']} md5={base_init['md5_current']} (load {rt.load_dt:.2f}s)")

    audit_traces: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "version": "v0.115.0",
        "node": "8g/P116",
        "baseline": base_init,
        "suites": {},
    }

    # ────────────────────────────────────────────────────────── Suite 1: fly-cli + 全量 15 份静态/往返验收
    hr()
    log("Suite 1: fly-cli 工具链验收 & 全量 15 份声明式程序静态/往返校验")
    cli_checks = []
    tmp_dsl = os.path.join(ROOT, "results", "_p116_tmp_decompile.flydsl")
    tmp_html = os.path.join(ROOT, "results", "_p116_tmp_cli_audit.html")
    cli_cmds = [
        ("cli_info",      ["info"]),
        ("cli_compile",   ["compile", "programs/selective_ltm_agent.flydsl", "-o", "programs/selective_ltm_agent.json"]),
        ("cli_decompile", ["decompile", "programs/closed_loop_diag_agent.json", "-o", tmp_dsl]),
        ("cli_validate",  ["validate", "programs"]),
        ("cli_run",       ["run", "programs/and_gate_pos.json", "--noise", "0.0", "--seed", "11"]),
        ("cli_audit",     ["audit", "--out", tmp_html]),
    ]
    cli_pass = 0
    for cname, cargs in cli_cmds:
        r = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "src.tools.fly_cli", *cargs],
            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        ok = (r.returncode == 0)
        if cname == "cli_decompile":
            ok = ok and os.path.isfile(tmp_dsl) and os.path.getsize(tmp_dsl) > 200
        elif cname == "cli_audit":
            ok = ok and os.path.isfile(tmp_html) and os.path.getsize(tmp_html) > 10000
        if ok:
            cli_pass += 1
        cli_checks.append({"cmd": cname, "ok": ok, "rc": r.returncode})
        log(f"  [{'PASS' if ok else 'FAIL'}] {cname:16s} rc={r.returncode}")

    for tmpf in (tmp_dsl, tmp_html):
        if os.path.exists(tmpf):
            os.remove(tmpf)

    json_files = sorted(glob.glob(os.path.join(ROOT, "programs", "*.json")))
    st_pass = 0
    tot_j = tot_d = 0
    for fp in json_files:
        p = load_program(fp)
        vrep = rt.validate(p, strict=False)
        ok_rt, _, jl, dl = verify_roundtrip(p)
        tot_j += jl
        tot_d += dl
        if vrep.ok and ok_rt:
            st_pass += 1
    avg_comp = round(100.0 * (1.0 - tot_d / max(1, tot_j)), 1)
    log(f"Suite 1 汇总: fly-cli {cli_pass}/{len(cli_cmds)} PASS | 静态/往返 {st_pass}/{len(json_files)} PASS (总行数 {tot_j}L -> {tot_d}L, 平均压缩 {avg_comp}%)")
    report["suites"]["suite1_cli_and_static"] = {
        "passed": cli_pass + st_pass,
        "total": len(cli_cmds) + len(json_files),
        "cli_passed": cli_pass, "cli_total": len(cli_cmds), "cli_checks": cli_checks,
        "static_passed": st_pass, "static_total": len(json_files),
        "total_json_lines": tot_j, "total_dsl_lines": tot_d, "avg_compression_pct": avg_comp,
    }

    # ────────────────────────────────────────────────────────── Suite 2: 异构多工单选择性 LTM 检索（14 runs）
    hr()
    log("Suite 2: 异构多工单选择性长期记忆检索（P99.LTM + P94.SX/P96.SP/P96.SA 独立持久分通道标签，14 runs）")
    s2_runs = []
    s2_pass = 0
    sel_scenarios = [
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
    for sname, orders, stub_rep, norm_rep, exp_tag, off_tags in sel_scenarios:
        for nlabel, amp, hz, seed in noise_matrix():
            env = SubSystemPlantEnv(orders)
            br = PlantEnvBridge(env)
            tr = rt.run(prog_sel, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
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
            if ok:
                s2_pass += 1
            s2_runs.append({
                "case": sname, "noise": nlabel, "ok": ok,
                "dur1": d1, "dur2_norm": d2, "dur3_revisit": d3,
                "acts1": a1, "acts2": a2, "acts3": a3,
                "ltm_cnt": ltm_cnt, "tag_cnt": tag_cnt, "off_tag_cnt": off_cnt,
                "idle": tr.idle, "dt": round(tr.dt, 3),
            })
            if nlabel == "Clean":
                audit_traces.append(trace_to_audit_dict(
                    tr,
                    label=f"Suite 2 · {sname} (Clean)",
                    notes=f"d1={d1} | norm={d2}({a2}) | revisit={d3}({a3}) | {exp_tag}={tag_cnt}, off={off_cnt}",
                ))
            log(f"  [{'PASS' if ok else 'FAIL'}] {sname:14s} {nlabel:10s} d1={d1} norm={d2}({a2}) rev={d3}({a3}) {exp_tag}={tag_cnt} off={off_cnt} idle={tr.idle}")
    report["suites"]["suite2_selective_ltm"] = {"passed": s2_pass, "total": len(s2_runs), "runs": s2_runs}

    # ────────────────────────────────────────────────────────── Suite 3: 7 模块全硬件闭环（独立子进程加载）
    hr()
    log("Suite 3: 7 模块全硬件自愈+巩固闭环（data/fly-data-diagloop-p95-p99/，+4 物理桥边，删除 2 条软路由规则）")
    topo_info = build_phys7_topology(DEFAULT_BASELINE_DIR, P95_P99_TOPO_DIR, rt)
    log(f"  [Build Phys7 Topo] nnz: {topo_info['nnz_before']} -> {topo_info['nnz_after']} (delta=+{topo_info['delta_nnz']}) md5={topo_info['md5']}")
    for ed in topo_info["added_edges"]:
        log(f"    + edge {ed['pre']} -> {ed['post']} (w={ed['new_w']})")

    tmp_s3_path = os.path.join(ROOT, "results", "_p116_suite3_tmp.json")
    child_env = dict(os.environ)
    child_env["FLY_DATA"] = P95_P99_TOPO_DIR
    subprocess.run(
        [
            sys.executable, "-X", "utf8", "-m", "src.build.p116_phys7_selective_cli",
            "--suite3-worker", tmp_s3_path, topo_info["md5"], str(topo_info["nnz_after"]),
        ],
        cwd=ROOT, env=child_env, check=True,
    )
    with open(tmp_s3_path, "r", encoding="utf-8") as fh:
        s3_payload = json.load(fh)
    try:
        os.remove(tmp_s3_path)
    except OSError:
        pass

    s3a_pass = int(s3_payload["s3a_pass"])
    s3a_runs = list(s3_payload["s3a_runs"])
    s3b_pass = int(s3_payload["s3b_pass"])
    s3b_runs = list(s3_payload["s3b_runs"])
    audit_traces.extend(s3_payload.get("audit_traces", []))

    for cname in ("PHYS7_STUB_A", "PHYS7_STUB_B"):
        c_runs = [r for r in s3a_runs if r["case"] == cname]
        c_pass = sum(1 for r in c_runs if r["ok"])
        c_cl = [r for r in c_runs if r["noise"] == "Clean"][0]
        log(
            f"  {cname:14s}: {c_pass}/{len(c_runs)} PASS "
            f"(Clean P95.W@{c_cl['p95w_first']}->STM@{c_cl['stm_first']}/P91.Z@{c_cl['p91z_first']}->P1@{c_cl['p1_first']}->LTM@{c_cl['ltm_first']}, "
            f"dur {c_cl['dur1']}->{c_cl['dur2']} (-{c_cl['speedup_pct']}%))"
        )
    report["suites"]["suite3a_phys7_hw_escalate_ltm"] = {
        "passed": s3a_pass, "total": len(s3a_runs), "topo": topo_info, "runs": s3a_runs,
    }
    for r in s3b_runs:
        if "p99_ltm_cnt" in r:
            log(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['case']:22s} P99.LTM_cnt={r['p99_ltm_cnt']}")
        else:
            log(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['case']:22s} t_sol={r['t_solved']} acts={r['actions']} LTM={r['ltm_cnt']} idle={r['idle']}")
    report["suites"]["suite3b_phys7_regression"] = {"passed": s3b_pass, "total": len(s3b_runs), "runs": s3b_runs}

    # ────────────────────────────────────────────────────────── 基线核验与离线审计页生成
    base_final = rt.verify_baseline_integrity()
    report["baseline"] = base_final
    sim_pass = s2_pass + s3a_pass + s3b_pass
    sim_tot = len(s2_runs) + len(s3a_runs) + len(s3b_runs)
    total_dt = round(time.time() - t_all, 2)
    report["summary"] = {
        "cli_passed": cli_pass,
        "cli_total": len(cli_cmds),
        "static_passed": st_pass,
        "static_total": len(json_files),
        "sim_passed": sim_pass,
        "sim_total": sim_tot,
        "all_pass": (cli_pass == len(cli_cmds)) and (st_pass == len(json_files)) and (sim_pass == sim_tot) and base_final["ok"],
        "elapsed_s": total_dt,
    }

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    all_reports = {
        "P112 (8c)": load_json_if_exists(os.path.join(ROOT, "results", "p112_audit_report.json")),
        "P113 (8d)": load_json_if_exists(os.path.join(ROOT, "results", "p113_concurrent_bench.json")),
        "P114 (8e)": load_json_if_exists(os.path.join(ROOT, "results", "p114_closed_loop_report.json")),
        "P115 (8f)": load_json_if_exists(os.path.join(ROOT, "results", "p115_fullstack_report.json")),
        "P116 (8g)": report,
    }
    render_audit_html(audit_traces, all_reports, AUDIT_HTML_PATH, title="fly-reasoning Trace Auditor (v0.115.0 / P116)")

    hr("=")
    log(
        f"总验收结果: CLI {cli_pass}/{len(cli_cmds)} + 静态/往返 {st_pass}/{len(json_files)} + 仿真 {sim_pass}/{sim_tot} | "
        f"原基线 h2 只读一致={base_final['ok']} (md5={base_final['md5_current']}) | 耗时 {total_dt}s"
    )
    log(f"报告落盘: {REPORT_PATH}")
    log(f"交互式审计页: {AUDIT_HTML_PATH} ({os.path.getsize(AUDIT_HTML_PATH)} bytes, {len(audit_traces)} traces)")
    hr("=")
    close_log()
    return 0 if report["summary"]["all_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--suite3-worker":
        raise SystemExit(run_suite3_worker(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    raise SystemExit(main())
