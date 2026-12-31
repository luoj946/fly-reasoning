"""P115（8f / v0.114.0）：全栈升级验收基准（DSL 编译器 + 双故障/LTM 巩固闭环 + 6 模块物理自愈拓扑 + 交互式审计器）。

三大套件
--------
1. Suite 1（方向 1，0 改边）：DSL↔JSON 双向编译无损往返 + 全量 14 份声明式程序静态校验。
2. Suite 2（方向 2，0 改边，冻结基线 data/fly-data-diagloop-h2/）：
   - 2a 并发双故障全组合（DUAL_AB / DUAL_AC / DUAL_BC，21 runs）
   - 2b 双故障 + 顽固故障复合（DUAL_AB_STUB_B，7 runs）
   - 2c 跨工单 P99.LTM 巩固与二访快路径（STUB_A_VISIT1 -> STUB_A_VISIT2，7 runs）
3. Suite 3（方向 3，独立物理拓扑 data/fly-data-diagloop-p95/，原基线 0 改边）：
   - 新增 2 条物理突触桥边 P95.W --(2.2)--> P91.SetA / P91.SetB（nnz = 25,583,461）
   - 删除软路由规则 CL_ESCALATE_HARD_RESET，验证无软路由介入下的物理级惊讶升级自愈（14 runs）
   - 验证常规健康/单故障/P112 prog3 零串扰回归（5 runs）
4. 离线交互式 HTML/SVG 轨迹审计器：自动汇聚 p112/p113/p114/p115 报告与代表性实测轨迹，输出
   results/p115_trace_audit.html。
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy import sparse

from src.runtime import (
    DEFAULT_BASELINE_DIR,
    EXPECTED_MD5,
    EXPECTED_NNZ,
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
LOG_PATH = os.path.join(ROOT, "results", "p115_stdout.txt")
REPORT_PATH = os.path.join(ROOT, "results", "p115_fullstack_report.json")
AUDIT_HTML_PATH = os.path.join(ROOT, "results", "p115_trace_audit.html")
DSL_PATH = os.path.join(ROOT, "programs", "dual_fault_ltm_agent.flydsl")
JSON_PATH = os.path.join(ROOT, "programs", "dual_fault_ltm_agent.json")
P95_TOPO_DIR = os.path.join(ROOT, "data", "fly-data-diagloop-p95")

W_BRIDGE_P95_P91 = 2.2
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


def with_steps(prog: WorkflowProgram, steps: int) -> WorkflowProgram:
    d = prog.to_dict()
    d["steps"] = int(steps)
    return WorkflowProgram.from_dict(d)


def build_p95_physical_topology(src_dir: str, dst_dir: str, rt_ref: BrainRuntime) -> Dict[str, Any]:
    """克隆冻结基线至独立目录，仅新增 2 条物理突触边：P95.W -> P91.SetA / P91.SetB (w=2.2)。"""
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        sp = os.path.join(src_dir, fn)
        dp = os.path.join(dst_dir, fn)
        if os.path.isfile(sp) and fn != "weights.npz":
            shutil.copy2(sp, dp)

    W = read_W(src_dir).tolil()
    w_node = rt_ref.isa.node("P95.W")
    sa_node = rt_ref.isa.node("P91.SA")
    sb_node = rt_ref.isa.node("P91.SB")

    # 从 W_SET (60.0) 反查 P91.SetA / P91.SetB
    W_csr = read_W(src_dir)
    def find_set_node(slot_nid: int) -> int:
        a, b = int(W_csr.indptr[slot_nid]), int(W_csr.indptr[slot_nid + 1])
        cands = [int(W_csr.indices[k]) for k in range(a, b) if abs(float(W_csr.data[k]) - 60.0) < 1e-6]
        assert len(cands) == 1, f"slot {slot_nid} expected 1 Set node, got {cands}"
        return cands[0]

    set_a = find_set_node(sa_node)
    set_b = find_set_node(sb_node)

    added_edges = []
    for post_name, post_id in (("P91.SetA", set_a), ("P91.SetB", set_b)):
        prev = float(W[post_id, w_node])
        W[post_id, w_node] = W_BRIDGE_P95_P91
        added_edges.append({
            "pre": f"P95.W({w_node})",
            "post": f"{post_name}({post_id})",
            "prev_w": prev,
            "new_w": W_BRIDGE_P95_P91,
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


def make_no_soft_escalate_program(base_prog: WorkflowProgram, steps: int = 240) -> WorkflowProgram:
    """移除 CL_ESCALATE_HARD_RESET 软路由规则，强制由物理桥边 P95.W -> P91 完成升级。"""
    d = base_prog.to_dict()
    d["name"] = "CLOSED_LOOP_PHYS6_P95_DIRECT"
    d["steps"] = int(steps)
    d["rules"] = [r for r in d["rules"] if r["name"] != "CL_ESCALATE_HARD_RESET"]
    return WorkflowProgram.from_dict(d)


def run_suite3_worker(out_json_path: str, expected_md5: str, expected_nnz: int) -> int:
    """独立子进程执行 Suite 3（规避 flybrain 首次 import 缓存 FLY_DATA 的机制）。"""
    os.environ["FLY_DATA"] = P95_TOPO_DIR
    rt_p95 = BrainRuntime(
        baseline_dir=P95_TOPO_DIR,
        expected_md5=expected_md5,
        expected_nnz=expected_nnz,
    )
    prog_base_agent = load_program(os.path.join(ROOT, "programs", "closed_loop_diag_agent.json"))
    prog_phys6 = make_no_soft_escalate_program(prog_base_agent, steps=240)
    rt_p95.validate(prog_phys6, strict=True)

    worker_traces: List[Dict[str, Any]] = []

    # 3a: 顽固故障无软路由物理升级（14 runs）
    s3a_runs = []
    s3a_pass = 0
    for cname, st, stub in [
        ("PHYS6_STUB_A", (("A", 0), ("B", 1), ("C", 1)), ("A",)),
        ("PHYS6_STUB_B", (("A", 1), ("B", 0), ("C", 1)), ("B",)),
    ]:
        for nlabel, amp, hz, seed in noise_matrix():
            env = SubSystemPlantEnv([WorkOrder(cname, st, stubborn=stub)])
            br = PlantEnvBridge(env)
            tr = rt_p95.run(prog_phys6, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
            sm = br.summary()
            od = sm["orders"][0]
            acts = [a["action"] for a in od["actions"]]
            p95w = tr.times.get(rt_p95.isa.node("P95.W"), [])
            p91z = tr.times.get(rt_p95.isa.node("P91.Z"), [])
            ok = (
                sm["all_solved"]
                and sm["invalid_commits"] == 0
                and "ACT_HARD_RESET" in acts
                and "ACT_COMMIT" in acts
                and len(p95w) >= 3
                and len(p91z) >= 2
                and ("CL_ESCALATE_HARD_RESET" not in tr.fire_counts)
                and (amp > 0 or tr.idle == 0)
            )
            if ok:
                s3a_pass += 1
            s3a_runs.append({
                "case": cname, "noise": nlabel, "ok": ok,
                "t_solved": od["t_solved"], "p95w_first": p95w[0] if p95w else None,
                "p91z_first": p91z[0] if p91z else None, "actions": acts, "idle": tr.idle, "dt": round(tr.dt, 3),
            })
            if cname == "PHYS6_STUB_A" and nlabel == "Clean":
                worker_traces.append(trace_to_audit_dict(
                    tr,
                    label="Suite 3a · PHYS6 P95->P91 Direct (Clean)",
                    notes=f"NO soft escalate rule! P95.W@{p95w[0] if p95w else None} -> P91.Z@{p91z[0] if p91z else None} -> t_sol={od['t_solved']}",
                ))

    # 3b: 新物理拓扑零串扰回归（5 runs）
    s3b_runs = []
    s3b_pass = 0
    for cname, st, amp, seed in [
        ("PHYS6_HEALTHY_Clean", (("A", 1), ("B", 1), ("C", 1)), 0.0, 11),
        ("PHYS6_HEALTHY_AMP004", (("A", 1), ("B", 1), ("C", 1)), 0.04, 11),
        ("PHYS6_FAULT_A_Clean", (("A", 0), ("B", 1), ("C", 1)), 0.0, 11),
        ("PHYS6_FAULT_A_AMP004", (("A", 0), ("B", 1), ("C", 1)), 0.04, 11),
    ]:
        env = SubSystemPlantEnv([WorkOrder(cname, st)])
        br = PlantEnvBridge(env)
        tr = rt_p95.run(prog_phys6, noise_amp=amp, noise_hz=(NOISE_HZ if amp > 0 else 0.0), seed=seed, env_bridge=br)
        sm = br.summary()
        od = sm["orders"][0]
        acts = [a["action"] for a in od["actions"]]
        ok = sm["all_solved"] and sm["invalid_commits"] == 0 and ("ACT_HARD_RESET" not in acts) and (amp > 0 or tr.idle == 0)
        if ok:
            s3b_pass += 1
        s3b_runs.append({"case": cname, "ok": ok, "t_solved": od["t_solved"], "actions": acts, "idle": tr.idle})

    p_prog3 = load_program(os.path.join(ROOT, "programs", "prog3_self_heal_chain.json"))
    tr_p3 = rt_p95.run(p_prog3, noise_amp=0.0, noise_hz=0.0, seed=11)
    ltm_p3 = tr_p3.times.get(rt_p95.isa.node("P99.LTM"), [])
    ok_p3 = len(ltm_p3) >= 10
    if ok_p3:
        s3b_pass += 1
    s3b_runs.append({"case": "PHYS6_PROG3_Clean", "ok": ok_p3, "p99_ltm_cnt": len(ltm_p3)})

    payload = {
        "s3a_pass": s3a_pass,
        "s3a_runs": s3a_runs,
        "s3b_pass": s3b_pass,
        "s3b_runs": s3b_runs,
        "audit_traces": worker_traces,
    }
    with open(out_json_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    return 0


def main() -> int:
    open_log()
    t_all = time.time()
    hr("=")
    log("P115 (8f / v0.114.0) 全栈升级验收：DSL 双向编译 + 双故障/LTM 巩固闭环 + 6 模块物理自愈拓扑 + 交互式审计器")
    hr("=")

    # 0. 编译 DSL -> JSON & 加载只读冻结基线
    prog_ltm = compile_file(DSL_PATH, JSON_PATH)
    rt = BrainRuntime(DEFAULT_BASELINE_DIR)
    base_init = rt.verify_baseline_integrity()
    log(f"[Baseline h2] ok={base_init['ok']} n={base_init['n_neurons']} nnz={base_init['nnz']} md5={base_init['md5_current']} (load {rt.load_dt:.2f}s)")

    audit_traces: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {
        "version": "v0.114.0",
        "node": "8f/P115",
        "baseline": base_init,
        "suites": {},
    }

    # ────────────────────────────────────────────────────────── Suite 1: DSL 双向编译与静态校验
    hr()
    log("Suite 1: 声明式程序 DSL↔JSON 无损往返 & 静态校验（全量 programs/*.json）")
    json_files = sorted(glob.glob(os.path.join(ROOT, "programs", "*.json")))
    s1_pass = 0
    s1_rows = []
    tot_j = tot_d = 0
    for fp in json_files:
        p = load_program(fp)
        vrep = rt.validate(p, strict=False)
        ok_rt, diff_msg, jl, dl = verify_roundtrip(p)
        ok = vrep.ok and ok_rt
        if ok:
            s1_pass += 1
        tot_j += jl
        tot_d += dl
        ratio = round(100.0 * (1.0 - dl / max(1, jl)), 1)
        s1_rows.append({
            "file": os.path.basename(fp),
            "ok": ok,
            "static_ok": vrep.ok,
            "roundtrip_ok": ok_rt,
            "json_lines": jl,
            "dsl_lines": dl,
            "compression_pct": ratio,
            "diff": diff_msg,
        })
        log(f"  [{'PASS' if ok else 'FAIL'}] {os.path.basename(fp):36s} static={vrep.ok} rt={ok_rt} JSON={jl:4d}L -> DSL={dl:3d}L (-{ratio:4.1f}%)")
    avg_comp = round(100.0 * (1.0 - tot_d / max(1, tot_j)), 1)
    log(f"Suite 1 汇总: {s1_pass}/{len(json_files)} PASS (总行数 {tot_j}L -> {tot_d}L, 平均压缩 {avg_comp}%)")
    report["suites"]["suite1_dsl_static"] = {
        "passed": s1_pass,
        "total": len(json_files),
        "total_json_lines": tot_j,
        "total_dsl_lines": tot_d,
        "avg_compression_pct": avg_comp,
        "files": s1_rows,
    }

    # ────────────────────────────────────────────────────────── Suite 2a: 并发双故障全组合
    hr()
    log("Suite 2a: 并发双故障规划（DUAL_AB / DUAL_AC / DUAL_BC × Clean / AMP004 / AMP006，21 runs）")
    p300 = with_steps(prog_ltm, 300)
    s2a_runs = []
    s2a_pass = 0
    dual_cases = [
        ("DUAL_AB", (("A", 0), ("B", 0), ("C", 1)), ("ACT_REPAIR_A", "ACT_REPAIR_B", "ACT_COMMIT")),
        ("DUAL_AC", (("A", 0), ("B", 1), ("C", 0)), ("ACT_REPAIR_A", "ACT_REPAIR_C", "ACT_COMMIT")),
        ("DUAL_BC", (("A", 1), ("B", 0), ("C", 0)), ("ACT_REPAIR_B", "ACT_REPAIR_C", "ACT_COMMIT")),
    ]
    for cname, st, exp_acts in dual_cases:
        for nlabel, amp, hz, seed in noise_matrix():
            env = SubSystemPlantEnv([WorkOrder(cname, st)])
            br = PlantEnvBridge(env)
            tr = rt.run(p300, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
            sm = br.summary()
            od = sm["orders"][0]
            acts = [a["action"] for a in od["actions"]]
            ok = (
                sm["all_solved"]
                and sm["invalid_commits"] == 0
                and all(ea in acts for ea in exp_acts)
                and (amp > 0 or tr.idle == 0)
            )
            if ok:
                s2a_pass += 1
            s2a_runs.append({
                "case": cname, "noise": nlabel, "ok": ok,
                "t_solved": od["t_solved"], "actions": acts, "idle": tr.idle, "dt": round(tr.dt, 3),
            })
            if cname == "DUAL_AB" and nlabel == "Clean":
                audit_traces.append(trace_to_audit_dict(tr, label="Suite 2a · DUAL_AB (Clean)", notes=f"t_sol={od['t_solved']}"))
        c_pass = sum(1 for r in s2a_runs if r["case"] == cname and r["ok"])
        log(f"  {cname:10s}: {c_pass}/7 PASS (Clean t_sol={s2a_runs[-7]['t_solved']}, acts={s2a_runs[-7]['actions']})")
    report["suites"]["suite2a_dual_faults"] = {"passed": s2a_pass, "total": len(s2a_runs), "runs": s2a_runs}

    # ────────────────────────────────────────────────────────── Suite 2b: 双故障 + 顽固故障复合
    hr()
    log("Suite 2b: 双故障 + 顽固故障复合升级（DUAL_AB_STUB_B × Clean / AMP004 / AMP006，7 runs）")
    s2b_runs = []
    s2b_pass = 0
    for nlabel, amp, hz, seed in noise_matrix():
        env = SubSystemPlantEnv([WorkOrder("DUAL_AB_STUB_B", (("A", 0), ("B", 0), ("C", 1)), stubborn=("B",))])
        br = PlantEnvBridge(env)
        tr = rt.run(p300, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
        sm = br.summary()
        od = sm["orders"][0]
        acts = [a["action"] for a in od["actions"]]
        ltm_cnt = len(tr.times.get(rt.isa.node("P99.LTM"), []))
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and "ACT_REPAIR_A" in acts
            and "ACT_REPAIR_B" in acts
            and "ACT_HARD_RESET" in acts
            and "ACT_COMMIT" in acts
            and ltm_cnt >= 3
            and (amp > 0 or tr.idle == 0)
        )
        if ok:
            s2b_pass += 1
        s2b_runs.append({
            "case": "DUAL_AB_STUB_B", "noise": nlabel, "ok": ok,
            "t_solved": od["t_solved"], "actions": acts, "ltm_spikes": ltm_cnt, "idle": tr.idle, "dt": round(tr.dt, 3),
        })
        if nlabel == "Clean":
            audit_traces.append(trace_to_audit_dict(tr, label="Suite 2b · DUAL_AB_STUB_B (Clean)", notes=f"t_sol={od['t_solved']}, LTM={ltm_cnt}"))
        log(f"  [{'PASS' if ok else 'FAIL'}] {nlabel:10s} t_sol={od['t_solved']} acts={acts} LTM={ltm_cnt} idle={tr.idle}")
    report["suites"]["suite2b_dual_stubborn"] = {"passed": s2b_pass, "total": len(s2b_runs), "runs": s2b_runs}

    # ────────────────────────────────────────────────────────── Suite 2c: 跨工单 P99.LTM 巩固与二访快路径
    hr()
    log("Suite 2c: 跨工单 P99.LTM 巩固与二访快路径（STUB_A_VISIT1 -> STUB_A_VISIT2，7 runs）")
    s2c_runs = []
    s2c_pass = 0
    for nlabel, amp, hz, seed in noise_matrix():
        env = SubSystemPlantEnv([
            WorkOrder("STUB_A_VISIT1", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
            WorkOrder("STUB_A_VISIT2", (("A", 0), ("B", 1), ("C", 1)), stubborn=("A",)),
        ])
        br = PlantEnvBridge(env)
        tr = rt.run(prog_ltm, noise_amp=amp, noise_hz=hz, seed=seed, env_bridge=br)
        sm = br.summary()
        od1, od2 = sm["orders"][0], sm["orders"][1]
        acts1 = [a["action"] for a in od1["actions"]]
        acts2 = [a["action"] for a in od2["actions"]]
        dur1 = (od1["t_solved"] - od1["t_start"]) if od1["t_solved"] is not None else None
        dur2 = (od2["t_solved"] - od2["t_start"]) if od2["t_solved"] is not None else None
        ltm_ts = tr.times.get(rt.isa.node("P99.LTM"), [])
        speedup = round(100.0 * (1.0 - dur2 / dur1), 1) if (dur1 and dur2) else None
        ok = (
            sm["all_solved"]
            and sm["invalid_commits"] == 0
            and ("ACT_REPAIR_A" in acts1 and "ACT_HARD_RESET" in acts1)
            and ("ACT_REPAIR_A" not in acts2 and "ACT_HARD_RESET" in acts2 and "ACT_COMMIT" in acts2)
            and len(ltm_ts) >= 50
            and (dur1 is not None and dur2 is not None and dur2 < dur1)
            and (amp > 0 or tr.idle == 0)
        )
        if ok:
            s2c_pass += 1
        s2c_runs.append({
            "noise": nlabel, "ok": ok,
            "dur1": dur1, "dur2": dur2, "speedup_pct": speedup,
            "acts1": acts1, "acts2": acts2,
            "ltm_first": ltm_ts[0] if ltm_ts else None, "ltm_cnt": len(ltm_ts),
            "idle": tr.idle, "dt": round(tr.dt, 3),
        })
        if nlabel in ("Clean", "AMP006_S11"):
            audit_traces.append(trace_to_audit_dict(
                tr,
                label=f"Suite 2c · LTM Revisit ({nlabel})",
                notes=f"dur1={dur1} -> dur2={dur2} (-{speedup}%), LTM@{ltm_ts[0] if ltm_ts else None}",
            ))
        log(f"  [{'PASS' if ok else 'FAIL'}] {nlabel:10s} dur1={dur1} -> dur2={dur2} (-{speedup}%) LTM@{ltm_ts[0] if ltm_ts else None} acts2={acts2} idle={tr.idle}")
    report["suites"]["suite2c_ltm_fastpath"] = {"passed": s2c_pass, "total": len(s2c_runs), "runs": s2c_runs}

    # ────────────────────────────────────────────────────────── Suite 3: 6 模块物理自愈闭环（独立子进程隔离加载）
    hr()
    log("Suite 3: 物理拓扑层 6 模块物理自愈闭环（data/fly-data-diagloop-p95/，新增 2 条 P95.W->P91 物理桥边）")
    topo_info = build_p95_physical_topology(DEFAULT_BASELINE_DIR, P95_TOPO_DIR, rt)
    log(f"  [Build P95 Topo] nnz: {topo_info['nnz_before']} -> {topo_info['nnz_after']} (delta=+{topo_info['delta_nnz']}) md5={topo_info['md5']}")
    for ed in topo_info["added_edges"]:
        log(f"    + edge {ed['pre']} -> {ed['post']} (w={ed['new_w']})")

    tmp_s3_path = os.path.join(ROOT, "results", "_p115_suite3_tmp.json")
    child_env = dict(os.environ)
    child_env["FLY_DATA"] = P95_TOPO_DIR
    subprocess.run(
        [
            sys.executable, "-X", "utf8", "-m", "src.build.p115_fullstack_bench",
            "--suite3-worker", tmp_s3_path, topo_info["md5"], str(topo_info["nnz_after"]),
        ],
        cwd=ROOT,
        env=child_env,
        check=True,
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

    for cname in ("PHYS6_STUB_A", "PHYS6_STUB_B"):
        c_runs = [r for r in s3a_runs if r["case"] == cname]
        c_pass = sum(1 for r in c_runs if r["ok"])
        c_cl = [r for r in c_runs if r["noise"] == "Clean"][0]
        log(f"  {cname:14s}: {c_pass}/{len(c_runs)} PASS (Clean P95.W@{c_cl['p95w_first']} -> P91.Z@{c_cl['p91z_first']} -> t_sol={c_cl['t_solved']})")
    report["suites"]["suite3a_phys6_direct_escalate"] = {
        "passed": s3a_pass, "total": len(s3a_runs), "topo": topo_info, "runs": s3a_runs,
    }

    for r in s3b_runs:
        if "p99_ltm_cnt" in r:
            log(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['case']:22s} P99.LTM_cnt={r['p99_ltm_cnt']}")
        else:
            log(f"  [{'PASS' if r['ok'] else 'FAIL'}] {r['case']:22s} t_sol={r['t_solved']} acts={r['actions']} idle={r['idle']}")
    report["suites"]["suite3b_phys6_regression"] = {"passed": s3b_pass, "total": len(s3b_runs), "runs": s3b_runs}

    # ────────────────────────────────────────────────────────── 原基线完整性复核 + 交互式 HTML 审计器生成
    base_final = rt.verify_baseline_integrity()
    report["baseline"] = base_final
    sim_pass = s2a_pass + s2b_pass + s2c_pass + s3a_pass + s3b_pass
    sim_tot = len(s2a_runs) + len(s2b_runs) + len(s2c_runs) + len(s3a_runs) + len(s3b_runs)
    total_dt = round(time.time() - t_all, 2)
    report["summary"] = {
        "static_passed": s1_pass,
        "static_total": len(json_files),
        "sim_passed": sim_pass,
        "sim_total": sim_tot,
        "all_pass": (s1_pass == len(json_files)) and (sim_pass == sim_tot) and base_final["ok"],
        "elapsed_s": total_dt,
    }

    with open(REPORT_PATH, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    # 汇总 p112/p113/p114/p115 报告渲染离线 HTML 审计器
    all_reports = {
        "P112 (8c)": load_json_if_exists(os.path.join(ROOT, "results", "p112_audit_report.json")),
        "P113 (8d)": load_json_if_exists(os.path.join(ROOT, "results", "p113_concurrent_bench.json")),
        "P114 (8e)": load_json_if_exists(os.path.join(ROOT, "results", "p114_closed_loop_report.json")),
        "P115 (8f)": report,
    }
    render_audit_html(audit_traces, all_reports, AUDIT_HTML_PATH)

    hr("=")
    log(f"总验收结果: 静态/往返 {s1_pass}/{len(json_files)} + 仿真 {sim_pass}/{sim_tot} | 原基线 h2 只读一致={base_final['ok']} (md5={base_final['md5_current']}) | 耗时 {total_dt}s")
    log(f"报告落盘: {REPORT_PATH}")
    log(f"交互式审计页: {AUDIT_HTML_PATH} ({os.path.getsize(AUDIT_HTML_PATH)} bytes, {len(audit_traces)} traces)")
    hr("=")
    close_log()
    return 0 if report["summary"]["all_pass"] else 1


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--suite3-worker":
        raise SystemExit(run_suite3_worker(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    raise SystemExit(main())
