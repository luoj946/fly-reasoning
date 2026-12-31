"""fly-reasoning 一体化命令行工具链（8g / P116 / v0.115.0，0 改边）。

用法示例
--------
  python -X utf8 -m src.tools.fly_cli info
  python -X utf8 -m src.tools.fly_cli compile programs/selective_ltm_agent.flydsl -o programs/selective_ltm_agent.json
  python -X utf8 -m src.tools.fly_cli decompile programs/closed_loop_diag_agent.json
  python -X utf8 -m src.tools.fly_cli validate programs/
  python -X utf8 -m src.tools.fly_cli run programs/prog3_self_heal_chain.json --noise 0.0 --seed 11
  python -X utf8 -m src.tools.fly_cli audit --out results/fly_cli_audit.html
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import List, Optional

from src.runtime import (
    DEFAULT_BASELINE_DIR,
    NOISE_HZ,
    BrainRuntime,
    WorkflowProgram,
    compile_file,
    decompile_file,
    load_program,
    verify_roundtrip,
)
from src.tools.trace_auditor import load_json_if_exists, render_audit_html, trace_to_audit_dict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _ensure_utf8_stdio() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _load_any_program(path: str) -> WorkflowProgram:
    if path.endswith(".flydsl"):
        return compile_file(path)
    return load_program(path)


def cmd_info(args: argparse.Namespace) -> int:
    rt = BrainRuntime(args.baseline)
    info = rt.verify_baseline_integrity()
    progs = sorted(glob.glob(os.path.join(ROOT, "programs", "*.json")))
    dsls = sorted(glob.glob(os.path.join(ROOT, "programs", "*.flydsl")))
    out = {
        "baseline": info,
        "isa_ports": len(rt.isa.symbols()),
        "isa_modules": rt.isa.port_summary(),
        "json_programs": len(progs),
        "dsl_programs": len(dsls),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if info["ok"] else 1


def cmd_compile(args: argparse.Namespace) -> int:
    prog = compile_file(args.input, args.output)
    ok_rt, msg, jl, dl = verify_roundtrip(prog)
    print(f"[compile] {args.input} -> {args.output or '(stdout)'} | program={prog.name} JSON={jl}L DSL={dl}L roundtrip={ok_rt} {msg}")
    if not args.output:
        print(prog.to_json(indent=2))
    return 0 if ok_rt else 1


def cmd_decompile(args: argparse.Namespace) -> int:
    src = decompile_file(args.input, args.output)
    if args.output:
        print(f"[decompile] {args.input} -> {args.output} ({len(src.splitlines())} lines)")
    else:
        print(src, end="")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    rt = BrainRuntime(args.baseline)
    target = args.target
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.json")))
    else:
        files = [target]
    if not files:
        print(f"[validate] 未找到可校验文件: {target}", file=sys.stderr)
        return 1

    passed = 0
    for fp in files:
        p = _load_any_program(fp)
        rep = rt.validate(p, strict=False)
        ok_rt, diff_msg, jl, dl = verify_roundtrip(p)
        ok = rep.ok and ok_rt
        if ok:
            passed += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {os.path.basename(fp):36s} static={rep.ok} rt={ok_rt} JSON={jl:4d}L DSL={dl:3d}L {diff_msg}")
    print(f"[validate] {passed}/{len(files)} PASS")
    return 0 if passed == len(files) else 1


def cmd_run(args: argparse.Namespace) -> int:
    rt = BrainRuntime(args.baseline)
    prog = _load_any_program(args.program)
    hz = NOISE_HZ if args.noise > 0.0 else 0.0
    tr = rt.run(prog, noise_amp=args.noise, noise_hz=hz, seed=args.seed)
    summary = {
        "program": tr.program_name,
        "steps": tr.steps,
        "noise_amp": tr.noise_amp,
        "seed": tr.seed,
        "dt": round(tr.dt, 3),
        "total_spikes": tr.total,
        "idle": tr.idle,
        "rule_fires": tr.fire_counts,
        "watchdog_retries": len(tr.retry_log),
        "blocked_mutex": len(tr.blocked_mutex),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.trace_out:
        d = trace_to_audit_dict(tr)
        os.makedirs(os.path.dirname(os.path.abspath(args.trace_out)), exist_ok=True)
        with open(args.trace_out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=2)
        print(f"[run] 轨迹已导出: {args.trace_out}")
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    res_dir = os.path.join(ROOT, "results")
    candidates = [
        ("P112 (8c)", os.path.join(res_dir, "p112_audit_report.json")),
        ("P113 (8d)", os.path.join(res_dir, "p113_concurrent_bench.json")),
        ("P114 (8e)", os.path.join(res_dir, "p114_closed_loop_report.json")),
        ("P115 (8f)", os.path.join(res_dir, "p115_fullstack_report.json")),
        ("P116 (8g)", os.path.join(res_dir, "p116_report.json")),
    ]
    reports = {name: data for name, path in candidates if (data := load_json_if_exists(path)) is not None}
    traces = []
    for tp in (args.trace or []):
        if os.path.isfile(tp):
            with open(tp, "r", encoding="utf-8") as fh:
                traces.append(json.load(fh))
    if not traces:
        # 自动运行一条轻量样例轨迹供渲染
        rt = BrainRuntime(args.baseline)
        prog = load_program(os.path.join(ROOT, "programs", "prog3_self_heal_chain.json"))
        tr = rt.run(prog, noise_amp=0.0, noise_hz=0.0, seed=11)
        traces.append(trace_to_audit_dict(tr, label="Sample · prog3_self_heal_chain (Clean)"))
    out_path = render_audit_html(traces, reports, args.out, title=args.title)
    print(f"[audit] 已生成离线审计页: {out_path} ({os.path.getsize(out_path)} bytes, reports={len(reports)}, traces={len(traces)})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fly-cli", description="fly-reasoning 统一命令行工具链")
    p.add_argument("--baseline", default=DEFAULT_BASELINE_DIR, help="只读基线权重目录（默认 data/fly-data-diagloop-h2）")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_info = sub.add_parser("info", help="查看基线完整性、ISA 端口与程序清单")
    sp_info.set_defaults(func=cmd_info)

    sp_comp = sub.add_parser("compile", help="将 .flydsl 编译为 JSON 并校验无损往返")
    sp_comp.add_argument("input", help=".flydsl 源码路径")
    sp_comp.add_argument("-o", "--output", default=None, help="输出 JSON 路径")
    sp_comp.set_defaults(func=cmd_compile)

    sp_dec = sub.add_parser("decompile", help="将 JSON 反编译为 .flydsl")
    sp_dec.add_argument("input", help="JSON 程序路径")
    sp_dec.add_argument("-o", "--output", default=None, help="输出 .flydsl 路径")
    sp_dec.set_defaults(func=cmd_decompile)

    sp_val = sub.add_parser("validate", help="静态校验单个程序或整个目录（含 DSL 往返检查）")
    sp_val.add_argument("target", nargs="?", default=os.path.join(ROOT, "programs"), help="文件或目录路径")
    sp_val.set_defaults(func=cmd_validate)

    sp_run = sub.add_parser("run", help="运行单个声明式程序（支持 .json 或 .flydsl）")
    sp_run.add_argument("program", help="程序路径")
    sp_run.add_argument("--noise", type=float, default=0.0, help="背景噪声强度（如 0.0 / 0.04 / 0.06）")
    sp_run.add_argument("--seed", type=int, default=11, help="随机种子")
    sp_run.add_argument("--trace-out", default=None, help="可选导出轨迹 JSON 路径")
    sp_run.set_defaults(func=cmd_run)

    sp_aud = sub.add_parser("audit", help="汇聚历史报告与轨迹并渲染离线 HTML/SVG 审计页")
    sp_aud.add_argument("--out", default=os.path.join(ROOT, "results", "fly_cli_audit.html"), help="输出 HTML 路径")
    sp_aud.add_argument("--title", default="fly-reasoning Unified Trace Auditor (v0.115.0)", help="页面标题")
    sp_aud.add_argument("--trace", action="append", default=[], help="附加轨迹 JSON 路径（可多次指定）")
    sp_aud.set_defaults(func=cmd_audit)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
