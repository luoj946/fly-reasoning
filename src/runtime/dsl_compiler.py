"""声明式神经工作流 DSL 双向编译器（8f / P115 / v0.114.0，0 改边）。

支持紧凑 `.flydsl` 文本与 `WorkflowProgram` / JSON 之间 100% 无损往返：
    compile_dsl(text) -> WorkflowProgram
    decompile_program(program) -> str
    compile_file(dsl_path, json_path=None) -> WorkflowProgram
    decompile_file(json_path, dsl_path=None) -> str

语法示例
--------
program DEMO v1.0 steps=240 {
  description "示例工作流"
  idle P94, P96
  watch P92.F1, P92.Fall
  meta {"author": "p115"}

  stim write @t=10 V1 -> P92.Sel1_S, P92.Sel2_S
  stim pulse @t=20 -> P95.X

  rule R1 prio=100 mutex=ACT(20) max=2 cd=35 min_t=15 {
    when P92.F1 >= 2/35 & P91.Z >= 1/20
    forbid P90.S0 >= 1/14
    after R0
    do write V1 -> P90.Sel0_S +1
    do pulse -> P95.X +2
  }

  watchdog WD1 on R1 timeout=30 expect P90.S0 >= 1/45 mode=event max=1 cd=45 {
    forbid P92.Fall >= 1/30
    do write V1 -> P90.Sel0_S +1
  }
}
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.runtime.primitive_router import (
    Action,
    CompoundRule,
    Cond,
    StimulusOp,
    WatchdogRule,
    WorkflowProgram,
    load_program,
    save_program,
)


class DSLCompileError(ValueError):
    """DSL 编译错误，包含精确行号与上下文。"""

    def __init__(self, line: int, message: str):
        self.line = line
        super().__init__(f"DSL syntax error at line {line}: {message}")


# ────────────────────────────────────────────────────────── 格式化（反编译：Program -> DSL）
def _fmt_cond(c: Cond) -> str:
    base = f"{c.sym} >= {int(c.min_spikes)}/{int(c.window)}"
    opts: List[str] = []
    if c.hyst_off is not None:
        opts.append(f"off={int(c.hyst_off)}")
    if int(c.refrac_cd) > 0:
        opts.append(f"cd={int(c.refrac_cd)}")
    if opts:
        return f"{base}[{','.join(opts)}]"
    return base


def _fmt_action(a: Action) -> str:
    targets = ", ".join(a.targets)
    if a.kind == "write":
        return f"do write {a.val_key} -> {targets} +{int(a.delay)}"
    return f"do pulse -> {targets} +{int(a.delay)}"


def _fmt_stim(s: StimulusOp) -> str:
    targets = ", ".join(s.targets)
    if s.kind == "write":
        return f"stim write @t={int(s.t0)} {s.val_key} -> {targets}"
    return f"stim pulse @t={int(s.t0)} -> {targets}"


def decompile_program(program: WorkflowProgram) -> str:
    """将 WorkflowProgram 反编译为规范化、紧凑可读的 `.flydsl` 源码。"""
    lines: List[str] = []
    ver = program.version or "1.0"
    lines.append(f"program {program.name} v{ver} steps={int(program.steps)} {{")

    if program.description:
        lines.append(f"  description {json.dumps(program.description, ensure_ascii=False)}")
    if program.idle_modules:
        lines.append(f"  idle {', '.join(program.idle_modules)}")
    if program.watch_symbols:
        lines.append(f"  watch {', '.join(program.watch_symbols)}")
    if program.metadata:
        lines.append(f"  meta {json.dumps(program.metadata, ensure_ascii=False, sort_keys=True)}")

    if program.stimuli:
        lines.append("")
        for st in program.stimuli:
            lines.append(f"  {_fmt_stim(st)}")

    for r in program.rules:
        lines.append("")
        attrs: List[str] = [f"prio={int(r.priority)}"]
        if r.mutex_group is not None:
            attrs.append(f"mutex={r.mutex_group}({int(r.mutex_cooldown)})")
        elif int(r.mutex_cooldown) != 30:
            attrs.append(f"mutex_cd={int(r.mutex_cooldown)}")
        attrs.append(f"max={int(r.max_fires)}")
        attrs.append(f"cd={int(r.cooldown)}")
        if int(r.min_t) != 0:
            attrs.append(f"min_t={int(r.min_t)}")
        lines.append(f"  rule {r.name} {' '.join(attrs)} {{")
        if r.all_of:
            lines.append(f"    when {' & '.join(_fmt_cond(c) for c in r.all_of)}")
        if r.forbid_any:
            lines.append(f"    forbid {' | '.join(_fmt_cond(c) for c in r.forbid_any)}")
        if r.after_rules:
            lines.append(f"    after {', '.join(r.after_rules)}")
        for a in r.actions:
            lines.append(f"    {_fmt_action(a)}")
        lines.append("  }")

    for w in program.watchdogs:
        lines.append("")
        w_hdr = (
            f"  watchdog {w.name} on {w.watch_rule} timeout={int(w.timeout)} "
            f"expect {w.expect_sym} >= {int(w.expect_min_spikes)}/{int(w.expect_window)} "
            f"mode={w.mode} max={int(w.max_retries)} cd={int(w.cooldown)} {{"
        )
        lines.append(w_hdr)
        if w.forbid_any:
            lines.append(f"    forbid {' | '.join(_fmt_cond(c) for c in w.forbid_any)}")
        for a in w.actions:
            lines.append(f"    {_fmt_action(a)}")
        lines.append("  }")

    lines.append("}")
    return "\n".join(lines) + "\n"


# ────────────────────────────────────────────────────────── 解析（编译：DSL -> Program）
_RE_PROG_HDR = re.compile(
    r"^program\s+([A-Za-z0-9_.-]+)\s+v([A-Za-z0-9_.-]+)\s+steps=(\d+)\s*\{$"
)
_RE_COND = re.compile(r"^([A-Za-z0-9_.-]+)\s*>=\s*(\d+)\s*/\s*(\d+)(?:\s*\[([^\]]+)\])?$")
_RE_STIM_WRITE = re.compile(
    r"^stim\s+write\s+@t=(-?\d+)\s+(V\d+)\s*->\s*(.+)$"
)
_RE_STIM_PULSE = re.compile(
    r"^stim\s+pulse\s+@t=(-?\d+)\s*->\s*(.+)$"
)
_RE_DO_WRITE = re.compile(
    r"^do\s+write\s+(V\d+)\s*->\s*(.+?)\s*\+(\d+)$"
)
_RE_DO_PULSE = re.compile(
    r"^do\s+pulse\s*->\s*(.+?)\s*\+(\d+)$"
)
_RE_RULE_HDR = re.compile(r"^rule\s+([A-Za-z0-9_.-]+)(.*?)\{$")
_RE_WD_HDR = re.compile(
    r"^watchdog\s+([A-Za-z0-9_.-]+)\s+on\s+([A-Za-z0-9_.-]+)\s+timeout=(\d+)\s+"
    r"expect\s+([A-Za-z0-9_.-]+)\s*>=\s*(\d+)\s*/\s*(\d+)(.*?)\{$"
)
_RE_MUTEX = re.compile(r"^([A-Za-z0-9_.-]+)\((\d+)\)$")


def _strip_comment(raw: str) -> str:
    """移除不在双引号内的 `#` 或 `//` 注释。"""
    in_str = False
    esc = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "#":
                return raw[:i]
            elif ch == "/" and i + 1 < n and raw[i + 1] == "/":
                return raw[:i]
        i += 1
    return raw


def _parse_targets(s: str, line_no: int) -> Tuple[str, ...]:
    items = [x.strip() for x in s.split(",") if x.strip()]
    if not items:
        raise DSLCompileError(line_no, "目标符号列表不能为空")
    return tuple(items)


def _parse_conds(expr: str, sep: str, line_no: int) -> List[Cond]:
    parts = [p.strip() for p in expr.split(sep) if p.strip()]
    if not parts:
        raise DSLCompileError(line_no, "条件表达式不能为空")
    out: List[Cond] = []
    for p in parts:
        m = _RE_COND.match(p)
        if not m:
            raise DSLCompileError(line_no, f"无效条件语法: '{p}'（应为 SYM >= min/window 或带 [off=...,cd=...]）")
        hyst_off: Optional[int] = None
        refrac_cd = 0
        if m.group(4):
            for kv in m.group(4).split(","):
                kv = kv.strip()
                if not kv:
                    continue
                if "=" not in kv:
                    raise DSLCompileError(line_no, f"无效迟滞参数: '{kv}'")
                k, v = kv.split("=", 1)
                k, v = k.strip(), v.strip()
                if k == "off":
                    hyst_off = int(v)
                elif k == "cd":
                    refrac_cd = int(v)
                else:
                    raise DSLCompileError(line_no, f"未知条件迟滞属性: '{k}'")
        out.append(
            Cond(
                sym=m.group(1),
                min_spikes=int(m.group(2)),
                window=int(m.group(3)),
                hyst_off=hyst_off,
                refrac_cd=refrac_cd,
            )
        )
    return out


def _parse_action(line: str, line_no: int) -> Action:
    mw = _RE_DO_WRITE.match(line)
    if mw:
        return Action(
            kind="write",
            val_key=mw.group(1),
            targets=_parse_targets(mw.group(2), line_no),
            delay=int(mw.group(3)),
        )
    mp = _RE_DO_PULSE.match(line)
    if mp:
        return Action(
            kind="pulse",
            targets=_parse_targets(mp.group(1), line_no),
            delay=int(mp.group(2)),
        )
    raise DSLCompileError(line_no, f"无效动作语法: '{line}'")


def _parse_kv_tokens(text: str, line_no: int) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for tok in text.strip().split():
        if "=" not in tok:
            raise DSLCompileError(line_no, f"无效属性项: '{tok}'（应为 key=value）")
        k, v = tok.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def compile_dsl(text: str) -> WorkflowProgram:
    """将 `.flydsl` 源码编译为 `WorkflowProgram`。"""
    indexed_lines: List[Tuple[int, str]] = []
    for idx, raw in enumerate(text.splitlines(), start=1):
        cleaned = _strip_comment(raw).strip()
        if cleaned:
            indexed_lines.append((idx, cleaned))

    if not indexed_lines:
        raise DSLCompileError(1, "DSL 源码为空")

    pos = 0
    total_lines = len(indexed_lines)

    line_no, hdr = indexed_lines[pos]
    m_hdr = _RE_PROG_HDR.match(hdr)
    if not m_hdr:
        raise DSLCompileError(line_no, f"无效 program 头: '{hdr}'")
    prog_name = m_hdr.group(1)
    prog_ver = m_hdr.group(2)
    prog_steps = int(m_hdr.group(3))
    pos += 1

    description = ""
    idle_modules: List[str] = []
    watch_symbols: List[str] = []
    metadata: Dict[str, Any] = {}
    stimuli: List[StimulusOp] = []
    rules: List[CompoundRule] = []
    watchdogs: List[WatchdogRule] = []

    closed = False
    while pos < total_lines:
        line_no, line = indexed_lines[pos]
        if line == "}":
            closed = True
            pos += 1
            break

        if line.startswith("description "):
            raw_val = line[len("description "):].strip()
            try:
                val = json.loads(raw_val)
            except json.JSONDecodeError as exc:
                raise DSLCompileError(line_no, f"description 必须是合法 JSON 字符串: {exc}")
            if not isinstance(val, str):
                raise DSLCompileError(line_no, "description 必须是字符串")
            description = val
            pos += 1
            continue

        if line.startswith("idle "):
            idle_modules.extend(x.strip() for x in line[len("idle "):].split(",") if x.strip())
            pos += 1
            continue

        if line.startswith("watch "):
            watch_symbols.extend(x.strip() for x in line[len("watch "):].split(",") if x.strip())
            pos += 1
            continue

        if line.startswith("meta "):
            raw_meta = line[len("meta "):].strip()
            try:
                val = json.loads(raw_meta)
            except json.JSONDecodeError as exc:
                raise DSLCompileError(line_no, f"meta 必须是合法 JSON 对象: {exc}")
            if not isinstance(val, dict):
                raise DSLCompileError(line_no, "meta 必须是 JSON 对象")
            metadata.update(val)
            pos += 1
            continue

        if line.startswith("stim "):
            mw = _RE_STIM_WRITE.match(line)
            if mw:
                stimuli.append(
                    StimulusOp(
                        kind="write",
                        t0=int(mw.group(1)),
                        val_key=mw.group(2),
                        targets=_parse_targets(mw.group(3), line_no),
                    )
                )
                pos += 1
                continue
            mp = _RE_STIM_PULSE.match(line)
            if mp:
                stimuli.append(
                    StimulusOp(
                        kind="pulse",
                        t0=int(mp.group(1)),
                        targets=_parse_targets(mp.group(2), line_no),
                    )
                )
                pos += 1
                continue
            raise DSLCompileError(line_no, f"无效 stim 语句: '{line}'")

        if line.startswith("rule "):
            mr = _RE_RULE_HDR.match(line)
            if not mr:
                raise DSLCompileError(line_no, f"无效 rule 头: '{line}'")
            r_name = mr.group(1)
            kv = _parse_kv_tokens(mr.group(2), line_no)
            priority = int(kv.pop("prio", "0"))
            max_fires = int(kv.pop("max", "1"))
            cooldown = int(kv.pop("cd", "25"))
            min_t = int(kv.pop("min_t", "0"))
            mutex_group: Optional[str] = None
            mutex_cooldown = int(kv.pop("mutex_cd", "30"))
            if "mutex" in kv:
                mm = _RE_MUTEX.match(kv.pop("mutex"))
                if not mm:
                    raise DSLCompileError(line_no, "mutex 格式应为 GROUP(cooldown)")
                mutex_group = mm.group(1)
                mutex_cooldown = int(mm.group(2))
            if kv:
                raise DSLCompileError(line_no, f"未知 rule 属性: {sorted(kv.keys())}")

            all_of: List[Cond] = []
            forbid_any: List[Cond] = []
            after_rules: List[str] = []
            actions: List[Action] = []
            pos += 1
            r_closed = False
            while pos < total_lines:
                bl_no, bl = indexed_lines[pos]
                if bl == "}":
                    r_closed = True
                    pos += 1
                    break
                if bl.startswith("when "):
                    all_of.extend(_parse_conds(bl[len("when "):], "&", bl_no))
                elif bl.startswith("forbid "):
                    forbid_any.extend(_parse_conds(bl[len("forbid "):], "|", bl_no))
                elif bl.startswith("after "):
                    after_rules.extend(x.strip() for x in bl[len("after "):].split(",") if x.strip())
                elif bl.startswith("do "):
                    actions.append(_parse_action(bl, bl_no))
                else:
                    raise DSLCompileError(bl_no, f"rule 块内无法识别的语句: '{bl}'")
                pos += 1
            if not r_closed:
                raise DSLCompileError(line_no, f"rule '{r_name}' 缺少闭合 '}}'")
            rules.append(
                CompoundRule(
                    name=r_name,
                    all_of=tuple(all_of),
                    forbid_any=tuple(forbid_any),
                    after_rules=tuple(after_rules),
                    actions=tuple(actions),
                    priority=priority,
                    mutex_group=mutex_group,
                    mutex_cooldown=mutex_cooldown,
                    max_fires=max_fires,
                    cooldown=cooldown,
                    min_t=min_t,
                )
            )
            continue

        if line.startswith("watchdog "):
            mw = _RE_WD_HDR.match(line)
            if not mw:
                raise DSLCompileError(line_no, f"无效 watchdog 头: '{line}'")
            w_name = mw.group(1)
            watch_rule = mw.group(2)
            timeout = int(mw.group(3))
            expect_sym = mw.group(4)
            expect_min = int(mw.group(5))
            expect_win = int(mw.group(6))
            kv = _parse_kv_tokens(mw.group(7), line_no)
            mode = kv.pop("mode", "event")
            max_retries = int(kv.pop("max", "1"))
            cooldown = int(kv.pop("cd", "45"))
            if kv:
                raise DSLCompileError(line_no, f"未知 watchdog 属性: {sorted(kv.keys())}")

            forbid_any_w: List[Cond] = []
            actions_w: List[Action] = []
            pos += 1
            w_closed = False
            while pos < total_lines:
                bl_no, bl = indexed_lines[pos]
                if bl == "}":
                    w_closed = True
                    pos += 1
                    break
                if bl.startswith("forbid "):
                    forbid_any_w.extend(_parse_conds(bl[len("forbid "):], "|", bl_no))
                elif bl.startswith("do "):
                    actions_w.append(_parse_action(bl, bl_no))
                else:
                    raise DSLCompileError(bl_no, f"watchdog 块内无法识别的语句: '{bl}'")
                pos += 1
            if not w_closed:
                raise DSLCompileError(line_no, f"watchdog '{w_name}' 缺少闭合 '}}'")
            watchdogs.append(
                WatchdogRule(
                    name=w_name,
                    watch_rule=watch_rule,
                    timeout=timeout,
                    expect_sym=expect_sym,
                    actions=tuple(actions_w),
                    mode=mode,
                    expect_min_spikes=expect_min,
                    expect_window=expect_win,
                    forbid_any=tuple(forbid_any_w),
                    max_retries=max_retries,
                    cooldown=cooldown,
                )
            )
            continue

        raise DSLCompileError(line_no, f"顶层无法识别的语句: '{line}'")

    if not closed:
        raise DSLCompileError(indexed_lines[-1][0], f"program '{prog_name}' 缺少闭合 '}}'")
    if pos < total_lines:
        raise DSLCompileError(indexed_lines[pos][0], f"program 闭合后存在多余内容: '{indexed_lines[pos][1]}'")

    return WorkflowProgram(
        name=prog_name,
        version=prog_ver,
        description=description,
        steps=prog_steps,
        idle_modules=tuple(idle_modules),
        watch_symbols=tuple(watch_symbols),
        metadata=metadata,
        stimuli=tuple(stimuli),
        rules=tuple(rules),
        watchdogs=tuple(watchdogs),
    )


def compile_file(dsl_path: str, json_path: Optional[str] = None) -> WorkflowProgram:
    """从 `.flydsl` 文件编译为 `WorkflowProgram`，可选同步写出 JSON 文件。"""
    with open(dsl_path, "r", encoding="utf-8") as fh:
        prog = compile_dsl(fh.read())
    if json_path is not None:
        save_program(prog, json_path)
    return prog


def decompile_file(json_path: str, dsl_path: Optional[str] = None) -> str:
    """从 JSON 文件反编译为 `.flydsl` 源码，可选写出 `.flydsl` 文件。"""
    prog = load_program(json_path)
    src = decompile_program(prog)
    if dsl_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(dsl_path)), exist_ok=True)
        with open(dsl_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(src)
    return src


def verify_roundtrip(program: WorkflowProgram) -> Tuple[bool, str, int, int]:
    """验证 WorkflowProgram -> DSL -> WorkflowProgram 语义 100% 无损往返。

    Returns
    -------
    (ok, diff_msg, json_lines, dsl_lines)
    """
    orig_dict = program.to_dict()
    json_lines = len(program.to_json(indent=2).splitlines())
    dsl_src = decompile_program(program)
    dsl_lines = len(dsl_src.splitlines())
    recompiled = compile_dsl(dsl_src)
    re_dict = recompiled.to_dict()
    if orig_dict == re_dict:
        return True, "", json_lines, dsl_lines
    return False, f"dict mismatch for {program.name}", json_lines, dsl_lines
