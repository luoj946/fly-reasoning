"""交互式离线 HTML/SVG 轨迹可视化审计器（8f / P115 / v0.114.0，0 改边）。

零外部依赖，生成单页离线 HTML：
1. 顶部汇总面板：自动解析 p112 / p113 / p114 / p115 等 JSON 验收报告并展示通过率与基线 md5；
2. 交互式 SVG 时序泳道图：按模块（P90..P99）着色展示符号脉冲、规则触发、看门狗重试、
   互斥阻塞、故障注入与闭环环境事件，支持缩放、模块筛选、图层开关与悬停 Tooltip；
3. 统一事件时间线明细表：按时间拍排序，支持按事件类型过滤。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Sequence

from src.runtime.primitive_router import ExecutionTrace


def load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def trace_to_audit_dict(
    trace: ExecutionTrace,
    label: str = "",
    notes: str = "",
    max_syms: int = 40,
) -> Dict[str, Any]:
    """将 ExecutionTrace 序列化为供离线 HTML/SVG 审计器渲染的轻量字典。"""
    spikes_by_sym: Dict[str, List[int]] = {}
    if trace.isa is not None:
        for sym in trace.isa.symbols():
            nid = trace.isa.node(sym)
            ts = trace.times.get(nid)
            if ts:
                spikes_by_sym[sym] = [int(t) for t in ts]
    else:
        for nid, ts in sorted(trace.times.items()):
            if ts:
                spikes_by_sym[f"N{nid}"] = [int(t) for t in ts]

    # 限制极密轨迹的泳道数以保持渲染流畅（按首脉冲时间排序）
    ordered_syms = sorted(spikes_by_sym.keys(), key=lambda s: (s.split(".")[0], spikes_by_sym[s][0], s))
    if len(ordered_syms) > max_syms:
        ordered_syms = ordered_syms[:max_syms]
    spikes_by_sym = {s: spikes_by_sym[s] for s in ordered_syms}

    return {
        "label": label or f"{trace.program_name} (amp={trace.noise_amp:.3f}, s={trace.seed})",
        "notes": notes,
        "program_name": trace.program_name,
        "steps": int(trace.steps),
        "noise_amp": float(trace.noise_amp),
        "noise_hz": float(trace.noise_hz),
        "seed": int(trace.seed),
        "dt": round(float(trace.dt), 3),
        "total_spikes": int(trace.total),
        "idle": int(trace.idle),
        "spikes_by_sym": spikes_by_sym,
        "rule_events": list(trace.rule_events),
        "watchdog_events": list(trace.watchdog_events),
        "blocked_mutex": [
            {"t": int(x[0]), "rule": str(x[1]), "group": str(x[2])}
            if isinstance(x, (list, tuple)) and len(x) >= 3
            else x
            for x in trace.blocked_mutex
        ],
        "fault_events": list(trace.fault_events),
        "env_events": list(trace.env_events),
    }


def _summarize_report(name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """从 p112 / p113 / p114 / p115 异构 JSON 报告中抽取统一卡片摘要。"""
    base = data.get("baseline", {})
    md5 = base.get("md5_current") or base.get("md5_initial") or "-"
    ver = data.get("version") or "-"
    passed = 0
    total = 0
    details: List[str] = []

    if "suites" in data and isinstance(data["suites"], dict):
        for sk, sv in data["suites"].items():
            if isinstance(sv, dict) and "passed" in sv and "total" in sv:
                p, t = int(sv["passed"]), int(sv["total"])
                passed += p
                total += t
                details.append(f"{sk}: {p}/{t}")
    elif "suite1_3lane_isolation" in data:
        for sk in ("suite1_3lane_isolation", "suite2_dynamic_faults", "suite3_compat_regression"):
            sv = data.get(sk, {})
            if isinstance(sv, dict):
                for subk, subv in sv.items():
                    if isinstance(subv, dict) and "passed" in subv and "total" in subv:
                        passed += int(subv["passed"])
                        total += int(subv["total"])
        details.append("3-Lane + Faults + Throughput")
    elif "summary" in data and isinstance(data["summary"], dict):
        s = data["summary"]
        passed = int(s.get("passed", s.get("sim_passed", 0)))
        total = int(s.get("total", s.get("sim_total", 0)))
        details.append(str(s.get("note", "Audit report")))
    else:
        for k, v in data.items():
            if isinstance(v, dict) and "passed" in v and "total" in v:
                passed += int(v["passed"])
                total += int(v["total"])
                details.append(f"{k}: {v['passed']}/{v['total']}")

    return {
        "name": name,
        "version": ver,
        "passed": passed,
        "total": total,
        "md5": md5,
        "details": details[:6],
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
:root {
  --bg: #0f172a; --card: #1e293b; --border: #334155;
  --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
  --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; --purple: #a855f7;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
header h1 { margin: 0; font-size: 18px; font-weight: 600; color: #f8fafc; }
header .meta { font-size: 12px; color: var(--muted); }
.wrap { padding: 16px 24px; max-width: 1600px; margin: 0 auto; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; margin-bottom: 18px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.card .title { font-size: 13px; color: var(--muted); display: flex; justify-content: space-between; }
.card .val { font-size: 22px; font-weight: 700; margin: 4px 0; color: var(--ok); }
.card .sub { font-size: 11px; color: var(--muted); line-height: 1.5; word-break: break-all; }
.toolbar { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 12px; display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
select, input[type=range], button { background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
label { font-size: 12px; color: var(--muted); display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
.svg-box { background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow-x: auto; padding: 10px; position: relative; }
.legend { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin: 8px 0 14px; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
#tooltip { position: fixed; pointer-events: none; background: #020617ee; border: 1px solid var(--accent); color: #f8fafc; padding: 8px 10px; border-radius: 6px; font-size: 12px; max-width: 340px; display: none; z-index: 99; white-space: pre-wrap; }
table { width: 100%; border-collapse: collapse; font-size: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }
th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }
th { background: #0f172a; color: var(--muted); position: sticky; top: 0; }
.tag { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
.tag-rule { background: #0284c733; color: #38bdf8; }
.tag-wd { background: #d9770633; color: #fbbf24; }
.tag-mutex { background: #64748b33; color: #cbd5e1; }
.tag-fault { background: #dc262633; color: #f87171; }
.tag-env { background: #16a34a33; color: #4ade80; }
.tbl-wrap { max-height: 360px; overflow-y: auto; border-radius: 10px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <div class="meta">Offline Interactive SVG Trace Auditor · Zero External Dependencies</div>
</header>
<div class="wrap">
  <div id="cards" class="cards"></div>

  <div class="toolbar">
    <label>轨迹: <select id="traceSel"></select></label>
    <label>缩放: <input id="zoom" type="range" min="1" max="4" step="0.25" value="1.5" /><span id="zoomVal">1.5x</span></label>
    <label><input type="checkbox" id="lyRule" checked /> 规则触发</label>
    <label><input type="checkbox" id="lyWd" checked /> 看门狗</label>
    <label><input type="checkbox" id="lyFault" checked /> 故障注入</label>
    <label><input type="checkbox" id="lyEnv" checked /> 闭环动作</label>
    <label><input type="checkbox" id="lyMutex" checked /> 互斥阻塞</label>
    <span id="traceMeta" style="font-size:12px;color:#94a3b8;margin-left:auto;"></span>
  </div>

  <div id="modFilters" class="legend"></div>
  <div class="svg-box"><svg id="chart"></svg></div>

  <div style="display:flex;align-items:center;gap:12px;margin:16px 0 8px;">
    <h3 style="margin:0;font-size:15px;">结构化事件时间线</h3>
    <select id="evFilter">
      <option value="ALL">全部事件</option>
      <option value="rule">规则触发</option>
      <option value="wd">看门狗重试</option>
      <option value="env">闭环环境事件</option>
      <option value="fault">故障注入</option>
      <option value="mutex">互斥阻塞</option>
    </select>
  </div>
  <div class="tbl-wrap">
    <table>
      <thead><tr><th style="width:70px;">拍 t</th><th style="width:95px;">类型</th><th style="width:200px;">名称 / 动作</th><th>详情</th></tr></thead>
      <tbody id="evBody"></tbody>
    </table>
  </div>
</div>
<div id="tooltip"></div>

<script>
const DATA = __PAYLOAD__;
const MOD_COLORS = {
  P90: "#38bdf8", P91: "#f472b6", P92: "#22c55e", P93: "#f59e0b",
  P94: "#94a3b8", P95: "#ef4444", P96: "#06b6d4", P97: "#eab308", P99: "#a855f7"
};

function renderCards() {
  const el = document.getElementById("cards");
  el.innerHTML = DATA.reports.map(r => `
    <div class="card">
      <div class="title"><span>${r.name}</span><span>${r.version}</span></div>
      <div class="val">${r.total > 0 ? r.passed + "/" + r.total + " PASS" : "LOADED"}</div>
      <div class="sub">md5: ${r.md5}<br/>${r.details.join(" · ")}</div>
    </div>
  `).join("");
}

const traceSel = document.getElementById("traceSel");
const zoomEl = document.getElementById("zoom");
const tooltip = document.getElementById("tooltip");
let activeMods = new Set(Object.keys(MOD_COLORS));

function showTip(evt, text) {
  tooltip.textContent = text;
  tooltip.style.display = "block";
  tooltip.style.left = Math.min(evt.clientX + 14, window.innerWidth - 360) + "px";
  tooltip.style.top = Math.min(evt.clientY + 14, window.innerHeight - 120) + "px";
}
function hideTip() { tooltip.style.display = "none"; }

function renderModFilters() {
  const box = document.getElementById("modFilters");
  box.innerHTML = Object.entries(MOD_COLORS).map(([m, c]) => `
    <label><input type="checkbox" class="modCb" value="${m}" ${activeMods.has(m) ? "checked" : ""} />
    <span class="dot" style="background:${c}"></span>${m}</label>
  `).join("");
  box.querySelectorAll(".modCb").forEach(cb => {
    cb.addEventListener("change", () => {
      if (cb.checked) activeMods.add(cb.value); else activeMods.delete(cb.value);
      renderCurrent();
    });
  });
}

function collectEvents(tr) {
  const rows = [];
  (tr.rule_events || []).forEach(e => rows.push({
    t: e.t ?? 0, type: "rule", name: e.rule || "RULE",
    detail: JSON.stringify(e)
  }));
  (tr.watchdog_events || []).forEach(e => rows.push({
    t: e.t ?? 0, type: "wd", name: e.watchdog || "WD",
    detail: JSON.stringify(e)
  }));
  (tr.fault_events || []).forEach(e => rows.push({
    t: e.t ?? 0, type: "fault", name: e.name || e.kind || "FAULT",
    detail: JSON.stringify(e)
  }));
  (tr.env_events || []).forEach(e => rows.push({
    t: e.t ?? 0, type: "env", name: e.action || e.event || "ENV",
    detail: JSON.stringify(e)
  }));
  (tr.blocked_mutex || []).forEach(e => rows.push({
    t: e.t ?? 0, type: "mutex", name: (e.rule || "") + " [" + (e.group || "") + "]",
    detail: JSON.stringify(e)
  }));
  rows.sort((a, b) => a.t - b.t);
  return rows;
}

function renderCurrent() {
  const tr = DATA.traces[Number(traceSel.value) || 0];
  if (!tr) return;
  const z = Number(zoomEl.value);
  document.getElementById("zoomVal").textContent = z.toFixed(2) + "x";
  document.getElementById("traceMeta").textContent =
    `${tr.program_name} · steps=${tr.steps} · amp=${tr.noise_amp} · seed=${tr.seed} · idle=${tr.idle} · dt=${tr.dt}s` +
    (tr.notes ? ` · ${tr.notes}` : "");

  const syms = Object.keys(tr.spikes_by_sym).filter(s => {
    const m = s.split(".")[0];
    return !MOD_COLORS[m] || activeMods.has(m);
  });

  const leftPad = 140, topPad = 48, rightPad = 24, bottomPad = 28;
  const rowH = 22;
  const plotW = Math.max(760, Math.round(tr.steps * 3.0 * z));
  const W = leftPad + plotW + rightPad;
  const H = topPad + Math.max(1, syms.length) * rowH + bottomPad;
  const xOf = t => leftPad + (t / Math.max(1, tr.steps)) * plotW;

  const svg = document.getElementById("chart");
  svg.setAttribute("width", W);
  svg.setAttribute("height", H);
  svg.innerHTML = "";
  const ns = "http://www.w3.org/2000/svg";
  const add = (tag, attrs, parent = svg) => {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    parent.appendChild(el);
    return el;
  };

  // Grid lines
  const stepTick = tr.steps > 400 ? 50 : 20;
  for (let t = 0; t <= tr.steps; t += stepTick) {
    const x = xOf(t);
    add("line", { x1: x, y1: topPad - 8, x2: x, y2: H - bottomPad, stroke: "#334155", "stroke-dasharray": "3,3" });
    const txt = add("text", { x: x, y: topPad - 14, fill: "#94a3b8", "font-size": 11, "text-anchor": "middle" });
    txt.textContent = t;
  }

  // Swimlanes
  syms.forEach((sym, i) => {
    const y = topPad + i * rowH;
    const mod = sym.split(".")[0];
    const col = MOD_COLORS[mod] || "#cbd5e1";
    add("rect", { x: leftPad, y, width: plotW, height: rowH, fill: i % 2 ? "#0f172a66" : "transparent" });
    const lbl = add("text", { x: leftPad - 8, y: y + 15, fill: col, "font-size": 11, "text-anchor": "end", "font-family": "monospace" });
    lbl.textContent = sym;
    const ts = tr.spikes_by_sym[sym] || [];
    ts.forEach(t => {
      const cx = xOf(t);
      const tick = add("rect", { x: cx - 1.5, y: y + 4, width: 3, height: rowH - 8, rx: 1, fill: col });
      tick.addEventListener("mousemove", e => showTip(e, `${sym}\nt = ${t}`));
      tick.addEventListener("mouseleave", hideTip);
    });
  });

  // Event overlays
  const layers = [
    { id: "lyRule", key: "rule_events", col: "#38bdf8", yOff: 12, label: e => `RULE ${e.rule} @ t=${e.t}` },
    { id: "lyWd", key: "watchdog_events", col: "#fbbf24", yOff: 22, label: e => `WD ${e.watchdog} @ t=${e.t}` },
    { id: "lyFault", key: "fault_events", col: "#ef4444", yOff: 32, label: e => `FAULT ${e.name || e.kind} @ t=${e.t}` },
    { id: "lyEnv", key: "env_events", col: "#22c55e", yOff: 4, label: e => `ENV ${e.action || e.event} @ t=${e.t}` },
    { id: "lyMutex", key: "blocked_mutex", col: "#cbd5e1", yOff: 38, label: e => `MUTEX ${e.rule} (${e.group}) @ t=${e.t}` },
  ];
  layers.forEach(ly => {
    if (!document.getElementById(ly.id).checked) return;
    (tr[ly.key] || []).forEach(ev => {
      const t = ev.t ?? 0;
      const x = xOf(t);
      add("line", { x1: x, y1: topPad, x2: x, y2: H - bottomPad, stroke: ly.col, "stroke-opacity": 0.35, "stroke-width": 1.2 });
      const mk = add("circle", { cx: x, cy: ly.yOff + 4, r: 4, fill: ly.col });
      mk.addEventListener("mousemove", e => showTip(e, ly.label(ev) + "\n" + JSON.stringify(ev, null, 2)));
      mk.addEventListener("mouseleave", hideTip);
    });
  });

  // Event table
  const filt = document.getElementById("evFilter").value;
  const rows = collectEvents(tr).filter(r => filt === "ALL" || r.type === filt);
  document.getElementById("evBody").innerHTML = rows.map(r => `
    <tr>
      <td>${r.t}</td>
      <td><span class="tag tag-${r.type}">${r.type.toUpperCase()}</span></td>
      <td style="font-family:monospace;">${r.name}</td>
      <td style="color:#94a3b8;font-family:monospace;font-size:11px;">${r.detail}</td>
    </tr>
  `).join("") || `<tr><td colspan="4" style="color:#94a3b8;text-align:center;">无匹配事件</td></tr>`;
}

renderCards();
renderModFilters();
traceSel.innerHTML = DATA.traces.map((t, i) => `<option value="${i}">${t.label}</option>`).join("");
["traceSel", "zoom", "lyRule", "lyWd", "lyFault", "lyEnv", "lyMutex", "evFilter"].forEach(id => {
  document.getElementById(id).addEventListener("input", renderCurrent);
  document.getElementById(id).addEventListener("change", renderCurrent);
});
renderCurrent();
</script>
</body>
</html>
"""


def render_audit_html(
    traces: Sequence[Dict[str, Any]],
    reports: Dict[str, Dict[str, Any]],
    out_path: str,
    title: str = "fly-reasoning Interactive Trace Auditor (v0.114.0)",
) -> str:
    """渲染离线单页交互式 HTML/SVG 审计器并落盘。"""
    rep_cards = [_summarize_report(name, data) for name, data in reports.items() if data]
    payload = {
        "reports": rep_cards,
        "traces": list(traces),
    }
    html = (
        _HTML_TEMPLATE
        .replace("__TITLE__", title)
        .replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(html)
    return out_path
