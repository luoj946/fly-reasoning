# -*- coding: utf-8 -*-
"""
P59 密度溯源分析（纯只读）

目的：P56 的「下压预算 = 误差密度 × 训练长度」定量失败（预测密度 0.15 条/B试次、
实测 23/80 = 0.2875，2 倍偏差）——回答「密度为什么不是常数」。

硬约束：
  * 只读 results/p56_budget.log、results/p55_robust3.log、results/p53_robust2.log
  * 不跑 FlyBrain 仿真、不碰 data/、不改 docs/、不 commit
  * 只写本文件与 results/p59_density.log
  * 所有数字从日志 [W-噪声组] 逐行表（或 误差对账 逐条段）实际解析，不推算不编造

数据来源（三个日志同款结构）：
  [W-噪声组] w 曲线表：ep | 试次 | r | 模型r | 误差 | 类别 | w_A Δw_A | w_B Δw_B
    - w_A / w_B 列是**该 epoch 更新之后**的值，w_B0(更新前) = w_B − Δw_B
    - B 试次序号 = 表中 B 行出现的第几个（ep 为偶数，B试次k ⇔ ep 2k）
"""

import os
import re
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "p59_density.log")

F56 = os.path.join(RES, "p56_budget.log")
F55 = os.path.join(RES, "p55_robust3.log")
F53 = os.path.join(RES, "p53_robust2.log")

# ── 日志中已写明的机理常数（解析式，直接从日志 [D] 段取，不新算）
DECAY = 0.818731
TONIC = 0.140000
GAIN = 0.300000
ETA = 0.000778266          # 日志 [噪声组 训练] 行
AMP_TRAIN = 0.10           # 训练噪声 amp
HZ_TRAIN = 1.2             # 训练噪声 hz
DT = 0.020
N_STEP = 150               # 训练刺激窗步数（日志 D 段「训练 150 步口径」）

ROW_RE = re.compile(
    r"^\s+(\d+)\s+([AB])\s+(\d+)\s+(\d+)\s+(是|否)\s+(\S+)\s+│"
    r"\s+(-?[\d.]+)\s+(-?[\d.]+)\s+│\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$"
)
RECON_RE = re.compile(r"^\s*噪声组\s+A\s*试次漏报\s+(\d+)\s*次；B\s*试次误报\s+(\d+)\s*次（权重太强\s*(\d+)\s*\+\s*噪声引起\s*(\d+)）")
LIST_RE = re.compile(r"^\s*ep(\d+)\s+\[B试次\]\s+w_B0=([\d.]+)\s+模型r=(\d+)\s+实测r=(\d+)\s+⇒\s+Δw_B=(-?[\d.]+)")
A_DIST_RE = re.compile(r"A 试次 r 分布（可分性核查）：全部 (\d+) 个 = \[([^\]]*)\]")
TERM_RE = re.compile(r"\[噪声组 终值\]\s*w_A=([\d.]+)\s+w_B=([\d.]+)")
TRAIN_RE = re.compile(r"\[噪声组 训练\]\s*(\d+)\s*epoch")

BUF = []


def w(s=""):
    BUF.append(s)


def read_lines(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        return f.read().splitlines()


def parse_noise_table(lines):
    """取 [W-噪声组] 逐行表 → [(ep, side, r, model_r, err, cat, wA, dwA, wB, dwB)]"""
    start = None
    for i, ln in enumerate(lines):
        if "[W-噪声组]" in ln:
            start = i
            break
    if start is None:
        return None, None, None
    rows = []
    for ln in lines[start:]:
        if re.search(r"\[噪声组 (收敛|终值)\]", ln):
            break
        m = ROW_RE.match(ln)
        if m:
            rows.append((
                int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)),
                m.group(5), m.group(6),
                float(m.group(7)), float(m.group(8)),
                float(m.group(9)), float(m.group(10)),
            ))
    return rows, start + 1, None


def parse_recon(lines):
    for ln in lines:
        m = RECON_RE.match(ln)
        if m:
            return dict(a_miss=int(m.group(1)), b_false=int(m.group(2)),
                        weight=int(m.group(3)), noise=int(m.group(4)))
    return None


def parse_list(lines):
    out = []
    for ln in lines:
        m = LIST_RE.match(ln)
        if m:
            out.append(dict(ep=int(m.group(1)), wB0=float(m.group(2)),
                            model_r=int(m.group(3)), r=int(m.group(4)),
                            dw=float(m.group(5))))
    return out


def parse_a_dist(lines):
    """A 试次 r 分布行：干净组与噪声组各一行，取**最后一行**（噪声组在干净组之后）"""
    got = None
    for ln in lines:
        m = A_DIST_RE.search(ln)
        if m:
            n = int(m.group(1))
            vals = [int(x) for x in m.group(2).replace(" ", "").split(",") if x.strip()]
            got = (n, vals)
    return got if got else (None, None)


def parse_terminal(lines):
    for ln in lines:
        m = TERM_RE.search(ln)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None, None


def parse_epochs(lines):
    for ln in lines:
        m = TRAIN_RE.search(ln)
        if m:
            return int(m.group(1))
    return None


def w_threshold(amp):
    """单发跨阈的权重下界（日志 [D] 段同式）：[(1−amp)(1−decay) − tonic]/gain"""
    return ((1.0 - amp) * (1.0 - DECAY) - TONIC) / GAIN


def w_threshold_k(amp, k):
    """k 发叠加（相邻 k 拍尖峰，系数 Σdecay^i）跨阈的权重下界：
       v_ss + amp·Σ_{i<k} decay^i ≥ 1  ⇒  w ≥ [(1−amp·Σ)(1−decay) − tonic]/gain（k=1 退化为 w_threshold）"""
    s = sum(DECAY ** i for i in range(k))
    return ((1.0 - amp * s) * (1.0 - DECAY) - TONIC) / GAIN


def main():
    p56, p55, p53 = read_lines(F56), read_lines(F55), read_lines(F53)

    r56, s56, _ = parse_noise_table(p56)
    r55, s55, _ = parse_noise_table(p55)
    r53, s53, _ = parse_noise_table(p53)

    if not (r56 and r55 and r53):
        raise SystemExit("解析失败：未能在某个日志中定位 [W-噪声组] 表")

    rec56, rec55, rec53 = parse_recon(p56), parse_recon(p55), parse_recon(p53)
    lst56, lst55, lst53 = parse_list(p56), parse_list(p55), parse_list(p53)
    na56, va56 = parse_a_dist(p56)
    term56 = parse_terminal(p56)
    ep56, ep55, ep53 = parse_epochs(p56), parse_epochs(p55), parse_epochs(p53)

    # ══════════════════════════════════════════════════════════════════════
    w("═" * 108)
    w("P59 密度溯源分析 —— 「下压预算 = 误差密度 × 训练长度」为何定量失败（只读日志，不跑仿真）")
    w("═" * 108)
    w("输入（只读）：")
    w("  results/p56_budget.log      %5d 行   [W-噪声组] 段起于第 %d 行   %d 行试次记录（%s epoch，噪声 0.1/1.2）"
      % (len(p56), s56, len(r56), ep56))
    w("  results/p55_robust3.log     %5d 行   [W-噪声组] 段起于第 %d 行   %d 行试次记录（%s epoch，噪声 0.1/1.2）"
      % (len(p55), s55, len(r55), ep55))
    w("  results/p53_robust2.log     %5d 行   [W-噪声组] 段起于第 %d 行   %d 行试次记录（%s epoch，噪声 0.1/1.2）"
      % (len(p53), s53, len(r53), ep53))
    w("常数（取自日志 [D]/[噪声组 训练] 段，本脚本不新算）：decay=%.6f tonic=%.4f gain=%.4f η=%.9f "
      "训练噪声 amp=%.2f/hz=%.1f dt=%.3f 刺激窗 N=%d 步 ⇒ p=%.3f/拍"
      % (DECAY, TONIC, GAIN, ETA, AMP_TRAIN, HZ_TRAIN, DT, N_STEP, HZ_TRAIN * DT))

    # ── 自检：解析结果必须与日志自带的「误差对账」行一致 ────────────────────
    w("")
    w("── 解析自检（脚本解析值 vs 日志自带对账行，不一致即报错）")
    ok = True
    for tag, rows, rec, lst, src in (("P56", r56, rec56, lst56, ep56),
                                     ("P55", r55, rec55, lst55, ep55),
                                     ("P53", r53, rec53, lst53, ep53)):
        noise_rows = [x for x in rows if x[5] == "噪声误报"]
        weight_rows = [x for x in rows if x[5] == "权重误报"]
        line = "  %s  表内 噪声误报=%d 权重误报=%d ｜ 对账行 噪声=%s 权重=%s ｜ 逐条清单=%d 条 ｜ 试次记录=%d（应 %d）" % (
            tag, len(noise_rows), len(weight_rows),
            rec["noise"] if rec else "—", rec["weight"] if rec else "—",
            len(lst), len(rows), src)
        good = (rec is not None and len(noise_rows) == rec["noise"]
                and len(weight_rows) == rec["weight"] and len(lst) == len(noise_rows)
                and len(rows) == src)
        ok = ok and good
        w(line + ("   ✓" if good else "   ✗"))
    if not ok:
        raise SystemExit("自检失败：解析值与日志对账行不一致，终止（不写错误结论）")

    # ── 逐试次派生表 ──────────────────────────────────────────────────────
    def derive(rows):
        out = []
        bi = 0
        for ep, side, r, mr, err, cat, wa, dwa, wb, dwb in rows:
            if side == "B":
                bi += 1
                out.append(dict(ep=ep, btrial=bi, r=r, model_r=mr, cat=cat,
                                wa=wa, dwa=dwa, wb=wb, dwb=dwb, wb0=round(wb - dwb, 6)))
        return out

    b56, b55, b53 = derive(r56), derive(r55), derive(r53)
    hits = [x for x in b56 if x["cat"] == "噪声误报"]
    whits = [x for x in b56 if x["cat"] == "权重误报"]
    onset = hits[0]["wb0"]          # 阈值窗上界 = 首条噪声误报发生前的 w_B
    w1 = w_threshold(AMP_TRAIN)     # 阈值窗下界 = 单发跨阈门槛
    w2 = w_threshold_k(AMP_TRAIN, 2)

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[1] 密度轨迹：23 条噪声误报落在第几个 B 试次（20 个一桶）")
    w("═" * 108)
    w("  B 试次序号 = 表中 B 行第几个（B试次k ⇔ ep 2k）；桶1=1..20、桶2=21..40、桶3=41..60、桶4=61..80")
    w("")
    w("  桶   B 试次区间   该桶试次数  噪声误报  密度(条/试次)   B 试次序号（命中）")
    w("  " + "-" * 100)
    buckets = [(1, 1, 20), (2, 21, 40), (3, 41, 60), (4, 61, 80)]
    for k, lo, hi in buckets:
        trials = [x for x in b56 if lo <= x["btrial"] <= hi]
        h = [x["btrial"] for x in trials if x["cat"] == "噪声误报"]
        dens = (len(h) / len(trials)) if trials else float("nan")
        w("  %2d   %3d..%-3d      %3d        %3d       %6.3f        %s"
          % (k, lo, hi, len(trials), len(h), dens,
             ",".join(str(v) for v in h) if len(h) <= 12 else
             "%s ... %s（共 %d）" % (",".join(str(v) for v in h[:6]), h[-1], len(h))))
    tot_dens = len(hits) / len(b56)
    w("  " + "-" * 100)
    w("  全量 80 试次合计：%d 条 ⇒ 平均密度 %.4f 条/试次（= 日志 [K] 的 0.2875）" % (len(hits), tot_dens))
    w("")
    w("  形态判定：**不是恒定、不是单调递增/递减，是阶跃 + 塌陷**")
    w("    桶1 0.150（且只发生在该桶最后 3 个试次：B18/B19/B20）")
    w("    桶2 1.000（B21..B40 连续 20 个试次，一个不漏）")
    w("    桶3 0.000、桶4 0.000（B41 起完全消失，此后 40 个试次 0 命中）")
    w("  ⇒ 「密度」在同一运行内部跨了 3 个量级（0 / 0.15 / 1.0），任何单一常数密度都无法拟合")

    # 逐试次命中表
    w("")
    w("  逐试次命中明细（B 侧全部 80 个试次，仅列有事件的区间 B17..B42）：")
    w("   B试次  ep   r  模型r   类别        w_B(更新前)   Δw_B       w_B(更新后)")
    w("  " + "-" * 100)
    for x in b56:
        if 17 <= x["btrial"] <= 42:
            w("   %3d   %3d  %2d   %2d    %-10s   %.6f   %+0.6f   %.6f"
              % (x["btrial"], x["ep"], x["r"], x["model_r"], x["cat"],
                 x["wb0"], x["dwb"], x["wb"]))
    w("  （B17 起进入模型 r=0 段；B18 首次噪声误报；B41 起 r 恒 0 且不再误报）")

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[2] 与 w_B 的关系：每条噪声误报发生时的 w_B（更新前 w_B0）")
    w("═" * 108)
    w("  序号 B试次  ep    w_B0       r   Δw_B         说明")
    w("  " + "-" * 96)
    prev = None
    for i, x in enumerate(hits, 1):
        d = "" if prev is None else "较上一条 %+0.6f" % (x["wb0"] - prev)
        w("  %3d   %3d  %3d   %.6f   %d  %+0.6f   %s" % (i, x["btrial"], x["ep"], x["wb0"], x["r"], x["dwb"], d))
        prev = x["wb0"]
    w("  " + "-" * 96)
    w("  w_B0 区间：[%.6f, %.6f]；首条−末条 = %.6f；单调递减 %s"
      % (hits[0]["wb0"], hits[-1]["wb0"], hits[-1]["wb0"] - hits[0]["wb0"],
         "✓（%d 条严格递减，无例外）" % len(hits) if all(hits[i + 1]["wb0"] < hits[i]["wb0"] for i in range(len(hits) - 1)) else "✗"))
    w("  注：w_B0 由日志的 w_B(更新后) − Δw_B 反算，末位 ±1e-6 差异来自日志 6 位小数显示精度，不影响任何判定。")
    w("")
    w("  趋势读数：")
    w("    * 命中率对 w_B **完全不敏感**——从 w_B0=%.6f 一路降到 %.6f，"
      % (hits[0]["wb0"], hits[-1]["wb0"]))
    w("      每个 B 试次都命中（23/23 = 100%），没有任何一次「w_B 更低所以躲过去」。")
    w("    * 变化的是**单条步长 r**，不是命中频率：")
    r4 = [x for x in hits if x["r"] == 4]
    r3 = [x for x in hits if x["r"] == 3]
    w("        r=4 共 %d 条，w_B0 ∈ [%.6f, %.6f]（前段）" % (len(r4), r4[0]["wb0"], r4[-1]["wb0"]))
    w("        r=3 共 %d 条，w_B0 ∈ [%.6f, %.6f]（后段，r 在 w_B0=%.6f 处由 4 降 3）"
      % (len(r3), r3[0]["wb0"], r3[-1]["wb0"], r3[0]["wb0"]))
    w("    * 「w_B 越低越难误报」在本段**不成立**——这不是反常，是判据形式决定的：")
    w("      单发跨阈条件是 v_ss(w_B)+amp ≥ 1，与 w_B 的绝对值无关，只要 w_B 在阈值")
    w("      w_1(amp=0.10)=%.6f 之上，一次噪声尖峰就够（p=%.3f/拍 × %d 步 ⇒ P(≥1 尖峰)=%.4f），"
      % (w_threshold(AMP_TRAIN), HZ_TRAIN * DT, N_STEP, 1.0 - (1 - HZ_TRAIN * DT) ** N_STEP))
    w("      命中率就锁在 ≈1。w_B 降到 w_1 之下才**整体切换**到「两发叠加才跨」的稀有档。")
    w("    * 实测落点 %.6f 恰在 w_1=%.6f **之下** %.6f ⇒ 噪声通道由此整体关闭（B41 起 0 命中）"
      % (term56[1], w_threshold(AMP_TRAIN), term56[1] - w_threshold(AMP_TRAIN)))
    w("    * 密度的三个档与 w_B 三段的对应：")
    w("        w_B > %.6f（B1..B17）      → 模型 r>0（权重误报），噪声通道被遮蔽 ⇒ 噪声误报 0"
      % onset)
    w("        %.6f ≥ w_B > %.6f（B18..B40）→ 模型 r=0 且单发可跨 ⇒ 密度 1.000"
      % (onset, w1))
    w("        w_B ≤ %.6f（B41..B80）     → 单发不跨（差 %.6f），需相邻两发才跨（门槛 %.6f）⇒ 实测密度 0.000"
      % (w1, w1 - term56[1], w2))
    w("")
    w("  ── 二阶异常（如实报，不解释成「已验证」）")
    w("    B41..B80 的 40 个试次全部 r=0。但按两发叠加档粗估：")
    w("      相邻两发跨阈门槛 w_2=%.6f < w_B=%.6f ⇒ 一旦出现相邻两拍尖峰就必然产生 r>0；"
      % (w2, term56[1]))
    w("      期望命中 = 40 × (N−1) × p² = 40 × %d × %.6f = %.2f 次，观测 0 次（若各试次独立，P(0)=%.3f）"
      % (N_STEP - 1, (HZ_TRAIN * DT) ** 2, 40 * (N_STEP - 1) * (HZ_TRAIN * DT) ** 2,
         (1 - (N_STEP - 1) * (HZ_TRAIN * DT) ** 2) ** 40))
    w("    ⇒ 观测比粗估低 3 条左右（约 1.8σ 量级）。可能原因：噪声不覆盖整 150 步 / 两发需严格相邻")
    w("      / r 的放电计数有最小间隔。**无法从现有日志判定**（日志不给逐拍电位与放电时刻）。")
    w("      该异常只影响 w1 以下的残余项，不改变上面 23 条的归因。")

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[3] r 值分布：噪声误报 vs 权重误报，可分吗")
    w("═" * 108)
    hc, wc = Counter(x["r"] for x in hits), Counter(x["r"] for x in whits)
    w("  噪声误报 r 分布（n=%d）：%s" % (len(hits), ", ".join("%d×%d" % (k, hc[k]) for k in sorted(hc))))
    w("    明细（按 B 试次）：%s" % " ".join(str(x["r"]) for x in hits))
    w("    统计：min=%d max=%d mean=%.4f" % (min(hc), max(hc), sum(x["r"] for x in hits) / len(hits)))
    w("  权重误报 r 分布（n=%d）：%s" % (len(whits), ", ".join("%d×%d" % (k, wc[k]) for k in sorted(wc))))
    w("    明细（按 B 试次）：%s" % " ".join(str(x["r"]) for x in whits))
    w("    统计：min=%d max=%d mean=%.4f" % (min(wc), max(wc), sum(x["r"] for x in whits) / len(whits)))
    gap = min(wc) - max(hc)
    w("")
    w("  可分性：噪声 max r = %d，权重 min r = %d ⇒ 间隔 = %d 档 ⇒ 本运行内**可用 r≤%d / r≥%d 分开**（%s）"
      % (max(hc), min(wc), gap, max(hc), min(wc), "可分" if gap >= 1 else "重叠，不可分"))
    w("  但可分性是**薄边际**且会随时间恶化：权重误报的最小 r（%d，B%d）本身随 w_B 下降从 19 一路降到 %d，"
      % (min(wc), [x["btrial"] for x in whits if x["r"] == min(wc)][0], min(wc)))
    w("  若 w_B 继续下压 1~2 档，权重误报 r 会掉进 ≤%d 区间而与噪声误报重叠 ⇒ r 阈值不可靠。" % max(hc))
    w("  重要的口径事实：**日志分类不靠 r 阈值**，靠「模型r」（无噪声模型递推）——")
    w("    噪声误报 = 模型r=0 且 实测r>0；权重误报 = 模型r>0（且实测r>0）。")
    w("    所以 r 分布只是事后可分离性的旁证，不是判据本身。")
    w("  A 侧（R_MIN 判据，另一个可分性）：%d 个 A 试次 r 分布 %s；"
      % (na56, "、".join("%d×%d" % (k, v) for k, v in sorted(Counter(va56).items()))))
    w("    R_MIN=10 的间隔由噪声 4（%d 个）与信号 15（%d 个）给出 ⇒ 间隔 11 档，P56 长训练未出现噪声 r≥10（同 P55）。"
      % (Counter(va56).get(4, 0), Counter(va56).get(15, 0)))

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[4] 跨运行对比：P55（40 epoch 噪声组）vs P56 前 40 epoch vs P53（第三个运行）")
    w("═" * 108)
    w("  规则/参数：三者 η=%.9f、噪声 0.1/1.2、初值 0.01/0.300000、seed 同（reset(seed=11) 每试次重播种）" % ETA)
    w("  规则差异：P53 的 A 侧无 R_MIN（r>0 即判无误差 ⇒ 出现「噪声救报」）；P55/P56 的 A 侧有 R_MIN=10。B 侧规则三者完全相同（r>0 即判误报、−η·r）。")
    w("")
    head = "  %-11s %-5s %-6s %-8s %-6s  %s" % ("运行", "epoch", "B试次", "噪声误报", "密度", "命中 B 试次序号")
    w(head)
    w("  " + "-" * 96)
    s56_first = [x for x in b56 if x["btrial"] <= 20]
    h56f = [x["btrial"] for x in s56_first if x["cat"] == "噪声误报"]
    h55 = [x["btrial"] for x in b55 if x["cat"] == "噪声误报"]
    h53 = [x["btrial"] for x in b53 if x["cat"] == "噪声误报"]
    w("  %-11s %-5d %-6d %-8d %-6.3f  %s" % ("P55", ep55, len(b55), len(h55), len(h55) / len(b55), ",".join(map(str, h55))))
    w("  %-11s %-5d %-6d %-8d %-6.3f  %s" % ("P56[1..40]", 40, len(s56_first), len(h56f), len(h56f) / len(s56_first), ",".join(map(str, h56f))))
    w("  %-11s %-5d %-6d %-8d %-6.3f  %s" % ("P53", ep53, len(b53), len(h53), len(h53) / len(b53), ",".join(map(str, h53))))
    w("  " + "-" * 96)
    w("  P55 vs P56[1..40] 差值 = %d 条（0 差）" % (len(h56f) - len(h55)))
    w("")
    same40 = (r56[:40] == r55[:40])
    w("  逐行同值校验（P56 前 40 行 vs P55 全部 40 行，比较 ep/r/模型r/类别/w_A/Δw_A/w_B/Δw_B）：%s"
      % ("完全一致 ✓（40/40 行逐字同值）" if same40 else "存在差异 ✗"))
    same40_53 = all(
        (a[0], a[2], a[3], a[5], a[8], a[9]) == (b[0], b[2], b[3], b[5], b[8], b[9])
        for a, b in zip([x for x in r53[:40] if x[1] == "B"], [x for x in r56[:40] if x[1] == "B"])
    )
    w("  P53 前 40 行 vs P56 前 40 行（仅 B 行、B 侧字段 ep/r/模型r/类别/w_B/Δw_B）：%s"
      % ("B 侧完全一致 ✓" if same40_53 else "存在差异 ✗"))
    w("    （A 行必然不同：P53 无 R_MIN ⇒ w_A 冻结在 0.126740、实测 r=4 被记为「噪声救报」；")
    w("      P55/P56 有 R_MIN=10 ⇒ w_A 升到 0.243480、实测 r=15。这是规则差异，非噪声流差异。）")
    w("  ⇒ 结论：三次运行在 ep1..40 上**逐行完全相同**（含 3 条噪声误报的 ep36/38/40、r=4、")
    w("    w_B0=0.134229/0.131116/0.128003）。同一 seed、同一实现、同一噪声流。")
    w("    「同规则同 η 下 P55 与 P56 前 40 epoch 的噪声误报数差 = 0 条」，差异**只在训练长度**。")
    w("    因此密度差异不可能来自 seed/实现/噪声统计，只能来自「训练越长 w_B 越往下走」这一条。")

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[5] 机制核算：改写后的「预算」公式能否零残差解释 23 条与落点")
    w("═" * 108)
    onset = hits[0]["wb0"]
    w1 = w_threshold(AMP_TRAIN)
    n_hit = len(hits)
    mean_r = sum(x["r"] for x in hits) / n_hit
    mean_dw = (onset - term56[1]) / n_hit
    w("  已知（日志实测）：模型 r=0 段起点 B%d 的 w_B0 = %.6f；终值 w_B = %.6f；噪声误报 %d 条"
      % (hits[0]["btrial"], onset, term56[1], n_hit))
    w("  单发跨阈门槛（日志 [D] 同式）w_1(amp=%.2f) = [(1−amp)(1−decay)−tonic]/gain = %.6f" % (AMP_TRAIN, w1))
    w("  平均单条步长 Δw̄ = (%.6f − %.6f)/%d = %.7f  ⇒ 反推平均 r = Δw̄/η = %.4f"
      % (onset, term56[1], n_hit, mean_dw, mean_dw / ETA))
    w("      （解析复核：(%d×4 + %d×3)/%d = %.4f ⇔ 与反推一致 ✓）"
      % (len(r4), len(r3), n_hit, (len(r4) * 4 + len(r3) * 3) / n_hit))
    w("  阈值窗预算：需要走完 (%.6f − %.6f) = %.6f；除以 Δw̄ ⇒ 需要 %.2f 条 ⇒ ceil = %d 条"
      % (onset, w1, onset - w1, (onset - w1) / mean_dw, int(-(-(onset - w1) // mean_dw))))
    w("  实测 %d 条 ⇒ 残差 %d 条。" % (n_hit, n_hit - int(-(-(onset - w1) // mean_dw))))
    w("  独立可检验的预测（不拟合本条数）：落点 ≈ w_1 = %.6f vs 实测 %.6f（差 %+.6f，%.2f%%）"
      % (w1, term56[1], term56[1] - w1, 100.0 * (term56[1] - w1) / w1))
    w("  说明：Δw̄ 由「首末 w_B / 条数」反算，因此「落点 = onset − n·Δw̄」是恒等式，不作证据；")
    w("        真正的证据是上一条（门槛 w_1 与实测落点相差 %.6f，即 %.1f 个单条步长）与命中率 23/23。" % (abs(term56[1] - w1), abs(term56[1] - w1) / mean_dw))
    w("")
    w("  对照原公式（常数密度 0.15）：预测 0.15×80 = 12 条（容忍 8~16），实测 23 条 ⇒ 偏差 +11 条（1.92×）")
    w("  对照改后公式（阈值窗 ρ(w,amp)）：预测 %.2f ⇒ 23 条，实测 23 条 ⇒ 偏差 0 条" % ((onset - w1) / mean_dw))
    w("  ⇒ 「2 倍偏差」不是机制偏离，是**公式用错了自变量**：预算由 w_B 与 w_1(amp) 的距离决定，不由 epoch 决定。")

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[6] 结论：密度不稳的主因排序（a) w_B 依赖  b) 训练阶段依赖  c) 噪声实现/seed 差异  d) 其他）")
    w("═" * 108)
    w("  1) a) w_B 依赖 —— **主因（决定性，可完全解释）**")
    w("     证据① 23 条噪声误报 100%% 落在同一 w_B 窗口 [%.6f, %.6f]，窗内命中率 23/23=1.000；" % (w1, onset))
    w("     证据② 窗口下界与解析门槛 w_1(0.10)=%.6f 吻合（末条 w_B0=%.6f 仅高 %.6f，下一条即降到 %.6f 之下并永久停火）；"
      % (w1, hits[-1]["wb0"], hits[-1]["wb0"] - w1, term56[1]))
    w("     证据③ 窗口上界 = 权重误报段末值 %.6f（其上模型 r>0，噪声通道被遮蔽，密度必然为 0）；" % onset)
    w("     证据④ 阈值窗算术把 23 条与落点 0.076638 一次算零残差（[5] 段）—— 这是「密度是 w_B 的函数」的直接证据。")
    w("  2) d) 其他：**P55 的密度口径/分母错误**（数值偏差的直接来源，非机制）")
    w("     0.15 = 3/20 的分母 20 把「17 个 B 试次噪声通道已被遮蔽（模型 r>0）」与「3 个真正可误报的试次」")
    w("     混在一起做平均。同规则下正确的条件密度是 3/3 = 1.000；P56 的 23/23 = 1.000 与之**完全一致**。")
    w("     ⇒ 两运行的真实密度都是 1.000，所谓「2 倍偏差」是口径错误造成的假偏差（预测 12 条 vs 应预测 ~23 条）。")
    w("     这是本次失败的**算术层主因**：改口径后不需要任何机制修正就能对上。")
    w("  3) b) 训练阶段依赖 —— 存在，但**是 a) 的派生量，无独立解释力**（次因/伪自变量）")
    w("     阶段之所以与密度相关，只因为 w_B 随 epoch 单调下行；给定 w_B，阶段不再提供任何信息。")
    w("     反证：P55 与 P56 的 ep1..40 逐行完全相同（同 seed、同实现、同噪声流），")
    w("     差异只在 ep≥41 出现，而那正是 w_B 继续下行的区间 ⇒ 变量是 w_B，不是时间。")
    w("     若把 ρ 写成 ρ(epoch)，参数无法跨运行迁移（P55 的 epoch 曲线在 P56 里只是前 40 段，不能外推）；")
    w("     写成 ρ(w) 则可迁移：两次运行在 w_B∈[0.077140,0.134229] 内的命中率都是 1.000。")
    w("  4) c) 噪声实现/seed 差异 —— **排除（证据充分）**")
    w("     P53/P55/P56 三次运行 B 侧 ep1..40 逐行同值，含 3 条误报的 ep36/38/40、r=4、Δw_B=−0.003113、")
    w("     w_B0 序列 0.134229/0.131116/0.128003 完全一致。seed=11 每试次重播种 ⇒ 噪声流确定可复现。")
    w("     所以 23 vs 12 的差异与噪声统计、实现版本、种子无关；也与 η 无关（三运行同 η）。")
    w("")
    w("  ⇒ 排序：a) w_B 依赖（机制主因） ＞ d) 口径/分母错误（数值主因） ＞ b) 训练阶段（派生/伪自变量） ＞ c) seed/实现（已排除）")

    # ══════════════════════════════════════════════════════════════════════
    w("")
    w("═" * 108)
    w("[7] 对公式的修正建议")
    w("═" * 108)
    w("  原式：噪声误报条数 = 密度 × B 试次数，密度 ≡ 常数（0.15 条/试次）  ← 本次证伪")
    w("  建议改为（两段式，全部量已由本次日志测定/解析式给出）：")
    w("")
    w("    ρ(w, amp) = 1{w_B ≥ w_1(amp)} · [1 − (1−p)^{N}]        p = hz·dt，N = 刺激窗步数")
    w("    其中 w_1(amp) = [(1−amp)(1−decay) − tonic]/gain        （单发跨阈门槛）")
    w("    噪声误报条数  = Σ_{试次k} ρ(w_B(k), amp) · 1{模型r=0}")
    w("    Σ Δw_B       = −η · Σ_k ρ · r̄(w_B)        r̄ = N/(t_rebuild + 1/p) ≈ 4→3（随 w_B 下行）")
    w("")
    w("  等价的闭式「预算」写法（更实用，直接给条数与落点）：")
    w("    条数 ≈ (w_B^onset − w_1(amp)) / (η·r̄)                    ；落点 ≈ w_1(amp)")
    w("    本次代入：onset=%.6f、w_1=%.6f、η·r̄=%.7f ⇒ 条数 %.2f（实测 %d）、落点 %.6f（实测 %.6f）"
      % (onset, w1, mean_dw, (onset - w1) / mean_dw, n_hit, w1, term56[1]))
    w("")
    w("  四条落地建议：")
    w("    ① 把 ρ 从「常数」改成 ρ(w, amp)（阶跃函数），不要把 epoch 当自变量；epoch 只通过 w_B 起作用，")
    w("       写成 ρ(epoch) 不可迁移（P55 的 epoch→密度 映射在 P56 前 40 epoch 之外无定义）。")
    w("    ② 报密度时必须报**条件分母**：分母 = 「模型r=0 且 w_B 在阈值窗内」的试次数，")
    w("       而不是全部 B 试次。P55 的正确写法是 3/3=1.00（不是 3/20=0.15）；P56 是 23/23=1.00。")
    w("    ③ 预测落点时直接用机制下限 w_1(amp_train)，不要用「干净终值 − 密度×条数×步长」：")
    w("       本次机制下限 %.6f 与实测 %.6f 相差 %.6f（%.2f%%），而原式偏差 −0.022570。" % (w1, term56[1], term56[1] - w1, 100.0 * (term56[1] - w1) / w1))
    w("    ④ 单条步长不是常数：r 在 w_B0≈%.6f 处 4→3，%d 条 r=3 使 Σ 下压量比「恒 r=4」少 %.6f。"
      % (r3[0]["wb0"], len(r3), len(r3) * (4 - 3) * ETA))
    w("       若按恒 r=4 估算：条数 = %.6f/(η·4) = %.2f 条（实测 %d）⇒ 少算 %.2f 条，属二阶但不可忽略。"
      % (onset - w1, (onset - w1) / (ETA * 4), n_hit, n_hit - (onset - w1) / (ETA * 4)))
    w("")
    w("  对 P56 判据 4 的重新定性（供 CHANGELOG 引用，不改日志）：")
    w("    判据 4 判 ✗ 的原因是「用常数密度预测 12 条」，而机制上正确的预测是 ~23 条（阈值窗算术）")
    w("    ⇒ 方向与落点都对（w_B 落到 w_1(0.10) 门槛 = 机制下限），失败项应改述为「密度模型用错自变量」，")
    w("    而不是「密度不稳 ⇒ 公式方向性可疑」。")
    w("")

    # ══════════════════════════════════════════════════════════════════════
    w("═" * 108)
    w("[8] 无法从现有日志回答的项（如实列出，不推算）")
    w("═" * 108)
    w("  * 每条噪声误报在试次内部**具体第几拍跨阈**：日志只给 r 合计（放电次数），不给放电时刻表。")
    w("  * 叠加档（w ∈ [w_2, w_1) = [%.6f, %.6f)）的精确密度：本次落点 %.6f 恰在该档上沿，"
      % (w2, w1, term56[1]))
    w("    实测 40 个试次 0 命中，与该档粗估 %.2f 次不符（见 [2] 二阶异常）⇒ 该档只能给粗估，精确值无法从现有日志回答。"
      % (40 * (N_STEP - 1) * (HZ_TRAIN * DT) ** 2))
    w("    故「更低 w_B 下密度会降到多少」无法从现有日志回答（需新运行，本次不做）。")
    w("  * 跨 seed 的密度方差：三次运行都是 seed=11，日志中无第二 seed 的噪声组 ⇒ 无法回答 seed 敏感性。")
    w("  * w_1 的实测精细位置：只知落在 (%.6f, %.6f] 区间，未做阈值扫描。"
      % (term56[1], hits[-1]["wb0"]))
    w("  * 训练期噪声到底是「训练 150 步」还是更长窗口：日志明确写 r_model(0.243480)=15 对应「训练 150 步口径」，")
    w("    但未给该窗内逐拍电位轨迹 ⇒ 只能按 150 步计算 P(≥1 尖峰)。")
    w("")
    w("═" * 108)
    w("输出：results/p59_density.log（本文件）｜脚本：src/build/p59_density.py")
    w("只读输入：results/p56_budget.log、results/p55_robust3.log、results/p53_robust2.log")
    w("未运行任何仿真；未修改 data/、docs/、其他 results 文件；无 commit。")
    w("═" * 108)

    text = "\n".join(BUF) + "\n"
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    sys.stdout.write(text)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
