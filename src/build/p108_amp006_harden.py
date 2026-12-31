"""P108（7i）：APL 式饱和 OR 分流抑制 + 混合门重标定，将九模块+7桥 STRICT 零毛刺上限推至 amp=0.06

问题与物理根因（由 results/_p108_trace.txt 原生溯源定性）
--------------------------------------------------------------------
P107 体检发现，在 data/fly-data-diagloop（W_AND=0.079, W_MIX=0.45）上，amp=0.06 下出现 P92.F2 与
P97.D3 离窗毛刺（STRICT 0/3，FUNC 2/3）。本轮原生膜电位/突触溯源证实：
  - 所有毛刺步的原脑背景突触贡献 syn_b = 0.0000（bg = []），100% 源于纯两连击底噪极限；
  - 纯线性对称双腿 LIF AND 门受限于物理恒等式 v_ss(2) = 2*v_ss(1) - v_rest（v_rest=0.772332）：
    要抵御 amp=0.06 连续两连击（+0.06*(1+decay)=+0.10912），必须 v_ss(1) <= 0.89088（w <= 0.07163），
    但这会强制 v_ss(2) <= 1.00943，使双腿周期拉长至 24 拍（80 拍末窗仅 3 拍 < 4，且 D1→D2→D3 慢过 STM）。

加固方案（APL 式饱和 OR 分流抑制 + 混合门 0 增边重标定）
--------------------------------------------------------------------
从 data/fly-data-diagloop 复制建立 data/fly-data-diagloop-h2/：
  1. 混合门 0 增边重标定（4 条逻辑边 + 2 条脉冲边）：
     - P92.Fall←SC92, P93.Fall←SC93：0.079 → 0.050（单腿 v_ss=0.8551，两连击峰 0.9642 < 1.0；脉冲峰 1.0291）；
     - P99.G_P1←STM, P99.G_LTM←P1：0.079 → 0.060（单腿 v_ss=0.8716，两连击峰 0.9807 < 1.0），
       配对 REV→G_P1/G_LTM：0.45 → 0.52（单脉冲峰 0.9283，合击峰 1.0276 > 1.0）。
  2. APL 式饱和 OR 分流抑制（从 166,700 原脑孤立静默池招募 4 个中间神经元，+30 条边，打破线性上限）：
     - 原理：每模块 1 个饱和 OR 抑制中间神经元 INH（任一输入激活即饱和 1 拍/步，向该模块双腿 AND 门广播
       W_SHUNT = -0.090，同时将对应双腿 AND 入边抬升至 W_AND_SHUNT = 0.125）：
       * 0 腿激活（含 1_BLANK / 休眠模块）：INH=0，全静默零泄露；
       * 1 腿激活：净输入 0.125 - 0.090 = 0.035 → v_ss(1) = 0.8303（余量 0.1697，抗 amp=0.06 三连击及 amp=0.08 两连击）；
       * 2 腿激活：INH 饱和仍为 1，净输入 2*0.125 - 0.090 = 0.160 → v_ss(2) = 1.0371（与原 0.079 的 1.0338 等速）。
     - 覆盖 4 个含长驻单腿 AND 门的模块：
       * INH_P92（in: SA/SB/SC → out: F1/F2/F3，+6 边，重标定 6 边）
       * INH_P93（in: SA/SB/SC → out: F1/F2/F3，+6 边，重标定 6 边）
       * INH_P94（in: SY/SE2 → out: A2，+3 边，重标定 2 边）
       * INH_P97（in: SC1..3/NotE1..3/SE1..3 → out: D1..3/A1..3，+15 边，重标定 12 边）

验收矩阵（15 runs，STEPS=380，末窗 [300, 380)）
--------------------------------------------------------------------
  1. 1_BLANK                ：全脑 0 放电
  2. 2_LOOP5_ONLY_CLEAN     ：五模块基线，idle4+INH_P92=0，STRICT PASS
  3. 3_ALL9_HEALTHY_CLEAN   ：九模块满载并发，9/9 STRICT PASS 且 zero_shift=True
  4. 4_ALL9_FAULT_FIX_CLEAN ：SA93 故障拦截 → t=150 修复解锁，indep4_fail=[]
  5. 5_ALL9_AMP004 × 5      ：amp=0.04, seeds=[11,22,33,44,55] → 5/5 STRICT PASS
  6. 6_ALL9_AMP006 × 5      ：amp=0.06, seeds=[11,22,33,44,55] → 硬门验收 5/5 STRICT PASS（全零毛刺）
  7. 7_ALL9_AMP008 × 1      ：amp=0.08, seed=11 边界探针（非硬门，记录新上限）

日志写入 results/p108_stdout.txt。
"""
from __future__ import annotations

import gc
import hashlib
import os
import shutil
import sys
import time

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DSRC = os.path.join(ROOT, "data", "fly-data-diagloop")
DDST = os.path.join(ROOT, "data", "fly-data-diagloop-h2")
LOG_PATH = os.path.join(ROOT, "results", "p108_stdout.txt")

from src.build.p107_all9_diagloop_stress import (
    E, I_LIST, STEPS, LATE_T, LATE_N, NOISE_HZ, T_FIX_SA,
    W_AND, W_MIX, W_OR, EXPECTED_NNZ as SRC_NNZ, EXPECTED_MD5 as SRC_MD5,
    read_W, find_all_9_modules,
    build_loop5_only_sched, build_all9_diagloop_sched,
    run_sched, cnt_win, first_t, eval_indep4, eval_loop5_healthy, eval_all9_healthy,
)

W_FALL_NEW = 0.050
W_P99_AND_NEW = 0.060
W_P99_MIX_NEW = 0.520
W_AND_SHUNT = 0.125
W_SHUNT_INH = -0.090

SEEDS_5 = [11, 22, 33, 44, 55]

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


def log(s=""):
    print(s, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(s + "\n")
        _LOG_FH.flush()


def hr(ch="-", n=112):
    log(ch * n)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_W(dir_path, W):
    p = os.path.join(dir_path, "weights.npz")
    sparse.save_npz(p, W.tocsr(), compressed=False)
    return os.path.getsize(p)


def load_fb(dir_path):
    os.environ["FLY_DATA"] = dir_path
    for m in [x for x in list(sys.modules) if x.startswith("flybrain")]:
        del sys.modules[m]
    gc.collect()
    t0 = time.time()
    import flybrain
    fb = flybrain.FlyBrain(device="cpu")
    fb.noise_amp = 0.0
    fb.noise_hz = 0.0
    log(f"  加载 {os.path.basename(dir_path)} 用时 {time.time() - t0:.2f}s  n={fb.n:,}  nnz={fb.weights.size:,}")
    return fb


def pick_isolated_interneurons(W0, forbidden, count=4):
    """从原生果蝇脑招募完全孤立（in_deg=0 且 out_deg=0）的静默神经元作为 APL 分流抑制节点。"""
    n = W0.shape[0]
    W_csc = W0.tocsc()
    in_deg = np.diff(W0.indptr)
    out_deg = np.diff(W_csc.indptr)
    cands = [int(i) for i in range(n) if in_deg[i] == 0 and out_deg[i] == 0 and i not in forbidden]
    if len(cands) < count:
        # 退化兜底：优先选 out_deg == 0 且 in_deg 最小者
        rem = [
            (int(out_deg[i]), int(in_deg[i]), int(i))
            for i in range(n)
            if i not in forbidden and i not in cands
        ]
        rem.sort()
        cands.extend(x[2] for x in rem[: count - len(cands)])
    picked = cands[:count]
    for p in picked:
        assert int(in_deg[p]) == 0 and int(out_deg[p]) == 0, f"节点 {p} 非完全孤立"
    return picked


def build_h2_weights(W0, groups, maps):
    """构建 data/fly-data-diagloop-h2 权重矩阵。"""
    W_lil = W0.tolil(copy=True)
    all9 = set().union(*groups.values())
    chain = set(E) | set(I_LIST)
    forbidden = all9 | chain

    inh_p92, inh_p93, inh_p94, inh_p97 = pick_isolated_interneurons(W0, forbidden, count=4)
    inh_map = {"P92": inh_p92, "P93": inh_p93, "P94": inh_p94, "P97": inh_p97}

    # 1. 混合门 0 增边重标定
    p92, p93, p94, p97, p99 = maps["P92"], maps["P93"], maps["P94"], maps["P97"], maps["P99"]
    n_fall, n_p99_and, n_p99_mix = 0, 0, 0

    for post, pre in [(p92["Fall"], p92["SC"]), (p93["Fall"], p93["SC"])]:
        assert abs(float(W_lil[post, pre]) - W_AND) < 1e-6
        W_lil[post, pre] = np.float32(W_FALL_NEW)
        n_fall += 1

    for post, pre in [(p99["G_P1"], p99["STM"]), (p99["G_LTM"], p99["P1"])]:
        assert abs(float(W_lil[post, pre]) - W_AND) < 1e-6
        W_lil[post, pre] = np.float32(W_P99_AND_NEW)
        n_p99_and += 1

    for post in (p99["G_P1"], p99["G_LTM"]):
        pre = p99["REV"]
        assert abs(float(W_lil[post, pre]) - W_MIX) < 1e-6
        W_lil[post, pre] = np.float32(W_P99_MIX_NEW)
        n_p99_mix += 1

    # 2. APL 式饱和 OR 分流抑制（4 个模块）
    shunt_specs = [
        (
            "P92", inh_p92,
            [p92["SA"], p92["SB"], p92["SC"]],
            [p92["F1"], p92["F2"], p92["F3"]],
        ),
        (
            "P93", inh_p93,
            [p93["SA"], p93["SB"], p93["SC"]],
            [p93["F1"], p93["F2"], p93["F3"]],
        ),
        (
            "P94", inh_p94,
            [p94["SY"], p94["SE2"]],
            [p94["A2"]],
        ),
        (
            "P97", inh_p97,
            [
                p97["SC1"], p97["SC2"], p97["SC3"],
                p97["NotE1"], p97["NotE2"], p97["NotE3"],
                p97["SE1"], p97["SE2"], p97["SE3"],
            ],
            [p97["D1"], p97["D2"], p97["D3"], p97["A1"], p97["A2"], p97["A3"]],
        ),
    ]

    n_added = 0
    n_recal = 0
    for mod, inh_n, drivers, targets in shunt_specs:
        for d in drivers:
            assert float(W_lil[inh_n, d]) == 0.0
            W_lil[inh_n, d] = np.float32(W_OR)
            n_added += 1
        for tgt in targets:
            assert float(W_lil[tgt, inh_n]) == 0.0
            W_lil[tgt, inh_n] = np.float32(W_SHUNT_INH)
            n_added += 1
            # 将目标节点的 2 条设计 W_AND 入边抬升至 W_AND_SHUNT
            a, b = int(W0.indptr[tgt]), int(W0.indptr[tgt + 1])
            hit = 0
            for k in range(a, b):
                pre = int(W0.indices[k])
                if pre in all9 and abs(float(W0.data[k]) - W_AND) < 1e-6:
                    W_lil[tgt, pre] = np.float32(W_AND_SHUNT)
                    hit += 1
                    n_recal += 1
            assert hit == 2, f"{mod} target {tgt} 预期 2 条 W_AND 边，实际 {hit}"

    W1 = W_lil.tocsr()
    W1.sum_duplicates()
    W1.sort_indices()
    stats = {
        "inh_map": inh_map,
        "n_fall": n_fall,
        "n_p99_and": n_p99_and,
        "n_p99_mix": n_p99_mix,
        "n_recal": n_recal,
        "n_added": n_added,
    }
    return W1, stats


def eval_fault_fix(res, maps):
    """评估 4_ALL9_FAULT_FIX_CLEAN（与 P107 同口径）。"""
    p93, p94 = maps["P93"], maps["P94"]
    tm = res["times"]
    f1_pre = cnt_win(tm[p93["F1"]], 0, T_FIX_SA)
    oth_pre = (
        cnt_win(tm[p93["F2"]], 0, T_FIX_SA)
        + cnt_win(tm[p93["F3"]], 0, T_FIX_SA)
        + cnt_win(tm[p93["Fall"]], 0, T_FIX_SA)
    )
    se2_pre = cnt_win(tm[p94["SE2"]], 0, T_FIX_SA)
    a2_pre = cnt_win(tm[p94["A2"]], 0, T_FIX_SA)
    fall_f = first_t(tm[p93["Fall"]])
    se2_f = first_t(tm[p94["SE2"]])
    a2_late = cnt_win(tm[p94["A2"]], LATE_T, STEPS)
    s4, _, _ = eval_indep4(res, maps)
    indep4_fail = [k for k, v in s4.items() if not v]
    ok = (
        f1_pre >= 2 and oth_pre == 0 and se2_pre == 0 and a2_pre == 0
        and fall_f is not None and fall_f > T_FIX_SA
        and se2_f is not None and se2_f > fall_f
        and a2_late >= 4
        and len(indep4_fail) == 0
    )
    info = dict(
        f1_pre=f1_pre, oth_pre=oth_pre, se2_pre=se2_pre, a2_pre=a2_pre,
        fall_f=fall_f, se2_f=se2_f, a2_late=a2_late, indep4_fail=indep4_fail,
    )
    return ok, info


def main():
    open_log()
    t_all = time.time()
    hr("=")
    log("P108（7i）：APL 式饱和 OR 分流抑制 + 混合门重标定（data/fly-data-diagloop-h2）")
    log(f"源: {DSRC}")
    log(f"目标: {DDST}")
    hr("=")

    # 1. 校验源权重 & 复制 & 构建 h2
    src_md5 = md5_file(os.path.join(DSRC, "weights.npz"))
    assert src_md5 == SRC_MD5, f"源 md5 不匹配: {src_md5} != {SRC_MD5}"
    W0 = read_W(DSRC)
    assert W0.nnz == SRC_NNZ, f"源 nnz 不匹配: {W0.nnz} != {SRC_NNZ}"
    groups, maps = find_all_9_modules(W0)
    all9 = set().union(*groups.values())

    if os.path.exists(DDST):
        shutil.rmtree(DDST)
    shutil.copytree(DSRC, DDST)

    W1, st = build_h2_weights(W0, groups, maps)
    expected_nnz = SRC_NNZ + st["n_added"]
    assert W1.nnz == expected_nnz, f"目标 nnz 不匹配: {W1.nnz} != {expected_nnz}"
    sz = save_W(DDST, W1)
    md5_1 = md5_file(os.path.join(DDST, "weights.npz"))

    log("[1/4] 权重构建完成：")
    log(f"      混合门 0 增边重标定: Fall←SC={st['n_fall']} (0.079→{W_FALL_NEW}), "
        f"P99_AND={st['n_p99_and']} (0.079→{W_P99_AND_NEW}), P99_MIX={st['n_p99_mix']} (0.45→{W_P99_MIX_NEW})")
    log(f"      APL 饱和 OR 分流抑制: INH={st['inh_map']} (+{st['n_added']} 边, 重标定 {st['n_recal']} 条 W_AND→{W_AND_SHUNT}, W_INH={W_SHUNT_INH})")
    log(f"      nnz={W1.nnz:,} (源 {SRC_NNZ:,} + {st['n_added']})  size={sz:,}B  md5={md5_1}")
    del W0, W1
    gc.collect()

    # 2. 加载 h2 并准备监控集
    fb = load_fb(DDST)
    inh_nodes = set(st["inh_map"].values())
    idle4_set = (
        groups["P90"] | groups["P91"] | groups["P92"] | groups["P95"]
        | {st["inh_map"]["P92"]}
    )
    watch = sorted(all9 | inh_nodes)

    sched_loop5 = build_loop5_only_sched(maps)
    sched_all9 = build_all9_diagloop_sched(maps, sa93_init=True, with_stm=True, with_retry2=True)
    sched_fault = build_all9_diagloop_sched(
        maps, sa93_init=False, with_stm=False, with_retry2=False, fix_sa_at=T_FIX_SA
    )

    all_ok = True

    # 3. Clean 4 项基线
    hr()
    log("[2/4] Clean 4 项基线（amp=0.00, seed=11）:")
    r_blk = run_sched(fb, {}, watch, set(), 0.0, 0.0, 11)
    ok_blk = (r_blk["total"] == 0)
    all_ok &= ok_blk
    log(f"  - {'1_BLANK':24s} | {'PASS' if ok_blk else 'FAIL':6s} | {r_blk['dt']:.2f}s | total={r_blk['total']}")

    r_l5 = run_sched(fb, sched_loop5, watch, idle4_set, 0.0, 0.0, 11)
    s_l5, f_l5, inf_l5 = eval_loop5_healthy(r_l5, maps)
    ok_l5 = s_l5 and (r_l5["idle"] == 0)
    all_ok &= ok_l5
    log(
        f"  - {'2_LOOP5_ONLY_CLEAN':24s} | {'PASS' if ok_l5 else 'FAIL':6s} | {r_l5['dt']:.2f}s | "
        f"D3={inf_l5['D3']} SC93={inf_l5['SC93']} Fall={inf_l5['Fall']} SE2_94={inf_l5['SE2_94']} "
        f"LTM={inf_l5['LTM']} SE2_97={inf_l5['SE2_97']} A2_94={inf_l5['A2_94_mid']}/{inf_l5['A2_94_post']} "
        f"A2_97={inf_l5['A2_97_late']} idle4={r_l5['idle']}"
    )

    r_a9 = run_sched(fb, sched_all9, watch, set(), 0.0, 0.0, 11)
    s_a9, f_a9, sf_a9, ff_a9, inf_a9, gl_a9 = eval_all9_healthy(r_a9, maps)
    zero_shift = all(
        inf_a9[k] == inf_l5[k]
        for k in ("D3", "SC93", "Fall", "SE2_94", "LTM", "SE2_97", "A2_94_mid", "A2_94_post", "A2_97_late")
    )
    ok_a9 = s_a9 and zero_shift
    all_ok &= ok_a9
    log(
        f"  - {'3_ALL9_HEALTHY_CLEAN':24s} | {'PASS' if ok_a9 else 'FAIL':6s} | {r_a9['dt']:.2f}s | "
        f"D3={inf_a9['D3']} Fall={inf_a9['Fall']} LTM={inf_a9['LTM']} A2_97={inf_a9['A2_97_late']} "
        f"zero_shift={zero_shift} fail={sf_a9}"
    )

    r_flt = run_sched(fb, sched_fault, watch, set(), 0.0, 0.0, 11)
    ok_flt, inf_flt = eval_fault_fix(r_flt, maps)
    all_ok &= ok_flt
    log(
        f"  - {'4_ALL9_FAULT_FIX_CLEAN':24s} | {'PASS' if ok_flt else 'FAIL':6s} | {r_flt['dt']:.2f}s | "
        f"pre(F1={inf_flt['f1_pre']},oth={inf_flt['oth_pre']},SE2={inf_flt['se2_pre']},A2={inf_flt['a2_pre']}) "
        f"post(Fall={inf_flt['fall_f']},SE2={inf_flt['se2_f']},A2={inf_flt['a2_late']}) indep4_fail={inf_flt['indep4_fail']}"
    )

    # 4. 跨 5 seed amp=0.04 与 amp=0.06 硬门验收
    hr()
    log("[3/4] 跨 5 seed 噪声验收（noise_hz=1.2，seeds=[11,22,33,44,55]）:")
    for amp_label, amp_val, required in [("5_ALL9_AMP004", 0.04, True), ("6_ALL9_AMP006", 0.06, True)]:
        s_cnt, f_cnt = 0, 0
        for sd in SEEDS_5:
            rn = run_sched(fb, sched_all9, watch, set(), amp_val, NOISE_HZ, sd)
            sn, fn, sfn, ffn, infn, gln = eval_all9_healthy(rn, maps)
            s_cnt += int(sn)
            f_cnt += int(fn)
            if required:
                all_ok &= sn
            log(
                f"  - {amp_label}_S{sd:<10d} | S={'PASS' if sn else 'FAIL'} F={'PASS' if fn else 'FAIL'} | "
                f"{rn['dt']:.2f}s | D3={infn['D3']} Fall={infn['Fall']} LTM={infn['LTM']} "
                f"A2_94={infn['A2_94_mid']}/{infn['A2_94_post']} A2_97={infn['A2_97_late']} "
                f"gl={gln['p92_off']}/{gln['d3_extra']} sf={sfn}"
            )
        log(f"    >> {amp_label} 汇总: STRICT={s_cnt}/5  FUNC={f_cnt}/5")

    # 5. amp=0.08 边界探针（非硬门）
    hr()
    log("[4/4] 边界探针（amp=0.08, seed=11，非硬门）:")
    r8 = run_sched(fb, sched_all9, watch, set(), 0.08, NOISE_HZ, 11)
    s8, f8, sf8, ff8, inf8, gl8 = eval_all9_healthy(r8, maps)
    log(
        f"  - {'7_ALL9_AMP008_S11':24s} | S={'PASS' if s8 else 'FAIL'} F={'PASS' if f8 else 'FAIL'} | "
        f"{r8['dt']:.2f}s | D3={inf8['D3']} Fall={inf8['Fall']} LTM={inf8['LTM']} "
        f"A2_94={inf8['A2_94_mid']}/{inf8['A2_94_post']} A2_97={inf8['A2_97_late']} "
        f"gl={gl8['p92_off']}/{gl8['d3_extra']} sf={sf8}"
    )

    md5_2 = md5_file(os.path.join(DDST, "weights.npz"))
    md5_ok = (md5_1 == md5_2)
    all_ok &= md5_ok

    hr("=")
    log(f"冻结权重校验: nnz={expected_nnz:,}  md5_1={md5_1}  md5_2={md5_2}  {'PASS' if md5_ok else 'FAIL'}")
    log(f"总耗时: {time.time() - t_all:.1f}s")
    log(f"P108（7i）总验收: {'ALL PASS ✓' if all_ok else 'FAIL ✗'}")
    hr("=")
    close_log()
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
