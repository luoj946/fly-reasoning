"""v0.10 外部不可控随机基准：三臂概率反转学习（PRL-3, p=0.80/0.20）与经典算法对照。

严格遵循「笨感官 + 笨执行器（Dumb Sensor / Dumb Actuator）」与零规则纯神经原则：
- 外部环境 `PRL3Env` 预先/独立采样随机伯努利奖惩序列（3 臂 × 3 块 × 40 试次 = 120 试次，
  在第 40 试次与第 80 试次静默反转最优臂，无任何外部提示）。
- `PRL3EnvBridge` 仅机械执行：
    1. 试次开始：写入中性线索 `P90.Sel0_S`（对三臂完全对称）；
    2. 运动解码：监听 `P93.SA / P93.SB / P93.SC` 脉冲并立即清空 `P90.Sel0_R` 与对应运动槽；
    3. 随机回执：
       - 若奖赏 r=1：写入 `P92.SelA_S/B_S/C_S` 触发冻结脑 `P92.Fall`（PAM DA_pos），随后复位；
       - 若惩罚 r=0：写入 `P95.Sel1_S` + `P95.ZD` 触发冻结脑 `P95.W & P95.S1`（PPL1 DA_neg），随后复位。
- 同文件内置 4 个标准外部对照基线（在同一锁定随机奖惩矩阵上评估，零信息泄漏）：
    1. `RandomBaseline`（随机 33.3%）
    2. `WSLSBaseline`（Win-Stay-Lose-Shift）
    3. `QLearningBaseline`（标准表格 Q-Learning + Softmax）
    4. `BayesianHMMOracle`（已知 p_high/p_low 与反转率 h 的贝叶斯隐马尔可夫理论上界）
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.runtime.primitive_router import PrimitiveISA, add_write


class PRL3Env:
    """标准三臂概率反转学习环境（默认 120 试次 = 3 块 × 40 试次，p_high=0.80, p_low=0.20）。

    为确保大脑与所有外部基线在完全一致的随机实现上公平对比，内部预先生成 `(n_trials, 3)`
    的独立伯努利奖赏矩阵 `reward_matrix[trial, arm] ∈ {0, 1}`。
    """

    ARMS = ("A", "B", "C")

    def __init__(
        self,
        n_trials: int = 120,
        block_len: int = 40,
        p_high: float = 0.80,
        p_low: float = 0.20,
        arm_seq: Tuple[int, ...] = (0, 1, 2),
        seed: int = 0,
    ):
        self.n_trials = int(n_trials)
        self.block_len = int(block_len)
        self.p_high = float(p_high)
        self.p_low = float(p_low)
        self.arm_seq = tuple(int(a) for a in arm_seq)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self.best_arms = np.array(
            [self.arm_seq[(i // self.block_len) % len(self.arm_seq)] for i in range(self.n_trials)],
            dtype=np.int64,
        )
        probs = np.full((self.n_trials, 3), self.p_low, dtype=np.float64)
        for i in range(self.n_trials):
            probs[i, self.best_arms[i]] = self.p_high
        self.reward_matrix = (rng.random((self.n_trials, 3)) < probs).astype(np.int64)
        self.reset()

    def reset(self) -> None:
        self.trial_idx = 0
        self.history: List[Dict[str, Any]] = []
        self.done = False
        self.all_done = False

    def step(self, arm: int, t: int = 0) -> Dict[str, Any]:
        if self.done:
            return {"done": True}
        a = int(arm)
        best = int(self.best_arms[self.trial_idx])
        r = int(self.reward_matrix[self.trial_idx, a])
        rec = {
            "trial": int(self.trial_idx),
            "t": int(t),
            "arm": a,
            "best_arm": best,
            "is_optimal": bool(a == best),
            "reward": r,
            "block": int(self.trial_idx // self.block_len),
        }
        self.history.append(rec)
        self.trial_idx += 1
        if self.trial_idx >= self.n_trials:
            self.done = True
            self.all_done = True
        return rec

    def metrics(self) -> Dict[str, Any]:
        n = len(self.history)
        if n == 0:
            return {
                "completed_trials": 0,
                "target_trials": self.n_trials,
                "optimal_rate": 0.0,
                "reward_rate": 0.0,
                "post_rev_recovery_15": 0.0,
                "noise_switch_rate": 0.0,
                "noise_punish_events": 0,
            }
        opt = np.array([1.0 if h["is_optimal"] else 0.0 for h in self.history], dtype=np.float64)
        rew = np.array([float(h["reward"]) for h in self.history], dtype=np.float64)

        # 反转后 15 试次恢复率（跨所有静默反转点）
        rev_pts = [b * self.block_len for b in range(1, (self.n_trials + self.block_len - 1) // self.block_len)]
        post_rev_vals = []
        for rp in rev_pts:
            if rp + 15 <= n:
                post_rev_vals.append(float(np.mean(opt[rp : rp + 15])))
        post_rev = float(np.mean(post_rev_vals)) if post_rev_vals else 0.0

        # 噪声误惩罚切换率：当智能体选了真实最优臂却遭遇 20% 概率误惩罚（r=0）后，下一试次立刻切换的比例
        noise_events = 0
        noise_switches = 0
        for i in range(n - 1):
            if self.history[i]["is_optimal"] and self.history[i]["reward"] == 0:
                # 排除块边界反转点前最后一拍
                if self.history[i + 1]["best_arm"] == self.history[i]["best_arm"]:
                    noise_events += 1
                    if self.history[i + 1]["arm"] != self.history[i]["arm"]:
                        noise_switches += 1
        noise_sw = float(noise_switches / noise_events) if noise_events > 0 else 0.0

        return {
            "completed_trials": n,
            "target_trials": self.n_trials,
            "optimal_rate": round(float(np.mean(opt)), 4),
            "reward_rate": round(float(np.mean(rew)), 4),
            "post_rev_recovery_15": round(post_rev, 4),
            "noise_switch_rate": round(noise_sw, 4),
            "noise_punish_events": noise_events,
        }


class PRL3EnvBridge:
    """将 PRL3Env 挂载到零规则 166k FlyBrain 的非侵入闭环桥接器。"""

    MOTOR_SPECS: Tuple[Tuple[int, str, int, int, Tuple[str, ...]], ...] = (
        (0, "P93.SA", 3, 14, ("P93.SelA_R",)),
        (1, "P93.SB", 3, 14, ("P93.SelB_R",)),
        (2, "P93.SC", 3, 14, ("P93.SelC_R",)),
    )

    def __init__(
        self,
        env: PRL3Env,
        t_init: int = 10,
        fb_delay: int = 3,
        fb_clear_delay: int = 20,
        next_trial_delay: int = 30,
    ):
        self.env = env
        self.t_init = int(t_init)
        self.fb_delay = int(fb_delay)
        self.fb_clear_delay = int(fb_clear_delay)
        self.next_trial_delay = int(next_trial_delay)

        self._isa: Optional[PrimitiveISA] = None
        self._steps: int = 0
        self._motor_ids: Dict[int, int] = {}
        self._watch_ids: Set[int] = set()
        self._spike_hist: Dict[int, List[int]] = defaultdict(list)
        self._trial_active: bool = False
        self._decode_mute_until: int = 0
        self._pending_next_trial_t: Optional[int] = None

    def reset(self, isa: PrimitiveISA, steps: int, dyn_sched: Dict[int, set]) -> None:
        self._isa = isa
        self._steps = int(steps)
        self.env.reset()
        self._motor_ids = {arm: isa.node(sym) for arm, sym, _, _, _ in self.MOTOR_SPECS}
        self._watch_ids = set(self._motor_ids.values())
        self._spike_hist = defaultdict(list)
        self._trial_active = False
        self._decode_mute_until = self.t_init + 4
        self._pending_next_trial_t = self.t_init

    def _cnt_recent(self, nid: int, t: int, win: int) -> int:
        ts = self._spike_hist.get(nid)
        if not ts:
            return 0
        lo = t - win + 1
        c = 0
        for x in reversed(ts):
            if x >= lo:
                c += 1
            else:
                break
        return c

    def _start_trial(self, t: int, dyn_sched: Dict[int, set], steps: int) -> None:
        assert self._isa is not None
        add_write(dyn_sched, t, "V1", [self._isa.node("P90.Sel0_S")], steps)
        self._trial_active = True
        self._decode_mute_until = t + 4

    def on_step(self, t: int, fired_ids: np.ndarray, dyn_sched: Dict[int, set], steps: int) -> None:
        assert self._isa is not None
        for n in fired_ids:
            ni = int(n)
            if ni in self._watch_ids:
                self._spike_hist[ni].append(t)

        if self.env.done:
            return

        if self._pending_next_trial_t is not None and t >= self._pending_next_trial_t:
            self._pending_next_trial_t = None
            self._start_trial(t + 1, dyn_sched, steps)
            return

        if (not self._trial_active) or t < self._decode_mute_until:
            return

        # 检查是否有任一运动通道达到阈值；若同拍多通道达标，按最近峰值数/对称随机打破平局
        hits: List[Tuple[int, int, Tuple[str, ...]]] = []
        for arm, _, min_spk, win, rst_syms in self.MOTOR_SPECS:
            cnt = self._cnt_recent(self._motor_ids[arm], t, win)
            if cnt >= min_spk:
                hits.append((cnt, arm, rst_syms))
        if not hits:
            return
        hits.sort(key=lambda x: x[0], reverse=True)
        _, chosen_arm, _ = hits[0]

        # 结束本试次选择阶段，立即复位 P90.S0 与全部 P93 运动槽
        self._trial_active = False
        add_write(
            dyn_sched,
            t + 1,
            "V4",
            self._isa.nodes(["P90.Sel0_R", "P93.SelA_R", "P93.SelB_R", "P93.SelC_R"]),
            steps,
        )

        rec = self.env.step(chosen_arm, t=t)
        t_fb = t + self.fb_delay
        t_clr = t_fb + self.fb_clear_delay

        if rec["reward"] == 1:
            # 奖赏 / 惩罚豁免 -> 触发冻结脑 P92.Fall (PAM DA_pos)
            add_write(dyn_sched, t_fb, "V1", self._isa.nodes(["P92.SelA_S", "P92.SelB_S", "P92.SelC_S"]), steps)
            add_write(dyn_sched, t_clr, "V4", self._isa.nodes(["P92.SelA_R", "P92.SelB_R", "P92.SelC_R"]), steps)
        else:
            # 惩罚 / 无奖赏 -> 触发冻结脑 P95.W & P95.S1 (PPL1 DA_neg)
            add_write(dyn_sched, t_fb, "V1", [self._isa.node("P95.Sel1_S")], steps)
            t_zd = t_fb + 10
            if 0 <= t_zd < steps:
                dyn_sched.setdefault(t_zd, set()).add(self._isa.node("P95.ZD"))
            add_write(dyn_sched, t_clr + 4, "V4", [self._isa.node("P95.Sel1_R")], steps)

        if not self.env.done:
            self._pending_next_trial_t = t + self.next_trial_delay

    def finalize_events(self) -> List[Dict[str, Any]]:
        return list(self.env.history)


# ────────────────────────────────────────────────────────── 外部经典对照基线
def eval_external_baselines(env_template: PRL3Env, algo_seed: int = 0) -> Dict[str, Dict[str, Any]]:
    """在与 166k 大脑完全相同的锁定 reward_matrix 上评估 4 个经典外部算法基线。"""
    def clone_env() -> PRL3Env:
        e = PRL3Env(
            n_trials=env_template.n_trials,
            block_len=env_template.block_len,
            p_high=env_template.p_high,
            p_low=env_template.p_low,
            arm_seq=env_template.arm_seq,
            seed=env_template.seed,
        )
        return e

    # 1. Random
    e_rnd = clone_env()
    rng = np.random.default_rng(algo_seed + 101)
    for _ in range(e_rnd.n_trials):
        e_rnd.step(int(rng.integers(0, 3)))

    # 2. Win-Stay-Lose-Shift (WSLS)
    e_wsls = clone_env()
    rng = np.random.default_rng(algo_seed + 202)
    cur = int(rng.integers(0, 3))
    for _ in range(e_wsls.n_trials):
        rec = e_wsls.step(cur)
        if rec["reward"] == 0:
            others = [a for a in (0, 1, 2) if a != cur]
            cur = int(others[int(rng.integers(0, 2))])

    # 3. Standard Q-Learning (alpha=0.35, beta=6.0)
    e_q = clone_env()
    rng = np.random.default_rng(algo_seed + 303)
    q = np.full(3, 0.5, dtype=np.float64)
    alpha, beta = 0.35, 6.0
    for _ in range(e_q.n_trials):
        logits = beta * (q - np.max(q))
        probs = np.exp(logits) / np.sum(np.exp(logits))
        a = int(rng.choice(3, p=probs))
        rec = e_q.step(a)
        q[a] += alpha * (float(rec["reward"]) - q[a])

    # 4. Bayesian HMM Oracle (knows p_high, p_low, and block hazard h = 1 / block_len)
    e_hmm = clone_env()
    rng = np.random.default_rng(algo_seed + 404)
    bel = np.full(3, 1.0 / 3.0, dtype=np.float64)
    h = 1.0 / float(e_hmm.block_len)
    p_hi, p_lo = e_hmm.p_high, e_hmm.p_low
    for _ in range(e_hmm.n_trials):
        # 选后验最优臂（平局随机）
        m = np.max(bel)
        best_cands = [i for i in range(3) if abs(bel[i] - m) < 1e-12]
        a = int(best_cands[int(rng.integers(0, len(best_cands)))])
        rec = e_hmm.step(a)
        r = rec["reward"]
        like = np.array([
            (p_hi if r == 1 else 1.0 - p_hi) if s == a else (p_lo if r == 1 else 1.0 - p_lo)
            for s in range(3)
        ], dtype=np.float64)
        bel = bel * like
        bel /= np.sum(bel)
        # 状态转移先验预测
        bel = (1.0 - h) * bel + (h / 2.0) * (1.0 - bel)
        bel /= np.sum(bel)

    return {
        "Random": e_rnd.metrics(),
        "WSLS": e_wsls.metrics(),
        "QLearning": e_q.metrics(),
        "BayesianHMMOracle": e_hmm.metrics(),
    }


# ────────────────────────────────────────────────────────── v0.11 非平稳波动率切换环境
class PRL3VolEnv(PRL3Env):
    """非平稳波动率切换三臂概率反转学习环境（p=0.75/0.25，稳态 60 试次 + 高波动 6×15=90 试次）。"""

    def __init__(
        self,
        mode: str = "SV",
        p_high: float = 0.75,
        p_low: float = 0.25,
        seed: int = 0,
    ):
        assert mode in ("SV", "VS")
        self.mode = mode
        self.n_trials = 150
        self.block_len = 15
        self.p_high = float(p_high)
        self.p_low = float(p_low)
        self.arm_seq = (0, 1, 2)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        blocks = ([60] + [15] * 6) if mode == "SV" else ([15] * 6 + [60])
        arms: List[int] = []
        cur = int(rng.integers(0, 3))
        for bl in blocks:
            arms.extend([cur] * bl)
            others = [a for a in (0, 1, 2) if a != cur]
            cur = int(others[int(rng.integers(0, 2))])
        self.best_arms = np.array(arms, dtype=np.int64)
        self.stable_mask = (
            (np.arange(self.n_trials) < 60) if mode == "SV" else (np.arange(self.n_trials) >= 90)
        )
        probs = np.full((self.n_trials, 3), self.p_low, dtype=np.float64)
        probs[np.arange(self.n_trials), self.best_arms] = self.p_high
        self.reward_matrix = (rng.random((self.n_trials, 3)) < probs).astype(np.int64)
        self.reset()

    def metrics(self) -> Dict[str, Any]:
        n = len(self.history)
        if n == 0:
            return {
                "completed_trials": 0,
                "target_trials": self.n_trials,
                "optimal_rate": 0.0,
                "stable_opt": 0.0,
                "volatile_opt": 0.0,
                "reward_rate": 0.0,
                "noise_switch_rate": 0.0,
            }
        opt = np.array([1.0 if h["is_optimal"] else 0.0 for h in self.history], dtype=np.float64)
        rew = np.array([float(h["reward"]) for h in self.history], dtype=np.float64)
        sm = self.stable_mask[:n]
        vm = ~sm
        noise_events, noise_switches = 0, 0
        for i in range(n - 1):
            if self.history[i]["is_optimal"] and self.history[i]["reward"] == 0:
                if self.history[i + 1]["best_arm"] == self.history[i]["best_arm"]:
                    noise_events += 1
                    if self.history[i + 1]["arm"] != self.history[i]["arm"]:
                        noise_switches += 1
        return {
            "completed_trials": n,
            "target_trials": self.n_trials,
            "optimal_rate": round(float(np.mean(opt)), 4),
            "stable_opt": round(float(np.mean(opt[sm])) if np.any(sm) else 0.0, 4),
            "volatile_opt": round(float(np.mean(opt[vm])) if np.any(vm) else 0.0, 4),
            "reward_rate": round(float(np.mean(rew)), 4),
            "noise_switch_rate": round(float(noise_switches / noise_events) if noise_events > 0 else 0.0, 4),
        }


def eval_vol_external_baselines(env_template: PRL3VolEnv, algo_seed: int = 0) -> Dict[str, Dict[str, Any]]:
    """在与 166k 大脑完全相同的锁定波动率奖惩矩阵上评估 WSLS / Q(slow/mid/fast) / 分层贝叶斯波动率上界。"""
    def clone() -> PRL3VolEnv:
        return PRL3VolEnv(
            mode=env_template.mode,
            p_high=env_template.p_high,
            p_low=env_template.p_low,
            seed=env_template.seed,
        )

    out: Dict[str, Dict[str, Any]] = {}

    # 1. WSLS
    e_w = clone()
    rng = np.random.default_rng(algo_seed + 101)
    cur = int(rng.integers(0, 3))
    for _ in range(e_w.n_trials):
        rec = e_w.step(cur)
        if rec["reward"] == 0:
            others = [a for a in (0, 1, 2) if a != cur]
            cur = int(others[int(rng.integers(0, 2))])
    out["WSLS"] = e_w.metrics()

    # 2. Q-Learning (Slow 0.20 / Mid 0.35 / Fast 0.65)
    for name, alpha in (("Q_Slow_020", 0.20), ("Q_Mid_035", 0.35), ("Q_Fast_065", 0.65)):
        e_q = clone()
        rng = np.random.default_rng(algo_seed + 202)
        q = np.full(3, 0.5, dtype=np.float64)
        for _ in range(e_q.n_trials):
            logits = 6.0 * (q - np.max(q))
            probs = np.exp(logits) / np.sum(np.exp(logits))
            a = int(rng.choice(3, p=probs))
            rec = e_q.step(a)
            q[a] += alpha * (float(rec["reward"]) - q[a])
        out[name] = e_q.metrics()

    # 3. Hierarchical Volatile Bayesian Oracle (2-state hazard h_low=1/60, h_high=1/15)
    e_b = clone()
    rng = np.random.default_rng(algo_seed + 303)
    bel = np.full((2, 3), 1.0 / 6.0, dtype=np.float64)
    hs = (1.0 / 60.0, 1.0 / 15.0)
    p_hi, p_lo = e_b.p_high, e_b.p_low
    for _ in range(e_b.n_trials):
        marg = bel.sum(axis=0)
        m = float(np.max(marg))
        cands = [i for i in range(3) if abs(marg[i] - m) < 1e-12]
        a = int(cands[int(rng.integers(0, len(cands)))])
        rec = e_b.step(a)
        r = rec["reward"]
        like = np.array([
            (p_hi if r == 1 else 1.0 - p_hi) if s == a else (p_lo if r == 1 else 1.0 - p_lo)
            for s in range(3)
        ], dtype=np.float64)
        bel = bel * like[None, :]
        bel /= np.sum(bel)
        nb = np.zeros_like(bel)
        for v in range(2):
            h = hs[v]
            row = (1.0 - h) * bel[v] + (h / 2.0) * (np.sum(bel[v]) - bel[v])
            nb[v] += 0.98 * row
            nb[1 - v] += 0.02 * row
        bel = nb / np.sum(nb)
    out["BayesianVolOracle"] = e_b.metrics()
    return out
