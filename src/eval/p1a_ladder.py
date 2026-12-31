"""P1a：能力阶梯（找 L2 的失效点）

目的：把 T1（需要重建全序）降阶到最小单位，看果蝇脑在哪一级失效。

阶梯（答案都是「较大的那个符号」，6 类，argmax 读出）：
  S0  一条边，问同一对      x>y,  x?y   → 答 x        （只需复制位置 1）
  S1  一条边，问反向        x>y,  y?x   → 答 x        （需知道"左边大"）
  S2  两条边成链，问首尾    x>y,y>z, x?z → 答 x        （需跨边传递，1 步）
  S3  三条边打乱，问首尾    （= T1）      → 答 链头      （需重建全序，多步）

判读：
  S0 高 / S1 高 / S2 掉 / S3 随机  → 差异在「跨边传递」，L2 需要连接操作
  S0 高 / S1 掉                    → 差异在「不对称」，L2 需要方向编码
  S0 都低                          → L1 输出无法线性映射到答案
"""
from __future__ import annotations

import os
import random
import sys
import time

os.environ.setdefault("FLY_DATA", r"C:\Users\luojie\projects\fly-reasoning\data\fly-data")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from flybrain import FlyBrain  # noqa: E402

STEPS_PER_TOKEN = 5
GAP_STEPS = 2
DRIVE = 0.3
K_WTA = 200

SYMS_TR = ["A", "B", "C", "D", "E", "F"]
SYMS_TE = ["P", "Q", "R", "S", "T", "U"]
REL_GT, REL_Q = ">", "?"
SYM2CH: dict[str, int] = {}
ORDER: list[str] = []


class Adapter:
    def __init__(self, brain):
        self.b = brain
        brain.noise_amp = 0.0
        brain.noise_hz = 0.0
        ct = np.array([str(t) for t in brain.cell_type])
        orn = sorted({t for t in ct if t.startswith("ORN_")})
        self.input_types = orn[:8]
        self.in_idx = {t: np.where(ct == t)[0] for t in self.input_types}
        self.kc_idx = np.where(np.char.startswith(ct, "KC"))[0]
        self.n_kc = len(self.kc_idx)
        self.mask = np.zeros(brain.n, dtype=bool)

    def reset(self):
        self.b.reset()

    def _kwta(self):
        v = self.b.v
        vals = v[self.kc_idx, 0]
        if len(vals) <= K_WTA:
            return
        thr = np.partition(vals, -K_WTA)[-K_WTA]
        v[self.kc_idx[vals < thr], 0] = 0.0

    def step_ch(self, ch_idx):
        ch = self.in_idx[self.input_types[ch_idx]]
        counts = np.zeros(self.n_kc, dtype=np.float32)
        for _ in range(STEPS_PER_TOKEN):
            self._kwta()
            fired = self.b.step(inject=[(ch, DRIVE)])
            if fired.size:
                self.mask[:] = False
                self.mask[fired] = True
                counts += self.mask[self.kc_idx]
        for _ in range(GAP_STEPS):
            self._kwta()
            self.b.step(inject=[])
        return counts


def bind():
    global ORDER
    SYM2CH.clear()
    for i, s in enumerate(SYMS_TR):
        SYM2CH[s] = i
    for i, s in enumerate(SYMS_TE):
        SYM2CH[s] = i
    SYM2CH[REL_GT] = 6
    SYM2CH[REL_Q] = 7
    ORDER = sorted(SYM2CH, key=lambda k: SYM2CH[k])


def templates(ad):
    tpl = {}
    for s in ORDER:
        ad.reset()
        c = ad.step_ch(SYM2CH[s])
        n = np.linalg.norm(c)
        tpl[s] = c / (n + 1e-9)
    return tpl


def feats(ad, tpl, tokens):
    F = np.zeros((len(tokens), len(ORDER)), dtype=np.float32)
    for i, tok in enumerate(tokens):
        c = ad.step_ch(SYM2CH[tok])
        n = np.linalg.norm(c)
        if n > 1e-9:
            F[i] = [float((c / n) @ tpl[s]) for s in ORDER]
    return F.ravel()


# ---------------- 四级任务
def gen_s0(rng, syms):
    x, y = rng.sample(syms, 2)
    return [x, ">", y, x, "?", y], x


def gen_s1(rng, syms):
    x, y = rng.sample(syms, 2)
    return [x, ">", y, y, "?", x], x


def gen_s2(rng, syms):
    o = rng.sample(syms, 3)
    return [o[0], ">", o[1], o[1], ">", o[2], o[0], "?", o[2]], o[0]


def gen_s3(rng, syms):
    L = 4
    o = rng.sample(syms, L)
    pairs = [[o[i], ">", o[i + 1]] for i in range(L - 1)]
    rng.shuffle(pairs)
    toks = [t for p in pairs for t in p] + [o[0], "?", o[-1]]
    return toks, o[0]


LEVELS = [("S0", gen_s0), ("S1", gen_s1), ("S2", gen_s2), ("S3", gen_s3)]


def fit_ridge(X, Y, lam=1.0):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))]).astype(np.float64)
    A = Xb.T @ Xb + lam * np.eye(d + 1)
    return np.linalg.solve(A, Xb.T @ Y)


def predict(W, X):
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return (Xb @ W).argmax(1)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    n_tr = int(os.environ.get("N_TRAIN", "100"))
    n_te = int(os.environ.get("N_TEST", "50"))

    print("=" * 74)
    print("P1a 能力阶梯")
    print("=" * 74)

    brain = FlyBrain(device="cpu")
    ad = Adapter(brain)
    bind()
    print(f"神经元 {brain.n}  KC {ad.n_kc}  kWTA {K_WTA}")
    tpl = templates(ad)
    print("模板已建")

    for name, gen in LEVELS:
        rng_tr = random.Random(42)
        rng_te = random.Random(10_000)
        t0 = time.time()
        Xtr, Ytr = [], []
        for _ in range(n_tr):
            toks, ans = gen(rng_tr, SYMS_TR)
            Xtr.append(feats(ad, tpl, toks))
            Ytr.append(SYM2CH[ans])      # 答案统一映射到通道号 0-5
        Xte, Yte = [], []
        for _ in range(n_te):
            toks, ans = gen(rng_te, SYMS_TE)
            Xte.append(feats(ad, tpl, toks))
            Yte.append(SYM2CH[ans])      # 测试符号同样映射到 0-5
        Xtr, Ytr = np.array(Xtr), np.array(Ytr)
        Xte, Yte = np.array(Xte), np.array(Yte)
        Yoh = np.eye(6)[Ytr]
        W = fit_ridge(Xtr, Yoh, lam=1.0)
        a_tr = (predict(W, Xtr) == Ytr).mean()
        a_te = (predict(W, Xte) == Yte).mean()
        ntok = len(gen(random.Random(1), SYMS_TR)[0])
        print(f"{name}  tokens={ntok:>2}  维={Xtr.shape[1]:>4}  "
              f"train {a_tr:.3f}  test {a_te:.3f}  ({time.time()-t0:.0f}s)")

    print("\n" + "=" * 74)
    print("随机水平 = 1/6 = 0.167   （6 类）")
    print("判读：看哪一级从高掉到 0.17")
    print("=" * 74)


if __name__ == "__main__":
    main()
