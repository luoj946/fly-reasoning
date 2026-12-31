"""非侵入式动态故障注入引擎（P113 / 8d / v0.112.0，0 改边）。

支持三类运行时动态故障（全部在冻结基线外部刺激/路由总线层生效，零权重修改）：
1. slot_reset     : 在指定时刻向目标槽位擦除端口（Sel*_R）注入写窗，物理擦除活跃锁存器；
2. channel_drop   : 在 [t_start, t_start + duration) 窗口内屏蔽发往目标符号端口的路由/基础刺激
                    （仅拦截目标选择器地址线，不误伤并发任务共享的 V1..V4 值总线）；
3. spurious_pulse : 在指定时刻向目标端口注入伪激发脉冲，用于压测并发隔离与防误触发门槛。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.runtime.primitive_router import PrimitiveISA, V_NODE, WIN, add_write


@dataclass(frozen=True)
class FaultSpec:
    """单条动态故障规格定义。"""
    name: str
    kind: str                       # "slot_reset" | "channel_drop" | "spurious_pulse"
    t_start: int
    targets: Tuple[str, ...]
    duration: int = 20              # channel_drop 持续拍数；spurious_pulse 脉冲拍数
    val_key: str = "V4"             # slot_reset 使用的写通道
    scope: str = "dyn"              # channel_drop 作用范围："dyn" | "base" | "all"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "t_start": int(self.t_start),
            "duration": int(self.duration),
            "targets": list(self.targets),
            "val_key": self.val_key,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FaultSpec":
        return cls(
            name=str(d["name"]),
            kind=str(d["kind"]),
            t_start=int(d["t_start"]),
            targets=tuple(str(x) for x in d.get("targets", ())),
            duration=int(d.get("duration", 20)),
            val_key=str(d.get("val_key", "V4")),
            scope=str(d.get("scope", "dyn")),
        )


class FaultInjector:
    """挂载在 BrainRuntime.run() 的非侵入式动态故障注入器。"""

    def __init__(self, specs: Sequence[FaultSpec]):
        self.specs: List[FaultSpec] = list(specs)
        self._inject_sched: Dict[int, Set[int]] = {}
        self._drop_windows: List[Tuple[FaultSpec, Set[int]]] = []
        self._hit_stats: Dict[str, Dict[str, Any]] = {}
        self.events: List[Dict[str, Any]] = []

    def reset(self, isa: PrimitiveISA, steps: int) -> None:
        self._inject_sched = {}
        self._drop_windows = []
        self._hit_stats = {}
        self.events = []

        for sp in self.specs:
            t_ids = set(isa.nodes(sp.targets)) if sp.targets else set()
            self._hit_stats[sp.name] = {
                "name": sp.name,
                "kind": sp.kind,
                "t_start": sp.t_start,
                "duration": sp.duration if sp.kind != "slot_reset" else WIN,
                "targets": list(sp.targets),
                "scope": sp.scope,
                "affected_steps": 0,
                "first_hit_t": None,
                "last_hit_t": None,
            }
            if sp.kind == "slot_reset":
                if sp.val_key not in V_NODE:
                    raise ValueError(f"非法 slot_reset val_key: {sp.val_key}")
                add_write(self._inject_sched, sp.t_start, sp.val_key, sorted(t_ids), steps)
                # 预记录注入范围，实际触发在 apply 中按拍计数
            elif sp.kind == "spurious_pulse":
                dur = max(1, sp.duration)
                for tt in range(sp.t_start, min(sp.t_start + dur, steps)):
                    if tt >= 0:
                        self._inject_sched.setdefault(tt, set()).update(t_ids)
            elif sp.kind == "channel_drop":
                self._drop_windows.append((sp, t_ids))
            else:
                raise ValueError(f"未知故障类型: {sp.kind}")

        self._isa = isa
        self._steps = steps

    def _record_hit(self, name: str, t: int) -> None:
        st = self._hit_stats[name]
        st["affected_steps"] += 1
        if st["first_hit_t"] is None:
            st["first_hit_t"] = t
        st["last_hit_t"] = t

    def apply(
        self,
        t: int,
        base_ids: Optional[Set[int]],
        dyn_ids: Optional[Set[int]],
        isa: PrimitiveISA,
    ) -> Set[int]:
        eff_base = set(base_ids) if base_ids else set()
        eff_dyn = set(dyn_ids) if dyn_ids else set()

        # 1. channel_drop 拦截（仅屏蔽指定选择器地址线，保留并发共享的值总线 V1..V4）
        for sp, drop_ids in self._drop_windows:
            if not (sp.t_start <= t < sp.t_start + sp.duration):
                continue
            dropped_now = False
            if sp.scope in ("dyn", "all") and eff_dyn:
                if drop_ids:
                    hit = eff_dyn & drop_ids
                    if hit:
                        eff_dyn -= hit
                        dropped_now = True
                else:
                    eff_dyn.clear()
                    dropped_now = True
            if sp.scope in ("base", "all") and eff_base:
                if drop_ids:
                    hit = eff_base & drop_ids
                    if hit:
                        eff_base -= hit
                        dropped_now = True
                else:
                    eff_base.clear()
                    dropped_now = True
            if dropped_now:
                self._record_hit(sp.name, t)

        stim_ids = eff_base | eff_dyn

        # 2. slot_reset / spurious_pulse 注入
        inj = self._inject_sched.get(t)
        if inj:
            stim_ids |= inj
            for sp in self.specs:
                if sp.kind == "slot_reset" and sp.t_start <= t < sp.t_start + WIN:
                    self._record_hit(sp.name, t)
                elif sp.kind == "spurious_pulse" and sp.t_start <= t < sp.t_start + max(1, sp.duration):
                    self._record_hit(sp.name, t)

        return stim_ids

    def finalize_events(self) -> List[Dict[str, Any]]:
        self.events = [dict(v) for v in self._hit_stats.values()]
        return list(self.events)


def sample_random_faults(
    fault_seed: int,
    pool: Sequence[Dict[str, Any]],
    k: int = 2,
) -> List[FaultSpec]:
    """按确定性随机种子从候选故障池中抽取 k 个非重叠故障并随机抖动触发时刻。"""
    rng = np.random.RandomState(fault_seed)
    n = len(pool)
    pick_k = min(k, n)
    idxs = rng.choice(n, size=pick_k, replace=False)
    specs: List[FaultSpec] = []
    for idx in sorted(int(i) for i in idxs):
        tpl = pool[idx]
        lo, hi = int(tpl["t_lo"]), int(tpl["t_hi"])
        t_start = int(rng.randint(lo, hi + 1)) if hi > lo else lo
        specs.append(
            FaultSpec(
                name=f"{tpl['name']}@t{t_start}",
                kind=str(tpl["kind"]),
                t_start=t_start,
                targets=tuple(tpl["targets"]),
                duration=int(tpl.get("duration", 24)),
                val_key=str(tpl.get("val_key", "V4")),
                scope=str(tpl.get("scope", "dyn")),
            )
        )
    return specs
