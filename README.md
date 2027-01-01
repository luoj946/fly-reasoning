# fly-reasoning

> **状态：v1.0 Milestone（阶段性战略封版，2026-12-06）**  
> 在真实果蝇全脑连接组（FlyWire，138,639 神经元底座）之上，通过最小结构改造与冻结权重回路实验，探索**“自我思考”所需的有状态循环、预测误差、自愈与长期记忆巩固**机制。

> 计算外包给工具，推理内建在回路里。

---

## 一、核心已证结论（P0–P116 凝结）

本项目历经 116 个实验节点，剥离工程噪音后沉淀出 **4 条经实证检验的核心结论**：

1. **原生果蝇脑的能力边界与最小补齐（P0–P11）**
   - 可化成「计数 + 位置」的任务（传递推理 / 方向 / 计数）原生达 **1.000**；需要状态搜索的**图可达性**仅 **0.495**（随机水平）。
   - 补齐该差距仅需 **12 个单元**（6 兴奋群 + 6 局部抑制单元，满足 `w_edge > w_ei`），占全脑 0.0072%；局部抑制突破全局抑制 L=3–4 的深度断崖，实测 **L=18 仍 1.0000**（真实约束为步数预算 `max_iter ≥ 7.9 + 7.17·L`）。
2. **九套冻结认知回路共存与长时程抗噪（P90–P109）**
   - 在冻结基线 `fly-data-diagloop-h2`（`n=166,700`, `nnz=25,583,459`）上，实现工作记忆、诊断、犹豫、惊讶、长期记忆等 9 套回路隔离共存，完成跨 fabric 自愈、APL 分流抗噪与 640 拍五阶段长时程稳健运行。
3. **7 模块纯硬件自愈与长期记忆巩固闭环（P115–P116，最高含金量成果）**
   - 在独立拓扑 `fly-data-diagloop-p95-p99` 上，仅比冻结基线增加 **4 条物理桥边**（`P95.W→P91.SetA/B`、`P95.W→P99.SetM`、`P91.Z→P99.REV`），即可**删除 2 条 Python 软路由规则**（`CL_ESCALATE_HARD_RESET`、`CL_CONSOLIDATE_LTM`），由纯物理脉冲级联完成「惊讶升级 → 强力重置 → 长期记忆硬件巩固」。
   - 实测 **19/19 ALL PASS**：顽固故障二访跳过常规试错，耗时从 186 拍降至 70–71 拍（**缩短 61.8%–62.4%**），健康与单故障零串扰（`LTM=0`, `idle=0`）。
4. **声明式工作流与离线审计工具链（P110–P116）**
   - 沉淀 `PrimitiveISA`（109 符号端口）、`WorkflowRouter`、`.flydsl`↔JSON 无损双向编译器（15 份程序 `3,428L → 514L`，平均压缩 **85.0%**）、零依赖离线 HTML/SVG 轨迹审计器与统一命令行入口 `src/tools/fly_cli.py`。

---

## 二、明确的能力边界与反证（诚实记录）

封版同样保留已暴露的硬边界，防止后续复踩或自欺：

- **软路由的“经典控制器代劳”本质**：P110–P116 的复杂软路由闭环（如 `selective_ltm_agent.flydsl` 的 12 条规则 + 优先级 + 互斥锁 + 7 项 `forbid`）本质上是由 Python 控制器执行条件分支与冲突消解，果蝇脑在其中更多扮演“带延迟与噪声的硬件锁存器阵列”，并非神经回路自发涌现推理。
- **长时程高噪声下的精调脆弱性**：异构多工单选择性 LTM 检索在 Clean（2/2）与 AMP004（6/6）下零串扰通过，但在 AMP006 660 拍长时程下仅 **2/6 PASS**。按奥卡姆粗针原则主动止损，**未通过堆叠微调规则过拟合该边界**。
- **内部闭环限制**：P114–P116 的外部故障诊断环境（`SubSystemPlantEnv`）与编解码桥接均为自建模型，尚未接入外部不可控基准。

---

## 三、冻结拓扑资产清单

| 拓扑目录（`data/`） | 物理改动 | 神经元 / 非零边 | MD5 校验 | 定位 |
|---|---|---|---|---|
| `fly-data-diagloop-h2/` | 0 改边（只读基线） | `166,700` / `25,583,459` | `d129b3ed4a3dc4be15bbf8b9888616da` | 9 模块冻结基线与所有 0 改边程序底座 |
| `fly-data-diagloop-p95/` | `+2` 边（`P95.W→P91.SetA/B`） | `166,700` / `25,583,461` | `49900f65c592fb1ca3c9f5521354089c` | 6 模块物理直连惊讶升级拓扑 |
| `fly-data-diagloop-p95-p99/` | `+4` 边（新增 `P95.W→P99.SetM`, `P91.Z→P99.REV`） | `166,700` / `25,583,463` | `4a9e356930ce97dcc0629ff957188214` | **7 模块全硬件自愈 + 硬件 LTM 巩固拓扑** |

---

## 四、唯一干净的复现入口

环境：Python 3.12（`.venv`）+ `numpy` + `flybrain 0.1.1`（CPU 即可运行）。

```powershell
# 设置编码与默认只读冻结基线
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONUTF8="1"
$env:FLY_DATA="C:\Users\luojie\projects\fly-reasoning\data\fly-data-diagloop-h2"

# 1. 查看冻结基线完整性、ISA 端口与程序清单
.venv\Scripts\python.exe -X utf8 -m src.tools.fly_cli info

# 2. 全量 15 份程序静态校验 + DSL↔JSON 双向无损往返验证
.venv\Scripts\python.exe -X utf8 -m src.tools.fly_cli validate programs/

# 3. 运行单个声明式程序（支持 .json 或 .flydsl）
.venv\Scripts\python.exe -X utf8 -m src.tools.fly_cli run programs/prog3_self_heal_chain.json

# 4. 生成离线交互式 HTML/SVG 轨迹审计页
.venv\Scripts\python.exe -X utf8 -m src.tools.fly_cli audit --out results/p116_trace_audit.html

# 5. 重跑 P116 全套验收（含 7 模块纯硬件物理闭环 19/19）
.venv\Scripts\python.exe -X utf8 -m src.build.p116_phys7_selective_cli
```

---

## 五、目录结构与文档索引

```text
docs/
  ARCHITECTURE.md   项目宪法（目标、核心命题 C1–C5、三层判据、红线 R1–R10）
  MINIMAL_L2.md     最小 12 单元局部抑制回路规格书
  CHANGELOG.md      完整演进记录（v0.1 – v0.115.0，唯一变更通道）
  TECH_NOTES.md     关键踩坑与排错记录
  BASELINE.md       P0 基线数据
src/
  runtime/          核心运行时（PrimitiveISA、WorkflowRouter、施密特迟滞、SparsePlasticOverlay、DSL 编译器、环境桥接）
  tools/            统一 CLI（fly_cli.py）与离线轨迹审计器（trace_auditor.py）
  brain/ & eval/    果蝇脑适配层与评测器
  build/            【阶段归档】P3–P116 历史实验脚本 + v0.5a/v0.5b 嫁接验收脚本
programs/           声明式工作流程序（.json / .flydsl，含 v0.5a/v0.5b）
results/            验收报告与离线 HTML 审计页（p116_trace_audit.html、v05a/v05b 报告）
evo-mind/           第二代物理隔离探针（v0.4.1：64 神经元 Dale 律三因子可塑 + VTE 微脑）
data/               冻结连接组与物理衍生拓扑（大文件不入库）
```

---

## 六、第二代演进探针：`evo-mind`（v0.4.1，物理隔离）

为突破 v1.0 中 Python `WorkflowRouter` 代劳与冻结权重不可在线改写的边界，仓库内独立维护了 GPU 并行演化的 64 神经元微脑探针 `evo-mind/`（不触碰 `data/` 下任何冻结权重）：

- **四合一机制**：严格 Dale 律（`52 E / 12 I`, `dale_violations = 0`）+ 蘑菇体 ON/OFF 双臂差分三因子可塑性 + 丘脑全局工作空间 / TRN k-WTA / ORGaNICs 归一化 + 前向模型（FM）SFA 竞争与 GPi 刹车。
- **未见线索 `K_test=16` 三门实测（128 回合，固定 40 试次，试次间硬清零 `h=0`）**：
  - `1_Champion_Intact`：`gain = +346.27`, `surv = 100%`, `std / conf = 82.7% / 81.7%`, `rev_recovery_3_8 = 100.0%`, `TTC = 1.2`, `Pause(C/S) = 2.56 / 0.00`, `dale_v = 0`；
  - 冻结可塑性（`P_mb=0`）崩塌至 `-186.45`（`surv = 3%`），切断 VTE 前向环路崩塌至 `+111.05`（`conf_acc = 48.3%`），纯无先验随机脑为 `-174.42`；
  - 660 步连续不清零压力测试维持 `surv = 91%`、`rev_3_8 = 90.1%`；零样本去掉 `obs[22]` 仅靠内生感知冲突仍保持 `3.0×` 选择性停顿（`2.01 / 0.67`, `conf_acc = 68.9%`）。
- 完整审计表与复现命令见 [`evo-mind/README.md`](evo-mind/README.md)。

---

## 七、v0.5 FlyWire 嫁接工程（0 改边只读基线 `h2`）

在不修改 `data/fly-data-diagloop-h2/weights.npz`（MD5 `d129b3ed4a3dc4be15bbf8b9888616da` 锁定不变）且 `src/runtime/env_bridge.py` 零改动的前提下，完成了两项独立机制升级（严格 R9 单变量隔离）：

- **v0.5b（`WIN=12` 施密特双阈值迟滞抗噪桥接）**：在 `Cond` / `WorkflowRouter` / `dsl_compiler.py` 中新增向后兼容的双阈值迟滞与不应期保持语法（`[off=1,cd=20]`），消除 `AMP006` 660 拍噪声下跨工单交接期残留脉冲引发的 `O2` 误升级（`0/16` 误触发 vs v1.0 `5/16`）。`Clean 2/2`、`AMP004 6/6`（平均延迟仅 `+1.54` ticks），`AMP006` 通过率由 v1.0 **`5/16`（`2/6` held-out + `3/10` unseen）** 翻倍至 **`10/16`（`4/6` held-out + `6/10` unseen）**；残余 6 例失败全部源于冻结连接组内易失性标签锁存器 `P94.SX`/`P96.SP` 在强噪声下物理熄灭。
- **v0.5a（`SparsePlasticOverlay` / `ΔW_mb` 稀疏三因子可塑突触覆盖层）**：通过 `BrainRuntime.run(..., plastic_overlay=...)` 在步进前以去重聚合的 `fb.stimulate` 挂载 6 条严格 Dale-safe（`w ∈ [0, 2.4]`）E→E 可塑边（`P92.F{1,2,3} -> P91.Set{A,B}`），含突触前健康锁存器分流抑制与相位 RPE 反馈抑制；**删除全部 7 条标签与选择性 LTM 软规则**（`CL_CONSOLIDATE_LTM`、`CL_TAG_STUB_A/B/C`、`CL_LTM_FAST_A/B/C`），将跨工单选择性记忆下沉为非易失性突触权重（`||ΔW_mb||_1 = 4.80`，满载 `14.40` 仅占 `||W_frozen||_1` 的 `0.0082%`）：
  - **T0–T6 全套 21/21 PASS**：`Clean 2/2`、`AMP004 6/6`、`AMP006 held-out 6/6`（二访延迟 `103–109` ticks，较首访提速 `42.1%–51.2%`），**盲测未见种子 `AMP006` `7/10`（合并 `13/16 = 81.25%`）**；
  - **强制因果消融（`ΔW_mb ≡ 0`）**：`2/2` 证实关闭可塑性后二访免试错加速完全消失（`O3` 退回 `ACT_REPAIR -> ACT_HARD_RESET`, `169–170` ticks）；
  - **零串扰与抗癫痫**：健康/单故障 `4/4` 保持 `LTM=0, ||ΔW_mb||_1=0, idle=0`；满载 `ΔW_mb` 在 `AMP006 + NOISE_HZ=1.2` 下连跑 1,000 拍 `0` 失控放电、Dale 违规 `0`。
  - 复现脚本：`src/build/v05b_schmitt_amp006.py`、`src/build/v05a_plastic_overlay.py`；实测报告：`results/v05b_schmitt_amp006.json`、`results/v05a_plastic_overlay.json`。
- **v0.6（双向三因子在线反转与 DAMB 主动遗忘闭环）**：在 `SparsePlasticOverlay` 中新增向后兼容的 `DA_pos` 稳态 LTD（`P92.Fall` 在近期无 `P95.S1` 惊讶且突触前资格迹 `e > 0.22` 时触发 `lr_ltd = 2.6` 消退），实现 166k 冻结连接组上的「习得快路径 → 周期性重验 → 环境反转后彻底遗忘 / 未反转则单次重巩固」闭环（仍保持 `weights.npz` 与 `env_bridge.py` 零改动、7 条 LTM/标签软规则全删）：
  - **R0–R4 核心门禁 19/19 PASS**：4 工单在线反转（`STUB_X_V1 → STUB_X_V2 → REV_NORM_X_1 → REV_NORM_X_2`）在 `Clean 2/2`、`AMP004 6/6`、`AMP006 6/6` 共 **`14/14 (100%)`** 全通过，反转后 `O3/O4` 100% 退回廉价常规修复且 `||ΔW_mb||_1` 彻底归零；
  - **盲测未见种子 AMP006 反转**：**`8/10 (80.0%)`**（合并 AMP006 **`14/16 = 87.5%`**）；
  - **R2 强制消融（`lr_ltd = 0.0`）**：`2/2` 证实单向 LTP（v0.5a）在反转后 100% 僵化锁死于 `ACT_HARD_RESET`（`||ΔW_mb||_1 = 4.8`）；
  - **R3 非反转重巩固 & R4 选择性零退化**：`STUB_A × 4` 中 `O3` 探测失败后立即重巩固、`O4` 恢复 `111` 拍快路径；v0.5a 异构选择性基准 `2/2` 无退化。
  - 复现脚本：`src/build/v06_bidirectional_reversal.py`；实测报告：`results/v06_bidirectional_reversal.json`。
- **v0.7（连续神经化学迹纯化 + 双故障因果前置发现与在线极性反转）**：
  - **红队纯化**：彻底移除 `SparsePlasticOverlay` 中全部离散整数时间戳计时器（`last_inhib_t` / `last_inject_inhib_t` / `last_surprise_t`），全部反馈抑制、交接期门控、惊讶记忆与相位适应均由连续指数衰减神经化学迹（`x(t) = λ x(t-1)`）驱动；经 **T6 回归验证**，v0.5a（选择性 LTM）与 v0.6（双向反转）均 `100%` 零退化。
  - **因果前置发现与在线极性反转**：在 `SubSystemPlantEnv` 新增最小非作弊物理法则 `prerequisites`（修复依赖子系统前必须先修前置子系统，违例时仅通过原盲感官端口返回 `P95` 预测误差，不泄漏前置身份）；在 `programs/causal_arbitration_v07.flydsl` 中**删除全部静态双故障规则 `CL_DUAL_*`**，并将单故障 `CL_REPAIR_A/B/C` 优先级完全对称置为 `prio=20`。双故障 `(A=0, B=0, C=1)` 下 `P92.F1/F2/F3` 物理静默，仅由 **2 条严格 Dale-safe E→E 可塑突触**（`P92.SC [受 P92.SA|P92.SB 局域分流抑制] -> P93.SetA / P93.SetB`）配合完全竞争侧抑制（`lateral_beta = 1.0`）、动作门控 Hebbian 资格迹与相位适应 PPL1 厌恶 LTD / 拮抗反弹 LTP，完成无先验因果顺序发现与在线极性翻转（`weights.npz` 仍 100% 只读不变）：
    - **T0 完整性与纯化门禁**：`PASS`（MD5 不变、Dale 违规 `0`、`0` 静态双故障规则、单故障优先级对称 `prio=20`、`0` 离散整数时钟）；
    - **T1 Clean 双向因果发现与通道置换/初始权重镜像不变性**：**`4/4 (100%)`**（`A←B → B←A` 与 `B←A → A←B` 双向 × 镜像初值 `(1.5,1.0)/(1.0,1.5)` 均 4/4 工单解决，且 `O2`/`O4` 固化后 `0` 次前置失败）；
    - **T2 & T3 强制因果消融**：冻结可塑性（`plasticity_enabled=False`）与切断多巴胺惩罚/拮抗信号（`lr_punish=0, lr_rebound=0`）均 **`2/2` 证实无法通过不兼容极性或反转**（卡死 `0/4` 或 `2/4`）；
    - **T4 Held-out 噪声稳健性（`S11/22/33` 双向）**：`AMP004` **`6/6 (100.0%)`**，`AMP006` **`5/6 (83.3%)`**；
    - **T5 盲测未见种子 `AMP006`（`S44/55/66/77/88` 双向，零调参）**：**`7/10 (70.0%)`**（合并 `AMP006` **`12/16 = 75.0%`**，残余失败集中于强噪声下冻结 `P92.SC` 易失锁存器熄灭）。
  - 复现脚本：`src/build/v07_causal_arbitration.py`；程序：`programs/causal_arbitration_v07.flydsl`；实测报告：`results/v07_causal_arbitration.json`。
- **v0.8（统一混合信用分配：全 3 对双故障因果发现 + 顽固升级与双向反转，同一 166k 只读大脑）**：
  - 在 `SparsePlasticOverlay` 之上引入 `CompositePlasticOverlay`（12 条严格 Dale-safe E→E 边：`6` 边 `rpe_ltm` + `6` 边覆盖 `AB/AC/BC` 全三对双故障的 `causal_wta`，全连续神经化学迹，**局域健康分流抑制同步清零已坍缩双故障的资格迹**，彻底隔断单故障顽固惊讶对双故障通路的反向误惩罚），配合统一对称工作流 `programs/unified_cognitive_v08.flydsl`（`0` 静态 `CL_DUAL_*` 规则，单故障修复 `prio=20` 与单故障升级 `prio=60` 对 A/B/C 完全对称）。面对单一盲 `P95` 预测误差端口，同一 166k 只读大脑自主区分「双故障因果前置违例（换序修复）」与「单故障顽固失败（升级重置 + 选择性 LTM + DAMB 遗忘）」：
    - **U0 完整性与对称性**：`PASS`（`weights.npz` MD5 不变、12 边、Dale 违规 `0`、`0` 静态双故障规则、全对称优先级、零离散时钟）；
    - **U1 全 3 对双故障 Clean 因果发现与反转（`AB / AC / BC`）**：**`3/3 (100%)`**，对 `rpe_ltm` 零串扰（`l1 = 0.0`），对未涉双故障组零漂移；
    - **U2 复合技能组合与同步双反转（`AB / AC / BC` 全部 3 对）**：**`3/3 (100%)`**，`O1` 同时习得隐藏因果顺序与顽固通道后，`O2` 自动组合两项独立神经技能输出最优 3 动作计划（`ACT_REPAIR_前置 → ACT_HARD_RESET → ACT_COMMIT`，0 失败、0 惊讶）；`O3` 同步翻转因果极性与顽固属性后，`O4` 自动收敛为反转后最优 3 动作且 `rpe_ltm` 彻底归零；
    - **U3 三重双分离因果消融**：**`3/3 (100%)`**（`U3a` 关 `causal_wta` → `0/4` 卡死；`U3b` 关 `rpe_ltm` → `4/4` 仍解但 `O2` 退回 4 动作失去组合加速；`U3c` 关 DAMB `lr_ltd=0` → 反转后 `rpe_ltm = 4.8` 僵化残留）；
    - **U4 Held-out 复合噪声稳健性（`S11/22/33`, `AB & AC`）**：`AMP004` **`6/6 (100.0%)`**，`AMP006` **`3/6 (50.0%)`**（`5/6` 解完 4 工单）；
    - **U5 盲测未见种子 `AMP006` 复合双反转（`S44/55/66/77/88`, `AB & AC`，零调参）**：**`8/10 (80.0%)`** 严格通过（合并复合 `AMP006` **`11/16 = 68.8%`**）；
    - **U6 同一大脑内单故障选择性 LTM（v0.5a）与双向反转（v0.6）**：**`2/2 (100%)`**，对 `causal_wta` 零串扰（`0` 更新）。
  - 复现脚本：`src/build/v08_unified_mixed_credit.py`；程序：`programs/unified_cognitive_v08.flydsl`；实测报告：`results/v08_unified_mixed_credit.json`。
- **v0.9（零规则纯神经闭环控制：`rules = []`, `watchdogs = []`，彻底删除 `WorkflowRouter`）**：
  - 彻底删除全部剩余 7 条 `WorkflowRouter` Python 软规则（`CL_COMMIT`、`CL_REPAIR_A/B/C`、`CL_ESC_A/B/C`）与 `WD_COMMIT` 看门狗，仅在只读 166k `h2` 连接组之上挂载 **22 条严格 Dale-safe E→E 稀疏覆盖层边**（`1` 边 `reflex_commit` + `3` 边具生物时间总和门控 `pre_trace_gate=1.55` 的 `reflex_repair` + `6` 边 `P95.W & P95.S1` 连续门控的 `reflex_escalate` + `6` 边 `rpe_ltm` + `6` 边 `causal_wta`，全连续指数衰减迹，零离散时钟；`P90.S0` 25 拍连续不应期迹隔离工单交接期残留 `P92.Fall` 误消退）。全部动作触发、单/双故障信用分配、选择性 LTM、DAMB 主动遗忘、因果前置发现与同步双反转 **100% 由神经脉冲动力学驱动**：
    - **Z0 零规则与完整性门禁**：`PASS`（`weights.npz` MD5 不变、`rules = 0`、`watchdogs = 0`、`22` 边 `≤ 256`、Dale 违规 `0`、零离散时钟）；
    - **Z1 全 3 对双故障 Clean 因果发现与反转（`AB / AC / BC`）**：**`3/3 (100%)`**；
    - **Z2 全 3 对复合技能组合与同步双反转（`AB / AC / BC`）**：**`3/3 (100%)`**（`O2` 最优 3 动作组合、`O4` 反转后最优 3 动作、`rpe_l1 = 0.0`）；
    - **Z3 四重因果与零覆盖层消融**：**`4/4 (100%)`**（`Z3a` 零覆盖层 0 边 → **`0/4` 工单解决且 `0` 次动作**，证明环境桥与冻结脑不存在隐藏 Python 驱动；`Z3b` 关 `causal_wta` → `0/4`；`Z3c` 关 `rpe_ltm` → `4/4` 但失去 `O2` 3 动作加速；`Z3d` 关 DAMB LTD → `rpe_l1 = 4.8` 僵化）；
    - **Z4 Held-out 复合噪声稳健性（`S11/22/33`, `AB & AC`）**：`AMP004` **`6/6 (100.0%)`**，`AMP006` **`5/6 (83.3%)`**（`6/6` 全部解完 4 工单，高于带 Python 规则的 v0.8 `3/6`）；
    - **Z5 盲测未见种子 `AMP006`（`S44/55/66/77/88`, `AB & AC`，零调参）**：**`6/10 (60.0%)`**（`8/10` 解完 4 工单；合并复合 `AMP006` **`11/16 = 68.8%`**，与带规则的 v0.8 持平）；
    - **Z6 零规则大脑内单故障选择性 LTM（v0.5a）与双向反转（v0.6）**：**`2/2 (100%)`**（零因果串扰）。
  - 复现脚本：`src/build/v09_zero_rule_neural.py`；实测报告：`results/v09_zero_rule_neural.json`。
- **v0.10（外部不可控随机基准：`PRL-3` 三臂概率反转学习 `p=0.80/0.20` + PAM 惩罚豁免奖赏 LTP，零规则纯神经）**：
  - 彻底突破自建确定性环境的最后一道边界，接入经典行为神经科学外部随机基准 **PRL-3**（90 试次 = 3 块 × 30 试次，第 30 / 60 试次静默反转最优臂，最优臂奖赏概率 `0.80`、其余两臂 `0.20`）。在只读 166k `h2` 连接组（MD5 不变）与 **零 Python 规则（`rules = []`, `watchdogs = []`）** 下，仅挂载 **3 条全对称初始化（`[5.0, 5.0, 5.0]`）的严格 Dale-safe E→E 边**（`P90.S0 -> P93.SetA/B/C`），由连续 OU 突触电导涨落 + 局域 GABAergic 减法侧抑制（`lateral_beta = 0.90`）+ 相位 PPL1 温和厌恶 LTD（`P95.W & P95.S1`）+ 相位 **PAM 惩罚豁免奖赏 LTP（`P92.Fall`）** 驱动，与 4 个经典外部算法在同一锁定随机奖惩矩阵上同台评测：
    - **P0 零规则与对称完整性**：`PASS`（MD5 不变、`rules = 0`、`watchdogs = 0`、`3` 边、初值全对称、Dale 违规 `0`、零离散时钟）；
    - **P1 Held-out 三臂轮换平衡测试（`S11/22/33`，起始最优臂覆盖 A/B/C，270 试次 Clean）**：**166k 零规则果蝇脑 `0.8815`**（噪声误惩罚切换率 `nsw = 0.2474`）对比 **WSLS `0.6667`**、**Q-Learning `0.7185`**、**Bayesian HMM Oracle `0.8519`**；
    - **P2 三重因果消融（`S22`, 起始最优臂 B）**：Full **`0.8889`**（`nsw = 0.1111`）→ 退回 v0.9 确定性参数（`lr_punish=2.0, lr_reward=0`）崩塌至 **`0.6222`**（`nsw = 1.0000` 退化为 WSLS）→ 仅关闭 PAM 惩罚豁免 LTP 崩塌至 **`0.3667`**（接近随机）→ 冻结可塑性 **`0.1556`**；
    - **P3 盲测未见种子 + `AMP004` 背景神经噪声（`S44/55/66/77/88`，5 局共 450 试次，零调参）**：**166k 零规则果蝇脑 `0.8311`**（反转后 15 试次恢复率 `rev15 = 0.7067`，`nsw = 0.2385`，Dale 违规 `0`），显著超越 **Random `0.3289`**、**WSLS `0.6489`**（`+18.2%`）与 **Q-Learning `0.7622`**（`+6.9%`），**与已知真实概率与反转率的 Bayesian HMM 理论上界（`0.8245`）持平**。
  - 复现脚本：`src/build/v10_prl3_external_benchmark.py`；环境与基线：`src/runtime/prl3_env.py`；实测报告：`results/v10_prl3_external_benchmark.json`。
- **v0.11（非平稳波动率自适应章鱼胺元可塑性：`PRL-3-Vol` `p=0.75/0.25`，Stable 60 试次 ↔ Volatile 6×15=90 试次，零规则纯神经）**：
  - 针对真实环境“稳定期怕过拟合随机噪声、动荡期怕切换太慢”的经典**稳定性-可塑性困境（Stability–Plasticity Dilemma）**，在 v0.10 仅 3 条对称 Dale-safe E→E 边（`rules = []`, `watchdogs = []`，只读 `h2` 连接组 MD5 不变）之上，新增连续衰减的**章鱼胺（Octopamine）不确定性迹 `meta_u ∈ [0, 1]`**（`tau_meta_u = 1500` 拍，严格因果序：先以当前 `meta_u` 计算元学习率乘子 `meta_mult = 1 + 6·max(0, meta_u - 0.30)` 完成突触更新，再由相位惩罚/奖赏事件更新 `meta_u`），使 166k 果蝇脑在不知情环境噪声率与反转频率的前提下自主动态调节突触可塑性速率：
    - **M0 零规则与对称完整性**：`PASS`（MD5 不变、`rules = 0`、`watchdogs = 0`、`3` 条全对称 Dale-safe 边、Dale 违规 `0`、全连续迹无离散时钟）；
    - **M1 Held-out 双向平衡对比消融（`S11 SV + S22 VS`，300 试次 Clean）**：
      - **Full v0.11 章鱼胺元可塑性**：**`Total = 0.7400`**（`Stable = 0.9584`, `Volatile = 0.5944`；`S11 SV` 中 `meta_u` 由稳态 `0.32` 自动飙升 `2.16×` 至动荡态 `0.69`，`S22 VS` 中由动荡态 `0.54` 自动回落 `2.16×` 至稳态 `0.25`）；
      - **冻结元可塑性慢速基线（`meta_gain = 0`）**：`Total = 0.6967`（`Stable = 0.9750`, `Volatile = 0.5111`）→ 元可塑性动荡期暴涨 **`+8.33%`**、总分领先 **`+4.33%`**；
      - **静态快速基线（`lr_punish = 1.10, lr_reward = 0.70, meta_gain = 0`）**：`Total = 0.6934`（`Stable = 0.8500`, `Volatile = 0.5889`）→ 元可塑性稳定期领先 **`+10.84%`**、动荡期仍高 `+0.55%`、总分领先 **`+4.66%`**，严格打破静态学习率的帕累托边界；
    - **M2 盲测 4 局未见种子 + `AMP004` 背景神经噪声（`S44 SV / S55 VS / S66 SV / S77 VS`，600 试次，零调参）**：**166k 零规则果蝇脑 v0.11 `0.7217`**（`Stable = 0.7958`, `Volatile = 0.6722`, `u(S/V) = 0.501 / 0.555`, Dale 违规 `0`），全面超越 **Q_Slow (`0.5716`, `+15.0%`)**、**WSLS (`0.5834`, `+13.8%`)**、**Q_Mid (`0.6000`, `+12.2%`)** 与 **Q_Fast (`0.6150`, `+10.7%`)**，距离已知精确真实噪声率（`0.75/0.25`）与双层级反转先验（`1/60` 与 `1/15`）的 **Hierarchical Volatile Bayesian Oracle（`0.7416`）仅差 `1.99%`**。
  - 复现脚本：`src/build/v11_volatility_metaplasticity.py`；环境与基线：`src/runtime/prl3_env.py`；实测报告：`results/v11_volatility_metaplasticity.json`。
- **v0.12（统一多任务纯神经大脑：`Unified Multi-Task Connectome`，25 边，零规则、零任务开关、连续生命周期零遗忘切换）**：
  - 在同一只读 166k FlyWire `h2` 连接组（MD5 锁定不变）与**零 Python 规则（`rules = []`, `watchdogs = []`）**下，通过 `build_unified_v12_multitask_overlay` 将 v0.9（22 边多故障诊断 + 因果发现与双反转）与 v0.11（3 边非平稳波动率自适应章鱼胺元可塑性）融合为**单一 25 边严格 Dale-safe E→E 覆盖层**，零任务 ID、零参数切换。新增两项纯生物连续衰减语境门控：漏积分故障分流抑制（`P92.F1/F2/F3`, `tau_pre_inhib = 60ms`, 阈值 `1.65`，过滤 PRL 奖赏期瞬态毛刺同时在诊断期完全屏蔽 `prl3_meta`）与慢速故障易化门控（`tau = 55ms`, 阈值 `1.10`）；同时在连续召回测试中定位并修复了 v0.9 中 `rpe_ltm.inject_inhib_syms` 遗漏 `P91.Z` 导致强力重置后误触发 DAMB 遗忘的真实神经回路缺陷：
    - **U0 完整性门禁**：`PASS`（MD5 不变、`rules = 0`、`watchdogs = 0`、`25 ≤ 256` 边、Dale 违规 `0`、全连续迹无离散时钟）；
    - **U1 双域独立无退化与严格零漂移**：
      - **U1a（诊断复合技能 `AB / AC / BC` Clean）**：**`3/3 (100%)`**，且 **`prl_drift = 0.0`、`prl_inj = 0`、`meta_u = 0.0`**；
      - **U1b（`PRL-3-Vol` `S11 SV + S22 VS`，300 试次 Clean）**：**`0.7400`**（`S11 SV = 0.7200`, `S22 VS = 0.7600`），与独立版 v0.11 **逐位完全一致（`0.0000` 退化）**，且 **`rpe_drift = 0.0`、`causal_drift = 0.0`、`commit_inj = 0`**；
    - **U2 因果语境消融**：移除 `prl3_meta` 的 `P92.F*` 连续故障分流抑制后，诊断期 `prl_drift` 由 **`0.0`** 飙升至 **`1.2559`**，证实语境分流的因果必要性；
    - **U3 连续生命周期零复位三阶段跨任务切换（`Phase 1 Diag AB -> 140t 静默期 -> Phase 2 PRL-3-Vol 150t -> 140t 静默期 -> Phase 3 Diag AB 零遗忘召回与同步双反转`，全程零 `overlay.reset()` / 零 `fb.reset()`）**：
      - 覆盖 `U3_clean (S11 SV)` + 2 局**盲测未见种子 + `AMP004` 背景神经噪声（`S44 SV`, `S55 VS`，零调参）**，**`3/3 (100%)` 全阶段通关**：
        - **Phase 1（Diag AB 学习）**：`3/3 PASS`（`prl_drift = 0.0`, `prl_inj = 0`）；
        - **Phase 2（PRL-3-Vol 150 试次）**：`S11 = 0.6000`、`S44 (AMP004) = 0.6200`、`S55 (AMP004) = 0.8600`（均值 **`0.6933`**，全面超越 `Q_Fast` 均值 `0.6222` **`+7.11%`**），且历经约 9,000 拍 PRL 冲刷后 **`rpe_drift = 0.0`、`causal_drift = 0.0`、`commit_inj = 0`**；
        - **Phase 3（Diag AB 零遗忘召回 + 在线双反转）**：**`3/3 (100%)` 首单即以最优 3 动作（`B -> HARD_RESET -> COMMIT`）零遗忘召回**，且 **`3/3 (100%)` 完成后续同步双反转（`A -> B -> COMMIT`）**，期间 PRL 突触记忆保持 **`prl_drift = 0.0`、`prl_inj = 0`**。
  - 复现脚本：`src/build/v12_unified_multitask.py`；实测报告：`results/v12_unified_multitask.json`。

---

## 八、若未来重启本项目的合法入口

本阶段已达成预期目标并封版。如日后有兴致重启探索“让脉冲网络真正自我思考”，建议直接从以下两条高含金量方向切入，**不再向 Python 软路由叠加规则**：

1. **纯物理拓扑下沉**：尝试将选择性 LTM 检索或冲突仲裁进一步下沉为纯连接组物理边（不依赖外部 `WorkflowRouter`），测出冻结连接组纯硬件推理的真实上限。
2. **外部不可控基准测试**：保持最小神经回路接口不变，接入非自建的外部环境或噪声分布，检验脉冲状态循环的真实泛化边界。
