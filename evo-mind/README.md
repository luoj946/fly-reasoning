# evo-mind (v0.4.1)

64-neuron GPU-vectorized Dale-Law plastic micro-brain probe (`52 E / 12 I`, `dale_violations = 0`) physically isolated from `fly-reasoning` v1.0 frozen FlyWire assets.

## Architecture (4-in-1 Micro-Brain)
1. **Hard Dale's Law (`52 E / 12 I`)**: Exact column-sign preservation across all recurrent and plastic synapses (`dale_violations = 0`).
2. **Bilateral Mushroom-Body ON/OFF 3-Factor Plasticity**: Lossless non-negative ON/OFF cue encoding `phi(c) = [ReLU(c), ReLU(-c)]`, lateral-inhibition counterfactual differential cue `e_diff = chosen_cue - unchosen_cue`, RPE-modulated appetitive/aversive opponency (`P_mb [B, 2, 16] >= 0`), ipsilateral approach + contralateral avoidance (100% E→E).
3. **Thalamic Global Workspace + TRN k-WTA + ORGaNICs Divisive Normalization**: Fast TRN inhibition (`tau_I = 0.5 * tau_E`) + `(1 - a_tilde)` gain control.
4. **Internal Forward Model (FM) + GPi Brake + Spike-Frequency Adaptation (SFA)**: Resting hyperpolarization thresholds on `FM`/`I_gpi` + cellular SFA/mutual competition on `FM_L/FM_R (48, 49)` for selective VTE hesitation on Conflict trials.
5. **FlyWire Graft Readiness**: Declarative `PORT_MAP` + `export_plastic_edges()` emitting `<= 64` sparse E→E edges (well under the `<= 256` v0.5 overlay budget).

## Locked 3-Gate Falsification Audit (`K_test = 16` Unseen Cues, 128 Episodes, Fixed 40 Trials, `seed = 42`)

Payoff table unchanged from v0.3 (`R_food = +18`, `R_poison = -24`, `c_commit = -1.5`, `c_pause = -0.60`, `c_abort = -12.0`, `conflict_prob = 0.30`). Hard inter-trial `h = 0` reset enforced on rows 1–6 and 8.

| Condition | Gain | Surv | `std_acc` | `conf_acc` | `rev(swap0 / swap2 / 3–8)` | `TTC` | `Pause(C/S)` | `altC` | `dale_v` |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| **`1_Champion_Intact`** | **`+346.27`** | **`1.00`** | **`0.827`** | **`0.817`** | **`0.003 / 0.996 / 1.000`** | **`1.2`** | **`2.56 / 0.00`** | **`0.29`** | **`0`** |
| `2a_Negative_Gen0Prior` | `+216.93` | `0.97` | `0.763` | `0.695` | `0.048 / 0.933 / 0.953` | `1.6` | `1.63 / 0.00` | `0.35` | `0` |
| `2b_Negative_TrueRandom` *(zero prior)* | `-174.42` | `0.10` | `0.511` | `0.487` | `0.516 / 0.497 / 0.513` | `1.4` | `0.00 / 0.00` | `0.00` | `0` |
| `3_Negative_FrozenEvolved` (`η≡0`) | `-185.58` | `0.08` | `0.489` | `0.513` | `0.484 / 0.503 / 0.487` | `1.4` | `0.00 / 0.00` | `0.00` | `0` |
| `4_AblationA_PlasticityFrozen` (`P_mb=0`) | **`-186.45`** | `0.03` | `0.502` | `0.501` | `0.505 / 0.525 / 0.506` | `0.8` | `1.27 / 0.00` | `0.11` | `0` |
| `5_AblationB_VTESevered` (`FM_out=0`) | **`+111.05`** | `0.84` | `0.758` | **`0.483`** | `0.161 / 0.772 / 0.804` | `1.7` | **`0.00 / 0.00`** | `0.00` | `0` |
| `6_AblationC_ForcedNoPause` | **`+120.56`** | `0.84` | `0.759` | **`0.499`** | `0.178 / 0.765 / 0.815` | `1.7` | **`0.00 / 0.00`** | `0.00` | `0` |
| `7_LongHorizon_660NoReset` (`T=660`) | `+1421.52` | `0.91` | `0.779` | `0.624` | `0.094 / 0.868 / 0.901` | `1.6` | `1.17 / 0.00` | `0.39` | `0` |
| `8_EndogenousConflict_NoObs22` *(zero-shot)* | `+160.02` | `0.87` | `0.796` | `0.689` | `0.048 / 0.896 / 0.943` | `1.5` | `2.01 / 0.67` | `0.29` | `0` |

## Honest Boundaries & Remaining Gaps
1. **`alt_conf_rate = 29%`** on `1_Champion_Intact` (vs `35%` stretch bar; reaches `39%` on `T=660` no-reset): once `P_mb` reaches `100.0%` post-reversal sharpness, `pause=1` (`clarity=0.35`) already resolves the winning arm, naturally reducing `pause=1 → 2` sign flips.
2. **Zero-shot endogenous conflict (`obs[22]=0`)**: without retraining, pure L/R sensory cosine overlap already lifts `conf_acc` by `+20.6 pp` (`48.3% → 68.9%`) and achieves `3.0×` selective pausing (`2.01 / 0.67`); training directly under endogenous conflict is deferred to v0.5.

## Reproduce
```bash
cd evo-mind
python -m evo_mind.evolve
```
