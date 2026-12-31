# evo-mind (v0.3 Probe) — 4-in-1 Dale-Law Plastic Micro-Brain

> Sub-module of `fly-reasoning` exploring **within-lifetime 3-factor synaptic plasticity**, **Thalamic k-WTA physical competition**, and **Forward-Model / GPi VTE gating** in a 64-neuron GPU-vectorized PyTorch micro-brain (`52 E / 12 I`, 100% Dale's Law).

## Locked 3-Gate Falsification Audit (Unseen `K_test=16` Cues, 128 Episodes, Hard Inter-Trial `h=0` Reset)

| Variant | Net Energy Gain | Survival | Std Acc | Conf Acc | Reversal (`swap+0 / +2 / +3..8`) | Mean TTC | Pause (C/S) | Dale Violations |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Champion Intact (v0.3)** | **`+9.28`** | **`38%`** | **`65.9%`** | `50.3%` | **`19.5% → 61.6% → 75.8%`** | **`2.0`** | `0.00 / 0.00` | **`0`** |
| **2. Negative: Random** | `-329.59` | `0%` | `62.3%` | `0.0%` | `42.9% / 81.8% / 60.0%` | `99.0` | `3.30 / 2.69` | `0` |
| **3. Negative: Frozen-Weight Evolved (`η≡0`)** | `-213.84` | `5%` | `51.0%` | `49.4%` | `51.5% / 49.7% / 51.4%` | `1.5` | `0.00 / 0.00` | `0` |
| **4. Ablation A: Plasticity Frozen (`P_mb=0`)** | **`-227.62`** | **`5%`** | **`50.4%`** | `48.7%` | **`50.8% / 48.1% / 50.7%`** | `1.4` | `0.00 / 0.00` | `0` |
| **5. Ablation B: VTE Loop Severed** | `+12.23` | `40%` | `66.1%` | `50.3%` | `19.6% / 61.5% / 75.9%` | `2.0` | `0.00 / 0.00` | `0` |
| **6. Ablation C: Forced No Pause** | `+9.28` | `38%` | `65.9%` | `50.3%` | `19.5% / 61.6% / 75.8%` | `2.0` | `0.00 / 0.00` | `0` |

## Honest Verification Verdict
- **Gate 1 (Within-Lifetime Reversal on Unseen Cues) — PASSED (Core Mechanism Verified)**: Accuracy drops to `19.5%` on the exact swap trial (proving genuine adherence to the prior unseen cue mapping) and recovers to `75.8%` within `TTC = 2.0` trials even under hard inter-trial `h = 0` hidden-state resets.
- **Gate 3 (Plasticity Ablation Collapse & Dale Invariant) — PASSED**: Surgically freezing `P_mb` collapses net energy by **`-236.9` points** (`+9.28 → -227.62`) and drops post-reversal recovery to chance (`50.7%`), matching the frozen-weight evolved negative control (`-213.84`). Zero Dale's Law sign violations across all steps.
- **Gate 2 (VTE Hesitation) — NOT YET PASSED (Honest Economic Finding)**: Although selective pausing emerged transiently at gen 5 (`pause C/S = 0.97 / 0.00`), under a fixed-step horizon (`T = 100`) spending 2 steps pausing forfeits a full future Standard trial (`+16.5` EV), so OpenAI-ES rationally eliminated pausing by gen 10. Next iteration should switch from fixed-step to **fixed-trial-count episodes** so deliberation does not forfeit future foraging trials.

## Quick Reproduction (PyTorch CUDA)
```bash
cd evo-mind
python -X utf8 -m evo_mind.evolve
python -X utf8 -m evo_mind.evaluate
```
