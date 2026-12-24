# Scaling Local Optimizers Up

> **Main Paper Repository** for ***Scaling Local Optimizers Up: Zero-Retrain Transfer, Metabolic Regimes, and Capacity Scaling in Kilobyte-Scale Local Plasticity Rules***

---

## Overview

Modern deep learning scales **static network weights** up while relying on global backpropagation (and, in learned-optimizer work such as VeLO, global-gradient update rules). Building directly on the 35-year lineage of **evolved and meta-learned local synaptic plasticity** (`Bengio 1990`, `Miconi 2018`, `Najarro & Risi 2020`, `VSML 2021`, `MLSP 2026`), we push one concrete step forward: **scaling a compact, backprop-free 3-cell *local* optimizer (`1–4 KB` of immutable rule parameters) up** across runtime width, depth, physical metabolic regimes, and rule capacity itself.

Instead of encoding task knowledge in static weights, an outer bilevel loop (truncated meta-gradients or strictly backprop-free zero-order PGPE/CMA-ES evolution) searches for a tiny **3-cell local plasticity family**—a neuron dynamics & block-routing cell ($C_\theta$), a local 3-factor metaplastic synapse cell ($L_\phi$), and a continuous output gate ($G_\omega$). At deployment, networks initialize with random bottom-up projections and zero top-down predictors, adapting online with **zero inner-loop backpropagation and zero Softmax inside the plastic core**.

We evaluate this paradigm across two independent wings—**continuous embodied sensorimotor streams ([`streamdna`](https://github.com/EdwardOptimization/streamdna))** and **pure continuous streaming language ([`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm))**—subjected to automated leakage and invariance audits (`7` checks embodied, `6` checks language).

---

## Four Empirical Scaling Dimensions (Locked 3-Seed `ddof=1` Summary)

| Dimension | Embodied Wing ([`streamdna`](https://github.com/EdwardOptimization/streamdna), `v7.1 G1-r5`, C++17/CUDA FP64, `2.50 KB`) | Language Wing ([`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm), `v6` PGPE, PyTorch `no_grad`, `1.04–4.02 KB`) |
|---|---|---|
| **1. Zero-Retrain Width Transfer ($D$)** | **`32×` width sweep (`D = 64 → 2048`, `0` runtime `malloc`, FP64)**: Gate-1 `Vis_B/N` **`74.5% → 100.0%`** ($R^2 = 0.9994$, extrap MAE `0.4%`), `Vis_O` **`69.9% → 97.7%`**, **`WM_Dist 58.3% → 93.1%` (+34.8 pp, $R^2 = 0.980$)**, `PostRd_Hard 3.7% → 64.8%` (`D=1024`), while `Act` drops `59.2% → 47.2%` yielding **`3.26×` real C++ wall-clock speedup** (`3.24 ms/t` inf). Zero-shot on **3D MuJoCo (`Gate-2`)**: `VisR2 +0.701 → +0.861`, `ValCorr +0.183 → +0.504` | Trained at `D = 64`, tested zero-retrain at `D = 128 → 256 → 512 → 1024` (`B = 8` matched, `v6 Base 2.03 KB`): 64-pair continual Top-1 rises **`79.0% → 92.8% → 99.2% → 99.7%`** (power law $R^2 = 0.9973$ on cos); unseen `wiki_test` open-ended English generation (`D = 128..1024`, no bank) climbs **`F1 42.9% → 53.8% → 66.2% → 66.6%`**, **`ExactNN 79.9% → 97.2%`** ($R^2 = 0.9980$) |
| **2. Depth Transfer ($L$)** | `L3_Std → L4_Deep {280,128×3}` keeps `seq = 100%`, `OOD = 100%`, `post_rd 29.6%`, `WM_Dist 63.2%`, with an honest `-13.9 pp` novel-vision gap (`81.9% → 68.1%`) | Transfers stably across unseen `L = 2..8` (`gap=6` Top-1 `63.9–68.1%`, up from `v5` BPTT `53%`); **honest negative**: `No-TD` ablation is nearly identical (`td_gain ≈ 0`), indicating shallow membrane persistence rather than multi-hop TD modulation |
| **3. Metabolic & Timing Regimes** | Sweeping unconditional `-c_ATP · act_frac` across `{-2.5, -5.0, -8.0}` reveals a sharp regime transition: dense (`~98%` active) → sweet spot (`G1-r5`, `53.6–57.3%` active, high Vis + `WM_Dist`) → 1-of-8 WTA collapse (`33–40%` active, `WM_Dist = 0%`) | Without external `K_denoise`/`sigma_k` schedules, `v5` BPTT collapses to tick 1 (`0%` sharp hit), whereas `v6 Large (4.02 KB)` autonomously waits `2.00 ticks` on 3/3 seeds (`sharp_hit 21.6%`, `cov 84.4%`, Story `nn_valid 94.4%`) |
| **4. Rule-Capacity Scaling ($|\text{DNA}|$)** | `1.125 KB (v7.0)` → `2.50 KB (v7.1, + (1-m) metaplasticity)` expands the Gate-1 Pareto frontier (`10×` metaplastic attenuation; joint capacity + metaplasticity shift) | **`9/9` live seeds (`0` collapses)** across `1.04 → 2.03 → 4.02 KB`: Gate 1 `C64` climbs `+0.233 → +0.254 → +0.271`; Gate 2a Earliest A jumps **`49.8% → 95.0% / 95.0%`** (beating `Tuned Delta 81.9%` & `no_m 60.4%`); raw bytes hit `73.5–73.6%` (`== Delta`). On Gate 2b Real 4-Doc Wiki under fixed 320 PGPE gens, `Small 1KB (+0.711)` beats `Base (+0.576)` & `Large (+0.537)` (zero-order search-dimension trade-off) |

> **Full Disclosure & Completed Strengthening Suite (`v0.3`)**:
> - **Baselines & Controls**: Frozen `v6 Base (2.03 KB)` beats both **`TTT-Linear`** and **`Gated DeltaNet`** on streaming concepts, raw bytes, Earliest-Domain retention (`+0.776` vs. `+0.585 / +0.510`), and Gate 4c unseen Wiki OpenGen (`66.2%` vs. `26.4% / 44.7%` F1), and still beats `Delta` under **Always-Learning (`learn = True` every tick, zero oracle mask: `+0.666` vs. `+0.494`)**. Honestly disclosed: $O(D^2)$ non-local `Online RLS` wins linear-associative recall (`89.2%` F1) while collapsing on streaming text (`+0.141`), and an offline backprop Transformer (`495K` params) wins static byte prediction (`3.13 BPB` vs. `6.07 BPB`) while collapsing to `0.0%` ExactNN after context reset.
> - **Controlled Multimodal Grounding (`M = 1 → 4`, zero encoder confound)**: Adding correlated continuous channels cuts passes-to-80% from `>16 → 6.3` and raises post-wipe Top-1 from **`37.9% → 78.1%` (`+40.2 pp`)**.
> - **Low-Precision Plasticity**: `FP16/BF16` are **100% lossless**; **`INT8` (+ stochastic rounding)** retains `73.5%` raw bytes and `76.5%` Top-1; post-hoc **`INT4`** collapses on 64D metaplasticity (motivating quantization-aware outer evolution).
> - **Peripheral Boundary**: The raw 8-bit byte track (`D_0 = 8`) is 100% Softmax-free end-to-end; the 64D sentence-concept track uses an *external, frozen* Transformer autoencoder strictly outside the plastic core.

---

## Repository Map (3-Repository Architecture)

1. **This Repository ([`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up)) — Distilled Manuscript & Synthesis**
   - [`paper/scaling_local_optimizers_up.md`](paper/scaling_local_optimizers_up.md): Complete **`v0.3.5`** peer-review-hardened manuscript (locked 3-seed `v6` PGPE, 5-part strengthening suite, and `StreamDNA v7.1` `32×` `D=64→2048` power-law & Gate-2/3 audits).
   - `figures/`: [`fig_v71_deployment_scaling.png`](figures/fig_v71_deployment_scaling.png), [`fig6_bptt_vs_pgpe_scaling.png`](figures/fig6_bptt_vs_pgpe_scaling.png), and [`fig7_reviewer_defusal.png`](figures/fig7_reviewer_defusal.png).
2. **Embodied Wing ([`streamdna`](https://github.com/EdwardOptimization/streamdna)) — C++17 / CUDA Code, 3D MuJoCo & Technical Report**
   - `core/streamdna_v7.hpp`, `tests/test_anti_crutch.py` (7-check audit), IEEE FP64 blind audits, zero-`malloc` `Used`-only state snapshots, and full chronological falsification archive (`JOURNEY.md`, `paper/streamdna_tech_report.pdf`).
3. **Language Wing ([`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm)) — Zero-Softmax Continuous LM Code & Technical Report**
   - `core/continuous_brain_v5.py` / `v6.py`, `tests/test_anti_crutch_lm.py` (6-check audit), `v1 → v6` chronological commits on `research/experiments`, clean release on `main`, and the `v0.3` reviewer-defusal baseline/ablation suite.
