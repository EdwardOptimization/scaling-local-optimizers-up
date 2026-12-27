# Scaling Local Optimizers Up: From Zero-Retrain Deployment Power Laws to Six-Stage Physical Digital Phylogeny in Kilobyte-Scale Local Plasticity Genomes

**Flagship Synthesis Paper (`v1.0`) — `EdwardOptimization/scaling-local-optimizers-up`**  
**Author**: Edward (`EdwardOptimization@gmail.com`) · **Date**: December 2026

> **The 4-Repository Research Program:**
> - **Flagship Umbrella Paper (`v1.0`, This Repo)**: [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up) ([`PDF`](scaling_local_optimizers_up.pdf))
> - **Full Standalone Embodied Paper (`StreamDNA`)**: [`streamdna`](https://github.com/EdwardOptimization/streamdna) ([`PDF`](https://github.com/EdwardOptimization/streamdna/blob/main/paper/streamdna_digital_phylogeny.pdf))
> - **Language Technical Report (`Bilevel-LM`)**: [`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm) ([`Report PDF`](https://github.com/EdwardOptimization/bilevel-llm/blob/main/paper/bilevel_lm_streaming_language.pdf))
> - **3D Body & Speech Technical Report (`basic-mind`)**: [`basic-mind`](https://github.com/EdwardOptimization/basic-mind) ([`Report PDF`](https://github.com/EdwardOptimization/basic-mind/blob/main/paper/embodied_self_healing_and_inner_speech.pdf))

---

## Abstract

Modern deep learning scales *static network weights* trained offline via global backpropagation, while learned-optimizer work (e.g., VeLO) scales *global-gradient* update rules. Motivated by the biological genomic bottleneck (Zador, 2019), we study an orthogonal paradigm: **scaling compact, backprop-free *local* optimizers (`252 B – 16 KB` of immutable rule parameters)** that initialize blank/random runtime networks and adapt synapses strictly locally online during a lifetime (**zero inner backpropagation, zero Softmax inside plastic cores**). Synthesizing our four-repository empirical program across streaming language (`bilevel-llm`), 3D MuJoCo bodies/hands & `16 kHz` articulatory speech (`basic-mind`), and minimal two-cell digital phylogeny (`streamdna`), we report five unfiltered multi-seed (`ddof = 1`) findings:

1. **Zero-Retrain Ultra-Wide Deployment Power Laws**: Freezing `2–4 KB` rules trained at `D = 48–64` and widening runtime layers **`32×` (`D = 64 → 2,048`)** in embodied streams ($R^2 = 0.9994$, `WM_Dist 58.3% → 93.1%`, `3.26×` real C++ sparse speedup, zero-shot 3D MuJoCo `VisR2 +0.861`) and **`64×` (`D = 64 → 4,096`)** in streaming language (`256-Pair 30.9% → 99.5 ± 0.1%`, $R^2 = 0.9981$; `16-Doc` WikiText-2 `0.296 → 0.725`, held-out extrapolation MAPE `1.48%`) obeys clean saturating power laws.
2. **Outperforming Online Test-Time-Training Layers & Sub-KB 3D Self-Healing**: Frozen `2–4 KB` language rules beat matched `TTT-Linear` and `Gated DeltaNet` on peripheral-free `Byte-256` (**`4.432` vs. `5.131 / 5.129 BPB`**, `-0.70 BPB`) and unseen Wiki OpenGen (`66.2%` vs. `26.4% / 44.7%` F1), while `256–536 B` embodied rules achieve unseen `24-DoF Hand24 × 90 g` rotation (`K = 0.311`), **`30 s` limb-amputation self-healing ($p = 5.02\times 10^{-5}$)**, emergent shared-air turn-taking ($p = 5.59\times 10^{-9}$), and `3.5 s` overt-silent inner-voice reasoning (`66.7–69.5%`, $u_{\text{throat}}\equiv 0$).
3. **Fixed-Environment DNA Saturation vs. Scaffold Removal**: Cold-starting `1 → 16 KB` in a stationary stream plateaus past `4–8 KB` (`4.544 → 4.722 BPB`), while `StreamDNA v8.0` proves that deleting both hardcoded `(1 - m)` and separate `G_omega` (`Pure-2-Cell`) still solves leak-free `D = 15` one-shot causal attribution (`95.0% → 3.1%` reversed).
4. **Six-Stage `Pure-2-Cell` Physical Digital Phylogeny (`StreamDNA v9.1`, `1–8 KB`)**: Removing all coordinate tags, macro-pathways, and proxy rewards under one energy conservation law ($\max |E_{\text{err}}| \le 3.18\times 10^{-12}$) across six physical biomes unlocks `+29.47` tool-alcove gains (`ΔL_phi = +27.73`), `+26.24` metabolic hidden-interneuron utility, `+2.10` to `+2.61` mean (`+6.03` peak) experienced-elder social gains, **demand-driven `1 → 2 → 4 → 8 KB` neutral gene duplication (`+9.66` on Stage 6)**, and zero-forgetting 6-biome retention.
5. **Cross-Universe Transfer Boundaries**: 2D-evolved `v9.1` champions transfer positive scalar-hormone error suppression zero-shot to unseen 3D MuJoCo quadrupeds and 16-DoF hands (`4/4` `ΔL_phi > 0` up to `+57.37`) and `8.5×` AV OOD silence, while cleanly falsifying zero-shot 16-D AV waveform alignment (`Q4 Cos = 0.000 ± 0.003`).

---

## 1. Architectural Progression: From Macro-Pathways to `Pure-2-Cell`

> **Governing Thesis (*Intelligence as Online Adaptability*)**: *Intelligence is not static stored knowledge, nor an archive of frozen world facts, but the rate of online adaptation per unit of physical consequence; every bit of information encoded inside a compact digital genome exists solely to maximize online adaptability across arbitrarily scaled, unseen runtime worlds.*

| Repository & Document | Genome Architecture | Runtime Substrate | Primary Empirical Discovery |
|---|---|---|---|
| **`bilevel-llm`** (Technical Report) | 3-Cell Predictive Stack (`1.04–16.04 KB`) | PyTorch `no_grad` (`D = 64 → 4,096`) | `64×` width power laws ($R^2 = 0.9981$); peripheral-free `Byte-256 4.432 BPB`; `4–8 KB` stationary saturation |
| **`basic-mind`** (Technical Report) | Domain Micro-Rules (`252–552 B`) | Native C++17 MuJoCo 4.2.0 + `16 kHz` Klatt | `30 s` limb-amputation healing ($p = 5.02\times 10^{-5}$); `24-DoF` hand (`K = 0.311`); turn-taking & `3.5 s` silent speech |
| **`streamdna`** (Full Standalone Paper) | 3-Cell (`v7.1/v8`) → **`Pure-2-Cell` (`v9.1`, `1–8 KB`)** | C++17 / `sm_120` CUDA (`0` `malloc`, `1.30M t/s`) | `32×` width power laws; `D = 15` credit; 6-stage physical phylogeny; `1 → 8 KB` neutral duplication; 3D/AV exam |
| **`scaling-local-optimizers-up`** (Flagship `v1.0`) | Cross-Domain Synthesis | Unified Adversarial Audit Protocol | Unifying deployment power laws, scaffold-removal trajectory, and scalar-hormone vs. vector-residual boundary |

---

## 2. Empirical Axis 1 — Zero-Retrain Ultra-Wide Deployment Power Laws (`32×` & `64×`)

![StreamDNA v7.1 32x Zero-Retrain Scaling](../figures/fig_v71_deployment_scaling.png)
![Bilevel-LM v7 64x Zero-Retrain Ultra-Wide Scaling](../figures/fig9_ultrawide_64x_scaling.png)

- **Embodied `32×` Width Sweep (`StreamDNA v7.1`, `2,560 B`, `D = 64 → 2,048`, IEEE FP64, `0` `malloc`)**: `Vis_B 74.5% → 100.0%` ($R^2 = 0.9994$, held-out MAE `0.004`), `Vis_O 69.9% → 97.7%`, `WM_Dist 58.3% → 93.1%` ($R^2 = 0.9804$), active blocks `59.2% → 47.2%` (**`3.26×` real C++ wall-clock speedup** at `D = 2048`), and zero-shot 3D MuJoCo `VisR2 +0.701 → +0.861`.
- **Language `64×` Width Sweep (`Bilevel-LM v7`, `2–4 KB`, `D = 64 → 4,096`, `torch.no_grad()`)**: `256-Pair` conflicting recall `30.9% → 99.5 ± 0.1%` ($R^2 = 0.9981$), `512-Pair 16.5% → 81.6%` ($R^2 = 0.9933$), `16-Doc` WikiText-2 `0.296 → 0.725` ($R^2 = 0.9971$, held-out MAPE **`1.48%`**), unseen Wikipedia OpenGen (`v6`) `42.9% → 66.6%` F1 (`97.2%` ExactNN), and peripheral-free `Byte-256` **`4.432 BPB` (`Q4 = 4.02`)** at `D = 256–512` (`393K` plastic synapses).

---

## 3. Empirical Axis 2 — 3D Self-Healing Bodies, Speech, Baselines & Hardware Regimes

![Strengthening Suite & 1-16 KB Saturation](../figures/fig7_reviewer_defusal.png)
![v7 1-16 KB Capacity Saturation](../figures/fig8_v7_deep_bpb_and_16kb_scaling.png)

- **Sub-Kilobyte 3D Self-Healing & Articulatory Speech (`basic-mind`, `252–552 B`)**: Shared-trunk zero-residual microcolumns (`256 B`) scale zero-retrain across `M = 8 → 64` in 3D MuJoCo ($p_{\text{Holm}} \le 9.46\times 10^{-4}$) and rotate unseen `24-DoF Hand24 × 90 g` spheres at `K = 0.3107` (`30.6%` pass); unified `288–352 B` `L_phi`-mirrored `BodyDNA` breaks the **`30 s` limb-amputation self-healing wall** (unseen `Hex12` $p = 5.02\times 10^{-5}$, `2.61–2.91×` hand mirror gain); `472–536 B` `Omni` genomes evolve shared-air turn-taking ($p = 5.59\times 10^{-9}$) and `3.5 s` overt-silent inner-voice critique (`66.7–69.5%`, $u_{\text{throat}}\equiv 0$), while exposing a `-13.5 pp` crosstalk tax when `V1/A1` merge densely inside macro-scaffolded C++ pathways.
- **Head-to-Head Modern Baselines, Multimodal Grounding & Quantization (`bilevel-llm`)**: Frozen `2–4 KB` rules beat `TTT-Linear` and `Gated DeltaNet` on `Byte-256` (`4.432` vs `5.131 / 5.129 BPB`), conflict retention (`+0.822` vs `+0.585 / +0.510`), and OpenGen (`66.2%` vs `26.4% / 44.7%` F1); `M = 1 → 4` multimodal channels cut sample complexity `>2.7×` (`+40.2 pp`); `FP16/BF16` plasticity is 100% lossless and `INT8 (+SR)` retains `73.5%` raw bytes / `76.5%` Top-1, while offline `495K` Transformer (`3.130 BPB` static, `0%` post-reset), `Online RLS` (`89.2%` linear recall, `+0.141` prose), `L = 2..8` `td_gain ≈ 0`, and post-hoc `INT4` define clear empirical boundaries.

---

## 4. Empirical Axis 3 — Six-Stage `Pure-2-Cell` Digital Phylogeny & Cross-Universe Exam (`StreamDNA v9.1`)

![StreamDNA v9.1 Six-Stage Phylogeny](../figures/fig_v91_phylogeny_s1_to_s6.png)
![StreamDNA v9.1 Cross-Universe Exam](../figures/fig_v91_cross_universe.png)

- **Resolving Both Scaffolds and Stationary Saturation**: Following `StreamDNA v8.0`'s proof that `Pure-2-Cell` solves leak-free `1-Shot D = 15` delayed causal attribution (`95.0% → 3.1%` reversed), `StreamDNA v9.1` (`core/streamdna_v9.hpp`, `18/18` adversarial Gate-0 checks, `15/15` negative mutations, 40-wire birth permutation) evolves a `1,040 B` index-symmetric `Pure-2-Cell` graph under **one physical energy conservation law** across six biomes (`S1` Tidepool → `S2` `τ ∈ [10,200]` Poison & 4-Quadrant RGB XOR → `S3` Randomized Injured Bodies → `S4` Rigid-Body Tools & Deep U-Alcove → `S5` Surviving Experienced Elders → `S6` Shared-Air 2D Wave Acoustics & Uniform-Fracture Coop):
  - Breaks `v9.0`'s Stage 3–6 sparse wall (**`S4: -56.87 → -27.40`, `+29.47`**, `ΔL_phi = +27.73`, `repro = 0.61`; `S202 1,040 B` hits `-7.70`, **`+26.24` metabolic hidden-interneuron gain** over `n48h0`);
  - Extracts zero-reward survival gain from `Experienced Elders` over `Naive Peers` (`+2.10` S5 champs, `+2.61` S6 champs; `S202` **`+6.03` vs Naive / `+10.94` vs Absent**);
  - Demonstrates demand-driven **`1,040 → 2,080 → 4,160 → 8,320 B` (`0.00e+00`) neutral gene duplication** (`+9.66` Stage-6 blind gain on `S303`, while `S202` remains compact at `1,040 B`) and **zero-forgetting retention across all 6 stages `S1..S6` simultaneously**.
- **Zero-Retrain Cross-Universe Transfer Exam (`3D MuJoCo + 16-D Continuous AV`)**: Without editing `core/streamdna_v9.hpp` or retraining (`allocs = 0`, full `40`/`48`-wire random birth permutation), 2D-evolved champions transfer positive scalar-hormone error suppression to unseen **3D MuJoCo `Quad8-3D`** (`S101 +66.60`, `+0.384 m`, tick-200 leg-amputation healing DiD `+1.08`; `3/3` `n64h8 > n48h0`) and **`16-DoF Hand16-3D`** (`4/4` `ΔL_phi > 0`, S6 mean `+22.69`, `S101 +57.37` cutting bad spin `3.5×`) plus `8.5×` AV OOD silence restraint (`0.118`), while 16-D AV next-frame cosine stays at chance (`0.000 ± 0.003`)—isolating the exact first-principles boundary between a global metabolic hormone (`blood_dE`) and per-synapse local predictive residuals.
