# Scaling Local Optimizers Up

📄 **Flagship Paper (`v1.0`)**: [**PDF (`paper/scaling_local_optimizers_up.pdf`)**](paper/scaling_local_optimizers_up.pdf) · [**Markdown (`paper/scaling_local_optimizers_up.md`)**](paper/scaling_local_optimizers_up.md) · [**LaTeX (`paper/scaling_local_optimizers_up.tex`)**](paper/scaling_local_optimizers_up.tex)  
🧭 **How We Got Here (45-Day Research Journey)**: [**English (`RESEARCH_JOURNEY.md`)**](RESEARCH_JOURNEY.md) · [**中文演进纪实 (`docs/RESEARCH_JOURNEY.zh-CN.md`)**](docs/RESEARCH_JOURNEY.zh-CN.md) · **Phylogeny Spec**: [`docs/V9_BITTER_LESSON_PHYLOGENY.md`](docs/V9_BITTER_LESSON_PHYLOGENY.md)

### 4-Repository Research Program
| Role | Repository | Core Focus & Key Artifact |
|---|---|---|
| **Flagship Paper (`v1.0`, This Repo)** | [**`scaling-local-optimizers-up`**](https://github.com/EdwardOptimization/scaling-local-optimizers-up) | Umbrella synthesis uniting zero-retrain deployment power laws, scaffold removal, and 6-stage physical digital phylogeny ([`PDF`](paper/scaling_local_optimizers_up.pdf)) |
| **Full Standalone Embodied Paper** | [**`streamdna`**](https://github.com/EdwardOptimization/streamdna) | `v7.1` (`32×` `D=64→2048` power laws), `v8.0` (`Pure-2-Cell` `D=15` attribution), **`v9.1` (`1–8 KB` 6-stage physical phylogeny + 3D MuJoCo / AV cross-universe exam)** ([`PDF`](https://github.com/EdwardOptimization/streamdna/blob/main/paper/streamdna_digital_phylogeny.pdf)) |
| **Language Technical Report** | [**`bilevel-llm`**](https://github.com/EdwardOptimization/bilevel-llm) | Zero-Softmax `no_grad` streaming language (`1–16 KB`), **`64×` (`D=64→4096`) width power laws ($R^2 = 0.9981$)**, peripheral-free `Byte-256` (`4.432 BPB` vs `TTT-Linear 5.131`) ([`Report PDF`](https://github.com/EdwardOptimization/bilevel-llm/blob/main/paper/bilevel_lm_streaming_language.pdf)) |
| **3D Body & Speech Technical Report** | [**`basic-mind`**](https://github.com/EdwardOptimization/basic-mind) | `252–552 B` 3D MuJoCo self-healing bodies (`30 s` amputation $p = 5.02\times 10^{-5}$), `24-DoF` dexterous hands (`K = 0.311`), `16 kHz` Klatt speech & `3.5 s` silent inner speech ([`Report PDF`](https://github.com/EdwardOptimization/basic-mind/blob/main/paper/embodied_self_healing_and_inner_speech.pdf)) |

---

## Overview

Modern deep learning scales **static network weights** via offline global backpropagation, while learned-optimizer work (e.g., VeLO) scales *global-gradient* update rules. Inspired by the biological **genomic bottleneck** (Zador, 2019) and 35 years of evolved/meta-learned local synaptic plasticity (`Bengio 1990`, `Miconi 2018`, `Najarro & Risi 2020`, `VSML 2021`), this research program investigates an orthogonal scaling paradigm: **scaling compact, backprop-free *local* optimizers (`252 B – 16 KB` of immutable rule parameters)** across runtime network width, depth, metabolic sparsity regimes, ecological complexity, and genome capacity itself.

At deployment, networks initialize with zero or random untuned synapses and adapt strictly locally online (**zero inner-loop backpropagation, zero Softmax, zero tokenizers in embodied/byte streams, zero runtime `malloc` in C++ cores**). Every claim is backed by automated leakage/invariance/mutation-trap suites, SHA-256 checkpoint manifests, unfiltered all-seed reporting (`ddof = 1`), and explicit disclosure of negative results and transfer boundaries.

---

## Five Empirical Findings Across the 4-Repository Program

| Empirical Axis | Key Measured Results (Unfiltered Multi-Seed `ddof = 1`) | Honest Disclosed Boundaries |
|---|---|---|
| **1. Zero-Retrain Ultra-Wide Power Laws ($D$)** | **Language (`64×`, `D = 64 → 4,096`, `Bilevel-LM v7`)**: `256-Pair` **`30.9% → 99.5 ± 0.1%`** ($R^2 = 0.9981$), `512-Pair` **`16.5% → 81.6%`** ($R^2 = 0.9933$), `16-Doc` Wiki **`0.296 → 0.725`** ($R^2 = 0.9971$, held-out MAPE **`1.48%`**). **Embodied (`32×`, `D = 64 → 2,048`, `StreamDNA v7.1`)**: `Vis_B` **`74.5% → 100.0%`** ($R^2 = 0.9994$), `WM_Dist` **`58.3% → 93.1%`**, **`3.26×` real C++ sparse speedup**, zero-shot 3D MuJoCo `VisR2 +0.701 → +0.861`. | Short `T = 1,024` single-pass raw-byte warm-up tax at `D = 2048–4096` (`4.432 → 4.717 BPB`); `v7.1` zero-planner canyon pass `0%`. |
| **2. Sub-KB 3D Self-Healing, Hands & Speech (`basic-mind`)** | **`256–352 B` 3D MuJoCo**: `M = 8 → 64` scaling ($p \le 9.46\times 10^{-4}$), unseen `24-DoF Hand24 × 90 g` **`K = 0.311` (`30.6%`)**, **`30 s` limb-amputation DiD ($p = 5.02\times 10^{-5}$)**, `0.47 mm/s` dead-stop brake. **`400–552 B` `16 kHz` Speech**: emergent shared-air turn-taking ($p = 5.59\times 10^{-9}$) & `3.5 s` overt-silent inner-voice critique (`66.7–69.5%`, $u_{\text{throat}}\equiv 0$). | `0%` reactive `90°` cube face-flip; `~900`-line macro-pathway interpreter & `-13.5 pp` dense cross-modal crosstalk tax. |
| **3. Baselines, Grounding & Quantization (`bilevel-llm`)** | Beats matched online **`TTT-Linear`** & **`Gated DeltaNet`** on `Byte-256` (**`4.432` vs `5.131 / 5.129 BPB`**, `-0.70 BPB`), conflict retention, and OpenGen (`66.2%` vs `26.4% / 44.7%` F1); `Always-Learning > Delta`; multimodal `M = 1 → 4` **`+40.2 pp`**; **`FP16/BF16` lossless & `INT8 (+SR)` viable**. | Offline `495K` backprop Transformer wins static byte BPB (`3.130`, `0%` post-reset); $O(D^2)$ `RLS` wins linear recall (`89.2%`); `L=2..8` `td_gain ≈ 0`; post-hoc `INT4` collapses. |
| **4. Rule Saturation (`1 → 16 KB`) & Scaffold Removal (`v8.0`)** | `Bilevel-LM v7` improves `1 → 2 → 4 KB` (`4.691 → 4.544 BPB`) then saturates at **`8 → 16 KB` (`4.693 / 4.722 BPB`)** in stationary streams. `StreamDNA v8.0` solves leak-free `1-Shot D = 15` attribution in **`3-Cell` (`77.5%`, peak `98.8% → 0%`)** and **`Pure-2-Cell` (`62.5%`, peak `95.0% → 3.1%`)** deleting `(1-m)` & `G_omega`. | Cold-start `Pure-2-Cell` has higher single-stage variance; passive EMA traces sit at `25–32%` under 35-distractor multi-cue overwrite. |
| **5. Six-Stage `Pure-2-Cell` Phylogeny & Cross-Universe Exam (`v9.1`)** | `1,040 B` index-symmetric `Pure-2-Cell` (`18/18` adversarial checks, `15/15` mutations, 40-wire birth perm, single physical energy fitness) breaks `S3–S6` sparse wall (**`S4 +29.47`**, `ΔL_phi = +27.73`; **`+26.24` hidden-neuron gain**; **`+2.10–+2.61` mean / `+6.03` peak experienced-elder gain**; **`S303` `1 → 8 KB` neutral duplication `+9.66` on `S6`**; `6/6` zero-forgetting retention). **3D MuJoCo zero-shot**: `S101 +66.60 / +0.384 m / SevDiD +1.08`, `Hand16 4/4 ΔL_phi > 0` (up to `+57.37`), `8.5×` AV OOD silence. | `0` post-birth mitosis beyond `N = 64` (`c_mit = 6.0`); `S6` `n=3` 3D Quad mean `+55.64 < +60.00` static; `16-D` AV next-frame cosine `0.000 ± 0.003` (scalar `blood_dE` vs. vector predictive residual boundary). |

---

## Figures Included in This Flagship Synthesis (`figures/`)

- [`fig_v71_deployment_scaling.png`](figures/fig_v71_deployment_scaling.png): `StreamDNA v7.1` `32×` (`D = 64 → 2,048`) zero-retrain FP64 power laws & zero-shot 3D MuJoCo scaling.
- [`fig9_ultrawide_64x_scaling.png`](figures/fig9_ultrawide_64x_scaling.png): `Bilevel-LM v7` `64×` (`D = 64 → 4,096`) zero-retrain continual-memory power laws & `Byte-256` BPB.
- [`fig6_bptt_vs_pgpe_scaling.png`](figures/fig6_bptt_vs_pgpe_scaling.png) & [`fig7_reviewer_defusal.png`](figures/fig7_reviewer_defusal.png): `v5` BPTT vs. `v6` PGPE, modern baselines (`TTT-Linear`, `Gated DeltaNet`, `RLS`, Transformer), `Always-Learning`, `M = 1 → 4` multimodal grounding, and `FP16/BF16/INT8/INT4` quantization.
- [`fig8_v7_deep_bpb_and_16kb_scaling.png`](figures/fig8_v7_deep_bpb_and_16kb_scaling.png): `Bilevel-LM v7` `1 → 16 KB` fixed-environment saturation boundary.
- [`fig_v91_phylogeny_s1_to_s6.png`](figures/fig_v91_phylogeny_s1_to_s6.png) & [`fig_v91_cross_universe.png`](figures/fig_v91_cross_universe.png): `StreamDNA v9.1` 6-stage `Pure-2-Cell` physical phylogeny (`1 → 8 KB` neutral duplication) and 3D MuJoCo / 16-D AV zero-retrain cross-universe exam.
