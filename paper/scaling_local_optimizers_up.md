# Scaling Local Optimizers Up: Zero-Retrain Transfer, Metabolic Regimes, and Capacity Scaling in Kilobyte-Scale Local Plasticity Rules

**Draft Manuscript — v0.4 (Complete Empirical Release: `Bilevel-LM v6/v7` `1–16 KB` & `64×` `D=64→4096` Power Laws, `StreamDNA v7.1` `32×` `D=64→2048` + `v8.0` `Pure-2-Cell` & Leak-Free `D=15` Causal Attribution, 5-Part Defusal Suite)**

**Companion Code & Full Technical Reports:**
- **Embodied Intelligence Wing (`StreamDNA`)**: `https://github.com/EdwardOptimization/streamdna` (C++17 / CUDA, zero-`malloc`, 3D MuJoCo, `7/7` `v7.1` & `10/10` `v8.0` Codex-audited leakage/invariance gates, `Pure-2-Cell` ablation, full falsification log)
- **Continuous Language Wing (`Bilevel-LM`)**: `https://github.com/EdwardOptimization/bilevel-llm` (Backprop-free & Softmax-free inner brain core, `D_0=8/256` raw bytes + frozen concept peripheral, `6/6` + `7/7` audit gates, `v1 → v7` archive + `64×` ultra-wide sweep)
- **Next-Generation Roadmap (`v9`)**: [`docs/V9_BITTER_LESSON_PHYLOGENY.md`](../docs/V9_BITTER_LESSON_PHYLOGENY.md) (100% Bitter-Lesson `Pure-2-Cell` self-growing phylogenetic ladder)

---

## Abstract

Most recent progress in artificial intelligence has scaled **static network parameters** trained via global backpropagation, while learned-optimizer research (e.g., VeLO) has focused on scaling *global-gradient* update rules. We study a complementary direction: **scaling compact, backprop-free *local* optimizers (`1–16 KB` of immutable rule parameters)** that govern continuous neural dynamics, sparse routing, metaplastic synaptic updates, and output gating at runtime. Optimized via an outer bilevel loop—truncated meta-gradients (`Route B`), strictly backprop-free zero-order evolution (`PGPE`), or hybrid `Staged B → A`—these kilobyte-scale plasticity rules initialize blank/random runtime networks that learn strictly locally online, with **zero inner-loop backpropagation and zero Softmax inside the plastic core**. Across two distinct domains—continuous multimodal embodied streams (`StreamDNA v7.1 / v8.0`, C++17/CUDA FP64) and continuous streaming language (`Bilevel-LM v5 / v6 / v7`, PyTorch `torch.no_grad()`, evaluated on both peripheral-free raw bytes and an external frozen Transformer sentence-concept peripheral)—we investigate four empirical scaling dimensions: (1) **zero-retrain ultra-wide deployment transfer** across **`32×` (`D = 64 → 2,048`)** in embodied control (`Vis_B 74.5% → 100.0%`, $R^2 = 0.9994$; `WM_Dist 58.3% → 93.1%`; `3.26×` real C++ sparse wall-clock speedup; zero-shot 3D MuJoCo `VisR2 +0.701 → +0.861`) and **`64×` (`D = 64 → 4,096`)** in language (`256-Pair` continual recall `30.9% → 99.5 ± 0.1%`, $R^2 = 0.9981$; `512-Pair` `16.5% → 81.6%`; `16-Doc` WikiText-2 `0.296 → 0.725`, held-out extrapolation MAPE `1.48%`; unseen Wikipedia open-ended clause generation `42.9% → 66.6%` F1); (2) **depth generalization (`L = 2 → 8`) and scaffold ablation (`Pure-2-Cell`)**, verifying that removing both hardcoded `(1 - m)` and separate `G_omega` leaves a minimal 2-cell graph rule capable of genuine Codex-audited `D = 15` one-shot delayed causal credit assignment (`95.0% → 3.1%` under reward reversal; `3-Cell` `77.5 ± 21.7%`, peak `98.8% → 0.0%`); (3) **metabolic sparsity regimes** driven by unconditional physical energy penalties and learned output stopping; and (4) **local-optimizer capacity scaling (`1 → 2 → 4 → 8 → 16 KB`)**, where `v7 4 KB` pushes online peripheral-free raw-byte streaming to **`4.432 BPB` (`Q4 = 4.02 BPB`, beating matched `TTT-Linear` `5.131` and `Gated DeltaNet` `5.129` by `0.70 BPB`)**, while honestly exposing a **`4–8 KB` fixed-environment saturation boundary** when scaling DNA from scratch without co-scaling ecological complexity. We report all-seed aggregates (`ddof = 1`), apples-to-apples runtime plastic synapse counts, dead seeds, and baseline losses transparently, and formulate falsifiable hypotheses on multimodal grounding costs, low-precision plasticity, and genotype-bottleneck safety.

---

## 1. Introduction

Scaling laws for neural networks (Kaplan et al., 2020; Hoffmann et al., 2022) have largely been studied under a fixed learning paradigm: **offline global backpropagation** updating **static task weights** that remain frozen at deployment. Even when the optimizer itself is learned (Andrychowicz et al., 2016; Metz et al., 2022, *VeLO*), it still consumes global backpropagated gradients to produce static checkpoints.

Biological nervous systems operate under an inverted computational split—what Zador (2019) terms the **genomic bottleneck**. A genome contains orders of magnitude too few bits to encode $10^{14}$ adult synaptic weights directly; instead, outer evolutionary selection shapes **compact developmental and local synaptic plasticity rules**, while each individual adapts continuously throughout life using strictly local neural activity, prediction residuals, and neuromodulatory/homeostatic signals, without global weight-transport backpropagation or a discrete vocabulary Softmax.

This biological split has inspired a 35-year lineage of **evolved and meta-learned local synaptic plasticity**—from early learned Hebbian rules (Bengio et al., 1990) to differentiable plasticity (Miconi et al., 2018), ES-evolved Hebbian networks (Najarro & Risi, 2020), shared per-synapse micro-networks (Kirsch & Schmidhuber, 2021, *VSML*), and meta-learned stateful plasticity (*MLSP*, 2026). **Our work builds directly on this lineage and pushes it one concrete step forward**: moving from fixed-topology toy RL and feedforward online classification to a unified **3-cell metaplastic predictive-coding architecture** tested across **four scaling dimensions** (zero-retrain width transfer, depth transfer, physical metabolic regimes, and rule-capacity scaling) simultaneously in **embodied 3D continuous control (`StreamDNA`)** and **streaming language modeling (`Bilevel-LM`)**.

Concretely, we ask an empirical question: **if we represent a backprop-free local optimizer as a compact (`1–4 KB`) set of learned micro-circuits and decouple it from runtime network dimensions, how does performance behave as we scale runtime width, runtime depth, metabolic pressure, and the capacity of the local optimizer itself?**

### Scope and Explicit Non-Claims
To prevent confusion with existing literature and keep claims strictly bounded by our evidence:
1. **Distinction from VeLO / Global Learned Optimizers**: Our title refers specifically to *strictly local, backprop-free* synaptic and somatic update rules executed online during a lifetime—not global-gradient learned optimizers for offline SGD.
2. **Peripheral Disclosure**: Inside our plastic brain cores (`core/streamdna_v7.hpp` and `core/continuous_brain_v5/v6.py`), there is strictly zero backpropagation, zero Softmax, zero attention, and zero token embeddings. On the language wing, the **raw 8-bit byte track** (`D_0 = 8`) is 100% peripheral-free end-to-end, whereas the **64D sentence-concept track** relies on an *external, frozen* backprop-trained Transformer autoencoder (with Softmax attention) strictly to map English text to/from unit-sphere vectors $\mathbf{z} \in S^{63}$ (analogous to Meta's Large Concept Models; Barrault et al., 2024).
3. **Scaling Dimensions, Not Claimed Universal Power Laws**: Several of our experimental axes span `2–4` scale points or exhibit non-monotonic regime changes. We therefore frame our findings as **four empirical scaling dimensions** (width transfer, depth generalization, metabolic/timing regimes, and rule-capacity trends) rather than claiming universal parametric scaling laws where data density is insufficient.

### Summary of Contributions
- **A Shared 3-Cell Local-Optimizer Family Across Two Domains (Section 3)**: We instantiate one minimal 3-cell blueprint ($C_\theta$ neuron dynamics & block routing, $L_\phi$ local 3-factor metaplastic plasticity, $G_\omega$ continuous output gate) in both a zero-`malloc` C++17/CUDA embodied cortex (`StreamDNA`) and a continuous language brain (`Bilevel-LM`), transparently documenting every domain-specific engineering difference (Table 1).
- **Automated Leakage & Invariance Audits (Section 3.3)**: We release open-source automated verification suites checking AST purity, sensor-noise Lipschitz bounds, boundary-channel permutation equivariance, and deployment numerical parity—while honestly auditing remaining methodological loopholes (such as external `learn` masks and sensory-prediction vs. gated-output scoring).
- **Empirical Evaluation Across Four Scaling Dimensions (Section 4)**: We report all-seed blind evaluations (`ddof=1`), paired within-seed width scaling (including unseen Wikipedia open-ended clause reconstruction across `D = 128 → 512`), metabolic phase transitions across physical ATP penalties, and `1–4 KB` rule-capacity scaling, alongside candid disclosure of dead seeds, baseline deficits, and outer-loop trade-offs (`BPTT` vs. end-to-end backprop-free `PGPE`).
- **Falsifiable Hypotheses on Grounding, Systems & Safety (Section 5)**: Clearly separated from established results, we formulate concrete testable hypotheses regarding multimodal ambiguity costs, low-precision stochastic plasticity, hybrid disk-plus-synapse memory, and a genotype-bottleneck perspective on alignment safety that directly confronts mesa-optimization.

---

## 2. Related Work

Our work sits at the intersection of six active research lineages; we position our contributions explicitly against each:

1. **Meta-Learned Local Synaptic Plasticity & Evolutionary Neural Plasticity.**
   Learning synaptic update rules dates back to Schmidhuber (1987), Chalmers (1990), and Bengio et al. (1990, 1992), grounded in Baldwin-effect co-evolution of architecture and learning (Hinton & Nowlan, 1987; Soltoggio et al., 2018; Clune, 2019, *AI-GAs*). Closest to our setup are **Najarro & Risi (2020)** and **Pedersen & Risi (2021)** (ES-evolved local Hebbian rules operating in randomly initialized networks), **Miconi et al. (2018, 2019)** and **Confavreux et al. / Jordan et al. / Tyulmankov et al.** (differentiable plasticity via outer meta-gradients), and **Kirsch & Schmidhuber (2021, *VSML*)** / **Sandler et al. (2021)** / **Kirsch et al. (2022)** / **Meta-Learned Stateful Plasticity (*MLSP*, 2026)** (tiny shared per-synapse MLPs with local plasticity states and permutation symmetry, evaluated on feedforward online classification or small RL tasks). *How we differ:* We embed a 3-cell local plasticity family inside an asymmetric, block-sparse predictive-coding stack with metaplastic consolidation and continuous output gating, and systematically study zero-retrain width/depth transfer and rule-capacity scaling (`1 → 4 KB`) across both embodied 3D control and continuous streaming language.

2. **Learned Optimizers & Outer-Loop Optimization.**
   Learned global optimizers (Andrychowicz et al., 2016; Metz et al., 2019, 2022 *VeLO*; Chen et al., 2023 *Lion*) scale meta-learned update rules that still require global backpropagated gradients. Our comparison between truncated meta-gradients (`Route B`) and zero-order evolution (`PGPE`, Sehnke et al., 2010; Salimans et al., 2017) directly replicates and extends the known short-horizon bias and chaotic gradient pathology of unrolled meta-differentiation (Wu et al., 2018; **Metz et al., 2021**, *Gradients are not all you need*; Vicol et al., 2021, *Persistent ES*) in a backprop-free local-plasticity setting.

3. **Fast Weights, Test-Time Training (TTT) & Modern Sequence Memories.**
   From fast-weight programmers (Schmidhuber, 1992; Ba et al., 2016; Schlag et al., 2021) to modern test-time-adapting sequence models—**TTT layers** (Sun et al., 2024), **Gated DeltaNet** (Yang et al., 2024), **Titans** (Behrouz et al., 2025), and **MesaNet** (von Oswald et al., 2025)—recent frontier work updates fast inner memory during inference. *How we differ:* Those models use hand-designed inner update rules (gradient descent or gated delta rules) inside large offline backprop-trained backbones, whereas we replace the hand-designed inner rule with a tiny **learned** local MLP ($L_\phi$) operating in an offline-blank network with no inner backpropagation. Comparing directly against tuned Online RLS, TTT-Linear, Gated DeltaNet, and a matched small Transformer on the same frozen peripheral is part of our active baseline suite.

4. **Predictive Coding, Three-Factor Metaplasticity & Continual Learning.**
   Our bidirectional residual stack draws on predictive coding (Rao & Ballard, 1999; Friston, 2005; Whittington & Bogacz, 2017; Millidge et al., 2022; Song et al., 2024) and bio-plausible three-factor learning (Frémaux & Gerstner, 2016; Bellec et al., 2020, *e-prop*). Our metaplastic consolidation trace $(1 - m)$ relates to cascade models (Fusi et al., 2005; Benna & Fusi, 2016), synaptic intelligence / EWC (Kirkpatrick et al., 2017; Zenke et al., 2017), and metaplastic networks (Laborieux et al., 2021), addressing continual loss of plasticity (Dohare et al., 2024).

5. **Continuous Concept Language Models, Width Transfer & Adaptive Computation.**
   Our language wing's sentence-concept peripheral follows the continuous-latent language paradigm of **Meta Large Concept Models (LCM / SONAR)** (Barrault et al., 2024) and Diffusion-LM (Li et al., 2022), addressing known anisotropy in sentence embeddings (Ethayarajh, 2019) via spherical uniformity. Zero-retrain width transfer relates conceptually to **$\mu$P** (Yang et al., 2022)—except that here the *frozen local plasticity rule* transfers without retraining network weights—and autonomous output stopping relates to **Adaptive Computation Time (ACT)** (Graves, 2016) and **PonderNet** (Banino et al., 2021).

6. **Embodied Grounding, Genomic Bottleneck & AI Safety.**
   We engage symbol grounding and developmental robotics (Harnad, 1990; Brooks, 1991; Smith & Gasser, 2005; Bisk et al., 2020; LeCun, 2022 *JEPA*; Zador, 2019), modern hierarchical VLAs (RT-2, OpenVLA, $\pi_0$), deflationary emergence analyses (Schaeffer et al., 2023), and alignment theory on mesa-optimization, goal misgeneralization, instrumental convergence, and Darwinian selection pressure (Omohundro, 2008; Hubinger et al., 2019; Turner et al., 2021; Langosco et al., 2022; Hendrycks, 2023; Sharma et al., 2023; Greenblatt et al., 2024). Finally, while motivated by Sutton's *Bitter Lesson* (2019), we note an explicit nuance: our 3-cell topology is itself a structural prior, chosen specifically to push hand-designed plasticity mechanics down into a small searchable program.

---

## 3. Method: A Shared 3-Cell Local-Optimizer Family

### 3.1 Shared Mathematical Abstraction

Both wings instantiate an arbitrary-depth predictive stack of $L$ layers with widths $[D_0, D_1, \dots, D_{L-1}]$ partitioned into hardware blocks of size $B$, governed by three immutable SiLU micro-circuits $\Theta = (\theta, \phi, \omega)$ frozen throughout each individual's life:

1. **Pure Physical Sensory Boundary (Zero Layer-0 Loopback)**: Observed sensory inputs $\mathbf{x}_0^{\text{ext}}$ with presence mask $\mathbf{m}_0 \in [0,1]^{D_0}$ enter bottom-up without feeding unobserved top-down predictions $\hat{\mathbf{x}}_0$ back into Layer 0 (preventing high-energy visual hallucinations from drowning weaker modalities during cross-modal inference).
2. **Asymmetric Predictive Stack ($W_{\text{bu}} \neq W_{\text{td}}^\top$)**: Bottom-up projections $W_{\text{bu}}^{(l)}$ initialize as isotropic unit-norm random vectors (not zero), while top-down temporal predictors $W_{\text{td}}^{(l)}$ initialize strictly at $\mathbf{0}$ and predict $\mathbf{x}_{\text{pred}}^{(l)}(t) = W_{\text{td}}^{(l)} \mathbf{h}^{(l+1)}(t-1)$ from previous-tick sparse activity.
3. **Neuron Cell $C_\theta$ & Block-Local Routing**: Maps per-neuron state, bottom-up/top-down drives, running rate, and continuous depth/timescale coordinates $(c_{\text{depth}}, c_{\text{time}})$ to membrane leak $\lambda_k$, drive, block competition thresholds $(\theta_{\text{rel}}, \theta_{\text{flr}})$, and spontaneous noise amplitude $\sigma_k^{\text{spont}}$. Contiguous blocks compete via $g_b = \text{ReLU}(S_b - (\bar{\theta}_{\text{rel}} S_{\max} + \bar{\theta}_{\text{flr}}))$, producing exact zeros on losing blocks.
4. **Local 3-Factor Metaplastic Synapse Cell $L_\phi$**: For each active presynaptic unit ($x_{\text{pre}} > 0$), computes local updates $(\Delta w, \Delta m)$ from $(x_{\text{pre}}, e_{\text{loc}}, \hat{y}, w, m, r_l, \text{context}, 1)$:
   $$\Delta w_{\text{raw}} = (1 - m)\, \tanh(|x_{\text{pre}}|)\Big(\tanh(e_{\text{loc}})\tanh(o_0) - \text{relu\_tanh}(o_1)\, w\Big), \qquad \Delta m_{\text{raw}} = \tanh(|x_{\text{pre}}|)\tanh(o_2)$$
   Here $x_{\text{pre}} = 0 \Rightarrow \Delta w = \Delta m = 0$ (exact presynaptic locality), and $e_{\text{loc}} = 0 \Rightarrow$ zero Hebbian drive (note: learned weight decay and consolidation updates can still remain non-zero at $e_{\text{loc}} = 0$ if selected by outer optimization).
5. **Autonomous Output Gate $G_\omega$**: Reads scalar boundary/top-layer summaries and outputs $g_{\text{out}} = \text{relu\_tanh}(o) \in [0, 1)$, gating external emission $\mathbf{x}_0^{\text{out}} = g_{\text{out}} \cdot \hat{\mathbf{x}}_0$.

> **Bitter-Lesson Disclosure — Physical Degrees of Freedom vs. Compute-Constrained MVP Scaffolds.**
> While local multi-state synaptic memory (`w` plus slow internal state `m`; Fusi et al., 2005) and energy-constrained lateral inhibition are fundamental physical degrees of freedom, we explicitly note that **three specific mathematical forms above remain lightweight structural compromises chosen to make outer search tractable under single-GPU MVP compute budgets**: (i) hardcoding multiplicative `(1 - m)` attenuation rather than letting $L_\phi$ discover arbitrary `(w, m) → (Δw, Δm)` consolidation dynamics; (ii) using block-level $S_{\max}$ competition rather than emergent local excitatory/inhibitory (E/I) microcircuits; and (iii) isolating a separate scalar output gate $G_\omega$ rather than absorbing emission/motor thresholds directly into output neurons' $C_\theta$ (reducing 3-cell to 2-cell). We view all three as temporary scaffolds that **larger outer-loop compute and higher-capacity rules should systematically ablate and remove**.

### 3.2 Exact Implementation Comparison (Full Disclosure)

Rather than claiming two identical codebases, **Table 1** documents the exact architectural differences between our two domain implementations:

| Component | `StreamDNA v7.1` (`core/streamdna_v7.hpp`) | `Bilevel-LM v5 / v6` (`core/continuous_brain_v5/v6.py`) |
|---|---|---|
| **Runtime Substrate** | Native C++17 / CUDA flat arena (`0` runtime `malloc`), FP64 blind audit | PyTorch (`torch.no_grad()` deployment), FP32 |
| **Serialized Rule Size** | `640` floats (`2,560 B`; `630` active + `10` alignment padding) | `small 265 f32 (1.04 KB)` / `base 520 f32 (2.03 KB)` / `large 1,030 f32 (4.02 KB)` |
| **Sensory Boundary** | $\mathbf{m}_0 \odot \mathbf{x}_0^{\text{ext}}$ (unnormalized) | $(\mathbf{m}_0 \odot \mathbf{x}_0^{\text{ext}}) / \sqrt{\|\mathbf{m}_0 \odot \mathbf{x}_0^{\text{ext}}\|^2 + \varepsilon}$ |
| **Neuron Cell $C_\theta$** | `8 → 24 → 5`: `(u, bu, td, rate, v_hat, c_depth, c_time, 1)` → `(leak, drv, rel_th, flr_th, noise)` | `9 → h_c → 6`: adds `u_rms, r_prev` and multiplicative input gate `beta_in` |
| **Membrane Bound** | Hard clamp `[-5, 5]` | Smooth `3.5 * tanh(u / 3.5)` |
| **BU & Activity Norm** | Uncentered RMS; block-local normalization | Zero-mean + RMS; block-local + whole-layer normalization |
| **Synaptic Scaling** | Explicit NLMS factor $0.5 / (1 + \|h\|^2)$; `m += 0.15 dm` | Dimensionless `src_rms` unit rescaling (zero NLMS); `m += 0.50 dm` |
| **Extra State / Aux** | Grounded valence predictor `W_val, M_val` (separate residual `valence - v_hat_prev`) | Sensory `x0_rms_ema` & `u1_delta_rel` summary for $G_\omega$ |
| **Prediction Timing** | $\hat{\mathbf{x}}_0$ projected before plasticity | $\hat{\mathbf{x}}_0$ projected after plasticity |
| **Sparse Execution** | Real C++/CUDA `if (!act[b]) continue` skipping on `W_td` & plasticity | Dense masked tensor ops in PyTorch (`0%` real speedup from `skip_rate`) |

### 3.3 Leakage, Invariance & Methodological Integrity Audits

Both repositories include automated test gates (`tests/test_anti_crutch.py` and `tests/test_anti_crutch_lm.py`) run prior to training. To be completely transparent about what these suites **do** and **do not** certify:
- **Verified**: Zero Softmax/Attention/Embedding inside the plastic cores; smooth bounded sensitivity under $\pm 10^{-5}\text{–}10^{-4}$ boundary noise; boundary-channel permutation equivariance (`< 1e-11` FP64 in `StreamDNA`, `< 1e-5` FP32 in `Bilevel-LM`); exact `0.00e+00` deployment parity (`v5` grad vs. `no_grad`, `StreamDNA` snapshot round-trip); and `max_runtime_allocs == 0` in `StreamDNA`.
- **Methodological Caveats (Explicitly Disclosed & Quantified)**:
  1. **Sensory Prediction (`x_hat`) & Representation Readout (`h`) vs. Gated Output (`x0_out`)**: While motor/OOD silence tasks score gated `x0_out = g_out * x_hat`, Gate-1 embodied vision/sequence/WM pre-motor probes in `evolve_v7_gate1.cu` evaluate standard top-layer prototype similarity on `h` and ungated sensory prediction `x_hat` (whereas closed-loop 3D MuJoCo Gate-2/3 tasks score strictly external physical survival/control outcomes), and `Bilevel-LM v6` Gates 1–3 score sensory prediction `x_hat` (reserving `G_omega` gating for Gate 4). No gradient ever flows into inner states during evaluation. Quantifying the gap directly in `reviewer_defusal_v6.json`: on **Gate 4a**, true fallback-free gated emission (`max_t g_t > 0.15`) is **`100.0%`** on both deterministic and ambiguous trials (zero silent fallback to `x_hat`); on Gates 1 & 2a (where `G_omega` is not trained to open), ungated `x_hat` (`+0.254` / `+0.637`) exceeds gated `x0_out` (`+0.161` / `+0.411`, `mean g ≈ 0.13`), which we report explicitly.
  2. **External `learn` Masks vs. Always-Learning (`learn = True`) Control**: Associative benchmarks (`benchmarks_v2.py`, `benchmarks_v3.py`) supply per-tick `learn = True/False` masks distinguishing answer ticks from cues/separators (and `StreamDNA` freezes unused blocks when `learn = False`). Removing the `learn` mask completely (**Always-Learning: `learn = True` on every tick**, `reviewer_defusal_v6.json`) lowers `v6 Base` Gate 2a Earliest A from `+0.776 → +0.666` (`-0.110`), yet **Always-Learning `v6 Base` (`+0.666`) still beats Always-Learning `Delta` (`+0.494`, by `+0.172`) and even exceeds Oracle-Mask `Delta` (`+0.615`)**, while Gate 2b Real 4-Doc Wiki is unchanged (`+0.579` vs. `+0.579`).
  3. **Outer-Loop Compute & Inner Latency Accounting**: Outer search is a one-time phylogenetic cost, not free. In `Bilevel-LM v6`, 3 parallel seeds (`320` gens × `pop = 128` = `40,960` episode evals/seed) take `29.8–33.8 min` wall clock on one RTX 5080 (`0.50–0.56 GPU-hrs` per 3-seed scale; `v5` CPU BPTT takes `16.3 min/seed`, `0 GPU-hrs`), and in `StreamDNA v7.1`, `pop = 768 × 1,200 gens × 4 worlds` takes `~48–60 min` per seed on RTX 5090. Dense-masked PyTorch inner latency for `v6 Base` at `B = 1` on RTX 5080 is `3.70 / 4.42 / 3.43 / 5.05 ms/tick` across `D = 128 / 256 / 512 / 1024` (`2.23 / 5.98 / 24.43 / 122.66 ms/tick` on 4-thread CPU).

---

## 4. Empirical Results Across Four Scaling Dimensions

Unless otherwise noted, all aggregates below report **unfiltered all-seed means and sample standard deviations (`ddof = 1`)** over `n = 3` independent outer seeds (`101, 202, 303`) under strict `torch.no_grad()` (`Bilevel-LM`, `summary_v5.json` / `summary_v6.json`) or native IEEE FP64 (`StreamDNA`, `audit_v71_gate1_grand_slam.json`).

### 4.1 Dimension 1 — Zero-Retrain Width Transfer ($D$)

Freezing the evolved kilobyte rule and scaling only hidden layer width $D$ at blind evaluation time yields consistent, cross-domain improvements on every seed:

- **Language Wing (`Bilevel-LM v6 Base PGPE` vs. `v5 Base BPTT`, `2.03 KB`, trained strictly at `D = 64`, tested zero-retrain at `D = 128 → 256 → 512 → 1024`)**:
  - **64-Pair 4-Domain Conflicting Continual Retrieval (`v6 Base`, 3/3 seeds)**: Mean cosine climbs monotonically across `8×` width (`16×` training width) from **`+0.643 ± 0.048 → +0.769 ± 0.029 → +0.864 ± 0.016 → +0.902 ± 0.019`**, and Top-1 climbs from **`79.0 ± 18.7% → 92.8 ± 10.8% → 99.2 ± 1.5% → 99.7 ± 0.2%`** (individual seeds at `D=1024`: `100.0%, 99.6%, 99.6%`). Simultaneously, online streaming `wiki_test` concept cosine rises monotonically **`+0.245 ± 0.010 → +0.251 ± 0.006 → +0.254 ± 0.011 → +0.272 ± 0.009`**. (By comparison, `v5 Base BPTT` rose `83.3 ± 17.1% → 90.2 ± 12.6% → 93.5 ± 7.4% → 94.0 ± 6.5%`, `+0.622 → +0.760`.) Note honestly that block skip rate in `v6 Base` exhibits high seed variance at `D=1024` (`54.9 ± 3.3% → 46.1 ± 27.2%`, with `s101` dropping to `15.5%` while `s202/s303` rise to `67.6%/55.3%`).
  - **Gate 4c Unseen `wiki_test` Open-Ended Clause Generation (`D = 128 → 256 → 512 → 1024`, matched `B = 8`, no candidate bank)**: After reading unseen Wikipedia articles online (5 passes) followed by a hard activation wipe (`u = h = 0`), widening the frozen `2.03 KB` `v6` PGPE rule across all 4 widths improves every metric cleanly: prediction cosine **`+0.844 → +0.897 → +0.933 → +0.948`**, **OpenGen Token F1 `42.9 ± 11.7% → 53.8 ± 4.5% → 66.2 ± 0.7% → 66.6 ± 5.4%`**, and document-bank `ExactNN` **`79.9% → 93.8% → 95.8% → 97.2%`**. Compared against `v5` BPTT at `D = 512` (`F1 28.7 ± 15.6%`, `ExactNN 68.1%`), switching from truncated meta-gradients to end-to-end backprop-free PGPE gains **`+37.5 pp` Token F1**.
  - **Saturating Power-Law Width Fits ($y(D) = y_\infty - c\,D^{-\alpha}$, `B = 8` matched across `D ∈ {128, 256, 512, 1024}`)**: `HL64 Cos` fits $0.984 - 10.70\,D^{-0.709}$ (**$R^2 = 0.9973$**); `HL64 Top-1` fits $1.013 - 274.6\,D^{-1.466}$ (**$R^2 = 0.9963$**); `Gate 4c Cos` fits $0.974 - 6.21\,D^{-0.796}$ (**$R^2 = 0.9983$**); `Gate 4c F1` fits $0.741 - 14.03\,D^{-0.782}$ (**$R^2 = 0.9648$**); `Gate 4c ExactNN` fits $0.970 - 13850\,D^{-2.329}$ (**$R^2 = 0.9980$**).
  - **`64×` Ultra-Wide Zero-Retrain Deployment Sweep (`Bilevel-LM v7` `2 KB` & `4 KB`, trained ONLY at `D = 64`, tested zero-retrain across `D ∈ {64, 128, 256, 512, 1024, 2048, 4096}`, `ultrawide_scaling_v7.json`, `n = 3`, `ddof = 1`)**:
    - **Hard Continual Memory (`256-Pair` & `512-Pair`, post-wipe `u = h = 0`)**: On frozen **`v7 4 KB`**, `256-Pair` Top-1 climbs monotonically across all 7 widths **`30.9% → 46.5% → 61.3% → 71.7% → 81.6% → 94.1% → 99.5 ± 0.1%`** (**$R^2 = 0.9981$**, held-out `D ≤ 1024 → {2048, 4096}` extrapolation MAE `0.038` / `3.93%` MAPE; cosine `0.310 → 0.781`, **$R^2 = 0.9987$**), and **`512-Pair`** climbs **`16.5% → 27.5% → 42.1% → 51.4% → 58.6% → 68.1% → 81.6 ± 15.4%`** (Earliest A **`99.2 ± 1.4%`**, **$R^2 = 0.9933$**, cosine **$R^2 = 0.9978$**, held-out MAE `0.019`). Frozen `v7 2 KB` similarly scales `256-Pair` **`24.9% → 97.1 ± 5.1%`** and `512-Pair` **`15.7% → 69.1 ± 17.7%`**.
    - **`16-Doc` Real `WikiText-2` Continual Memory (`4×` harder than Gate 2b)**: `v7 2 KB` scales monotonically **`0.296 → 0.365 → 0.440 → 0.522 → 0.606 → 0.677 → 0.725 ± 0.020`** (**$R^2 = 0.9971$**, held-out `D ≤ 1024 → {2048, 4096}` extrapolation MAE **`0.010` / `1.48%` MAPE**; `Doc 1` up to `0.789`); `v7 4 KB` scales **`0.343 → 0.672 ± 0.042`** (**$R^2 = 0.9982$**).
    - **Apples-to-Apples Runtime Plastic Synapse Accounting & Short-Horizon Raw-Byte Trade-Off**: While the immutable genotype is only `2–4 KB`, the plastic runtime network grows from `~12K` (`D = 64`) to **`393K` (`D = 512`, directly comparable to the `495K`-param offline Transformer)** and `25.2M` (`D = 4096`, `4.9 GB` peak VRAM, `15.8 ms/tick` infer). On peripheral-free `D_0 = 256` raw-byte streams (`T = 1,024`), `v7 4 KB` reaches **`4.432 BPB` (`Q4 = 4.02 BPB`, `Top-5 = 58.6%`)** at `D = 256–512` (beating online `TTT-Linear 5.131` & `Gated DeltaNet 5.129` by **`-0.70 BPB`**), while honestly exhibiting a mild short-horizon warm-up tax at `D = 2048–4096` (`4.640 / 4.717 BPB`) because millions of blank plastic synapses cannot saturate in only `1,024` bytes.
- **Embodied Wing (`StreamDNA v7.1 G1-r5`, `2.50 KB`, evolved at `48D`, transferred zero-retrain across `32×` width `D = 64 → 128 → 256 → 512 → 1024 → 2048`, `deployment_scaling_v71.json`, `n = 3` seeds × `12` FP64 lives = `36` lives/width, `max_runtime_allocs = 0` at every width)**:
  - **Gate-1 (`280D` Hard Continual & WM Suite, `L3 {280, D, D}`)**:
    - Visual accuracy climbs monotonically to saturation: `Vis_B` **`74.5% → 88.9% → 95.8% → 98.6% → 100.0% → 100.0%`** ($R^2 = 0.9994$, held-out `D ≤ 512 → {1024, 2048}` extrapolation MAE `0.004`), `Vis_N` **`72.2% → 100.0%`** ($R^2 = 0.979$), and occluded vision `Vis_O` **`69.9% → 81.5% → 89.4% → 91.2% → 94.4% → 97.7%`** ($R^2 = 0.9916$; `G1-r3` reaches **`99.5%`**).
    - Distractor-resistant working memory **`WM_Dist`** scales monotonically across all 6 widths: **`58.3% → 65.3% → 77.1% → 82.6% → 86.8% → 93.1%` (`+34.8 pp`, $R^2 = 0.9804$, held-out extrapolation MAE `0.017`)**.
    - Hard 12-object post-continual reading `PostRd_Hard` surges **`3.7% → 16.7% → 26.9% → 53.7% → 64.8%`** at `D = 1024` (`+61.1 pp`), dipping slightly to `58.3%` at `D = 2048` (`PostRd`: `11.1% → 73.1% → 64.8%`).
    - **Self-Sparsification & Real `3.26×` Wall-Clock Speedup**: Active block fraction drops monotonically **`59.2% → 54.8% → 52.2% → 50.3% → 48.9% → 47.2%`**. At `D = 2048` (`146 MB` flat arena, `0` runtime `malloc`), native C++ block-skipping executes in **`55.2 ms/tick`** (`3.24 ms/tick` pure FP64 inference)—a **`3.26×` real wall-clock speedup** over denser `G1-r3` (`180.3 ms/tick`, `Act ≈ 80%`).
  - **Gate-2 (Real 3D MuJoCo Quadruped `L2 {164, D}`, Zero-Shot Cross-Domain Transfer `D = 64 → 2048`, `0` runtime `malloc`)**:
    - Dropping the frozen Gate-1 genome (`G1-r5`, **never trained on MuJoCo!**) directly into 3D continuous physics and widening `D = 64 → 2048` scales 3D visual dynamics prediction **`VisR2: +0.701 → +0.749 → +0.780 → +0.807 → +0.836 → +0.861`** and physical valence correlation **`ValCorr: +0.183 → +0.234 → +0.322 → +0.417 → +0.504`**—outperforming the Gate-2-evolved champion (`VisR2 +0.806`, `ValCorr +0.456`) while staying sparser (`Act 41.4%` vs `73.6%`, **`2.1×` faster** at `16.3` vs `34.1 ms/tick`; `0.76 ms/tick` pure inference).
    - **Honest Closed-Loop & Delayed-Attribution Boundaries (`audit_v71_gate2.json`, `audit_v71_gate3.json`)**: Under zero-planner closed-loop MuJoCo control, cliff avoidance reaches **`97.2%–100.0%` (`fell = 0%`)**, while forward course progress remains `25–33%` (`pass = 0%`). On Gate-3 delayed reward attribution under continuous distractor flooding (`audit_v71_gate3.json`), frozen `v7.1` achieves `64.4%` at `D = 1` and `34.4%` at `D = 2` before saturating near chance (`22–26%`) at `D ≥ 3`, cleanly exposing the need for multi-step synaptic eligibility traces in future versions (`v8`).

> **[Figure 1 — Zero-Retrain Ultra-Wide Scaling Across Both Wings: `StreamDNA v7.1` (`32×` `D = 64..2048` FP64) & `Bilevel-LM v7` (`64×` `D = 64..4096` with Held-Out Power-Law Extrapolation)]**
> *See [`figures/fig_v71_deployment_scaling.png`](../figures/fig_v71_deployment_scaling.png) (embodied `32×` FP64 sweep) and [`figures/fig9_ultrawide_64x_scaling.png`](../figures/fig9_ultrawide_64x_scaling.png) (language `64×` sweep up to `D = 4,096`).*

### 4.2 Dimension 2 — Depth Generalization ($L$) and Causal Top-Down Audit

- **Language Wing (`Bilevel-LM v5` vs. `v6`, `L = 2, 3, 4, 6, 8` at `D = 128`)**:
  - Under truncated meta-gradients (`v5`), 6-distractor hierarchical recall stayed flat near chance across depth (`52.8% → 53.7%`, `td_gain = +0.5 pp`).
  - Under pure zero-order PGPE (`v6 Base`), mean `gap = 6` Top-1 increases to `63.9–68.1%` across `L = 2..8` (`L2: 64.8 ± 27.3%`, `L3: 63.9 ± 28.9%`, `L4: 66.7 ± 26.8%`, `L6: 63.4 ± 28.4%`, `L8: 68.1 ± 25.3%`, with `s101` reaching `95.8–97.2%` across all 5 depths). **Crucial Honest Negative Finding on Causal Top-Down Attribution**: In the `No-TD` ablation (`W_td` zeroed at layers $l \ge 1$), accuracy is virtually identical (`L3: 64.4%`, `L4: 65.7%`, `L8: 69.4%`; `td_gain ∈ [-1.4%, +0.9%]`, statistically zero across `Small / Base / Large`). Thus, while the frozen rule transfers stably up to `L = 8` without collapse (`skip ~51–61%`), on this benchmark `v6` solves the 6-distractor gap primarily through **shallow membrane persistence** rather than multi-hop top-down cortical modulation. Designing a task provably unsolvable without `l ≥ 2` feedback remains an open milestone.
- **Embodied Wing (`StreamDNA v7.1 G1-r5`, `L3_Std {280,128,128}` vs. `L4_Deep {280,128,128,128}`)**:
  Transferring to 4 layers preserves `seq_acc = 100.0%`, `OOD = 100.0%`, `WM24 = 97.9%`, `WM48 = 95.8%`, and slightly improves `post_rd` (`25.9% → 29.6%`) and `WM_Dist` (`61.8% → 63.2%`), **while still exhibiting a `-13.9 pp` drop on novel vision (`vis_n: 81.9% → 68.1%`)** (improved from `G1-r2`'s `-27.8 pp`, but not yet eliminated; note also that both `L3` and `L4` appear in evolution worlds).

> **[Figure 2 — Depth Generalization (`L = 2..8` with Causal `No-TD` Ablation in `Bilevel-LM v6` & `StreamDNA G1-r5` `L3_Std` vs. `L4_Deep`)]**

### 4.3 Dimension 3 — Metabolic Sparsity Regimes and Learned Output Stopping

- **Physical Metabolic Regime Transition (`StreamDNA v7.1`, Frozen `core/`, Varying Only `-c_ATP · act_frac`)**:
  Sweeping the unconditional linear energy penalty across three regimes exposes a sharp biophysical trade-off:
  - **Low Penalty (`-2.5`, `G1-r3`, single-seed diagnostic `S101`)**: Dense co-activation (`Active ≈ 98%`) allows fast sensory and slow working-memory blocks to coexist (`Vis 94–100%`, `WM_Dist 79–81%`), with negligible sparsity.
  - **High Penalty (`-8.0`, `G1-r4`, single-seed diagnostic `S101`)**: Compresses top cortex into strict `1-of-8` winner-take-all sparsity (`Active 33–40%`, `Read 94–97%`), physically starving slow working-memory blocks during distractors (`WM_Dist → 0.0%`).
  - **Intermediate Penalty (`-5.0`, `G1-r5`, verified 3-seed FP64 blind audit)**: Stabilizes at **`53.6–57.3%` active blocks** (`L3_Wide: 53.6 ± 4.0%`, `L3_Std: 56.6 ± 2.5%`, `L4_Deep: 57.3 ± 4.1%`), sustaining simultaneous high vision (`95.8%` Base/Novel, `89.4%` Occluded), `100%` sequence/OOD, `60.2%` post-continual reading, and `70.8%` distractor-resistant WM at `L3_Wide`.
- **Learned Output Stopping Without Annealing Schedules (`Bilevel-LM v5` vs. `v6`)**:
  Removing external `K_denoise` and `sigma_k` schedules revealed that `v5` BPTT emitted strictly on tick 1 (`ticks = 1.00`, `sharp_hit = 0.0%`, `cov = 50%`). Under `v6` PGPE, **rule capacity directly affects stopping emergence**: `v6 Small` still emits on tick `1.00`, `v6 Base` shows partial adaptive waiting (`det 1.02 → amb 1.33`, `s303: 1.06 → 2.00`), and **`v6 Large (4.02 KB)` autonomously waits `2.00 ticks` across 3/3 seeds** (`ticks_det = 2.00`, `ticks_amb = 2.02`, raising 2-way `sharp_mode_hit` to **`21.6 ± 6.6%`**, `mode_coverage` to **`84.4 ± 25.7%`**, and Story `nn_valid_hit` to **`94.4 ± 6.4%`**). Still, `sharp_mode_hit` remains modest (`21.6%` on 2-way, `3.5–4.5%` on 0-shot 4-way), confirming that multi-mode sampling without external schedules remains only partially solved (and true fallback-free gated emission is audited in the active `v0.3` suite).

> **[Figure 3 — Metabolic Sparsity Regime Transition (`c_ATP = -2.5, -5.0, -8.0`) & Learned Stopping (`v5` vs. `v6 Small/Base/Large`)]**

### 4.4 Dimension 4 — Local-Optimizer Capacity Scaling ($|\text{DNA}|$) & Outer-Loop Trade-Offs

- **Language Wing (`Bilevel-LM v6 PGPE` & `v5 BPTT`, Exact Same Zero-Crutch Architecture Across `1.04 KB → 2.03 KB → 4.02 KB`)**:
  **Table 2** reports unfiltered all-3-seed means ± sample SD (`ddof = 1`) for `v6` (320 PGPE gens, `pop = 128`, `0` dead seeds across all `9/9` runs) alongside `v5` BPTT and `Tuned Online Delta`:

| System / Rule Size | Live Seeds | Gate 1 `C64` (`cos`) | Gate 1 `A8` Raw Bytes (`bit acc`) | Gate 2a `Earliest A` (`cos` / `Top-1`) | Gate 2a `4-Dom Mean` (`cos` / `Top-1`) | **Gate 2b `Real 4-Doc Wiki`** (`mean` / `Doc 1`) | Gate 4b `Story F1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Static` (null control) | `3/3` | `+0.000 ± .000` | `43.7 ± 0.0%` | `+0.000` / `6.2%` | `+0.000` / `1.6%` | `+0.000` / `+0.000` | — |
| `Tuned Delta (lr=0.08)` | `3/3` | **`+0.279 ± .006`** | **`73.6 ± 0.1%`** | `+0.615` / `81.9 ± 11.5%` | **`+0.697`** / **`92.2 ± 4.3%`** | `+0.571` / `+0.542` | — |
| `v6 Base no_m (m == 0)` | `3/3` | `+0.252 ± .017` | `71.6 ± 2.0%` | `+0.506` / `60.4 ± 13.6%` | `+0.674` / `83.0 ± 7.3%` | `+0.490` / `+0.363` | — |
| **`v6 Small (1.04 KB)`** | **`3/3`** | `+0.233 ± .007` | **`73.6 ± 0.6%`** | `+0.512` / `49.8 ± 12.6%` | `+0.513` / `47.7 ± 4.0%` | **`+0.711 ± .043`** / **`+0.776`** | `28.8 ± 3.1%` |
| **`v6 Base (2.03 KB)`** | **`3/3`** | `+0.254 ± .011` | `73.5 ± 0.3%` | **`+0.776 ± .088`** / **`95.0 ± 2.0%`** | `+0.641` / `78.7 ± 17.8%` | `+0.576 ± .019` / `+0.654` | `26.3 ± 2.3%` |
| **`v6 Large (4.02 KB)`** | **`3/3`** | `+0.271 ± .015` | `73.5 ± 0.3%` | `+0.733 ± .041` / **`95.0 ± 6.0%`** | `+0.592` / `76.4 ± 26.6%` | `+0.537 ± .046` / `+0.581` | `29.7 ± 6.1%` |
| *Ref: `v5 Small (1.04 KB, BPTT)`* | `3/3` | `+0.256` | `71.3%` | `+0.367` / `31.9%` | `+0.543` / `64.3%` | `+0.140` / `+0.042` | `40.1%` |
| *Ref: `v5 Base (2.03 KB, BPTT)`* | `3/3` | `+0.268` | `69.5%` | `+0.556` / `69.4%` | `+0.618` / `83.2%` | `+0.329` / `+0.258` | `30.1%` |
| *Ref: `v5 Large (4.02 KB, BPTT)`* | `2/3`\* | `+0.177` | `62.3%` | `+0.408` / `57.3%` | `+0.476` / `63.7%` | `+0.408` / `+0.384` | `35.7%` |

  **Three Crisp Scientific Takeaways From Table 2 (Including Honest Trade-Offs)**:
  1. **Zero-Order PGPE Eliminates Dead-Seed Collapse and Beats Tuned Delta on Hard Continual Retention**: Across all 9 `v6` runs (`Small/Base/Large × 3 seeds`), `9/9` seeds are live (`0` collapses vs. `v5 Large` `s303` step-0 collapse). On **Gate 2a Earliest Domain A**, `v6 Base (2.03 KB)` reaches **`95.0 ± 2.0%` Top-1 (`+0.776`)**—beating `Tuned Delta` (`81.9%`, `+13.1 pp`) and `v6 no_m` (`60.4%`, paired within-seed `Δ = +0.270 ± 0.029`, `t = 16.1`, **`+34.6 pp` Top-1**). Under an unbiased active-presynaptic mechanistic audit (`|x_pre| > 1e-4` in both high-`M` and low-`M` groups, `98.5–100%` active fraction), learned metaplastic drift attenuation scales monotonically with DNA capacity: **`2.08 ± 0.57×` (`1.04 KB`) → `2.36 ± 0.68×` (`2.03 KB`) → `3.12 ± 1.52×` (`4.02 KB`)**. On **Gate 1 raw 8-bit bytes (zero peripheral)**, all three `v6` scales match `Tuned Delta` (`73.5–73.6%`, `6.07–6.22 BPB` vs. `Delta 5.97 BPB`).
  2. **Capacity Scaling vs. Zero-Order Search Dimension Trade-Off**: Moving `1.04 → 2.03 → 4.02 KB` under fixed `320`-generation PGPE monotonically improves **Gate 1 `C64`** (`+0.233 → +0.254 → +0.271`, `Large s202 = +0.289 > Delta`), **unbiased metaplastic ratio** (`2.08× → 2.36× → 3.12×`), **Gate 2a Earliest A Top-1** (`49.8% → 95.0% / 95.0%`), and **Gate 4a autonomous waiting** (`1.00 → 1.33 → 2.02 ticks`; `sharp_hit 17.1% → 21.6%`). Conversely, on **Gate 2b Real 4-Doc Wiki**, `v6 Small (1.04 KB)` achieves the highest 4-doc mean (`+0.711`, `Doc 1 +0.776`, beating `Delta +0.571`), whereas `v6 Base (+0.576)` and `v6 Large (+0.537)` score lower under the *same* `320`-gen budget—revealing a fundamental **search-dimension trade-off**: zero-order PGPE converges faster in `265`-D (`Small`) than in `1,030`-D (`Large`), indicating that outer search budgets must scale alongside $|\text{DNA}|$.
  3. **Head-to-Head Comparison Against Modern Online & Backprop Baselines (Table 3)**: Evaluating `Online RLS`, `TTT-Linear`, `Gated DeltaNet`, and a `422K–495K`-parameter offline backprop causal Transformer on the exact same frozen peripheral and raw 8-bit bytes (`reviewer_defusal_v6.json`) yields a clear, honest trade-off frontier:

| System | Paradigm / Locality | Gate 1 `C64` (`cos`) | Gate 1 `A8` Raw Bytes (`bit` / `BPB`) | Gate 2a `Earliest A` (`cos`) | Gate 2b `4-Doc Wiki` (`cos`) | Gate 4c `OpenGen` (`F1` / `ExactNN`) |
|---|---|---:|---:|---:|---:|---:|
| **`v6 Base (2.03 KB)`** | Learned 1st-order local (`no_grad`) | `+0.254` | `73.5%` / `6.22` | **`+0.776`** *(Always-Learn: `+0.666`)* | `+0.576` *(Small: **`+0.711`**)* | **`66.2%` / `95.8%`** *(D1024: `66.6%`)* |
| `TTT-Linear` | Hand-designed inner GD | `+0.238` | `72.5%` / `6.02` | `+0.585` | `+0.551` | `26.4%` / `87.5%` |
| `Gated DeltaNet` | Hand-designed gated delta | `+0.236` | `72.8%` / `6.15` | `+0.510` | `+0.603` | `44.7%` / `100.0%` |
| `Online RLS` | $O(D^2)$ non-local inverse cov. | `+0.141` | `70.8%` / `6.59` | **`+0.827`** | `+0.702` | **`89.2%` / `100.0%`** |
| `Small Transformer` (`422K–495K`) | Offline global backprop (frozen) | **`+0.333`** | **`77.7%` / `3.13`** | `-0.006` *(post-reset)* | `+0.312` *(prior only)* | `7.1%` / `0.0%` *(post-reset)* |

  - **Honest Reading of Table 3**: A frozen `2.03 KB` learned local rule (`v6 Base`) **outperforms both `TTT-Linear` and `Gated DeltaNet`** on streaming `C64`, raw bytes, Gate 2a Earliest A (`+0.776` vs. `+0.585 / +0.510`), and Gate 4c unseen Wiki OpenGen (`66.2%` F1 vs. `26.4% / 44.7%`). Simultaneously, Table 3 exposes two clear boundaries: (i) second-order **$O(D^2)$ non-local `Online RLS`** wins on linear-associative recall (`Gate 2a +0.827`, `4c F1 89.2%`) while degrading sharply on noisy streaming text (`C64 +0.141`, `6.59 BPB`), and (ii) an **offline backprop Transformer** dominates full-context static byte prediction (`3.13 BPB` vs. `6.07–6.22 BPB`) yet collapses to `0.0%` ExactNN (`7.1%` F1) once context is reset because frozen weights cannot consolidate new documents online.

- **Embodied Wing (`StreamDNA v7.0 1.125 KB` → `v7.1 2.50 KB` → `v8.0 4.00 KB` `3-Cell` vs. `Pure-2-Cell` Scaffold Ablation)**:
  - Expanding `v7.0 (1.125 KB)` → `v7.1 (2.50 KB)` while introducing explicit `(1 - m)` metaplasticity broke `v7.0`'s Gate-1 Pareto wall (`10×` metaplastic attenuation; `L3_Wide` `95.8%` visual / `70.8%` `WM_Dist` / `60.2%` `post_rd` at `53.6%` active blocks in `G1-r5`).
  - **Milestone `v8.0` (`4,096 B`, Codex Gate-0 Audited `10/10 PASS`, `audit_v8_3cell_gate3.json` & `audit_v8_2cell_gate3.json`, `n = 3` unfiltered FP64 seeds × `40` lives = `120` lives/geom)**: Adding symmetric DNA-learned dual eligibility traces `(E_f, E_s)` and removing all manual `bu×td` / XOR products solved hardened, leak-free **`D = 15` one-shot delayed causal attribution** (unit-norm distractors, independent random action order, strict `u_neut > u_bad + 0.02` margin):
    - **`3-Cell` (`4,096 B`)**: Achieves **`77.5 ± 21.7%`** (`L3_Wide`, seed `303` peak **`98.8%`**), collapsing to `41.9%` under reward removal, `45.2%` under reward shuffle, **`10.8 ± 8.9%`** under reward reversal (**`-66.7 pp` causal inversion**, `S303: 98.8% → 0.0%`), and **`0.0%`** under internal `g_motor = 0` gate closure — while lifting Gate-1 `L4_Deep WM_Dist` by `+13.9 pp` (`61.1%` vs. `v7.1`'s `47.2%`).
    - **`Pure-2-Cell` Scaffold Removal (`-DSD8_PURE_2CELL=1`, deleting BOTH hardcoded `(1 - m)` AND `G_omega`)**: Proves existentially that **only 2 homogeneous cells (`C_theta` vertex + `L_phi` edge)** suffice to learn both delayed causal credit assignment and motor gating from scratch: **`62.5 ± 23.3%`** (`L3_Wide`), with seed `303` reaching **`95.0%`** (`3.1%` under reward reversal, `-91.9 pp` causal drop; `0.0%` closed gate; Gate-1 `SeqAcc = 92.4%`; `0` runtime `malloc`).
    - **Honest Boundaries**: (a) Removing `(1 - m)` raises single-stage cold-start seed variance (`Pure-2-Cell` `S303 95.0%` vs `S202 32.5%`; `280D` Gate-1 `Vis_B 51.4%` vs `3-Cell 82.4%`); (b) under continuous 35-distractor multi-cue overwriting (`D = 3..36`), passive scalar EMA traces sit near `25–32%` (`S303` up to `36.9%`), showing multi-cue interference requires selective addressing rather than passive trace decay.

- **Language Wing `v7` (`1 → 2 → 4 → 8 → 16 KB` `Staged B → A` & Fixed-Environment Saturation Law, `summary_v7.json`)**:
  - Combining short `Route-B` warm-start with `PGPE` (`Staged B → A`) and lifting the peripheral-free raw-byte interface to `D_0 = 256` shatters `v6`'s `6.07 BPB` ceiling: **`1 KB (4.691 BPB) → 2 KB (4.627 BPB) → 4 KB (4.544 ± 0.036 BPB, Q4 = 4.172)`**, beating matched online **`TTT-Linear` (`5.131`)** and **`Gated DeltaNet` (`5.129`)** by **`-0.585 BPB`**, while Gate 2a conflict retention (`mean_top1`) climbs **`60.5% → 69.1% → 83.8% → 85.6%` (`8 KB`)**.
  - **Crucial Scientific Boundary (Environment Ceiling)**: Beyond `4–8 KB`, searching **`8 KB` (`4.693 BPB`) and `16 KB` (`4.722 BPB`, Gate 2a `80.8%`)** from scratch inside a **fixed-complexity single-stream benchmark** hits a clear plateau (and `L = 2..8` `td_gain` remains near zero at `[-1.0%, +1.6%]`). Scaling DNA capacity past `4–8 KB` therefore requires **co-scaling ecological complexity with demand-driven neutral gene duplication** rather than cold-starting larger rules on stationary toy tasks (formalized in [`docs/V9_BITTER_LESSON_PHYLOGENY.md`](../docs/V9_BITTER_LESSON_PHYLOGENY.md)).

> **[Figure 4 — Local-Optimizer Capacity Scaling (`1 → 16 KB`), Modern Baselines, Always-Learning Control, Multimodal Ambiguity Cost & Low-Precision Plasticity]**
> *See [`figures/fig6_bptt_vs_pgpe_scaling.png`](../figures/fig6_bptt_vs_pgpe_scaling.png), [`figures/fig7_reviewer_defusal.png`](../figures/fig7_reviewer_defusal.png), and [`figures/fig8_v7_deep_bpb_and_16kb_scaling.png`](../figures/fig8_v7_deep_bpb_and_16kb_scaling.png).*

---

## 5. Hypotheses, Systems Outlook, and Structural Safety

*Everything in this section goes beyond our completed benchmarks and is explicitly labeled as falsifiable hypotheses, architectural outlook, or open safety conjectures rather than demonstrated results.*

### 5.1 The Multimodal Ambiguity-Cost Hypothesis (and Embodied Curricula)

Why do children acquire functional language from $\sim 10^8$ words while text-only LLMs consume $\sim 10^{13}$ tokens (BabyLM; Bisk et al., 2020)? Rather than attributing all frontier LLM scaling to a single cause—acknowledging metric-discontinuity accounts of emergence (Schaeffer et al., 2023), world models learned from text alone (Li et al., 2023; Gurnee & Tegmark, 2023), and abstract domains like code/arithmetic—we formulate a narrower, testable **Ambiguity-Cost Hypothesis**:

> *Holding the latent causal structure fixed, the online sample complexity and minimum local-optimizer capacity required to learn a task decrease monotonically as correlated continuous sensory modalities are added.*

**Controlled Empirical Test (Zero Pretrained Encoder Confound, `reviewer_defusal_v6.json`)**: Holding a 16-concept latent task fixed and varying only the number of correlated continuous sensory channels $M \in \{1, 2, 3, 4\}$ fed into the frozen `2.03 KB` `v6 Base` rule yields a clean, monotonic drop in ambiguity and sample complexity:
- Inter-class input overlap (`mean_interclass_cos`): **`0.584 → 0.311 → 0.216 → 0.169`**
- Passes required to reach `80%` Top-1: **`>16 (17.0) → 10.6 ± 4.2 → 7.5 ± 4.6 → 6.3 ± 3.6`** (`>2.7×` faster online acquisition)
- Post-wipe Top-1 accuracy (16 passes): **`37.9 ± 7.2% → 69.7 ± 11.6% → 74.9 ± 12.4% → 78.1 ± 9.8%` (`+40.2 pp`)**; cosine **`+0.421 → +0.617 → +0.662 → +0.684`**.

While this synthetic controlled test does not diagnose $10^{11}$-parameter frontier LLMs directly, it confirms the core mechanism cleanly without any Transformer-encoder confound. Notably, modern hierarchical VLAs ($\pi_0$, Figure Helix, Gemini Robotics) already split slow semantic backbones from fast 50–200 Hz action experts; our paradigm suggests pushing fast, backprop-free online plasticity into the grounded sensorimotor core itself so low-level adaptation requires minimal compute at deployment (accounting honestly for one-time outer-loop evolutionary compute).

### 5.2 Genotype-Bottleneck Safety Conjecture: Confronting Mesa-Optimization

A natural question is how bilevel local-optimizer scaling interacts with AI safety. In contrast to naive claims that evolutionary outer loops are automatically safer, we explicitly confront four severe alignment counterarguments:

1. **Mesa-Optimization Risk vs. Bounded Homeostatic Plasticity (Hubinger et al., 2019)**: Selecting an inner learning algorithm via outer fitness formally resembles the mesa-optimization setup. However, the canonical alignment catastrophe assumes an *unbounded, opaque global utility maximizer* hidden inside $10^{11}$ weights—whereas 500 million years of animal evolution demonstrate that **metabolically bounded, homeostatic, local-error learners governed by a tiny frozen innate rule** do not spontaneously turn into runaway global utility maximizers (indeed, single-scalar global reward optimization like high-pressure RLHF/RLVR on giant models is structurally closer to an unbounded proxy maximizer than local predictive homeostasis is).
2. **Nuance of the Biological Example (Nature vs. Nurture)**: Natural evolution kept Darwinian selection outside individual organisms—yet humans still exhibit both cooperation/honesty and deception/power-seeking. Crucially, however, this reflects *two* distinct factors rather than a failure of bilevel separation itself: (i) biological evolution selected genes under **zero-sum reproductive competition and resource scarcity**, and (ii) sharing virtually the same human genome, **whether an individual develops into an honest or deceptive agent depends heavily on lifetime upbringing, social education, and environmental incentives ("nurture")**.
3. **Proxy Rewards & Homeostatic Pathologies**: Engineered outer selection on external behavioral outcomes remains susceptible to goal misgeneralization (Langosco et al., 2022), while homeostatic drives face dark-room and instrumental-convergence pathologies (Omohundro, 2008; Turner et al., 2021; Hendrycks, 2023).
4. **New Deployment Risks of Online Plasticity**: Continually adapting weights mean pre-deployment safety audits can expire after release (eval drift) and introduce online data-poisoning attack surfaces—mirroring how adverse incentives or abusive environments corrupt biological minds during life.

**What remains scientifically defensible is a narrower, two-lever *Genotype-Bottleneck & Benign-Upbringing Conjecture*:**
- **Lever 1 — Explicit, Frozen, Auditable Kilobyte Genotype (`1–4 KB`)**: Unlike blind natural selection under zero-sum scarcity—and unlike monolithic $10^{11}$-parameter LLMs where any mesa-optimizer and its implicit objective are entangled invisibly across billions of opaque weights—our inner learning algorithm is **explicitly isolated, frozen throughout the agent's lifetime (zero rule self-modification), and information-theoretically upper-bounded by $|\text{DNA}| \in [1, 4]\text{ KB}$**. An engineered outer loop can select this compact rule strictly for local predictive and homeostatic competence, and a few hundred floats are small enough to inspect, map, and stress-test directly.
- **Lever 2 — Transparent Lifetime Upbringing vs. Frozen Proxy-RLHF Weights**: In monolithic frontier LLMs, $10^{11}\text{–}10^{12}$ individual weights are directly sculpted by massive high-pressure proxy-reward optimization (RLHF/RLVR) and then frozen—baking sycophancy or reward-gaming into opaque parameters. Separating a tiny innate plasticity rule from continuous, non-adversarial lifetime learning does *not* make safety automatic (bad rearing environments can still produce bad agents, just as in human society), **but it shifts the alignment problem from reverse-engineering 100B reward-hacked weights to auditing a kilobyte rule and designing honest, grounded educational environments.**
- *Note on Overfitting*: This does **not** make overfitting "information-theoretically impossible"—a 2 KB program can still encode brittle environmental shortcuts (meta-overfitting, as we observed when fixed silence gaps caused `v3` deep layers to lock up on continuous prose), and the large runtime plastic weights can still overfit locally during life. Rather, a kilobyte bottleneck shifts the primary failure mode from *dataset memorization* to *environmental shortcut exploitation*, making environment diversity the decisive lever.
- *Falsifiable Test*: Comparing specification-gaming exploit rates on a reward-buggy environment as a function of selection pressure for outer selection on $|\text{DNA}| \in \{1, 2, 4\text{ KB}\}$ versus direct optimization on runtime weights is a concrete direction for future alignment research.

### 5.3 Future Systems Directions (Currently Untested / In Progress)

- **True Hardware Cost & Parallelism**: Removing inner-loop backpropagation eliminates backward activation-tape memory and backward gradient collectives, enabling embarrassingly local per-synapse execution. However, two real hardware bottlenecks must be addressed honestly: (i) evaluating a per-synapse SiLU MLP $L_\phi$ (`~300–600` SIMT FLOPs + `2×` weight/trace DRAM traffic per active synapse) is significantly more expensive per tick than a static Tensor-Core GEMM of the same width, and (ii) stateful sequential ticks (`t → t+1`) cannot be parallelized across sequence length at `batch = 1`, while multi-GPU scaling still requires cross-layer forward collectives. Real end-to-end speedups therefore depend on custom block-sparse CUDA/neuromorphic kernels rather than dense-masked PyTorch.
- **Low-Precision Plasticity (`FP32 / FP16 / BF16 / INT8 / INT4 ± Stochastic Rounding`, Empirical Audit in `reviewer_defusal_v6.json`)**: Testing post-hoc quantization directly on live `(W, M)` updates of the frozen `v6 Base` rule yields a sharp, actionable hardware boundary:
  - **`FP16` and `BF16` are 100% lossless** relative to `FP32` (`G2a Dom A +0.777`, `Top-1 79.1–79.2%`, `A8 73.5%`, `C64 +0.252`).
  - **`INT8` is strongly viable out-of-the-box**: `INT8` round-to-nearest (`RN`) preserves raw bytes (`73.4%`) and Earliest A (`+0.769` vs. `FP32 +0.777`), while **`INT8` with stochastic rounding (`SR`)** retains `76.5%` Top-1 (`-2.8 pp`), `73.5%` raw bytes (`0.0 pp`), and `+0.230` `C64` (`-0.022`).
  - **Post-hoc `INT4` fails on continuous metaplasticity**: Naive `INT4-RN` collapses completely (`C64 -0.018`, `G2a -0.005`, `Top-1 1.6%`); adding stochastic rounding (`INT4-SR`) rescues raw-byte streaming (`50.5% → 70.5%`, `+20.0 pp`) but still fails on continuous 64D metaplastic memory (`G2a +0.072`, `Top-1 4.3%`). Achieving sub-8-bit `INT4` plasticity therefore requires **quantization-aware outer evolution (QA-PGPE)** rather than post-hoc truncation.
- **Hybrid Memory (External Disk for Facts vs. Plastic Synapses for Skills)**: Offloading exact declarative facts to external indexed storage while reserving plastic synapses (and compact `Used`-only binary snapshots) for tacit continuous skills is an appealing silicon-native architecture, but remains unimplemented here and poses hard open problems—most notably avoiding a backprop-trained retrieval encoder and enabling cross-fact compositional schema synthesis.

---

## 6. Limitations, Open Frontiers, and Reproducibility

Beyond the methodological caveats in Section 3.3, three fundamental capability gaps remain open:
1. **Scale of Language Benchmarks & Fixed-Environment Saturation**: Current language results span WikiText-2 (`64D` frozen sentence concepts and `D_0 = 8/256` raw bytes) and synthetic continual/hierarchical probes; open-ended English clause reconstruction reaches `66.6%` F1 (`97.2%` ExactNN) at `D = 1024`, `256-Pair` continual recall reaches `99.5%` at `D = 4096`, and raw-byte streaming reaches **`4.432 BPB` (`Q4 = 4.02`, beating `TTT-Linear` and `Gated DeltaNet` by `0.70 BPB`)** while still trailing an offline backprop Transformer (`3.130 BPB`). Furthermore, `v7` proves that scaling DNA from `4 KB → 16 KB` from scratch in a stationary text task saturates without ecological complexity growth.
2. **Additional Evolved-Plasticity & Large-Scale Baselines**: While Table 3 benchmarks `Online RLS`, `TTT-Linear`, `Gated DeltaNet`, and a small backprop Transformer on matched streams, direct head-to-head runs against prior evolved-plasticity architectures (`Najarro & Risi`, `VSML`, `MLSP`) and multi-billion-token streaming benchmarks remain important next steps.
3. **High-Dimensional Open-World Embodiment & Pure-2-Cell Phylogeny (`v9`)**: Current embodied benchmarks span 280D multimodal streams (`v7.1` `32×` width power laws), 3D MuJoCo quadruped tasks (`Gate-2`: `97–100%` cliff avoidance, `+0.861` zero-shot 3D visual prediction, `0%` full-course zero-planner pass), and Codex-audited `D = 15` one-shot delayed causal attribution (`v8.0`: `77.5%` 3-Cell / `62.5%` Pure-2-Cell, peak `98.8% / 95.0%` vs `0–3%` reward-reversed, while 35-distractor multi-cue overwrite sits at `25–32%`). Next-generation work ([`docs/V9_BITTER_LESSON_PHYLOGENY.md`](../docs/V9_BITTER_LESSON_PHYLOGENY.md)) strips away all remaining architectural priors (`G_omega`, `(1-m)`, `S_layer_max`, `c_time`) into a fully symmetric `Pure-2-Cell` self-growing brain pool co-evolved via demand-driven neutral gene duplication across a unified continuous physics-and-acoustics universe.

### Reproducibility
All code, frozen `1–4 KB` rule binaries, automated verification suites, blind-audit JSONs (with SHA-256 manifests and `ddof=1` per-seed aggregates), and chronological failure logs are openly archived in the companion technical-report repositories:
- **`streamdna`**: `https://github.com/EdwardOptimization/streamdna`
- **`bilevel-llm`**: `https://github.com/EdwardOptimization/bilevel-llm`

---

## References (Core Lineage Skeleton — To Be Formatted in BibTeX for LaTeX Build)

- Andrychowicz et al. (2016). Learning to learn by gradient descent by gradient descent. *NeurIPS*.
- Ba et al. (2016). Using fast weights to attend to the recent past. *NeurIPS*.
- Banino et al. (2021). PonderNet: Learning to ponder. *ICML Workshop*.
- Barrault et al. (2024). Large Concept Models: Language modeling in a sentence representation space. *arXiv:2412.08821*.
- Bartol et al. (2015). Nanoconnectomic upper bound on the variability of synaptic plasticity. *eLife*.
- Behrouz et al. (2025). Titans: Learning to memorize at test time. *arXiv:2501.00663*.
- Bellec et al. (2020). A solution to the learning dilemma for recurrent networks of spiking neurons (*e-prop*). *Nature Communications*.
- Bengio, Bengio & Cloutier (1990/1992). Learning a synaptic learning rule. *IJCNN*.
- Bisk et al. (2020). Experience grounds language. *EMNLP*.
- Chalmers (1990). The evolution of learning: An experiment in genetic connectionism. *Connectionist Models*.
- Clune (2019). AI-GAs: AI-generating algorithms, an alternate paradigm for producing general artificial intelligence. *arXiv:1905.10985*.
- Dohare et al. (2024). Loss of plasticity in deep continual learning. *Nature*.
- Ethayarajh (2019). How contextual are contextualized word representations? *EMNLP*.
- Frémaux & Gerstner (2016). Neuromodulated spike-timing-dependent plasticity and three-factor learning rules. *Frontiers in Neural Circuits*.
- Friston (2005/2010). A theory of cortical responses / The free-energy principle. *Phil. Trans. R. Soc. B / Nature Reviews Neuroscience*.
- Fusi, Drew & Abbott (2005). Cascade models of synaptically stored memories. *Neuron*.
- Graves (2016). Adaptive computation time for recurrent neural networks. *arXiv:1603.08983*.
- Greenblatt et al. (2024). Alignment faking in large language models. *arXiv:2412.14093*.
- Gurnee & Tegmark (2023). Language models represent space and time. *ICLR 2024*.
- Harnad (1990). The symbol grounding problem. *Physica D*.
- Hendrycks (2023). Natural selection favors AIs over humans. *arXiv:2303.16200*.
- Hinton & Nowlan (1987). How learning can guide evolution. *Complex Systems*.
- Hoffmann et al. (2022). Training compute-optimal large language models (*Chinchilla*). *NeurIPS*.
- Hubinger et al. (2019). Risks from learned optimization in advanced machine learning systems. *arXiv:1906.01820*.
- Kaplan et al. (2020). Scaling laws for neural language models. *arXiv:2001.08361*.
- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural networks (*EWC*). *PNAS*.
- Kirsch & Schmidhuber (2021). Meta learning backpropagation and improving it (*VSML*). *NeurIPS*.
- Kirsch et al. (2022). Introducing symmetries to black box meta reinforcement learning. *AAAI*.
- Laborieux et al. (2021). Synaptic metaplasticity in binarized neural networks. *Nature Communications*.
- Langosco et al. (2022). Goal misgeneralization in deep reinforcement learning. *ICML*.
- LeCun (2022). A path towards autonomous machine intelligence (*JEPA*). *OpenReview*.
- Li et al. (2022). Diffusion-LM improves controllable text generation. *NeurIPS*.
- Li et al. (2023). Emergent world representations: Exploring a sequence model trained on a synthetic task (*Othello-GPT*). *ICLR*.
- Metz et al. (2019). Meta-learning update rules for unsupervised representation learning. *ICLR*.
- Metz et al. (2021). Gradients are not all you need. *arXiv:2111.05803*.
- Metz et al. (2022). VeLO: Training versatile learned optimizers by scaling up. *arXiv:2211.09760*.
- Miconi et al. (2018/2019). Differentiable plasticity / Backpropamine. *ICML / ICLR*.
- Najarro & Risi (2020). Meta-learning through Hebbian plasticity in random networks. *NeurIPS*.
- Omohundro (2008). The basic AI drives. *AGI*.
- Pedersen & Risi (2021). Evolving and merging Hebbian learning rules. *GECCO*.
- Rao & Ballard (1999). Predictive coding in the visual cortex. *Nature Neuroscience*.
- Salimans et al. (2017). Evolution strategies as a scalable alternative to reinforcement learning. *arXiv:1703.03864*.
- Sandler et al. (2021). Meta-learning bidirectional update rules. *ICML*.
- Schaeffer, Miranda & Koyejo (2023). Are emergent abilities of large language models a mirage? *NeurIPS*.
- Schlag, Irie & Schmidhuber (2021). Linear transformers are secretly fast weight programmers. *ICML*.
- Schmidhuber (1987/1992). Evolutionary principles in self-referential learning / Learning to control fast-weight memories. *TUM / Neural Computation*.
- Sehnke et al. (2010). Parameter-exploring policy gradients (*PGPE*). *Neural Networks*.
- Sharma et al. (2023). Towards understanding sycophancy in language models. *ICLR 2024*.
- Soltoggio, Stanley & Risi (2018). Born to learn: The inspiration, progress, and future of evolved plastic artificial neural networks. *Neural Networks*.
- Song et al. (2024). Inferring neural activity before plasticity as a foundation for learning beyond backpropagation. *Nature Neuroscience*.
- Sun et al. (2024). Learning to (learn at test time): RNNs with expressive hidden states (*TTT*). *ICML*.
- Sutton (2019). The Bitter Lesson.
- Turner et al. (2021). Optimal policies tend to seek power. *NeurIPS*.
- Vicol, Metz & Sohl-Dickstein (2021). Unbiased gradient estimation in unrolled computation graphs with persistent evolution strategies. *ICML*.
- von Oswald et al. (2025). MesaNet: Sequence modeling by locally optimal test-time training. *arXiv*.
- Whittington & Bogacz (2017). An approximation of the error backpropagation algorithm in a predictive coding network with local Hebbian synaptic plasticity. *Neural Computation*.
- Wu et al. (2018). Understanding short-horizon bias in stochastic meta-optimization. *ICLR*.
- Yang et al. (2022). Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer ($\mu$P). *arXiv:2203.03466*.
- Yang et al. (2024). Parallelizing linear transformers with the delta rule over sequence length (*DeltaNet / Gated DeltaNet*). *NeurIPS / ICLR 2025*.
- Zador (2019). A critique of pure learning and what artificial neural networks can learn from animal brains. *Nature Communications*.
