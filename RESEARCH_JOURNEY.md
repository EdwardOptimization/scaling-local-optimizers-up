# Research Journey: From Early Dead-Ends to Scaling Laws and Minimal Digital Phylogeny

> **中文版**: [`docs/RESEARCH_JOURNEY.zh-CN.md`](docs/RESEARCH_JOURNEY.zh-CN.md)  
> **4-Repository Program**: [`scaling-local-optimizers-up`](https://github.com/EdwardOptimization/scaling-local-optimizers-up) (Flagship) · [`streamdna`](https://github.com/EdwardOptimization/streamdna) (Embodied Phylogeny Paper) · [`bilevel-llm`](https://github.com/EdwardOptimization/bilevel-llm) (Language Report) · [`basic-mind`](https://github.com/EdwardOptimization/basic-mind) (3D Body & Speech Report)

Final papers present clean architectures and converged scaling curves; they rarely show **how many intuitive ideas had to fail** to arrive there. This document records the chronological 45-day scientific journey (`November 10 – December 25, 2026`) behind this four-repository program—including our early detours, a near-fatal false negative, the December 21–22 bilevel meta-learning turning point, and how every subsequent empirical wall forced a stricter adherence to **Sutton's *Bitter Lesson*** and **quantitative scaling laws**.

---

## Phase I · Early One-Shot & "Infant Network" Explorations (`Nov 10 – Dec 3, 2026`)

We began in `basic_mind` (`Rounds 1–10` and `oneshot_E1–E22`, up to `100M`-step three-seed runs) with a deceptively simple question: *how can a blank infant-like neural network learn new concepts, spatial relations, and scene memories in one or a few experiences without offline batch retraining?*

- **What broke**: Every hand-crafted fast-memory rule hit a brittle tug-of-war between **plasticity and catastrophic overwriting**. Protecting old memories froze new learning; opening fast Hebbian writes erased prior representations within dozens of steps; and engineered support-protection masks failed whenever input distributions shifted.

---

## Phase II · Embodied Shields, Tiny Genomes, and a Critical False Negative (`Dec 9 – Dec 20, 2026`)

Moving into continuous physics (`basic-mind` `Gen 1–4` and `Meta-Genome v1–v10 / c2–c10`), we tried evolving compact genomes (`27 B` in `59P`, `36 B` in `90P–92P`, `120–200 B` in `Meta-Genome`) for survival and multi-agent competition. Despite promising sparks—such as a `27 B` INT8 local rule (`59P`) generalizing zero-shot from `D = 20 → 128`—we slammed into **three major walls**:

1. **The "Passive Stone" Attractor (`61E–64P`)**: In open-ended ecological evolution, whenever brain or motor activity cost metabolic energy and food rewards were sparse or delayed, populations repeatedly collapsed into zero-firing "stones" that conserved energy until starvation rather than paying the upfront metabolic cost of exploration.
2. **Cold-Start Dilution at Scale (`92P`)**: When a small rule dynamically spawned new blank neural units (`N = 16 → 1,024`), freshly recruited units injected uncalibrated noise or diluted existing representations (`-0.166` early-step penalty), cancelling out late-stage capacity gains.
3. **The "Online Small-Network Evolution" Trap (A Near-Fatal False Negative)**: In one mid-December thread, we tested whether an agent could evolve or self-modify a tiny network's weights and update parameters *online* within its own lifetime. It collapsed into double non-stationarity and degenerate short-horizon attractors (an empirical instance of online inner-optimizer instability / mesa-optimization pathology on tiny networks). At that moment, we nearly concluded that **"searching for a minimal digital DNA whose intelligence scales with network size is impossible."**

Looking back, that failure was caused by **conflating two timescales that biology keeps strictly separate**: *phylogenetic evolution* of the learning rule versus *ontogenetic execution* of the rule inside a growing brain.

---

## Phase III · The December 21–22 Turning Point: Bilevel Meta-Learning & The Genomic Bottleneck

Around **December 21–22, 2026**, re-examining the problem through **Zador's Genomic Bottleneck (2019)** and **strict bilevel meta-optimization** unlocked the entire program:

1. **Strict Phylogeny / Ontogeny Separation**:
   - **Outer Loop (Phylogeny)**: Evolution (zero-order PGPE / CMA-ES or hybrid `Staged B → A`) optimizes *only* a compact, dimension-agnostic **local plasticity & neural dynamics program (`252 B – 16 KB`)** that is **100% frozen during every individual's lifetime**.
   - **Inner Loop (Ontogeny)**: At birth, the runtime network starts with zero or random untuned task synapses—whether `64` neurons wide or `4,096` neurons wide—and learns strictly locally online with **zero backpropagation and zero Softmax**.
2. **Zero-Residual Recruitment (`S2-S0 → S2-S1`)**: Attaching newly recruited microcolumns or awakened cells with **exact zero outgoing weights (`W_out = 0`)** over a shared trunk eliminated cold-start dilution (`0.00e+00` immediate behavioral shock) and lifted 32-regime 3D MuJoCo recall **`54×`** (`0.0029 → 0.1543`).
3. **Metabolic ATP as a Compression Force (`AV-2e`)**: Pairing OOD testing with multiplicative metabolic ATP pressure compressed active columns `2.8×` while shattering the `0.63` nearest-neighbor rote-memorization ceiling to **`0.781`** zero-shot compositional generalization ($p_{\text{Holm}} = 2.37\times 10^{-8}$).

Once this bilevel formulation clicked, breakthroughs accelerated rapidly and naturally branched into **three specialized experimental repositories**, each testing a distinct scientific axis while cross-pollinating the others.

---

## Phase IV · Three Parallel Fronts Testing *The Bitter Lesson* and Scaling Laws (`Dec 22 – Dec 25, 2026`)

### Front 1 · `basic-mind` — Pushing Sub-Kilobyte 3D Embodiment & `16 kHz` Inner Speech to Their Scaffold Limit
- **What succeeded (`252–552 B`, Native C++17 MuJoCo 4.2.0 FP64 & `16 kHz` Klatt Speech)**:
  - Extrapolative zero-retrain 3D cortical scaling across `M = 8 → 16 → 32 → 64` (`S2-S2`, $p_{\text{Holm}} \le 9.46\times 10^{-4}$);
  - Balanced full-3-axis `24-DoF` dexterous hand rotation (`S2-H2`, `256 B`: zero-shot unseen `Hand24 × 90 g` **`K = 0.3107` / `30.6%` pass**);
  - Unified `6–24 DoF` legs + hands breaking the **`30 s` real limb-amputation online self-healing wall** (`S3-B1..B4b`, `288–352 B`, unseen `Hex12` paired DiD **$p = 5.02\times 10^{-5}$**, `2.61–2.91×` `L_phi` mirror gain, `0.47 mm/s` dead-stop braking);
  - Tokenizer-free `16 kHz` articulatory speech spontaneously evolving **conversational turn-taking** under shared-air own-voice masking (`Omni-7`, $p = 5.59\times 10^{-9}$) and **`3.5 s`-delayed overt-silent System-2 inner-voice self-critique** (`Omni-8/9`, `536 B`, `66.7–69.5%`, $u_{\text{throat}} \equiv 0$, `cap = 8 → 4,096` scaling at `p99 = 0.0012 ms`).
- **The Bitter-Lesson Wall It Exposed**: While the evolved genomes were tiny (`252–552 B`), their C++ interpreters still separated spinal oscillators, cortical microcolumns, and vocal loops (`~900` lines), and merging visual/auditory sheets densely (`Omni-10`) incurred a **`-13.5 pp` cross-modal crosstalk tax**. True scalability required eliminating hand-carved macro-anatomy altogether.

### Front 2 · `bilevel-llm` — `64×` Language Width Power Laws & The Fixed-Environment DNA Saturation Wall
- **What succeeded (`1.04–16.04 KB`, PyTorch `torch.no_grad()`, Zero Softmax)**:
  - Replacing truncated BPTT (`v5`) with zero-order PGPE (`v6`) eliminated dead-seed collapses (`9/9` live) and boosted unseen Wikipedia open-ended clause generation by **`+37.5 pp` Token F1** (`28.7% → 66.2%`, `95.8%` ExactNN);
  - Freezing `v7 4 KB` (trained *only* at `D = 64`) and widening runtime layers **`64×` (`D = 64 → 4,096`)** produced clean power laws: `256-Pair` conflicting recall **`30.9% → 99.5 ± 0.1%`** ($R^2 = 0.9981$), `512-Pair` **`16.5% → 81.6%`** ($R^2 = 0.9933$), and `16-Doc` real `WikiText-2` continual recall **`0.296 → 0.725`** ($R^2 = 0.9971$, held-out extrapolation MAPE **`1.48%`**);
  - On peripheral-free `Byte-256` streams, frozen `4 KB` reached **`4.432 BPB` (`Q4 = 4.02`)**, beating matched online **`TTT-Linear` (`5.131`)** and **`Gated DeltaNet` (`5.129`)** by **`-0.70 BPB`**, while confirming `M = 1 → 4` multimodal grounding gains (`+40.2 pp`) and lossless `FP16/BF16` + viable `INT8 (+SR)` plasticity.
- **The Scaling Wall It Exposed (`1 → 16 KB` Saturation)**: Scaling `|\text{DNA}|` from `1 → 2 → 4 KB` monotonically improved `L3 BPB` (`4.691 → 4.627 → 4.544`), whereas cold-starting **`8 → 16 KB` plateaued (`4.693 / 4.722 BPB`)**—proving empirically that **larger genomes cannot be unlocked in a stationary single-task environment; ecological complexity and genome capacity must co-scale via neutral gene duplication**.

### Front 3 · `streamdna` — Ruthless De-Scaffolding (`v7.1 → v8.0 → v9.1`), Six-Stage Physical Phylogeny & Cross-Universe Exam
1. **`StreamDNA v7.1` (`2,560 B` Homogeneous 3-Cell Stack)**: Stripped out planners, 2D grids, and episodic ring buffers. Achieved **`32×` (`D = 64 → 2,048`)** zero-`malloc` FP64 power laws (`Vis_B 74.5% → 100.0%`, $R^2 = 0.9994$; `WM_Dist 58.3% → 93.1%`), **`3.26×` real C++ sparse wall-clock speedup**, and zero-shot 3D MuJoCo `VisR2 +0.701 → +0.861`—while exposing a **`D ≈ 1–2` tick delayed-attribution wall**.
2. **`StreamDNA v8.0` (`4,096 B` Eligibility Traces & `Pure-2-Cell` Ablation)**: Under independent adversarial Gate-0 auditing (`10/10` checks), adding DNA-learned local eligibility traces solved leak-free `1-Shot D = 15` delayed causal attribution (`3-Cell` **`77.5 ± 21.7%`**, peak `98.8% → 0.0%` reversed). Crucially, **`Pure-2-Cell`** (deleting *both* hardcoded `(1 - m)` consolidation and `G_omega`) achieved **`62.5 ± 23.3%`** (peak **`95.0% → 3.1%` reversed**)—proving two homogeneous cells suffice, while exposing cold-start seed variance that motivated phylogenetic curriculum scaling.
3. **`StreamDNA v9.0 → v9.1` (`1,040–8,320 B`, 100% Bitter-Lesson Digital Phylogeny)**:
   - Removed every remaining coordinate tag (`c_depth`, `c_time`), layer-wide `S_max`, pre×post products, and psychological proxy rewards (`core/streamdna_v9.hpp`, `161`-line `step()`).
   - Passed **6 rounds of ruthless adversarial Gate-0 audits** (`18/18` checks, `15/15` negative mutation traps, `[0,0,0,0,0,0]` spawn overlaps across `1,536` worlds, `6/6` RTX 5090 IEEE-754 hardware parity, `1.30M life-ticks/s`).
   - Evolved under **one physical energy conservation law ($\max |E_{\text{err}}| \le 3.18\times 10^{-12}$)** and prime-rotated (`9173`) backward replay across **6 physical biomes** (`S1` Tidepool → `S2` `τ ∈ [10,200]` Poison & 4-Quadrant RGB XOR → `S3` Randomized Injured Bodies → `S4` Generic Rigid-Body Tools & Unbypassable Deep Alcove → `S5` Surviving Experienced Elders → `S6` Shared-Air 2D Wave Acoustics & Uniform-Fracture Coop):
     - Broke `v9.0`'s Stage 3–6 sparse wall (**`S4 +29.47`**, `ΔL_phi = +27.73`, `repro = 0.61`);
     - Proved **`+26.24` metabolic hidden-interneuron utility** (`S202` on `S4` over zero-hidden `n48h0`) and **`+2.10` to `+2.61` mean (`+6.03` peak) zero-reward survival gain from `Experienced Elders` over `Naive Peers`**;
     - Proved **demand-driven `1,040 → 2,080 → 4,160 → 8,320 B` (`0.00e+00`) neutral gene duplication** (`+9.66` Stage-6 blind gain on `S303` while `S202` stayed compact at `1,040 B`) and **zero-forgetting retention across all 6 stages `S1..S6` simultaneously**.
4. **The Cross-Universe Final Exam (2D-Evolved `v9.1` → Unseen 3D MuJoCo & 16-D Continuous AV)**:
   - Without touching a single line of `core/streamdna_v9.hpp` or retraining (`allocs = 0`, full `40`/`48`-wire random birth permutation), 2D-evolved champions transferred positive online error suppression to **unseen 3D MuJoCo `Quad8-3D`** (`S101 +66.60`, `+0.384 m`, leg-amputation healing DiD `+1.08`; `3/3` `n64h8 > n48h0`) and **`16-DoF Hand16-3D`** (`4/4` `ΔL_phi > 0`, `S101 +57.37` cutting counterproductive spin `3.5×`) plus `8.5×` AV OOD silence restraint (`0.118`), while 16-D AV next-frame cosine stayed at chance (`0.000 ± 0.003`).
   - This isolated a crisp unifying physical law: **a single global metabolic scalar (`blood_dE`) transfers zero-shot across 2D and 3D bodies to suppress energetic physical errors, whereas high-dimensional continuous sensory/language waveform prediction requires per-synapse local predictive residuals.**

---

## Summary: Seven Counterexamples That Shaped the Architecture

| # | Naive Hypothesis / Early Attempt | Empirical Failure / Counterexample | Bitter-Lesson Resolution |
|---:|---|---|---|
| **1** | Evolve or mutate small networks *online* within one life | Double non-stationarity & degenerate attractors (false negative on minimal DNA) | **Strict Bilevel Split**: outer evolution freezes `1–8 KB` rule; inner blank network adapts locally online |
| **2** | Spawn flat zero-initialized columns/cells at scale (`92P`, `S2-S0`) | Cold-start noise & denominator dilution (`-0.166` early drop; multi-column penalty) | **Zero-Residual Attachment (`W_out ≡ 0`)**: `0.00e+00` shock at mitosis & `54×` 3D recall lift (`S2-S1`) |
| **3** | Pure accuracy fitness without metabolic cost (`AV-2d`) | Spawns 1 column/example; hits `0.548` nearest-neighbor rote ceiling | **Real Metabolic ATP Pressure**: `2.8×` column compression & `0.781` zero-shot compositional leap (`AV-2e`) |
| **4** | Truncated meta-gradients (BPTT) for `2–4 KB` long-horizon rules (`v5`) | Chaotic meta-gradients, `1/3` dead-seed collapse at `4 KB`, tick-1 stopping collapse | **Zero-Order PGPE / Confirmed Sep-CMA-ES (+ `Staged B → A`)**: `9/9` live seeds, `+37.5 pp` OpenGen F1 (`v6/v7`) |
| **5** | Scale `|\text{DNA}|` `1 → 16 KB` from scratch on one stationary task (`v7`) | `1 → 4 KB` improves (`4.544 BPB`), `8 → 16 KB` plateaus (`4.722 BPB`) | **Co-Scaled 6-Stage Ecology + `0.00e+00` Neutral Gene Duplication**: `S303` `4 → 8 KB` jumps `+9.66` on Stage 6 (`v9.1`) |
| **6** | Hand-partitioned C++ macro-pathways (`Omni-10`) & `(1-m)` / `G_omega` scaffolds | `~900`-line interpreter ceiling & `-13.5 pp` cross-modal crosstalk tax | **100% Index-Symmetric `Pure-2-Cell` (`C_theta + L_phi`)**: mandatory 40-wire birth perm, `161`-line `step()` (`v8.0 → v9.1`) |
| **7** | Expect 2D scalar-hormone (`blood_dE`) evolution alone to predict 16-D AV streams | Transfers to 3D MuJoCo error suppression (`+57.37`), but 16-D AV `Cos = 0.000` | **Next Frontier (`v9.2`)**: unify `Pure-2-Cell` metabolic survival with emergent per-synapse local predictive residuals |
