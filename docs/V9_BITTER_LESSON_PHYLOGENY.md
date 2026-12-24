# StreamDNA v9: 100% Bitter-Lesson Phylogenetic Scaling Roadmap

> **Core Mandate**: Zero human-crafted psychological rewards, zero stage-specific architectural modules, zero hardcoded block-competition or neuron serial numbers, zero scripted mini-game switches, and zero manual width/depth (`D × L`) grid searches. Scale intelligence strictly through **compute + continuous physical survival + neutral gene duplication + lifetime-frozen local plasticity**.

---

## 1. Immutable `Pure-2-Cell` Core (`core/` Never Changes Across Stages 1–6)

1. **Two Homogeneous Local Primitives Only**:
   - **Vertex (`C_theta`)**: Shared neuron cell across every node in the graph. **No neuron index `k/(D-1)`** (`100%` hidden-node permutation symmetry), **no layer-wide `S_layer_max` block-competition formula**. Reads strictly local state (membrane potential, incoming current, firing-rate EMA, local prediction discrepancy, blood-borne physical energy delta `ΔE`) and emits membrane update, firing threshold, trace decay rates, and a local **cell-recruitment (mitosis) signal**.
   - **Signed Edge (`L_phi`)**: Shared synapse cell across every directed connection ($w \in \mathbb{R}$, excitatory $w > 0$ and inhibitory $w < 0$, sensory, recurrent/lateral, deep, and motor). **No hardcoded `(1 - m)` multiplier** and **no separate `G_omega` motor-gate cell**. Sparse specialization and cross-modal gating must emerge naturally via `C_theta` self-thresholding and `L_phi` inhibitory/metaplastic weights under metabolic pressure.
2. **Self-Growing Dormant Brain Pool (Zero `malloc`, Zero Manual `D × L`)**:
   - Pre-allocate a fixed-memory dormant cell pool (`N_max` cells, initially `N_init` active; dormant cells have `w_out = 0`, `h = 0`, `0` compute cost, `0` ATP cost).
   - Active cells recruit dormant cells purely via `C_theta`'s local trophic output when body energy `E` covers physical construction cost; newly awakened cells attach with **`w_out = 0` (zero-residual continuity, `0.00e+00` behavioral shock)**. Chronically silent cells return to dormancy (apoptosis).
   - Hardware `16/32`-unit tiling is restricted strictly to **mathematically lossless `0 × W = 0` warp zero-skipping** (`0.00e+00` difference vs. dense evaluation).

---

## 2. One Continuous 2D Physics & Acoustics Universe (Backward-Inclusive Biomes)

No scripted logic puzzles (`if key: open_door`) and no separate mini-games. One unified continuous 2D rigid-body + ray-occlusion optics + damped wave-acoustics engine unlocks progressively richer ecological biomes while **keeping 100% of earlier biomes active in the world**:

| Biome Stage | Ecological Addition (Pure Physics & Multi-Agent Coexistence) | Emergent Capability Pressured by Survival |
| :--- | :--- | :--- |
| **Stage 1 · Tidepool** | Chemical/light gradients, drift currents, basic sensors + thrusters | Homeostasis, chemotaxis, immediate valence reflexes |
| **Stage 2 · Delayed Digestion & Occlusion** | Per-life randomized food/toxin appearances, **digestion delay `τ = 10–200` ticks**, rock occlusion | Multi-timescale causal eligibility traces & working memory (blind eaters die) |
| **Stage 3 · Dynamic Morphology & Predation** | **Per-life randomized body morphology** (variable limb count/DoF, segment lengths, masses, muscle torque polarity `±1`) + mid-life growth & acute limb injury/load + fleeing prey/predators | True online body adaptability: discovering arbitrary limb kinematics, recalibrating during growth/amputation, interception dynamics |
| **Stage 4 · Generic Rigid-Body Tools & Irreversible Traps** | **No hardcoded `Rock`/`Stick` classes** — only generic continuous `RigidBody(aspect_ratio, mass, density, friction, restitution, fracture_threshold)` with per-life randomized visual appearance + **compositional `(Property A × Property B)` objects** + brittle food casings, gravity-barrier obstacles, narrow crevices, seasonal patch depletion, and **high-cost irreversible traps** (where blind muscle impulse costs far more energy than cheap internal brain ticks) | True tool adaptability (active physical probing), compositional generalization, active exploration after satiation, and **overt-silent System-2 mental simulation / self-critique (`u_motor ≈ 0`) before acting** |
| **Stage 5 · Cross-Morphology Generational Overlap (`Elders + Newborns`)** | Experienced elders and naive newborns (with **different body sizes / limb morphologies / injury states**) coexist in the same arena, observing only macroscopic sensory trajectories (zero action/torque labels) | **Zero-action-label cross-morphology & cross-scale imitation** (copying safe elder diets, tool maneuvers, and escape paths avoids lethal poison/traps) |
| **Stage 6 · Shared-Air Multi-DoF Acoustics & Asymmetric Cooperation** | Multi-DoF continuous vocal tract (with **per-life randomized throat map** like `AV-8`) + multi-band ear membrane in a **real shared-air 2D acoustic field (`ear = self_nearfield + others`)** + visually occluded cooperative prey/hazards | **Spontaneous babbling self-calibration, emergent conversational turn-taking** (forced by shared-air own-voice masking, `Omni-6/7`), grounded tokenizer-free vocal dialogue, and internal inner-speech loops |

---

## 2B. Complete 12-Capability Emergent Target Inventory (Synthesized From All 4 Prior Lines)

Zero of these 12 capabilities may be hardcoded as brain modes (`if(OOD)`, `if(think)`, `if(turn_take)`, `if(imitate)`, `if(heal)` are all **BANNED** in `core/streamdna_v9.hpp`). Every single one is pressured purely by physical laws in `world2d_v9.hpp` and audited in sealed blind exams:

1. **Physical Receptor AGC (Scale-Free Equal Bus)** *(from `S1.5-C/R6`, `S2-I1b`)*: Physical organ-level DC-removal & adaptive gain control at the body/sensor boundary (preventing `144×` DC hijacking and preserving `4×` cross-scale invariance without privileged channels).
2. **Zero-Template Multi-Morphology & High-Dynamic Control** *(from `S3-B1 → B4b`, `S2-H2`)*: Single frozen DNA controlling arbitrary randomized DoF limbs/grippers (run, dead-stop braking, crouch/leap, steep slopes, `2.5×` load, 3-axis dexterous object manipulation).
3. **Acute Mid-Life Injury Self-Healing & Reversible Wakeup** *(from `B1` `p=5e-5`, `S1.5-R2`, `AV-2e/3`)*: Limb severance, growth drift, heavy load, or vocal-tract perturbation automatically triggers local plasticity/exploration wakeup and quiets down once recalibrated.
4. **Efference-Copy Self-vs-Other Physical Mirror** *(from `B1–B4b`, `AV-8`)*: Predicting sensory consequences of own muscle/vocal actions to separate self-caused motion/sound from external objects, predators, and peers.
5. **Generic Rigid-Body Tool Adaptability** *(from `S2-H2/H3b` + Stage 4)*: Discovering randomized mass/leverage/impulse of unfamiliar continuous rigid bodies by active touch and wielding them as temporary body extensions.
6. **Zero-Branch Honest OOD Silence / Epistemic Restraint** *(from `AV-1`, `Omni-2/4/9`)*: Refusing to act/speak impulsively on truly unknown cues (`u ≈ 0`) without any `if(OOD)` branch — emerging from energy/damage penalties and local representation geometry.
7. **Satiated Exploration & Internal Boundary Dreaming** *(from `AV-5`, `S1.5-R1`, `Conjecture Axiom 3`)*: Avoiding dark-room stone collapse via patch depletion & seasonal scarcity, staying physically quiet when safe while continuing internal rehearsal/exploration.
8. **Zero-Action-Label Cross-Morphology & Cross-Scale Imitation** *(from `S2-I0..I2`, `AV-2c/8`)*: Smaller, injured, or differently-shaped newborns learning from experienced elders purely via macroscopic sensory streams.
9. **Spontaneous Babbling & Shared-Air Conversational Turn-Taking** *(from `AV-8`, `Omni-6/7`)*: Self-calibrating a randomized continuous vocal tract via own auditory feedback, and listening silently while peers speak because near-field own-voice masking physically blocks talk-over in shared air.
10. **Overt-Silent System-2 Mental Simulation & Counterfactual Self-Critique** *(from `AV-4/6d`, `Omni-8/9`, `S2-H3b`)*: Holding muscles/throat silent (`u_motor ≈ 0`) while running multi-step internal recurrent simulation/critique before committing to irreversible high-cost actions or crossing gravity/habit traps.
11. **Mid-Life Dynamic Growth Plug-In & Zero-Shot Compositional Generalization** *(from `Omni-9` `Obj 6`, `Omni-11`, `S2-S1`, `92P`)*: Newly awakened `w_out = 0` cells absorb brand-new mid-life objects/tools and plug zero-shot into existing planning/communication loops without catastrophic forgetting, generalizing to unseen `(Property A × Property B)` combinations.
12. **Zero-Retrain Hierarchical Scale-Up (`N_active` & `D`) Without Collapse** *(from `S2-S2`, `Omni-10/11`, `StreamDNA v7.1`, `Bilevel-LM v7`)*: Freezing the evolved DNA and lifting the dormant pool cap produces monotonic sample-efficiency & capacity scaling across sensory and deep layers together.

---

## 3. Single Immutable Physical Fitness Across All Stages

Zero curiosity bonus, zero imitation loss, zero communication reward, and zero stage-scheduled ATP curriculum:

$$\Delta E_t = E_{\text{ingested}, t} - E_{\text{basal}} - E_{\text{muscle}, t} - E_{\text{brain\_ATP}, t} - E_{\text{damage}, t}$$

- $E_t \le 0 \implies \text{death}$; $E_t \ge E_{\text{repro}} \implies \text{reproduction}$.
- Outer Darwinian fitness is strictly **lifetime survival and cumulative net energy / reproductive surplus**.

---

## 4. Demand-Driven Neutral Gene Duplication (Measuring True Minimal DNA)

1. **Do not pre-assign KB sizes to stages**: Advance the smallest genome (`~1 KB`) across Stages `1 → 6` until outer survival fitness genuinely plateaus while unharvested ecological energy remains high—empirically measuring the **minimal sufficient DNA size** for each intelligence rung.
2. **Function-Preserving Gene Duplication (`H → 2H`)**: Only upon an empirical plateau, double `(H_c, H_l)` hidden widths with `W_out_new = 0` and tiny symmetry-breaking input jitter (`0.00e+00` behavioral discontinuity at duplication), optimized via natural-gradient / adaptive-step PGPE without manual freeze/unfreeze timers.

---

## 5. Anti-Overfitting Locks & Sealed Cross-Universe Transfer Exams

1. **Mandatory Birth-Time Full Wire Permutation (`perm_all`)**: At the birth of every single life, randomly permute **all** sensory and motor wire indices so DNA is mathematically barred from hardcoding innate wire-specific reflexes (`100%` of sensorimotor semantics must be learned online).
2. **Mandatory Independent Gate-0 Adversarial Audit**: Every code/biome change pauses before GPU evolution for line-by-line adversarial shortcut/crutch auditing (`Codex`).
3. **Sealed Zero-Retrain Cross-Universe Exams**: Outer evolution runs **exclusively** in the 2D physics/acoustics universe; frozen DNA checkpoints are tested **zero-shot (`0` retraining)** on:
   - **3D MuJoCo Limbs & Dexterous Hands** (`6–24 DoF`), and
   - **Continuous Audio-Visual Streams** (foveated active vision + real audio + mirror robot-head self-view + interactive dialogue).
