# ALife Campaign — System Design & Current Status

> **Campaign Goal (`CAMPAIGN.MD`):** Build a continuous-field artificial world — watchable live in the browser and validated with honest controls — where self-organized, multi-part motile creatures (1) hold together and survive contact, (2) live in a resource ecology that rewards motion, (3) coexist across multiple species long-term, and (4) evolve by in-world natural selection.

---

## 1. Core Architectural Bet

Following Path 2 of `CAMPAIGN.MD` (*the Lenia family*), we built a **unified continuous-field PDE framework** that spans Classical Lenia, Multi-Channel Flow-Lenia, and a Metabolic Grazing Ecology within one codebase — running identically in a native Apple Accelerate C engine (for fast headless science, searches, and controls) and a live 60 FPS WebGL2 GPU browser explorer.

### Why Multi-Channel Non-Reciprocal Flow-Lenia + Grazing Ecology?
| Mechanism | Classical Lenia (Orbium) | Plain Flow-Lenia (Unscaled) | **Our Design: Scaled Non-Reciprocal Flow-Lenia + Grazing Ecology** |
| :--- | :--- | :--- | :--- |
| **Motility** | Fast (`0.64 px/step`) | Sluggish (`~0.02 px/step`) | **Fast (`0.26–0.41 px/step`)** via $O(R)$ gradient scaling + non-reciprocal multi-channel chase/flee |
| **Multi-part form** | Single-channel glider | Often single blobs | **Articulated 2- and 3-organ swimmers** (medusa cap + core; membrane-enclosed 3-organ swimmers) |
| **Contact / Collisions** | Annihilates or explodes into Turing labyrinth | Survives contact | **8/8 (100%) head-on collision survival**, retaining 73–92% speed in crowded 256×256 arenas |
| **Ecology & Reproduction** | No mass budget / no food | Strictly mass-conserving (no eating, birth, or death) | **Depletable food field + Cooperative Allee metabolism + emergent physical fission** |

---

## 2. Physics & Mathematical Specification

All fields live on a periodic 2D torus $\Omega = [0, N)^2$ ($N = 128$ or $256$).

### 2.1 State Variables
- **Matter channels:** $A_0, \dots, A_{C-1}(x,y) \ge 0$ ($C \in \{1, 2, 3\}$). Total local biomass is $M(x,y) = \sum_{c=0}^{C-1} A_c(x,y)$.
- **Resource / Food field:** $F(x,y) \in [0, 1]$.

### 2.2 Multi-Channel Affinity Field (Non-Reciprocal Interactions)
Each ordered kernel $k \in \{0, \dots, K-1\}$ maps a source channel $s_k$ to a target channel $t_k$ via a normalized radial Gaussian-ring kernel $K_k$ of radius $R_k = R_{\text{rel},k} R$ ($R = 13\text{ px}$):

$$
K_k(r) = \frac{1}{Z_k} \exp\left(-\frac{(r/R_k - r_k)^2}{2 w_k^2}\right) \mathbf{1}_{r < R_k}
$$

Channel affinities combine signed growth bells $G_k(u) = 2 \exp\left(-\frac{(u - \mu_k)^2}{2 \sigma_k^2}\right) - 1$:

$$
U_c = \sum_{k:\, t_k = c} h_k \, G_k(K_k * A_{s_k})
$$

Because $h_{a \to b} \neq h_{b \to a}$ (and kernels differ in radius/ring structure), multi-channel bodies spontaneously break parity symmetry and self-propel.

### 2.3 Dimensionally Scaled Advection & Steric Pressure
Because $\lvert \nabla U_c \rvert \sim 1/R$, scaling affinity gradients by $\lambda_u \sim O(R)$ (`flow_scale` $\in [8, 26]$) recovers fast motility while preserving steric collision avoidance:

$$
\alpha(M) = \operatorname{clip}\left(\left(\frac{M}{\theta_A}\right)^n,\, 0,\, 1\right), \qquad \mathbf{F}_c = (1 - \alpha)\,\lambda_u \nabla U_c - \alpha\,\lambda_p \nabla M
$$

Gradients $\nabla U_c, \nabla M$ are computed with an isotropic $3 \times 3$ Sobel stencil to minimize grid-axis bias. Displacements $\Delta \mathbf{x}_c = \Delta t\,\mathbf{F}_c$ are clamped to $\lvert \Delta \mathbf{x}_c \rvert \le d_{\max}$ (`1.6 px`).

### 2.4 Exact Mass-Conserving Reintegration Tracking
Each cell's mass $A_c(\mathbf{x})$ is transported as a square kernel of half-width $s = 0.55$ centered at $\mathbf{p} = \mathbf{x} + \Delta \mathbf{x}_c$, distributed onto overlapping cells by exact 2D box-overlap area:

$$
w_j(p) = \frac{\max\left(0,\; \min(p + s, j + \tfrac{1}{2}) - \max(p - s, j - \tfrac{1}{2})\right)}{2s}, \qquad W_{i,j}(\mathbf{p}) = w_i(p_x)\,w_j(p_y)
$$

- **C engine (`src/sim_core.c`):** Exact scatter formulation.
- **WebGL2 GPU shader (`web/index.html`):** Exact gather formulation over the $7 \times 7$ neighborhood (mathematically identical since $d_{\max} + s < 2.5 < 3$, guaranteeing strict 100% mass conservation in the advection step).

### 2.5 Metabolic Grazing Ecology (Current Design)
After conservative advection, biomass exchanges mass with the depletable nutrient field $F$:

1. **Food dynamics** (slow regeneration, weak diffusion, biomass grazing):

   $$
   \frac{\partial F}{\partial t} = r_F (1 - F) + D_F \nabla^2 F - \kappa M F
   $$

2. **Body-scale nutrient & organ circulation** (Gaussian blur of width $\sigma_{\text{circ}} = 9\text{ px}$, spanning an organism's head-to-tail diameter):

   $$
   \tilde{F} = K_{\text{circ}} * F, \qquad \bar{A}_c = K_{\text{circ}} * A_c, \qquad \bar{M} = \sum_{c=0}^{C-1} \bar{A}_c
   $$

3. **Cooperative Allee gate** (prevents trace diffuse dust $M \ll M_0$ from turning into Fisher-KPP reaction waves):

   $$
   \operatorname{Allee}(M) = \frac{M^2}{M^2 + M_0^2}
   $$

4. **Body-scale stoichiometric homeostasis & basal metabolic decay:**

   $$
   H_c = \operatorname{clip}\left(\frac{\bar{M}/C}{\bar{A}_c + 0.05\,\bar{M}},\; 0.1,\; 2.5\right)^p, \qquad \left.\frac{\partial A_c}{\partial t}\right\rvert_{\text{meta}} = \eta\,\tilde{F}\,\operatorname{Allee}(M)\,H_c\,A_c - \mu_{\text{decay}} A_c
   $$

   Notice that new tissue of channel $c$ is still synthesized **exclusively within channel $c$** (never smearing one organ into another), while $H_c$ automatically throttles over-represented organs, boosts under-represented organs, and starves incomplete single-channel fragments ($\bar{A}_c \approx \bar{M} \implies H_c \approx 0.48^p$).

**Physical rationale for the Motility Advantage:** A stationary body depletes local food to $F_{\text{stat}} \approx \frac{r_F}{r_F + \kappa \bar{M}} \ll \frac{\mu_{\text{decay}}}{\eta}$ and shrinks/starves in its own depletion hole. A swimmer continually enters fresh food ahead of its grazed wake ($\tilde{F} > \frac{\mu_{\text{decay}}}{\eta}$), gains mass, and undergoes spontaneous physical fission when its mass exceeds its single-soliton stability limit.

---

## 3. Software & Compute Architecture

```
/Users/aosman/alife-campaign/
├── src/
│   ├── sim_core.h, sim_core.c       # Unified C engine (Apple Accelerate vDSP 2D FFT,
│   │                                #   Flow-Lenia, Classical Lenia, Hybrid buffer, Ecology,
│   │                                #   periodic connected-component creature tracker)
│   └── bench_fft.c                  # Hardware FFT benchmark (0.070 ms @ 128², 0.253 ms @ 256²)
├── experiments/
│   ├── exp1_motility_collision.c    # Baseline Orbium + unscaled Flow-Lenia search
│   ├── exp1b_breakthrough.c         # Non-local crowding buffer + 8-thread scaled Flow-Lenia search
│   ├── exp2_grazing_ecology.c       # Initial grazing ecology sweep (uncovered wave-front pollution)
│   ├── exp2b_allee_ecology.c        # Allee threshold calibration
│   ├── exp2c_circulation.c          # Body-scale nutrient circulation test
│   ├── exp2d_stoich_ecology.c       # Coupled biosynthesis vs matched symmetrized sedentary control
│   └── diag_fission.c               # Single-fission → stall → die-out quantitative diagnostic
├── web/
│   └── index.html                   # Self-contained WebGL2 RGBA32F GPU live explorer (60 FPS)
├── serve.py                         # Zero-dependency local HTTP server (http://127.0.0.1:8080)
├── results/                         # Saved top genomes (*.json) and snapshots (*.png)
├── EXPERIMENT_LOG.md                # Chronological experimental record
└── DESIGN.md                        # This document
```

### Live Browser Explorer (`web/index.html`)
- **6-pass WebGL2 GPU pipeline:** `FS_AFFINITY` (exact multi-kernel disk convolution) $\to$ `FS_FLOW` (MRT Sobel gradients + steric clamp) $\to$ `FS_ADVECT` (7×7 exact gather reintegration) $\to$ `FS_ECO` (circulation + Allee + biosynthesis + food PDE) $\to$ `FS_RENDER` (bioluminescent food-wake & multi-channel visualization) + `FS_DOWN` (32×32 GPU downsample for live biomass/food sparklines).
- **5 interactive presets:** Grazing Ecology (`C2_top1`), Matched Sedentary Control (`C2_ctrl`), 16-Jellyfish Collision Arena, 16-Creature 3-Ch Membrane Swimmers (`C3_top1`), and Classical Orbium Crash Baseline.

---

## 4. Validated Capabilities & Organism Catalog

### Priority 1 — Motile, Multi-Part, Collision-Survivable Creatures (Solved)
- **`C2_top1` (Jellyfish Medusa, 2 channels):** `0.410 px/step` solo, `straightness = 1.00`, `dipole = 6.64 px`, **8/8 (100%) head-on collision survival** retaining `0.379 px/step` (92% speed), `n = 20` active swimmers after 1,000 crowded steps on 256×256 (`results/swimmer_C2_top1.json`).
- **`C3_top1` (Membrane Swimmer, 3 channels):** `0.263 px/step` solo, `dipole = 6.44 px`, **8/8 (100%) collision survival**, `n = 27` intact 3-organ organisms maintaining **`0.242 px/step` (92% solo speed)** after 1,000 crowded steps (`results/swimmer_C3_top1.json`).
- **`C3_top2` (3-Lobed Swimmer, 3 channels):** `0.248 px/step` solo, `dipole = 8.79 px`, 7/8 collision survival, `n = 12` at `0.218 px/step` after 1,000 crowded steps (`results/swimmer_C3_top2.json`).
- **Negative control (Classical Orbium + Non-Local Overcrowding Buffer):** Prevents classical Turing-labyrinth explosion in crowds, but direct head-on shear still kills 5/8 pairs (`3/8` survived), confirming Flow-Lenia advection is the superior collision substrate.

### Priority 2 — Sustained Multi-Generation Grazing Ecology & Emergent Fission (Solved over 10,000 Steps!)
- **What failed initially (`beta = 0.15`):** Jellyfish fissioned once and then stalled/died out because front-back food bias pushed `ch0` past `C2_top1`'s `~60%` motility cliff (`50% → 63% → 81%`).
- **What solved it (`exp3b_homeo_multigen.c`, Body-Scale Homeostasis `circR = 9 px`, `p = 1.2–1.5`, 10,000 steps):**

| Condition (256×256, 6 seeded, 10,000 steps) | `t=2000` | `t=6000` | `t=10,000` | Channel Balance (`t=10k`) | Background Dust | Mean Food |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`C2_MOT` Jellyfish (`p=1.5, e=0.076`)** | `n=32` (`22` fast @ `0.37`) | `n=34` (`19` fast @ `0.32`) | **`n=38` (`22` fast @ `0.41`)** | **`55% / 45%`** | **0.8%** | 0.59 |
| **`C2_MOT` Jellyfish (`p=1.5, e=0.096`)** | `n=36` (`22` fast @ `0.38`) | `n=40` (`21` fast @ `0.35`) | **`n=47` (`31` fast @ `0.38`)** | **`55% / 45%`** | **0.8%** | 0.52 |
| **`C2_SED` Matched Control (`p=1.5, e=0.076`)** | `n=6` (`0` fast, `spd=0.028`) | `n=6` (`0` fast, `spd=0.013`) | **`n=5` (`0` fast, `spd=0.012`)** | `50% / 50%` | 0.9% | 0.94 |
| **`C3_MOT` 3-Ch Membrane (`p=1.2, e=0.096`)** | `n=33` (`17` fast @ `0.32`) | `n=31` (`19` fast @ `0.35`) | **`n=32` (`17` fast @ `0.34`)** | **`40% / 27% / 33%`** | **0.8%** | 0.65 |

- Visual inspection at `t = 10,000` (`results/hcal_2_t10k.png`, `results/hcal_4_t10k.png`, `results/hcal_c3_2_t10k.png`) confirms crisp, full-speed 2-channel medusae and 3-channel membrane swimmers actively undergoing symmetric physical fission mid-flight while regulating the nutrient field at dynamic carrying capacity (`F = 0.52–0.65`). Meanwhile the matched sedentary control (`results/hcal_2_sed_t10k.png`) remains stuck at 5 immobile bodies without a single fission event over 10,000 steps.

---

## 5. Exact Diagnosis of the Current Bottleneck: Single Fission $\to$ Stall $\to$ Die-Out

Live observation in the browser showed that the `C2_top1` jellyfish **fission once, then stop swimming and die out**. We ran `experiments/diag_fission.c` to isolate whether this is an intrinsic limitation of the `C2_top1` genome or a bug in the metabolic coupling.

### 5.1 Finding 1 — `C2_top1` *Can* Fission Cleanly Into Full-Speed Daughters!
Scaling a warmed-up `C2_top1` swimmer's mass uniformly in pure Flow-Lenia (preserving exact 50/50 channel balance, no food gradient) and evolving 400 steps:

| Ideal Mass Multiplier | Resulting Creatures | Daughter Channel Ratios (`ch0/ch1`) | Daughter Speeds (`px/step`) | Dipoles (`px`) |
| :---: | :---: | :--- | :--- | :--- |
| **`1.0×`** | 1 swimmer | `49%/51%` | **`0.43`** | `6.5` |
| **`1.5×`** | **2 clean swimmers** | `48%/52%`, `50%/50%` | **`0.21`, `0.19`** | `7.0`, `7.2` |
| **`2.0×`** | 2 swimmers (+ 1 tiny shard) | `42%/58%`, `44%/56%` | **`0.35`, `0.33`** | `7.6`, `7.4` |
| **`2.5×`** | **3 full swimmers** | `49%/51%`, `53%/47%`, `46%/54%` | **`0.24`, `0.31`, `0.32`** | `6.9`, `6.4`, `6.9` |
| **`3.0×`** | 3 fast + **1 stalled** | Fast: `49%/51%`, `48%/52%` · **Stalled: `62%/38%`** | Fast: `0.24, 0.27` · **Stalled: `0.01`** | Fast: `6.7, 7.2` · **Stalled: `0.3`** |

**Key takeaway:** `C2_top1` has a **sharp motility cliff around `ch0 ≈ 60%`**:
- At `ch0 ∈ [40%, 56%]`, it swims fast (`0.25–0.41 px/step`) and **fissions cleanly into full-speed motile daughters**.
- Once `ch0` crosses **`~60%`**, the orange cap (`ch0`) wraps 360° symmetrically around the shrinking cyan engine (`ch1`), dipole collapses (`d → 0.3 px`), velocity drops to `0.01 px/step`, and the stalled ring sits in its own depletion hole until it starves.

### 5.2 Finding 2 — Autocatalytic Front-Back Food Bias Drives `ch0` Past the 60% Cliff
Tracing 6 `C2_top1` swimmers over 4,500 steps in the grazing ecology (`diag_fission.c`):

| Step `t` | `beta = 0.00`: `ch0/ch1` | `beta = 0.00`: Fast (`>0.15`) | `beta = 0.15`: `ch0/ch1` | `beta = 0.15`: Fast (`>0.15`) | `beta = 0.15`: Total Mass |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `50% / 50%` | 6 (seeded) | `50% / 50%` | 6 (seeded) | `993` |
| `500` | `70% / 30%` | 3 | **`63% / 37%`** | **9** (1st fission!) | **`2664`** |
| `1000` | `79% / 21%` | 1 | `69% / 31%` | 7 | `2420` |
| `1500` | `84% / 16%` | 0 | `71% / 29%` | 4 | `2009` |
| `3500` | `94% / 6%` | 0 | `76% / 24%` | **0** | `977` |
| `4500` | — | 0 | `81% / 19%` | **0** | `716` (dying out) |

**Root cause:** Because `ch0` (orange cap) rides at the **leading edge** of the swimmer, it systematically sees higher $\tilde{F}$ than the trailing cyan engine (`ch1`). Under autocatalytic growth `((1 - beta) * A_c + beta * M/C)` with `beta = 0.15`, `ch0` still synthesizes itself faster than `ch1` does. That front-back bias compounds across the first fission (`t = 500`), pushing `ch0` above the **`60%` cliff** (`63% → 69% → 81%`), turning every daughter into a stalled concentric orange ring that starves out.

---

## 6. How We Solved It — Body-Scale Stoichiometric Homeostasis (Verified in `exp3b`)

We tested both **local reciprocal hypercycle biosynthesis** (`stoich_hyper = 0.70`) and **body-scale stoichiometric homeostasis** (`homeo_power = 1.2–1.5`, `circR = 9 px`) over 10,000 steps (`experiments/exp3_multigen_fission.c` and `experiments/exp3b_homeo_multigen.c`):
- **Reciprocal hypercycle (`g = 0.70`):** Locked channel balance at `49%/51%` for 10,000 steps and kept fast swimmers (`v = 0.30–0.50`), but injecting opposite-channel matter inside each organ still produced stalled bullseye byproducts (`results/mgen_hyp70_t10k.png`).
- **Body-scale stoichiometric homeostasis (`p = 1.2–1.5, circR = 9 px`):** Solved the problem cleanly for **both** 2-channel jellyfish (`n = 38–47`, `22–31` full-speed swimmers at `0.38–0.41 px/step` at `t = 10,000`) and 3-channel membrane swimmers (`n = 32`, `17` fast swimmers at `0.34 px/step` at `t = 10,000`), with `0.8%` background dust and zero extra texture reads in the WebGL2 GPU shader.

Both 10,000-step multi-generation grazing ecologies are now live in `web/index.html` (Presets 1 & 2, with a live `Homeostasis (p)` slider).

---

## 7. Priority 3 — Multi-Species Coexistence & Emergent Trophic Predation (Solved!)

We extended the engine ([sim_core.h](src/sim_core.h), [sim_core.c](src/sim_core.c)) to support up to 6 matter channels (3 species sharing total steric pressure $M = \sum_c A_c$), 2 nutrient fields ($F_0, F_1$), per-species stoichiometric homeostasis, and local contact predation + cross-species chase/flee kernels (`h > 0` pursuit, `h < 0` evasion).

### Organism Catalog Used in Priority 3
- **Medusa (`C2_top1`):** Fast compact jellyfish cruiser (`0.41 px/step`), amber-coral cap + cyan core.
- **Manta (`C2_top2`):** Wide-winged encapsulated glider (`0.31 px/step`), magenta wings + solar-gold core + translucent outer membrane.
- **Comet (`C2_top4`):** Glowing gold-ringed magenta body pushed by a fanned tail plume (`0.21 px/step`, 8/8 collision survival).

### 10,000-Step Coexistence & Trophic Benchmark (`experiments/exp4_coexistence.c`, 256×256)

| Scenario | Species 0 (`t=10k`) | Species 1 (`t=10k`) | Shannon $H'$ | Outcome |
| :--- | :--- | :--- | :---: | :--- |
| **4A Control — 1 Shared Food (`Medusa vs Manta`)** | `n=35 (21 fast)`, `M=3855` | `n=2 (1 fast)`, `M=80` | `0.21` | **Competitive exclusion (Gause's Law):** Medusae crowd out Mantas |
| **4C Dual-Resource Niche (`Medusa + Manta`, 85/15 overlap)** | **`n=39 (14 fast)`, `M=3756`** | **`n=18 (13 fast)`, `M=2437`** | **`0.62–0.66`** | **Stable coexistence** across collisions & dual-colored wakes (`coex_4C_niche_med_manta.png`) |
| **4D Dual-Resource Niche (`Medusa + Comet`, 85/15 overlap)** | **`n=17 (8 fast)`, `M=1419`** | **`n=53 (20 fast)`, `M=6138`** | **`0.55–0.65`** | **Stable coexistence** of two distinct body plans (`coex_4D_niche_med_comet.png`) |
| **4E (Legacy) Non-Conservative Pred–Prey** | `n=21`, `M=1895` | `n=30`, `M=5461` | `0.68` | *Critiqued & replaced:* 9 px blur + decoupled gain/drain created an inverted 3:1 pyramid |
| **4c-1 Exact Conservative Contact Predation (`r≤2px, ε=0.70`)** | **`n=31 (21 fast @ 0.36)`, `M=4619`** | **`n=25 (12 fast @ 0.17)`, `M=3892`** | **`0.69`** | **Solved!** Exact $\sum\Delta M_{\text{pred}} = 0.7000\sum\Delta M_{\text{prey}}$ on 2 px touch, bottom-heavy pyramid (`Pred/Prey = 0.70–0.84`, `cpred2_1.png`) |
| **4c-2 Exact Conservative Contact Predation (`r≤2px, ε=0.70, eat=0.28`)** | **`n=36 (24 fast @ 0.24)`, `M=3244`** | **`n=28 (14 fast @ 0.16)`, `M=3883`** | **`0.69`** | Sustained 10k-step Lotka–Volterra coexistence (`eff = 0.7000`, `cpred2_2.png`) |
| **4F / 4b-1 Over-Strong Hunter (Control)** | `n=0` (`t=2500`) | `n=0` (`t=5000`) | `0.00` | Over-hunting collapses prey then starves hunters (proves obligate dependence) |
| **4H 3-Species Web (`Medusa + Comet + Manta Hunter`)** | `n=46 (27 fast)` | `n=62 (25 fast)` (`S2=0`) | `0.68` | *Caveat:* Early predator dip starved `S2` on 256×256; `S0+S1` thrived at `n=108` |

### High-Resolution Lotka–Volterra Statistical Proof (`experiments/exp4d_lv_stats.c`, 20,000 steps, `dt = 50` steps, 361 steady-state samples)

| Run (`t = 2,000..20,000`, CSV saved in `results/`) | Prey Mean ± SD (`CV`, `max/min`) | Pred Mean ± SD (`CV`, `max/min`) | Dominant DFT Period $T^*$ | Lagged CCF `Prey(t)→Pred(t+τ)` | CCW Circulation $\omega$ (`p`-value) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Control: Prey-Only (No Predators)** (`lv_ctrl_nopred.csv`) | `6970 ± 210` (`CV=0.030`, `1.20×`) | — | `1805` (flat noise) | — | — |
| **Conservative `4c-1`** (`r≤2px, ε=0.7000, eat=0.20`, `lv_4c1.csv`) | `3965 ± 680` (`CV=0.172`, `2.28×`) | `4023 ± 264` (`CV=0.066`, `1.38×`) | `2256` / `3610` | Peak **`r = +0.484` at `τ = +800`**, trough `-0.648` | **`+0.132`** (`p = 0.0249`) |
| **Conservative `4c-3`** (`r≤2px, ε=0.7000, eat=0.36`, `lv_4c3.csv`) | **`2075 ± 1012` (`CV=0.488`, `9.39×`)** | **`2593 ± 680` (`CV=0.262`, `3.67×`)** | **`3008` / `3008` (exact match, 6.0 cycles!)** | Peak **`r = +0.896` at `τ = +550`**, trough `-0.553` at `-700` | **`+0.206`** (`p = 0.0083`) |

- Both predator runs also exhibit the upstream trophic lag: `CCF(Food(t), Prey(t+τ))` peaks at **`r = +0.719` (`τ = +850`)** in `4c-1` and **`r = +0.550` (`τ = +1050`)** in `4c-3`, confirming the full 3-level phase cascade **Algae $\to$ Prey $\to$ Predator**.
- *Honest caveat:* Standing-stock `mean(Pred/Prey)` is `1.014` (`4c-1`) and `1.250` (`4c-3`) despite strict `ε = 0.7000 < 1` because predator basal turnover (`dec = 0.004–0.006`) is 4–6× slower than prey turnover (`dec = 0.024`), analogous to marine planktonic inverted standing-stock ratios under fast prey turnover.

### Upgraded Live Browser Explorer (`web/index.html`)
- **World Size:** Defaults to **`512 × 512`** (4× larger ocean, toggleable with `256 × 256`), using ultra-fast separable 1D Gaussian blur MRT passes so it runs smoothly on the M1 Pro GPU.
- **Pan & Zoom:** Mouse wheel / trackpad pinch zoom (`1×` to `10×`) anchored to cursor + click-drag toroidal panning + double-click reset.
- **Crisp Non-Pixelated Rendering:** 16-tap cubic B-spline interpolation (`sampleSmooth`) + analytic membrane rim-lighting + ACES filmic tone-mapping at full Retina HiDPI resolution.
- **Live Presets:** Predator–Prey Engulfment, Dual-Resource Coexistence (Medusa+Manta & Medusa+Comet), Competitive Exclusion Control, 3-Ch Membrane Swimmers, and Classical Orbium Crash.

---

## 8. Priority 4 — In-World Evolution by Natural Selection (Audited & Verified)

We built a continuous-field evolutionary engine ([evo_core.h](src/evo_core.h), [evo_core.c](src/evo_core.c)) carrying 3 advected heritable genes per pixel $\Theta = (g_{\text{drive}}, g_{\text{niche}}, g_{\text{neutral}}) \in [0, 1]^3$ — with **zero external fitness function**. All genes (including the concurrent neutral dummy gene $g_{\text{neutral}}$) undergo identical zero-mean, growth-gated organism-scale Gaussian mutations ($\sigma = 0.09, r = 9\text{ px}$) with **reflective $[0, 1]$ boundaries** (guaranteeing zero edge-accumulation bias under neutral drift).

### Key Mechanistic Discovery: Blending vs. WTA vs. Plantec (2023) Stochastic Mixing
Following peer-review critique of deterministic Winner-Take-All (`MIX_WTA`) majority bias and citation verification of Plantec et al. (2023) (*Flow-Lenia: Mass Conservation for the Study of Virtual Creatures in Continuous Cellular Automata*, which uses **unbiased mass-proportional stochastic sampling**, $p_i = m_i / \sum_j m_j$), we implemented and audited all three mixing rules in [exp5c_heredity_and_stochastic.c](experiments/exp5c_heredity_and_stochastic.c):

- **`MIX_AVERAGE` (blending):** Colliding creatures average genomes back toward `0.50`, collapsing population `sd = 0.03` (`0/5` speciation) and turning `17/28` colliding crowd bodies into blended intermediates.
- **`MIX_WTA` (deterministic majority):** Stops blending (`mid = 0`), but introduces deterministic majority bias where larger incoming packets repeatedly overwrite boundary pixels.
- **`MIX_STOCHASTIC` (Plantec et al. 2023 unbiased weighted reservoir sampling):** Stops blending **without** majority bias. In our passive-tag heredity audit (zero mutation):
  - **10–18% minority tag inside 1 solo swimmer (6 trials, 800 steps):** `MIX_STOCHASTIC` gave `init = 18.0% → end = 15.6%` (`survived = 1/6`, textbook Wright–Fisher neutral fixation probability $P(\text{fix}) \approx p_0 = 0.18$); `MIX_WTA` gave `init = 18.0% → end = 17.1%` (`2/6`); `MIX_AVERAGE` preserved `17.6%` (`6/6`) via uniform grey wash. Both discrete rules quickly lose tiny sub-body patches, confirming that mutations must be applied at body/daughter scale (`r = 9 px`).
  - **16-swimmer colliding crowd (2,000 steps, whole-body 0/1 tags):** `MIX_STOCHASTIC` kept `21/28 (75%)` pure bodies + `7/28` chimeras (`mid = 0`, `F_ST = 0.697`), matching `MIX_WTA` (`20/28` pure + `8/28` chimeras, `F_ST = 0.702`) without majority bias.

### Pre-Registered Experimental Results

#### Experiment 5A — In-World Directional Selection (`exp5a_adaptation.c`, 15,000 steps)
- **Rich-Food Reverse Selection (`init = 0.75`, 3 seeds):** `drive` (propulsion speed vs. metabolic cost $c\,g_0^2$) evolved strongly downward in **3/3 seeds** (`mean Δ = -0.220`, reaching `0.450` and `0.496`) while the concurrent neutral gene stayed flat (`mean Δ = -0.028`).
- **Depletable Grazing Upward Test (`init = 0.25`, 5 seeds) — Honest Null Result:** `0/5` passed the pre-registered `+0.15` upward shift (`mean Δ = -0.016`) because `drive_flow_min = 7.0` meant `g0 = 0.25` (`flow_scale = 11.75`) was already fast enough to forage at `n = 47` without paying higher motility cost. Testing upward motility evolution requires a genuinely sluggish ancestor (`flow_min ≤ 2.0`).

#### Experiment 5B & 5C — Disruptive Selection, Sympatric Branching & Organism Purity (`exp5b_speciation.c`, `exp5c_heredity_and_stochastic.c`, 18,000 steps)
Starting from 100% clonal pale generalist Medusa ancestors (`g1 = 0.50`, `g2_neutral = 0.50`) in a dual-resource ocean $(F_0, F_1)$ with specialist trade-off $d_0 = (1-g_1)^{1.7},\; d_1 = g_1^{1.7}$ (where a generalist suffers a 38% combined-efficiency penalty, $0.308 + 0.308 = 0.616$ vs. $1.00$):

| Condition (18,000 steps, 256×256) | Pixel `NICHE` Low / Mid / High (`sd`) | Pixel `NEUT` Low / Mid / High (`sd`) | Whole Bodies (`n`): Pure Amb / Pure Vio / Gen / **Chimera** | Organism `F_ST` (`neut F_ST`) |
| :--- | :---: | :---: | :---: | :---: |
| **`STOCH_SPEC` seed 1 (`MIX_STOCHASTIC`)** | **`49.0 / 0.0 / 50.6` (`0.44`)** | `23.5 / 15.0 / 30.2` (`0.28`) | `55`: `8` / `7` / `0` / **`40`** | `0.23` (`0.24`) |
| **`STOCH_SPEC` seed 2 (`MIX_STOCHASTIC`)** | **`47.3 / 0.0 / 52.6` (`0.46`)** | `52.3 / 41.7 / 1.1` (`0.23`) | `58`: `11` / `12` / `0` / **`35`** | `0.27` (`0.23`) |
| **`STOCH_SPEC` seed 3 (`MIX_STOCHASTIC`)** | **`46.1 / 0.0 / 50.4` (`0.43`)** | `16.0 / 47.4 / 16.8` (`0.21`) | `61`: `13` / `12` / `0` / **`34`** | `0.35` (`0.36`) |
| **`WTA_SPEC` seed 1 (`MIX_WTA`)** | **`50.7 / 0.0 / 47.6` (`0.45`)** | `45.9 / 37.7 / 0.0` (`0.21`) | `57`: `11` / `9` / `0` / **`36`** | `0.26` (`0.23`) |
| **`STOCH_CTRL1F` seed 1 (1-Food Null)** | `2.5 / 78.7 / 0.6` (`0.12`) | `4.4 / 30.0 / 0.0` (`0.18`) | `33`: `0` / `0` / **`29`** / `1` | `0.37` (`0.59`) |
| **`STOCH_CTRL1F` seed 2 (1-Food Null)** | `7.5 / 57.4 / 7.8` (`0.18`) | `2.4 / 68.0 / 6.2` (`0.16`) | `32`: `1` / `1` / **`24`** / `3` | `0.47` (`0.54`) |

- **What Is Proven (Disruptive Selection at Tissue/Lineage Level):** Under strictly unbiased Plantec `MIX_STOCHASTIC`, **3/3 dual-food runs** completely eliminated generalists (`0.0%` mid-valley pixels, `0` generalist bodies) and split into ~50/50 discrete Amber ($F_0$) and Violet ($F_1$) specialist tissue (`sd = 0.43–0.46`), cleanly beating both the concurrent neutral marker (`NEUT`, `sd = 0.21–0.28`) and single-food controls (`STOCH_CTRL1F`, `57–79%` generalist, `0/2` false positives; see [evo5c_stoch_spec1.png](results/evo5c_stoch_spec1.png) vs. [evo5c_stoch_ctrl.png](results/evo5c_stoch_ctrl.png)).
- **Critical Organism-Level Finding (Pure Specialists + Emergent Chimeric Symbionts):** Non-blending mixing stops *blending*, not physical *mass exchange* across collisions. Alongside **`15–25` (`27%–41%`) pure specialist bodies** (`pureAmb = 8–13`, `pureVio = 7–12`), **`34–40` (`56%–73%`) of bodies are two-genome chimeras** (`F_ST = 0.23–0.35`, matching neutral `F_ST = 0.23–0.36`). Visual inspection of [evo5c_stoch_spec1.png](results/evo5c_stoch_spec1.png) reveals why chimerism is actually *favored* here: pairing an Amber ($F_0$) cap with a Gold ($F_1$) core (or Violet cap with Cyan core) lets one body harvest **both** foods at 100% per-pixel specialist efficiency while body-scale homeostasis balances the two organs — **emergent two-genome symbiogenesis / division of labor** that bypasses the single-cell generalist penalty!
- **Honest Caveats:**
  1. Because physical collisions exchange mass between bodies (`neut F_ST ≈ 0.25–0.35` over 18k steps), this produces **coexisting pure specialists + chimeric symbionts**, not reproductively isolated pure-breeding species (which would require lower collision exchange or kin-recognition / assortative repulsion).
  2. Speciation acted on a 1D metabolic/diet gene while body-plan kernels remained fixed (Medusa); evolving morphological kernels simultaneously is an open next step.
  3. In `5A`, upward motility evolution from a genuinely sluggish ancestor (`flow_min ≤ 2.0`) still needs verification under `MIX_STOCHASTIC`.

### Live in the Browser (`web/index.html` Preset 1 & Preset 2)
- **Preset 1: Live Evolution — Speciation (1 Ancestor)** runs exact GPU **Plantec et al. (2023) unbiased stochastic weighted-reservoir genome transport** (`FS_ADVECT` with per-pixel integer hash PRNG) + growth-gated reflective mutation on `512 × 512`, starting from 100% clonal pale rose/mint generalist ancestors (`g = 0.50`) and coloring every organism continuously from Amber/Cyan (`g → 0`) to Violet/Gold (`g → 1`) while plotting the real-time emergence of both specialist lineages on the live sparkline.
- **Preset 2: Silky Classical-Look Flow-Lenia (`R = 20, dt = 0.12, s_reint = 1.15`)** + **`Lenia Liquid` HDR Bioluminescent Shader:** Eliminates Flow-Lenia's 2-px steric checkerboard ripple at the physics level (`smooth_B.png`) while combining display-only temporal anti-jitter EMA, 7×7 sub-pixel Gaussian metaball contours, and `1 - exp(-1.15 * A)` translucent bioluminescent ramps (zero effect on simulation physics).

---

## 9. Priority 4 Extended — Motility, Pure Physical Morphology, and Predator–Prey Coevolution (All Unbiased `MIX_STOCHASTIC`, 18,000 Steps)

#### Experiment 6A — Bidirectional Pure-Motility Evolution (`exp6a_motility_evo.c`, proportional `rep_scale` so body size stays constant)
- **`RICH_DOWN` (`init = 0.88`, 3 seeds):** Massive downward selection in **3/3 seeds** — `DRIVE` plummeted from `0.88 → 0.129, 0.120, 0.130` (`Δ = -0.754`) vs. matched concurrent neutral `0.734, 0.715, 0.693` (`-0.59` below neutral!). Fast swimmers abandoned motility and evolved into a wall-to-wall reef of sessile circular polyps (`M ≈ 61,000`, [evo6a_rich_down.png](results/evo6a_rich_down.png)).
- **`SPARSE_UP` (`init = 0.12`, 3 seeds):** `2/3` seeds beat neutral strongly (`0.379 vs 0.218`, `0.311 vs 0.137`) while `s=2` stayed slow (`0.159 vs 0.286`), giving a modest mean upward push (`0.283 vs 0.214`) as faster swimmers carved fresh feeding tracks ([evo6a_sparse_up.png](results/evo6a_sparse_up.png)).

#### Experiment 6B — Pure Physical Morphological Evolution (`exp6b_morpho_evo.c`, ZERO Metabolic Bonus!)
Gene `g0 ∈ [0, 1]` modifies **ONLY physical Flow-Lenia kernel weights $(h_1, h_2)$ and steric body-plan parameters $(\theta_A, r_{\text{rep}})$** (`0.0` = compact fast dart `rad ≈ 7.0, spd ≈ 0.49` ↔ `1.0` = wide inflated slow glider `rad ≈ 9.3, spd ≈ 0.14`), with **zero metabolic cost or food bonus attached to `g0`**:
- **`SPARSE_GLIDER` (`init = 0.82`, 3 seeds):** Pure physics sculpted wide gliders into compact streamlined torpedoes in **3/3 seeds** (`MORPH = 0.569, 0.454, 0.289`, mean `Δ = -0.383` vs. neutral `0.805, 0.716, 0.649`, mean `Δ = -0.097`; radius shrank **`8.5 → 5.6 px`**, [evo6b_sparse_morph.png](results/evo6b_sparse_morph.png)).
- **`RICH_DART` (`init = 0.18`, 3 seeds):** Pure physics sculpted compact darts in the **opposite direction** into huge lattice-cored radiolarian disks in **3/3 seeds** (`MORPH = 0.367, 0.530, 0.617`, mean `Δ = +0.325` vs. neutral `0.322, 0.299, 0.259`, mean `Δ = +0.113`; radius inflated **`7.1 → 10.2 px`**, [evo6b_rich_morph.png](results/evo6b_rich_morph.png)).
- **6/6 seeds beat matched concurrent neutral markers in opposite ecological directions from pure hydrodynamics & steric body-plan physics alone.**

#### Experiment 6C — Predator–Prey Coevolution (`exp6c_predprey_coevo.c`, Exact Mass-Conserving Contact Eating `r ≤ 2 px, ε = 0.7000`)
Both Prey (Medusa: evasion `flee_h` + burst speed vs. `0.006 g^2` alertness cost) and Predator (Manta: pursuit `chase_h` + chase speed vs. `0.0035 g^2` hunting cost) started at `init = 0.25` (with matched concurrent neutral markers at `0.25`) under exact conservative contact eating (`audited eff = 0.7000` in 3/3 runs):
- **Prey Evasion Defense (`COEVO_PRED` vs. `NO_PRED_CTL`, 3 seeds each):** **3/3 non-overlapping separation!** With predators present, prey maintained significantly higher evasion **`0.395, 0.459, 0.462` (mean `0.439`)** than identical cost-paying prey without predators **`0.301, 0.289, 0.334` (mean `0.308`, diff `+0.131`, `+42%`)** while concurrent neutral markers were virtually identical (`0.584` vs `0.557`; see [evo6c_coevo_s1.png](results/evo6c_coevo_s1.png) vs. [evo6c_nopred_s1.png](results/evo6c_nopred_s1.png)).
- **Predator Pursuit (`CHASE`, Honest Equilibrium Result):** Evolved up from `0.25` to **`0.440, 0.570, 0.322` (mean `0.444`)**, slightly below the zero-cost concurrent neutral marker (`0.527`, diff `-0.083`) because the quadratic hunting cost (`0.0035 g^2`) more than doubles basal predator mortality (`0.0030 → 0.0065`) in a prey-rich ocean (`n = 34–43`), creating an intermediate hunting ESS around `~0.44`.

#### Experiment 7 — Physical Allorecognition ("Immune Membrane") & Price-Equation Test (`exp7_individuality_price.c`, Unbiased `MIX_STOCHASTIC`)
To address the **transition to individuality / matter-level vs. body-level selection** critique (Price equation), we added a 2D polymorphic surface-identity (MHC) field $\mathbf{k}(\mathbf{x}) = (k_0, k_1) \in [0,1]^2$ with an **exact 4-FFT long-range non-self repulsion gradient**:

$$
\mathbf{F}_{\text{allo}} = -c_{\text{allo}}\nabla_{\mathbf{x}}\left[K_c * \left(M \lVert \mathbf{k}_y - \mathbf{k}_x \rVert^2\right)\right]
$$

Implemented in [evo_core.c](src/evo_core.c), clonal self-tissue cancels algebraically to exact zero (`0.000000`), while non-self membranes deflect smoothly at $\sigma = 9\text{ px}$ range *before* colliding:
- **Part 1 — Passive Independent Neutral-Tag $F_{\text{ST}}$ (16-swimmer crowd, 2,000 steps, 0 mut):**
  - `allo_rep = 0.0`: `11` pure0 / `10` pure1 / `7` chimeras, `intra_sd = 0.114`, passive neutral **`F_ST = 0.697`**
  - `allo_rep = 80.0`: `10` pure0 / `18` pure1 / **`0` chimeras**, `intra_sd = 0.007`, passive neutral **`F_ST = 0.992`**
  - `allo_rep = 160.0`: `9` pure0 / `16` pure1 / **`0` chimeras**, `intra_sd = 0.000`, passive neutral **`F_ST = 1.000`** *(100% pure organism-level individuality from pure PDE physics!)*
- **Part 2 — Sympatric Speciation with Allorecognition (`allo_rep = 140`, 18,000 steps, 3 seeds):**
  - `F_ST` nearly doubled (`0.23–0.35 → 0.40–0.43`; `neut F_ST: 0.24 → 0.40–0.51`) and pure specialist bodies grew to **`27–32` per run** (`pureAmb = 10–15, pureVio = 17–19`), while two-organ chimeras (`38–44`) *still* formed inside clonal same-MHC lineages whenever a single-organ mutation gave Amber-cap + Gold-core division of labor ([evo7_allo_spec1.png](results/evo7_allo_spec1.png)).
- **Part 3 — Honest Price-Equation Test on `6A SPARSE_UP` (`allo_rep = 140`, 18,000 steps, 3 seeds):**
  - Achieved **92–94% pure organism-level heritability over 18,000 steps (`F_ST = 0.92, 0.93, 0.94`; `neut F_ST = 0.82–0.94`)** — visually 100% pure solid-colored swimmers ([evo7_allo_mot1.png](results/evo7_allo_mot1.png)).
  - **Honest Result:** Even at `F_ST = 0.93`, `DRIVE` (`0.288, 0.202, 0.259`) stayed indistinguishable from matched neutral (`0.281, 0.253, 0.259`, mean diff `-0.015`). This cleanly disproves low $F_{\text{ST}}$ as the bottleneck for `6A SPARSE_UP`: at `init = 0.12` (`~0.12 px/step`), `37–51` swimmers already outrun local food depletion comfortably, so the selection gradient above `0.12 px/step` is genuinely ecological/flat rather than masked by chimerism.

#### Experiment 8A & 8B — Open-Ended Multi-Gene Morphological Radiation (`exp8a_morph_pred_radiation.c`, `exp8b_c3_radiation.c`, ZERO Metabolic Bonus!)
- **8A (Free 6-Gene `C = 2` Morphology: `h00, h01, h10, h11, theta_A, rep_scale`, Two-Biome Desert/Reef × Conservative Predation, 18,000 steps):**
  - **Biome divergence (3/3):** Sparse Desert evolved compact darting swimmers (`rad = 5.6 px, cmp = 3.07`); Rich Reef evolved multi-lobed siphonophore colonies (`rad = 7.3 px, cmp = 4.53`; [exp8a_nopred_s1.png](results/exp8a_nopred_s1.png)).
  - **Predation sculpting (3/3 non-overlapping, `eff = 0.7000`):** Adding conservative Manta predators ([exp8a_pred_s1.png](results/exp8a_pred_s1.png)) pruned slow Reef colonies back into smaller, higher-repulsion escape morphs (`rad: 7.3 → 6.3 px`, `rep: 10.9 → 12.5`), raised 6D morphological novelty (`0.54 → 0.61`), and nearly **doubled organism heritability (`F_ST: 0.39 → 0.72`)**.
  - **5/5 Solo-Viable Novel Body Plans** ([exp8a_gallery_silky.png](results/exp8a_gallery_silky.png)): Double-capped barbell, spontaneous reversed-polarity swimmer (`h10 = 1.33 >> h01 = 0.70`), twin-winged glider, hollow-ring horseshoe, and high-repulsion dart.
- **8B (Free 11-Gene `C = 3` Morphology: ALL 9 kernel weights `h[0..8]` + `theta_A` + `rep_scale`, Two-Biome Desert/Reef, 18,000 steps):**
  - **3/3 seeds** evolved high 11D novelty (`nov = 0.87–0.95`), retained all 3 living tissues (`H = 0.70–0.88`), and **2–3× increased shape complexity** in the Rich Reef (`cmp = 3.64–5.51, rad = 7.5–10.4 px`) vs. Sparse Desert (`cmp = 1.92–2.02, rad = 5.6–6.0 px`; [exp8b_c3_ocean_s1.png](results/exp8b_c3_ocean_s1.png)).
  - **7/7 Solo-Viable Novel 3-Organ Body Plans** ([exp8b_c3_gallery_silky.png](results/exp8b_c3_gallery_silky.png), saved in [exp8b_evolved_genomes.json](results/exp8b_evolved_genomes.json)): including sign-flipped tissue couplings, 3-stage tandem rockets, triple-sphere satellite systems, and hollow emerald-looped swimmers!
- **Live on GPU (`web/index.html` Preset 2):** **Live Evolution — Free Morphology (2 Biomes)** runs 4 independent physical body-plan genes (`h01, h10, theta_A, rep_scale`) live across Sparse Desert (left) and Rich Reef (right) at silky `R = 20, dt = 0.12, s = 1.15` smoothness with zero metabolic bonus!

#### Experiment 12 — Open Multi-Biome World (`512 × 512`), Symmetric Shell Armor ($s_i \cdot s_j$), & Autotoxic Waste ($W$) ([EXP12_REPORT.md](EXP12_REPORT.md))
- **Full writeup & equations:** See [EXP12_REPORT.md](EXP12_REPORT.md) and [`experiments/exp12_open_world.c`](experiments/exp12_open_world.c).
- **Symmetric shell sensitivity ($s_i \cdot s_j$):** Building the tag-free super-Gaussian halo from $s$-weighted mass ($P = K_{\text{plat}} * (s \cdot M)$, $\mathbf{F}_{\text{plat}} = -c_{\text{halo}} s \nabla P$) eliminated the asymmetric downward free-ride (`0.706 → 0.692` asymmetric vs. `0.706 → 0.724` symmetric in Pilot 2A).
- **Autotoxic waste field ($W$):** Exact FFT-diffused waste ($\tau = 400$ steps, $\ell_W = 6.5\text{ px}$, $\mu_W = 0.0115$) completely prevented rich-food Turing-labyrinth jamming (`11` clumps → `75–98` crisp individuals at `256²`) and cut compact-Dart Allee advantage in rich food by more than half (`s = -2.65 → -1.15/1e4`).
- **Flagship `512 × 512` Open World (`36,000` steps, 11 genes from 1 clonal blind herbivore across 4 biomes) vs. Zero-Predation Control (`256²`):**
  - **Herbivores evolved stronger repulsive membranes (`s_H > s_C` in `139 / 147` frames = `94.6%` once `f_C ≥ 5%`, `mean Δs = +0.043`, `median +0.051`):** Herbivores escalated `s` from `0.65 → 0.76` (control stayed flat at `0.65`), while carnivores stayed consistently lower (`0.58–0.70`).
  - **Clean bimodal trophic speciation (`0.0%` intermediates from `t = 24k–36k`):** `H = 53–65%`, `C = 35–47%`, `p = 0.376` vs. neutral `0.145` (zero-predation control `p = 0.027`), exact audited `eff = 0.70000`.
  - **Opposite-sign predation-driven morphology shift:** Under predation, `rep_scale` rose `9.94 → 12.47` (`+25.5%`) and `θ_A` rose `1.835 → 2.097` (sleek fast darts); without predation, `rep_scale` fell `9.94 → 8.42` (`−15.3%`) and `θ_A` drifted down `1.835 → 1.799` (giant billowing rings & ribbons partitioning `F_0`/`F_1`, `sd = 0.42`).
  - **Interactive Replay Studio:** Inspect saved `.alife` recordings with 6 live WebGL2 shader lenses (Ecology, Lenia Jet, Shell Armor `s`, Morph `θ_A`, Waste `W`, Sensory Taxis), speed control (`0.25×`–`16×`), and synced telemetry charts in [`web/replay.html`](web/replay.html).
