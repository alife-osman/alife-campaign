# Experiment 12: Open-World Multi-Biome Evolution, Symmetric Shell Armor, and Autotoxic Waste in Flow-Lenia

**Code:** [`experiments/exp12_open_world.c`](experiments/exp12_open_world.c) · **Interactive Replay Studio:** [Online Highlight Reel](https://alife-osman.github.io/alife-campaign/web/replay.html) (`web/replay.html`) · **Telemetry:** [`results/open_world_512.json`](results/open_world_512.json) & [`results/open_world_256_nopred_ctrl.json`](results/open_world_256_nopred_ctrl.json)

---

## 1. Motivation & Core Questions

Earlier experiments in this campaign showed that Flow-Lenia creatures with mass-conserving advection and unbiased stochastic genome inheritance (Plantec et al., 2023) can independently evolve dual-resource specialization, physical morphology shifts, and de novo contact predation. However, three open physics problems remained when combining all evolutionary axes into one open-ended world:

1. **Asymmetric shell free-riding:** A tag-free super-Gaussian membrane repulsion halo ($K_{\text{plat}}(r) = \exp(-(r/r_0)^4)$) prevents destructive body fusion and preserves individuality without introducing tag-rarity bias. However, if an evolvable shell sensitivity $s(x) \in [0, 1]$ scales only the *received* push ($-\,c\,s(x)\nabla(K_{\text{plat}} * M)$), both predators and prey are selected to drop $s$: a low-$s$ body still pushes others away while paying less drag and repulsion itself.
2. **Rich-food labyrinth jamming and density-driven stagnation:** Under rich nutrient regeneration, dense populations jam into stationary clumps or Turing-like labyrinths, and cooperative Allee thresholds favor hyper-compact bodies over wide motile gliders.
3. **Simultaneous open-ended radiation from a single ancestor:** Can a single clonal blind herbivore simultaneously radiate across resource niches ($F_0$ vs. $F_1$), trophic levels (herbivores vs. obligate carnivores), membrane defense ($s$), sensory taxis, and physical body-plan morphology—without extinction, labyrinth collapse, or hardcoded species?

Experiment 12 addresses all three via **symmetric shell sensitivity ($s_i \cdot s_j$)**, a **mechanistic autotoxic waste field ($W$)**, and a **4-biome $512 \times 512$ open world** with **11 freely evolving genes** audited against concurrent matched neutral controls and a zero-predation control run.

---

## 2. Physics & Governing Equations

All organisms inhabit the same 2-channel Flow-Lenia field ($A_0, A_1$; ancestor `C2_top1` Medusa; $R = 13\text{ px}$, $\Delta t = 0.25$, reintegration half-width $s_{\text{reint}} = 0.55$, max displacement $1.6\text{ px/step}$). There are **no hardcoded species** and **no metabolic discounts** for carnivores or morph variants.

### 2.1 Symmetric Evolvable Shell Cushion ($s_i \cdot s_j$)

Instead of repelling from unweighted mass $M = A_0 + A_1$, the repulsive halo potential is built from **$s$-weighted mass**:

$$
P(x) = \bigl(K_{\text{plat}} * (s \cdot M)\bigr)(x), \qquad K_{\text{plat}}(r) \propto \exp\!\left(-(r / r_{\text{halo}})^4\right)
$$

$$
\mathbf{F}_{\text{plat}}(x) = -\,c_{\text{halo}}\,s(x)\,\nabla P(x)
$$

Because $s$ enters both the source ($s \cdot M$) and the receiver ($s(x)$), the effective pairwise repulsion between two tissues scales strictly symmetrically as $s_i \cdot s_j$. A low-$s$ organism can penetrate a high-$s$ organism's halo (and avoids the speed drag of the halo), **but it forfeits its own repulsive shield against others**.

### 2.2 Autotoxic Waste Field ($W$)

Every unit of biomass synthesis ($\text{synth} = \text{grazing growth} + \text{predatory intake}/\Delta t$) emits local metabolic waste $W(x, t)$ that diffuses and decays:

$$
\frac{\partial W}{\partial t} = \varepsilon_W\,\text{synth} - \lambda_W(x, y)\,W + D_W\,\nabla^2 W
$$

All matter pays an additional linear waste-toxicity decay rate $\mu_W W$:

$$
\text{total decay}(x) = \mu_{\text{basal}} + \mu_W\,W(x)
$$

Reaction ($\varepsilon_W \text{synth}$ and exact exponential biome decay $e^{-\Delta t \lambda_W(x,y)}$) is operator-split with **exact Fourier-space diffusion** ($\widehat{W}(k) \leftarrow \widehat{W}(k)\exp(-\Delta t D_W |k|^2)$), which is unconditionally stable and positivity-preserving for any $D_W$.

- **Calibrated parameters (`sim_core.c` units, $\Delta t = 0.25$):** $\varepsilon_W = 1.0$, $\lambda_W = 0.010$ (lifetime $\tau = (\Delta t\,\lambda_W)^{-1} = 400$ steps), $D_W = 0.42\text{ px}^2/\text{time}$ (diffusion length $\ell_W = \sqrt{D_W / \lambda_W} = 6.5\text{ px}$), $\mu_W = 0.0115$.
- **Physical consequence:** Stationary clumps stew in their own local waste halo, whereas motile swimmers leave behind a narrow comet-like waste wake and continually enter cleaner water.

### 2.3 Canonical Homeostasis, Dual-Plankton Niche, and Mass-Conserving Contact Predation

- **Exact `sim_core.c` homeostasis:** Local channel mass is balanced via circulation-blurred $\bar{A}_c = K_c * A_c$ ($r_c = 9\text{ px}$, $\bar{M} = \bar{A}_0 + \bar{A}_1$):

$$
h_c = \left[\operatorname{clip}\!\left(\frac{0.5\,\bar{M}}{\bar{A}_c + 0.05\,\bar{M}},\; 0.1,\; 2.5\right)\right]^{1.5}
$$

- **Convex dual-plankton niche ($n \in [0, 1]$):** Efficiency and uptake on $F_0, F_1$ scale as $e_0 = (1 - n)^{1.55}$ and $e_1 = n^{1.55}$. All founders start at $n = 0.50$ (generalists).
- **Exact contact predation ($p \in [0, 1]$, init $0.00$):**
  - Grazing efficiency scales convexly as $(1 - p)^{\alpha_g}$ ($\alpha_g = 2.30$ in flagship), so obligate carnivores ($p > 0.55$) cannot sustain basal decay ($\mu_{\text{basal}} = 0.0075$) on plankton alone.
  - Contact digestion occurs strictly within $r \le 2\text{ px}$ (12-neighbor disk) whenever $\Delta p = p_x - p_y > \Delta p_{\min}$ ($0.03$), gated by a cooperative Allee factor and a symmetric Holling Type II gut cap $\text{cap}_x = S_{\text{pred}}\,\max(p_x, 0.05)^{1.5}\,\Delta t\,M_x$.
  - Every transferred packet is audited strictly: $\sum \text{gain} / \sum \text{loss} = \varepsilon = 0.700000$ exact.

### 2.4 11-Gene Heritable Genome & 4-Biome Periodic Ocean

Genes are advected with unbiased Plantec `MIX_STOCHASTIC` reservoir sampling (one random draw per mass packet preserves linkage across all 11 genes) and mutated via whole-body Gaussian patches ($r_{\text{mut}} = 12\text{ px}$, $\sigma = 0.09$, reflective $[0, 1]$, equal per-gene mutation rate for active genes and neutral controls):

| Index | Gene | Physical Mapping | Ancestor Init |
| :---: | :--- | :--- | :---: |
| `G[0..3]` | `h01, h10, theta, rep` | $h_{01} \in [0.85, 1.50]$, $h_{10} \in [0.75, 1.35]$, $\theta_A \in [1.15, 2.45]$, $\text{rep} \in [6.5, 16.5]$ | Medusa (`0.65, 0.38, 0.53, 0.34`) |
| `G[4]` | `g_niche` | Plankton specialization $F_0 \leftrightarrow F_1$ | `0.50` (generalist) |
| `G[5]` | `g_pred` | Carnivory $p \in [0, 1]$ | `0.00` (100% herbivore) |
| `G[6]` | `g_shell` | Symmetric shell sensitivity $s \in [0, 1]$ | `0.65` |
| `G[7..8]` | `g_seekH, g_seekC` | Hollow outer-ring ($r_0 = 18\text{ px}$) taxis $s_H, s_C \in [-1, +1]$ | `0.50` (blind) |
| `G[9..10]` | `g_neut0, g_neutM` | Matched boundary (`0.00`) & interior (`0.50`) neutral controls | `0.00`, `0.50` |

Four smooth periodic biomes tile the $N \times N$ torus ($q_X = \tfrac{1}{2}(1 + \tanh(3\sin(2\pi x/N)))$, $q_Y$ analogous):
- **Top-Left (`TL` — $F_0$ Sparse Desert):** $0.35\,r_F$ on $F_0$, zero $F_1$, fast waste flush ($1.60\,\lambda_W$).
- **Top-Right (`TR` — $F_0$ Rich Stagnant Reef):** $1.75\,r_F$ on $F_0$, zero $F_1$, slow waste flush ($0.65\,\lambda_W$).
- **Bottom-Left (`BL` — $F_1$ Deep Bloom):** zero $F_0$, $1.75\,r_F$ on $F_1$, moderate flush ($0.85\,\lambda_W$).
- **Bottom-Right (`BR` — Dual Twilight):** $0.95\,r_F$ on both $F_0$ and $F_1$, baseline flush ($1.00\,\lambda_W$).

---

## 3. Pilot Calibration Results (`256 × 256`)

### 3.1 Pilot 1 — Autotoxic Waste Calibration ($\tau = 500\text{ steps}, \ell_W = 10\text{ px}$)

Testing rich food (`1A`: Motile Medusa, 4k steps) and a 50/50 Dart ($u=0.35$) vs. Glider ($u=0.65$) common-garden (`1B`, 6k steps):

| $\mu_W$ | Motile $N$ | Motile Mass $M$ | Rich-Food State | Dart vs. Glider $s / 10^4$ | $W(\text{Dart})$ vs. $W(\text{Glid})$ |
| :---: | :---: | :---: | :--- | :---: | :---: |
| `0.000` | `11` | `39,810` | Severe Turing-clump jamming | `-2.65` | `0.620` vs. `0.634` |
| `0.008` | `75` | `20,517` | Crisp individuals, no jamming | `-1.65` | `0.470` vs. `0.476` |
| `0.016` | `98` | `13,722` | Crisp individuals, no jamming | `-1.15` | **`0.401` vs. `0.347`** |
| `0.028` | `88` | `8,741` | Sparse individuals | `-2.17` | `0.275` vs. `0.306` |

**Takeaway:** Moderate autotoxic waste ($\mu_W \approx 0.010\text{–}0.016$) eliminates rich-food labyrinth jamming (increasing individual body count $7\text{–}9\times$) and cuts the compact-Dart Allee advantage in rich food by more than half. Tightening $\ell_W$ from $10\text{ px}$ to $6.5\text{ px}$ ($\lambda_W = 0.010, D_W = 0.42$) keeps waste localized in trails rather than forming a flat tank-wide bath.

### 3.2 Pilot 2 — Asymmetric vs. Symmetric Shell Sensitivity ($256^2$, 12k steps)

- **Pilot 2A (low predation, $\lambda_{\text{eat}} = 0.65\text{–}0.75$, init $s = 0.70$):**
  - **Asymmetric $s$** (receiver-only): drifted downward (`0.706 → 0.700 → 0.692`) even with virtually no predators—reproducing the free-riding effect.
  - **Symmetric $s_i \cdot s_j$** ($c_{\text{halo}} = 120$): eliminated free-riding and climbed upward (**`0.706 → 0.713 → 0.724`** vs. neutral `0.467`), maintaining `103` separate bodies.
- **Pilot 2B (active predation, $\lambda_{\text{eat}} = 1.8\text{–}2.6$, $c_{\text{halo}} = 55\text{–}95$, init $s = 0.65$):**
  - Predation evolved in **3/3 runs** ($p = 0.302\text{–}0.425$ vs. neutral $n_0 = 0.039\text{–}0.061$, exact $\varepsilon = 0.7000$).
  - At $c_{\text{halo}} = 95, \lambda_{\text{eat}} = 2.60$ ($N = 72, M = 6,613$), herbivores evolved **higher symmetric shell armor** ($s_H = 0.743$ vs. population mean $0.683$).

---

## 4. Flagship `512 × 512` Open-World Run vs. Zero-Predation Control (`36,000` Steps)

Flagship parameters: $N = 512$, `seed = 12512`, $r_F = 0.0188$, $\mu_W = 0.0115$, $\lambda_W = 0.010$, $D_W = 0.42$, $\lambda_{\text{eat}} = 3.15$, $c_{\text{halo}} = 72$, symmetric $s_i \cdot s_j$, $\alpha_g = 2.30$, $\alpha_n = 1.55$, `mut_prob = 0.65`. Matched zero-predation control: identical parameters on $N = 256$ (`seed = 12256`) with $\lambda_{\text{eat}} = 0.0$.

### 4.1 Evolutionary Trajectory (`512 × 512` Open World)

| Step $t$ | $N$ | Mass $M$ | $H / \text{Mid} / C$ | $p$ (`neut0`) | Niche `TR` / `BL` (`sd`) | Shell $s_H$ vs. $s_C$ | `rep` (`θ_A` gene) | Taxis $s_H(C)$ / $s_C(C)$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `38` | `5,948` | `100 / 0 / 0%` | `0.000` (`0.000`) | `0.50 / 0.50` (`0.00`) | `0.65` / `—` | `0.34` (`0.53`) | `0.00 / 0.00` |
| `6,000` | `313` | `41,928` | `97 / 3 / 0%` | `0.074` (`0.054`) | `0.42 / 0.54` (`0.11`) | `0.65` / `—` | `0.34` (`0.54`) | `0.00 / 0.00` |
| `12,000` | `199` | `17,827` | `63 / 37 / 0.3%` | `0.151` (`0.083`) | `0.25 / 0.42` (`0.17`) | **`0.67` vs. `0.58`** | `0.42` (`0.59`) | `+0.10 / -0.13` |
| `18,000` | `271` | `23,110` | `56 / 18 / 26%` | `0.259` (`0.096`) | `0.23 / 0.54` (`0.27`) | **`0.66` vs. `0.63`** | `0.50` (`0.61`) | `+0.14 / -0.12` |
| `24,000` | `214` | `14,739` | **`53 / 0 / 47%`** | `0.348` (`0.100`) | **`0.21 / 0.70` (`0.35`)** | **`0.66` vs. `0.64`** | `0.50` (`0.56`) | **`+0.20 / -0.08`** |
| `30,000` | `167` | `12,895` | **`65 / 0 / 35%`** | `0.317` (`0.118`) | `0.17 / 0.15` (`0.24`) | **`0.71` vs. `0.63`** | `0.57` (`0.68`) | `+0.07 / +0.02` |
| `36,000` | `171` | `10,734` | **`62 / 0 / 38%`** | **`0.376` (`0.145`)** | `0.11 / 0.14` (`0.16`) | **`0.76` vs. `0.70`** | **`0.60` (`0.73`)** | `-0.03 / +0.02` |

*(Audited predatory efficiency across all 36,000 steps: `0.70000` exact. Zero-predation control at `t = 36,000`: $N = 62, M = 19,928$, `H = 100%, C = 0%`, $p = 0.027$ vs. `neut0` $= 0.105$, niche `TR = 0.13 / BL = 0.70 (sd = 0.42)`, $s_H = 0.65$, `rep = 0.19`, `θ_A` gene `= 0.50`.)*

### 4.2 Four Major Findings

1. **Herbivores Evolved Stronger Symmetric Membranes ($s_H > s_C$):**
   - In the zero-predation control ($\lambda_{\text{eat}} = 0$), symmetric shell sensitivity stayed completely flat at $s_H = 0.65$ over 36,000 steps (no free-riding, no drift).
   - Once obligate carnivores emerged ($f_C \ge 5\%$, 147 consecutive recorded frames from $t = 14,100$ to $36,000$), **herbivore shell armor exceeded carnivore shell sensitivity in `139 / 147` frames (`94.6%`)**, with $\text{mean}(s_H - s_C) = +0.0433$, $\text{median} = +0.0514$, and $\max = +0.0843$.
   - Over the full run, herbivores escalated their repulsive membrane from $0.65 \to \mathbf{0.76}$ (and to `0.79` in `256²` Pilot 3C `OpenP2`), directly hardening their halo against contact predation ($r \le 2\text{ px}$).

2. **Clean Bimodal Trophic Speciation (0% Omnivores):**
   - Starting from 100% blind herbivores ($p = 0.0$), the population passed through a transient omnivore bridge (`Mid = 37%` at $t = 12\text{k}$) and then snapped cleanly into **pure bimodal coexistence with `0.0%` intermediates** from $t = 24\text{k}$ through $36\text{k}$ (`H = 53–65%`, `Mid = 0%`, `C = 35–47%`, $p = 0.376$ vs. boundary neutral `0.145` and zero-predation control `0.027`).

3. **Opposite-Sign Morphological Evolution Driven by Predation:**
   Comparing the flagship run ($\lambda_{\text{eat}} = 3.15$) against the identical zero-predation control ($\lambda_{\text{eat}} = 0.0$) over 36,000 steps reveals **opposite-direction physical body-plan evolution** (zero metabolic bonus on all 4 morph genes):
   - **Steric stiffness (`rep_scale`, init `9.94`):** rose to **`12.47` (`+25.5%`)** under predation vs. fell to **`8.42` (`−15.3%`)** without predation.
   - **Crowding threshold (`θ_A`, init `1.835`):** rose to **`2.097` (`+14.3%`)** under predation (compact, dense, fast-turning darts) vs. drifted down to **`1.799` (`−2.0%`)** without predation (large billowing rings and ribbons).
   - **Cross-channel weight (`h10`, init `0.980`):** rose to **`1.033`** under predation vs. fell to **`0.935`** without predation.

4. **Simultaneous 3-Guild Radiation Followed by Endogenous Turnover:**
   - By $t = 24,000$, all three ecological guilds coexisted across the $512 \times 512$ torus: Emerald $F_0$ herbivores (`TR = 0.21`), Violet $F_1$ herbivores (`BL = 0.70`, `sd = 0.35`), and Crimson obligate carnivores (`46.8%`, evolving herbivore pursuit `seekH(C) = +0.20`).
   - Between $t = 24\text{k}$ and $30\text{k}$, an endogenous predator-mediated turnover wiped out the $F_1$-specialist lineage (`BL` shifted from `0.70` to `0.15`), leaving an $F_0$-specialist herbivore + carnivore ecosystem through $t = 36\text{k}$ (whereas without predation, both $F_0$ and $F_1$ lineages persisted cleanly at `0.13` vs. `0.70`, `sd = 0.42`).

---

## 5. Visual Evidence

**Flagship `512 × 512` Timeline (`t = 1,800 → 12,600 → 24,450 → 36,000`, Ecology Lens):**
Emerald = $F_0$ herbivore, Violet = $F_1$ herbivore, Amber = omnivore, Crimson = obligate carnivore. Notice the transition from loose clonal Medusae (`t = 1.8k`) to peak 3-guild coexistence (`t = 24.5k`) and sleek compact high-`rep` darts (`t = 36k`).

![Flagship 512x512 Open World Timeline](results/exp12_open_world_timeline.png)

**Flagship `512 × 512` Final State (`t = 36,000`) — 4 Live Shader Lenses:**
Top-Left: Ecology & Trophic · Top-Right: Symmetric Shell Armor ($s$) · Bottom-Left: Morphology ($\theta_A$) · Bottom-Right: Autotoxic Waste Plumes ($W$, showing glowing comet-like wakes behind motile swimmers).

![Flagship 512x512 4-Lens View](results/exp12_open_world_4lenses.png)

**Matched Zero-Predation Control (`256 × 256`, `λ_eat = 0`, `t = 1,800 → 12,600 → 24,450 → 36,000`):**
Without predation, morphologies evolve in the opposite direction—giant billowing rings and elongated ribbons partitioning $F_0$ (Emerald-Gold) and $F_1$ (Violet-Magenta).

![Zero-Predation Control Timeline](results/exp12_ctrl256_timeline.png)

---

## 6. Honest Caveats & Next Steps

1. **Single flagship `512 × 512` seed so far:** While Pilots 2B and 3C corroborated $s_H > s_C$ and $s_H$ escalation across multiple `256²` seeds, the flagship $512 \times 512$ result is currently $n = 1$ seed (`12512`). Multi-seed replication ($n \ge 5$) and matched $512 \times 512$ controls are needed for formal statistical confidence intervals.
2. **Carnivore $s_C$ also drifted upward late (`0.63 → 0.70` between $t = 30\text{k}$ and $36\text{k}$):** Although $s_H > s_C$ held in `94.6%` of frames, carnivores did not collapse $s_C$ toward `0.1–0.2` as might be expected for pure "mouth" tissue. Two plausible causes: (a) under $s_i \cdot s_j$, carnivores still benefit from non-zero $s_C$ to avoid fusing with *other carnivores* and stalling; (b) physical matter exchange during contact predation / reintegration leaks high-$s$ alleles from herbivores into carnivores. Testing a decoupled or multi-channel mouth-vs-body shell (or isolating carnivore-carnivore fusion cost) would separate these mechanisms cleanly.
3. **Finite-size guild turnover of $F_1$ specialists after $t = 24\text{k}$:** Once carnivores reached `47%` biomass, shared predation pressure drove apparent competition between $F_0$ and $F_1$ prey, allowing $F_0$ specialists to sweep. Larger worlds ($1024 \times 1024$ on GPU) with stronger spatial biome isolation or prey-specific handling tradeoffs would test whether multi-prey + predator webs persist indefinitely.
4. **Sensory taxis faded late:** Carnivore pursuit (`seekH(C) = +0.20` at $t = 24\text{k}$) attenuated by $t = 36\text{k}$ (`−0.03`), likely because the $F_1$ turnover bottlenecked carnivore lineages and because outer-ring taxis ($r_0 = 18\text{ px}$) is noisy in sparse populations ($N \approx 170$ on $512^2$).
5. **Solo viability check of evolved morphologies:** The evolved high-`rep` / high-$\theta_A$ predators and prey should next be extracted and tested in solo conserved-mass tanks (as in Exp 11's `T1` audit) to quantify their standalone swimming speed and fission stability relative to the Medusa ancestor.
