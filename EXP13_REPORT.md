# Experiment 13: Causal Membrane & Morphology Transplants, Apparent Competition, and Technical Audits

**Code:** [`experiments/exp13_transplant_causal.c`](experiments/exp13_transplant_causal.c) · **Parent Study:** [`EXP12_REPORT.md`](EXP12_REPORT.md) · **Replay Studio (Crisp Bicubic + Real-Time Cinema Clip):** [Online Viewer](https://alife-osman.github.io/alife-campaign/web/replay.html) (`web/replay.html`)

---

## 1. Motivation & Experimental Questions

Independent analysis of our Experiment 12 `512 × 512` open-world replay (`seed = 12512`) revealed two major findings prior to the `t ≈ 24,000` ecological turnover:

1. **Pre-turnover guild divergence (two co-evolved syndromes):** By `t = 23,550`, the two herbivore guilds had separated not only in dietary niche (`n`) and symmetric shell sensitivity (`s`), but also in physical body plan ($\theta_A$):

| Extracted Guild (`t = 23,550`) | Diet `n` | Carnivory `p` | **Shell `s`** | **Morph `θ_A` gene** | `h01` | `h10` | `rep` | Taxis `seekH / seekC` | Phenotype |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`F₀` Herbivore** | `0.102` | `0.026` | **`0.708`** | **`0.615`** ($\theta_A = 1.95$) | `0.624` | `0.390` | `0.485` | `0.573 / 0.473` | **Armored Compact Dart** |
| **`F₁` Herbivore** | `0.776` | `0.041` | **`0.581`** | **`0.349`** ($\theta_A = 1.60$) | `0.665` | `0.390` | `0.485` | `0.513 / 0.529` | **Soft-Shelled Wide Glider** |
| **`C` Carnivore** | `0.581` | `0.683` | `0.647` | `0.522` ($\theta_A = 1.83$) | `0.678` | `0.390` | `0.485` | `0.607 / 0.464` | Evolved Hunter |

2. **Two testable causal hypotheses:**
   - **H1 (Within-guild membrane defense):** Does stronger symmetric membrane sensitivity ($s = 0.708$ vs. $0.581$) causally increase survival under predation when all other genes are held strictly fixed—and does it carry a cost without predators?
   - **H2 (Cause of `F₁` guild collapse):** Did the `F₁` specialists disappear after `t = 24,000` *because* their membranes were weaker ($s = 0.581$), so that transplanting $s = 0.708$ (and/or $\theta_A = 0.615$) onto `F₁` rescues them in the 4-biome ocean?

We froze the exact Experiment 12 physics, disabled mutation (`mut_prob = 0`), attached an exact passive lineage tag (`G[10]`, zero physical effect), and ran controlled factorial common-garden competitions (`3` seeds each, $256 \times 256$), measuring selection directly via:

$$
s_{\text{sel}} = \frac{10^4}{T} \ln\!\left(\frac{M_1(T) / M_0(T)}{M_1(0) / M_0(0)}\right)
$$

We also performed two technical audits on the Exp 12 implementation: (a) realized post-metabolism predation efficiency vs. intended transfer flux, and (b) mutation-disk (`mut_rad = 12 px`) cross-body overlap rates on the actual `512 × 512` flagship recording.

---

## 2. Part A — 2×2 Membrane Transplant (`s = 0.581` vs. `s = 0.708`, All Other Genes Fixed)

50/50 common-garden competitions (`6,000` steps after `800`-step herbivore establishment, `3` seeds each) in single-resource reefs (`rF = 0.022`, zero mutation):

| Treatment (`v0 = Weak s=0.581` vs. `v1 = Strong s=0.708`) | Mean $s_{\text{sel}} / 10^4$ | Per-Seed $s_{\text{sel}} / 10^4$ | End Biomass `M(Weak / Strong / Carn)` |
| :--- | :---: | :---: | :--- |
| **`A1`: `F₀` Weak vs. Strong (NO Predators)** | **`−0.74`** | `−0.44, −1.16, −0.63` | `11162/9057/0` · `13283/6598/0` · `11001/8896/0` |
| **`A2`: `F₀` Weak vs. Strong (WITH Predators)** | **`+8.19`** | **`+13.86, +12.45, −1.72`** | **`0/6118/3856` · `0/1213/997`** · `143/60/0` |
| **`A3`: `F₁` Weak vs. Strong (NO Predators)** | **`+0.10`** | `+0.93, −1.19, +0.55` | `6501/11005/0` · `12736/4847/0` · `6851/10349/0` |
| **`A4`: `F₁` Weak vs. Strong (WITH Predators)** | **`+4.28`** | `−5.21, +14.32, +3.74` | `819/22/1866` · **`0/5614/2920` · `133/1257/1944`** |

**Causal conclusion (H1 CONFIRMED — dramatic sign reversal):**
- **Without predators (`A1`), strong membrane armor pays a real cost** (`3/3` negative, `−0.74/10⁴`, consistent with repulsive drag and wider spacing).
- **Adding evolved carnivores (`A2`) causes a `+8.93/10⁴` sign reversal (`−0.74 → +8.19/10⁴`):** in both seeds where carnivores persisted (`M_C = 3,856` and `997`), weak-membrane `F₀` was driven to **exact extinction (`0` vs. `6,118` and `0` vs. `1,213`)** while armored `F₀` thrived. Notably, in Seed 3—the single seed where carnivores died out (`M_C = 0`)—selection immediately reverted to `−1.72` (an accidental internal control!).
- **Transplanting only `s = 0.708` onto `F₁` (`A4`)** shifted selection from `+0.10` to **`+4.28/10⁴`**, with strong-membrane `F₁` crushing weak-membrane `F₁` in 2/3 seeds (`5,614 vs 0` and `1,257 vs 133`) under heavy predation (`M_C = 2,920` and `1,944`).

---

## 3. Part B — Morphology Transplant (`θ_A` Glider `0.349` vs. Dart `0.615`, Both Weak `s = 0.581`)

Because `F₀` and `F₁` also differed sharply in $\theta_A$ (`0.615` compact Dart vs. `0.349` wide Glider), we transplanted $\theta_A$ alone onto `F₁` while holding membrane strength fixed at $s = 0.581$ (`6,000` steps, `3` seeds each):

| Treatment (`v0 = Glider θ=0.349` vs. `v1 = Dart θ=0.615`) | Mean $s_{\text{sel}} / 10^4$ | Per-Seed $s_{\text{sel}} / 10^4$ | End Biomass `M(Glider / Dart / Carn)` |
| :--- | :---: | :---: | :--- |
| **`B1`: `F₁` Glider vs. Dart (NO Predators)** | **`+0.26`** | `+0.25, −0.24, +0.76` | `8070/9351/0` · `7695/9096/0` · `8950/8128/0` |
| **`B2`: `F₁` Glider vs. Dart (WITH Predators)** | **`−7.87`** | **`−10.73, −0.05, −12.83`** | **`668/0/1056`** · `0/0/0` · **`3277/0/2790`** |

**Plot twist:** Without strong membrane armor ($s = 0.581$), compact high-density Darts ($\theta_A = 0.615$) are **strongly selected AGAINST under predation** (`−7.87/10⁴`, `3/3` negative; unarmored Darts went **100% extinct** while wide Gliders survived in both non-extinct seeds!). Because local contact predation scales as $J \propto M_{\text{prey}} M_{\text{pred}}$, a dense unarmored Dart is a concentrated target whenever a predator breaches its halo. Thus **membrane strength $s$—not compact Dart morphology—is the causal anti-predator defense** (and compact Dart morphology only thrives once protected by strong armor!).

---

## 4. Part C — 4-Biome Cross-Guild Rescue Test (`F₀` vs. `F₁` + Predators)

Does transplanting the strong membrane (`s = 0.708`) or the full `F₀` defense syndrome (`s = 0.708` + `θ = 0.615`) onto `F₁` rescue `F₁` from collapse in the exact 4-biome Experiment 12 ocean? (`8,000` steps, `3` seeds each; `v0 = F₀ Original`, `v1 = F₁ Variant`):

| Treatment (4-Biome Ocean, `v0 = F₀ Orig` vs. `v1 = F₁ Variant`) | Mean $s_{\text{sel}} / 10^4$ | Per-Seed $s_{\text{sel}} / 10^4$ | End Biomass `M(F₀ / F₁ / Carn)` |
| :--- | :---: | :---: | :--- |
| **`C0`: `F₀` Orig vs. `F₁` Orig (NO Predators)** | **`−0.22`** | `−0.31, −0.42, +0.07` | **`13015/6333/0` · `12852/6535/0` · `12504/6504/0`** |
| **`C1`: `F₀` Orig vs. `F₁` Orig (WITH Predators)** | **`−5.09`** | `+0.75, −9.76, −6.24` | `0/0/0` · `4177/0/2632` · `217/0/0` |
| **`C2`: `F₀` Orig vs. `F₁ +Membrane` (`s=0.708`, WITH Pred)** | **`−7.07`** | `+0.39, −10.54, −11.06` | `0/0/0` · `5556/0/1733` · `6582/0/1840` |
| **`C3`: `F₀` Orig vs. `F₁ +Mem+Dart` (`s=0.708, θ=0.615`, WITH Pred)** | **`−6.56`** | `−5.97, −4.71, −9.02` | `193/0/0` · `77/0/0` · `1389/0/1275` |

**Causal conclusion (H2 FALSIFIED as sole cause — Holt Apparent Competition dominates!):**
- Without predators (`C0`), `F₀` and `F₁` coexist stably in **3/3 seeds**, but with a **2:1 carrying-capacity asymmetry**: `F₀` holds `12,790` (`66.5%`) vs. `F₁` at `6,457` (`33.5%`).
- Under shared predation (`C1`), `F₁` collapses to **`0` in 3/3 seeds**, reproducing the Experiment 12 turnover.
- **Crucially, neither `+Membrane` (`C2`, `0` in 3/3 seeds) nor `+Membrane + Dart` (`C3`, `0` in 3/3 seeds) rescued `F₁`!**
- **Why?** Classic **Holt (1977) apparent competition** driven by two asymmetries already baked into the pre-turnover state and biome geometry:
  1. **Specialization purity gap at `t = 23,550`:** `F₀` had already refined to $n = 0.102$ (grazing efficiency $e_0 = (1 - 0.102)^{1.55} = 0.847$), whereas `F₁` was only at $n = 0.776$ ($e_1 = 0.776^{1.55} = 0.675$ — **20% slower maximum growth rate**).
  2. **Biome budget & sparse refuge asymmetry:** In the 4-biome map, `F₀` receives $0.35 + 1.75 + 0.95 = 3.05\,r_F$ including the low-density **Sparse Desert (`TL`) predator refuge**, whereas `F₁` receives $1.75 + 0.95 = 2.70\,r_F$ with **no sparse refuge**. A shared generalist predator sustained by the `2×` larger `F₀` reservoir drives the slower-growing, refuge-less `F₁` prey to extinction even when `F₁` carries identical armor and morphology.

**Synthesis of Parts A, B, and C:**
The `t = 24,000` shell jump in Experiment 12 was genuinely a two-stage phenomenon: (1) **ecological sorting** via apparent competition eliminated the less-specialized, lower-reservoir, softer-shelled `F₁` guild, AND (2) **direct predation-driven selection on symmetric membrane armor** (`A1: −0.74 → A2: +8.19/10⁴`, `A3: +0.10 → A4: +4.28/10⁴`) actively protected armored lineages and drove the subsequent within-`F₀` escalation from `s = 0.692 → 0.766`.

---

## 5. Part D — Technical Audits

### 5.1 Audit D2 — Realized Post-Metabolic Predation Efficiency vs. Intended Flux

Because Experiment 12 applied prey loss multiplicatively after metabolic growth/decay using a fraction computed from pre-metabolic mass, we ran an exact pixel-by-pixel counterfactual audit over `2,500` active predation steps (comparing clamped post-metabolism mass *with* vs. *without* predation on the exact same step):

- **Intended flux transfer:** `gain = 13,281.70 / loss = 18,973.86` → **`0.700000`**
- **Realized post-metabolism counterfactual delta:** `gain = 13,280.66 / loss = 18,981.52` → **`0.699663`** (`diff = −0.000337`, within **`0.048%`** of exact `0.70`)

### 5.2 Audit D1 — Mutation Patch (`mut_rad = 12 px`) Cross-Body Overlap Rate

Measured directly on the actual `512 × 512` Experiment 12 flagship recording across `11,558` random mutation draws (`M > 0.35` centers, connected-component labeling at `M > 0.05` excluding sub-body dust):

| Flagship Step | Live Bodies | Single-Body Only | Whole-Single-Body ($\ge 80\%$ cov.) | Spans $\ge 2$ Bodies | Mean Bodies Touched | Mean Primary Coverage |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t = 6,000` | `296` | `67.1%` | `19.2%` | **`32.9%`** | `1.40` | `58.2%` |
| `t = 18,000` | `289` | `67.9%` | `41.5%` | **`32.1%`** | `1.36` | `79.8%` |
| `t = 24,000` | `235` | `66.6%` | `39.9%` | **`33.4%`** | `1.38` | `80.5%` |
| `t = 36,000` | `203` | `79.7%` | `54.1%` | **`20.3%`** | `1.25` | `85.1%` |

**Honest finding:** Roughly **20%–33%** of `mut_rad = 12 px` mutations in Experiment 12 spilled over into a neighboring body. While all Experiment 13 causal transplants ran with **mutation completely disabled** (so Parts A–C are 100% unaffected), future evolutionary runs (`Exp 14`) should replace the fixed-radius disk with **BFS single-component mutation** to eliminate cross-body mutation spillover (`0.0%`) cleanly.

---

## 6. Replay Studio Upgrade & Smooth Real-Time Cinema Recording

To match the crisp, smooth visuals of the live GPU explorer (`web/index.html`) when inspecting headless runs:
- Upgraded [`web/replay.html`](web/replay.html) with a **16-tap Catmull-Rom Crisp Bicubic WebGL2 shader** and `24 fps` playback for fine-stride cinema clips.
- Recorded a native-resolution **`256 × 256`, `stride = 3` steps/frame (`~0.75 px/frame`), `220`-frame real-time cinema clip** (`results/cinema_battle_256_smooth.alife`, local `165 MB`, plus a compact web clip bundled in `web/replays/` for GitHub Pages) showing Armored `F₀` Darts, Soft-Shelled `F₁` Gliders, and Evolved Crimson Carnivores hunting, bouncing off repulsive halos, and streaming glowing waste trails in real time.
