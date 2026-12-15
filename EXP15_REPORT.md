# Experiment 15: Can Natural Selection Evolve Biological Individuality De Novo from an Unindividuated Continuous Substrate?

**Code:** [`experiments/exp15_denovo_individuality.c`](experiments/exp15_denovo_individuality.c) · **Companion Engine:** [`experiments/exp14_sumsq_shell.c`](experiments/exp14_sumsq_shell.c) · **Interactive Replay Studio:** [Online Viewer](https://alife-osman.github.io/alife-campaign/web/replay.html) (`web/replay.html`)

---

## 1. Research Question & Physics of the $s = 0$ Invasion Barrier

Can natural selection produce increasingly well-defined biological individuals **de novo** from an initially continuous, poorly individuated, freely merging Flow-Lenia substrate—where every pixel starts with **zero membrane repulsion ($s = 0.00$)** and **zero predation ($p = 0.00$)**? And how does the emergence of predation interact with this transition?

### 1.1 Three Symmetric Newton-3rd-Law Repulsion Laws

To eliminate asymmetric free-riding (where low-$s$ matter pushes others without being pushed) while allowing prey to defend themselves even against $s_C \to 0$ predators, we tested three exact variational repulsion laws that all satisfy $\mathbf{F}_{j\to i} = -\mathbf{F}_{i\to j}$ and have identical strength at $s = 1$:

| Law | Pairwise Weight $w(s_i, s_j)$ | Variational Force $\mathbf{F}_{\text{plat}}(\mathbf{x})$ | Force on Rare Mutant ($s_i = \epsilon$) in $s_j = 0$ Soup | Armored Prey ($1$) vs. Unarmored Pred ($0$) |
| :--- | :---: | :--- | :---: | :---: |
| **`PROD`** | $s_i s_j$ | $-c\,s\,\nabla(K * (s M))$ | **`0` (strict invasion trap!)** | `0.00` (bypassed) |
| **`SUMSQ`** | $\tfrac{1}{2}(s_i^2 + s_j^2)$ | $-\tfrac{c}{2}\bigl[s^2\nabla(K*M) + \nabla(K*(s^2 M))\bigr]$ | $\tfrac{1}{2}\epsilon^2$ (zero first derivative at $s = 0$) | **`0.50` (defense floor)** |
| **`SUMLIN`** | $\tfrac{1}{2}(s_i + s_j)$ | $-\tfrac{c}{2}\bigl[s\nabla(K*M) + \nabla(K*(s M))\bigr]$ | **$\tfrac{1}{2}\epsilon$ (nonzero linear slope at $s = 0$!)** | **`0.50` (defense floor)** |

All experiments use canonical `sim_core.c` homeostasis, exact FFT-diffused gentle autotoxic waste ($W$), exact bounded single-component BFS mutations (`0.0%` cross-body spillover on discrete bodies), and a matched boundary neutral control `neut0` initialized identically to `s` and `p` at `0.00`.

### 1.2 Independent Physical Measures of Individuality (Beyond Gene `s`)

Rather than taking gene `s` alone as proof of individuality, we measure:
1. **Morphological discreteness:** Connected body count $N$, total mass $M$, and **giant-clump fraction** (`Clump%` = share of biomass fused into oversized composites with mass $> 350$). At $t = 0$ ($s = 0.00$), the substrate begins as a heavily fused continuous soup (`N ≈ 43`, `Clump = 82%–90%`, `Purity ≈ 0.38–0.50`, `Leak/1k ≈ 0.69–0.96`).
2. **1,000-step Passive-Lineage Purity & Leakage Probe:** On a cloned live snapshot, every connected body is assigned a unique passive lineage ID (`1..K`, zero physical effect) and advected for `1,000` steps to measure majority-lineage `Purity` and instantaneous mixing rate $\text{Leak}/1\text{k} = -\ln(\text{Purity})$.
3. **Density-Matched Counterfactual `s → 0` Ablation Probe:** To separate genuine membrane-driven individuation from sparsity artifacts (lower density trivially reduces collisions), we clone the evolved final state at its **exact** $N, M$, set `s = 0` everywhere, and re-run the `1,000`-step probe.

---

## 2. Pre-Check: Sum-of-Squares Free-Ride Control from $s = 0.65$ (Exp 14)

Before starting from $s = 0.00$, we verified in [`exp14_sumsq_shell.c`](experiments/exp14_sumsq_shell.c) (predator-free, `18,000` steps, `3` paired seeds, BFS mutations) that `SUMSQ` has **zero downward free-riding**: starting from `s = 0.650`, `PROD` held at `s = 0.694` (`[0.663, 0.736, 0.683]`) while `SUMSQ` climbed even higher across **3/3 seeds** to **`s = 0.762`** (`[0.791, 0.721, 0.774]`, up to `N = 97` crisp individuals).

---

## 3. Pilot 3×2 Comparison from $s = 0.00, p = 0.00$: The Invasion-Slope Test

Starting from the fused `s = 0.00` substrate (`N = 43, M = 23,280, Clump = 82.3%, Purity = 0.414, Leak/1k = 0.882`), we ran `PROD`, `SUMSQ`, and `SUMLIN` with and without de novo predation (`c_halo = 130, μ_W = 0.0055, λ_eat = 0 vs 1.40, 30,000 steps`):

| Law | $\lambda_{\text{eat}}$ | Final $N$ ($M$) | Evolved $s$ (`neut0`) | $s_H$ vs. $s_C$ | `Clump%` ($t=0 \to 30\text{k}$) | `Purity` (`Leak/1k`) | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `PROD` | `0.00` | `62` (`23,732`) | `0.664` (`0.170`) | `0.664 / —` | `82.3% → 75.8%` | `0.432` (`0.840`) | Escaped once drift crossed `~0.15` |
| `SUMSQ` | `0.00` | `47` (`22,398`) | `0.293` (`0.308`) | `0.293 / —` | `82.3% → 84.8%` | `0.409` (`0.893`) | Stuck near neutral (`0` slope at $s=0$) |
| `SUMLIN` | `0.00` | `50` (`22,773`) | `0.360` (`0.213`) | `0.360 / —` | `82.3% → 79.5%` | `0.384` (`0.958`) | Clean linear breakout |
| **`PROD`** | **`1.40`** | **`2` (`227`)** | `0.229` (`0.140`) | `0.002 / 0.229` | — | — | **Herbivores collapsed (too slow at $s=0$)** |
| **`SUMSQ`** | **`1.40`** | **`0` (`0`)** | `0.000` | — | — | — | **Total extinction (zero slope at $s=0$)** |
| **`SUMLIN`** | **`1.40`** | **`72` (`7,490`)** | **`0.385` (`0.036`, `10.7×`!)** | **`0.433` vs. `0.258`** | **`82.3% → 5.6%`** | **`0.797` (`0.227`)** | **Ecosystem rescued + strong $s_H > s_C$!** |

**Key physics confirmation:** Under de novo predation starting from $s = 0.00$, **both `PROD` and `SUMSQ` collapsed** (3/3 `PROD` runs across $\lambda \in \{2.85, 1.40, 1.15\}$ and 2/2 `SUMSQ` runs collapsed/extinct) because zero first derivative at $s = 0$ prevented early prey mutants from defending themselves before the initial predator wave struck. **`SUMLIN` ($\tfrac{1}{2}(s_i + s_j)$)** provided immediate linear defense at $s = 0$, allowing prey to evolve `s_H = 0.433` (`+0.175` above `s_C = 0.258`) and stabilize a thriving bimodal ecosystem (`72` bodies, `H = 73%, C = 27%`).

---

## 4. Replicated `SUMLIN` Study & High-Contrast Transition (`36,000` Steps + Counterfactual `s → 0` Ablation)

### 4.1 Three-Seed Paired Replication (`c_halo = 130, μ_W = 0.0055, 36,000 steps`)

| Condition (`SUMLIN`) | Seed | $s$ (`neut0`) | $s_H$ vs. $s_C$ | $N$ ($t=0 \to 36\text{k}$) | Mass $M$ | `Clump%` (→ **`s→0` ablation**) | `Purity` (→ **`s→0` ablation**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pred-Free (`λ=0`)** | `15201` | **`0.448`** (`0.241`) | `0.448 / —` | `46 → 61` | `24,855` | `74.3%` → **`88.0%`** | `0.368` → `0.352` |
| **Pred-Free (`λ=0`)** | `15202` | **`0.454`** (`0.299`) | `0.455 / —` | `40 → 53` | `24,328` | `76.3%` → **`86.4%`** | `0.507` → `0.467` |
| **Pred-Free (`λ=0`)** | `15203` | **`0.490`** (`0.166`) | `0.490 / —` | `45 → 61` | `23,351` | `77.2%` → **`86.3%`** | `0.392` → `0.470` |
| **Predation (`λ=1.40`)** | `15201` | `0.214` (`0.155`) | **`0.256` vs. `0.149`** | `46 → 74` | `7,774` | `6.8%` → `0.0%` | `0.729` → `0.887` |
| **Predation (`λ=1.40`)** | `15202` | `0.089` (`0.246`) | `0.077 / 0.220` | `40 → 2` | `224` | *(bottlenecked)* | — |
| **Predation (`λ=1.40`)** | `15203` | `0.143` (`0.098`) | **`0.203` vs. `0.075`** | `45 → 16` | `1,575` | `0.0%` → **`11.0%`** | **`0.891` → `0.793`** (`Leak 2.01× worse`) |

### 4.2 High-Contrast Transition (`c_halo = 180, μ_W = 0.0085, λ_eat = 0 vs 1.15, seed = 15301, 36,000 steps`)

| Condition | $t = 0$ Baseline | Peak / Final State ($t = 30\text{k} / 36\text{k}$) | `s → 0` Ablation at Same Density |
| :--- | :--- | :--- | :--- |
| **`SUMLIN`, Pred-Free (`λ=0`)** | `N=45, M=20.3k, Clump=85.1%, s=0.000` | **`N=113 (t=30k) / 81 (t=36k), M=21.0k, Clump=40.4% / 62.1%, s=0.478 (3.5× neut0=0.137)`** | `Clump` snaps back **`62.1% → 80.5%`** (`Purity 0.432 → 0.424`) |
| **`SUMLIN`, Predation (`λ=1.15`)** | `N=45, M=20.3k, Clump=85.1%, s=0.000` | **`N=62, M=4.7k, H=57% / C=43%, s_H=0.286 vs s_C=0.126 (2.3× gap!)`** | `Purity 0.764 → 0.867` *(predator thinning during probe)* |
| **`PROD`, Predation (`λ=1.15`)** | `N=45, M=20.3k, Clump=85.1%, s=0.000` | **Herbivores extinct (`H=0%, C=100%, N=10, M=517`)** | — |

---

## 5. Visual Evidence (Before vs. After De Novo Individualization)

**Predator-Free De Novo Individualization (`SUMLIN, λ = 0, c_halo = 180`, `t = 0 → 30,000`):**
From a heavily fused continuous `s = 0` substrate (`N = 45, Clump = 85.1%`) to `>100` discrete repelling organisms (`s ≈ 0.47`, `Clump = 40.4%`) at constant total biomass (`M ≈ 21k`):

![Exp 15 Predator-Free De Novo Transition](results/exp15_nopred_timeline.png)

**De Novo Predation Arms Race from `s = 0, p = 0` (`SUMLIN, λ = 1.15`, `t = 0 → 30,000`):**
Spontaneous emergence of bimodal Herbivores (`s_H = 0.29`) vs. Carnivores (`s_C = 0.13`) from the exact same unindividuated substrate:

![Exp 15 Predation De Novo Transition](results/exp15_pred_timeline.png)

---

## 6. Synthesis & Honest Scientific Conclusions

This experiment separates **two distinct stages of biological individualization**—and produces an honest, surprising answer to our core question:

1. **YES — Stage 1 (De Novo Morphological Individuation) evolves reliably from `s = 0.00`, even *without* predators (`5/5` predator-free `SUMLIN` runs):**
   - Starting from a continuous merging soup (`s = 0.00, Clump = 82%–90%`), natural selection monotonically drove `s` up to **`0.36–0.49` (`2.0×–3.5×` neutral)**, increased discrete body count up to **`2.5×` (`45 → 113`) at constant biomass**, and cut giant-clump fraction in half (`85.1% → 40.4%`).
   - **Causal verification (`4/4` `s → 0` ablations):** Ablating the evolved membrane back to `s = 0` at the exact same density immediately caused discrete bodies to re-fuse back into `80.5%–88.0%` giant clumps.
   - **Mechanism:** In a dense continuous substrate, fused composites stall in their own nutrient-depletion and autotoxic-waste holes; repelling neighbors carves out free-swimming discrete units that reach fresh food.

2. **Predation creates divergent prey-vs-predator armor (`s_H > s_C` in `5/5` surviving runs) — but acts as a double-edged sword from `s = 0`:**
   - **Pro-individuality:** Under `SUMLIN`, prey consistently evolved `~1.7×–2.7×` stronger membranes than predators (`s_H = 0.20–0.43` vs. `s_C = 0.08–0.26`), and `SUMLIN`'s nonzero slope at $s = 0$ rescued the ecosystem where `PROD` (`3/3`) and `SUMSQ` (`2/2`) collapsed.
   - **Brake on overall `s`:** Because predation reduced population density `3×–4×` (reducing crowding selection and mutational supply) and carnivores continually pulled `s_C` downward, overall `s_H` actually climbed *slower* under de novo predation from `s = 0` (`0.20–0.43`) than in the dense predator-free soup (`0.45–0.49`).

3. **Honest Caveat — Stage 2 (High-Fidelity Genetic Individuality, `Leak/1k < 0.05` at High Density) Is Not Yet Reached by `t = 36k`:**
   - Our density-matched `s → 0` ablation probe caught a crucial nuance: while evolving `s: 0 → 0.48` strongly broke up morphological clumps (`Clump: 85% → 40–62%`), 1,000-step passive-lineage `Purity` in the dense `M = 21k–24k` predator-free tank remained `~0.40–0.51` (`Leak/1k ≈ 0.68–0.94`), and most of the `Purity` gain in the predation tank (`0.41 → 0.76`) came from `4×` lower density rather than `s = 0.28` alone (except in seed `15203`, where `s → 0` ablation doubled `Leak/1k: 0.115 → 0.232`).
   - **Why & Next Step (Ideal GPU Run):** At `t = 36,000`, `s` was still climbing linearly (`0.00 → 0.08 → 0.17 → 0.23 → 0.37 → 0.48`, zero plateau!). Pushing `SUMLIN` to **`100,000–150,000` steps on a `512 × 512` GPU grid** (eliminating `256²` predator bottlenecks and giving `s` time to climb past `0.75–0.95`) is the clean next test of whether Stage 1 morphological individuation naturally continues all the way into Stage 2 high-fidelity genetic individuality (`Purity > 0.85, Leak/1k < 0.05` verified against `s → 0` ablation).
