# Experiment 17 — Evo-Devo Per-Channel Shell Polarity ("Mouth Evolution")

**Question:** Can natural selection evolve a heritable, spatially polarized membrane — a soft anterior "mouth" combined with an armored posterior body — when membrane repulsion is coupled to self-regenerating developmental channels $(A_0, A_1)$?

**Code:** [`experiments/exp17_mouth_evolution.c`](experiments/exp17_mouth_evolution.c)

---

## 1. Motivation & Physics (Per-Channel Shell Repulsion)

With a single scalar shell gene $s(x)$ advected per pixel, anterior–posterior shell differentiation ("soft nose, armored body") cannot easily evolve or persist: internal Flow-Lenia reintegration flow scrambles spatial patterns inside a body, and fission splits a body without a developmental program to rebuild a mouth on each daughter.

However, the two Flow-Lenia morphogenetic channels $(A_0, A_1)$ **do** act as self-regenerating tissue types with a fixed anterior–posterior layout in every daughter after fission. Experiment 17 replaces the scalar shell gene $s$ with two independently heritable channel-specific shell genes:
- $s_0(x)$ expressed on channel $A_0$ (the leading anterior cap), and
- $s_1(x)$ expressed on channel $A_1$ (the posterior core).

Define the shell-weighted mass field $S(x) = s_0(x) A_0(x) + s_1(x) A_1(x)$ and total mass $M(x) = A_0(x) + A_1(x)$, convolved with the $r_0 = 15\text{ px}$ super-Gaussian plateau kernel $K_{\text{plat}}$. Channel $c \in \{0, 1\}$ feels its own Newton-3rd-law pairwise shell force (requiring **zero extra FFTs**):

$$\mathbf{F}_{\text{plat}, c}^{\text{SUMLIN}}(x) = -\frac{c_{\text{halo}}}{2} \left[ s_c(x)\,\nabla(K_{\text{plat}} * M) + \nabla(K_{\text{plat}} * S) \right]$$

$$\mathbf{F}_{\text{plat}, c}^{\text{PROD}}(x) = -c_{\text{halo}}\, s_c(x)\,\nabla(K_{\text{plat}} * S)$$

**No hardcoded jaw:** contact predation ($r \le 2\text{ px}$, $\varepsilon = 0.70$, exact mass conservation) still acts uniformly on total mass $M = A_0 + A_1$. Any advantage of $s_0 \neq s_1$ must emerge purely from physical swimming, collision, and penetration mechanics. All mutations use exact single-component bounded BFS ($\le 350\text{ px}$, zero cross-body spillover), with matched neutral control genes (`neut_s0`, `neut_s1`) initialized identically to $(s_0, s_1)$.

---

## 2. Stage 1A — Channel Polarity & Internal Self-Repulsion Audit

A single isolated Medusa was tracked on $128 \times 128$ for 1,600 steps (600-step burn-in, 1,000-step measurement) across uniform and polarized $(s_0, s_1)$ pairs:

| Shell Law | $(s_0, s_1)$ | Mean Mass | Speed (px/step) | Cap–Core Dipole (px) | $\cos(A_0 - A_1, \mathbf{v})$ | Polarity / Viability |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`SUMLIN`** ($c=180$) | `(0.10, 0.10)` Uniform Soft | `282.3` | `0.659` | `6.54` | `+0.72` | `A_0 = FRONT` |
| **`SUMLIN`** ($c=180$) | `(0.85, 0.85)` Uniform Hard | `282.3` | `0.696` | `7.98` | `+0.75` | `A_0 = FRONT` |
| **`SUMLIN`** ($c=180$) | **`(0.10, 0.85)` Front-Mouth** | `282.3` | **`0.847` (+28%)** | `6.88` | `+0.80` | `A_0 = FRONT` (**internal speed boost!**) |
| **`SUMLIN`** ($c=180$) | **`(0.85, 0.10)` Reversed Tail** | `282.3` | **`0.224` (-68%)** | **`30.72`** | `+0.17` | **Cap sheared off core!** |
| **`PROD`** ($c=120$) | `(0.10, 0.10)` Uniform Soft | `282.3` | `0.745` | `6.37` | `+0.78` | `A_0 = FRONT` |
| **`PROD`** ($c=120$) | `(0.85, 0.85)` Uniform Hard | `282.3` | `0.811` | `7.93` | `+0.75` | `A_0 = FRONT` |
| **`PROD`** ($c=120$) | **`(0.10, 0.85)` Front-Mouth** | `282.3` | **`0.661` (-18%)** | `5.86` | `+0.78` | `A_0 = FRONT` (**no speed boost**) |
| **`PROD`** ($c=120$) | **`(0.85, 0.10)` Reversed Tail** | `282.3` | **`0.109` (-87%)** | `0.61` | `+0.04` | **Stalls / collapses** |

**Key mechanical discovery:** Because $K_{\text{plat}}$ ($r_0 = 15\text{ px}$) spans the organism's internal cap–core dipole ($\sim 7\text{ px}$), unequal $(s_0, s_1)$ creates **internal self-force asymmetry** between $A_0$ and $A_1$:
- Under **`SUMLIN`**, a soft front cap + hard rear core `(0.10, 0.85)` produces a **`+28%` solo propulsion boost**, while the reversed `(0.85, 0.10)` shears the cap off (`30.7 px` dipole).
- Under **`PROD`**, `(0.10, 0.85)` gets **no** solo speed boost (it is `-18%` slower than uniform hard), while `(0.85, 0.10)` stalls. This makes **`PROD` vs. `SUMLIN`** a clean discriminator between pure penetration geometry and internal self-propulsion.

---

## 3. Stage 1B — 3-Control Mouth Fitness Gate (Mutation OFF)

We competed **Front-Mouth predators `(0.10, 0.85)`** against three control predators (`6` vs. `6` seeded in a checkerboard on $256 \times 256$ hunting `20` armored prey with `s_0 = s_1 = 0.90`, `6,000` steps, `3` seeds per comparison, $\lambda_{\text{eat}} = 2.20$, mutation OFF), measuring log-ratio selection $s_{\text{sel}}/10^4 = \frac{10^4}{T} \ln\frac{M_{\text{mouth}}(T)/M_{\text{ctrl}}(T)}{M_{\text{mouth}}(0)/M_{\text{ctrl}}(0)}$:

| Gate (`Front-Mouth (0.10, 0.85)` vs. Control) | `SUMLIN` ($c=180$) $s_{\text{sel}}/10^4$ | `PROD` ($c=120$) $s_{\text{sel}}/10^4$ | Gate Verdict |
| :--- | :---: | :---: | :--- |
| **G1: vs. Uniform Soft `(0.10, 0.10)`** | **`−1.35`** `[-2.05, -0.07, -1.93]` (`0/3` pos) | **`−3.10`** `[-0.77, -3.54, -5.00]` (`0/3` pos) | **FAILS (0/6)** |
| **G2: vs. Uniform Hard `(0.85, 0.85)`** | **`+2.12`** `[+0.25, +2.69, +3.43]` (`3/3` pos) | **`+10.38`** `[+13.47, +5.38, +12.28]` (`3/3` pos) | **PASSES (6/6)** |
| **G3: vs. Reversed Tail `(0.85, 0.10)`** | **`+1.02`** `[+0.94, +0.79, +1.32]` (`3/3` pos) | **`+1.47`** `[+3.07, +0.99, +0.34]` (`3/3` pos) | **PASSES (6/6)** |

**Gate Verdict: FAILS G1 (6/6).**
Front-Mouth decisively beats Uniform Hard (driving Uniform Hard to extinction in `PROD`) and beats Reversed Tail in `12/12` runs, **but loses to Uniform Soft `(0.10, 0.10)` in `6/6` runs under both shell laws.**

**Why G1 fails:** In this ecology, predator–prey encounters are far more frequent than predator–predator collisions. Carrying a hard rear core ($s_1 = 0.85$) still contributes to $\nabla(K_{\text{plat}} * S)$ during prey contact, pushing armored prey away before full engulfment, and that hunting cost outweighs the occasional anti-fusion benefit against rival predators. Thus **Uniform Soft `(0.10, 0.10)` is the global optimum** in the static gate, not a polarized `(0.10, 0.85)` mouth.

---

## 4. Stage 2 — De Novo Evolution Across Three Arms (`30,000` Steps)

Starting from `20` identical blind herbivores (`p = 0.0`, uniform `s_0 = s_1 = 0.70`, $256 \times 256$, `3` seeds per arm, `30,000` steps), we ran three arms to separate trophic selection from `SUMLIN`'s internal propulsion boost:
1. **`SUMLIN` Predation ON** ($c = 180, \lambda_{\text{eat}} = 2.20$)
2. **`PROD` Predation ON** ($c = 120, \lambda_{\text{eat}} = 2.20$, zero solo speed boost for $s_0 < s_1$)
3. **`SUMLIN` Predator-Free Control** ($c = 180, \lambda_{\text{eat}} = 0.00$)

### Endpoint Summary ($t = 30,000$)

| Arm | Seed | `Herb (s_0, s_1)` | `Herb d = s_0 - s_1` | `Carn (s_0, s_1)` | `Carn d = s_0 - s_1` | `Carn(d) - Herb(d)` | `Neut d` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SUMLIN` Pred ON** | `17801` | `(0.885, 0.786)` | `+0.099` | `(0.772, 0.828)` | `−0.056` | **`−0.155`** | `+0.147` |
| **`SUMLIN` Pred ON** | `17902` | `(0.850, 0.811)` | `+0.038` | **`(0.357, 0.812)`** | **`−0.455`** | **`−0.493`** | `−0.090` |
| **`SUMLIN` Pred ON** | `18003` | `(0.747, 0.735)` | `+0.012` | `(0.595, 0.689)` | `−0.093` | **`−0.105`** | `−0.168` |
| *`SUMLIN` Pred ON Mean* | *3 seeds* | *(0.827, 0.777)* | **`+0.050` (3/3 pos)** | *(0.575, 0.776)* | **`−0.201` (3/3 neg)** | **`−0.251` (3/3 neg)** | *−0.037* |
| **`SUMLIN` Pred OFF** | `17801` | `(0.802, 0.732)` | `+0.070` | — | — | — | `−0.003` |
| **`SUMLIN` Pred OFF** | `17902` | `(0.670, 0.652)` | `+0.019` | — | — | — | `−0.021` |
| **`SUMLIN` Pred OFF** | `18003` | `(0.759, 0.769)` | `−0.010` | — | — | — | `+0.068` |
| *`SUMLIN` Pred OFF Mean* | *3 seeds* | *(0.744, 0.718)* | **`+0.026` (flat)** | *—* | *—* | *—* | *+0.015* |
| **`PROD` Pred ON** | `17801` | `(0.848, 0.602)` | `+0.245` | `(0.687, 0.589)` | **`+0.098`** | `−0.147` | `+0.064` |
| **`PROD` Pred ON** | `17902` | `(0.765, 0.823)` | `−0.058` | `(0.556, 0.501)` | **`+0.055`** | `+0.113` | `−0.163` |
| **`PROD` Pred ON** | `18003` | `(0.761, 0.478)` | `+0.284` | `(0.752, 0.630)` | **`+0.122`** | `−0.162` | `+0.044` |
| *`PROD` Pred ON Mean* | *3 seeds* | *(0.791, 0.634)* | **`+0.157`** | *(0.665, 0.573)* | **`+0.092` (0/3 neg)** | *−0.065* | *−0.018* |

---

## 5. Interpretation & Scientific Caveats

Putting Stage 1A, Stage 1B, and all three Stage 2 arms together yields a clean, falsifiable mechanism:

1. **Pure penetration geometry (`PROD`) does NOT evolve a mouth.**
   - Under `PROD`, Front-Mouth has no solo speed boost (Stage 1A) and loses strongly to Uniform Soft in G1 (`−3.10/10^4`, `3/3`). Accordingly, **`0/3` `PROD` carnivore populations evolved $s_0 < s_1$** (`Carn d = +0.098, +0.055, +0.122`); predators simply lowered overall shell strength relative to herbivores.
2. **Solo propulsion alone (`SUMLIN` Pred OFF) does NOT evolve $s_0 < s_1$ either.**
   - Without predation, `SUMLIN` herbivores stayed near-uniform (`mean d = +0.026`, `Neut d = +0.015`). In a dense grazing field, the `+28%` solo speed boost of $s_0 < s_1$ is not favored over keeping a solid front bumper.
3. **In `SUMLIN` Pred ON, trophic ecology and developmental asymmetry synergize — producing opposite-sign polarity in `3/3` seeds, strongly in `1/3`.**
   - In all `3/3` `SUMLIN` Pred ON seeds, herbivores evolved armored leading caps (`s_0 > s_1`, mean `+0.050`) while carnivores evolved softer leading caps (`s_0 < s_1`, mean `−0.201`, `Carn(d) - Herb(d) = −0.105` to `−0.493`), peaking at **`s_0 = 0.357, s_1 = 0.812` (`d = −0.455`, peaking at `−0.480` at `t = 24k`)** in seed `17902`.
   - Starting from uniform `(0.70, 0.70)`, predators face a **strongly asymmetric local mutation landscape**: mutating $s_1$ downward first enters the `s_0 > s_1` shear valley (where speed collapses to `0.224`), whereas mutating $s_0$ downward first simultaneously improves prey contact **and** adds up to `+28%` pursuit speed.
4. **Honest caveats — why this is NOT yet a proven permanent mouth attractor:**
   - **G1 failed `6/6`:** Uniform Soft `(0.10, 0.10)` beat Front-Mouth `(0.10, 0.85)` in all 3 `SUMLIN` gate seeds (`−1.35/10^4`). Therefore, seed `17902`'s `(0.357, 0.812)` state at `t = 30k` may be a **long-lived kinetic trap / developmental waystation** (blocked from dropping $s_1$ first by the shear valley, before eventually relaxing to `(low, low)` over `100k–150k` steps), rather than a true permanent equilibrium.
   - **Seed variance:** Only `1/3` `SUMLIN` seeds (`17902`, `d = −0.455`) strongly exceeded the neutral drift band (`|Neut d| = 0.09–0.17`) within `30k` steps; the other two seeds (`17801`: `−0.056`, `18003`: `−0.093`) showed the same sign (`Carn(d) < Herb(d)` in `3/3`) but modest amplitude.
   - **What would make a polarized mouth a true permanent attractor (passing G1)?** Either (a) predator–predator collision density high enough that unarmored predators fuse and stall (which could be checked directly by re-running G1 at higher predator density or extending `SUMLIN` Pred ON to `150k` steps on GPU), or (b) mutualistic/antagonistic flank defense (e.g., cannibalism or counter-attacking prey where an unarmored posterior core is directly vulnerable).

---

## 6. Reproducibility

```sh
clang -O3 -ffast-math -framework Accelerate -lpthread \
  src/sim_core.c experiments/exp17_mouth_evolution.c -o exp17_mouth_evolution

./exp17_mouth_evolution --mode solo
./exp17_mouth_evolution --mode gate 0
./exp17_mouth_evolution --mode evolve sumlin 180 2.20 0.70
./exp17_mouth_evolution --mode evolve prod   120 2.20 0.70
./exp17_mouth_evolution --mode evolve sumlin 180 0.00 0.70
```
