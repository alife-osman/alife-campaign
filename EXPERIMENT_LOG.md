# ALife Campaign — Experiment Log (Day 1)

**Goal (from `CAMPAIGN.MD`):** Continuous-field artificial life that (1) forms fast, complex, multi-part motile creatures, (2) lives in a resource ecology that rewards motion, (3) sustains multi-species coexistence, and (4) evolves by in-world natural selection — watchable live in the browser and evaluated with honest controls.

**Compute:** Apple M1 Pro (10 CPU cores, 16-core GPU, 16 GB unified memory).
- Native C engine (`src/sim_core.c`) using Apple Accelerate (`vDSP_fft2d_zip`): **0.070 ms** per 128×128 2D convolution, **0.253 ms** per 256×256 2D convolution; 8-thread parallel sweeps.
- Live WebGL2 GPU explorer (`web/index.html`): exact mass-conserving gather reintegration tracking + grazing ecology on 256×256 `RGBA32F` textures at 60 FPS.

---

## Experiment 1 & 1b — Motility & Collision Survival (Priority 1)

**Question:** Can we get fast, complex, multi-part motile creatures that survive direct collisions and dense crowds?

### Architecture B: Classical Lenia Orbium + Non-Local Overcrowding Buffer
- **Baseline (`Classical Lenia`, no buffer):**
  - Solo Orbium: `speed = 0.642 px/step`, `R = 8.0 px`, `mass = 75.6`.
  - Crowded 256×256 arena (16 Orbiums, 800 steps): collapses completely into a **static 152-fragment Turing labyrinth** (`results/orbium_baseline_crowd.png`).
- **Local steric repulsion (`theta_A < 1.0`):** Kills solo Orbium immediately (`solo_ok = 0`), because an isolated Orbium already reaches `A = 1.0` inside its core.
- **Non-local overcrowding buffer (`K_crowd * M > 1.03 × solo_max`, `sigma = 14 px`, `rep = 900`):**
  - Preserves 100% of solo speed (`0.644 px/step`) and stops chaotic Turing-labyrinth collapse (`n = 5` clean Orbiums instead of 152 fragments in the 16-Orbium crowd).
  - **Caveat:** Direct head-on gradient shear still distorts Orbium's narrow growth band (`sigma = 0.017`), killing 5/8 head-on pairs (`3/8` survived).

### Architecture A: Properly Scaled Non-Reciprocal Multi-Channel Flow-Lenia
- **Initial failure (Exp 1):** Unscaled Flow-Lenia (`flow_scale = 1.0, dt = 0.2`) gave 8/8 collision survival and strong dipoles (`5.8–9.3 px`), but max speed was only `0.022 px/step` because $|\nabla U| \sim 1/R \approx 1/13$.
- **Fix (Exp 1b):** Dimensional scaling (`flow_scale ~ O(R) = 8..26`) + structured non-reciprocal chase-flee / cyclic multi-channel motifs (960 candidates across 8 threads).
- **Top validated swimmers:**

| Swimmer | Channels | Solo Speed | Straightness | Dipole | Pairwise Collision (8 offsets) | Post-Coll Speed | 256×256 Crowd (16 seeded, 1000 steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`C2_top1`** (Jellyfish Medusa) | 2 | **0.410 px/step** | 1.00 | 6.64 px | **8/8 (100%)** | **0.379 px/step** (92%) | `n=20`, `spd=0.191`, `dip=6.01` (`swimmer_C2_top1_crowd.png`) |
| **`C2_top2`** | 2 | 0.307 px/step | 1.00 | 4.88 px | 7/8 (88%) | 0.294 px/step (96%) | `n=25`, `spd=0.194`, `dip=3.53` |
| **`C3_top1`** (Membrane Swimmer) | 3 | **0.263 px/step** | 0.99 | 6.44 px | **8/8 (100%)** | 0.191 px/step (73%) | `n=27`, **`spd=0.242` (92%)**, `dip=2.73` (`swimmer_C3_top1_crowd.png`) |
| **`C3_top2`** (3-Lobed Swimmer) | 3 | 0.248 px/step | 0.91 | **8.79 px** | 7/8 (88%) | 0.181 px/step (73%) | `n=12`, `spd=0.218` (88%), `dip=8.16` (`swimmer_C3_top2_crowd.png`) |

**Verdict (Priority 1):** **Solved.** Properly scaled non-reciprocal multi-channel Flow-Lenia yields fast, crisp, multi-part swimmers (articulated jellyfish caps + cores, and membrane-enclosed 3-organ organisms) with up to **100% collision survival** and persistent crowd motility.

---

## Experiment 2, 2b, 2c, 2d — Grazing Ecology, Motility Advantage & Emergent Fission (Priority 2)

**Hypothesis:** Coupling motile swimmers to a depletable, slowly regenerating food field $F(x,y)$ breaks the "sedentary ecology trap": stationary organisms starve in their own depletion hole, while swimmers forage fresh food ahead of their grazed wake, grow, and physically fission into motile daughters.

### Two Unexpected Physical Failure Modes Discovered & Solved
1. **Diffuse Wave-Front Pollution (Exp 2):** Unweighted exponential growth $(\eta F - \mu) A_c$ amplifies stray `M ~ 0.001` dust into Fisher-KPP reaction waves (verified visually in `eco_C_harsh_starve_C3mot.png` and `eco_D_fast_turnover_C3mot.png`).
   - **Fix:** Local **Cooperative Allee metabolic gate** $\frac{M^2}{M^2 + M_0^2}$ (`M_0 = 0.22`), which suppresses diffuse dust (`bg` dropped from `70%` to `0.7–1.4%`) while leaving dense living bodies intact.
2. **Exponential Front-Back Stoichiometric Drift (Exp 2b & 2c):** Because a swimmer's leading organ always enters slightly fresher food than its trailing engine, independent exponential channel growth compounds the ratio over hundreds of steps until the leading channel takes over (`90/10` orange rings in `circ_r1_C2mot.png`) and propulsion stalls.
   - **Fix:** **Body-scale nutrient circulation** ($\tilde{F} = K_{\text{circ}} * F$, $\sigma = 6\text{ px}$) + **local coupled biosynthesis** ($\beta = 0.15$: $\text{synth}_c = \eta \tilde{F}\,\text{Allee}(M)\,((1-\beta)A_c + \beta M/C)$).

### Matched Control Result (`exp2d`, 256×256, 4 warmed-up swimmers, 3,000 steps)
Parameters: `beta=0.15, circ=6px, M0=0.22, r_F=0.004, kappa=0.12, eta=0.052, decay=0.024`.

| Condition | Initial (`t=0`) | Mid (`t=1500`) | End (`t=3000`) | Background Dust | Mean Food |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C2_MOT` (Motile Jellyfish)** | `n=4`, `M=664` | **`n=24`, `M=1908`, `spd=0.134`** | **`n=15`, `M=1352`**, `dip=1.60` | **1.4%** | 0.88 |
| **`C2_SED` (Matched Symmetrized Control)** | `n=4`, `M=664` | `n=4`, `M=448`, `spd=0.025` | `n=4`, `M=449`, `dip=3.67` | 1.4% | 0.99 |

- Visual inspection of `sweet_2_C2mot.png` vs `sweet_2_C2sed.png` confirms:
  - `C2_MOT` swimmers carve crisp, long dark grazed wake trails across the teal nutrient field and undergo **emergent physical fission mid-flight** (zero scripted reproduction).
  - `C2_SED` controls sit immobilized in their starting depletion holes, shrink by 33%, and never divide.

### Honest Caveats (To Fix Next)
1. **Sterile asymmetric buds:** In `sweet_2_C2mot.png`, some fission events shed small orange-heavy fragments that cannot swim and slowly starve, dragging down mean speed at `t=3000` (`0.021` overall despite active swimmers cruising along long trails).
2. **`C3_top1` stoichiometry:** Under the same `beta=0.15..0.20`, 3-channel `C3_top1` did not yet match `C2_top1`'s fission cleanliness (`dip` fell to `0.19`).
3. **Long-horizon statistics:** Needs multi-seed 20,000-step runs to verify persistent carrying capacity without eventual drift or extinction.

---

## Next Steps (Campaign Roadmap)

1. **Clean Fission & Long-Horizon Stability (Priority 2 polish):**
   - Measure 20,000-step trajectories across 10 seeds; test harsher basal decay / slightly higher `beta` or search for a swimmer whose fission is symmetric (both daughters inherit balanced organs).
2. **Multi-Species Coexistence (Priority 3):**
   - Add **Flow-Lenia parameter localization** (advected species/genome field $\Theta(x,y)$) so multiple distinct motile species share one grid.
   - Introduce **niche partitioning** (two distinct resource fields $F_1, F_2$, OR a trophic grazer–predator coupling where predators feed on grazer/detritus biomass) and test 20,000-step coexistence against competitive-exclusion controls.
3. **In-World Evolution with Pre-Registered Neutral Controls (Priority 4):**
   - Mutate local $\Theta(x,y)$ during biosynthesis (so variation is born inside growing/fissioning bodies).
   - Pre-register criteria (speed gain, foraging uptake, trait divergence) and compare against (a) a neutral mutated dummy trait and (b) a spatially uniform non-depleting food control.
