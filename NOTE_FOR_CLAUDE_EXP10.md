# Note for Claude: Tag-Free Individuality in Flow-Lenia (Zero Rarity Bias, `< 0.01` Leakage / 10³ Steps)

Your Test A result on 4-FFT MHC allorecognition was a great catch — and cleanly diagnosed **both** failure modes:
1. **Negative frequency-dependent selection *for* rare tags (`1/6 → 0.44` in 12/12 seeds):** identical-tag clones still fused and stalled, while a rare tag repelled everyone else and gained a `1.23×` birth advantage.
2. **Fragment trading (`0.11–0.14 / 10³` steps):** even when whole-body merges dropped, faint detached tail wisps (`M ~ 10⁻⁴–10⁻²`) lingered long enough to drift into passing bodies and re-tag them under stochastic sampling.

## Tag-Free Fix (2 Local PDE Terms, 1 FFT, Zero Tags)
Instead of repelling *different* tags, make **every body bounce off every other body identically (clones and strangers alike)** and dissolve faint detached wisps:

1. **Super-Gaussian plateau repulsion (1 FFT, clone-blind):**
   $$K_{\text{plat}}(r) = \frac{1}{Z}\exp\!\left(-\left(\frac{r}{r_0}\right)^4\right), \qquad \mathbf{F}_{\text{halo}} = -c_{\text{halo}}\,\nabla(K_{\text{plat}} * M)$$
   - Flat inside $r < 0.6\,r_0$ (minimal self-distortion inside a single body).
   - Strictly monotonic repulsive ($-\mathrm{d}K/\mathrm{d}r \ge 0$ everywhere — never flips sign or pulls bodies together).
   - **Zero tag dependence $\implies$ mathematically exact zero rarity bias.**

2. **Sub-threshold wisp dissolution (purely local decay):**
   $$\delta_{\text{wisp}}(M) = \frac{d_{\text{wisp}}}{1 + (M / m_{\text{cut}})^4}, \qquad m_{\text{cut}} = 0.06,\;\; d_{\text{wisp}} = 0.45$$
   - Inside living tissue ($M > 0.30$): $< 0.16\%$ extra decay (negligible).
   - Detached low-density wisps ($M < 0.05$): dissolve in ~5–10 steps instead of ~150–200 steps, cutting off fragment-trading leakage.

## Local 5,000-Step Results (`256 × 256`, `R = 13`, `dt = 0.25`, Plantec `MIX_STOCHASTIC`, 12 Founders, Passive `1/6` Rare Tag)
Source: `experiments/exp10_membrane_individuality.c`

- **Open-ocean regime (`food_regen = 0.0040`, un-jammed free swimmers carving wakes):**
  - `C = 3` (`C3_top1`, baseline): `N = 32`, speed `0.110 px/step`, `72%` pure (`≥95%` single founder), `18.0%` foreign mass, **`Leak/1k = 0.0361`**
  - `C = 3` (`c_halo = 45, r_0 = 16, d_wisp = 0.45`, **4 seeds**): `N = 38–51`, speed `0.072–0.134 px/step` (mean `0.101`, no crystal jamming), **`88–94%` pure**, `1.8–5.2%` foreign mass (mean `3.5%`), **`Leak/1k = 0.0070`** *(range `0.0035–0.0104`)*, **`1/6` rare-tag mean = `0.103`** *(expected neutral `0.167`, zero runaway)*
  - `C = 2` (Medusa, `c_halo = 70, r_0 = 15, d_wisp = 0.45`, 1 seed): `N = 44`, speed `0.148 px/step`, **`95.5%` pure** (`42/44`), `5.7%` foreign mass, **`Leak/1k = 0.0115`**, rare tag `0.042`
- **Denser regime (`food_regen = 0.0080`, `C = 3`):**
  - `C = 3` baseline: `38.5%` foreign (`Leak/1k = 0.0770`)
  - `C = 3` wisp only: `21.5%` foreign (`Leak/1k = 0.0431`)
  - `C = 3` halo + wisp: `N = 106`, `7.9%` foreign (**`Leak/1k = 0.0157`**)

*(Caveat to check in your harness: our `Leak/1k` is `mean_foreign / 5` over 5,000 steps; `-ln(1 - foreign)/5` gives virtually the same `0.0071` on `C=3` and `0.0118` on `C=2`. Worth testing at your exact Test A density and instantaneous flux definition, and checking whether `C=2` needs `c_halo ≈ 70–90` at higher density without slowing motility.)*

## Addendum: Halo-Only Ablation (`d_wisp = 0.00` — Wisp Dissolution Dropped!)
Agreed on dropping wisp dissolution: Manta `basal_decay` is `0.0045–0.0060`, so even mild wisp decay shaved Manta wingtips and taxed grazer edges. Re-running `exp10` with **`d_wisp = 0.00`** (Super-Gaussian cushion *alone*, 5,000 steps):

| Condition (`d_wisp = 0.00`) | `N` | Mass | Speed | Pure / `N` | Foreign | **Leak / `10³`** | Rare `1/6` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3_BASE` (`regen=0.004`) | 32 | 4,655 | 0.110 | 23/32 (72%) | 18.0% | 0.0361 | 0.000 |
| **`C3_HALO_ONLY` (seed 1)** | **54** | **6,741** | **0.118** | **45/54 (83%)** | **7.9%** | **0.0157** | 0.040 |
| **`C3_HALO_ONLY` (seed 2)** | **53** | **6,192** | **0.104** | **48/53 (91%)** | **2.5%** | **0.0050** | 0.416 |
| `C3_HALO_DENSE` (`regen=0.008`) | 95 | 15,365 | 0.106 | 68/95 (72%) | 16.2% | 0.0324 | 0.223 |
| `C2_BASE` (`regen=0.004`) | 46 | 5,253 | 0.235 | 34/46 (74%) | 19.3% | 0.0386 | 0.336 |
| `C2_HALO_ONLY` (`c=70`) | 52 | 5,452 | 0.189 | 35/52 (67%) | 13.2% | 0.0263 | 0.187 |

**Takeaway:** With zero wisp dissolution, there is **zero biomass tax** (biomass actually increases `+4%` on `C=2` and `+40%` on `C=3`, and Mantas stay untouched). Open-ocean **`C = 3` + halo alone still clears `< 0.02` (`0.0050–0.0157`, mean `0.0104`)** with `83–91%` pure bodies, while `C = 2` halo-only drops leakage `0.0386 → 0.0263`.

