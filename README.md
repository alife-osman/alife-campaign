# Artificial Life Campaign — Flow-Lenia Ecology & Open-Ended Evolution

Continuous-field artificial life built in pure C (`Accelerate`/vDSP FFT) and real-time WebGL2 (`web/index.html`): motile multi-organ creatures, depletable grazing ecologies with multi-generation fission, dual-resource coexistence, exact mass-conserving contact predation, tag-free physical individuality, and in-world natural selection verified against matched neutral controls.

## Quick Start (Live Browser Viewer & Replay Studio)
- **Live GPU Explorer (Shared-Matter, GitHub Pages):** https://alife-osman.github.io/alife-campaign/web/
- **Live GPU Per-Organism Lab (`porg` Free-Kernel Evolution):** https://alife-osman.github.io/alife-campaign/web/porg.html
- **Headless Replay Studio (512×512 Open World Highlight):** https://alife-osman.github.io/alife-campaign/web/replay.html
- **Exp 12 Full Report (Symmetric Shell Armor, Autotoxic Waste & Open-World Evolution):** [`EXP12_REPORT.md`](EXP12_REPORT.md)
- **Exp 13 Causal Transplants & Technical Audits (2×2 Membrane & Morph Transplants, Apparent Competition):** [`EXP13_REPORT.md`](EXP13_REPORT.md)
- **Exp 15 De Novo Origin of Biological Individuality (`s = 0` Continuous Soup → Discrete Individuals):** [`EXP15_REPORT.md`](EXP15_REPORT.md)
- **Exp 17 Evo-Devo Per-Channel Shell Polarity ("Mouth Evolution"):** [`EXP17_REPORT.md`](EXP17_REPORT.md)

Or run locally:
```sh
python3 serve.py
```
Open `http://127.0.0.1:8080` in Chrome, Safari, or Firefox.

**10 Interactive Worlds in [`web/index.html`](web/index.html):**
1. **Live Evolution — Speciation (1 Ancestor):** Unbiased Plantec (2023) stochastic inheritance splits a 100% clonal ancestor into Amber & Violet specialists.
2. **Live Evolution — Free Morphology (2 Biomes):** 4 free physical body-plan genes (`h01, h10, θ_A, rep`) evolve across Sparse Desert vs. Rich Reef (zero metabolic bonus).
3. **Live Evolution — Emergent Predation (De Novo):** Starts 100% blind Emerald herbivores; Crimson carnivores & pursuit/flight evolve spontaneously (`ε = 0.70`, identical basal decay).
4. **Predator–Prey Engulfment (Conservative):** Mantas chase and eat fleeing Medusae on touch (`r ≤ 3 px`, exact `ε = 0.70 < 1`).
5. **Dual-Resource Coexistence (Medusa + Manta)**
6. **Dual-Resource Coexistence (Medusa + Comet)**
7. **Competitive Exclusion Control (1 Food, Gause's Law)**
8. **3-Ch Membrane Swimmers (`C = 3`, Tag-Free Individuality)**
9. **Glass Orbium & Planarian (Multi-Ring `n_rings = 2`, MATLAB `jet` palette)**
10. **Classical Orbium Crash (Baseline Lenia)**

## Repository Layout
- [`src/`](src/) — Core C FFT engine (`sim_core.{h,c}`), evolutionary genome engine (`evo_core.{h,c}`), and per-organism Flow-Lenia engine (`porg_core.{h,c}` with exact heredity & `W1f` starvation return).
- [`experiments/`](experiments/) — Reproducible headless experiments (`exp1`–`exp18`, `search_glass_orbium.c`).
- [`web/index.html`](web/index.html) — Self-contained WebGL2 GPU simulator (`256 × 256` & `512 × 512`, pan/zoom, `Bio` & `Lenia Jet` palettes, tag-free `Membrane Bounce`).
- [`web/porg.html`](web/porg.html) — Live WebGL2 Per-Organism Flow-Lenia (`porg`) Lab: up to 64 live `128 × 128` batched GPU FFT tiles on a `256 × 256` torus, whole-daughter 23-gene kernel mutation, 2-Biome Desert vs. Reef gradient, click-to-inspect genome cards, and live neutral-controlled evolution sparklines.
- [`web/replay.html`](web/replay.html) — WebGL2 Headless Replay Studio for saved `.alife` recordings (6 live shader lenses, `0.25×`–`16×` speed, trait inspector, synced telemetry).
- [`results/`](results/) — Validated organism genomes (`.json`), Lotka–Volterra time series (`.csv`), and visual snapshots (`.png`).
- [`EXP12_REPORT.md`](EXP12_REPORT.md) — Self-contained writeup of the `512 × 512` 11-gene multi-biome open world, symmetric shell arms race (`s_H > s_C`), and autotoxic waste calibration.
- [`EXP13_REPORT.md`](EXP13_REPORT.md) — Causal `2×2` membrane & morphology transplants (`s` sign reversal under predation vs. Holt apparent competition) + cross-body mutation & counterfactual efficiency audits.
- [`EXP15_REPORT.md`](EXP15_REPORT.md) — De novo evolution of biological individuality from an unindividuated `s = 0.00` substrate (`PROD` vs. `SUMSQ` vs. `SUMLIN`, predator-free vs. predation, density-matched `s → 0` ablation probes).
- [`EXP17_REPORT.md`](EXP17_REPORT.md) — Evo-devo per-channel shell polarity (`s_0` anterior cap vs. `s_1` posterior core): solo internal self-repulsion audit, 3-control Mouth Fitness Gate (`G1` fails `6/6`, `G2`/`G3` pass `12/12`), and 3-arm de novo evolution (`SUMLIN` Pred ON vs. `SUMLIN` Pred OFF vs. `PROD` Pred ON).
- [`DESIGN.md`](DESIGN.md) — Complete equations, parameter budgets, and experimental results.
