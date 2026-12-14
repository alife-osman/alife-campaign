#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static SimParams make_medusa(int N) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.K_count = 4; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f; p.n_steric = 2.0f;
    p.flow_scale = 22.5024f; p.rep_scale = 9.9429f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    KernelSpec ks[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p.kernels, ks, sizeof(ks));
    return p;
}

static void add_seed_blob(SimWorld *w, float cx, float cy, float ang) {
    float rad = 5.5f, amp = 0.9f;
    float dx = cosf(ang) * rad * 0.65f, dy = sinf(ang) * rad * 0.65f;
    sim_seed_blob(w, 0, cx + dx, cy + dy, rad * 0.70f, amp);
    sim_seed_blob(w, 1, cx - dx, cy - dy, rad * 0.70f, amp);
}

static void test_solo_and_graze(const char *label, SimParams p) {
    // 1. Solo morphology & speed (128x128, 300 steps, no food)
    p.N = 128; p.log2N = 7; p.enable_food = false;
    SimWorld *w = sim_create(&p);
    add_seed_blob(w, 64.0f, 64.0f, 0.3f);
    for (int s = 0; s < 250; s++) sim_step(w);
    FrameTelemetry ft1, ft2;
    sim_analyze(w, 0.08f, 8.0f, &ft1, false);
    for (int s = 0; s < 50; s++) sim_step(w);
    sim_analyze(w, 0.08f, 8.0f, &ft2, false);
    float spd = 0.0f, mass = 0.0f, rad = 0.0f, dip = 0.0f;
    if (ft1.count > 0 && ft2.count > 0) {
        float ddx = ft2.items[0].cx - ft1.items[0].cx;
        float ddy = ft2.items[0].cy - ft1.items[0].cy;
        if (ddx > 64) ddx -= 128; if (ddx < -64) ddx += 128;
        if (ddy > 64) ddy -= 128; if (ddy < -64) ddy += 128;
        spd = hypotf(ddx, ddy) / 50.0f;
        mass = ft2.items[0].mass;
        rad = sqrtf(ft2.items[0].area / 3.14159f);
        dip = ft2.items[0].dipole;
    }
    int solo_n = ft2.count;
    sim_destroy(w);

    // 2. Quick grazing check (128x128, 1200 steps, 4 seeds)
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.0045f; p.food_diff = 0.015f; p.food_uptake = 0.16f;
    p.meta_gain = 0.080f; p.meta_decay = 0.025f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    SimWorld *wg = sim_create(&p);
    for (int k = 0; k < 4; k++) add_seed_blob(wg, 32 + (k % 2) * 64, 32 + (k / 2) * 64, k * 1.3f);
    wg->p.enable_food = false;
    for (int s = 0; s < 100; s++) sim_step(wg);
    wg->p.enable_food = true;
    for (int s = 0; s < 1500; s++) sim_step(wg);
    FrameTelemetry ftg;
    sim_analyze(wg, 0.08f, 8.0f, &ftg, false);
    float totM = 0; for (int i = 0; i < 128 * 128; i++) totM += wg->A[0][i] + wg->A[1][i];
    printf("  %-26s | solo(n=%d): spd=%.3f mass=%5.1f rad=%.1f dip=%.2f | graze@1500: n=%2d M=%6.1f\n",
           label, solo_n, spd, mass, rad, dip, ftg.count, totM);
    sim_destroy(wg);
}

int main(void) {
    printf("=== 1. Motility Curve (flow_scale sweep on Medusa) ===\n");
    float fs_vals[7] = {1.5f, 3.0f, 5.0f, 8.0f, 12.0f, 18.0f, 24.0f};
    for (int i = 0; i < 7; i++) {
        SimParams p = make_medusa(128);
        p.flow_scale = fs_vals[i];
        char buf[64]; snprintf(buf, 64, "flow_scale=%.1f", fs_vals[i]);
        test_solo_and_graze(buf, p);
    }

    printf("\n=== 2. Morph Manifold A: Medusa (g=0) <-> Manta (g=1) 8-Kernel Blend ===\n");
    KernelSpec manta[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.6582f, 1, {0.3293f}, {0.1791f}, {1.0f}, 0.3430f, 0.0787f, 1.2369f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.9477f, 1, {0.2888f}, {0.2015f}, {1.0f}, 0.1242f, 0.1323f, 1.0688f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9311f, 1, {0.5322f}, {0.1286f}, {1.0f}, 0.2508f, 0.0763f, 1.4069f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7409f, 1, {0.3060f}, {0.2707f}, {1.0f}, 0.4100f, 0.1135f, 1.1719f}
    };
    for (int i = 0; i <= 4; i++) {
        float g = i * 0.25f;
        SimParams p = make_medusa(128);
        p.K_count = 8;
        for (int k = 0; k < 4; k++) {
            p.kernels[k].h *= (1.0f - g);
            p.kernels[4 + k] = manta[k];
            p.kernels[4 + k].h *= g;
        }
        p.theta_A = (1.0f - g) * 1.8352f + g * 1.9112f;
        p.flow_scale = (1.0f - g) * 22.5024f + g * 20.5956f;
        p.rep_scale = (1.0f - g) * 9.9429f + g * 11.7793f;
        char buf[64]; snprintf(buf, 64, "Medusa->Manta g=%.2f", g);
        test_solo_and_graze(buf, p);
    }

    printf("\n=== 3. Morph Manifold B: Medusa Dipole/Size/Inflation Continuum (g=0..1) ===\n");
    for (int i = 0; i <= 4; i++) {
        float g = i * 0.25f;
        SimParams p = make_medusa(128);
        // g=0: compact dense fast dart; g=1: wide inflated slow symmetric grazer
        p.theta_A   = 2.35f - 1.15f * g;   // 2.35 -> 1.20 (inflates body size!)
        p.rep_scale = 7.0f  + 9.0f * g;    // 7.0 -> 16.0 (spreads body wider!)
        // Asymmetry of cross-coupling (h1 vs h2) controls propulsion dipole!
        p.kernels[1].h = 1.45f - 0.55f * g; // 1.45 -> 0.90
        p.kernels[2].h = 0.85f + 0.35f * g; // 0.85 -> 1.20
        char buf[64]; snprintf(buf, 64, "Dart->Glider  g=%.2f", g);
        test_solo_and_graze(buf, p);
    }
    return 0;
}
