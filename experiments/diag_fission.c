#include "../src/sim_core.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

static SimParams genome_C2_top1(int N) {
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

static void test_mass_scaling(float mass_mult) {
    SimParams p = genome_C2_top1(128);
    SimWorld *w = sim_create(&p);
    unsigned int rng = 42;
    sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.35f, 0.9f, &rng);
    // Warmup 150 steps at 1x mass to get crisp swimmer
    for (int s = 0; s < 150; s++) sim_step(w);
    // Uniformly scale all channels by mass_mult (simulating ideal balanced growth!)
    for (int c = 0; c < 2; c++)
        for (int i = 0; i < 128 * 128; i++) w->A[c][i] *= mass_mult;

    for (int s = 0; s < 400; s++) sim_step(w);
    FrameTelemetry t0, t1;
    sim_analyze(w, 0.08f, 8.0f, &t0, true);
    for (int s = 0; s < 15; s++) sim_step(w);
    sim_analyze(w, 0.08f, 8.0f, &t1, true);

    printf("  Mass x%.2f (no food): count=%d, totalM=%.0f, mean_spd=%.3f, max_spd=%.3f, mean_dip=%.2f | creatures:",
           mass_mult, t1.count, t1.total_mass, t1.mean_speed / 15.0f, t1.max_speed / 15.0f, t1.mean_dipole);
    for (int i = 0; i < t1.count && i < 4; i++) {
        float m0 = t1.items[i].ch_mass[0], m1 = t1.items[i].ch_mass[1];
        printf(" [m=%.0f(%.0f%%/%.0f%%) v=%.2f d=%.1f]",
               t1.items[i].mass, 100.0f*m0/(m0+m1+1e-5f), 100.0f*m1/(m0+m1+1e-5f),
               t1.items[i].speed / 15.0f, t1.items[i].dipole);
    }
    printf("\n");
    sim_destroy(w);
}

static void trace_grazing_lifecycle(float beta) {
    printf("\n--- Grazing lifecycle trace (C2_top1, beta=%.2f, 256x256, 6 swimmers) ---\n", beta);
    SimParams p = genome_C2_top1(256);
    p.stoich_beta = beta;
    p.food_circ_radius = 6.0f;
    p.allee_M0 = 0.22f;
    p.food_regen = 0.004f;
    p.food_diff = 0.015f;
    p.food_uptake = 0.12f;
    p.meta_gain = 0.052f;
    p.meta_decay = 0.024f;
    p.max_local_mass = 6.0f;
    p.enable_food = false;

    SimWorld *w = sim_create(&p);
    unsigned int rng = 999;
    for (int i = 0; i < 6; i++) {
        float cx = 42.0f + (i % 3) * 85.0f;
        float cy = 64.0f + (i / 3) * 128.0f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, i * 1.05f, 0.9f, &rng);
    }
    for (int s = 0; s < 120; s++) sim_step(w);
    w->p.enable_food = true;

    for (int step = 0; step <= 4500; step += 500) {
        if (step > 0) {
            for (int s = 0; s < 485; s++) sim_step(w);
            FrameTelemetry tmp;
            sim_analyze(w, 0.08f, 8.0f, &tmp, true);
            for (int s = 0; s < 15; s++) sim_step(w);
        }
        FrameTelemetry ft;
        sim_analyze(w, 0.08f, 8.0f, &ft, true);
        double m0 = 0, m1 = 0;
        int fast_n = 0;
        for (int i = 0; i < 256 * 256; i++) { m0 += w->A[0][i]; m1 += w->A[1][i]; }
        for (int i = 0; i < ft.count; i++) if (ft.items[i].speed / 15.0f > 0.15f) fast_n++;
        printf("  t=%4d: n=%2d (fast>0.15: %2d) M=%5.0f (ch0=%.0f%%/ch1=%.0f%%) spd=%.3f max=%.3f dip=%.2f F=%.2f\n",
               step, ft.count, fast_n, ft.total_mass,
               100.0 * m0 / (m0 + m1 + 1e-6), 100.0 * m1 / (m0 + m1 + 1e-6),
               ft.mean_speed / 15.0f, ft.max_speed / 15.0f, ft.mean_dipole, ft.mean_food);
    }
    sim_destroy(w);
}

int main(void) {
    printf("=== DIAGNOSTIC: Why C2_top1 Fissions Once Then Stalls & Dies ===\n");
    printf("--- Part 1: Pure Flow-Lenia Ideal Balanced Mass Scaling (no food) ---\n");
    test_mass_scaling(1.0f);
    test_mass_scaling(1.5f);
    test_mass_scaling(2.0f);
    test_mass_scaling(2.5f);
    test_mass_scaling(3.0f);

    trace_grazing_lifecycle(0.15f);
    trace_grazing_lifecycle(0.00f);
    return 0;
}
