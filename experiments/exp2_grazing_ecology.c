#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float rand01(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}

// Exact genome of C2_top1 (Jellyfish 2-channel swimmer, solo_spd=0.410, 8/8 coll)
static SimParams genome_C2_top1(int N) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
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

// Sedentary Control for C2_top1: symmetrized cross-kernels (same cohesion & mass, zero propulsion!)
static SimParams genome_C2_sedentary_control(int N) {
    SimParams p = genome_C2_top1(N);
    // Symmetrize 0->1 and 1->0 to exact average so creature stays cohesive but cannot self-propel
    KernelSpec avg = p.kernels[1];
    avg.R_rel = 0.5f * (p.kernels[1].R_rel + p.kernels[2].R_rel);
    avg.ring_r[0] = 0.5f * (p.kernels[1].ring_r[0] + p.kernels[2].ring_r[0]);
    avg.ring_w[0] = 0.5f * (p.kernels[1].ring_w[0] + p.kernels[2].ring_w[0]);
    avg.mu = 0.5f * (p.kernels[1].mu + p.kernels[2].mu);
    avg.sigma = 0.5f * (p.kernels[1].sigma + p.kernels[2].sigma);
    avg.h = 0.5f * (p.kernels[1].h + p.kernels[2].h);
    p.kernels[1] = avg; p.kernels[1].src = 0; p.kernels[1].dst = 1;
    p.kernels[2] = avg; p.kernels[2].src = 1; p.kernels[2].dst = 0;
    return p;
}

// Exact genome of C3_top1 (3-channel membrane-enclosed multi-organ swimmer, 8/8 coll, crowd spd=0.242)
static SimParams genome_C3_top1(int N) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
    p.C = 3; p.K_count = 9; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = 2.2773f; p.n_steric = 2.0f;
    p.flow_scale = 23.6242f; p.rep_scale = 11.9967f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;

    KernelSpec ks[9] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.9618f, 1, {0.1795f}, {0.2579f}, {1.0f}, 0.3343f, 0.1088f,  1.3549f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.7501f, 1, {0.3601f}, {0.2668f}, {1.0f}, 0.1230f, 0.1598f,  1.1728f},
        {0, 2, KERNEL_GAUSS_RINGS, 0.9140f, 1, {0.2799f}, {0.1830f}, {1.0f}, 0.0982f, 0.1672f, -1.3931f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.6459f, 1, {0.1646f}, {0.2100f}, {1.0f}, 0.3923f, 0.1820f, -1.0269f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7829f, 1, {0.3417f}, {0.1900f}, {1.0f}, 0.3908f, 0.0943f,  1.2766f},
        {1, 2, KERNEL_GAUSS_RINGS, 0.8175f, 1, {0.5233f}, {0.2691f}, {1.0f}, 0.2690f, 0.0701f,  1.2319f},
        {2, 0, KERNEL_GAUSS_RINGS, 0.8735f, 1, {0.3016f}, {0.1473f}, {1.0f}, 0.2658f, 0.1430f,  1.7169f},
        {2, 1, KERNEL_GAUSS_RINGS, 0.8693f, 1, {0.3035f}, {0.1792f}, {1.0f}, 0.1437f, 0.1765f, -1.7755f},
        {2, 2, KERNEL_GAUSS_RINGS, 0.7962f, 1, {0.4994f}, {0.2547f}, {1.0f}, 0.2318f, 0.1043f,  1.5554f}
    };
    memcpy(p.kernels, ks, sizeof(ks));
    return p;
}

typedef struct {
    const char *name;
    float food_regen;
    float food_diff;
    float food_uptake;
    float meta_gain;
    float meta_decay;
} EcoRegime;

static void run_eco_trial(const char *label, SimParams base, const EcoRegime *eco, int n_seed, int total_steps, const char *ppm_out) {
    SimParams p = base;
    p.enable_food = true;
    p.food_regen = eco->food_regen;
    p.food_diff = eco->food_diff;
    p.food_uptake = eco->food_uptake;
    p.meta_gain = eco->meta_gain;
    p.meta_decay = eco->meta_decay;
    p.max_local_mass = 3.5f;

    SimWorld *w = sim_create(&p);
    unsigned int rng = 202601;
    for (int i = 0; i < n_seed; i++) {
        float cx = 48.0f + (i % 2) * 128.0f + (rand01(&rng) - 0.5f) * 30.0f;
        float cy = 48.0f + (i / 2) * 128.0f + (rand01(&rng) - 0.5f) * 30.0f;
        float ang = rand01(&rng) * 6.2831853f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, ang, 0.9f, &rng);
    }

    FrameTelemetry t_init, t_mid, t_end;
    sim_analyze(w, 0.05f, 5.0f, &t_init, true);
    float init_mass = t_init.total_mass;

    int mid_step = total_steps / 2;
    for (int s = 1; s <= total_steps; s++) {
        sim_step(w);
        if (s == mid_step - 15) sim_analyze(w, 0.05f, 5.0f, &t_mid, true);
        if (s == mid_step)      sim_analyze(w, 0.05f, 5.0f, &t_mid, true);
        if (s == total_steps - 15) sim_analyze(w, 0.05f, 5.0f, &t_end, true);
    }
    sim_analyze(w, 0.05f, 5.0f, &t_end, true);

    float avg_m_end = t_end.count > 0 ? t_end.total_mass / t_end.count : 0.0f;
    printf("  %-26s | %-18s | initM=%5.0f -> mid(n=%2d M=%6.0f spd=%.3f) -> end(n=%2d M=%6.0f m/n=%5.1f spd=%.3f dip=%.2f F=%.2f)\n",
           label, eco->name, init_mass,
           t_mid.count, t_mid.total_mass, t_mid.mean_speed / 15.0f,
           t_end.count, t_end.total_mass, avg_m_end, t_end.mean_speed / 15.0f, t_end.mean_dipole, t_end.mean_food);
    fflush(stdout);

    if (ppm_out) sim_write_ppm(w, ppm_out);
    sim_destroy(w);
}

int main(void) {
    printf("=== EXPERIMENT 2: Grazing Ecology, Motility Advantage & Emergent Fission ===\n");
    printf("Grid: 256x256, seeded with 4 initial creatures, run for 2500 steps.\n");
    printf("Comparing Motile Swimmers (C2_top1, C3_top1) vs Sedentary Control (symmetrized C2_top1).\n\n");

    // Food regimes:
    // Stationary creature has local M ~ 1.0, so steady-state food under stationary blob is
    //   F_stat = r_F / (r_F + kappa * 1.0).
    // If meta_decay / meta_gain > F_stat, stationary blobs MUST STARVE!
    // Meanwhile a fast swimmer sees fresh F ~ 0.6..0.95 ahead of it, so if meta_decay/meta_gain < 0.6,
    // swimmers GROW and FISSION!
    EcoRegime regimes[] = {
        // name,            r_F,    D_F,   kappa,  eta,    decay   (threshold decay/eta vs F_stat)
        {"A_gentle_graze",  0.008f, 0.02f, 0.08f,  0.025f, 0.010f}, // th=0.40, F_stat=0.091
        {"B_sharp_graze",   0.005f, 0.01f, 0.12f,  0.030f, 0.014f}, // th=0.47, F_stat=0.040
        {"C_harsh_starve",  0.004f, 0.01f, 0.15f,  0.035f, 0.020f}, // th=0.57, F_stat=0.026
        {"D_fast_turnover", 0.012f, 0.02f, 0.18f,  0.050f, 0.026f}, // th=0.52, F_stat=0.062
        {"E_slow_gentle",   0.006f, 0.01f, 0.06f,  0.018f, 0.008f}, // th=0.44, F_stat=0.091
    };
    int nr = sizeof(regimes) / sizeof(regimes[0]);

    SimParams c2_mot = genome_C2_top1(256);
    SimParams c2_sed = genome_C2_sedentary_control(256);
    SimParams c3_mot = genome_C3_top1(256);

    for (int i = 0; i < nr; i++) {
        char p1[256], p2[256], p3[256];
        snprintf(p1, sizeof(p1), "/Users/aosman/alife-campaign/results/eco_%s_C2mot.ppm", regimes[i].name);
        snprintf(p2, sizeof(p2), "/Users/aosman/alife-campaign/results/eco_%s_C2sed.ppm", regimes[i].name);
        snprintf(p3, sizeof(p3), "/Users/aosman/alife-campaign/results/eco_%s_C3mot.ppm", regimes[i].name);

        run_eco_trial("C2_top1 (MOTILE)",    c2_mot, &regimes[i], 4, 2500, p1);
        run_eco_trial("C2_ctrl (SEDENTARY)", c2_sed, &regimes[i], 4, 2500, p2);
        run_eco_trial("C3_top1 (MOTILE 3ch)",c3_mot, &regimes[i], 4, 2500, p3);
        printf("\n");
    }
    return 0;
}
