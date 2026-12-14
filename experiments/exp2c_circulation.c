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

static SimParams genome_C2_sed(int N) {
    SimParams p = genome_C2_top1(N);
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

static SimParams genome_C3_top1(int N) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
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

static SimParams genome_C3_sed(int N) {
    SimParams p = genome_C3_top1(N);
    int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}};
    for (int i = 0; i < 3; i++) {
        int a = pairs[i][0], b = pairs[i][1];
        KernelSpec avg = p.kernels[a];
        avg.R_rel = 0.5f * (p.kernels[a].R_rel + p.kernels[b].R_rel);
        avg.ring_r[0] = 0.5f * (p.kernels[a].ring_r[0] + p.kernels[b].ring_r[0]);
        avg.ring_w[0] = 0.5f * (p.kernels[a].ring_w[0] + p.kernels[b].ring_w[0]);
        avg.mu = 0.5f * (p.kernels[a].mu + p.kernels[b].mu);
        avg.sigma = 0.5f * (p.kernels[a].sigma + p.kernels[b].sigma);
        avg.h = 0.5f * (p.kernels[a].h + p.kernels[b].h);
        int sa = p.kernels[a].src, da = p.kernels[a].dst;
        int sb = p.kernels[b].src, db = p.kernels[b].dst;
        p.kernels[a] = avg; p.kernels[a].src = sa; p.kernels[a].dst = da;
        p.kernels[b] = avg; p.kernels[b].src = sb; p.kernels[b].dst = db;
    }
    return p;
}

static void run_circ_test(const char *name, SimParams base, float circ_r, float allee_M0, float r_F, float kappa, float eta, float decay, const char *ppm) {
    SimParams p = base;
    p.food_circ_radius = circ_r;
    p.allee_M0 = allee_M0;
    p.food_regen = r_F;
    p.food_diff = 0.015f;
    p.food_uptake = kappa;
    p.meta_gain = eta;
    p.meta_decay = decay;
    p.max_local_mass = 6.0f;
    p.enable_food = false; // warmup 150 steps first!

    SimWorld *w = sim_create(&p);
    unsigned int rng = 12345;
    for (int i = 0; i < 4; i++) {
        float cx = 56.0f + (i % 2) * 128.0f;
        float cy = 56.0f + (i / 2) * 128.0f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, 0.5f + i * 1.5f, 0.9f, &rng);
    }
    for (int s = 0; s < 150; s++) sim_step(w);

    // Enable food ecology
    w->p.enable_food = true;
    FrameTelemetry t0, t1, t2;
    sim_analyze(w, 0.08f, 8.0f, &t0, true);
    for (int s = 1; s <= 2400; s++) {
        sim_step(w);
        if (s == 1185) sim_analyze(w, 0.08f, 8.0f, &t1, true);
        if (s == 1200) sim_analyze(w, 0.08f, 8.0f, &t1, true);
        if (s == 2385) sim_analyze(w, 0.08f, 8.0f, &t2, true);
    }
    sim_analyze(w, 0.08f, 8.0f, &t2, true);

    double bg = 0;
    for (int i = 0; i < p.N * p.N; i++) if (w->M[i] > 0.001f && w->M[i] <= 0.08f) bg += w->M[i];
    float bg_pct = t2.total_mass > 1e-4f ? (float)(100.0 * bg / t2.total_mass) : 0.0f;

    printf("  %-26s | t0(n=%2d M=%4.0f) -> t1200(n=%2d M=%5.0f spd=%.3f) -> t2400(n=%2d M=%5.0f spd=%.3f dip=%.2f bg=%4.1f%% F=%.2f)\n",
           name, t0.count, t0.total_mass,
           t1.count, t1.total_mass, t1.mean_speed / 15.0f,
           t2.count, t2.total_mass, t2.mean_speed / 15.0f, t2.mean_dipole, bg_pct, t2.mean_food);
    fflush(stdout);
    if (ppm) sim_write_ppm(w, ppm);
    sim_destroy(w);
}

int main(void) {
    printf("=== EXPERIMENT 2c: Body-Scale Nutrient Circulation + Cooperative Allee Grazing ===\n");
    printf("256x256, 4 warmed-up swimmers, 2400 ecology steps.\n\n");

    // Regime 1: circ=7px, Allee M0=0.25, kappa=0.08, r_F=0.004, eta=0.032, decay=0.018
    // Stationary F_eff under blob ~ 0.25 -> net = 0.032*0.25 - 0.018 = -0.010 (STARVES!)
    // Moving swimmer F_eff ~ 0.78 -> net = 0.032*0.78*0.92 - 0.018 = +0.005 (GROWS & FISSIONS!)
    printf("--- Regime 1: circ=7px, M0=0.25, r_F=0.004, k=0.08, eta=0.032, dec=0.018 ---\n");
    run_circ_test("C2_top1 (MOTILE)",    genome_C2_top1(256), 7.0f, 0.25f, 0.004f, 0.08f, 0.032f, 0.018f, "/Users/aosman/alife-campaign/results/circ_r1_C2mot.ppm");
    run_circ_test("C2_ctrl (SEDENTARY)", genome_C2_sed(256),  7.0f, 0.25f, 0.004f, 0.08f, 0.032f, 0.018f, "/Users/aosman/alife-campaign/results/circ_r1_C2sed.ppm");
    run_circ_test("C3_top1 (MOTILE 3ch)",genome_C3_top1(256), 7.0f, 0.25f, 0.004f, 0.08f, 0.032f, 0.018f, "/Users/aosman/alife-campaign/results/circ_r1_C3mot.ppm");
    run_circ_test("C3_ctrl (SEDENTARY)", genome_C3_sed(256),  7.0f, 0.25f, 0.004f, 0.08f, 0.032f, 0.018f, "/Users/aosman/alife-campaign/results/circ_r1_C3sed.ppm");

    printf("\n--- Regime 2: circ=7px, M0=0.30, r_F=0.005, k=0.10, eta=0.038, dec=0.022 ---\n");
    run_circ_test("C2_top1 (MOTILE)",    genome_C2_top1(256), 7.0f, 0.30f, 0.005f, 0.10f, 0.038f, 0.022f, "/Users/aosman/alife-campaign/results/circ_r2_C2mot.ppm");
    run_circ_test("C2_ctrl (SEDENTARY)", genome_C2_sed(256),  7.0f, 0.30f, 0.005f, 0.10f, 0.038f, 0.022f, "/Users/aosman/alife-campaign/results/circ_r2_C2sed.ppm");
    run_circ_test("C3_top1 (MOTILE 3ch)",genome_C3_top1(256), 7.0f, 0.30f, 0.005f, 0.10f, 0.038f, 0.022f, "/Users/aosman/alife-campaign/results/circ_r2_C3mot.ppm");
    run_circ_test("C3_ctrl (SEDENTARY)", genome_C3_sed(256),  7.0f, 0.30f, 0.005f, 0.10f, 0.038f, 0.022f, "/Users/aosman/alife-campaign/results/circ_r2_C3sed.ppm");
    return 0;
}
