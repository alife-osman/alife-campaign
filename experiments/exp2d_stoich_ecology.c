#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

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

typedef struct {
    char name[64];
    SimParams params;
    int steps;
    char ppm[256];
    char out[512];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    SimParams p = j->params;
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 77777;
    for (int i = 0; i < 4; i++) {
        float cx = 56.0f + (i % 2) * 128.0f;
        float cy = 56.0f + (i / 2) * 128.0f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, 0.5f + i * 1.5f, 0.9f, &rng);
    }
    for (int s = 0; s < 150; s++) sim_step(w);

    w->p.enable_food = true;
    FrameTelemetry t0, t1, t2;
    sim_analyze(w, 0.08f, 8.0f, &t0, true);
    int mid = j->steps / 2;
    for (int s = 1; s <= j->steps; s++) {
        sim_step(w);
        if (s == mid - 15) sim_analyze(w, 0.08f, 8.0f, &t1, true);
        if (s == mid)      sim_analyze(w, 0.08f, 8.0f, &t1, true);
        if (s == j->steps - 15) sim_analyze(w, 0.08f, 8.0f, &t2, true);
    }
    sim_analyze(w, 0.08f, 8.0f, &t2, true);

    double bg = 0;
    for (int i = 0; i < p.N * p.N; i++) if (w->M[i] > 0.001f && w->M[i] <= 0.08f) bg += w->M[i];
    float bg_pct = t2.total_mass > 1e-4f ? (float)(100.0 * bg / t2.total_mass) : 0.0f;

    snprintf(j->out, sizeof(j->out),
             "  %-32s | t0(n=%2d M=%4.0f) -> mid(n=%2d M=%5.0f spd=%.3f) -> end(n=%2d M=%5.0f spd=%.3f dip=%.2f bg=%4.1f%% F=%.2f)",
             j->name, t0.count, t0.total_mass,
             t1.count, t1.total_mass, t1.mean_speed / 15.0f,
             t2.count, t2.total_mass, t2.mean_speed / 15.0f, t2.mean_dipole, bg_pct, t2.mean_food);
    if (j->ppm[0]) sim_write_ppm(w, j->ppm);
    sim_destroy(w);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 2d: Coupled Biosynthesis + Nutrient Circulation + Allee Grazing ===\n");
    printf("256x256, 4 warmed-up swimmers, 3000 steps. Testing Motile vs Matched Sedentary Control.\n\n");

    Job jobs[8];
    pthread_t th[8];

    // Setup A: beta=0.30, circ=6px, M0=0.25, r_F=0.004, kappa=0.14, eta=0.044, dec=0.025 (harsh stationary starvation!)
    // Setup B: beta=0.35, circ=5px, M0=0.22, r_F=0.003, kappa=0.16, eta=0.048, dec=0.029 (even harsher for sedentary!)
    struct {
        const char *tag;
        SimParams base;
        float beta, circ, M0, r_F, kappa, eta, dec;
        const char *ppm;
    } specs[8] = {
        // Sweet-spot sweep: gentle beta=0.12..0.15 (preserves strong dipole!) + harsh enough kappa=0.11, r_F=0.004 to starve SED!
        {"C2_MOT [b0.12 e0.046 d0.022]", genome_C2_top1(256), 0.12f, 6.0f, 0.22f, 0.004f, 0.11f, 0.046f, 0.022f, "/Users/aosman/alife-campaign/results/sweet_1_C2mot.ppm"},
        {"C2_SED [b0.12 e0.046 d0.022]", genome_C2_sed(256),  0.12f, 6.0f, 0.22f, 0.004f, 0.11f, 0.046f, 0.022f, "/Users/aosman/alife-campaign/results/sweet_1_C2sed.ppm"},
        {"C2_MOT [b0.15 e0.052 d0.024]", genome_C2_top1(256), 0.15f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f, "/Users/aosman/alife-campaign/results/sweet_2_C2mot.ppm"},
        {"C2_SED [b0.15 e0.052 d0.024]", genome_C2_sed(256),  0.15f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f, "/Users/aosman/alife-campaign/results/sweet_2_C2sed.ppm"},
        {"C3_MOT [b0.15 e0.052 d0.024]", genome_C3_top1(256), 0.15f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f, "/Users/aosman/alife-campaign/results/sweet_2_C3mot.ppm"},
        {"C3_SED [b0.15 e0.052 d0.024]", genome_C3_sed(256),  0.15f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f, "/Users/aosman/alife-campaign/results/sweet_2_C3sed.ppm"},
        {"C3_MOT [b0.20 e0.058 d0.025]", genome_C3_top1(256), 0.20f, 6.0f, 0.22f, 0.004f, 0.13f, 0.058f, 0.025f, "/Users/aosman/alife-campaign/results/sweet_3_C3mot.ppm"},
        {"C3_SED [b0.20 e0.058 d0.025]", genome_C3_sed(256),  0.20f, 6.0f, 0.22f, 0.004f, 0.13f, 0.058f, 0.025f, "/Users/aosman/alife-campaign/results/sweet_3_C3sed.ppm"},
    };

    for (int i = 0; i < 8; i++) {
        memset(&jobs[i], 0, sizeof(Job));
        strncpy(jobs[i].name, specs[i].tag, 63);
        jobs[i].params = specs[i].base;
        jobs[i].params.stoich_beta = specs[i].beta;
        jobs[i].params.food_circ_radius = specs[i].circ;
        jobs[i].params.allee_M0 = specs[i].M0;
        jobs[i].params.food_regen = specs[i].r_F;
        jobs[i].params.food_diff = 0.015f;
        jobs[i].params.food_uptake = specs[i].kappa;
        jobs[i].params.meta_gain = specs[i].eta;
        jobs[i].params.meta_decay = specs[i].dec;
        jobs[i].params.max_local_mass = 6.0f;
        jobs[i].steps = 3000;
        strncpy(jobs[i].ppm, specs[i].ppm, 255);
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 8; i++) {
        printf("%s\n", jobs[i].out);
        if (i % 2 == 1) printf("\n");
    }
    return 0;
}
