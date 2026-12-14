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
    int total_steps;
    char ppm_mid[256];
    char ppm_end[256];
    char log[2048];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    SimParams p = j->params;
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 202603;

    for (int i = 0; i < 6; i++) {
        float cx = 42.0f + (i % 3) * 85.0f;
        float cy = 64.0f + (i / 3) * 128.0f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, i * 1.05f + 0.3f, 0.9f, &rng);
    }
    for (int s = 0; s < 120; s++) sim_step(w);
    w->p.enable_food = true;

    int pos = snprintf(j->log, sizeof(j->log), "=== %s ===\n", j->name);
    for (int step = 0; step <= j->total_steps; step += 2000) {
        if (step > 0) {
            for (int s = 0; s < 1985; s++) sim_step(w);
            FrameTelemetry tmp;
            sim_analyze(w, 0.08f, 8.0f, &tmp, true);
            for (int s = 0; s < 15; s++) sim_step(w);
        }
        FrameTelemetry ft;
        sim_analyze(w, 0.08f, 8.0f, &ft, true);
        double cm[3] = {0}, bg = 0, tm = 0;
        for (int i = 0; i < p.N * p.N; i++) {
            float m = 0;
            for (int c = 0; c < p.C; c++) { cm[c] += w->A[c][i]; m += w->A[c][i]; }
            tm += m;
            if (m > 0.001f && m <= 0.08f) bg += m;
        }
        int fast_n = 0;
        float fast_spd = 0;
        for (int i = 0; i < ft.count; i++) {
            float v = ft.items[i].speed / 15.0f;
            if (v > 0.15f) { fast_n++; fast_spd += v; }
        }
        float ch0p = tm > 1e-4 ? (float)(100.0 * cm[0] / tm) : 0.0f;
        float ch1p = tm > 1e-4 ? (float)(100.0 * cm[1] / tm) : 0.0f;
        float bgp  = tm > 1e-4 ? (float)(100.0 * bg / tm) : 0.0f;

        pos += snprintf(j->log + pos, sizeof(j->log) - pos,
                        "  t=%5d: n=%2d (fast=%2d, v_fast=%.2f) M=%5.0f (%.0f%%/%.0f%%) spd=%.3f dip=%.2f bg=%3.1f%% F=%.2f\n",
                        step, ft.count, fast_n, fast_n > 0 ? fast_spd / fast_n : 0.0f,
                        ft.total_mass, ch0p, ch1p, ft.mean_speed / 15.0f, ft.mean_dipole, bgp, ft.mean_food);

        if (step == 4000 && j->ppm_mid[0]) sim_write_ppm(w, j->ppm_mid);
        if (step == j->total_steps && j->ppm_end[0]) sim_write_ppm(w, j->ppm_end);
    }

    sim_destroy(w);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 3: 10,000-Step Multi-Generation Fission Benchmark ===\n");
    printf("256x256, 6 warmed-up swimmers, 10,000 ecology steps.\n\n");

    struct {
        const char *name;
        SimParams base;
        float hyper, homeo, circ, M0, r_F, kappa, eta, dec;
        const char *mid_ppm, *end_ppm;
    } specs[8] = {
        // 1-3: Body-scale homeostatic regulation (homeo_power = 1.0, 1.5, 2.0) on C2_top1
        {"C2_MOT Homeo p=1.0",        genome_C2_top1(256), 0.00f, 1.0f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "/Users/aosman/alife-campaign/results/mgen_h10_t4k.ppm", "/Users/aosman/alife-campaign/results/mgen_h10_t10k.ppm"},
        {"C2_MOT Homeo p=1.5",        genome_C2_top1(256), 0.00f, 1.5f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "/Users/aosman/alife-campaign/results/mgen_h15_t4k.ppm", "/Users/aosman/alife-campaign/results/mgen_h15_t10k.ppm"},
        {"C2_MOT Homeo p=2.0",        genome_C2_top1(256), 0.00f, 2.0f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "/Users/aosman/alife-campaign/results/mgen_h20_t4k.ppm", "/Users/aosman/alife-campaign/results/mgen_h20_t10k.ppm"},
        // 4: Matched Sedentary Control for Homeo p=1.5
        {"C2_SEDCTRL Homeo p=1.5",    genome_C2_sed(256),  0.00f, 1.5f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "", "/Users/aosman/alife-campaign/results/mgen_h15_sed_t10k.ppm"},
        // 5-6: Local reciprocal hypercycle (gamma = 0.70, 1.00) on C2_top1
        {"C2_MOT Hyper g=0.70",       genome_C2_top1(256), 0.70f, 0.0f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "", "/Users/aosman/alife-campaign/results/mgen_hyp70_t10k.ppm"},
        {"C2_MOT Hyper g=1.00",       genome_C2_top1(256), 1.00f, 0.0f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "", "/Users/aosman/alife-campaign/results/mgen_hyp100_t10k.ppm"},
        // 7-8: 3-channel Membrane Swimmer + Matched Sedentary Control with Homeo p=1.5!
        {"C3_MOT Homeo p=1.5",        genome_C3_top1(256), 0.00f, 1.5f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "/Users/aosman/alife-campaign/results/mgen_c3_h15_t4k.ppm", "/Users/aosman/alife-campaign/results/mgen_c3_h15_t10k.ppm"},
        {"C3_SEDCTRL Homeo p=1.5",    genome_C3_sed(256),  0.00f, 1.5f, 6.0f, 0.22f, 0.004f, 0.12f, 0.052f, 0.024f,
         "", "/Users/aosman/alife-campaign/results/mgen_c3_sed_t10k.ppm"},
    };

    Job jobs[8];
    pthread_t th[8];
    for (int i = 0; i < 8; i++) {
        memset(&jobs[i], 0, sizeof(Job));
        strncpy(jobs[i].name, specs[i].name, 63);
        jobs[i].params = specs[i].base;
        jobs[i].params.stoich_hyper = specs[i].hyper;
        jobs[i].params.homeo_power = specs[i].homeo;
        jobs[i].params.food_circ_radius = specs[i].circ;
        jobs[i].params.allee_M0 = specs[i].M0;
        jobs[i].params.food_regen = specs[i].r_F;
        jobs[i].params.food_diff = 0.015f;
        jobs[i].params.food_uptake = specs[i].kappa;
        jobs[i].params.meta_gain = specs[i].eta;
        jobs[i].params.meta_decay = specs[i].dec;
        jobs[i].params.max_local_mass = 6.0f;
        jobs[i].total_steps = 10000;
        strncpy(jobs[i].ppm_mid, specs[i].mid_ppm, 255);
        strncpy(jobs[i].ppm_end, specs[i].end_ppm, 255);
        pthread_create(&th[i], NULL, worker, &jobs[i]);
    }
    for (int i = 0; i < 8; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 8; i++) printf("%s\n", jobs[i].log);
    return 0;
}
