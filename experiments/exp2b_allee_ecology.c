#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline float rand01(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}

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

// Matched 3-channel Sedentary Control: exact same diagonal cohesion, symmetrized cross-couplings
static SimParams genome_C3_sedentary_control(int N) {
    SimParams p = genome_C3_top1(N);
    int pairs[3][2] = {{1, 3}, {2, 6}, {5, 7}}; // (0->1, 1->0), (0->2, 2->0), (1->2, 2->1)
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
    char label[64];
    SimParams params;
    int steps;
    char ppm_path[256];
    char out_line[512];
} Job;

static void *run_job(void *arg) {
    Job *j = (Job *)arg;
    SimWorld *w = sim_create(&j->params);
    unsigned int rng = 202602;
    // Seed 6 initial swimmers
    for (int i = 0; i < 6; i++) {
        float cx = 42.0f + (i % 3) * 85.0f + (rand01(&rng) - 0.5f) * 20.0f;
        float cy = 64.0f + (i / 3) * 128.0f + (rand01(&rng) - 0.5f) * 20.0f;
        float ang = rand01(&rng) * 6.2831853f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, ang, 0.9f, &rng);
    }

    FrameTelemetry t_init, t_mid, t_end;
    sim_analyze(w, 0.08f, 8.0f, &t_init, true);
    int mid = j->steps / 2;
    for (int s = 1; s <= j->steps; s++) {
        sim_step(w);
        if (s == mid - 15) sim_analyze(w, 0.08f, 8.0f, &t_mid, true);
        if (s == mid)      sim_analyze(w, 0.08f, 8.0f, &t_mid, true);
        if (s == j->steps - 15) sim_analyze(w, 0.08f, 8.0f, &t_end, true);
    }
    sim_analyze(w, 0.08f, 8.0f, &t_end, true);

    // Measure wave pollution metric: fraction of total mass in diffuse background (0.001 < M < 0.08)
    double bg_mass = 0.0;
    int total = j->params.N * j->params.N;
    for (int i = 0; i < total; i++) {
        if (w->M[i] > 0.001f && w->M[i] <= 0.08f) bg_mass += w->M[i];
    }
    float bg_frac = t_end.total_mass > 1e-4f ? (float)(bg_mass / t_end.total_mass) : 0.0f;

    float avg_m = t_end.count > 0 ? t_end.total_mass / t_end.count : 0.0f;
    snprintf(j->out_line, sizeof(j->out_line),
             "  %-32s | initM=%4.0f -> mid(n=%2d M=%5.0f spd=%.3f) -> end(n=%2d M=%5.0f m/n=%5.1f spd=%.3f dip=%.2f bg=%.1f%% F=%.2f)",
             j->label, t_init.total_mass,
             t_mid.count, t_mid.total_mass, t_mid.mean_speed / 15.0f,
             t_end.count, t_end.total_mass, avg_m, t_end.mean_speed / 15.0f,
             t_end.mean_dipole, bg_frac * 100.0f, t_end.mean_food);

    if (j->ppm_path[0]) sim_write_ppm(w, j->ppm_path);
    sim_destroy(w);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 2b: Cooperative Allee Grazing Ecology (Zero Wave Pollution!) ===\n");
    printf("Grid: 256x256, 6 seeded swimmers, 3000 steps. Matched 3-channel Motile vs Sedentary Control.\n\n");

    struct {
        const char *tag;
        float allee_M0;
        float r_F;
        float D_F;
        float kappa;
        float eta;
        float decay;
    } setups[] = {
        // Golden hierarchy: tau_cross (~13) <= tau_eat (1/kappa ~ 20..30) << tau_regen (1/r_F ~ 200..300)
        // Stationary F_stat = r_F/(r_F + kappa*1.2) ~ 0.06..0.10 << decay/eta (~0.40..0.48)
        // Moving swimmer sees F ~ 0.65..0.80 INSIDE ITS CORE -> thrives even with Allee M0 = 0.20..0.30!
        {"Gold_M0=0.20_k0.04", 0.20f, 0.004f, 0.015f, 0.045f, 0.036f, 0.015f},
        {"Gold_M0=0.25_k0.05", 0.25f, 0.005f, 0.015f, 0.055f, 0.042f, 0.017f},
        {"Gold_M0=0.30_k0.04", 0.30f, 0.004f, 0.015f, 0.040f, 0.040f, 0.016f},
        {"Gold_M0=0.15_k0.06", 0.15f, 0.006f, 0.015f, 0.060f, 0.044f, 0.019f},
    };
    int ns = sizeof(setups) / sizeof(setups[0]);

    Job jobs[8];
    pthread_t th[8];
    for (int i = 0; i < ns; i++) {
        // Motile C3_top1
        Job *jm = &jobs[2 * i];
        memset(jm, 0, sizeof(*jm));
        snprintf(jm->label, sizeof(jm->label), "C3_MOTILE  [%s]", setups[i].tag);
        jm->params = genome_C3_top1(256);
        jm->params.enable_food = true;
        jm->params.allee_M0 = setups[i].allee_M0;
        jm->params.food_regen = setups[i].r_F;
        jm->params.food_diff = setups[i].D_F;
        jm->params.food_uptake = setups[i].kappa;
        jm->params.meta_gain = setups[i].eta;
        jm->params.meta_decay = setups[i].decay;
        jm->params.max_local_mass = 3.5f;
        jm->steps = 3000;
        snprintf(jm->ppm_path, sizeof(jm->ppm_path), "/Users/aosman/alife-campaign/results/allee_%s_mot.ppm", setups[i].tag);

        // Matched Sedentary Control
        Job *js = &jobs[2 * i + 1];
        memset(js, 0, sizeof(*js));
        snprintf(js->label, sizeof(js->label), "C3_SEDCTRL [%s]", setups[i].tag);
        js->params = genome_C3_sedentary_control(256);
        js->params.enable_food = true;
        js->params.allee_M0 = setups[i].allee_M0;
        js->params.food_regen = setups[i].r_F;
        js->params.food_diff = setups[i].D_F;
        js->params.food_uptake = setups[i].kappa;
        js->params.meta_gain = setups[i].eta;
        js->params.meta_decay = setups[i].decay;
        js->params.max_local_mass = 3.5f;
        js->steps = 3000;
        snprintf(js->ppm_path, sizeof(js->ppm_path), "/Users/aosman/alife-campaign/results/allee_%s_sed.ppm", setups[i].tag);
    }

    for (int i = 0; i < 2 * ns; i++) pthread_create(&th[i], NULL, run_job, &jobs[i]);
    for (int i = 0; i < 2 * ns; i++) pthread_join(th[i], NULL);

    for (int i = 0; i < 2 * ns; i++) {
        printf("%s\n", jobs[i].out_line);
        if (i % 2 == 1) printf("\n");
    }
    return 0;
}
