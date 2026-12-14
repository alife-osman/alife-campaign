#include "../src/sim_core.h"
#include <stdio.h>
#include <string.h>
#include <math.h>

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

static void inspect_run(float allee_M0, float kappa, float eta, float decay) {
    SimParams p = genome_C3_top1(128);
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 42;
    sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.35f, 0.9f, &rng);
    // Warmup 150 steps so it is already a crisp moving swimmer!
    for (int s = 0; s < 150; s++) sim_step(w);

    // Measure solo swimmer M distribution
    float mmax = 0, msum = 0; int mcnt = 0;
    for (int i = 0; i < 128 * 128; i++) {
        float m = w->A[0][i] + w->A[1][i] + w->A[2][i];
        if (m > mmax) mmax = m;
        if (m > 0.05f) { msum += m; mcnt++; }
    }
    printf("M0=%.3f k=%.3f eta=%.3f dec=%.3f | Post-warmup solo: Mmax=%.2f Mmean=%.2f area=%d\n",
           allee_M0, kappa, eta, decay, mmax, mcnt > 0 ? msum / mcnt : 0, mcnt);

    // Turn on food ecology
    w->p.enable_food = true;
    w->p.allee_M0 = allee_M0;
    w->p.food_regen = 0.005f;
    w->p.food_diff = 0.015f;
    w->p.food_uptake = kappa;
    w->p.meta_gain = eta;
    w->p.meta_decay = decay;
    w->p.max_local_mass = 4.0f;

    FrameTelemetry ft;
    sim_analyze(w, 0.08f, 5.0f, &ft, true);
    for (int t = 1; t <= 800; t++) {
        sim_step(w);
        if (t % 200 == 185) sim_analyze(w, 0.08f, 5.0f, &ft, true);
        if (t % 200 == 0) {
            sim_analyze(w, 0.08f, 5.0f, &ft, true);
            // compute mass-weighted average F inside body!
            double wf = 0, wm = 0, bg = 0;
            for (int i = 0; i < 128 * 128; i++) {
                float m = w->M[i];
                wm += m; wf += m * w->F_food[i];
                if (m > 0.001f && m <= 0.08f) bg += m;
            }
            printf("  t=%3d: n=%2d M=%6.1f spd=%.3f dip=%.2f F_in_body=%.3f F_world=%.3f bg=%.1f%%\n",
                   t, ft.count, ft.total_mass, ft.mean_speed / 15.0f, ft.mean_dipole,
                   wm > 1e-4 ? wf / wm : 0.0, ft.mean_food, wm > 1e-4 ? 100.0 * bg / wm : 0.0);
        }
    }
    sim_destroy(w);
}

int main(void) {
    inspect_run(0.00f, 0.05f, 0.036f, 0.015f);
    inspect_run(0.05f, 0.05f, 0.036f, 0.015f);
    inspect_run(0.10f, 0.05f, 0.036f, 0.015f);
    inspect_run(0.20f, 0.05f, 0.036f, 0.015f);
    inspect_run(0.20f, 0.05f, 0.050f, 0.015f);
    inspect_run(0.30f, 0.05f, 0.060f, 0.018f);
    return 0;
}
