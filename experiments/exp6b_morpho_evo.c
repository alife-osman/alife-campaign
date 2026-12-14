#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 6B: Pure Physical Morphological Evolution (ZERO hardcoded bonus!)
//   g0 = morphology gene in [0, 1] -> ONLY changes Flow-Lenia kernel weights
//        (h1, h2) and steric body-plan parameters (theta_A, rep_scale):
//        g0 = 0.0 : Streamlined Compact Dart  (rad ~ 7.0 px, spd ~ 0.49 px/step)
//        g0 = 1.0 : Wide Inflated Slow Glider (rad ~ 9.3 px, spd ~ 0.14 px/step)
//   g2 = concurrent neutral gene (identical starting value, mutations, mixing)
//   Mixing: Unbiased Plantec et al. (2023) MIX_STOCHASTIC
// =========================================================================

static EvoParams make_morph_evo(bool sparse_env) {
    EvoParams ep;
    memset(&ep, 0, sizeof(ep));
    SimParams *p = &ep.base;
    p->N = 256; p->log2N = 8;
    p->C = 2; p->K_count = 4; p->R = 13.0f; p->dt = 0.25f;
    p->mode = MODE_FLOW_LENIA;
    p->theta_A = 1.8352f; p->n_steric = 2.0f;
    p->flow_scale = 22.5024f; p->rep_scale = 9.9429f;
    p->s_reint = 0.55f; p->max_disp = 1.6f;

    KernelSpec ks[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p->kernels, ks, sizeof(ks));

    // Morph continuum (verified 100% viable across g0 in [0, 1] in diag_6ab!)
    ep.evolve_morph = true;
    ep.morph_h0[0] = 0.6122f; ep.morph_h1[0] = 0.6122f;
    ep.morph_h0[1] = 1.4500f; ep.morph_h1[1] = 0.9000f; // strong asymmetric dipole -> reversed/weak
    ep.morph_h0[2] = 0.8500f; ep.morph_h1[2] = 1.2000f;
    ep.morph_h0[3] = 1.0802f; ep.morph_h1[3] = 1.0802f;
    ep.morph_theta0 = 2.35f;  ep.morph_theta1 = 1.20f; // compact dense -> wide inflated
    ep.morph_rep0   = 7.00f;  ep.morph_rep1   = 16.00f;
    ep.morph_flow0  = 22.50f; ep.morph_flow1  = 22.50f; // constant flow_scale: ALL speed/shape diff is from h1,h2,theta,rep!

    // ZERO metabolic penalty or bonus attached to g0! Pure physical selection!
    p->enable_food = true; p->n_foods = 1;
    p->food_diff = 0.015f;
    if (sparse_env) {
        p->food_regen = 0.0026f;
        p->food_uptake = 0.18f;
        p->meta_gain = 0.082f;
        p->meta_decay = 0.025f;
    } else {
        p->food_regen = 0.032f;
        p->food_uptake = 0.05f;
        p->meta_gain = 0.062f;
        p->meta_decay = 0.024f;
    }
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    ep.mut_prob = 0.35f;
    ep.mut_sigma = 0.09f;
    ep.mut_radius = 9.0f;
    ep.mix_mode = MIX_STOCHASTIC;
    return ep;
}

typedef struct {
    char name[64];
    EvoParams ep;
    unsigned int seed;
    float init_g;
    int steps;
    char ppm[256];
    char log[1024];
} MorphJob;

static void measure_morph_pheno(EvoWorld *ew, float *out_rad, float *out_dip, float *out_spd) {
    FrameTelemetry ft1, ft2;
    sim_analyze(ew->w, 0.08f, 8.0f, &ft1, true);
    for (int s = 0; s < 20; s++) evo_step(ew);
    sim_analyze(ew->w, 0.08f, 8.0f, &ft2, true);
    float sum_r = 0;
    for (int i = 0; i < ft2.count; i++) sum_r += sqrtf(ft2.items[i].area / 3.14159f);
    *out_rad = ft2.count > 0 ? sum_r / ft2.count : 0.0f;
    *out_dip = ft2.mean_dipole;
    *out_spd = ft2.mean_speed / 20.0f;
}

static void *morph_worker(void *arg) {
    MorphJob *j = (MorphJob *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    // Matched starting value for BOTH morph gene g0 and neutral gene g2!
    evo_seed_ancestor(ew, 12, j->init_g, 0.5f, j->init_g);
    for (int s = 0; s < 120; s++) evo_step(ew);

    float rad0, dip0, spd0;
    measure_morph_pheno(ew, &rad0, &dip0, &spd0);

    ew->w->p.enable_food = true;
    for (int s = 1; s <= j->steps; s++) evo_step(ew);

    float rad1, dip1, spd1;
    measure_morph_pheno(ew, &rad1, &dip1, &spd1);
    EvoStats st;
    evo_analyze(ew, &st, false);
    if (j->ppm[0]) evo_write_ppm(ew, 0, j->ppm);

    snprintf(j->log, sizeof(j->log),
             "  %-19s | init=%.2f -> MORPH=%.3f (d=%+.3f, sd=%.2f) vs NEUT=%.3f (d=%+.3f) | rad:%.1f->%.1f spd:%.3f->%.3f | n=%2d",
             j->name, j->init_g, st.mean[0], st.mean[0] - j->init_g, st.sd[0],
             st.mean[2], st.mean[2] - j->init_g, rad0, rad1, spd0, spd1, st.creature_count);
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXP 6B: Pure Physical Morphological Evolution (Kernel Weights + Steric Plan, ZERO Metabolic Bonus) ===\n");
    printf("  g0=0: Compact Fast Dart (rad~7.0, spd~0.49) <-> g0=1: Wide Inflated Glider (rad~9.3, spd~0.14)\n\n");

    MorphJob jobs[6];
    memset(jobs, 0, sizeof(jobs));
    // 3 Sparse-ocean runs starting from Wide Slow Gliders (init=0.82) -> expect evolution toward Compact Fast Dart (g0 -> 0)
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "SPARSE_GLIDER s=%d", i + 1);
        jobs[i].ep = make_morph_evo(true);
        jobs[i].seed = 36001u + i * 7919u;
        jobs[i].init_g = 0.82f;
        jobs[i].steps = 18000;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/evo6b_sparse_morph.ppm");
    }
    // 3 Rich-ocean runs starting from Compact Fast Darts (init=0.18) -> honest test: does Rich ocean favor Dart or Glider?
    for (int i = 0; i < 3; i++) {
        int idx = 3 + i;
        snprintf(jobs[idx].name, 64, "RICH_DART     s=%d", i + 1);
        jobs[idx].ep = make_morph_evo(false);
        jobs[idx].seed = 46001u + i * 7919u;
        jobs[idx].init_g = 0.18f;
        jobs[idx].steps = 18000;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/evo6b_rich_morph.ppm");
    }

    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, morph_worker, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    return 0;
}
