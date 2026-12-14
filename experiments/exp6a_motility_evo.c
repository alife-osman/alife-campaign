#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static EvoParams make_motility_evo(bool sparse_up) {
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

    p->enable_food = true; p->n_foods = 1;
    p->food_diff = 0.015f;
    if (sparse_up) {
        // Depletable patchy grazing: sitting still starves; swimming finds fresh plankton!
        p->food_regen = 0.0028f;
        p->food_uptake = 0.18f;
        p->meta_gain = 0.080f;
        p->meta_decay = 0.025f;
        ep.drive_cost = 0.002f;
    } else {
        // Abundant fast-regen soup: sitting still feeds well; speed cost selects for energy conservation!
        p->food_regen = 0.035f;
        p->food_uptake = 0.06f;
        p->meta_gain = 0.068f;
        p->meta_decay = 0.022f;
        ep.drive_cost = 0.022f;
    }
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    ep.evolve_drive = true;
    ep.drive_scale_rep = true; // PURE speed change, constant equilibrium body radius!
    ep.drive_flow_min = 0.8f;  // ~0.015 px/step sedentary drifter
    ep.drive_flow_max = 26.0f; // ~0.44 px/step fast cruiser
    ep.evolve_niche = false;
    ep.mut_prob = 0.35f;
    ep.mut_sigma = 0.09f;
    ep.mut_radius = 9.0f;
    ep.mix_mode = MIX_STOCHASTIC; // Unbiased Plantec et al. (2023)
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
    int passed;
} MotJob;

static void *mot_worker(void *arg) {
    MotJob *j = (MotJob *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    // Start BOTH drive gene g0 AND neutral gene g2 at the EXACT SAME init_g (matched reflective boundary!)
    evo_seed_ancestor(ew, 14, j->init_g, 0.5f, j->init_g);
    for (int s = 0; s < 120; s++) evo_step(ew);

    EvoStats st0, st1;
    evo_analyze(ew, &st0, true);
    for (int s = 0; s < 20; s++) evo_step(ew);
    evo_analyze(ew, &st0, true);
    float spd0 = st0.mean_speed / 20.0f;

    ew->w->p.enable_food = true;
    for (int s = 1; s <= j->steps; s++) {
        evo_step(ew);
        if (s == j->steps - 20) evo_analyze(ew, &st1, true);
    }
    evo_analyze(ew, &st1, true);
    float spd1 = st1.mean_speed / 20.0f;
    if (j->ppm[0]) evo_write_ppm(ew, 0, j->ppm);

    float dg = st1.mean[0] - j->init_g;
    float dn = st1.mean[2] - j->init_g;
    bool is_up = (j->init_g < 0.5f);
    j->passed = is_up ? (dg >= 0.20f && (st1.mean[0] - st1.mean[2]) >= 0.15f && st1.creature_count >= 5)
                      : (dg <= -0.20f && (st1.mean[2] - st1.mean[0]) >= 0.15f && st1.creature_count >= 5);

    snprintf(j->log, sizeof(j->log),
             "  %-18s | init=%.2f -> DRIVE=%.3f (d=%+.3f, sd=%.2f) vs NEUT=%.3f (d=%+.3f) | spd: %.3f->%.3f | n=%2d M=%5.0f | %s",
             j->name, j->init_g, st1.mean[0], dg, st1.sd[0], st1.mean[2], dn,
             spd0, spd1, st1.creature_count, st1.total_mass, j->passed ? "PASS" : "FAIL");
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXP 6A: Bidirectional Pure-Motility Evolution under Plantec MIX_STOCHASTIC (18,000 steps, 3 threads) ===\n");
    printf("  Pre-reg: UP needs dDRIVE >= +0.20 & DRIVE-NEUT >= +0.15; DOWN needs dDRIVE <= -0.20 & NEUT-DRIVE >= +0.15\n\n");

    MotJob jobs[6];
    memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "SPARSE_UP   s=%d", i + 1);
        jobs[i].ep = make_motility_evo(true);
        jobs[i].seed = 16001u + i * 7919u;
        jobs[i].init_g = 0.12f;
        jobs[i].steps = 18000;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/evo6a_sparse_up.ppm");
    }
    for (int i = 0; i < 3; i++) {
        int idx = 3 + i;
        snprintf(jobs[idx].name, 64, "RICH_DOWN   s=%d", i + 1);
        jobs[idx].ep = make_motility_evo(false);
        jobs[idx].seed = 26001u + i * 7919u;
        jobs[idx].init_g = 0.88f;
        jobs[idx].steps = 18000;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/evo6a_rich_down.ppm");
    }

    int pass_up = 0, pass_dn = 0;
    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, mot_worker, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
            if (base == 0) pass_up += jobs[base + k].passed;
            else pass_dn += jobs[base + k].passed;
        }
    }
    printf("\nSUMMARY 6A: SPARSE_UP %d/3 PASS | RICH_DOWN %d/3 PASS\n", pass_up, pass_dn);
    return 0;
}
