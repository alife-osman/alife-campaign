#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static EvoParams make_medusa_evo(float r_F, float kappa, float eta, float base_dec, float drive_cost) {
    EvoParams ep;
    memset(&ep, 0, sizeof(ep));
    SimParams *p = &ep.base;
    p->N = 256; p->log2N = 8; p->C = 2; p->K_count = 4; p->R = 13.0f; p->dt = 0.25f;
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
    p->food_regen = r_F; p->food_diff = 0.015f; p->food_uptake = kappa;
    p->meta_gain = eta; p->meta_decay = base_dec;
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    ep.evolve_drive = true;
    ep.drive_flow_min = 7.0f;   // slow drifter at g0 = 0
    ep.drive_flow_max = 26.0f;  // blazing fast cruiser at g0 = 1
    ep.drive_cost = drive_cost;
    ep.evolve_niche = false;
    ep.mut_prob = 0.35f;        // ~1 growth-gated patch mutation every ~3 steps across whole world
    ep.mut_sigma = 0.09f;       // heritable step size
    ep.mut_radius = 9.0f;       // organism-scale coherent bud mutation
    return ep;
}

typedef struct {
    char name[64];
    EvoParams ep;
    unsigned int seed;
    float init_g;
    int steps;
    char ppm_end[256];
    EvoStats st0, st_mid, st_end;
    char log[1024];
} EvoJob;

static void *worker(void *arg) {
    EvoJob *j = (EvoJob *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    evo_seed_ancestor(ew, 12, j->init_g, 0.5f, j->init_g); // SAME init for drive (g0) & neutral (g2)!
    for (int s = 0; s < 100; s++) evo_step(ew);

    ew->w->p.enable_food = true;
    evo_analyze(ew, &j->st0, true);
    int mid = j->steps / 2;
    for (int s = 1; s <= j->steps; s++) {
        evo_step(ew);
        if (s == mid - 15) evo_analyze(ew, &j->st_mid, true);
        if (s == mid)      evo_analyze(ew, &j->st_mid, true);
        if (s == j->steps - 15) evo_analyze(ew, &j->st_end, true);
    }
    evo_analyze(ew, &j->st_end, true);
    if (j->ppm_end[0]) evo_write_ppm(ew, 0, j->ppm_end);

    snprintf(j->log, sizeof(j->log),
             "  %-28s | init=%.2f -> t=%5d: drive=%.3f±%.2f (d=%+.3f) vs neut=%.3f±%.2f (d=%+.3f) | n=%2d fast=%2d spd=%.3f F=%.2f",
             j->name, j->init_g, j->steps,
             j->st_end.mean[0], j->st_end.sd[0], j->st_end.mean[0] - j->init_g,
             j->st_end.mean[2], j->st_end.sd[2], j->st_end.mean[2] - j->init_g,
             j->st_end.creature_count, j->st_end.fast_count, j->st_end.mean_speed, j->st_end.mean_food[0]);
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 5A: In-World Bidirectional Adaptive Evolution vs Concurrent Neutral Control ===\n");
    printf("PRE-REGISTERED CRITERIA (15,000 steps, 256x256, 3 gentle threads):\n");
    printf("  1. Depletable Grazing (init=0.25): >=4/5 seeds shift drive UP > +0.15 AND beat neutral gene.\n");
    printf("  2. Rich-Food Reverse Control (init=0.75): 3/3 seeds shift drive DOWN < -0.15 AND beat neutral gene.\n\n");

    EvoJob jobs[8];
    memset(jobs, 0, sizeof(jobs));

    // 5 independent seeds: Depletable Grazing World (slow regen r_F=0.004 -> rewards moving fast!)
    // Starting from SLOW clonal ancestor g0 = 0.25, concurrent neutral g2 = 0.25!
    for (int i = 0; i < 5; i++) {
        snprintf(jobs[i].name, 64, "GRAZING_UP  seed=%d", i + 1);
        jobs[i].ep = make_medusa_evo(0.004f, 0.14f, 0.082f, 0.022f, 0.010f);
        jobs[i].seed = 50001u + i * 7919u;
        jobs[i].init_g = 0.25f;
        jobs[i].steps = 15000;
        if (i == 0) snprintf(jobs[i].ppm_end, 256, "/Users/aosman/alife-campaign/results/evo5a_grazing_up.ppm");
    }

    // 3 independent seeds: Rich-Food Reverse Control (fast regen r_F=0.06, low uptake 0.05 -> food stays ~0.95,
    // so speed gives no foraging advantage while paying metabolic cost drive_cost*g0^2 -> selects DOWNWARD!)
    // Starting from FAST clonal ancestor g0 = 0.75, concurrent neutral g2 = 0.75!
    for (int i = 0; i < 3; i++) {
        int idx = 5 + i;
        snprintf(jobs[idx].name, 64, "RICH_DOWN   seed=%d", i + 1);
        jobs[idx].ep = make_medusa_evo(0.060f, 0.05f, 0.044f, 0.022f, 0.012f);
        jobs[idx].seed = 90001u + i * 7919u;
        jobs[idx].init_g = 0.75f;
        jobs[idx].steps = 15000;
        if (i == 0) snprintf(jobs[idx].ppm_end, 256, "/Users/aosman/alife-campaign/results/evo5a_rich_down.ppm");
    }

    // Strictly capped at 3 threads to keep laptop cool & quiet!
    for (int base = 0; base < 8; base += 3) {
        int batch = (base + 3 <= 8) ? 3 : (8 - base);
        pthread_t th[3];
        for (int k = 0; k < batch; k++) pthread_create(&th[k], NULL, worker, &jobs[base + k]);
        for (int k = 0; k < batch; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }

    // Summary stats
    double sum_d_up = 0, sum_n_up = 0; int pass_up = 0;
    for (int i = 0; i < 5; i++) {
        double dd = jobs[i].st_end.mean[0] - jobs[i].init_g;
        double dn = jobs[i].st_end.mean[2] - jobs[i].init_g;
        sum_d_up += dd; sum_n_up += dn;
        if (dd > 0.15 && dd > dn) pass_up++;
    }
    double sum_d_dn = 0, sum_n_dn = 0; int pass_dn = 0;
    for (int i = 5; i < 8; i++) {
        double dd = jobs[i].st_end.mean[0] - jobs[i].init_g;
        double dn = jobs[i].st_end.mean[2] - jobs[i].init_g;
        sum_d_dn += dd; sum_n_dn += dn;
        if (dd < -0.15 && dd < dn) pass_dn++;
    }
    printf("\nSUMMARY:\n");
    printf("  Depletable Grazing (UP):  mean d_drive=%+.3f vs d_neutral=%+.3f | passed pre-reg criterion: %d/5\n",
           sum_d_up / 5.0, sum_n_up / 5.0, pass_up);
    printf("  Rich-Food Control (DOWN): mean d_drive=%+.3f vs d_neutral=%+.3f | passed pre-reg criterion: %d/3\n",
           sum_d_dn / 3.0, sum_n_dn / 3.0, pass_dn);
    return 0;
}
