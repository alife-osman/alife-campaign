#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static void add_C2_top1_kernels(SimParams *p, int ch0) {
    KernelSpec ks[4] = {
        {ch0+0, ch0+0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {ch0+0, ch0+1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {ch0+1, ch0+0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {ch0+1, ch0+1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    for (int i = 0; i < 4; i++) p->kernels[p->K_count++] = ks[i];
}

static void add_C2_top2_kernels(SimParams *p, int ch0) {
    KernelSpec ks[4] = {
        {ch0+0, ch0+0, KERNEL_GAUSS_RINGS, 0.6582f, 1, {0.3293f}, {0.1791f}, {1.0f}, 0.3430f, 0.0787f, 1.2369f},
        {ch0+0, ch0+1, KERNEL_GAUSS_RINGS, 0.9477f, 1, {0.2888f}, {0.2015f}, {1.0f}, 0.1242f, 0.1323f, 1.0688f},
        {ch0+1, ch0+0, KERNEL_GAUSS_RINGS, 0.9311f, 1, {0.5322f}, {0.1286f}, {1.0f}, 0.2508f, 0.0763f, 1.4069f},
        {ch0+1, ch0+1, KERNEL_GAUSS_RINGS, 0.7409f, 1, {0.3060f}, {0.2707f}, {1.0f}, 0.4100f, 0.1135f, 1.1719f}
    };
    for (int i = 0; i < 4; i++) p->kernels[p->K_count++] = ks[i];
}

static void add_trophic_kernels(SimParams *p, int prey_ch0, int pred_ch0, float chase_h, float flee_h) {
    if (chase_h != 0.0f) {
        KernelSpec k1 = {prey_ch0, pred_ch0,     KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, chase_h};
        KernelSpec k2 = {prey_ch0, pred_ch0 + 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, chase_h};
        p->kernels[p->K_count++] = k1;
        p->kernels[p->K_count++] = k2;
    }
    if (flee_h != 0.0f) {
        KernelSpec k3 = {pred_ch0, prey_ch0,     KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, flee_h};
        KernelSpec k4 = {pred_ch0, prey_ch0 + 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, flee_h};
        p->kernels[p->K_count++] = k3;
        p->kernels[p->K_count++] = k4;
    }
}

typedef struct {
    char name[64];
    SimParams params;
    int total_steps;
    char ppm_end[256];
    char log[2048];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    SimParams p = j->params;
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 20260505;

    // Seed 14 Medusae (prey) + 5 Mantas (predators)
    int tot = 19;
    for (int i = 0; i < tot; i++) {
        int sp = (i < 14) ? 0 : 1;
        float ang = i * 2.399963f;
        float rad = 32.0f + 85.0f * sqrtf((float)(i + 1) / (float)tot);
        float cx = fmodf(128.0f + cosf(ang) * rad + 256.0f, 256.0f);
        float cy = fmodf(128.0f + sinf(ang) * rad + 256.0f, 256.0f);
        sim_seed_species_creature(w, sp, cx, cy, 5.5f, i * 1.13f, 0.9f, &rng);
    }
    for (int s = 0; s < 100; s++) sim_step(w);
    w->p.enable_food = true;
    w->audit_prey_lost = 0.0;
    w->audit_pred_gained = 0.0;

    int pos = snprintf(j->log, sizeof(j->log), "=== %s ===\n", j->name);
    for (int step = 0; step <= j->total_steps; step += 2500) {
        if (step > 0) {
            for (int s = 0; s < 2485; s++) sim_step(w);
            FrameTelemetry tmp;
            sim_analyze(w, 0.08f, 8.0f, &tmp, true);
            for (int s = 0; s < 15; s++) sim_step(w);
        }
        FrameTelemetry ft;
        sim_analyze(w, 0.08f, 8.0f, &ft, true);
        float pyr = ft.species_mass[0] > 1e-3f ? (ft.species_mass[1] / ft.species_mass[0]) : 0.0f;
        double eff_emp = w->audit_prey_lost > 1e-6 ? (w->audit_pred_gained / w->audit_prey_lost) : 0.0;

        pos += snprintf(j->log + pos, sizeof(j->log) - pos,
                        "  t=%5d: Prey(n=%2d f=%2d M=%4.0f v=%.2f) Pred(n=%2d f=%2d M=%4.0f v=%.2f) | Pred/Prey=%.2f eff=%.4f F=%.2f\n",
                        step,
                        ft.species_count[0], ft.species_fast[0], ft.species_mass[0], ft.species_speed[0] / 15.0f,
                        ft.species_count[1], ft.species_fast[1], ft.species_mass[1], ft.species_speed[1] / 15.0f,
                        pyr, eff_emp, ft.mean_food_per[0]);
    }
    if (j->ppm_end[0]) sim_write_ppm(w, j->ppm_end);
    sim_destroy(w);
    return NULL;
}

static SimParams make_pred_cfg(float eat_rate, float eff, float cr, float pred_dec, float prey_regen, float chase_h, float flee_h) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = 256; p.log2N = 8; p.C = 4; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = prey_regen; p.food_diff = 0.015f; p.food_uptake = 0.14f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 2;

    add_C2_top1_kernels(&p, 0);
    add_C2_top2_kernels(&p, 2);
    add_trophic_kernels(&p, 0, 2, chase_h, flee_h);

    // Prey (Medusa): eats algae F0
    p.species[0] = (SpeciesSpec){
        0, 2, 22.5024f, 9.9429f, 1.8352f,
        {1.0f, 0.0f}, {0,0}, 0.084f, 0.024f, 1.5f, 0.22f,
        -1, 0,0,0, false, 0,0,0
    };
    // Predator (Manta): eats ZERO algae, ONLY conservative membrane contact on Prey (r <= cr, eff < 1)!
    p.species[1] = (SpeciesSpec){
        2, 2, 20.5956f, 11.7793f, 1.9112f,
        {0.0f, 0.0f}, {0,0}, 0.000f, pred_dec, 1.5f, 0.22f,
        0, 0,0,0, true, eat_rate, eff, cr
    };
    return p;
}

int main(void) {
    printf("=== EXPERIMENT 4b: Exact Mass-Conserving Contact Predation (eff < 1, r <= 2.5px, 3 threads) ===\n\n");

    struct {
        const char *name;
        float eat, eff, cr, pdec, regen, chase, flee;
        const char *ppm;
    } specs[6] = {
        // Lower eat_rate (0.18..0.42) + stronger prey evasion (-0.32) so predators cannot wipe out prey!
        {"4c-1: r=2.0px eff=0.70 eat=0.20 dec=0.004", 0.20f, 0.70f, 2.0f, 0.004f, 0.007f, 0.35f, -0.32f, "/Users/aosman/alife-campaign/results/cpred2_1.ppm"},
        {"4c-2: r=2.0px eff=0.70 eat=0.28 dec=0.005", 0.28f, 0.70f, 2.0f, 0.005f, 0.007f, 0.35f, -0.32f, "/Users/aosman/alife-campaign/results/cpred2_2.ppm"},
        {"4c-3: r=2.0px eff=0.70 eat=0.36 dec=0.006", 0.36f, 0.70f, 2.0f, 0.006f, 0.007f, 0.35f, -0.32f, "/Users/aosman/alife-campaign/results/cpred2_3.ppm"},
        {"4c-4: r=2.0px eff=0.65 eat=0.24 dec=0.004", 0.24f, 0.65f, 2.0f, 0.004f, 0.007f, 0.35f, -0.35f, "/Users/aosman/alife-campaign/results/cpred2_4.ppm"},
        {"4c-5: r=2.0px eff=0.65 eat=0.32 dec=0.005", 0.32f, 0.65f, 2.0f, 0.005f, 0.007f, 0.35f, -0.35f, "/Users/aosman/alife-campaign/results/cpred2_5.ppm"},
        {"4c-6: r=2.0px eff=0.75 eat=0.16 dec=0.004", 0.16f, 0.75f, 2.0f, 0.004f, 0.007f, 0.35f, -0.32f, "/Users/aosman/alife-campaign/results/cpred2_6.ppm"},
    };

    Job jobs[6];
    memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < 6; i++) {
        snprintf(jobs[i].name, 64, "%s", specs[i].name);
        jobs[i].params = make_pred_cfg(specs[i].eat, specs[i].eff, specs[i].cr, specs[i].pdec, specs[i].regen, specs[i].chase, specs[i].flee);
        jobs[i].total_steps = 10000;
        snprintf(jobs[i].ppm_end, 256, "%s", specs[i].ppm);
    }

    // Strictly capped at 3 threads to keep CPU cool and fans quiet!
    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, worker, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    return 0;
}
