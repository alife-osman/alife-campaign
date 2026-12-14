#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static EvoParams make_speciation_evo(bool dual_food, float r_F, float eta, float decay, float alpha) {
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

    p->enable_food = true;
    p->n_foods = dual_food ? 2 : 1;
    p->food_regen = r_F; p->food_diff = 0.015f; p->food_uptake = 0.14f;
    p->meta_gain = eta; p->meta_decay = decay;
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    ep.evolve_drive = false;
    ep.evolve_niche = dual_food;
    ep.niche_alpha = alpha;
    ep.mut_prob = 0.35f;
    ep.mut_sigma = 0.09f;
    ep.mut_radius = 9.0f;
    ep.mix_mode = MIX_WTA;
    return ep;
}

typedef struct {
    char name[64];
    EvoParams ep;
    unsigned int seed;
    int steps;
    char ppm_end[256];
    EvoStats st_end;
    char log[1024];
} SpecJob;

static void *worker(void *arg) {
    SpecJob *j = (SpecJob *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    // Single 100% clonal generalist ancestor: g1 (niche) = 0.50, g2 (neutral) = 0.50!
    evo_seed_ancestor(ew, 12, 0.5f, 0.5f, 0.5f);
    for (int s = 0; s < 100; s++) evo_step(ew);

    ew->w->p.enable_food = true;
    for (int s = 1; s <= j->steps; s++) {
        evo_step(ew);
        if (s == j->steps - 15) evo_analyze(ew, &j->st_end, true);
    }
    evo_analyze(ew, &j->st_end, true);
    if (j->ppm_end[0]) evo_write_ppm(ew, 1, j->ppm_end);

    float n_lo = j->st_end.frac_low[1] * 100.0f;
    float n_md = j->st_end.frac_mid[1] * 100.0f;
    float n_hi = j->st_end.frac_high[1] * 100.0f;
    float u_lo = j->st_end.frac_low[2] * 100.0f;
    float u_md = j->st_end.frac_mid[2] * 100.0f;
    float u_hi = j->st_end.frac_high[2] * 100.0f;

    snprintf(j->log, sizeof(j->log),
             "  %-24s | NICHE(lo/mid/hi)=%4.1f%%/%4.1f%%/%4.1f%% (sd=%.2f) | NEUT(lo/mid/hi)=%4.1f%%/%4.1f%%/%4.1f%% (sd=%.2f) | n=%2d f=%2d F=(%.2f,%.2f)",
             j->name, n_lo, n_md, n_hi, j->st_end.sd[1], u_lo, u_md, u_hi, j->st_end.sd[2],
             j->st_end.creature_count, j->st_end.fast_count, j->st_end.mean_food[0], j->st_end.mean_food[1]);
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 5B: Emergent Sympatric Speciation from 1 Clonal Ancestor (g1=0.50) ===\n");
    printf("PRE-REGISTERED CRITERIA (18,000 steps, 256x256, 3 gentle threads):\n");
    printf("  1. Dual-Resource (>=4/5 seeds): NICHE splits into two coexisting modes: low(<0.25)>=25%%, high(>0.75)>=25%%, valley(0.35..0.65)<25%%.\n");
    printf("  2. Tail specialization (lo+hi) and SD of NICHE strongly exceed concurrent NEUTRAL gene (reflective bounds -> uniform null).\n");
    printf("  3. Single-Resource Control (3 seeds): NO disruptive bimodal split.\n\n");

    SpecJob jobs[8];
    memset(jobs, 0, sizeof(jobs));

    // 5 independent seeds: Dual-Resource Sympatric Speciation (alpha = 1.7 specialist advantage)
    for (int i = 0; i < 5; i++) {
        snprintf(jobs[i].name, 64, "DUAL_SPEC  seed=%d", i + 1);
        jobs[i].ep = make_speciation_evo(true, 0.005f, 0.095f, 0.025f, 1.7f);
        jobs[i].seed = 71001u + i * 6271u;
        jobs[i].steps = 18000;
        if (i == 0) snprintf(jobs[i].ppm_end, 256, "/Users/aosman/alife-campaign/results/evo5b_speciation_s1.ppm");
        if (i == 1) snprintf(jobs[i].ppm_end, 256, "/Users/aosman/alife-campaign/results/evo5b_speciation_s2.ppm");
    }

    // 3 independent seeds: Single-Resource Null Control (same mutation rate, no dual-niche selection)
    for (int i = 0; i < 3; i++) {
        int idx = 5 + i;
        snprintf(jobs[idx].name, 64, "CTRL_1FOOD seed=%d", i + 1);
        jobs[idx].ep = make_speciation_evo(false, 0.005f, 0.076f, 0.026f, 1.7f);
        jobs[idx].seed = 81001u + i * 6271u;
        jobs[idx].steps = 18000;
        if (i == 0) snprintf(jobs[idx].ppm_end, 256, "/Users/aosman/alife-campaign/results/evo5b_ctrl_1food.ppm");
    }

    // Strictly capped at 3 threads!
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

    int pass_spec = 0, pass_ctrl_false = 0;
    double mean_n_tails = 0, mean_u_tails = 0, mean_n_mid = 0, mean_u_mid = 0;
    for (int i = 0; i < 5; i++) {
        EvoStats *s = &jobs[i].st_end;
        mean_n_tails += (s->frac_low[1] + s->frac_high[1]) * 100.0;
        mean_u_tails += (s->frac_low[2] + s->frac_high[2]) * 100.0;
        mean_n_mid += s->frac_mid[1] * 100.0;
        mean_u_mid += s->frac_mid[2] * 100.0;
        if (s->frac_low[1] >= 0.25f && s->frac_high[1] >= 0.25f && s->frac_mid[1] < 0.25f) pass_spec++;
    }
    for (int i = 5; i < 8; i++) {
        EvoStats *s = &jobs[i].st_end;
        if (s->frac_low[1] >= 0.25f && s->frac_high[1] >= 0.25f && s->frac_mid[1] < 0.25f) pass_ctrl_false++;
    }
    printf("\nSUMMARY:\n");
    printf("  Dual-Resource Speciation: %d/5 passed bimodal criterion!\n", pass_spec);
    printf("    Mean NICHE  tails(lo+hi)=%.1f%%, valley(mid)=%.1f%%\n", mean_n_tails / 5.0, mean_n_mid / 5.0);
    printf("    Mean NEUT   tails(lo+hi)=%.1f%%, valley(mid)=%.1f%%\n", mean_u_tails / 5.0, mean_u_mid / 5.0);
    printf("  Single-Resource Null Ctrl: %d/3 false positives.\n", pass_ctrl_false);
    return 0;
}
