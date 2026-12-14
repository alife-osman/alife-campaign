#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// Helper to append a 2-channel species' 4 kernels shifted to channel offset ch0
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

static void add_C2_top4_kernels(SimParams *p, int ch0) {
    KernelSpec ks[4] = {
        {ch0+0, ch0+0, KERNEL_GAUSS_RINGS, 0.7665f, 1, {0.4379f}, {0.2131f}, {1.0f}, 0.3204f, 0.0640f, 1.4508f},
        {ch0+0, ch0+1, KERNEL_GAUSS_RINGS, 0.8518f, 1, {0.2206f}, {0.2107f}, {1.0f}, 0.1101f, 0.0767f, 1.4904f},
        {ch0+1, ch0+0, KERNEL_GAUSS_RINGS, 0.8012f, 1, {0.3107f}, {0.2677f}, {1.0f}, 0.3839f, 0.1854f, 0.9971f},
        {ch0+1, ch0+1, KERNEL_GAUSS_RINGS, 0.6719f, 1, {0.4589f}, {0.2521f}, {1.0f}, 0.3787f, 0.0844f, 1.1304f}
    };
    for (int i = 0; i < 4; i++) p->kernels[p->K_count++] = ks[i];
}

// Add cross-species pursuit (prey -> pred, positive h) and evasion (pred -> prey, negative h)
static void add_trophic_kernels(SimParams *p, int prey_ch0, int pred_ch0, float chase_h, float flee_h) {
    // Predator senses prey at full radius R=13 (attracted to low-medium prey presence!)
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

static SimParams base_multi(int N, int C, int n_sp, int n_foods) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = C;
    p.R = 13.0f;
    p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f;
    p.n_steric = 2.0f;
    p.flow_scale = 22.5024f;
    p.rep_scale = 9.9429f;
    p.s_reint = 0.55f;
    p.max_disp = 1.6f;

    p.enable_food = true;
    p.n_foods = n_foods;
    p.food_regen = 0.005f;
    p.food_diff = 0.015f;
    p.food_uptake = 0.14f;
    p.meta_gain = 0.076f;
    p.meta_decay = 0.026f;
    p.allee_M0 = 0.22f;
    p.food_circ_radius = 9.0f;
    p.homeo_power = 1.5f;
    p.max_local_mass = 6.0f;
    p.n_species = n_sp;
    for (int s = 0; s < n_sp; s++) {
        p.species[s].prey_species = -1;
        p.species[s].homeo_power = -1.0f;
        p.species[s].allee_M0 = -1.0f;
    }
    return p;
}

typedef struct {
    char name[64];
    SimParams params;
    int seed_counts[MAX_SPECIES];
    int total_steps;
    char ppm_end[256];
    char log[3072];
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    SimParams p = j->params;
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 20260404;

    // Seed each species evenly spaced in the 256x256 arena
    int idx_tot = 0;
    for (int s = 0; s < p.n_species; s++) {
        int cnt = j->seed_counts[s];
        for (int i = 0; i < cnt; i++) {
            float angle_pos = (idx_tot * 2.399963f); // golden angle spiral spacing
            float rad_pos = 35.0f + 85.0f * sqrtf((float)(idx_tot + 1) / 18.0f);
            float cx = fmodf(128.0f + cosf(angle_pos) * rad_pos + 256.0f, 256.0f);
            float cy = fmodf(128.0f + sinf(angle_pos) * rad_pos + 256.0f, 256.0f);
            sim_seed_species_creature(w, s, cx, cy, 5.5f, idx_tot * 1.13f, 0.9f, &rng);
            idx_tot++;
        }
    }
    // Warmup 120 steps without food depletion
    for (int s = 0; s < 120; s++) sim_step(w);
    w->p.enable_food = true;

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

        // Compute Shannon diversity H' across species counts
        double H = 0.0;
        if (ft.count > 0) {
            for (int s = 0; s < p.n_species; s++) {
                if (ft.species_count[s] > 0) {
                    double pr = (double)ft.species_count[s] / (double)ft.count;
                    H -= pr * log(pr);
                }
            }
        }

        pos += snprintf(j->log + pos, sizeof(j->log) - pos, "  t=%5d: ", step);
        for (int s = 0; s < p.n_species; s++) {
            pos += snprintf(j->log + pos, sizeof(j->log) - pos,
                            "S%d(n=%2d f=%2d M=%4.0f v=%.2f) ",
                            s, ft.species_count[s], ft.species_fast[s],
                            ft.species_mass[s], ft.species_speed[s] / 15.0f);
        }
        if (p.n_foods == 2) {
            pos += snprintf(j->log + pos, sizeof(j->log) - pos, "| H'=%.2f F=(%.2f,%.2f)\n",
                            H, ft.mean_food_per[0], ft.mean_food_per[1]);
        } else {
            pos += snprintf(j->log + pos, sizeof(j->log) - pos, "| H'=%.2f F=%.2f\n",
                            H, ft.mean_food_per[0]);
        }
    }
    if (j->ppm_end[0]) sim_write_ppm(w, j->ppm_end);
    sim_destroy(w);
    return NULL;
}

int main(void) {
    printf("=== EXPERIMENT 4: Multi-Species Coexistence vs Competitive Exclusion & Trophic Predation (15,000 steps) ===\n\n");

    Job jobs[8];
    memset(jobs, 0, sizeof(jobs));

    // --- Job 0: 4A Competitive Exclusion Control (Medusa vs Manta on 1 shared food F0) ---
    {
        SimParams p = base_multi(256, 4, 2, 1);
        add_C2_top1_kernels(&p, 0);
        add_C2_top2_kernels(&p, 2);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f, 0.0f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {1.0f, 0.0f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        snprintf(jobs[0].name, 64, "4A CTRL: Medusa vs Manta (1 Shared Food)");
        jobs[0].params = p; jobs[0].seed_counts[0] = 6; jobs[0].seed_counts[1] = 6; jobs[0].total_steps = 15000;
        snprintf(jobs[0].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4A_ctrl_med_manta.ppm");
    }

    // --- Job 1: 4B Competitive Exclusion Control (Medusa vs Comet on 1 shared food F0) ---
    {
        SimParams p = base_multi(256, 4, 2, 1);
        add_C2_top1_kernels(&p, 0);
        add_C2_top4_kernels(&p, 2);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f, 0.0f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 10.3752f, 4.9292f, 2.1547f, {1.0f, 0.0f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        snprintf(jobs[1].name, 64, "4B CTRL: Medusa vs Comet (1 Shared Food)");
        jobs[1].params = p; jobs[1].seed_counts[0] = 6; jobs[1].seed_counts[1] = 6; jobs[1].total_steps = 15000;
        snprintf(jobs[1].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4B_ctrl_med_comet.ppm");
    }

    // --- Job 2: 4C Overlapping Dual-Resource Niche (Medusa 85/15 vs Manta 15/85) ---
    {
        SimParams p = base_multi(256, 4, 2, 2);
        add_C2_top1_kernels(&p, 0);
        add_C2_top2_kernels(&p, 2);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {0.85f, 0.15f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0.15f, 0.85f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        snprintf(jobs[2].name, 64, "4C NICHE: Medusa vs Manta (85/15 Dual Food)");
        jobs[2].params = p; jobs[2].seed_counts[0] = 6; jobs[2].seed_counts[1] = 6; jobs[2].total_steps = 15000;
        snprintf(jobs[2].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4C_niche_med_manta.ppm");
    }

    // --- Job 3: 4D Overlapping Dual-Resource Niche (Medusa 85/15 vs Comet 15/85) ---
    {
        SimParams p = base_multi(256, 4, 2, 2);
        add_C2_top1_kernels(&p, 0);
        add_C2_top4_kernels(&p, 2);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {0.85f, 0.15f}, {0,0}, 0.076f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 10.3752f, 4.9292f, 2.1547f, {0.15f, 0.85f}, {0,0}, 0.084f, 0.026f, 1.5f, 0.22f, -1, 0,0,0};
        snprintf(jobs[3].name, 64, "4D NICHE: Medusa vs Comet (85/15 Dual Food)");
        jobs[3].params = p; jobs[3].seed_counts[0] = 6; jobs[3].seed_counts[1] = 6; jobs[3].total_steps = 15000;
        snprintf(jobs[3].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4D_niche_med_comet.ppm");
    }

    // --- Job 4: 4E Trophic Predator-Prey A (Medusa Grazer vs Manta Obligate Hunter, mild drain) ---
    {
        SimParams p = base_multi(256, 4, 2, 1);
        p.food_regen = 0.007f; // richer algae to support trophic pyramid!
        add_C2_top1_kernels(&p, 0);
        add_C2_top2_kernels(&p, 2);
        add_trophic_kernels(&p, 0, 2, 0.35f, -0.25f);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f, 0.0f}, {0,0}, 0.082f, 0.024f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0.0f, 0.0f}, {0,0}, 0.000f, 0.014f, 1.5f, 0.22f,  0, 0.14f, 0.10f, 0.12f};
        snprintf(jobs[4].name, 64, "4E PRED-PREY A: Medusa + Manta Hunter (mild)");
        jobs[4].params = p; jobs[4].seed_counts[0] = 10; jobs[4].seed_counts[1] = 4; jobs[4].total_steps = 15000;
        snprintf(jobs[4].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4E_pred_A.ppm");
    }

    // --- Job 5: 4F Trophic Predator-Prey B (Medusa Grazer vs Manta Obligate Hunter, stronger) ---
    {
        SimParams p = base_multi(256, 4, 2, 1);
        p.food_regen = 0.008f;
        add_C2_top1_kernels(&p, 0);
        add_C2_top2_kernels(&p, 2);
        add_trophic_kernels(&p, 0, 2, 0.45f, -0.30f);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f, 0.0f}, {0,0}, 0.086f, 0.024f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0.0f, 0.0f}, {0,0}, 0.000f, 0.011f, 1.5f, 0.22f,  0, 0.18f, 0.14f, 0.10f};
        snprintf(jobs[5].name, 64, "4F PRED-PREY B: Medusa + Manta Hunter (strong)");
        jobs[5].params = p; jobs[5].seed_counts[0] = 10; jobs[5].seed_counts[1] = 4; jobs[5].total_steps = 15000;
        snprintf(jobs[5].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4F_pred_B.ppm");
    }

    // --- Job 6: 4G Omnivore / Facultative Hunter (Medusa + Manta eating minor algae + hunting Medusa!) ---
    {
        SimParams p = base_multi(256, 4, 2, 1);
        p.food_regen = 0.007f;
        add_C2_top1_kernels(&p, 0);
        add_C2_top2_kernels(&p, 2);
        add_trophic_kernels(&p, 0, 2, 0.40f, -0.25f);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f, 0.0f}, {0,0}, 0.082f, 0.024f, 1.5f, 0.22f, -1, 0,0,0};
        // Manta can barely survive on algae alone (0.020 < decay 0.022) so MUST hunt Medusae to grow & fission!
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0.25f, 0.0f}, {0,0}, 0.070f, 0.022f, 1.5f, 0.22f,  0, 0.16f, 0.12f, 0.10f};
        snprintf(jobs[6].name, 64, "4G TROPHIC C: Medusa + Facultative Manta Hunter");
        jobs[6].params = p; jobs[6].seed_counts[0] = 10; jobs[6].seed_counts[1] = 4; jobs[6].total_steps = 15000;
        snprintf(jobs[6].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4G_pred_C.ppm");
    }

    // --- Job 7: 4H 3-Species Food Web (6 channels! Medusa(F0) + Comet(F1) + Manta Hunter(Prey=Medusa)!) ---
    {
        SimParams p = base_multi(256, 6, 3, 2);
        p.food_regen = 0.007f;
        add_C2_top1_kernels(&p, 0);
        add_C2_top4_kernels(&p, 2);
        add_C2_top2_kernels(&p, 4);
        add_trophic_kernels(&p, 0, 4, 0.40f, -0.25f);
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {0.85f, 0.15f}, {0,0}, 0.082f, 0.024f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[1] = (SpeciesSpec){2, 2, 10.3752f, 4.9292f, 2.1547f, {0.15f, 0.85f}, {0,0}, 0.086f, 0.025f, 1.5f, 0.22f, -1, 0,0,0};
        p.species[2] = (SpeciesSpec){4, 2, 20.5956f, 11.7793f, 1.9112f, {0.20f, 0.10f}, {0,0}, 0.065f, 0.021f, 1.5f, 0.22f,  0, 0.17f, 0.12f, 0.10f};
        snprintf(jobs[7].name, 64, "4H 3-SPECIES WEB: Medusa + Comet + Manta Hunter");
        jobs[7].params = p; jobs[7].seed_counts[0] = 8; jobs[7].seed_counts[1] = 6; jobs[7].seed_counts[2] = 4; jobs[7].total_steps = 15000;
        snprintf(jobs[7].ppm_end, 256, "/Users/aosman/alife-campaign/results/coex_4H_3sp_web.ppm");
    }

    // Run with a gentle cap of 3 concurrent threads to keep CPU cool and fans quiet
    const int MAX_THREADS = 3;
    for (int i = 0; i < 8; i++) jobs[i].total_steps = 10000;
    for (int base = 0; base < 8; base += MAX_THREADS) {
        int batch = (base + MAX_THREADS <= 8) ? MAX_THREADS : (8 - base);
        pthread_t th[3];
        for (int k = 0; k < batch; k++) pthread_create(&th[k], NULL, worker, &jobs[base + k]);
        for (int k = 0; k < batch; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    return 0;
}
