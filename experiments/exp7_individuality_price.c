#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

typedef struct {
    int n_bodies, pure_low, pure_high, generalist, chimera;
    float mean_intra_sd, fst;
} BodyPurity;

static BodyPurity analyze_body_purity(EvoWorld *ew, int gene_idx) {
    BodyPurity bp; memset(&bp, 0, sizeof(bp));
    SimWorld *w = ew->w;
    int N = w->p.N, total = N * N, mask = N - 1;
    int *vis = calloc(total, sizeof(int));
    int *q = malloc(total * sizeof(int));
    double grand_m = 0, grand_g = 0, between_ss = 0, within_ss = 0, sum_sd = 0;
    for (int i = 0; i < total; i++) {
        float m = w->A[0][i] + w->A[1][i];
        if (m > 0.08f) { grand_m += m; grand_g += m * ew->G[gene_idx][i]; }
    }
    double gbar = grand_m > 1e-6 ? grand_g / grand_m : 0.5;
    for (int start = 0; start < total; start++) {
        if (vis[start] || (w->A[0][start] + w->A[1][start]) <= 0.08f) continue;
        int qh = 0, qt = 0; q[qt++] = start; vis[start] = 1;
        double bm = 0, bg = 0, bg2 = 0;
        while (qh < qt) {
            int idx = q[qh++]; int y = idx / N, x = idx - y * N;
            float m = w->A[0][idx] + w->A[1][idx], g = ew->G[gene_idx][idx];
            bm += m; bg += m * g; bg2 += m * g * g;
            for (int dy = -1; dy <= 1; dy++) {
                int ny = (y + dy) & mask;
                for (int dx = -1; dx <= 1; dx++) {
                    if (!dx && !dy) continue;
                    int nidx = ny * N + ((x + dx) & mask);
                    if (!vis[nidx] && (w->A[0][nidx] + w->A[1][nidx]) > 0.08f) { vis[nidx] = 1; q[qt++] = nidx; }
                }
            }
        }
        if (bm < 8.0) continue;
        double bmean = bg / bm, bvar = fmax(0.0, bg2 / bm - bmean * bmean), bsd = sqrt(bvar);
        bp.n_bodies++; sum_sd += bsd;
        between_ss += bm * (bmean - gbar) * (bmean - gbar);
        within_ss += bm * bvar;
        if (bsd >= 0.20) bp.chimera++;
        else if (bmean < 0.25) bp.pure_low++;
        else if (bmean > 0.75) bp.pure_high++;
        else if (bmean >= 0.30 && bmean <= 0.70) bp.generalist++;
    }
    if (bp.n_bodies > 0) bp.mean_intra_sd = (float)(sum_sd / bp.n_bodies);
    double tot = between_ss + within_ss;
    bp.fst = tot > 1e-9 ? (float)(between_ss / tot) : 0.0f;
    free(vis); free(q);
    return bp;
}

static EvoParams make_medusa_evo(float allo_rep, bool dual_food, bool sparse_mot) {
    EvoParams ep; memset(&ep, 0, sizeof(ep));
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

    p->enable_food = true; p->n_foods = dual_food ? 2 : 1;
    p->food_diff = 0.015f;
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    if (sparse_mot) {
        // Exact 6A SPARSE_UP parameters!
        p->food_regen = 0.0028f; p->food_uptake = 0.18f;
        p->meta_gain = 0.080f; p->meta_decay = 0.025f;
        ep.evolve_drive = true; ep.drive_scale_rep = true;
        ep.drive_flow_min = 0.8f; ep.drive_flow_max = 26.0f;
        ep.drive_cost = 0.002f;
    } else {
        // Exact 5C Speciation parameters!
        p->food_regen = 0.005f; p->food_uptake = 0.14f;
        p->meta_gain = 0.095f; p->meta_decay = 0.025f;
        ep.evolve_niche = dual_food; ep.niche_alpha = 1.7f;
    }
    ep.mut_prob = 0.35f; ep.mut_sigma = 0.09f; ep.mut_radius = 9.0f;
    ep.mix_mode = MIX_STOCHASTIC;
    ep.allo_rep = allo_rep;
    ep.allo_mut_sigma = 0.18f; // polymorphic MHC surface identity diverges freely
    return ep;
}

typedef struct {
    char name[64];
    EvoParams ep;
    unsigned int seed;
    float init_g0, init_g1, init_g2;
    bool is_spec;
    char ppm[256];
    char log[1024];
} Job7;

static void *worker7(void *arg) {
    Job7 *j = (Job7 *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    evo_seed_ancestor(ew, 12, j->init_g0, j->init_g1, j->init_g2);
    for (int s = 0; s < 100; s++) evo_step(ew);
    ew->w->p.enable_food = true;

    for (int s = 1; s <= 18000; s++) evo_step(ew);
    EvoStats st; evo_analyze(ew, &st, false);
    if (j->is_spec) {
        BodyPurity bp_n = analyze_body_purity(ew, 1);
        BodyPurity bp_nt = analyze_body_purity(ew, 2);
        if (j->ppm[0]) evo_write_ppm(ew, 1, j->ppm);
        snprintf(j->log, sizeof(j->log),
                 "  %-20s | PIX NICHE=%4.1f/%4.1f/%4.1f (sd=%.2f) NEUT=%4.1f/%4.1f/%4.1f (sd=%.2f)\n"
                 "                       | BODY(n=%2d): pureAmb=%2d pureVio=%2d gen=%2d chim=%2d | F_ST=%.2f (neut F_ST=%.2f)",
                 j->name,
                 st.frac_low[1]*100, st.frac_mid[1]*100, st.frac_high[1]*100, st.sd[1],
                 st.frac_low[2]*100, st.frac_mid[2]*100, st.frac_high[2]*100, st.sd[2],
                 bp_n.n_bodies, bp_n.pure_low, bp_n.pure_high, bp_n.generalist, bp_n.chimera, bp_n.fst, bp_nt.fst);
    } else {
        BodyPurity bp_d = analyze_body_purity(ew, 0);
        BodyPurity bp_nt = analyze_body_purity(ew, 2);
        if (j->ppm[0]) evo_write_ppm(ew, 0, j->ppm);
        snprintf(j->log, sizeof(j->log),
                 "  %-20s | init=0.12 -> DRIVE=%.3f (d=%+.3f) vs NEUT=%.3f (d=%+.3f) | diff=%+.3f | n=%2d F_ST=%.2f (neut=%.2f)",
                 j->name, st.mean[0], st.mean[0] - 0.12f, st.mean[2], st.mean[2] - 0.12f,
                 st.mean[0] - st.mean[2], bp_d.n_bodies, bp_d.fst, bp_nt.fst);
    }
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXP 7: Physical Allorecognition (Immune Membrane) & Price-Equation Test (MIX_STOCHASTIC) ===\n\n");

    // Part 1: Quick 2000-step passive neutral-tag F_ST audit (0 mut) comparing allo_rep = 0 vs 20 vs 45
    printf("--- PART 1: Passive Neutral-Tag Crowd Heredity (16 swimmers, 2000 steps, 0 mut) ---\n");
    float reps[3] = {0.0f, 80.0f, 160.0f};
    for (int r = 0; r < 3; r++) {
        EvoParams ep = make_medusa_evo(reps[r], false, false);
        ep.base.enable_food = false; ep.mut_prob = 0.0f;
        EvoWorld *ew = evo_create(&ep, 4444u);
        evo_seed_ancestor(ew, 16, 0.5f, 0.5f, 0.0f);
        for (int s = 0; s < 120; s++) evo_step(ew);
        // Left half: passive neutral tag g2=0.0, MHC=(0.1,0.1); Right half: g2=1.0, MHC=(0.9,0.9)
        for (int y = 0; y < 256; y++) for (int x = 0; x < 256; x++) {
            int idx = y * 256 + x;
            bool right = (x >= 128);
            ew->G[2][idx] = right ? 1.0f : 0.0f;
            ew->G[3][idx] = right ? 0.9f : 0.1f;
            ew->G[4][idx] = right ? 0.9f : 0.1f;
        }
        for (int s = 0; s < 2000; s++) evo_step(ew);
        BodyPurity bp = analyze_body_purity(ew, 2);
        printf("  allo_rep=%4.1f | n=%2d: pure0=%2d pure1=%2d chimera=%2d | intra_sd=%.3f | PASSIVE NEUT F_ST=%.3f\n",
               reps[r], bp.n_bodies, bp.pure_low, bp.pure_high, bp.chimera, bp.mean_intra_sd, bp.fst);
        fflush(stdout);
        evo_destroy(ew);
    }

    // Part 2 & 3: 6 jobs in 2 batches of 3 threads (18,000 steps each)
    printf("\n--- PART 2: Sympatric Speciation WITH Long-Range Physical Allorecognition (allo_rep=140, 18k steps) ---\n");
    Job7 jobs[6]; memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "ALLO_SPEC   s=%d", i + 1);
        jobs[i].ep = make_medusa_evo(140.0f, true, false);
        jobs[i].seed = 77001u + i * 7331u;
        jobs[i].init_g0 = 0.5f; jobs[i].init_g1 = 0.5f; jobs[i].init_g2 = 0.5f;
        jobs[i].is_spec = true;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/evo7_allo_spec1.ppm");
    }
    for (int i = 0; i < 3; i++) {
        int idx = 3 + i;
        snprintf(jobs[idx].name, 64, "ALLO_MOT_UP s=%d", i + 1);
        jobs[idx].ep = make_medusa_evo(140.0f, false, true);
        jobs[idx].seed = 87001u + i * 7331u;
        jobs[idx].init_g0 = 0.12f; jobs[idx].init_g1 = 0.5f; jobs[idx].init_g2 = 0.12f;
        jobs[idx].is_spec = false;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/evo7_allo_mot1.ppm");
    }

    for (int base = 0; base < 6; base += 3) {
        if (base == 3) printf("\n--- PART 3: Body-Level Upward Motility (6A SPARSE_UP) WITH Allorecognition (allo_rep=45, 18k steps) ---\n");
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, worker7, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    return 0;
}
