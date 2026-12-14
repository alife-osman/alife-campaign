#include "../src/evo_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static EvoParams make_base_evo(int N, MixMode mm, bool dual_food) {
    EvoParams ep;
    memset(&ep, 0, sizeof(ep));
    SimParams *p = &ep.base;
    p->N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p->log2N = l2;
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

    p->enable_food = true;
    p->n_foods = dual_food ? 2 : 1;
    p->food_regen = 0.005f; p->food_diff = 0.015f; p->food_uptake = 0.14f;
    p->meta_gain = dual_food ? 0.095f : 0.076f;
    p->meta_decay = dual_food ? 0.025f : 0.026f;
    p->allee_M0 = 0.22f; p->food_circ_radius = 9.0f; p->homeo_power = 1.5f; p->max_local_mass = 6.0f;

    ep.evolve_drive = false;
    ep.evolve_niche = dual_food;
    ep.niche_alpha = 1.7f;
    ep.mut_prob = 0.35f;
    ep.mut_sigma = 0.09f;
    ep.mut_radius = 9.0f;
    ep.mix_mode = mm;
    return ep;
}

typedef struct {
    int n_bodies;
    int pure_low;   // body_mean < 0.25 && body_sd < 0.18
    int pure_high;  // body_mean > 0.75 && body_sd < 0.18
    int generalist; // 0.30 <= body_mean <= 0.70 && body_sd < 0.18
    int chimera;    // body_sd >= 0.20
    float mean_intra_sd;
    float fst;      // Var_between / Var_total (organism-level heritability/purity!)
} BodyPurity;

static BodyPurity analyze_body_purity(EvoWorld *ew, int gene_idx) {
    BodyPurity bp;
    memset(&bp, 0, sizeof(bp));
    SimWorld *w = ew->w;
    int N = w->p.N, total = N * N, mask = N - 1;
    int *vis = calloc(total, sizeof(int));
    int *q = malloc(total * sizeof(int));

    double grand_m = 0, grand_g = 0, grand_g2 = 0;
    double between_ss = 0, within_ss = 0, sum_intra_sd = 0;

    // First pass: grand mean
    for (int i = 0; i < total; i++) {
        float m = w->A[0][i] + w->A[1][i];
        if (m > 0.08f) {
            float g = ew->G[gene_idx][i];
            grand_m += m; grand_g += m * g; grand_g2 += m * g * g;
        }
    }
    double gbar = grand_m > 1e-6 ? grand_g / grand_m : 0.5;

    for (int start = 0; start < total; start++) {
        float m0 = w->A[0][start] + w->A[1][start];
        if (vis[start] || m0 <= 0.08f) continue;
        int qh = 0, qt = 0;
        q[qt++] = start; vis[start] = 1;
        double bm = 0, bg = 0, bg2 = 0;
        while (qh < qt) {
            int idx = q[qh++];
            int y = idx / N, x = idx - y * N;
            float m = w->A[0][idx] + w->A[1][idx];
            float g = ew->G[gene_idx][idx];
            bm += m; bg += m * g; bg2 += m * g * g;
            for (int dy = -1; dy <= 1; dy++) {
                int ny = (y + dy) & mask;
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = (x + dx) & mask;
                    int nidx = ny * N + nx;
                    if (!vis[nidx] && (w->A[0][nidx] + w->A[1][nidx]) > 0.08f) {
                        vis[nidx] = 1; q[qt++] = nidx;
                    }
                }
            }
        }
        if (bm < 8.0) continue;
        double bmean = bg / bm;
        double bvar = fmax(0.0, bg2 / bm - bmean * bmean);
        double bsd = sqrt(bvar);
        bp.n_bodies++;
        sum_intra_sd += bsd;
        between_ss += bm * (bmean - gbar) * (bmean - gbar);
        within_ss += bm * bvar;

        if (bsd >= 0.20) bp.chimera++;
        else if (bmean < 0.25) bp.pure_low++;
        else if (bmean > 0.75) bp.pure_high++;
        else if (bmean >= 0.30 && bmean <= 0.70) bp.generalist++;
    }

    if (bp.n_bodies > 0) bp.mean_intra_sd = (float)(sum_intra_sd / bp.n_bodies);
    double tot_ss = between_ss + within_ss;
    bp.fst = tot_ss > 1e-9 ? (float)(between_ss / tot_ss) : 0.0f;

    free(vis); free(q);
    return bp;
}

// =========================================================================
// Part 1: Direct Heredity & Minority-Tag Audit (Answering Claude's 4 Tests)
// =========================================================================
static void run_heredity_audit(void) {
    printf("=== PART 1: Passive-Tag Heredity & Neutrality Audit (MIX_AVERAGE vs MIX_WTA vs MIX_STOCHASTIC) ===\n");
    const char *names[3] = {"MIX_AVERAGE   ", "MIX_WTA       ", "MIX_STOCHASTIC"};

    // Test 1A: 10% Minority Tag Survival inside ONE solo swimmer (6 trials x 800 steps, zero mutation)
    printf("\n--- Test 1A: 10%% Minority Tag Survival inside 1 Solo Swimmer (6 trials, 800 steps, 0 mut) ---\n");
    for (int m = 0; m < 3; m++) {
        double sum_init = 0, sum_end = 0;
        int survived = 0;
        for (int tr = 0; tr < 6; tr++) {
            EvoParams ep = make_base_evo(128, (MixMode)m, false);
            ep.base.enable_food = false;
            ep.mut_prob = 0.0f;
            EvoWorld *ew = evo_create(&ep, 3001u + tr * 137u);
            evo_seed_ancestor(ew, 1, 0.0f, 0.0f, 0.0f);
            for (int s = 0; s < 140; s++) evo_step(ew);

            // Find creature centroid & tag pixels on one edge (~10-15% of body mass) with g2 = 1.0
            FrameTelemetry ft;
            sim_analyze(ew->w, 0.08f, 8.0f, &ft, false);
            float cx = ft.count > 0 ? ft.items[0].cx : 64.0f;
            double tm = 0, tag_m = 0;
            for (int y = 0; y < 128; y++) {
                for (int x = 0; x < 128; x++) {
                    int idx = y * 128 + x;
                    float mv = ew->w->A[0][idx] + ew->w->A[1][idx];
                    if (mv <= 0.05f) continue;
                    tm += mv;
                    float dx = (float)x - cx;
                    if (dx > 64) dx -= 128; if (dx < -64) dx += 128;
                    if (dx > 4.2f) { ew->G[2][idx] = 1.0f; tag_m += mv; }
                    else ew->G[2][idx] = 0.0f;
                }
            }
            double init_frac = tm > 1e-6 ? tag_m / tm : 0.0;
            for (int s = 0; s < 800; s++) evo_step(ew);
            double end_tm = 0, end_tag = 0;
            for (int i = 0; i < 128 * 128; i++) {
                float mv = ew->w->A[0][i] + ew->w->A[1][i];
                if (mv > 0.05f) { end_tm += mv; end_tag += mv * ew->G[2][i]; }
            }
            double end_frac = end_tm > 1e-6 ? end_tag / end_tm : 0.0;
            sum_init += init_frac; sum_end += end_frac;
            if (end_frac > 0.01) survived++;
            evo_destroy(ew);
        }
        printf("  %s | init_tag=%.1f%% -> end_tag@800=%.1f%% | survived(>1%%)=%d/6\n",
               names[m], 100.0 * sum_init / 6.0, 100.0 * sum_end / 6.0, survived);
    }

    // Test 1B: Whole-Body Tag Purity in a 16-Swimmer Colliding Crowd (2000 steps, 0 mutation)
    printf("\n--- Test 1B: Whole-Body Neutral Tag Purity in 16-Swimmer Crowd (2000 steps, 0 mut) ---\n");
    for (int m = 0; m < 3; m++) {
        EvoParams ep = make_base_evo(256, (MixMode)m, false);
        ep.base.enable_food = false;
        ep.mut_prob = 0.0f;
        EvoWorld *ew = evo_create(&ep, 4444u);
        evo_seed_ancestor(ew, 16, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < 120; s++) evo_step(ew);
        // Tag left half of ocean (8 bodies) with 0.0 and right half (8 bodies) with 1.0
        double tm0 = 0, g0sum = 0;
        for (int y = 0; y < 256; y++) {
            for (int x = 0; x < 256; x++) {
                int idx = y * 256 + x;
                ew->G[2][idx] = (x >= 128) ? 1.0f : 0.0f;
                float mv = ew->w->A[0][idx] + ew->w->A[1][idx];
                if (mv > 0.05f) { tm0 += mv; g0sum += mv * ew->G[2][idx]; }
            }
        }
        for (int s = 0; s < 2000; s++) evo_step(ew);
        BodyPurity bp = analyze_body_purity(ew, 2);
        EvoStats st; evo_analyze(ew, &st, false);
        printf("  %s | mean=%.3f (init=%.3f) | n=%2d: pure0=%2d pure1=%2d mid=%2d chimera=%2d | intra_sd=%.3f F_ST=%.3f\n",
               names[m], st.mean[2], tm0 > 0 ? g0sum / tm0 : 0, bp.n_bodies,
               bp.pure_low, bp.pure_high, bp.generalist, bp.chimera, bp.mean_intra_sd, bp.fst);
        evo_destroy(ew);
    }
    printf("\n");
    fflush(stdout);
}

// =========================================================================
// Part 2: Sympatric Speciation under UNBIASED Plantec Stochastic Mixing!
// =========================================================================
typedef struct {
    char name[64];
    EvoParams ep;
    unsigned int seed;
    int steps;
    char ppm[256];
    char log[1024];
} StochJob;

static void *stoch_worker(void *arg) {
    StochJob *j = (StochJob *)arg;
    EvoParams ep = j->ep;
    ep.base.enable_food = false;
    EvoWorld *ew = evo_create(&ep, j->seed);
    evo_seed_ancestor(ew, 12, 0.5f, 0.5f, 0.5f);
    for (int s = 0; s < 100; s++) evo_step(ew);
    ew->w->p.enable_food = true;

    EvoStats st;
    for (int s = 1; s <= j->steps; s++) {
        evo_step(ew);
        if (s == j->steps - 15) evo_analyze(ew, &st, true);
    }
    evo_analyze(ew, &st, true);
    BodyPurity bp_niche = analyze_body_purity(ew, 1);
    BodyPurity bp_neut  = analyze_body_purity(ew, 2);
    if (j->ppm[0]) evo_write_ppm(ew, 1, j->ppm);

    snprintf(j->log, sizeof(j->log),
             "  %-24s | PIX NICHE=%4.1f/%4.1f/%4.1f (sd=%.2f) NEUT=%4.1f/%4.1f/%4.1f (sd=%.2f)\n"
             "                           | BODY(n=%2d): pureAmb=%2d pureVio=%2d gen=%2d chim=%2d | intra_sd=%.2f F_ST=%.2f (neut F_ST=%.2f)",
             j->name,
             st.frac_low[1]*100, st.frac_mid[1]*100, st.frac_high[1]*100, st.sd[1],
             st.frac_low[2]*100, st.frac_mid[2]*100, st.frac_high[2]*100, st.sd[2],
             bp_niche.n_bodies, bp_niche.pure_low, bp_niche.pure_high, bp_niche.generalist, bp_niche.chimera,
             bp_niche.mean_intra_sd, bp_niche.fst, bp_neut.fst);
    evo_destroy(ew);
    return NULL;
}

int main(void) {
    run_heredity_audit();

    printf("=== PART 2: Sympatric Speciation under UNBIASED Plantec Stochastic Sampling (18,000 steps, 3 threads) ===\n");
    StochJob jobs[6];
    memset(jobs, 0, sizeof(jobs));

    // 3 Dual-Resource Stochastic Speciation seeds
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "STOCH_SPEC seed=%d", i + 1);
        jobs[i].ep = make_base_evo(256, MIX_STOCHASTIC, true);
        jobs[i].seed = 61001u + i * 7331u;
        jobs[i].steps = 18000;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/evo5c_stoch_spec1.ppm");
    }
    // 1 WTA Speciation seed (for exact body-purity & chimera comparison!)
    snprintf(jobs[3].name, 64, "WTA_SPEC   seed=1");
    jobs[3].ep = make_base_evo(256, MIX_WTA, true);
    jobs[3].seed = 71001u;
    jobs[3].steps = 18000;

    // 2 Single-Resource Stochastic Null Controls
    for (int i = 0; i < 2; i++) {
        int idx = 4 + i;
        snprintf(jobs[idx].name, 64, "STOCH_CTRL1F seed=%d", i + 1);
        jobs[idx].ep = make_base_evo(256, MIX_STOCHASTIC, false);
        jobs[idx].seed = 88001u + i * 7331u;
        jobs[idx].steps = 18000;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/evo5c_stoch_ctrl.ppm");
    }

    // Strictly capped at 3 threads!
    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, stoch_worker, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    return 0;
}
