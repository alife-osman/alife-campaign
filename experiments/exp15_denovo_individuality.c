#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

// =========================================================================
// EXP 15: De Novo Emergence of Biological Individuality from a Continuous,
//         Poorly Individuated Substrate (s_init = 0.00, p_init = 0.00)
//
// Core Research Question:
//   Can natural selection produce increasingly well-defined biological
//   individuals from an initially continuous, freely merging substrate
//   (s = 0.00 everywhere) — and does de novo predation drive this transition?
//
// 3 x 2 Factorial Design (all laws satisfy exact Newton's 3rd Law & equal at s=1):
//   Repulsion Laws:
//     SHELL_PROD   : w_ij = s_i * s_j              (zero invasion slope at s=0!)
//     SHELL_SUMSQ  : w_ij = 1/2 * (s_i^2 + s_j^2)  (quadratic invasion at s=0, 0.50 floor!)
//     SHELL_SUMLIN : w_ij = 1/2 * (s_i + s_j)      (linear invasion slope at s=0, 0.50 floor!)
//   Ecology:
//     lamEat = 0.00 : Predator-free control (does anti-fusion alone drive individuality?)
//     lamEat = 2.85 : De novo predation (p starts at 0.00; does predation drive individuality?)
//
// Exact Individuality Measurements (not just gene s!):
//   1. Gene s (overall, s_H, s_C) vs matched boundary neutral control neut0 (both init 0.00!)
//   2. Body discreteness: connected body count N, mean mass M/N, giant-clump mass fraction (>350 mass)
//   3. Standardized 1,000-step Passive-Lineage Purity & Leakage Probe on cloned live snapshots:
//      - Tags every live connected component at checkpoint t with a unique passive ID (1..K)
//      - Advances 1,000 steps with exact current evolved s field (zero mutation, zero physical effect)
//      - Measures mass-weighted Purity (majority lineage fraction per body), Foreign% = 1 - Purity,
//        and instantaneous mixing rate Leak/1k = -ln(Purity)!
// =========================================================================

#define N_G15 10
#define G_H01   0
#define G_H10   1
#define G_THETA 2
#define G_REP   3
#define G_PRED  4
#define G_SHELL 5
#define G_SEEKH 6
#define G_SEEKC 7
#define G_NEUT0 8 // matched boundary neutral control (init 0.00, same as s and p!)
#define G_NEUTM 9 // matched interior neutral control (init 0.50)

#define SHELL_PROD   0
#define SHELL_SUMSQ  1
#define SHELL_SUMLIN 2

static const char *SHELL_NAME[3] = {"PROD  ", "SUMSQ ", "SUMLIN"};

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float reflect01(float x) {
    if (x < 0.0f) x = -x;
    if (x > 1.0f) x = 2.0f - x;
    return clampf(x, 0.0f, 1.0f);
}
static inline float rand01(unsigned int *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static float randn(unsigned int *s) {
    return sqrtf(-2.0f * logf(rand01(s) + 1e-7f)) * cosf(6.2831853f * rand01(s));
}
static inline float map_h01(float g)   { return 0.85f + 0.65f * g; }
static inline float map_h10(float g)   { return 0.75f + 0.60f * g; }
static inline float map_theta(float g) { return 1.15f + 1.30f * g; }
static inline float map_rep(float g)   { return 6.50f + 10.0f * g; }

static const float GENE_INIT[N_G15] = {
    0.64523f, // g_h01
    0.38367f, // g_h10
    0.52708f, // g_theta
    0.34429f, // g_rep
    0.00000f, // g_pred  -> 100% pure herbivore
    0.00000f, // g_shell -> 0.00 = ZERO MEMBRANE (continuous unindividuated substrate!)
    0.50000f, // g_seekH -> blind
    0.50000f, // g_seekC -> blind
    0.00000f, // g_neut0 -> matched boundary neutral control (init 0.00!)
    0.50000f  // g_neutM -> matched interior neutral control (init 0.50)
};

static void sobel_grad(const float *F, float *gx, float *gy, int N) {
    int mask = N - 1;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = F + ym * N, *rc = F + y * N, *rp = F + yp * N;
        float *ogx = gx + y * N, *ogy = gy + y * N;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            ogx[x] = ((rm[xp] + 2.0f * rc[xp] + rp[xp]) - (rm[xm] + 2.0f * rc[xm] + rp[xm])) * 0.125f;
            ogy[x] = ((rp[xm] + 2.0f * rp[x] + rp[xp]) - (rm[xm] + 2.0f * rm[x] + rm[xp])) * 0.125f;
        }
    }
}

static inline void box_w1d(float p, float s, int *i0, float *w, int *cnt) {
    int lo = (int)floorf(p - s + 0.5f), hi = (int)floorf(p + s + 0.5f);
    float inv2s = 1.0f / (2.0f * s);
    *i0 = lo; int k = 0;
    for (int i = lo; i <= hi && k < 5; i++) {
        float ov = fminf(p + s, (float)i + 0.5f) - fmaxf(p - s, (float)i - 0.5f);
        w[k++] = ov > 0.0f ? ov * inv2s : 0.0f;
    }
    *cnt = k;
}

static void fft_conv(SimWorld *w, const float *src, const float *kr, const float *ki, float *dst) {
    int tot = w->p.N * w->p.N;
    float inv = 1.0f / (float)tot;
    memcpy(w->tmp_re, src, tot * 4);
    memset(w->tmp_im, 0, tot * 4);
    DSPSplitComplex b = { w->tmp_re, w->tmp_im }, k = { (float *)kr, (float *)ki };
    vDSP_fft2d_zip(w->fft_setup, &b, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&b, 1, &k, 1, &b, 1, tot, 1);
    vDSP_fft2d_zip(w->fft_setup, &b, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < tot; i++) dst[i] = fmaxf(0.0f, w->tmp_re[i] * inv);
}

static const int CDX[12] = {-1, 1, 0, 0, -1, -1, 1, 1, -2, 2, 0, 0};
static const int CDY[12] = { 0, 0,-1, 1, -1,  1,-1, 1,  0, 0,-2, 2};
static const float CW[12] = {
    0.11456f, 0.11456f, 0.11456f, 0.11456f,
    0.08914f, 0.08914f, 0.08914f, 0.08914f,
    0.04630f, 0.04630f, 0.04630f, 0.04630f
};

typedef struct {
    int N;
    int shell_mode;
    float food_regen;
    float lambda_eat;
    float c_halo;
    float graze_alpha;
    float mu_W;
    float mut_prob;
    unsigned int seed;
} Cfg15;

typedef struct {
    Cfg15 cfg;
    SimWorld *w;
    float *G[N_G15], *G_next[N_G15];
    float *A_bar[2], *Fx[2], *Fy[2], *M_post;
    int *winner;
    // Optional passive lineage tag for exact 1,000-step purity/leakage probe
    int *tag, *tag_next;
    int track_tags;
    // Autotoxic waste W
    float *W, *KW_diff;
    // Shell plateau
    float *Kp_re, *Kp_im;
    float *sM_buf, *p_blr, *p_gx, *p_gy;
    float *pM_blr, *pM_gx, *pM_gy;
    // Predation
    float *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    // Sensory ring
    float *Kring_re, *Kring_im, *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    // BFS mutation scratch
    int *bfs_vis, *bfs_q;
    int bfs_stamp;
    // Physics constants
    float meta_gain, meta_decay, food_uptake, min_dp, pred_eff, pred_sat;
    float r_halo, sense_gain, eps_W, lam_W, D_W, mut_sigma;
    double audit_loss, audit_gain;
    int step_count;
    unsigned int rng;
} World15;

static World15 *w15_alloc(const Cfg15 *cfg) {
    World15 *ow = calloc(1, sizeof(World15));
    ow->cfg = *cfg;
    ow->rng = cfg->seed;
    ow->meta_gain   = 0.042f;
    ow->meta_decay  = 0.0075f;
    ow->food_uptake = 0.10f;
    ow->min_dp      = 0.03f;
    ow->pred_eff    = 0.70f;
    ow->pred_sat    = 0.095f;
    ow->r_halo      = 15.0f;
    ow->sense_gain  = 5.5f;
    ow->eps_W       = 1.0f;
    ow->lam_W       = 0.0100f;
    ow->D_W         = 0.42f;
    ow->mut_sigma   = 0.09f;

    SimParams p; memset(&p, 0, sizeof(p));
    p.N = cfg->N; int l2 = 0, t = cfg->N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.K_count = 4; p.R = 13.0f; p.dt = 0.25f; p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f; p.n_steric = 2.0f; p.flow_scale = 22.5024f; p.rep_scale = 9.9429f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = false; p.n_foods = 1;
    p.food_regen = cfg->food_regen; p.food_diff = 0.015f; p.food_uptake = ow->food_uptake;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 1;
    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p.kernels, med, sizeof(med));
    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1,0}, {0,0},
        ow->meta_gain, ow->meta_decay, 1.5f, 0.22f, -1, 0, 0, 0, false, 0, 0, 0};

    ow->w = sim_create(&p);
    int N = cfg->N, tot = N * N;
    for (int g = 0; g < N_G15; g++) {
        ow->G[g] = malloc(tot * 4); ow->G_next[g] = malloc(tot * 4);
        for (int i = 0; i < tot; i++) ow->G[g][i] = GENE_INIT[g];
    }
    for (int c = 0; c < 2; c++) {
        ow->A_bar[c] = malloc(tot * 4); ow->Fx[c] = malloc(tot * 4); ow->Fy[c] = malloc(tot * 4);
    }
    ow->M_post = malloc(tot * 4); ow->winner = malloc(tot * sizeof(int));
    ow->tag = calloc(tot, sizeof(int)); ow->tag_next = calloc(tot, sizeof(int));
    ow->W = calloc(tot, 4); ow->KW_diff = malloc(tot * 4);
    ow->Kp_re = calloc(tot, 4); ow->Kp_im = calloc(tot, 4);
    ow->sM_buf = malloc(tot * 4); ow->p_blr = malloc(tot * 4); ow->p_gx = malloc(tot * 4); ow->p_gy = malloc(tot * 4);
    ow->pM_blr = malloc(tot * 4); ow->pM_gx = malloc(tot * 4); ow->pM_gy = malloc(tot * 4);
    ow->eat_loss = malloc(tot * 4); ow->eat_gain = malloc(tot * 4);
    ow->eat_in_raw = malloc(tot * 4); ow->eat_sc_in = malloc(tot * 4);
    ow->Kring_re = calloc(tot, 4); ow->Kring_im = calloc(tot, 4);
    ow->bufH = malloc(tot * 4); ow->bufC = malloc(tot * 4);
    ow->blrH = malloc(tot * 4); ow->blrC = malloc(tot * 4);
    ow->gxH = malloc(tot * 4); ow->gyH = malloc(tot * 4);
    ow->gxC = malloc(tot * 4); ow->gyC = malloc(tot * 4);
    ow->bfs_vis = calloc(tot, sizeof(int)); ow->bfs_q = malloc(tot * sizeof(int));
    ow->bfs_stamp = 1;

    float kscale = 6.283185307f / (float)N;
    for (int y = 0; y < N; y++) {
        int ky = (y <= N / 2) ? y : y - N; float kfy = (float)ky * kscale;
        for (int x = 0; x < N; x++) {
            int kx = (x <= N / 2) ? x : x - N; float kfx = (float)kx * kscale;
            ow->KW_diff[y * N + x] = expf(-p.dt * ow->D_W * (kfx * kfx + kfy * kfy));
        }
    }
    double ksum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N / 2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N / 2) ? x : x - N;
            float r = sqrtf((float)(dx * dx + dy * dy)) / ow->r_halo;
            float r4 = r * r * r * r;
            float v = (r4 < 25.0f) ? expf(-r4) : 0.0f;
            ow->Kp_re[y * N + x] = v; ksum += v;
        }
    }
    for (int i = 0; i < tot; i++) ow->Kp_re[i] /= (float)ksum;
    DSPSplitComplex kpb = { ow->Kp_re, ow->Kp_im };
    vDSP_fft2d_zip(ow->w->fft_setup, &kpb, 1, 0, p.log2N, p.log2N, FFT_FORWARD);

    double rsum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N / 2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N / 2) ? x : x - N;
            float dist = sqrtf((float)(dx * dx + dy * dy));
            float d = (dist - 18.0f) / 3.5f;
            float v = (dist >= 10.0f && dist <= 28.0f) ? expf(-0.5f * d * d) : 0.0f;
            ow->Kring_re[y * N + x] = v; rsum += v;
        }
    }
    for (int i = 0; i < tot; i++) ow->Kring_re[i] /= (float)rsum;
    DSPSplitComplex krb = { ow->Kring_re, ow->Kring_im };
    vDSP_fft2d_zip(ow->w->fft_setup, &krb, 1, 0, p.log2N, p.log2N, FFT_FORWARD);
    return ow;
}

static World15 *w15_create(const Cfg15 *cfg) {
    World15 *ow = w15_alloc(cfg);
    int N = cfg->N, tot = N * N;
    // Seed an initially continuous, poorly individuated substrate (overlapping continuous patches, s=0.00!)
    int n_patches = (N >= 512) ? 80 : 24;
    for (int k = 0; k < n_patches; k++) {
        float cx = rand01(&ow->rng) * N;
        float cy = rand01(&ow->rng) * N;
        float ang = rand01(&ow->rng) * 6.2831853f;
        sim_seed_species_creature(ow->w, 0, cx, cy, 7.0f, ang, 0.85f, &ow->rng);
    }
    for (int s = 0; s < 160; s++) sim_step(ow->w);
    ow->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) ow->w->F_foods[0][i] = 1.0f;
    return ow;
}

static World15 *w15_clone(const World15 *src) {
    World15 *c = w15_alloc(&src->cfg);
    int tot = src->cfg.N * src->cfg.N;
    c->w->p.enable_food = true;
    memcpy(c->w->A[0], src->w->A[0], tot * 4);
    memcpy(c->w->A[1], src->w->A[1], tot * 4);
    memcpy(c->w->F_foods[0], src->w->F_foods[0], tot * 4);
    memcpy(c->W, src->W, tot * 4);
    for (int g = 0; g < N_G15; g++) memcpy(c->G[g], src->G[g], tot * 4);
    c->rng = src->rng ^ 0x9E3779B9u;
    c->step_count = src->step_count;
    return c;
}

static void w15_destroy(World15 *ow) {
    for (int g = 0; g < N_G15; g++) { free(ow->G[g]); free(ow->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(ow->A_bar[c]); free(ow->Fx[c]); free(ow->Fy[c]); }
    free(ow->M_post); free(ow->winner); free(ow->tag); free(ow->tag_next);
    free(ow->W); free(ow->KW_diff);
    free(ow->Kp_re); free(ow->Kp_im); free(ow->sM_buf);
    free(ow->p_blr); free(ow->p_gx); free(ow->p_gy);
    free(ow->pM_blr); free(ow->pM_gx); free(ow->pM_gy);
    free(ow->eat_loss); free(ow->eat_gain); free(ow->eat_in_raw); free(ow->eat_sc_in);
    free(ow->Kring_re); free(ow->Kring_im);
    free(ow->bufH); free(ow->bufC); free(ow->blrH); free(ow->blrC);
    free(ow->gxH); free(ow->gyH); free(ow->gxC); free(ow->gyC);
    free(ow->bfs_vis); free(ow->bfs_q);
    sim_destroy(ow->w); free(ow);
}

static void w15_step(World15 *ow, bool allow_mutations) {
    SimWorld *w = ow->w;
    const SimParams *p = &w->p;
    const Cfg15 *cfg = &ow->cfg;
    int N = p->N, tot = N * N, mask = N - 1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    // 1. Lenia U
    for (int c = 0; c < 2; c++) {
        memcpy(w->A_re[c], w->A[c], tot * 4); memset(w->A_im[c], 0, tot * 4);
        DSPSplitComplex buf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        memset(w->U[c], 0, tot * 4);
    }
    for (int k = 0; k < 4; k++) {
        const KernelSpec *ks = &p->kernels[k];
        DSPSplitComplex src = { w->A_re[ks->src], w->A_im[ks->src] }, ker = { w->K_re[k], w->K_im[k] }, tmp = { w->tmp_re, w->tmp_im };
        vDSP_zvmul(&src, 1, &ker, 1, &tmp, 1, tot, 1);
        vDSP_fft2d_zip(w->fft_setup, &tmp, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        float *Ud = w->U[ks->dst], mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h0 = ks->h;
        if (k == 1) {
            const float *gh = ow->G[G_H01];
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += map_h01(gh[i])*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        } else if (k == 2) {
            const float *gh = ow->G[G_H10];
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += map_h10(gh[i])*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        } else {
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += h0*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        }
    }

    // 2. Shell Plateau (PROD vs SUMSQ vs SUMLIN) + Outer Sensory Ring
    int smode = cfg->shell_mode;
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        w->M[i] = m;
        float sv = ow->G[G_SHELL][i];
        ow->sM_buf[i] = (smode == SHELL_SUMSQ) ? (sv * sv * m) : (sv * m);
        float pv = ow->G[G_PRED][i];
        ow->bufH[i] = m * (1.0f - pv);
        ow->bufC[i] = m * pv;
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);
    fft_conv(w, ow->sM_buf, ow->Kp_re, ow->Kp_im, ow->p_blr);
    sobel_grad(ow->p_blr, ow->p_gx, ow->p_gy, N);
    if (smode == SHELL_SUMSQ || smode == SHELL_SUMLIN) {
        fft_conv(w, w->M, ow->Kp_re, ow->Kp_im, ow->pM_blr);
        sobel_grad(ow->pM_blr, ow->pM_gx, ow->pM_gy, N);
    }
    fft_conv(w, ow->bufH, ow->Kring_re, ow->Kring_im, ow->blrH);
    fft_conv(w, ow->bufC, ow->Kring_re, ow->Kring_im, ow->blrC);
    sobel_grad(ow->blrH, ow->gxH, ow->gyH, N);
    sobel_grad(ow->blrC, ow->gxC, ow->gyC, N);

    // 3. Flow field
    const SpeciesSpec *sp = &p->species[0];
    float half_c = 0.5f * cfg->c_halo;
    for (int c = 0; c < 2; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = ow->Fx[c], *fy = ow->Fy[c];
        for (int i = 0; i < tot; i++) {
            float m = w->M[i];
            float th = map_theta(ow->G[G_THETA][i]), rep = map_rep(ow->G[G_REP][i]);
            float r = m / th, a = clampf(r * r, 0.0f, 1.0f);
            float sx = 0, sy = 0, hx = 0, hy = 0;
            if (m > 1e-6f) {
                float sH = 2.0f * ow->G[G_SEEKH][i] - 1.0f, sC = 2.0f * ow->G[G_SEEKC][i] - 1.0f;
                sx = ow->sense_gain * (sH * ow->gxH[i] + sC * ow->gxC[i]);
                sy = ow->sense_gain * (sH * ow->gyH[i] + sC * ow->gyC[i]);
                float sl = sqrtf(sx * sx + sy * sy); if (sl > 8.0f) { sx *= 8.0f / sl; sy *= 8.0f / sl; }
                float sv = ow->G[G_SHELL][i];
                if (smode == SHELL_SUMSQ) {
                    float s2 = sv * sv;
                    hx = -half_c * (s2 * ow->pM_gx[i] + ow->p_gx[i]);
                    hy = -half_c * (s2 * ow->pM_gy[i] + ow->p_gy[i]);
                } else if (smode == SHELL_SUMLIN) {
                    hx = -half_c * (sv * ow->pM_gx[i] + ow->p_gx[i]);
                    hy = -half_c * (sv * ow->pM_gy[i] + ow->p_gy[i]);
                } else {
                    hx = -cfg->c_halo * sv * ow->p_gx[i];
                    hy = -cfg->c_halo * sv * ow->p_gy[i];
                }
                float hl = sqrtf(hx * hx + hy * hy); if (hl > 18.0f) { hx *= 18.0f / hl; hy *= 18.0f / hl; }
            }
            float dx = dt * ((1.0f - a) * (sp->flow_scale * w->gx[i] + sx) - a * rep * w->gmx[i] + hx);
            float dy = dt * ((1.0f - a) * (sp->flow_scale * w->gy[i] + sy) - a * rep * w->gmy[i] + hy);
            float dl = sqrtf(dx * dx + dy * dy);
            if (dl > p->max_disp) { float sc = p->max_disp / dl; dx *= sc; dy *= sc; }
            fx[i] = dx; fy[i] = dy;
        }
    }

    // 4. Reintegration + deferred winner reservoir advection (genes + optional passive lineage tag)
    memset(w->A_next[0], 0, tot * 4); memset(w->A_next[1], 0, tot * 4); memset(ow->M_post, 0, tot * 4);
    for (int i = 0; i < tot; i++) ow->winner[i] = -1;
    float s_r = p->s_reint;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            for (int c = 0; c < 2; c++) {
                float m = w->A[c][idx]; if (m <= 1e-8f) continue;
                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + ow->Fx[c][idx], s_r, &ix0, wx, &nx);
                box_w1d((float)y + ow->Fy[c][idx], s_r, &iy0, wy, &ny);
                for (int jy = 0; jy < ny; jy++) {
                    if (wy[jy] <= 0.0f) continue;
                    int ty = (iy0 + jy) & mask; float *dstA = w->A_next[c] + ty * N;
                    for (int jx = 0; jx < nx; jx++) {
                        if (wx[jx] <= 0.0f) continue;
                        int tx = (ix0 + jx) & mask, tidx = ty * N + tx;
                        float dm = m * wx[jx] * wy[jy];
                        dstA[tx] += dm;
                        float nt = ow->M_post[tidx] + dm; ow->M_post[tidx] = nt;
                        if (rand01(&ow->rng) * nt < dm) ow->winner[tidx] = idx;
                    }
                }
            }
        }
    }
    for (int g = 0; g < N_G15; g++) {
        const float *gs = ow->G[g]; float *gd = ow->G_next[g];
        for (int i = 0; i < tot; i++) { int src = ow->winner[i]; gd[i] = (src >= 0) ? gs[src] : gs[i]; }
    }
    if (ow->track_tags) {
        for (int i = 0; i < tot; i++) {
            int src = ow->winner[i];
            ow->tag_next[i] = (src >= 0) ? ow->tag[src] : ow->tag[i];
        }
        int *tt = ow->tag; ow->tag = ow->tag_next; ow->tag_next = tt;
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G15; g++) { float *tmp = ow->G[g]; ow->G[g] = ow->G_next[g]; ow->G_next[g] = tmp; }

    // 5. Homeostasis & Food blur
    fft_conv(w, w->A[0], w->Kc_re, w->Kc_im, ow->A_bar[0]);
    fft_conv(w, w->A[1], w->Kc_re, w->Kc_im, ow->A_bar[1]);
    fft_conv(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);

    // 6. Contact Predation
    memset(ow->eat_loss, 0, tot * 4); memset(ow->eat_gain, 0, tot * 4);
    if (cfg->lambda_eat > 1e-7f) {
        const float allee_p2 = 0.15f * 0.15f, min_dp = ow->min_dp;
        memset(ow->eat_in_raw, 0, tot * 4);
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x; float My = w->A[0][iy] + w->A[1][iy]; if (My <= 1e-6f) continue;
                float py = ow->G[G_PRED][iy], raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int ix = ((y + CDY[d]) & mask) * N + ((x + CDX[d]) & mask);
                    float Mx = w->A[0][ix] + w->A[1][ix]; if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = ow->G[G_PRED][ix], dp = px - py;
                    if (dp <= min_dp) { raw_j[d] = 0.0f; continue; }
                    float j = cfg->lambda_eat * dt * CW[d] * Mx * My * ((dp - 0.8f * min_dp) * (0.20f + 0.80f * px)) * ((Mx * Mx) / (Mx * Mx + allee_p2));
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f;
                for (int d = 0; d < 12; d++) if (raw_j[d] > 0.0f) {
                    ow->eat_in_raw[((y + CDY[d]) & mask) * N + ((x + CDX[d]) & mask)] += ow->pred_eff * raw_j[d] * sc_y;
                }
            }
        }
        for (int i = 0; i < tot; i++) {
            float inr = ow->eat_in_raw[i];
            if (inr > 1e-10f) {
                float px = fmaxf(ow->G[G_PRED][i], 0.05f);
                float cap = ow->pred_sat * (px * sqrtf(px)) * dt * (w->A[0][i] + w->A[1][i]);
                ow->eat_sc_in[i] = (inr > cap) ? (cap / inr) : 1.0f;
            } else ow->eat_sc_in[i] = 1.0f;
        }
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x; float My = w->A[0][iy] + w->A[1][iy]; if (My <= 1e-6f) continue;
                float py = ow->G[G_PRED][iy], raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int ix = ((y + CDY[d]) & mask) * N + ((x + CDX[d]) & mask);
                    float Mx = w->A[0][ix] + w->A[1][ix]; if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = ow->G[G_PRED][ix], dp = px - py;
                    if (dp <= min_dp) { raw_j[d] = 0.0f; continue; }
                    float j = cfg->lambda_eat * dt * CW[d] * Mx * My * ((dp - 0.8f * min_dp) * (0.20f + 0.80f * px)) * ((Mx * Mx) / (Mx * Mx + allee_p2));
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f, loss_y = 0.0f;
                for (int d = 0; d < 12; d++) if (raw_j[d] > 0.0f) {
                    int ix = ((y + CDY[d]) & mask) * N + ((x + CDX[d]) & mask);
                    float jf = raw_j[d] * sc_y * ow->eat_sc_in[ix];
                    loss_y += jf; float g = ow->pred_eff * jf;
                    ow->eat_gain[ix] += g; ow->audit_gain += g;
                }
                ow->eat_loss[iy] = loss_y; ow->audit_loss += loss_y;
            }
        }
    }

    // 7. Canonical Metabolism + Gentle Autotoxic Waste
    float m0sq = p->allee_M0 * p->allee_M0;
    float *F0 = w->F_foods[0], *F0n = w->F_foods_next[0];
    float exp_lw = expf(-dt * ow->lam_W);
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x, xm = (x - 1) & mask, xp = (x + 1) & mask;
            float a0 = w->A[0][i], a1 = w->A[1][i], M = a0 + a1;
            float pv = ow->G[G_PRED][i];
            float g_eff = (pv > 1e-6f) ? powf(fmaxf(0.0f, 1.0f - pv), cfg->graze_alpha) : 1.0f;
            float synth = 0.0f;
            if (M > 1e-8f) {
                float allee = (M * M) / (M * M + m0sq);
                float g_rate = ow->meta_gain * g_eff * w->F_eff[0][i] * allee;
                float mb = ow->A_bar[0][i] + ow->A_bar[1][i], h0 = 1.0f, h1 = 1.0f;
                if (mb > 1e-6f) {
                    float r0 = clampf((0.5f * mb) / (ow->A_bar[0][i] + 0.05f * mb), 0.1f, 2.5f);
                    float r1 = clampf((0.5f * mb) / (ow->A_bar[1][i] + 0.05f * mb), 0.1f, 2.5f);
                    h0 = r0 * sqrtf(r0); h1 = r1 * sqrtf(r1);
                }
                float s0 = g_rate * h0 * a0, s1 = g_rate * h1 * a1;
                synth = s0 + s1;
                float tot_decay = ow->meta_decay + cfg->mu_W * ow->W[i];
                float n0 = a0 + dt * (s0 - tot_decay * a0);
                float n1 = a1 + dt * (s1 - tot_decay * a1);
                float loss = ow->eat_loss[i];
                if (loss > 0.0f) { float keep = fmaxf(0.0f, 1.0f - loss / M); n0 *= keep; n1 *= keep; }
                float gain = ow->eat_gain[i];
                if (gain > 0.0f) {
                    float wh = h0 + h1 + 1e-6f;
                    n0 += gain * (h0 / wh); n1 += gain * (h1 / wh);
                    synth += gain / dt;
                }
                n0 = clampf(n0, 0.0f, p->max_local_mass); if (n0 < 1e-6f) n0 = 0.0f;
                n1 = clampf(n1, 0.0f, p->max_local_mass); if (n1 < 1e-6f) n1 = 0.0f;
                w->A[0][i] = n0; w->A[1][i] = n1;
            } else { w->A[0][i] = 0.0f; w->A[1][i] = 0.0f; }

            float f0 = F0[i], lap0 = F0[ym*N+x] + F0[yp*N+x] + F0[y*N+xm] + F0[y*N+xp] - 4.0f * f0;
            F0n[i] = clampf(f0 + dt * (cfg->food_regen * (1.0f - f0) - ow->food_uptake * g_eff * M * f0 + p->food_diff * lap0), 0.0f, 1.0f);
            ow->W[i] = clampf((ow->W[i] + dt * ow->eps_W * synth) * exp_lw, 0.0f, 5.0f);
        }
    }
    w->F_foods[0] = F0n; w->F_foods_next[0] = F0; w->F_food = F0n;

    // 8. FFT diffusion for W
    if (cfg->mu_W > 1e-8f) {
        memcpy(w->tmp_re, ow->W, tot * 4); memset(w->tmp_im, 0, tot * 4);
        DSPSplitComplex wb = { w->tmp_re, w->tmp_im };
        vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        for (int i = 0; i < tot; i++) { float m = ow->KW_diff[i]; w->tmp_re[i] *= m; w->tmp_im[i] *= m; }
        vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        for (int i = 0; i < tot; i++) ow->W[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
    }

    // 9. Exact Single-Component Bounded-BFS Mutation (clean patch in continuous sheet -> whole single body once individuated!)
    if (allow_mutations && cfg->mut_prob > 0.0f) {
        float area_scale = ((float)N / 256.0f) * ((float)N / 256.0f);
        float exp_ev = cfg->mut_prob * area_scale;
        int n_ev = (int)floorf(exp_ev);
        if (rand01(&ow->rng) < (exp_ev - (float)n_ev)) n_ev++;
        for (int ev = 0; ev < n_ev; ev++) {
            int rx = (int)(rand01(&ow->rng) * N) & mask;
            int ry = (int)(rand01(&ow->rng) * N) & mask;
            int ci = ry * N + rx;
            if (w->A[0][ci] + w->A[1][ci] > 0.35f) {
                int g = (int)(rand01(&ow->rng) * N_G15) % N_G15;
                float new_val = reflect01(ow->G[g][ci] + ow->mut_sigma * randn(&ow->rng));
                int st = ++ow->bfs_stamp;
                if (st > 2000000000) { memset(ow->bfs_vis, 0, tot * sizeof(int)); st = ow->bfs_stamp = 1; }
                int qh = 0, qt = 0;
                ow->bfs_vis[ci] = st; ow->bfs_q[qt++] = ci; ow->G[g][ci] = new_val;
                const int d4x[4] = {-1, 1, 0, 0}, d4y[4] = {0, 0, -1, 1};
                while (qh < qt && qt < 350) {
                    int cur = ow->bfs_q[qh++], cx = cur & mask, cy = cur / N;
                    for (int d = 0; d < 4; d++) {
                        int ni = ((cy + d4y[d]) & mask) * N + ((cx + d4x[d]) & mask);
                        if (ow->bfs_vis[ni] != st && (w->A[0][ni] + w->A[1][ni]) > 0.05f) {
                            ow->bfs_vis[ni] = st; ow->G[g][ni] = new_val;
                            if (qt < 350) ow->bfs_q[qt++] = ni;
                        }
                    }
                }
            }
        }
    }
    ow->step_count++;
}

// =========================================================================
// Individuality Metrics + Standardized 1,000-Step Lineage Purity/Leakage Probe
// =========================================================================

typedef struct {
    int N_bodies;
    double mass, clump_frac; // frac of mass in giant merged components (mass > 350)
    double fH, fMid, fC, p, n0, nM;
    double s_all, sH, sC, th, rep;
    double purity_1k, leak_1k; // measured by 1,000-step passive-tag probe (-1 if not run)
    double pur_s0, leak_s0, clump_s0; // density-matched counterfactual ablation (s set to 0!)
} IndStats;

static int label_components(const SimWorld *w, int *comp, int *queue, double *comp_mass, int max_c) {
    int N = w->p.N, tot = N * N, mask = N - 1;
    memset(comp, 0, tot * sizeof(int));
    int nc = 0;
    const int d4x[4] = {-1, 1, 0, 0}, d4y[4] = {0, 0, -1, 1};
    for (int i = 0; i < tot; i++) {
        if (comp[i] || (w->A[0][i] + w->A[1][i]) <= 0.12f) continue;
        if (nc + 1 >= max_c) break;
        nc++;
        int qh = 0, qt = 0;
        comp[i] = nc; queue[qt++] = i;
        double cm = 0.0;
        while (qh < qt) {
            int cur = queue[qh++], cx = cur & mask, cy = cur / N;
            cm += w->A[0][cur] + w->A[1][cur];
            for (int d = 0; d < 4; d++) {
                int ni = ((cy + d4y[d]) & mask) * N + ((cx + d4x[d]) & mask);
                if (!comp[ni] && (w->A[0][ni] + w->A[1][ni]) > 0.12f) {
                    comp[ni] = nc; queue[qt++] = ni;
                }
            }
        }
        comp_mass[nc] = cm;
    }
    return nc;
}

static void run_purity_probe(const World15 *src, int probe_steps, int ablate_shell,
                             double *out_purity, double *out_leak, double *out_clump) {
    World15 *cl = w15_clone(src);
    int N = cl->cfg.N, tot = N * N;
    if (ablate_shell) {
        for (int i = 0; i < tot; i++) cl->G[G_SHELL][i] = 0.0f;
    }
    int *comp = malloc(tot * sizeof(int));
    int *q = malloc(tot * sizeof(int));
    int max_c = 2048;
    double *cmass = calloc(max_c, sizeof(double));
    label_components(cl->w, comp, q, cmass, max_c);
    // Assign unique passive lineage tag = component ID (1..nc)
    for (int i = 0; i < tot; i++) cl->tag[i] = comp[i];
    cl->track_tags = 1;
    for (int s = 0; s < probe_steps; s++) w15_step(cl, false);

    // Re-label bodies after probe_steps and measure majority-lineage purity & clump%
    int nc2 = label_components(cl->w, comp, q, cmass, max_c);
    double clump_m = 0.0, real_m = 0.0;
    for (int c = 1; c <= nc2; c++) {
        if (cmass[c] >= 12.0) { real_m += cmass[c]; if (cmass[c] > 350.0) clump_m += cmass[c]; }
    }
    if (out_clump) *out_clump = (real_m > 1.0) ? (clump_m / real_m) : 0.0;
    double *id_acc = calloc(max_c, sizeof(double));
    double weighted_pur = 0.0, total_m = 0.0;
    // Collect per-component tag histograms cleanly
    // First index pixels by new component
    int *c_cnt = calloc(nc2 + 2, sizeof(int));
    for (int i = 0; i < tot; i++) if (comp[i] > 0) c_cnt[comp[i]]++;
    int *c_off = calloc(nc2 + 2, sizeof(int));
    for (int c = 1; c <= nc2; c++) c_off[c + 1] = c_off[c] + c_cnt[c];
    int *c_pix = malloc((c_off[nc2 + 1] + 1) * sizeof(int));
    int *c_cur = calloc(nc2 + 2, sizeof(int));
    for (int i = 0; i < tot; i++) {
        int c = comp[i];
        if (c > 0) c_pix[c_off[c] + (c_cur[c]++)] = i;
    }
    int *touched = malloc(max_c * sizeof(int));
    for (int c = 1; c <= nc2; c++) {
        if (cmass[c] < 15.0) continue;
        int n_t = 0;
        double bm = 0.0, best = 0.0;
        for (int k = c_off[c]; k < c_off[c + 1]; k++) {
            int pi = c_pix[k];
            int tid = cl->tag[pi];
            if (tid <= 0 || tid >= max_c) continue;
            float m = cl->w->A[0][pi] + cl->w->A[1][pi];
            if (id_acc[tid] == 0.0) touched[n_t++] = tid;
            id_acc[tid] += m; bm += m;
        }
        for (int t = 0; t < n_t; t++) {
            double v = id_acc[touched[t]];
            if (v > best) best = v;
            id_acc[touched[t]] = 0.0;
        }
        if (bm > 1.0) {
            weighted_pur += best;
            total_m += bm;
        }
    }
    double pur = (total_m > 1.0) ? (weighted_pur / total_m) : 1.0;
    *out_purity = pur;
    *out_leak = -log(fmax(pur, 1e-4)) * (1000.0 / (double)probe_steps);

    free(touched); free(c_cnt); free(c_off); free(c_pix); free(c_cur);
    free(id_acc); free(comp); free(q); free(cmass);
    w15_destroy(cl);
}

static IndStats compute_ind_stats(const World15 *ow, int do_probe) {
    IndStats st; memset(&st, 0, sizeof(st));
    st.purity_1k = -1.0; st.leak_1k = -1.0;
    st.pur_s0 = -1.0; st.leak_s0 = -1.0; st.clump_s0 = -1.0;
    int tot = ow->cfg.N * ow->cfg.N;
    int *comp = malloc(tot * sizeof(int)), *q = malloc(tot * sizeof(int));
    double *cmass = calloc(2048, sizeof(double));
    int nc = label_components(ow->w, comp, q, cmass, 2048);
    int real_n = 0; double clump_m = 0, real_m = 0;
    for (int c = 1; c <= nc; c++) {
        if (cmass[c] >= 12.0) {
            real_n++; real_m += cmass[c];
            if (cmass[c] > 350.0) clump_m += cmass[c];
        }
    }
    st.N_bodies = real_n;
    st.clump_frac = (real_m > 1.0) ? (clump_m / real_m) : 0.0;
    free(comp); free(q); free(cmass);

    double Msum = 0, mH = 0, mMid = 0, mC = 0;
    double sp = 0, sn0 = 0, snM = 0, ss = 0, ssH = 0, ssC = 0, sth = 0, srep = 0;
    for (int i = 0; i < tot; i++) {
        float m = ow->w->A[0][i] + ow->w->A[1][i];
        if (m <= 1e-6f) continue;
        float pv = ow->G[G_PRED][i], sv = ow->G[G_SHELL][i];
        Msum += m; sp += m * pv; sn0 += m * ow->G[G_NEUT0][i]; snM += m * ow->G[G_NEUTM][i];
        ss += m * sv; sth += m * ow->G[G_THETA][i]; srep += m * ow->G[G_REP][i];
        if (pv < 0.25f) { mH += m; ssH += m * sv; }
        else if (pv <= 0.50f) { mMid += m; }
        else { mC += m; ssC += m * sv; }
    }
    st.mass = Msum;
    if (Msum > 1e-6) {
        st.fH = mH / Msum; st.fMid = mMid / Msum; st.fC = mC / Msum;
        st.p = sp / Msum; st.n0 = sn0 / Msum; st.nM = snM / Msum;
        st.s_all = ss / Msum; st.th = sth / Msum; st.rep = srep / Msum;
    }
    st.sH = (mH > 1e-6) ? ssH / mH : NAN;
    st.sC = (mC > 1e-6) ? ssC / mC : NAN;
    if (do_probe && Msum > 100.0) {
        run_purity_probe(ow, 1000, 0, &st.purity_1k, &st.leak_1k, NULL);
        if (do_probe >= 2) run_purity_probe(ow, 1000, 1, &st.pur_s0, &st.leak_s0, &st.clump_s0);
    }
    return st;
}

// =========================================================================
// Replay Recorder for De Novo Individualization Transition
// =========================================================================
typedef struct {
    char magic[8];
    uint32_t version, sim_N, rec_N, n_channels, n_frames, frame_stride;
    float dt, max_A, max_W;
    uint32_t flags, reserved[6];
} AlifeHeader;

static inline uint8_t q8(float v) {
    int x = (int)lroundf(clampf(v, 0.0f, 1.0f) * 255.0f);
    return (uint8_t)(x < 0 ? 0 : (x > 255 ? 255 : x));
}

static void write_frame_256(FILE *fp, const World15 *ow, uint8_t *buf) {
    int N = ow->cfg.N, tot = N * N;
    size_t pbytes = (size_t)tot * 4;
    uint32_t step = (uint32_t)ow->step_count;
    fwrite(&step, 4, 1, fp);
    uint8_t *t0 = buf, *t1 = buf + pbytes, *t2 = buf + 2 * pbytes;
    for (int i = 0; i < tot; i++) {
        int o = i * 4;
        t0[o+0] = q8(ow->w->A[0][i] / 3.0f); t0[o+1] = q8(ow->w->A[1][i] / 3.0f);
        t0[o+2] = q8(ow->w->F_foods[0][i]);  t0[o+3] = 0;
        t1[o+0] = q8(ow->G[G_PRED][i]);      t1[o+1] = 0;
        t1[o+2] = q8(ow->G[G_SHELL][i]);     t1[o+3] = q8(ow->G[G_THETA][i]);
        t2[o+0] = q8(ow->W[i] / 1.5f);       t2[o+1] = q8(ow->G[G_H01][i]);
        t2[o+2] = q8(ow->G[G_SEEKH][i]);     t2[o+3] = q8(ow->G[G_SEEKC][i]);
    }
    fwrite(buf, 1, pbytes * 3, fp);
}

// =========================================================================
// Job Runner (3 threads max!)
// =========================================================================
typedef struct {
    int shell_mode;
    float lam_eat;
    float mu_W;
    float c_halo;
    int steps;
    unsigned int seed;
    int do_probes;
    char out[4096];
    IndStats st0, st_end;
} Job15;

static void *run_job15(void *arg) {
    Job15 *j = (Job15 *)arg;
    Cfg15 cfg = {256, j->shell_mode, 0.0155f, j->lam_eat, j->c_halo, 2.40f, j->mu_W, 0.65f, j->seed};
    World15 *ow = w15_create(&cfg);
    // Equilibrate continuous s=0 substrate for 1,500 steps (NO mutations yet) to measure true unindividuated baseline!
    for (int t = 0; t < 1500; t++) w15_step(ow, false);
    ow->step_count = 0;
    j->st0 = compute_ind_stats(ow, j->do_probes);

    int pos = 0;
    pos += snprintf(j->out + pos, sizeof(j->out) - pos,
        "  [%s lamEat=%.2f muW=%.3f seed=%u]\n"
        "    t=    0 | N=%2d M=%5.0f Clump=%4.1f%% | H=%3.0f%% C=%2.0f%% p=%.3f | s=%.3f(n0=%.3f) [H=%.3f C=nan  ] | Pur=%.3f Leak/1k=%.3f\n",
        SHELL_NAME[j->shell_mode], j->lam_eat, j->mu_W, j->seed,
        j->st0.N_bodies, j->st0.mass, 100*j->st0.clump_frac, 100*j->st0.fH, 100*j->st0.fC, j->st0.p,
        j->st0.s_all, j->st0.n0, j->st0.sH, j->st0.purity_1k, j->st0.leak_1k);

    for (int t = 1; t <= j->steps; t++) {
        w15_step(ow, true);
        if (t % 6000 == 0 || t == j->steps) {
            int probe = (j->do_probes && t == j->steps) ? 2 : 0;
            IndStats st = compute_ind_stats(ow, probe);
            pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                "    t=%5d | N=%2d M=%5.0f Clump=%4.1f%% | H=%3.0f%% C=%2.0f%% p=%.3f | s=%.3f(n0=%.3f) [H=%.3f C=%.3f] | Pur=%.3f Leak/1k=%.3f\n",
                t, st.N_bodies, st.mass, 100*st.clump_frac, 100*st.fH, 100*st.fC, st.p,
                st.s_all, st.n0, st.sH, st.sC, st.purity_1k, st.leak_1k);
            if (probe == 2 && st.pur_s0 >= 0.0) {
                pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                    "      [s->0 ABLATION at same density] Pur: %.3f -> %.3f | Leak/1k: %.3f -> %.3f (%.2fx worse) | Clump: %.1f%% -> %.1f%%\n",
                    st.purity_1k, st.pur_s0, st.leak_1k, st.leak_s0,
                    (st.leak_1k > 1e-4 ? st.leak_s0 / st.leak_1k : 0.0), 100*st.clump_frac, 100*st.clump_s0);
            }
            if (t == j->steps) j->st_end = st;
        }
    }
    w15_destroy(ow);
    return NULL;
}

static void run_batch(Job15 *jobs, int n) {
    for (int i = 0; i < n; i += 3) {
        int cnt = (n - i < 3) ? (n - i) : 3;
        pthread_t th[3];
        for (int k = 0; k < cnt; k++) pthread_create(&th[k], NULL, run_job15, &jobs[i + k]);
        for (int k = 0; k < cnt; k++) pthread_join(th[k], NULL);
        for (int k = 0; k < cnt; k++) printf("%s", jobs[i + k].out);
        fflush(stdout);
    }
}

static void record_transition(int shell_mode, float lam_eat, unsigned int seed, int total_steps, const char *tag) {
    printf("=== EXP 15 RECORDING TRANSITION [%s] (%s, lamEat=%.2f, seed=%u, %d steps) ===\n",
           tag, SHELL_NAME[shell_mode], lam_eat, seed, total_steps);
    Cfg15 cfg = {256, shell_mode, 0.0155f, lam_eat, 180.0f, 2.40f, 0.0085f, 0.65f, seed};
    World15 *ow = w15_create(&cfg);
    for (int t = 0; t < 1500; t++) w15_step(ow, false);
    ow->step_count = 0;

    int stride = 150, n_frames = total_steps / stride + 1;
    char a_path[256], j_path[256], c0_a[256], c1_a[256], c1_j[256];
    snprintf(a_path, sizeof(a_path), "/Users/aosman/alife-campaign/results/exp15_%s_transition.alife", tag);
    snprintf(j_path, sizeof(j_path), "/Users/aosman/alife-campaign/results/exp15_%s_transition.json", tag);
    snprintf(c0_a,   sizeof(c0_a),   "/Users/aosman/alife-campaign/results/exp15_%s_t0_soup_smooth.alife", tag);
    snprintf(c1_a,   sizeof(c1_a),   "/Users/aosman/alife-campaign/results/exp15_%s_final_smooth.alife", tag);
    snprintf(c1_j,   sizeof(c1_j),   "/Users/aosman/alife-campaign/results/exp15_%s_final_smooth.json", tag);
    FILE *fp = fopen(a_path, "wb"), *jfp = fopen(j_path, "w");
    AlifeHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1; h.sim_N = 256; h.rec_N = 256; h.n_channels = 12;
    h.n_frames = n_frames; h.frame_stride = stride;
    h.dt = 0.25f; h.max_A = 3.0f; h.max_W = 1.5f; h.flags = 15;
    fwrite(&h, sizeof(h), 1, fp);
    fprintf(jfp, "{\"label\":\"Exp 15 De Novo Individuality [%s] (s=0 -> Evolved)\",\"sim_N\":256,\"rec_N\":256,\"frame_stride\":%d,\"frames\":[\n", tag, stride);

    uint8_t *buf = malloc((size_t)256 * 256 * 12);

    // Write t=0 soup cinema clip on a clone so main trajectory is unaffected
    {
        World15 *cl = w15_clone(ow);
        FILE *cfp = fopen(c0_a, "wb");
        AlifeHeader hc = h; hc.n_frames = 120; hc.frame_stride = 3;
        fwrite(&hc, sizeof(hc), 1, cfp);
        for (int f = 0; f < 120; f++) {
            if (f > 0) for (int s = 0; s < 3; s++) w15_step(cl, false);
            write_frame_256(cfp, cl, buf);
        }
        fclose(cfp); w15_destroy(cl);
    }

    int first = 1;
    for (int t = 0; t <= total_steps; t++) {
        if (t > 0) w15_step(ow, true);
        if (t % stride == 0) {
            write_frame_256(fp, ow, buf);
            IndStats st = compute_ind_stats(ow, (t == 0 || t == total_steps / 2 || t == total_steps));
            fprintf(jfp, "%s  {\"t\":%d,\"N\":%d,\"M\":%.1f,\"clump\":%.4f,\"fH\":%.4f,\"fM\":%.4f,\"fC\":%.4f,\"p\":%.4f,\"n0\":%.4f,\"nTR\":%.4f,\"nBL\":%.4f,\"sH\":",
                    first ? "" : ",\n", t, st.N_bodies, st.mass, st.clump_frac, st.fH, st.fMid, st.fC, st.p, st.n0, st.s_all, st.clump_frac);
            if (isnan(st.sH)) fprintf(jfp, "null"); else fprintf(jfp, "%.4f", st.sH);
            fprintf(jfp, ",\"sC\":");
            if (isnan(st.sC)) fprintf(jfp, "null"); else fprintf(jfp, "%.4f", st.sC);
            fprintf(jfp, ",\"thTL\":%.4f,\"thTR\":%.4f,\"pur\":%.4f,\"leak\":%.4f}", st.th, st.rep, st.purity_1k, st.leak_1k);
            first = 0;
            if (t % 6000 == 0 || t == total_steps) {
                printf("  t=%5d | N=%2d M=%5.0f Clump=%4.1f%% | H=%3.0f%% C=%2.0f%% p=%.3f | s=%.3f(n0=%.3f) [H=%.3f C=%.3f] | Pur=%.3f Leak/1k=%.3f\n",
                       t, st.N_bodies, st.mass, 100*st.clump_frac, 100*st.fH, 100*st.fC, st.p,
                       st.s_all, st.n0, st.sH, st.sC, st.purity_1k, st.leak_1k);
                fflush(stdout);
            }
        }
    }
    fprintf(jfp, "\n]}\n");
    fclose(fp); fclose(jfp);

    // Record final silky stride=3 real-time cinema clip (180 frames)
    FILE *cfp = fopen(c1_a, "wb"), *cjfp = fopen(c1_j, "w");
    AlifeHeader hc = h; hc.n_frames = 180; hc.frame_stride = 3;
    fwrite(&hc, sizeof(hc), 1, cfp);
    fprintf(cjfp, "{\"label\":\"Exp 15 Evolved Individuals Real-Time Cinema (stride=3, 256x256 native)\",\"sim_N\":256,\"rec_N\":256,\"frame_stride\":3,\"frames\":[\n");
    for (int f = 0; f < 180; f++) {
        if (f > 0) for (int s = 0; s < 3; s++) w15_step(ow, true);
        write_frame_256(cfp, ow, buf);
        IndStats st = compute_ind_stats(ow, 0);
        fprintf(cjfp, "%s  {\"t\":%d,\"N\":%d,\"M\":%.1f,\"fH\":%.4f,\"fM\":%.4f,\"fC\":%.4f,\"p\":%.4f,\"n0\":%.4f,\"nTR\":%.4f,\"nBL\":%.4f,\"sH\":",
                f == 0 ? "" : ",\n", ow->step_count, st.N_bodies, st.mass, st.fH, st.fMid, st.fC, st.p, st.n0, st.s_all, st.clump_frac);
        if (isnan(st.sH)) fprintf(cjfp, "null"); else fprintf(cjfp, "%.4f", st.sH);
        fprintf(cjfp, ",\"sC\":");
        if (isnan(st.sC)) fprintf(cjfp, "null"); else fprintf(cjfp, "%.4f", st.sC);
        fprintf(cjfp, ",\"thTL\":%.4f,\"thTR\":%.4f}", st.th, st.rep);
    }
    fprintf(cjfp, "\n]}\n");
    fclose(cfp); fclose(cjfp); free(buf); w15_destroy(ow);
    printf("  Saved transition (%s) + smooth t=0 soup (%s) + smooth final individuals (%s)\n", a_path, c0_a, c1_a);
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1 && !strcmp(argv[1], "--mode") && argc > 2) ? argv[2] : "pilot3x2";
    if (!strcmp(mode, "pilot3x2")) {
        printf("=== EXP 15 PILOT B (3x2 Factorial from s=0.00, p=0.00, cHalo=130, lamEat=1.40, sat=0.095, 30k steps, 3 threads) ===\n");
        Job15 jobs[6] = {
            {SHELL_PROD,   0.00f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
            {SHELL_SUMSQ,  0.00f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
            {SHELL_SUMLIN, 0.00f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
            {SHELL_PROD,   1.40f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
            {SHELL_SUMSQ,  1.40f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
            {SHELL_SUMLIN, 1.40f, 0.0055f, 130.0f, 30000, 15101u, 1, "", {0}, {0}},
        };
        run_batch(jobs, 6);
        printf("\n=== EXP 15 PILOT B SUMMARY (t=0 -> t=30k) ===\n");
        for (int i = 0; i < 6; i++) {
            printf("  %s lam=%.2f | s: 0.000->%.3f (n0=%.3f) [H=%.3f C=%.3f] | N:%2d->%2d Clump:%4.1f%%->%4.1f%% | Pur:%.3f->%.3f Leak/1k:%.3f->%.3f\n",
                   SHELL_NAME[jobs[i].shell_mode], jobs[i].lam_eat,
                   jobs[i].st_end.s_all, jobs[i].st_end.n0, jobs[i].st_end.sH, jobs[i].st_end.sC,
                   jobs[i].st0.N_bodies, jobs[i].st_end.N_bodies,
                   100*jobs[i].st0.clump_frac, 100*jobs[i].st_end.clump_frac,
                   jobs[i].st0.purity_1k, jobs[i].st_end.purity_1k,
                   jobs[i].st0.leak_1k, jobs[i].st_end.leak_1k);
        }
    } else if (!strcmp(mode, "replicate")) {
        int sm = (argc > 3) ? atoi(argv[3]) : SHELL_SUMLIN;
        printf("=== EXP 15 REPLICATED (3 paired seeds, %s, lamEat=0 vs 1.40, cHalo=130, 36k steps, 3 threads) ===\n", SHELL_NAME[sm]);
        Job15 jobs[6] = {
            {sm, 0.00f, 0.0055f, 130.0f, 36000, 15201u, 1, "", {0}, {0}},
            {sm, 0.00f, 0.0055f, 130.0f, 36000, 15202u, 1, "", {0}, {0}},
            {sm, 0.00f, 0.0055f, 130.0f, 36000, 15203u, 1, "", {0}, {0}},
            {sm, 1.40f, 0.0055f, 130.0f, 36000, 15201u, 1, "", {0}, {0}},
            {sm, 1.40f, 0.0055f, 130.0f, 36000, 15202u, 1, "", {0}, {0}},
            {sm, 1.40f, 0.0055f, 130.0f, 36000, 15203u, 1, "", {0}, {0}},
        };
        run_batch(jobs, 6);
        printf("\n=== EXP 15 REPLICATED SUMMARY (%s, 3 paired seeds, t=36k) ===\n", SHELL_NAME[sm]);
        for (int i = 0; i < 6; i++) {
            printf("  %s lam=%.2f seed=%u | s=%.3f(n0=%.3f) [H=%.3f C=%.3f] | N:%2d->%2d M=%.0f Clump:%4.1f%%->%4.1f%% | Pur:%.3f(s0:%.3f) Leak:%.3f(s0:%.3f)\n",
                   SHELL_NAME[sm], jobs[i].lam_eat, jobs[i].seed,
                   jobs[i].st_end.s_all, jobs[i].st_end.n0, jobs[i].st_end.sH, jobs[i].st_end.sC,
                   jobs[i].st0.N_bodies, jobs[i].st_end.N_bodies, jobs[i].st_end.mass,
                   100*jobs[i].st0.clump_frac, 100*jobs[i].st_end.clump_frac,
                   jobs[i].st_end.purity_1k, jobs[i].st_end.pur_s0,
                   jobs[i].st_end.leak_1k, jobs[i].st_end.leak_s0);
        }
    } else if (!strcmp(mode, "transition_test")) {
        printf("=== EXP 15 TRANSITION TEST (cHalo=180, muW=0.0085, lamEat=0 vs 1.15, 36k steps, 3 threads) ===\n");
        Job15 jobs[3] = {
            {SHELL_SUMLIN, 0.00f, 0.0085f, 180.0f, 36000, 15301u, 1, "", {0}, {0}},
            {SHELL_SUMLIN, 1.15f, 0.0085f, 180.0f, 36000, 15301u, 1, "", {0}, {0}},
            {SHELL_PROD,   1.15f, 0.0085f, 180.0f, 36000, 15301u, 1, "", {0}, {0}},
        };
        run_batch(jobs, 3);
    } else if (!strcmp(mode, "record")) {
        int sm = (argc > 3) ? atoi(argv[3]) : SHELL_SUMLIN;
        float lam = (argc > 4) ? (float)atof(argv[4]) : 1.15f;
        unsigned int sd = (argc > 5) ? (unsigned int)atoi(argv[5]) : 15301u;
        const char *tag = (argc > 6) ? argv[6] : "run";
        record_transition(sm, lam, sd, 30000, tag);
    }
    return 0;
}
