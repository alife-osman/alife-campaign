#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

// =========================================================================
// EXP 17: Evo-Devo Mouth Evolution via Per-Channel Shell Expression (s_0, s_1)
//
// Core Idea (Claude's Evo-Devo Insight):
//   In Flow-Lenia, channels A_0 and A_1 self-regenerate a fixed anterior-posterior
//   developmental layout in every daughter after fission. Tying membrane repulsion
//   to channel identity — s_0(x) expressed on A_0, s_1(x) expressed on A_1 —
//   makes spatial shell polarity (soft mouth + armored body) heritable!
//
// Exact Newton-3rd-Law Per-Channel Forces (ZERO extra FFTs!):
//   S(x) = s_0(x) * A_0(x) + s_1(x) * A_1(x)
//   SUMLIN: F_plat,c(x) = -(c_halo/2) * [ s_c(x) * grad(K_plat * M) + grad(K_plat * S) ]
//   PROD  : F_plat,c(x) = - c_halo    * [ s_c(x) * grad(K_plat * S) ]
//
// Crucially: contact predation uses UNIFORM mass M = A_0 + A_1 (NO hardcoded jaw!).
//   Any mouth advantage arises purely from physical penetration & swimming geometry!
//
// Modes:
//   --mode solo   : Measure exact leading channel (A_0 vs A_1) & solo viability of all (s0,s1)
//   --mode gate   : 3-Control Mouth Fitness Gate (Front-Mouth vs Uniform Soft, Uniform Hard,
//                   and Reversed Tail-Mouth!) under SUMLIN and PROD (3 seeds each, mut OFF)
//   --mode evolve : 3-Seed De Novo Mouth Evolution (30k steps, uniform s0=s1 init,
//                   single-component BFS mutations, matched neutral s0/s1 controls)
// =========================================================================

#define N_G17 12
#define G_H01    0
#define G_H10    1
#define G_THETA  2
#define G_REP    3
#define G_PRED   4
#define G_S0     5  // Shell expressed on Channel 0 (A_0)
#define G_S1     6  // Shell expressed on Channel 1 (A_1)
#define G_SEEKH  7
#define G_SEEKC  8
#define G_NEUT0  9  // Boundary neutral (init 0.00, matches p)
#define G_NEUTS0 10 // Matched neutral for s_0 (init same as s_0)
#define G_NEUTS1 11 // Matched neutral for s_1 (also used as passive TAG in gate!)

#define LAW_SUMLIN 0
#define LAW_PROD   1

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
    int law;         // LAW_SUMLIN or LAW_PROD
    float c_halo;
    float lambda_eat;
    float mu_W;
    float mut_prob;
    int evolve_morph; // 0 = fix morph to Medusa (clean mouth test), 1 = morph evolves too
    unsigned int seed;
} Cfg17;

typedef struct {
    Cfg17 cfg;
    SimWorld *w;
    float *G[N_G17], *G_next[N_G17];
    float *A_bar[2], *Fx[2], *Fy[2], *M_post;
    int *winner;
    float *W, *KW_diff;
    float *Kp_re, *Kp_im, *S_buf, *pS_blr, *pS_gx, *pS_gy, *pM_blr, *pM_gx, *pM_gy;
    float *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    float *Kring_re, *Kring_im, *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    int *bfs_vis, *bfs_q, bfs_stamp;
    float meta_gain, meta_decay, food_regen, food_uptake, graze_alpha, min_dp, pred_eff, pred_sat;
    float r_halo, sense_gain, eps_W, lam_W, D_W, mut_sigma;
    int step_count;
    unsigned int rng;
} World17;

static World17 *w17_create(const Cfg17 *cfg) {
    World17 *ow = calloc(1, sizeof(World17));
    ow->cfg = *cfg; ow->rng = cfg->seed;
    ow->meta_gain   = 0.042f;
    ow->meta_decay  = 0.0075f;
    ow->food_regen  = 0.0155f;
    ow->food_uptake = 0.10f;
    ow->graze_alpha = 2.40f;
    ow->min_dp      = 0.03f;
    ow->pred_eff    = 0.70f;
    ow->pred_sat    = 0.105f;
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
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = ow->food_regen; p.food_diff = 0.015f; p.food_uptake = ow->food_uptake;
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
    const float ginit[N_G17] = {0.64523f, 0.38367f, 0.52708f, 0.34429f, 0.0f, 0.70f, 0.70f, 0.5f, 0.5f, 0.0f, 0.70f, 0.70f};
    for (int g = 0; g < N_G17; g++) {
        ow->G[g] = malloc(tot * 4); ow->G_next[g] = malloc(tot * 4);
        for (int i = 0; i < tot; i++) ow->G[g][i] = ginit[g];
    }
    for (int c = 0; c < 2; c++) {
        ow->A_bar[c] = malloc(tot * 4); ow->Fx[c] = malloc(tot * 4); ow->Fy[c] = malloc(tot * 4);
    }
    ow->M_post = malloc(tot * 4); ow->winner = malloc(tot * sizeof(int));
    ow->W = calloc(tot, 4); ow->KW_diff = malloc(tot * 4);
    ow->Kp_re = calloc(tot, 4); ow->Kp_im = calloc(tot, 4);
    ow->S_buf = malloc(tot * 4);
    ow->pS_blr = malloc(tot * 4); ow->pS_gx = malloc(tot * 4); ow->pS_gy = malloc(tot * 4);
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
    for (int i = 0; i < tot; i++) ow->w->F_foods[0][i] = 1.0f;
    return ow;
}

static void w17_destroy(World17 *ow) {
    for (int g = 0; g < N_G17; g++) { free(ow->G[g]); free(ow->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(ow->A_bar[c]); free(ow->Fx[c]); free(ow->Fy[c]); }
    free(ow->M_post); free(ow->winner); free(ow->W); free(ow->KW_diff);
    free(ow->Kp_re); free(ow->Kp_im); free(ow->S_buf);
    free(ow->pS_blr); free(ow->pS_gx); free(ow->pS_gy);
    free(ow->pM_blr); free(ow->pM_gx); free(ow->pM_gy);
    free(ow->eat_loss); free(ow->eat_gain); free(ow->eat_in_raw); free(ow->eat_sc_in);
    free(ow->Kring_re); free(ow->Kring_im);
    free(ow->bufH); free(ow->bufC); free(ow->blrH); free(ow->blrC);
    free(ow->gxH); free(ow->gyH); free(ow->gxC); free(ow->gyC);
    free(ow->bfs_vis); free(ow->bfs_q);
    sim_destroy(ow->w); free(ow);
}

static void w17_seed_body(World17 *ow, float cx, float cy, float ang, float pv, float s0, float s1, float sH, float sC, float tag) {
    int N = ow->cfg.N, mask = N - 1;
    sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, ang, 0.9f, &ow->rng);
    for (int dy = -15; dy <= 15; dy++) {
        for (int dx = -15; dx <= 15; dx++) {
            if (dx * dx + dy * dy > 225) continue;
            int idx = (((int)cy + dy) & mask) * N + (((int)cx + dx) & mask);
            ow->G[G_PRED][idx]   = pv;
            ow->G[G_S0][idx]     = s0;
            ow->G[G_S1][idx]     = s1;
            ow->G[G_SEEKH][idx]  = sH;
            ow->G[G_SEEKC][idx]  = sC;
            ow->G[G_NEUTS1][idx] = tag;
        }
    }
}

static void w17_step(World17 *ow, bool enable_food, bool allow_mutations) {
    SimWorld *w = ow->w;
    const SimParams *p = &w->p;
    const Cfg17 *cfg = &ow->cfg;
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
        if (cfg->evolve_morph && k == 1) {
            const float *gh = ow->G[G_H01];
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += map_h01(gh[i])*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        } else if (cfg->evolve_morph && k == 2) {
            const float *gh = ow->G[G_H10];
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += map_h10(gh[i])*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        } else {
            for (int i = 0; i < tot; i++) { float d = w->tmp_re[i]*inv_t - mu; Ud[i] += h0*(2.0f*expf(-d*d*inv2s2)-1.0f); }
        }
    }

    // 2. Per-Channel Shell Potential: S(x) = s0*A0 + s1*A1 (EXACT Newton's 3rd Law, zero extra FFTs!)
    int is_sumlin = (cfg->law == LAW_SUMLIN);
    for (int i = 0; i < tot; i++) {
        float a0 = w->A[0][i], a1 = w->A[1][i], m = a0 + a1;
        w->M[i] = m;
        ow->S_buf[i] = ow->G[G_S0][i] * a0 + ow->G[G_S1][i] * a1;
        float pv = ow->G[G_PRED][i];
        ow->bufH[i] = m * (1.0f - pv);
        ow->bufC[i] = m * pv;
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);
    fft_conv(w, ow->S_buf, ow->Kp_re, ow->Kp_im, ow->pS_blr);
    sobel_grad(ow->pS_blr, ow->pS_gx, ow->pS_gy, N);
    if (is_sumlin) {
        fft_conv(w, w->M, ow->Kp_re, ow->Kp_im, ow->pM_blr);
        sobel_grad(ow->pM_blr, ow->pM_gx, ow->pM_gy, N);
    }
    if (enable_food) {
        fft_conv(w, ow->bufH, ow->Kring_re, ow->Kring_im, ow->blrH);
        fft_conv(w, ow->bufC, ow->Kring_re, ow->Kring_im, ow->blrC);
        sobel_grad(ow->blrH, ow->gxH, ow->gyH, N);
        sobel_grad(ow->blrC, ow->gxC, ow->gyC, N);
    }

    // 3. Per-Channel Flow (Channel c feels its OWN shell s_c!)
    const SpeciesSpec *sp = &p->species[0];
    float half_c = 0.5f * cfg->c_halo;
    for (int c = 0; c < 2; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = ow->Fx[c], *fy = ow->Fy[c];
        const float *g_sc = ow->G[(c == 0) ? G_S0 : G_S1];
        for (int i = 0; i < tot; i++) {
            float m = w->M[i];
            float th = cfg->evolve_morph ? map_theta(ow->G[G_THETA][i]) : sp->theta_A;
            float rep = cfg->evolve_morph ? map_rep(ow->G[G_REP][i]) : sp->rep_scale;
            float r = m / th, a = clampf(r * r, 0.0f, 1.0f);
            float sx = 0, sy = 0, hx = 0, hy = 0;
            if (m > 1e-6f) {
                if (enable_food) {
                    float sH = 2.0f * ow->G[G_SEEKH][i] - 1.0f, sC = 2.0f * ow->G[G_SEEKC][i] - 1.0f;
                    sx = ow->sense_gain * (sH * ow->gxH[i] + sC * ow->gxC[i]);
                    sy = ow->sense_gain * (sH * ow->gyH[i] + sC * ow->gyC[i]);
                    float sl = sqrtf(sx * sx + sy * sy); if (sl > 8.0f) { sx *= 8.0f / sl; sy *= 8.0f / sl; }
                }
                float sc = g_sc[i];
                if (is_sumlin) {
                    hx = -half_c * (sc * ow->pM_gx[i] + ow->pS_gx[i]);
                    hy = -half_c * (sc * ow->pM_gy[i] + ow->pS_gy[i]);
                } else {
                    hx = -cfg->c_halo * sc * ow->pS_gx[i];
                    hy = -cfg->c_halo * sc * ow->pS_gy[i];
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

    // 4. Reintegration + Plantec MIX_STOCHASTIC advection
    memset(w->A_next[0], 0, tot * 4); memset(w->A_next[1], 0, tot * 4); memset(ow->M_post, 0, tot * 4);
    for (int i = 0; i < tot; i++) ow->winner[i] = -1;
    float s_r = p->s_reint;
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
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
    for (int g = 0; g < N_G17; g++) {
        const float *gs = ow->G[g]; float *gd = ow->G_next[g];
        for (int i = 0; i < tot; i++) { int src = ow->winner[i]; gd[i] = (src >= 0) ? gs[src] : gs[i]; }
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G17; g++) { float *tmp = ow->G[g]; ow->G[g] = ow->G_next[g]; ow->G_next[g] = tmp; }

    if (!enable_food) { ow->step_count++; return; }

    // 5. Homeostasis & Food blur
    fft_conv(w, w->A[0], w->Kc_re, w->Kc_im, ow->A_bar[0]);
    fft_conv(w, w->A[1], w->Kc_re, w->Kc_im, ow->A_bar[1]);
    fft_conv(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);

    // 6. Contact Predation (UNIFORM across channels — zero hardcoded jaw!)
    memset(ow->eat_loss, 0, tot * 4); memset(ow->eat_gain, 0, tot * 4);
    if (cfg->lambda_eat > 1e-7f) {
        const float allee_p2 = 0.15f * 0.15f, min_dp = ow->min_dp;
        memset(ow->eat_in_raw, 0, tot * 4);
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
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
        for (int i = 0; i < tot; i++) {
            float inr = ow->eat_in_raw[i];
            if (inr > 1e-10f) {
                float px = fmaxf(ow->G[G_PRED][i], 0.05f);
                float cap = ow->pred_sat * (px * sqrtf(px)) * dt * (w->A[0][i] + w->A[1][i]);
                ow->eat_sc_in[i] = (inr > cap) ? (cap / inr) : 1.0f;
            } else ow->eat_sc_in[i] = 1.0f;
        }
        for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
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
                loss_y += jf; ow->eat_gain[ix] += ow->pred_eff * jf;
            }
            ow->eat_loss[iy] = loss_y;
        }
    }

    // 7. Canonical Metabolism + Waste Reaction
    float m0sq = p->allee_M0 * p->allee_M0;
    float *F0 = w->F_foods[0], *F0n = w->F_foods_next[0], exp_lw = expf(-dt * ow->lam_W);
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x, xm = (x - 1) & mask, xp = (x + 1) & mask;
            float a0 = w->A[0][i], a1 = w->A[1][i], M = a0 + a1;
            float pv = ow->G[G_PRED][i];
            float g_eff = (pv > 1e-6f) ? powf(fmaxf(0.0f, 1.0f - pv), ow->graze_alpha) : 1.0f;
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
                float s0 = g_rate * h0 * a0, s1 = g_rate * h1 * a1; synth = s0 + s1;
                float tot_decay = ow->meta_decay + cfg->mu_W * ow->W[i];
                float n0 = a0 + dt * (s0 - tot_decay * a0), n1 = a1 + dt * (s1 - tot_decay * a1);
                float loss = ow->eat_loss[i];
                if (loss > 0.0f) { float keep = fmaxf(0.0f, 1.0f - loss / M); n0 *= keep; n1 *= keep; }
                float gain = ow->eat_gain[i];
                if (gain > 0.0f) { float wh = h0 + h1 + 1e-6f; n0 += gain * (h0 / wh); n1 += gain * (h1 / wh); synth += gain / dt; }
                n0 = clampf(n0, 0.0f, p->max_local_mass); if (n0 < 1e-6f) n0 = 0.0f;
                n1 = clampf(n1, 0.0f, p->max_local_mass); if (n1 < 1e-6f) n1 = 0.0f;
                w->A[0][i] = n0; w->A[1][i] = n1;
            } else { w->A[0][i] = 0.0f; w->A[1][i] = 0.0f; }
            float f0 = F0[i], lap0 = F0[ym*N+x] + F0[yp*N+x] + F0[y*N+xm] + F0[y*N+xp] - 4.0f * f0;
            F0n[i] = clampf(f0 + dt * (ow->food_regen * (1.0f - f0) - ow->food_uptake * g_eff * M * f0 + p->food_diff * lap0), 0.0f, 1.0f);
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

    // 9. Exact Single-Component Bounded-BFS Mutation (0.0% cross-body spillover!)
    if (allow_mutations && cfg->mut_prob > 0.0f) {
        if (rand01(&ow->rng) < cfg->mut_prob) {
            int rx = (int)(rand01(&ow->rng) * N) & mask, ry = (int)(rand01(&ow->rng) * N) & mask;
            int ci = ry * N + rx;
            if (w->A[0][ci] + w->A[1][ci] > 0.35f) {
                int pool[N_G17], np = 0;
                if (cfg->evolve_morph) { pool[np++]=G_H01; pool[np++]=G_H10; pool[np++]=G_THETA; pool[np++]=G_REP; }
                pool[np++]=G_PRED; pool[np++]=G_S0; pool[np++]=G_S1;
                pool[np++]=G_SEEKH; pool[np++]=G_SEEKC;
                pool[np++]=G_NEUT0; pool[np++]=G_NEUTS0; pool[np++]=G_NEUTS1;
                int g = pool[(int)(rand01(&ow->rng) * np) % np];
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
// STAGE 1A: Exact Leading-Channel Audit & Solo Viability of Asymmetric (s0, s1)
// =========================================================================
static void wrap_centroid(const float *A, int N, double *cx, double *cy, double *m_tot) {
    double sx = 0, cx_c = 0, sy = 0, cy_c = 0, ms = 0;
    double k = 6.283185307 / (double)N;
    for (int y = 0; y < N; y++) {
        double ay = y * k, s_y = sin(ay), c_y = cos(ay);
        for (int x = 0; x < N; x++) {
            float m = A[y * N + x]; if (m <= 1e-5f) continue;
            double ax = x * k;
            sx += m * sin(ax); cx_c += m * cos(ax);
            sy += m * s_y;     cy_c += m * c_y;
            ms += m;
        }
    }
    *m_tot = ms;
    double tx = atan2(sx, cx_c); if (tx < 0) tx += 6.283185307;
    double ty = atan2(sy, cy_c); if (ty < 0) ty += 6.283185307;
    *cx = tx / k; *cy = ty / k;
}

static void run_solo_audit(void) {
    printf("=== EXP 17 STAGE 1A: Leading-Channel Polarity & Solo Viability of Per-Channel (s0, s1) ===\n");
    const float pairs[4][2] = {{0.10f, 0.10f}, {0.85f, 0.85f}, {0.10f, 0.85f}, {0.85f, 0.10f}};
    for (int law = 0; law < 2; law++) {
        for (int pi = 0; pi < 4; pi++) {
            Cfg17 cfg = {128, law, (law == LAW_SUMLIN) ? 180.0f : 120.0f, 0.0f, 0.0f, 0.0f, 0, 17001u};
            World17 *ow = w17_create(&cfg);
            w17_seed_body(ow, 64.0f, 64.0f, 0.0f, 0.0f, pairs[pi][0], pairs[pi][1], 0.5f, 0.5f, 0.0f);
            for (int t = 0; t < 400; t++) w17_step(ow, false, false);
            double prev_x = 0, prev_y = 0, m_sum = 0, spd_sum = 0, lead0_sum = 0, dip_sum = 0;
            int n_samp = 0;
            for (int t = 0; t < 1200; t++) {
                w17_step(ow, false, false);
                if (t % 20 == 0) {
                    double x0, y0, m0, x1, y1, m1;
                    wrap_centroid(ow->w->A[0], 128, &x0, &y0, &m0);
                    wrap_centroid(ow->w->A[1], 128, &x1, &y1, &m1);
                    double mx = (m0 * x0 + m1 * x1) / (m0 + m1 + 1e-9);
                    double my = (m0 * y0 + m1 * y1) / (m0 + m1 + 1e-9);
                    if (t > 0) {
                        double vx = mx - prev_x; if (vx > 64) vx -= 128; if (vx < -64) vx += 128;
                        double vy = my - prev_y; if (vy > 64) vy -= 128; if (vy < -64) vy += 128;
                        double spd = sqrt(vx*vx + vy*vy) / 20.0;
                        double d01x = x0 - x1; if (d01x > 64) d01x -= 128; if (d01x < -64) d01x += 128;
                        double d01y = y0 - y1; if (d01y > 64) d01y -= 128; if (d01y < -64) d01y += 128;
                        double dip = sqrt(d01x*d01x + d01y*d01y);
                        double lead0 = (spd > 1e-4 && dip > 1e-4) ? ((d01x*vx + d01y*vy) / (dip * spd * 20.0)) : 0.0;
                        spd_sum += spd; lead0_sum += lead0; dip_sum += dip; m_sum += (m0 + m1); n_samp++;
                    }
                    prev_x = mx; prev_y = my;
                }
            }
            printf("  %s (s0=%.2f, s1=%.2f) | M=%5.1f | speed=%.3f px/stp | dipole=%.2f px | cos(A0-A1, v)=%+.3f (%s leads!)\n",
                   law == LAW_SUMLIN ? "SUMLIN" : "PROD  ", pairs[pi][0], pairs[pi][1],
                   m_sum/n_samp, spd_sum/n_samp, dip_sum/n_samp, lead0_sum/n_samp,
                   (lead0_sum > 0) ? "A0=FRONT" : "A1=FRONT");
            w17_destroy(ow);
        }
    }
    fflush(stdout);
}

// =========================================================================
// STAGE 1B: 3-Control Mouth Fitness Gate (Mutation OFF, 3 seeds each!)
// =========================================================================
typedef struct {
    int law;
    float c_halo, lam_eat;
    float c0_s0, c0_s1; // Control predator (tag=0.0)
    float m1_s0, m1_s1; // Mouth predator   (tag=1.0)
    unsigned int seed;
    int steps;
    double m0_init, m1_init, m0_end, m1_end, mH_end, sel_1e4;
} GateJob;

static void *run_gate_job(void *arg) {
    GateJob *j = (GateJob *)arg;
    Cfg17 cfg = {256, j->law, j->c_halo, 0.0f, 0.0095f, 0.0f, 0, j->seed};
    World17 *ow = w17_create(&cfg);
    // Seed 20 armored herbivores (p=0.0, s0=s1=0.90)
    for (int k = 0; k < 20; k++) {
        float cx = ((k % 5) + 0.5f) * 51.2f + (rand01(&ow->rng) - 0.5f) * 10.0f;
        float cy = ((k / 5) + 0.5f) * 64.0f + (rand01(&ow->rng) - 0.5f) * 10.0f;
        w17_seed_body(ow, cx, cy, rand01(&ow->rng)*6.283f, 0.0f, 0.90f, 0.90f, 0.50f, 0.45f, 0.5f);
    }
    for (int t = 0; t < 200; t++) w17_step(ow, false, false);
    for (int t = 0; t < 800; t++) w17_step(ow, true, false);

    // Seed 12 predators (6 Control tag=0.0, 6 Mouth tag=1.0) in checkerboard!
    for (int k = 0; k < 12; k++) {
        int is_mouth = (k & 1);
        float cx = ((k % 4) + 0.35f) * 64.0f + (rand01(&ow->rng) - 0.5f) * 8.0f;
        float cy = ((k / 4) + 0.35f) * 85.3f + (rand01(&ow->rng) - 0.5f) * 8.0f;
        w17_seed_body(ow, cx, cy, rand01(&ow->rng)*6.283f, 0.72f,
                      is_mouth ? j->m1_s0 : j->c0_s0, is_mouth ? j->m1_s1 : j->c0_s1,
                      0.65f, 0.45f, is_mouth ? 1.0f : 0.0f);
    }
    ow->cfg.lambda_eat = j->lam_eat;
    int tot = 256 * 256;
    double m0 = 0, m1 = 0, mH = 0;
    for (int i = 0; i < tot; i++) {
        float m = ow->w->A[0][i] + ow->w->A[1][i];
        if (ow->G[G_PRED][i] > 0.45f) { if (ow->G[G_NEUTS1][i] < 0.25f) m0 += m; else if (ow->G[G_NEUTS1][i] > 0.75f) m1 += m; }
    }
    j->m0_init = m0; j->m1_init = m1;
    for (int t = 0; t < j->steps; t++) w17_step(ow, true, false);
    m0 = m1 = mH = 0;
    for (int i = 0; i < tot; i++) {
        float m = ow->w->A[0][i] + ow->w->A[1][i];
        if (ow->G[G_PRED][i] > 0.45f) { if (ow->G[G_NEUTS1][i] < 0.25f) m0 += m; else if (ow->G[G_NEUTS1][i] > 0.75f) m1 += m; }
        else mH += m;
    }
    j->m0_end = m0; j->m1_end = m1; j->mH_end = mH;
    double r0 = (j->m1_init + 1.0) / (j->m0_init + 1.0);
    double r1 = (j->m1_end  + 1.0) / (j->m0_end  + 1.0);
    j->sel_1e4 = (log(r1) - log(r0)) * (10000.0 / (double)j->steps);
    w17_destroy(ow);
    return NULL;
}

static void run_gate_3seeds(const char *label, int law, float c_halo, float lam_eat,
                            float c0_s0, float c0_s1, float m1_s0, float m1_s1, unsigned int base_seed) {
    GateJob jobs[3]; pthread_t th[3];
    for (int k = 0; k < 3; k++) {
        jobs[k] = (GateJob){law, c_halo, lam_eat, c0_s0, c0_s1, m1_s0, m1_s1, base_seed + k*101u, 6000, 0,0,0,0,0,0};
        pthread_create(&th[k], NULL, run_gate_job, &jobs[k]);
    }
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    double ms = (jobs[0].sel_1e4 + jobs[1].sel_1e4 + jobs[2].sel_1e4) / 3.0;
    printf("  %-38s | s_sel/1e4 = %+6.2f [%+5.2f,%+5.2f,%+5.2f] | end M(Ctrl/Mouth/H): %.0f/%.0f/%.0f | %.0f/%.0f/%.0f | %.0f/%.0f/%.0f\n",
           label, ms, jobs[0].sel_1e4, jobs[1].sel_1e4, jobs[2].sel_1e4,
           jobs[0].m0_end, jobs[0].m1_end, jobs[0].mH_end,
           jobs[1].m0_end, jobs[1].m1_end, jobs[1].mH_end,
           jobs[2].m0_end, jobs[2].m1_end, jobs[2].mH_end);
    fflush(stdout);
}

static void run_gates(int front_ch) {
    // front_ch = 0 means A0 leads (mouth = s0=0.10, s1=0.85); front_ch = 1 means A1 leads (mouth = s0=0.85, s1=0.10)
    float m_s0 = (front_ch == 0) ? 0.10f : 0.85f;
    float m_s1 = (front_ch == 0) ? 0.85f : 0.10f;
    float rev_s0 = m_s1, rev_s1 = m_s0;

    printf("\n=== EXP 17 STAGE 1B: 3-Control Mouth Fitness Gate (Front=A%d -> Mouth s0=%.2f,s1=%.2f vs Prey s=0.90, 6k steps, 3 seeds) ===\n",
           front_ch, m_s0, m_s1);
    printf("--- SUMLIN (c_halo=180, lam_eat=2.20) ---\n");
    run_gate_3seeds("SUMLIN G1: Mouth vs Uniform Soft",   LAW_SUMLIN, 180.0f, 2.20f, 0.10f,  0.10f,  m_s0, m_s1, 17101u);
    run_gate_3seeds("SUMLIN G2: Mouth vs Uniform Hard",   LAW_SUMLIN, 180.0f, 2.20f, 0.85f,  0.85f,  m_s0, m_s1, 17201u);
    run_gate_3seeds("SUMLIN G3: Mouth vs Reversed Tail",  LAW_SUMLIN, 180.0f, 2.20f, rev_s0, rev_s1, m_s0, m_s1, 17301u);

    printf("--- PROD (c_halo=120, lam_eat=2.20) ---\n");
    run_gate_3seeds("PROD   G1: Mouth vs Uniform Soft",   LAW_PROD,   120.0f, 2.20f, 0.10f,  0.10f,  m_s0, m_s1, 17401u);
    run_gate_3seeds("PROD   G2: Mouth vs Uniform Hard",   LAW_PROD,   120.0f, 2.20f, 0.85f,  0.85f,  m_s0, m_s1, 17501u);
    run_gate_3seeds("PROD   G3: Mouth vs Reversed Tail",  LAW_PROD,   120.0f, 2.20f, rev_s0, rev_s1, m_s0, m_s1, 17601u);
}

// =========================================================================
// STAGE 2: De Novo Mouth Evolution (3 seeds, 30k steps, uniform s0=s1 init!)
// =========================================================================
typedef struct {
    int law;
    float c_halo, lam_eat, s_init;
    int steps;
    unsigned int seed;
    char out[4096];
} EvoJob;

static void *run_evo_job(void *arg) {
    EvoJob *j = (EvoJob *)arg;
    Cfg17 cfg = {256, j->law, j->c_halo, j->lam_eat, 0.0095f, 0.65f, 0, j->seed};
    World17 *ow = w17_create(&cfg);
    int tot = 256 * 256;
    for (int i = 0; i < tot; i++) {
        ow->G[G_S0][i] = ow->G[G_S1][i] = j->s_init;
        ow->G[G_NEUTS0][i] = ow->G[G_NEUTS1][i] = j->s_init;
    }
    for (int k = 0; k < 20; k++) {
        float cx = ((k % 5) + 0.5f) * 51.2f + (rand01(&ow->rng) - 0.5f) * 10.0f;
        float cy = ((k / 5) + 0.5f) * 64.0f + (rand01(&ow->rng) - 0.5f) * 10.0f;
        sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, rand01(&ow->rng)*6.283f, 0.9f, &ow->rng);
    }
    for (int t = 0; t < 180; t++) w17_step(ow, false, false);

    int pos = 0;
    pos += snprintf(j->out + pos, sizeof(j->out) - pos, "  [%s seed=%u s_init=%.2f cH=%.0f lam=%.2f]\n",
                    j->law == LAW_SUMLIN ? "SUMLIN" : "PROD  ", j->seed, j->s_init, j->c_halo, j->lam_eat);
    for (int t = 1; t <= j->steps; t++) {
        w17_step(ow, true, true);
        if (t % 6000 == 0 || t == j->steps) {
            double mH=0, mC=0, h0=0, h1=0, c0=0, c1=0, n0=0, n1=0, ms=0;
            for (int i = 0; i < tot; i++) {
                float m = ow->w->A[0][i] + ow->w->A[1][i]; if (m <= 1e-6f) continue;
                ms += m; n0 += m * ow->G[G_NEUTS0][i]; n1 += m * ow->G[G_NEUTS1][i];
                if (ow->G[G_PRED][i] < 0.25f) { mH += m; h0 += m*ow->G[G_S0][i]; h1 += m*ow->G[G_S1][i]; }
                else if (ow->G[G_PRED][i] > 0.50f) { mC += m; c0 += m*ow->G[G_S0][i]; c1 += m*ow->G[G_S1][i]; }
            }
            double hs0 = mH>1 ? h0/mH : NAN, hs1 = mH>1 ? h1/mH : NAN;
            double cs0 = mC>1 ? c0/mC : NAN, cs1 = mC>1 ? c1/mC : NAN;
            double ns0 = ms>1 ? n0/ms : 0, ns1 = ms>1 ? n1/ms : 0;
            pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                "    t=%5d | M=%5.0f H=%2.0f%% C=%2.0f%% | Herb(s0=%.3f s1=%.3f d=%+.3f) | Carn(s0=%.3f s1=%.3f d=%+.3f) | Neut(d=%+.3f)\n",
                t, ms, 100*mH/(ms+1), 100*mC/(ms+1), hs0, hs1, hs0-hs1, cs0, cs1, cs0-cs1, ns0-ns1);
        }
    }
    w17_destroy(ow);
    return NULL;
}

static void run_evolve(int law, float c_halo, float lam_eat, float s_init) {
    printf("=== EXP 17 STAGE 2: De Novo Mouth Evolution (%s, cH=%.0f, lam=%.2f, s_init=%.2f, 30k steps, 3 seeds) ===\n",
           law == LAW_SUMLIN ? "SUMLIN" : "PROD", c_halo, lam_eat, s_init);
    EvoJob jobs[3]; pthread_t th[3];
    for (int k = 0; k < 3; k++) {
        jobs[k] = (EvoJob){law, c_halo, lam_eat, s_init, 30000, 17801u + k*101u, ""};
        pthread_create(&th[k], NULL, run_evo_job, &jobs[k]);
    }
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    for (int k = 0; k < 3; k++) printf("%s", jobs[k].out);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1 && !strcmp(argv[1], "--mode") && argc > 2) ? argv[2] : "solo";
    if (!strcmp(mode, "solo")) {
        run_solo_audit();
    } else if (!strcmp(mode, "gate")) {
        int front_ch = (argc > 3) ? atoi(argv[3]) : 0;
        run_gates(front_ch);
    } else if (!strcmp(mode, "evolve")) {
        int law = (argc > 3 && !strcmp(argv[3], "prod")) ? LAW_PROD : LAW_SUMLIN;
        float cH = (argc > 4) ? (float)atof(argv[4]) : ((law == LAW_SUMLIN) ? 180.0f : 120.0f);
        float lam = (argc > 5) ? (float)atof(argv[5]) : 2.20f;
        float s0 = (argc > 6) ? (float)atof(argv[6]) : 0.70f;
        run_evolve(law, cH, lam, s0);
    }
    return 0;
}
