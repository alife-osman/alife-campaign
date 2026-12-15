#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

// =========================================================================
// EXP 14: Sum-of-Squares Repulsion Rule 1/2(s_i^2 + s_j^2) vs Product (s_i * s_j)
//         with Exact Single-Component BFS Mutations (0.0% Cross-Body Spillover!)
//
// Physics comparison (identical pairwise strength s^2 at uniform s = 0.65!):
//   MODE_PROD  (Exp 12): F_plat = -c * s(x) * grad(K_plat * (s * M))
//     -> pair weight = s_i * s_j (s_C -> 0 completely bypasses prey armor s_H = 1!)
//   MODE_SUMSQ (Exp 14): F_plat = -(c/2) * [ s(x)^2 * grad(K_plat * M) + grad(K_plat * (s^2 * M)) ]
//     -> pair weight = 1/2 * (s_i^2 + s_j^2) (exact Newton's 3rd law!
//        Even at s_C = 0, armored prey s_H = 1 retains 0.50 repulsive shield,
//        and raising s_H: 0.5 -> 1.0 quadruples defense against s_C = 0 predators!)
//
// Upgrade: Exact single-component BFS mutation (mutates ONLY pixels connected to
//   seed pixel (rx, ry) with M > 0.05, capped at 600 px) -> 0.0% multi-body spillover!
//
// Modes:
//   --mode ctrl    : Predator-free free-ride control (3 paired seeds PROD vs SUMSQ, 20k steps)
//   --mode arms    : Emergent predation & shell arms race (3 paired seeds PROD vs SUMSQ, 24k steps)
//                    + saves smooth native 256x256 stride=3 cinema clip of SUMSQ seed 1!
// =========================================================================

#define N_G14 10
#define G_H01   0
#define G_H10   1
#define G_THETA 2
#define G_REP   3
#define G_PRED  4
#define G_SHELL 5
#define G_SEEKH 6
#define G_SEEKC 7
#define G_NEUT0 8
#define G_NEUTM 9

#define SHELL_PROD  0
#define SHELL_SUMSQ 1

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

static const float GENE_INIT[N_G14] = {
    0.64523f, // g_h01
    0.38367f, // g_h10
    0.52708f, // g_theta
    0.34429f, // g_rep
    0.00000f, // g_pred  (100% pure herbivore)
    0.65000f, // g_shell (init s = 0.65)
    0.50000f, // g_seekH (blind)
    0.50000f, // g_seekC (blind)
    0.00000f, // g_neut0 (boundary neutral)
    0.50000f  // g_neutM (interior neutral)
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
    int shell_mode; // SHELL_PROD or SHELL_SUMSQ
    float food_regen;
    float lambda_eat;
    float c_halo;
    float graze_alpha;
    float mu_W;
    float mut_prob;
    unsigned int seed;
} Cfg14;

typedef struct {
    Cfg14 cfg;
    SimWorld *w;
    float *G[N_G14], *G_next[N_G14];
    float *A_bar[2], *Fx[2], *Fy[2], *M_post;
    int *winner;
    // Waste
    float *W, *KW_diff;
    // Shell plateau (supports both PROD and SUMSQ!)
    float *Kp_re, *Kp_im;
    float *sM_buf, *p_blr, *p_gx, *p_gy;
    float *pM_blr, *pM_gx, *pM_gy; // for SUMSQ: K_plat * M
    // Predation
    float *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    // Sensory ring
    float *Kring_re, *Kring_im, *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    // BFS mutation scratch (O(1) stamp via generation counter, zero memset!)
    int *bfs_vis, *bfs_q;
    int bfs_stamp;
    // Frozen physics constants
    float meta_gain, meta_decay, food_uptake, min_dp, pred_eff, pred_sat;
    float r_halo, sense_gain, eps_W, lam_W, D_W, mut_sigma;
    double audit_loss, audit_gain;
    int step_count;
    unsigned int rng;
} World14;

static World14 *w14_create(const Cfg14 *cfg) {
    World14 *ow = calloc(1, sizeof(World14));
    ow->cfg = *cfg;
    ow->rng = cfg->seed;
    ow->meta_gain   = 0.042f;
    ow->meta_decay  = 0.0075f;
    ow->food_uptake = 0.10f;
    ow->min_dp      = 0.03f;
    ow->pred_eff    = 0.70f;
    ow->pred_sat    = 0.135f;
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
    for (int g = 0; g < N_G14; g++) {
        ow->G[g] = malloc(tot * 4); ow->G_next[g] = malloc(tot * 4);
        for (int i = 0; i < tot; i++) ow->G[g][i] = GENE_INIT[g];
    }
    for (int c = 0; c < 2; c++) {
        ow->A_bar[c] = malloc(tot * 4); ow->Fx[c] = malloc(tot * 4); ow->Fy[c] = malloc(tot * 4);
    }
    ow->M_post = malloc(tot * 4); ow->winner = malloc(tot * sizeof(int));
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
    ow->bfs_vis = calloc(tot, sizeof(int));
    ow->bfs_q   = malloc(tot * sizeof(int));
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

    // Seed 16 clonal blind Medusa ancestors
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 4; gx++) {
            float cx = (gx + 0.5f) * (N / 4.0f) + (rand01(&ow->rng) - 0.5f) * 14.0f;
            float cy = (gy + 0.5f) * (N / 4.0f) + (rand01(&ow->rng) - 0.5f) * 14.0f;
            float ang = rand01(&ow->rng) * 6.2831853f;
            sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, ang, 0.9f, &ow->rng);
        }
    }
    for (int s = 0; s < 180; s++) sim_step(ow->w);
    ow->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) ow->w->F_foods[0][i] = 1.0f;
    return ow;
}

static void w14_destroy(World14 *ow) {
    for (int g = 0; g < N_G14; g++) { free(ow->G[g]); free(ow->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(ow->A_bar[c]); free(ow->Fx[c]); free(ow->Fy[c]); }
    free(ow->M_post); free(ow->winner); free(ow->W); free(ow->KW_diff);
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

static void w14_step(World14 *ow, bool allow_mutations) {
    SimWorld *w = ow->w;
    const SimParams *p = &w->p;
    const Cfg14 *cfg = &ow->cfg;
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

    // 2. Shell Plateau (PROD vs SUMSQ!) + Outer Sensory Ring
    int is_sumsq = (cfg->shell_mode == SHELL_SUMSQ);
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        w->M[i] = m;
        float sv = ow->G[G_SHELL][i];
        ow->sM_buf[i] = is_sumsq ? (sv * sv * m) : (sv * m);
        float pv = ow->G[G_PRED][i];
        ow->bufH[i] = m * (1.0f - pv);
        ow->bufC[i] = m * pv;
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);
    fft_conv(w, ow->sM_buf, ow->Kp_re, ow->Kp_im, ow->p_blr);
    sobel_grad(ow->p_blr, ow->p_gx, ow->p_gy, N);
    if (is_sumsq) {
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
                if (is_sumsq) {
                    float s2 = sv * sv;
                    hx = -half_c * (s2 * ow->pM_gx[i] + ow->p_gx[i]);
                    hy = -half_c * (s2 * ow->pM_gy[i] + ow->p_gy[i]);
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

    // 4. Reintegration + deferred winner reservoir advection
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
    for (int g = 0; g < N_G14; g++) {
        const float *gs = ow->G[g]; float *gd = ow->G_next[g];
        for (int i = 0; i < tot; i++) { int src = ow->winner[i]; gd[i] = (src >= 0) ? gs[src] : gs[i]; }
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G14; g++) { float *tmp = ow->G[g]; ow->G[g] = ow->G_next[g]; ow->G_next[g] = tmp; }

    // 5. Homeostasis & Food circulation blur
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

    // 7. Canonical Metabolism + Waste Reaction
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
    memcpy(w->tmp_re, ow->W, tot * 4); memset(w->tmp_im, 0, tot * 4);
    DSPSplitComplex wb = { w->tmp_re, w->tmp_im };
    vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
    for (int i = 0; i < tot; i++) { float m = ow->KW_diff[i]; w->tmp_re[i] *= m; w->tmp_im[i] *= m; }
    vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
    for (int i = 0; i < tot; i++) ow->W[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);

    // 9. Exact Single-Component BFS Whole-Body Mutation (0.0% cross-body spillover!)
    if (allow_mutations && cfg->mut_prob > 0.0f) {
        if (rand01(&ow->rng) < cfg->mut_prob) {
            int rx = (int)(rand01(&ow->rng) * N) & mask;
            int ry = (int)(rand01(&ow->rng) * N) & mask;
            int ci = ry * N + rx;
            if (w->A[0][ci] + w->A[1][ci] > 0.35f) {
                int g = (int)(rand01(&ow->rng) * N_G14) % N_G14;
                float new_val = reflect01(ow->G[g][ci] + ow->mut_sigma * randn(&ow->rng));
                int st = ++ow->bfs_stamp;
                if (st > 2000000000) { memset(ow->bfs_vis, 0, tot * sizeof(int)); st = ow->bfs_stamp = 1; }
                int qh = 0, qt = 0;
                ow->bfs_vis[ci] = st;
                ow->bfs_q[qt++] = ci;
                ow->G[g][ci] = new_val;
                const int d4x[4] = {-1, 1, 0, 0}, d4y[4] = {0, 0, -1, 1};
                while (qh < qt && qt < 600) {
                    int cur = ow->bfs_q[qh++], cx = cur & mask, cy = cur / N;
                    for (int d = 0; d < 4; d++) {
                        int ni = ((cy + d4y[d]) & mask) * N + ((cx + d4x[d]) & mask);
                        if (ow->bfs_vis[ni] != st && (w->A[0][ni] + w->A[1][ni]) > 0.05f) {
                            ow->bfs_vis[ni] = st;
                            ow->G[g][ni] = new_val;
                            if (qt < 600) ow->bfs_q[qt++] = ni;
                        }
                    }
                }
            }
        }
    }
    ow->step_count++;
}

typedef struct {
    int N_creatures;
    double mass, fH, fMid, fC, p, n0, nM;
    double s_all, sH, sC, th, rep;
} Stats14;

static Stats14 stats14(World14 *ow) {
    Stats14 st; memset(&st, 0, sizeof(st));
    FrameTelemetry *ft = calloc(1, sizeof(FrameTelemetry));
    sim_analyze(ow->w, 0.15f, 8.0f, ft, false);
    st.N_creatures = ft->count; free(ft);
    int tot = ow->cfg.N * ow->cfg.N;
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
    return st;
}

// Cinema recorder for winning SUMSQ run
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

static void record_tail_cinema(World14 *ow, const char *alife_path, const char *json_path, int n_frames, int stride) {
    int N = ow->cfg.N, tot = N * N;
    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    AlifeHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1; h.sim_N = N; h.rec_N = N; h.n_channels = 12;
    h.n_frames = n_frames; h.frame_stride = stride;
    h.dt = 0.25f; h.max_A = 3.0f; h.max_W = 1.5f; h.flags = 15;
    fwrite(&h, sizeof(h), 1, fp);
    fprintf(jfp, "{\"label\":\"Exp 14 Sum-of-Squares Shell Arms Race (native 256x256, stride=3)\",\"sim_N\":256,\"rec_N\":256,\"frame_stride\":3,\"frames\":[\n");
    size_t pbytes = (size_t)tot * 4;
    uint8_t *buf = malloc(pbytes * 3);
    for (int fr = 0; fr < n_frames; fr++) {
        if (fr > 0) for (int s = 0; s < stride; s++) w14_step(ow, true);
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
        Stats14 st = stats14(ow);
        fprintf(jfp, "%s{\"t\":%u,\"N\":%d,\"M\":%.1f,\"fH\":%.4f,\"fM\":%.4f,\"fC\":%.4f,\"p\":%.4f,\"n0\":%.4f,\"nTR\":0.0,\"nBL\":0.0,\"sH\":",
                fr == 0 ? "  " : ",\n  ", step, st.N_creatures, st.mass, st.fH, st.fMid, st.fC, st.p, st.n0);
        if (isnan(st.sH)) fprintf(jfp, "null"); else fprintf(jfp, "%.3f", st.sH);
        fprintf(jfp, ",\"sC\":");
        if (isnan(st.sC)) fprintf(jfp, "null"); else fprintf(jfp, "%.3f", st.sC);
        fprintf(jfp, ",\"thTL\":%.3f,\"thTR\":%.3f}", st.th, st.th);
    }
    fprintf(jfp, "\n]}\n");
    fclose(fp); fclose(jfp); free(buf);
}

typedef struct {
    int shell_mode;
    float lam_eat;
    int steps;
    unsigned int seed;
    int record_cinema;
    char out[2048];
    Stats14 fin;
    double mean_sH_late, mean_sC_late, mean_gap_late;
    int n_both_late;
} Job14;

static void *run_job14(void *arg) {
    Job14 *j = (Job14 *)arg;
    Cfg14 cfg = {256, j->shell_mode, 0.0155f, j->lam_eat, 75.0f, 2.35f, 0.0115f, 0.55f, j->seed};
    World14 *ow = w14_create(&cfg);
    int pos = 0;
    pos += snprintf(j->out + pos, sizeof(j->out) - pos, "  [%s seed=%u lamEat=%.2f]\n",
                    j->shell_mode == SHELL_SUMSQ ? "SUMSQ" : "PROD ", j->seed, j->lam_eat);
    double sum_sH = 0, sum_sC = 0, sum_gap = 0;
    int n_both = 0;
    for (int t = 1; t <= j->steps; t++) {
        w14_step(ow, true);
        if (t >= j->steps / 2 && t % 500 == 0) {
            Stats14 st = stats14(ow);
            if (!isnan(st.sH) && !isnan(st.sC) && st.fC >= 0.05) {
                sum_sH += st.sH; sum_sC += st.sC; sum_gap += (st.sH - st.sC); n_both++;
            }
        }
        if (t % 6000 == 0 || t == j->steps) {
            Stats14 st = stats14(ow);
            pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                "    t=%5d | N=%2d M=%5.0f | H=%3.0f%% Mid=%2.0f%% C=%2.0f%% p=%.3f(n0=%.3f) | s=%.3f [H=%.3f C=%.3f d=%+.3f] | th=%.2f rep=%.2f nM=%.2f\n",
                t, st.N_creatures, st.mass, 100*st.fH, 100*st.fMid, 100*st.fC,
                st.p, st.n0, st.s_all, st.sH, st.sC, st.sH - st.sC, st.th, st.rep, st.nM);
            if (t == j->steps) j->fin = st;
        }
    }
    j->n_both_late = n_both;
    j->mean_sH_late = n_both ? sum_sH / n_both : j->fin.sH;
    j->mean_sC_late = n_both ? sum_sC / n_both : j->fin.sC;
    j->mean_gap_late = n_both ? sum_gap / n_both : NAN;

    if (j->record_cinema) {
        record_tail_cinema(ow,
            "/Users/aosman/alife-campaign/results/cinema_sumsq_arms_256.alife",
            "/Users/aosman/alife-campaign/results/cinema_sumsq_arms_256.json", 180, 3);
        pos += snprintf(j->out + pos, sizeof(j->out) - pos, "    [Saved 180-frame stride=3 cinema clip: cinema_sumsq_arms_256.alife]\n");
    }
    w14_destroy(ow);
    return NULL;
}

static void run_batch(Job14 *jobs, int n) {
    for (int i = 0; i < n; i += 3) {
        int cnt = (n - i < 3) ? (n - i) : 3;
        pthread_t th[3];
        for (int k = 0; k < cnt; k++) pthread_create(&th[k], NULL, run_job14, &jobs[i + k]);
        for (int k = 0; k < cnt; k++) pthread_join(th[k], NULL);
        for (int k = 0; k < cnt; k++) printf("%s", jobs[i + k].out);
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1 && !strcmp(argv[1], "--mode") && argc > 2) ? argv[2] : "ctrl";
    if (!strcmp(mode, "ctrl")) {
        printf("=== EXP 14 TEST 1: Predator-Free Free-Ride Control (PROD vs SUMSQ, BFS Mut, 18k steps, 3 paired seeds) ===\n");
        Job14 jobs[6] = {
            {SHELL_PROD,  0.0f, 18000, 14101u, 0, "", {0}, 0,0,0,0},
            {SHELL_PROD,  0.0f, 18000, 14102u, 0, "", {0}, 0,0,0,0},
            {SHELL_PROD,  0.0f, 18000, 14103u, 0, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 0.0f, 18000, 14101u, 0, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 0.0f, 18000, 14102u, 0, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 0.0f, 18000, 14103u, 0, "", {0}, 0,0,0,0},
        };
        run_batch(jobs, 6);
        double mP = (jobs[0].fin.s_all + jobs[1].fin.s_all + jobs[2].fin.s_all) / 3.0;
        double mS = (jobs[3].fin.s_all + jobs[4].fin.s_all + jobs[5].fin.s_all) / 3.0;
        printf("SUMMARY CTRL (init s=0.650): PROD mean s = %.3f [%.3f, %.3f, %.3f] | SUMSQ mean s = %.3f [%.3f, %.3f, %.3f]\n",
               mP, jobs[0].fin.s_all, jobs[1].fin.s_all, jobs[2].fin.s_all,
               mS, jobs[3].fin.s_all, jobs[4].fin.s_all, jobs[5].fin.s_all);
    } else if (!strcmp(mode, "arms")) {
        printf("=== EXP 14 TEST 2: Predation & Shell Arms Race (PROD vs SUMSQ, BFS Mut, 24k steps, 3 paired seeds) ===\n");
        Job14 jobs[6] = {
            {SHELL_PROD,  2.85f, 24000, 14201u, 0, "", {0}, 0,0,0,0},
            {SHELL_PROD,  2.85f, 24000, 14202u, 0, "", {0}, 0,0,0,0},
            {SHELL_PROD,  2.85f, 24000, 14203u, 0, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 2.85f, 24000, 14201u, 1, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 2.85f, 24000, 14202u, 0, "", {0}, 0,0,0,0},
            {SHELL_SUMSQ, 2.85f, 24000, 14203u, 0, "", {0}, 0,0,0,0},
        };
        run_batch(jobs, 6);
        printf("SUMMARY ARMS (late-half t=12k..24k averages where fC>=5%%):\n");
        for (int i = 0; i < 6; i++) {
            printf("  %s seed=%u | n_pts=%2d | mean sH=%.3f  mean sC=%.3f  mean(sH-sC)=%+.3f | end H=%.0f%% C=%.0f%% M=%.0f\n",
                   jobs[i].shell_mode == SHELL_SUMSQ ? "SUMSQ" : "PROD ", jobs[i].seed,
                   jobs[i].n_both_late, jobs[i].mean_sH_late, jobs[i].mean_sC_late, jobs[i].mean_gap_late,
                   100*jobs[i].fin.fH, 100*jobs[i].fin.fC, jobs[i].fin.mass);
        }
    }
    return 0;
}
