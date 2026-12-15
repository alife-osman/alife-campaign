#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

// =========================================================================
// EXP 13: Causal Membrane & Morphology Transplant Common-Garden + Audits
//         (Frozen Exp 12 Physics, Zero Mutation, Exact Extracted t=23.55k Genomes!)
//
// Directly tests ChatGPT's ecological sorting vs. adaptation hypothesis on
// Exp 12 (seed=12512, t=23,550 right before the F1 guild turnover):
//   Extracted guilds from results/open_world_512.alife @ t=23,550:
//     F0 Herbivore (Armored Compact Dart):
//       h01=0.624, h10=0.390, theta=0.615, rep=0.485, n=0.102, p=0.026, s=0.708, seekH=0.573, seekC=0.473
//     F1 Herbivore (Soft-Shelled Wide Glider):
//       h01=0.665, h10=0.390, theta=0.349, rep=0.485, n=0.776, p=0.041, s=0.581, seekH=0.513, seekC=0.529
//     C  Carnivore (Evolved Hunter):
//       h01=0.678, h10=0.390, theta=0.522, rep=0.485, n=0.581, p=0.683, s=0.647, seekH=0.607, seekC=0.464
//
// Modes:
//   --mode part_ab : 2x2 Membrane Transplant (s=0.708 vs 0.581) in F0 & F1, +/- Predators
//                  + Morphology Transplant (theta=0.615 vs 0.349) in F1, +/- Predators (3 seeds each)
//   --mode part_c  : 4-Biome Cross-Guild Rescue (Original vs +Membrane vs +Membrane+Dart, 3 seeds each)
//   --mode audits  : Audit D1 (mut_rad=12 cross-body overlap rate) + Audit D2 (realized post-metabolic
//                    predation efficiency vs intended flux 0.700000)
//   --mode cinema  : Record silky native-resolution stride=3 real-time .alife clip for Replay Studio!
// =========================================================================

#define N_G12 11
#define G_H01   0
#define G_H10   1
#define G_THETA 2
#define G_REP   3
#define G_NICHE 4
#define G_PRED  5
#define G_SHELL 6
#define G_SEEKH 7
#define G_SEEKC 8
#define G_NEUT0 9
#define G_TAG   10 // Exact passive lineage tag (0.0 = variant 0, 1.0 = variant 1, 0.5 = predator)

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float rand01(unsigned int *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static inline float map_h01(float g)   { return 0.85f + 0.65f * g; }
static inline float map_h10(float g)   { return 0.75f + 0.60f * g; }
static inline float map_theta(float g) { return 1.15f + 1.30f * g; }
static inline float map_rep(float g)   { return 6.50f + 10.0f * g; }

typedef struct {
    float g[N_G12];
} Genome11;

// Exact t=23,550 extracted guild genomes
static Genome11 make_genome(float h01, float h10, float th, float rep,
                            float n, float p, float s, float sH, float sC, float tag) {
    Genome11 x;
    x.g[G_H01] = h01; x.g[G_H10] = h10; x.g[G_THETA] = th; x.g[G_REP] = rep;
    x.g[G_NICHE] = n; x.g[G_PRED] = p; x.g[G_SHELL] = s;
    x.g[G_SEEKH] = sH; x.g[G_SEEKC] = sC; x.g[G_NEUT0] = 0.0f; x.g[G_TAG] = tag;
    return x;
}

static Genome11 G_F0_STRONG(float tag) { return make_genome(0.624f, 0.390f, 0.615f, 0.485f, 0.102f, 0.026f, 0.708f, 0.573f, 0.473f, tag); }
static Genome11 G_F0_WEAK  (float tag) { return make_genome(0.624f, 0.390f, 0.615f, 0.485f, 0.102f, 0.026f, 0.581f, 0.573f, 0.473f, tag); }
static Genome11 G_F1_WEAK  (float tag) { return make_genome(0.665f, 0.390f, 0.349f, 0.485f, 0.776f, 0.041f, 0.581f, 0.513f, 0.529f, tag); }
static Genome11 G_F1_STRONG(float tag) { return make_genome(0.665f, 0.390f, 0.349f, 0.485f, 0.776f, 0.041f, 0.708f, 0.513f, 0.529f, tag); }
static Genome11 G_F1_DART_W(float tag) { return make_genome(0.665f, 0.390f, 0.615f, 0.485f, 0.776f, 0.041f, 0.581f, 0.513f, 0.529f, tag); }
static Genome11 G_F1_DART_S(float tag) { return make_genome(0.665f, 0.390f, 0.615f, 0.485f, 0.776f, 0.041f, 0.708f, 0.513f, 0.529f, tag); }
static Genome11 G_CARN     (float tag) { return make_genome(0.678f, 0.390f, 0.522f, 0.485f, 0.581f, 0.683f, 0.647f, 0.607f, 0.464f, tag); }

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
    memcpy(w->tmp_re, src, tot * sizeof(float));
    memset(w->tmp_im, 0, tot * sizeof(float));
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
    int biome_mode; // 0 = uniform F0 Reef, 1 = uniform F1 Bloom, 2 = exact Exp 12 4-biome ocean
    float rF_base;
    float lambda_eat;
    unsigned int seed;
} Cfg13;

typedef struct {
    Cfg13 cfg;
    SimWorld *w;
    float *G[N_G12], *G_next[N_G12];
    float *A_bar[2], *Fx[2], *Fy[2], *M_post;
    int *winner;
    float *rF0_map, *rF1_map, *lamW_map, *W, *KW_diff;
    float *Kp_re, *Kp_im, *sM_buf, *p_blr, *p_gx, *p_gy;
    float *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    float *Kring_re, *Kring_im, *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    // Exact Exp 12 frozen physics constants
    float meta_gain, meta_decay, food_uptake, niche_alpha, graze_alpha, min_dp, pred_eff, pred_sat;
    float c_halo, r_halo, sense_gain, eps_W, lam_W, D_W, mu_W;
    // Audits: intended vs realized post-metabolism predation
    double audit_int_loss, audit_int_gain;
    double audit_real_loss, audit_real_gain;
    int step_count;
    unsigned int rng;
} World13;

static World13 *w13_create(const Cfg13 *cfg) {
    World13 *ow = calloc(1, sizeof(World13));
    ow->cfg = *cfg;
    ow->rng = cfg->seed;
    // Exact frozen Exp 12 flagship constants!
    ow->meta_gain   = 0.046f;
    ow->meta_decay  = 0.0075f;
    ow->food_uptake = 0.10f;
    ow->niche_alpha = 1.55f;
    ow->graze_alpha = 2.30f;
    ow->min_dp      = 0.03f;
    ow->pred_eff    = 0.70f;
    ow->pred_sat    = 0.135f;
    ow->c_halo      = 72.0f;
    ow->r_halo      = 15.0f;
    ow->sense_gain  = 5.5f;
    ow->eps_W       = 1.0f;
    ow->lam_W       = 0.0100f;
    ow->D_W         = 0.42f;
    ow->mu_W        = 0.0115f;

    SimParams p; memset(&p, 0, sizeof(p));
    p.N = cfg->N; int l2 = 0, t = cfg->N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.K_count = 4; p.R = 13.0f; p.dt = 0.25f; p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f; p.n_steric = 2.0f; p.flow_scale = 22.5024f; p.rep_scale = 9.9429f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 2;
    p.food_regen = cfg->rF_base; p.food_diff = 0.015f; p.food_uptake = ow->food_uptake;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 1;
    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p.kernels, med, sizeof(med));
    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1,1}, {0,0},
        ow->meta_gain, ow->meta_decay, 1.5f, 0.22f, -1, 0, 0, 0, false, 0, 0, 0};

    ow->w = sim_create(&p);
    int N = cfg->N, tot = N * N;
    for (int g = 0; g < N_G12; g++) {
        ow->G[g] = calloc(tot, sizeof(float));
        ow->G_next[g] = calloc(tot, sizeof(float));
    }
    for (int c = 0; c < 2; c++) {
        ow->A_bar[c] = malloc(tot * 4); ow->Fx[c] = malloc(tot * 4); ow->Fy[c] = malloc(tot * 4);
    }
    ow->M_post = malloc(tot * 4); ow->winner = malloc(tot * sizeof(int));
    ow->rF0_map = malloc(tot * 4); ow->rF1_map = malloc(tot * 4); ow->lamW_map = malloc(tot * 4);
    ow->W = calloc(tot, 4); ow->KW_diff = malloc(tot * 4);
    ow->Kp_re = calloc(tot, 4); ow->Kp_im = calloc(tot, 4); ow->sM_buf = malloc(tot * 4);
    ow->p_blr = malloc(tot * 4); ow->p_gx = malloc(tot * 4); ow->p_gy = malloc(tot * 4);
    ow->eat_loss = malloc(tot * 4); ow->eat_gain = malloc(tot * 4);
    ow->eat_in_raw = malloc(tot * 4); ow->eat_sc_in = malloc(tot * 4);
    ow->Kring_re = calloc(tot, 4); ow->Kring_im = calloc(tot, 4);
    ow->bufH = malloc(tot * 4); ow->bufC = malloc(tot * 4);
    ow->blrH = malloc(tot * 4); ow->blrC = malloc(tot * 4);
    ow->gxH = malloc(tot * 4); ow->gyH = malloc(tot * 4);
    ow->gxC = malloc(tot * 4); ow->gyC = malloc(tot * 4);

    // Biome map
    for (int y = 0; y < N; y++) {
        float v = (float)y / (float)N;
        float qY = 0.5f + 0.5f * tanhf(3.0f * sinf(6.2831853f * v));
        for (int x = 0; x < N; x++) {
            float u = (float)x / (float)N;
            float qX = 0.5f + 0.5f * tanhf(3.0f * sinf(6.2831853f * u));
            int i = y * N + x;
            if (cfg->biome_mode == 0) {
                ow->rF0_map[i] = cfg->rF_base; ow->rF1_map[i] = 0.0f; ow->lamW_map[i] = ow->lam_W;
            } else if (cfg->biome_mode == 1) {
                ow->rF0_map[i] = 0.0f; ow->rF1_map[i] = cfg->rF_base; ow->lamW_map[i] = ow->lam_W;
            } else {
                float wTL = qX * qY, wTR = (1.0f - qX) * qY, wBL = qX * (1.0f - qY), wBR = (1.0f - qX) * (1.0f - qY);
                ow->rF0_map[i]  = cfg->rF_base * (0.35f * wTL + 1.75f * wTR + 0.00f * wBL + 0.95f * wBR);
                ow->rF1_map[i]  = cfg->rF_base * (0.00f * wTL + 0.00f * wTR + 1.75f * wBL + 0.95f * wBR);
                ow->lamW_map[i] = ow->lam_W    * (1.60f * wTL + 0.65f * wTR + 0.85f * wBL + 1.00f * wBR);
            }
            ow->w->F_foods[0][i] = (ow->rF0_map[i] > 1e-6f) ? 1.0f : 0.0f;
            ow->w->F_foods[1][i] = (ow->rF1_map[i] > 1e-6f) ? 1.0f : 0.0f;
        }
    }

    // FFT diffusion for W
    float kscale = 6.283185307f / (float)N;
    for (int y = 0; y < N; y++) {
        int ky = (y <= N / 2) ? y : y - N; float kfy = (float)ky * kscale;
        for (int x = 0; x < N; x++) {
            int kx = (x <= N / 2) ? x : x - N; float kfx = (float)kx * kscale;
            ow->KW_diff[y * N + x] = expf(-p.dt * ow->D_W * (kfx * kfx + kfy * kfy));
        }
    }
    // Plateau kernel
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

    // Outer sensory ring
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

static void w13_destroy(World13 *ow) {
    for (int g = 0; g < N_G12; g++) { free(ow->G[g]); free(ow->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(ow->A_bar[c]); free(ow->Fx[c]); free(ow->Fy[c]); }
    free(ow->M_post); free(ow->winner);
    free(ow->rF0_map); free(ow->rF1_map); free(ow->lamW_map); free(ow->W); free(ow->KW_diff);
    free(ow->Kp_re); free(ow->Kp_im); free(ow->sM_buf); free(ow->p_blr); free(ow->p_gx); free(ow->p_gy);
    free(ow->eat_loss); free(ow->eat_gain); free(ow->eat_in_raw); free(ow->eat_sc_in);
    free(ow->Kring_re); free(ow->Kring_im);
    free(ow->bufH); free(ow->bufC); free(ow->blrH); free(ow->blrC);
    free(ow->gxH); free(ow->gyH); free(ow->gxC); free(ow->gyC);
    sim_destroy(ow->w); free(ow);
}

static void w13_seed_creature(World13 *ow, float cx, float cy, const Genome11 *gen) {
    int N = ow->cfg.N, mask = N - 1;
    float ang = rand01(&ow->rng) * 6.2831853f;
    sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, ang, 0.9f, &ow->rng);
    for (int dy = -15; dy <= 15; dy++) {
        for (int dx = -15; dx <= 15; dx++) {
            if (dx * dx + dy * dy > 225) continue;
            int idx = (((int)cy + dy) & mask) * N + (((int)cx + dx) & mask);
            for (int g = 0; g < N_G12; g++) ow->G[g][idx] = gen->g[g];
        }
    }
}

static void w13_step(World13 *ow, bool enable_pred_and_food) {
    SimWorld *w = ow->w;
    const SimParams *p = &w->p;
    int N = p->N, tot = N * N, mask = N - 1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    // 1. Lenia U with evolvable h01, h10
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

    // 2. Symmetric shell plateau + sensory ring
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        w->M[i] = m;
        ow->sM_buf[i] = ow->G[G_SHELL][i] * m;
        float pv = ow->G[G_PRED][i];
        ow->bufH[i] = m * (1.0f - pv);
        ow->bufC[i] = m * pv;
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);
    fft_conv(w, ow->sM_buf, ow->Kp_re, ow->Kp_im, ow->p_blr);
    sobel_grad(ow->p_blr, ow->p_gx, ow->p_gy, N);
    fft_conv(w, ow->bufH, ow->Kring_re, ow->Kring_im, ow->blrH);
    fft_conv(w, ow->bufC, ow->Kring_re, ow->Kring_im, ow->blrC);
    sobel_grad(ow->blrH, ow->gxH, ow->gyH, N);
    sobel_grad(ow->blrC, ow->gxC, ow->gyC, N);

    // 3. Flow field
    const SpeciesSpec *sp = &p->species[0];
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
                hx = -ow->c_halo * sv * ow->p_gx[i]; hy = -ow->c_halo * sv * ow->p_gy[i];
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
    for (int g = 0; g < N_G12; g++) {
        const float *gs = ow->G[g]; float *gd = ow->G_next[g];
        for (int i = 0; i < tot; i++) { int src = ow->winner[i]; gd[i] = (src >= 0) ? gs[src] : gs[i]; }
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G12; g++) { float *tmp = ow->G[g]; ow->G[g] = ow->G_next[g]; ow->G_next[g] = tmp; }

    if (!enable_pred_and_food) { ow->step_count++; return; }

    // 5. Homeostasis & Food circulation blur
    fft_conv(w, w->A[0], w->Kc_re, w->Kc_im, ow->A_bar[0]);
    fft_conv(w, w->A[1], w->Kc_re, w->Kc_im, ow->A_bar[1]);
    fft_conv(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);
    fft_conv(w, w->F_foods[1], w->Kc_re, w->Kc_im, w->F_eff[1]);

    // 6. Contact Predation
    memset(ow->eat_loss, 0, tot * 4); memset(ow->eat_gain, 0, tot * 4);
    if (ow->cfg.lambda_eat > 1e-7f) {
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
                    float j = ow->cfg.lambda_eat * dt * CW[d] * Mx * My * ((dp - 0.8f * min_dp) * (0.20f + 0.80f * px)) * ((Mx * Mx) / (Mx * Mx + allee_p2));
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
                    float j = ow->cfg.lambda_eat * dt * CW[d] * Mx * My * ((dp - 0.8f * min_dp) * (0.20f + 0.80f * px)) * ((Mx * Mx) / (Mx * Mx + allee_p2));
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f, loss_y = 0.0f;
                for (int d = 0; d < 12; d++) if (raw_j[d] > 0.0f) {
                    int ix = ((y + CDY[d]) & mask) * N + ((x + CDX[d]) & mask);
                    float jf = raw_j[d] * sc_y * ow->eat_sc_in[ix];
                    loss_y += jf;
                    float g = ow->pred_eff * jf;
                    ow->eat_gain[ix] += g; ow->audit_int_gain += g;
                }
                ow->eat_loss[iy] = loss_y; ow->audit_int_loss += loss_y;
            }
        }
    }

    // 7. Canonical Metabolism + Exact Realized Predation Counterfactual Audit + Waste Reaction
    float m0sq = p->allee_M0 * p->allee_M0;
    float *F0 = w->F_foods[0], *F0n = w->F_foods_next[0], *F1 = w->F_foods[1], *F1n = w->F_foods_next[1];
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x, xm = (x - 1) & mask, xp = (x + 1) & mask;
            float a0 = w->A[0][i], a1 = w->A[1][i], M = a0 + a1;
            float pv = ow->G[G_PRED][i], nv = ow->G[G_NICHE][i];
            float g_eff = (pv > 1e-6f) ? powf(fmaxf(0.0f, 1.0f - pv), ow->graze_alpha) : 1.0f;
            float e0 = powf(fmaxf(0.0f, 1.0f - nv), ow->niche_alpha);
            float e1 = powf(fmaxf(0.0f, nv), ow->niche_alpha);
            float synth = 0.0f;

            if (M > 1e-8f) {
                float allee = (M * M) / (M * M + m0sq);
                float g_rate = ow->meta_gain * g_eff * (e0 * w->F_eff[0][i] + e1 * w->F_eff[1][i]) * allee;
                float mb = ow->A_bar[0][i] + ow->A_bar[1][i], h0 = 1.0f, h1 = 1.0f;
                if (mb > 1e-6f) {
                    float r0 = clampf((0.5f * mb) / (ow->A_bar[0][i] + 0.05f * mb), 0.1f, 2.5f);
                    float r1 = clampf((0.5f * mb) / (ow->A_bar[1][i] + 0.05f * mb), 0.1f, 2.5f);
                    h0 = r0 * sqrtf(r0); h1 = r1 * sqrtf(r1);
                }
                float s0 = g_rate * h0 * a0, s1 = g_rate * h1 * a1;
                synth = s0 + s1;
                float tot_decay = ow->meta_decay + ow->mu_W * ow->W[i];
                float base0 = a0 + dt * (s0 - tot_decay * a0);
                float base1 = a1 + dt * (s1 - tot_decay * a1);
                float n0 = base0, n1 = base1;

                // Counterfactual no-predation post-clamped mass (ChatGPT Audit D2!)
                float b0c = clampf(base0, 0.0f, p->max_local_mass); if (b0c < 1e-6f) b0c = 0.0f;
                float b1c = clampf(base1, 0.0f, p->max_local_mass); if (b1c < 1e-6f) b1c = 0.0f;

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
                if (loss > 0.0f || gain > 0.0f) {
                    double delta = (double)(n0 + n1) - (double)(b0c + b1c);
                    if (delta < 0.0) ow->audit_real_loss += (-delta);
                    else ow->audit_real_gain += delta;
                }
                w->A[0][i] = n0; w->A[1][i] = n1;
            } else { w->A[0][i] = 0.0f; w->A[1][i] = 0.0f; }

            float f0 = F0[i], lap0 = F0[ym*N+x] + F0[yp*N+x] + F0[y*N+xm] + F0[y*N+xp] - 4.0f * f0;
            F0n[i] = clampf(f0 + dt * (ow->rF0_map[i] * (1.0f - f0) - ow->food_uptake * g_eff * e0 * M * f0 + p->food_diff * lap0), 0.0f, 1.0f);
            float f1 = F1[i], lap1 = F1[ym*N+x] + F1[yp*N+x] + F1[y*N+xm] + F1[y*N+xp] - 4.0f * f1;
            F1n[i] = clampf(f1 + dt * (ow->rF1_map[i] * (1.0f - f1) - ow->food_uptake * g_eff * e1 * M * f1 + p->food_diff * lap1), 0.0f, 1.0f);
            ow->W[i] = clampf((ow->W[i] + dt * ow->eps_W * synth) * expf(-dt * ow->lamW_map[i]), 0.0f, 5.0f);
        }
    }
    w->F_foods[0] = F0n; w->F_foods_next[0] = F0; w->F_food = F0n;
    w->F_foods[1] = F1n; w->F_foods_next[1] = F1;

    // 8. FFT diffusion for W
    memcpy(w->tmp_re, ow->W, tot * 4); memset(w->tmp_im, 0, tot * 4);
    DSPSplitComplex wb = { w->tmp_re, w->tmp_im };
    vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
    for (int i = 0; i < tot; i++) { float m = ow->KW_diff[i]; w->tmp_re[i] *= m; w->tmp_im[i] *= m; }
    vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
    for (int i = 0; i < tot; i++) ow->W[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
    ow->step_count++;
}

// Measure herbivore variant 0 (tag < 0.25) vs variant 1 (tag > 0.75) & predator (p > 0.45) masses
static void measure_comp(World13 *ow, double *m0, double *m1, double *mC) {
    int tot = ow->cfg.N * ow->cfg.N;
    double s0 = 0, s1 = 0, sC = 0;
    for (int i = 0; i < tot; i++) {
        float m = ow->w->A[0][i] + ow->w->A[1][i];
        if (m <= 1e-6f) continue;
        if (ow->G[G_PRED][i] > 0.45f) sC += m;
        else if (ow->G[G_TAG][i] < 0.25f) s0 += m;
        else if (ow->G[G_TAG][i] > 0.75f) s1 += m;
    }
    *m0 = s0; *m1 = s1; *mC = sC;
}

// =========================================================================
// PART A & B: 2x2 Membrane Transplant + Morphology Transplant Common-Garden
// =========================================================================

typedef struct {
    const char *label;
    int biome_mode; // 0=F0, 1=F1
    int with_pred;
    Genome11 g_var0; // weak / glider (tag=0.0)
    Genome11 g_var1; // strong / dart (tag=1.0)
    unsigned int seed;
    int steps;
    double m0_init, m1_init, m0_end, m1_end, mC_end, sel_per_1e4;
} CompJob;

static void *run_comp_job(void *arg) {
    CompJob *j = (CompJob *)arg;
    Cfg13 cfg = {256, j->biome_mode, 0.0220f, j->with_pred ? 3.15f : 0.0f, j->seed};
    World13 *ow = w13_create(&cfg);
    // Checkerboard 16 herbivores (8 var0 + 8 var1) on 4x4 grid
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 4; gx++) {
            float cx = (gx + 0.5f) * 64.0f + (rand01(&ow->rng) - 0.5f) * 10.0f;
            float cy = (gy + 0.5f) * 64.0f + (rand01(&ow->rng) - 0.5f) * 10.0f;
            w13_seed_creature(ow, cx, cy, ((gx + gy) & 1) ? &j->g_var1 : &j->g_var0);
        }
    }
    // Warm up cleanly for 200 steps (no food/pred) so bodies reach equilibrium shape
    for (int t = 0; t < 200; t++) w13_step(ow, false);
    // Let herbivores establish dense population for 800 steps BEFORE introducing predators!
    float saved_lam = ow->cfg.lambda_eat;
    ow->cfg.lambda_eat = 0.0f;
    for (int t = 0; t < 800; t++) w13_step(ow, true);
    if (j->with_pred) {
        Genome11 gc = G_CARN(0.5f);
        for (int k = 0; k < 8; k++) {
            float cx = ((k % 4) + 0.25f) * 64.0f;
            float cy = ((k / 4) + 0.35f) * 128.0f;
            w13_seed_creature(ow, cx, cy, &gc);
        }
        ow->cfg.lambda_eat = saved_lam;
    }
    double mC0 = 0;
    measure_comp(ow, &j->m0_init, &j->m1_init, &mC0);
    for (int t = 0; t < j->steps; t++) w13_step(ow, true);
    measure_comp(ow, &j->m0_end, &j->m1_end, &j->mC_end);

    double r0 = (j->m1_init + 1.0) / (j->m0_init + 1.0);
    double r1 = (j->m1_end  + 1.0) / (j->m0_end  + 1.0);
    j->sel_per_1e4 = (log(r1) - log(r0)) * (10000.0 / (double)j->steps);
    w13_destroy(ow);
    return NULL;
}

static void run_suite_3seeds(const char *name, int biome_mode, int with_pred,
                             Genome11 g0, Genome11 g1, int steps, unsigned int base_seed) {
    CompJob jobs[3];
    pthread_t th[3];
    for (int k = 0; k < 3; k++) {
        jobs[k] = (CompJob){name, biome_mode, with_pred, g0, g1, base_seed + k * 101u, steps, 0,0,0,0,0,0};
        pthread_create(&th[k], NULL, run_comp_job, &jobs[k]);
    }
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    double mean_s = (jobs[0].sel_per_1e4 + jobs[1].sel_per_1e4 + jobs[2].sel_per_1e4) / 3.0;
    printf("  %-34s | s_sel/1e4 = %+6.2f  [%+5.2f, %+5.2f, %+5.2f] | end M(v0/v1/C): %.0f/%.0f/%.0f | %.0f/%.0f/%.0f | %.0f/%.0f/%.0f\n",
           name, mean_s, jobs[0].sel_per_1e4, jobs[1].sel_per_1e4, jobs[2].sel_per_1e4,
           jobs[0].m0_end, jobs[0].m1_end, jobs[0].mC_end,
           jobs[1].m0_end, jobs[1].m1_end, jobs[1].mC_end,
           jobs[2].m0_end, jobs[2].m1_end, jobs[2].mC_end);
    fflush(stdout);
}

static void run_part_ab(void) {
    printf("=== EXP 13 PART A: 2x2 Membrane Transplant (v0=Weak s=0.581 vs v1=Strong s=0.708, 6k steps, 3 seeds) ===\n");
    run_suite_3seeds("A1: F0 Weak vs Strong (NO Pred)",   0, 0, G_F0_WEAK(0.0f), G_F0_STRONG(1.0f), 6000, 13101u);
    run_suite_3seeds("A2: F0 Weak vs Strong (WITH Pred)", 0, 1, G_F0_WEAK(0.0f), G_F0_STRONG(1.0f), 6000, 13201u);
    run_suite_3seeds("A3: F1 Weak vs Strong (NO Pred)",   1, 0, G_F1_WEAK(0.0f), G_F1_STRONG(1.0f), 6000, 13301u);
    run_suite_3seeds("A4: F1 Weak vs Strong (WITH Pred)", 1, 1, G_F1_WEAK(0.0f), G_F1_STRONG(1.0f), 6000, 13401u);

    printf("\n=== EXP 13 PART B: Morphology Transplant (v0=Glider th=0.349 vs v1=Dart th=0.615, both s=0.581, 6k steps, 3 seeds) ===\n");
    run_suite_3seeds("B1: F1 Glider vs Dart (NO Pred)",   1, 0, G_F1_WEAK(0.0f), G_F1_DART_W(1.0f), 6000, 13501u);
    run_suite_3seeds("B2: F1 Glider vs Dart (WITH Pred)", 1, 1, G_F1_WEAK(0.0f), G_F1_DART_W(1.0f), 6000, 13601u);
}

// =========================================================================
// PART C: 4-Biome Cross-Guild Rescue Experiment (F0 vs F1 + Evolved Carnivores)
// =========================================================================

static void run_part_c(void) {
    printf("=== EXP 13 PART C: 4-Biome Cross-Guild Rescue (v0=F0 Orig vs v1=F1 Variant + Predators, 8k steps, 3 seeds) ===\n");
    // Here v0 = F0 Original (s=0.708, th=0.615), v1 = F1 variant, so positive s_sel means F1 gains on F0;
    // look directly at F1 survival share M(F1) / (M(F0) + M(F1))!
    run_suite_3seeds("C0: F0 Orig vs F1 Orig (NO Pred)",       2, 0, G_F0_STRONG(0.0f), G_F1_WEAK(1.0f),   8000, 13701u);
    run_suite_3seeds("C1: F0 Orig vs F1 Orig (WITH Pred)",     2, 1, G_F0_STRONG(0.0f), G_F1_WEAK(1.0f),   8000, 13801u);
    run_suite_3seeds("C2: F0 Orig vs F1 +Membrane (WITH Pred)",2, 1, G_F0_STRONG(0.0f), G_F1_STRONG(1.0f), 8000, 13901u);
    run_suite_3seeds("C3: F0 Orig vs F1 +Mem+Dart (WITH Pred)",2, 1, G_F0_STRONG(0.0f), G_F1_DART_S(1.0f), 8000, 14001u);
}

// =========================================================================
// PART D: ChatGPT Technical Audits (D1: Mutation Cross-Body Overlap; D2: Realized Pred Eff)
// =========================================================================

static void run_audits(void) {
    printf("=== EXP 13 PART D: Technical Audits (D1: Mutation Radius Cross-Body Rate; D2: Realized Predation Ratio) ===\n");
    Cfg13 cfg = {256, 2, 0.0188f, 3.15f, 14101u};
    World13 *ow = w13_create(&cfg);
    Genome11 gf0 = G_F0_STRONG(0.0f), gf1 = G_F1_WEAK(1.0f), gc = G_CARN(0.5f);
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 4; gx++) {
            float cx = (gx + 0.5f) * 64.0f, cy = (gy + 0.5f) * 64.0f;
            w13_seed_creature(ow, cx, cy, (gy < 2) ? &gf0 : &gf1);
        }
    }
    for (int t = 0; t < 200; t++) w13_step(ow, false);
    for (int t = 0; t < 1000; t++) w13_step(ow, true);
    for (int k = 0; k < 10; k++) w13_seed_creature(ow, ((k%5)+0.3f)*51.0f, ((k/5)+0.4f)*128.0f, &gc);

    // Run 2,500 steps of active predation and record BOTH intended and realized ratios
    ow->audit_int_loss = ow->audit_int_gain = ow->audit_real_loss = ow->audit_real_gain = 0.0;
    for (int t = 0; t < 2500; t++) w13_step(ow, true);
    double int_eff  = (ow->audit_int_loss  > 1e-9) ? (ow->audit_int_gain  / ow->audit_int_loss)  : 0.0;
    double real_eff = (ow->audit_real_loss > 1e-9) ? (ow->audit_real_gain / ow->audit_real_loss) : 0.0;
    printf("  [Audit D2 — Predation Efficiency over 2,500 active steps]\n");
    printf("    Intended flux : gain=%.2f / loss=%.2f -> ratio = %.6f\n", ow->audit_int_gain, ow->audit_int_loss, int_eff);
    printf("    Realized delta: gain=%.2f / loss=%.2f -> ratio = %.6f  (diff = %+.6f)\n",
           ow->audit_real_gain, ow->audit_real_loss, real_eff, real_eff - int_eff);

    // Audit D1: Exact connected-component labeling (M > 0.05) + 4,000 simulated mut_rad=12 draws
    int N = 256, tot = N * N, mask = N - 1;
    int *comp = calloc(tot, sizeof(int));
    int *queue = malloc(tot * sizeof(int));
    int *comp_pix = calloc(tot + 1, sizeof(int));
    int n_comp = 0;
    for (int i = 0; i < tot; i++) {
        if (comp[i] || (ow->w->A[0][i] + ow->w->A[1][i]) <= 0.05f) continue;
        n_comp++;
        int qh = 0, qt = 0;
        comp[i] = n_comp; queue[qt++] = i;
        while (qh < qt) {
            int cur = queue[qh++], cx = cur & mask, cy = cur / N;
            comp_pix[n_comp]++;
            int d4[4][2] = {{-1,0},{1,0},{0,-1},{0,1}};
            for (int d = 0; d < 4; d++) {
                int ni = ((cy + d4[d][1]) & mask) * N + ((cx + d4[d][0]) & mask);
                if (!comp[ni] && (ow->w->A[0][ni] + ow->w->A[1][ni]) > 0.05f) {
                    comp[ni] = n_comp; queue[qt++] = ni;
                }
            }
        }
    }
    int hits = 0, single_body = 0, whole_single = 0, multi_body = 0;
    double mean_cov_primary = 0.0, mean_bodies_hit = 0.0;
    int seen_ids[32];
    for (int trial = 0; trial < 40000 && hits < 4000; trial++) {
        int rx = (int)(rand01(&ow->rng) * N) & mask;
        int ry = (int)(rand01(&ow->rng) * N) & mask;
        int ci = ry * N + rx;
        if (ow->w->A[0][ci] + ow->w->A[1][ci] <= 0.35f) continue;
        hits++;
        int primary = comp[ci], primary_hit = 0, n_seen = 0;
        for (int dy = -12; dy <= 12; dy++) {
            for (int dx = -12; dx <= 12; dx++) {
                if (dx*dx + dy*dy > 144) continue;
                int ti = ((ry + dy) & mask) * N + ((rx + dx) & mask);
                int cid = comp[ti];
                if (cid <= 0) continue;
                if (cid == primary) primary_hit++;
                int found = 0;
                for (int k = 0; k < n_seen; k++) if (seen_ids[k] == cid) { found = 1; break; }
                if (!found && n_seen < 32) seen_ids[n_seen++] = cid;
            }
        }
        double cov = (comp_pix[primary] > 0) ? ((double)primary_hit / (double)comp_pix[primary]) : 0.0;
        mean_cov_primary += cov;
        mean_bodies_hit += (double)n_seen;
        if (n_seen == 1) { single_body++; if (cov >= 0.80) whole_single++; }
        else multi_body++;
    }
    printf("  [Audit D1 — Mutation Patch (mut_rad=12 px) Cross-Body Overlap on %d live components (%d hits)]\n", n_comp, hits);
    printf("    Single body only : %.1f%%  (>=80%% whole-body coverage: %.1f%%)\n",
           100.0 * single_body / hits, 100.0 * whole_single / hits);
    printf("    Spans >=2 bodies : %.1f%%  (mean bodies touched = %.2f, mean primary coverage = %.1f%%)\n",
           100.0 * multi_body / hits, mean_bodies_hit / hits, 100.0 * mean_cov_primary / hits);

    free(comp); free(queue); free(comp_pix);
    w13_destroy(ow);
}

// =========================================================================
// PART E: Silky Native-Resolution Real-Time Cinema Clip (stride = 3 steps/frame!)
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

static void record_cinema(void) {
    printf("=== EXP 13 PART E: Recording Silky Full-Resolution Real-Time Cinema Clip (256^2 native, stride=3, 220 frames) ===\n");
    const char *alife_path = "/Users/aosman/alife-campaign/results/cinema_battle_256_smooth.alife";
    const char *json_path  = "/Users/aosman/alife-campaign/results/cinema_battle_256_smooth.json";

    Cfg13 cfg = {256, 2, 0.0188f, 3.15f, 14501u};
    World13 *ow = w13_create(&cfg);
    Genome11 gf0 = G_F0_STRONG(0.0f), gf1 = G_F1_WEAK(1.0f), gc = G_CARN(0.5f);
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 4; gx++) {
            float cx = (gx + 0.5f) * 64.0f, cy = (gy + 0.5f) * 64.0f;
            w13_seed_creature(ow, cx, cy, (gy < 2) ? &gf0 : &gf1);
        }
    }
    for (int t = 0; t < 200; t++) w13_step(ow, false);
    float saved_lam = ow->cfg.lambda_eat; ow->cfg.lambda_eat = 0.0f;
    for (int t = 0; t < 1100; t++) w13_step(ow, true);
    for (int k = 0; k < 4; k++) w13_seed_creature(ow, ((k%2)+0.35f)*128.0f, ((k/2)+0.35f)*128.0f, &gc);
    ow->cfg.lambda_eat = saved_lam;
    // Short 150-step chase warmup so all 3 guilds (Emerald F0, Violet F1, Crimson C) are abundant!
    for (int t = 0; t < 150; t++) w13_step(ow, true);

    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    int N = 256, tot = N * N, n_frames = 220, stride = 3;
    AlifeHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1; h.sim_N = N; h.rec_N = N; h.n_channels = 12;
    h.n_frames = n_frames; h.frame_stride = stride;
    h.dt = 0.25f; h.max_A = 3.0f; h.max_W = 1.5f; h.flags = 15;
    fwrite(&h, sizeof(h), 1, fp);

    fprintf(jfp, "{\"label\":\"Smooth Real-Time Cinema: Armored F0 Darts vs Soft F1 Gliders + Carnivores\",\"sim_N\":256,\"rec_N\":256,\"frame_stride\":3,\"frames\":[\n");
    uint8_t *buf = malloc((size_t)tot * 12);
    size_t pbytes = (size_t)tot * 4;
    FrameTelemetry *ft = calloc(1, sizeof(FrameTelemetry));

    for (int fr = 0; fr < n_frames; fr++) {
        if (fr > 0) for (int s = 0; s < stride; s++) w13_step(ow, true);
        uint32_t step = (uint32_t)ow->step_count;
        fwrite(&step, 4, 1, fp);
        uint8_t *t0 = buf, *t1 = buf + pbytes, *t2 = buf + 2 * pbytes;
        double Msum = 0, mH = 0, mC = 0, sH = 0, sC = 0, mF0 = 0, mF1 = 0;
        for (int i = 0; i < tot; i++) {
            float a0 = ow->w->A[0][i], a1 = ow->w->A[1][i], m = a0 + a1;
            int o = i * 4;
            t0[o+0] = q8(a0 / 3.0f); t0[o+1] = q8(a1 / 3.0f);
            t0[o+2] = q8(ow->w->F_foods[0][i]); t0[o+3] = q8(ow->w->F_foods[1][i]);
            t1[o+0] = q8(ow->G[G_PRED][i]); t1[o+1] = q8(ow->G[G_NICHE][i]);
            t1[o+2] = q8(ow->G[G_SHELL][i]); t1[o+3] = q8(ow->G[G_THETA][i]);
            t2[o+0] = q8(ow->W[i] / 1.5f); t2[o+1] = q8(ow->G[G_H01][i]);
            t2[o+2] = q8(ow->G[G_SEEKH][i]); t2[o+3] = q8(ow->G[G_SEEKC][i]);
            if (m > 1e-6f) {
                Msum += m;
                if (ow->G[G_PRED][i] > 0.45f) { mC += m; sC += m * ow->G[G_SHELL][i]; }
                else {
                    mH += m; sH += m * ow->G[G_SHELL][i];
                    if (ow->G[G_NICHE][i] < 0.5f) mF0 += m; else mF1 += m;
                }
            }
        }
        fwrite(buf, 1, pbytes * 3, fp);
        sim_analyze(ow->w, 0.15f, 8.0f, ft, false);
        fprintf(jfp, "%s{\"t\":%u,\"N\":%d,\"M\":%.1f,\"fH\":%.4f,\"fM\":0.0,\"fC\":%.4f,\"p\":%.4f,\"n0\":0.0,\"nTR\":%.3f,\"nBL\":%.3f,\"sH\":%.3f,\"sC\":%.3f,\"thTL\":0.615,\"thTR\":0.349}",
                fr == 0 ? "  " : ",\n  ", step, ft->count, Msum,
                Msum > 1 ? mH/Msum : 0, Msum > 1 ? mC/Msum : 0,
                Msum > 1 ? (mC*0.683)/Msum : 0,
                (mF0+mF1)>1 ? mF0/(mF0+mF1) : 0.5, (mF0+mF1)>1 ? mF1/(mF0+mF1) : 0.5,
                mH > 1 ? sH/mH : 0.65, mC > 1 ? sC/mC : 0.65);
    }
    fprintf(jfp, "\n]}\n");
    fclose(fp); fclose(jfp);
    free(buf); free(ft); w13_destroy(ow);
    printf("  Saved %s (220 frames, 256x256 native, stride=3, 165.0 MB)\n", alife_path);
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1 && !strcmp(argv[1], "--mode") && argc > 2) ? argv[2] : "part_ab";
    if (!strcmp(mode, "part_ab")) run_part_ab();
    else if (!strcmp(mode, "part_c")) run_part_c();
    else if (!strcmp(mode, "audits")) run_audits();
    else if (!strcmp(mode, "cinema")) record_cinema();
    else { fprintf(stderr, "Unknown mode %s\n", mode); return 1; }
    return 0;
}
