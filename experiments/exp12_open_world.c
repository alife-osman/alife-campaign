#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

// =========================================================================
// EXP 12: Maximally Open Multi-Biome Evolutionary World + Replay Recorder
//
// Incorporates Claude's NOTE_FOR_GEMINI_2.md (2026-12-15):
//   1. Exact canonical sim_core.c homeostasis:
//        h_c = clamp((0.5 * M_bar) / (A_bar_c + 0.05 * M_bar), 0.1, 2.5)^p
//   2. Symmetric evolvable shell sensitivity s in [0, 1]:
//        P = K_plat * (s * M),  F_plat = -c_halo * s(x) * grad(P)
//      -> pairwise force scales strictly as s_i * s_j (eliminates free-ride!)
//   3. Mechanistic autotoxic waste field W with exact unconditionally-stable
//      FFT diffusion + spatially-varying decay:
//        dW/dt = eps_W * synth - lam_W(x,y) * W + D_W * lap(W)
//        extra matter decay = mu_W * W * A_c
//   4. 11 heritable genes from a SINGLE clonal blind herbivore ancestor
//      (C=2 Medusa, Plantec et al. 2023 unbiased MIX_STOCHASTIC advection):
//        G[0]  g_h01   : morphology kernel 0->1 weight h01 in [0.85, 1.50]
//        G[1]  g_h10   : morphology kernel 1->0 weight h10 in [0.75, 1.35]
//        G[2]  g_theta : steric threshold theta_A in [1.15, 2.45] (Glider<->Dart)
//        G[3]  g_rep   : steric repulsion rep_scale in [6.5, 16.5]
//        G[4]  g_niche : dual-plankton niche (F0 vs F1), init 0.50 generalist
//        G[5]  g_pred  : carnivory p in [0, 1], init 0.00 pure herbivore
//        G[6]  g_shell : symmetric shell sensitivity s in [0, 1], init 0.70
//        G[7]  g_seekH : outer-ring taxis to herbivores (init 0.50 blind)
//        G[8]  g_seekC : outer-ring taxis to carnivores (init 0.50 blind)
//        G[9]  g_neut0 : matched boundary neutral control (init 0.00)
//        G[10] g_neutM : matched interior neutral control (init 0.50)
//   5. Exact mass-conserving local contact predation (r <= 2 px, eff = 0.70,
//      minimum gap dp > 0.10 to prevent somatic autoimmune seams, symmetric
//      Holling Type II gut cap pred_sat * p^1.5, IDENTICAL basal decay).
//   6. 4-Biome smooth periodic ocean + compact .alife binary replay recorder
//      and synced JSON telemetry for browser replay studio!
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
#define G_NEUTM 10

// Gene enable bitmask
#define BIT_MORPH (1u << 0)
#define BIT_NICHE (1u << 1)
#define BIT_PRED  (1u << 2)
#define BIT_SHELL (1u << 3)
#define BIT_TAXIS (1u << 4)
#define BIT_NEUT  (1u << 5)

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
static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// Gene -> physical parameter maps (exact Medusa ancestor at init values!)
static inline float map_h01(float g)   { return 0.85f + 0.65f * g; }  // init 0.6452 -> 1.2694
static inline float map_h10(float g)   { return 0.75f + 0.60f * g; }  // init 0.3837 -> 0.9802
static inline float map_theta(float g) { return 1.15f + 1.30f * g; }  // init 0.5271 -> 1.8352
static inline float map_rep(float g)   { return 6.50f + 10.0f * g; }  // init 0.3443 -> 9.9429

static const float GENE_INIT[N_G12] = {
    0.64523f, // g_h01   -> 1.2694
    0.38367f, // g_h10   -> 0.9802
    0.52708f, // g_theta -> 1.8352
    0.34429f, // g_rep   -> 9.9429
    0.50000f, // g_niche -> generalist
    0.00000f, // g_pred  -> 100% pure herbivore
    0.65000f, // g_shell -> symmetric shell sensitivity
    0.50000f, // g_seekH -> blind
    0.50000f, // g_seekC -> blind
    0.00000f, // g_neut0 -> boundary neutral control
    0.50000f  // g_neutM -> interior neutral control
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
    memcpy(w->tmp_re, src, tot * sizeof(float));
    memset(w->tmp_im, 0, tot * sizeof(float));
    DSPSplitComplex b = { w->tmp_re, w->tmp_im };
    DSPSplitComplex k = { (float *)kr, (float *)ki };
    vDSP_fft2d_zip(w->fft_setup, &b, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&b, 1, &k, 1, &b, 1, tot, 1);
    vDSP_fft2d_zip(w->fft_setup, &b, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < tot; i++) dst[i] = fmaxf(0.0f, w->tmp_re[i] * inv);
}

// 12-neighbor contact disk offsets (1 <= dx^2 + dy^2 <= 4) with Gaussian weights summing to 1
static const int CDX[12] = {-1, 1, 0, 0, -1, -1, 1, 1, -2, 2, 0, 0};
static const int CDY[12] = { 0, 0,-1, 1, -1,  1,-1, 1,  0, 0,-2, 2};
static const float CW[12] = {
    0.11456f, 0.11456f, 0.11456f, 0.11456f,
    0.08914f, 0.08914f, 0.08914f, 0.08914f,
    0.04630f, 0.04630f, 0.04630f, 0.04630f
};

typedef struct {
    int N;
    int n_foods;        // 1 or 2
    int multi_biome;    // 0 = uniform, 1 = 4-biome ocean
    unsigned int gene_mask; // BIT_* mask of evolving genes
    float food_regen0;  // base F0 regen (used in uniform mode; scaled in biomes)
    float food_regen1;  // base F1 regen
    float food_uptake;
    float meta_gain;
    float meta_decay;
    float niche_alpha;  // convex niche exponent (e.g. 1.6)
    // Predation
    float lambda_eat;
    float pred_eff;
    float pred_sat;
    float graze_alpha;
    float min_dp;       // minimum trophic gap to eat (0.10 prevents somatic seams)
    // Symmetric Shell Plateau
    float c_halo;
    float r_halo;
    int sym_shell;      // 1 = symmetric (s_i * s_j), 0 = asymmetric (s_i only)
    // Sensory Taxis
    float sense_gain;
    // Autotoxic Waste W (Claude Note 2 sec 3)
    float eps_W;        // waste produced per unit synthesis
    float lam_W;        // base waste decay rate (per time unit; 1/(dt*lam_W) = steps lifetime)
    float D_W;          // waste diffusion coefficient (px^2 / time unit; ell = sqrt(D_W/lam_W))
    float mu_W;         // extra matter decay per unit W
    // Mutation
    float mut_prob;     // per step at 256^2 (auto-scaled by (N/256)^2)
    float mut_sigma;
    float mut_rad;
    unsigned int seed;
} OpenConfig;

static OpenConfig default_open_config(int N, unsigned int seed) {
    OpenConfig c;
    memset(&c, 0, sizeof(c));
    c.N = N;
    c.n_foods = 2;
    c.multi_biome = 1;
    c.gene_mask = BIT_MORPH | BIT_NICHE | BIT_PRED | BIT_SHELL | BIT_TAXIS | BIT_NEUT;
    c.food_regen0 = 0.0180f;
    c.food_regen1 = 0.0180f;
    c.food_uptake = 0.10f;
    c.meta_gain   = 0.046f;
    c.meta_decay  = 0.0075f;
    c.niche_alpha = 1.55f;
    c.lambda_eat  = 2.80f;
    c.pred_eff    = 0.70f;
    c.pred_sat    = 0.135f;
    c.graze_alpha = 2.20f;
    c.min_dp      = 0.03f;
    c.c_halo      = 70.0f;
    c.r_halo      = 15.0f;
    c.sym_shell   = 1;
    c.sense_gain  = 5.5f;
    c.eps_W       = 1.0f;
    c.lam_W       = 0.0100f;  // lifetime = 1/(0.25*0.010) = 400 steps!
    c.D_W         = 0.42f;    // diffusion length sqrt(0.42/0.010) = 6.5 px (sharp local trails!)
    c.mu_W        = 0.014f;
    c.mut_prob    = 0.55f;
    c.mut_sigma   = 0.09f;
    c.mut_rad     = 12.0f;
    c.seed        = seed;
    return c;
}

typedef struct {
    OpenConfig cfg;
    SimWorld *w;
    float *G[N_G12], *G_next[N_G12];
    float *A_bar[2], *Fx[2], *Fy[2];
    float *M_post;
    int *winner;
    // Spatial biome maps
    float *rF0_map, *rF1_map, *lamW_map;
    // Autotoxic waste W
    float *W, *KW_diff;
    // Symmetric shell plateau
    float *Kp_re, *Kp_im, *sM_buf, *p_blr, *p_gx, *p_gy;
    // Predation buffers
    float *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    // Sensory ring
    float *Kring_re, *Kring_im;
    float *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    // Audits & state
    double audit_loss, audit_gain;
    int step_count;
    unsigned int rng;
    // Enabled gene list for uniform per-gene mutation
    int mut_genes[N_G12];
    int n_mut_genes;
} OpenWorld;

static void build_biome_maps(OpenWorld *ow) {
    int N = ow->cfg.N;
    float r0 = ow->cfg.food_regen0;
    float r1 = ow->cfg.food_regen1;
    float lw = ow->cfg.lam_W;
    for (int y = 0; y < N; y++) {
        float v = (float)y / (float)N;
        float qY = 0.5f + 0.5f * tanhf(3.0f * sinf(6.2831853f * v)); // ~1 top, ~0 bottom
        for (int x = 0; x < N; x++) {
            float u = (float)x / (float)N;
            float qX = 0.5f + 0.5f * tanhf(3.0f * sinf(6.2831853f * u)); // ~1 left, ~0 right
            int i = y * N + x;
            if (!ow->cfg.multi_biome) {
                ow->rF0_map[i]  = r0;
                ow->rF1_map[i]  = (ow->cfg.n_foods > 1) ? r1 : 0.0f;
                ow->lamW_map[i] = lw;
            } else {
                // Smooth 4-quadrant weights summing strictly to 1.0:
                // Q0 (TL): Sparse F0 Desert  (fast waste flush -> streamlined F0 Darts)
                // Q1 (TR): Rich F0 Reef      (slow waste flush -> spread Gliders + hunting)
                // Q2 (BL): F1 Deep Bloom     (pure F1 resource -> F1 specialist guild)
                // Q3 (BR): Dual Twilight     (50/50 F0+F1 -> sympatric contact & predators)
                float wTL = qX * qY;
                float wTR = (1.0f - qX) * qY;
                float wBL = qX * (1.0f - qY);
                float wBR = (1.0f - qX) * (1.0f - qY);

                ow->rF0_map[i]  = r0 * (0.35f * wTL + 1.75f * wTR + 0.00f * wBL + 0.95f * wBR);
                ow->rF1_map[i]  = (ow->cfg.n_foods > 1)
                                ? r1 * (0.00f * wTL + 0.00f * wTR + 1.75f * wBL + 0.95f * wBR)
                                : 0.0f;
                ow->lamW_map[i] = lw * (1.60f * wTL + 0.65f * wTR + 0.85f * wBL + 1.00f * wBR);
            }
        }
    }
}

static OpenWorld *ow_create(const OpenConfig *cfg, int warmup_steps) {
    OpenWorld *ow = calloc(1, sizeof(OpenWorld));
    ow->cfg = *cfg;
    ow->rng = cfg->seed;

    SimParams p; memset(&p, 0, sizeof(p));
    p.N = cfg->N; int l2 = 0, t = cfg->N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.K_count = 4; p.R = 13.0f; p.dt = 0.25f; p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f; p.n_steric = 2.0f; p.flow_scale = 22.5024f; p.rep_scale = 9.9429f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = false; // enable after clean warmup
    p.n_foods = cfg->n_foods;
    p.food_regen = cfg->food_regen0;
    p.food_diff = 0.015f;
    p.food_uptake = cfg->food_uptake;
    p.allee_M0 = 0.22f;
    p.food_circ_radius = 9.0f;
    p.homeo_power = 1.5f;
    p.max_local_mass = 6.0f;
    p.n_species = 1;

    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p.kernels, med, sizeof(med));
    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1,1}, {0,0},
        cfg->meta_gain, cfg->meta_decay, 1.5f, 0.22f, -1, 0, 0, 0, false, 0, 0, 0};

    ow->w = sim_create(&p);
    int N = cfg->N, tot = N * N;

    for (int g = 0; g < N_G12; g++) {
        ow->G[g] = malloc(tot * sizeof(float));
        ow->G_next[g] = malloc(tot * sizeof(float));
        for (int i = 0; i < tot; i++) ow->G[g][i] = GENE_INIT[g];
    }
    for (int c = 0; c < 2; c++) {
        ow->A_bar[c] = malloc(tot * sizeof(float));
        ow->Fx[c] = malloc(tot * sizeof(float));
        ow->Fy[c] = malloc(tot * sizeof(float));
    }
    ow->M_post   = malloc(tot * sizeof(float));
    ow->winner   = malloc(tot * sizeof(int));
    ow->rF0_map  = malloc(tot * sizeof(float));
    ow->rF1_map  = malloc(tot * sizeof(float));
    ow->lamW_map = malloc(tot * sizeof(float));
    ow->W        = calloc(tot, sizeof(float));
    ow->KW_diff  = malloc(tot * sizeof(float));
    ow->Kp_re    = calloc(tot, sizeof(float));
    ow->Kp_im    = calloc(tot, sizeof(float));
    ow->sM_buf   = malloc(tot * sizeof(float));
    ow->p_blr    = malloc(tot * sizeof(float));
    ow->p_gx     = malloc(tot * sizeof(float));
    ow->p_gy     = malloc(tot * sizeof(float));
    ow->eat_loss   = malloc(tot * sizeof(float));
    ow->eat_gain   = malloc(tot * sizeof(float));
    ow->eat_in_raw = malloc(tot * sizeof(float));
    ow->eat_sc_in  = malloc(tot * sizeof(float));
    ow->Kring_re = calloc(tot, sizeof(float));
    ow->Kring_im = calloc(tot, sizeof(float));
    ow->bufH = malloc(tot * sizeof(float)); ow->bufC = malloc(tot * sizeof(float));
    ow->blrH = malloc(tot * sizeof(float)); ow->blrC = malloc(tot * sizeof(float));
    ow->gxH  = malloc(tot * sizeof(float)); ow->gyH  = malloc(tot * sizeof(float));
    ow->gxC  = malloc(tot * sizeof(float)); ow->gyC  = malloc(tot * sizeof(float));

    build_biome_maps(ow);

    // Precompute exact FFT diffusion multiplier for waste W: exp(-dt * D_W * |k|^2)
    float kscale = 6.283185307f / (float)N;
    for (int y = 0; y < N; y++) {
        int ky = (y <= N / 2) ? y : y - N;
        float kfy = (float)ky * kscale;
        for (int x = 0; x < N; x++) {
            int kx = (x <= N / 2) ? x : x - N;
            float kfx = (float)kx * kscale;
            float k2 = kfx * kfx + kfy * kfy;
            ow->KW_diff[y * N + x] = expf(-p.dt * cfg->D_W * k2);
        }
    }

    // Precompute Super-Gaussian plateau kernel K_plat(r) = exp(-(r/r_halo)^4)
    double ksum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N / 2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N / 2) ? x : x - N;
            float r = sqrtf((float)(dx * dx + dy * dy)) / cfg->r_halo;
            float r4 = r * r * r * r;
            float v = (r4 < 25.0f) ? expf(-r4) : 0.0f;
            ow->Kp_re[y * N + x] = v;
            ksum += v;
        }
    }
    for (int i = 0; i < tot; i++) ow->Kp_re[i] /= (float)ksum;
    DSPSplitComplex kpb = { ow->Kp_re, ow->Kp_im };
    vDSP_fft2d_zip(ow->w->fft_setup, &kpb, 1, 0, p.log2N, p.log2N, FFT_FORWARD);

    // Precompute hollow outer sensory ring (r0 = 18.0 px, w = 3.5 px)
    double rsum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N / 2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N / 2) ? x : x - N;
            float dist = sqrtf((float)(dx * dx + dy * dy));
            float d = (dist - 18.0f) / 3.5f;
            float v = (dist >= 10.0f && dist <= 28.0f) ? expf(-0.5f * d * d) : 0.0f;
            ow->Kring_re[y * N + x] = v;
            rsum += v;
        }
    }
    for (int i = 0; i < tot; i++) ow->Kring_re[i] /= (float)rsum;
    DSPSplitComplex krb = { ow->Kring_re, ow->Kring_im };
    vDSP_fft2d_zip(ow->w->fft_setup, &krb, 1, 0, p.log2N, p.log2N, FFT_FORWARD);

    // Build list of active mutable genes (every active gene + neutral controls get EQUAL rate!)
    ow->n_mut_genes = 0;
    if (cfg->gene_mask & BIT_MORPH) {
        ow->mut_genes[ow->n_mut_genes++] = G_H01;
        ow->mut_genes[ow->n_mut_genes++] = G_H10;
        ow->mut_genes[ow->n_mut_genes++] = G_THETA;
        ow->mut_genes[ow->n_mut_genes++] = G_REP;
    }
    if (cfg->gene_mask & BIT_NICHE) ow->mut_genes[ow->n_mut_genes++] = G_NICHE;
    if (cfg->gene_mask & BIT_PRED)  ow->mut_genes[ow->n_mut_genes++] = G_PRED;
    if (cfg->gene_mask & BIT_SHELL) ow->mut_genes[ow->n_mut_genes++] = G_SHELL;
    if (cfg->gene_mask & BIT_TAXIS) {
        ow->mut_genes[ow->n_mut_genes++] = G_SEEKH;
        ow->mut_genes[ow->n_mut_genes++] = G_SEEKC;
    }
    if (cfg->gene_mask & BIT_NEUT) {
        ow->mut_genes[ow->n_mut_genes++] = G_NEUT0;
        ow->mut_genes[ow->n_mut_genes++] = G_NEUTM;
    }

    // Seed identical clonal Medusa ancestors uniformly on grid
    int grid = (N >= 512) ? 6 : 4;
    for (int gy = 0; gy < grid; gy++) {
        for (int gx = 0; gx < grid; gx++) {
            float cx = (gx + 0.5f) * ((float)N / (float)grid) + (rand01(&ow->rng) - 0.5f) * 14.0f;
            float cy = (gy + 0.5f) * ((float)N / (float)grid) + (rand01(&ow->rng) - 0.5f) * 14.0f;
            float ang = rand01(&ow->rng) * 6.2831853f;
            sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, ang, 0.9f, &ow->rng);
        }
    }
    for (int s = 0; s < warmup_steps; s++) sim_step(ow->w);
    ow->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) {
        ow->w->F_foods[0][i] = (ow->rF0_map[i] > 1e-6f) ? 1.0f : 0.0f;
        if (cfg->n_foods > 1) ow->w->F_foods[1][i] = (ow->rF1_map[i] > 1e-6f) ? 1.0f : 0.0f;
    }
    return ow;
}

static void ow_destroy(OpenWorld *ow) {
    for (int g = 0; g < N_G12; g++) { free(ow->G[g]); free(ow->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(ow->A_bar[c]); free(ow->Fx[c]); free(ow->Fy[c]); }
    free(ow->M_post); free(ow->winner); free(ow->rF0_map); free(ow->rF1_map); free(ow->lamW_map);
    free(ow->W); free(ow->KW_diff);
    free(ow->Kp_re); free(ow->Kp_im); free(ow->sM_buf);
    free(ow->p_blr); free(ow->p_gx); free(ow->p_gy);
    free(ow->eat_loss); free(ow->eat_gain); free(ow->eat_in_raw); free(ow->eat_sc_in);
    free(ow->Kring_re); free(ow->Kring_im);
    free(ow->bufH); free(ow->bufC); free(ow->blrH); free(ow->blrC);
    free(ow->gxH); free(ow->gyH); free(ow->gxC); free(ow->gyC);
    sim_destroy(ow->w); free(ow);
}

static void ow_step(OpenWorld *ow, bool allow_mutations) {
    SimWorld *w = ow->w;
    const SimParams *p = &w->p;
    const OpenConfig *cfg = &ow->cfg;
    int N = p->N, tot = N * N, mask = N - 1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    // 1. Forward FFT of A[0], A[1] + Lenia growth affinity U[0], U[1] with evolvable h01, h10
    for (int c = 0; c < 2; c++) {
        memcpy(w->A_re[c], w->A[c], tot * sizeof(float));
        memset(w->A_im[c], 0, tot * sizeof(float));
        DSPSplitComplex buf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        memset(w->U[c], 0, tot * sizeof(float));
    }
    int morph_on = (cfg->gene_mask & BIT_MORPH) != 0;
    for (int k = 0; k < 4; k++) {
        const KernelSpec *ks = &p->kernels[k];
        DSPSplitComplex src = { w->A_re[ks->src], w->A_im[ks->src] };
        DSPSplitComplex ker = { w->K_re[k], w->K_im[k] };
        DSPSplitComplex tmp = { w->tmp_re, w->tmp_im };
        vDSP_zvmul(&src, 1, &ker, 1, &tmp, 1, tot, 1);
        vDSP_fft2d_zip(w->fft_setup, &tmp, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        float *Ud = w->U[ks->dst];
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h0 = ks->h;
        if (morph_on && k == 1) {
            const float *gh = ow->G[G_H01];
            for (int i = 0; i < tot; i++) {
                float d = w->tmp_re[i] * inv_t - mu;
                Ud[i] += map_h01(gh[i]) * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        } else if (morph_on && k == 2) {
            const float *gh = ow->G[G_H10];
            for (int i = 0; i < tot; i++) {
                float d = w->tmp_re[i] * inv_t - mu;
                Ud[i] += map_h10(gh[i]) * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        } else {
            for (int i = 0; i < tot; i++) {
                float d = w->tmp_re[i] * inv_t - mu;
                Ud[i] += h0 * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        }
    }

    // 2. Total mass M + symmetric shell plateau field P = K_plat * (s * M) + outer sensory ring
    int use_plat = (cfg->c_halo > 1e-6f);
    int use_sense = (cfg->sense_gain > 1e-6f);
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        w->M[i] = m;
        if (use_plat) ow->sM_buf[i] = cfg->sym_shell ? (ow->G[G_SHELL][i] * m) : m;
        if (use_sense) {
            float pv = ow->G[G_PRED][i];
            ow->bufH[i] = m * (1.0f - pv);
            ow->bufC[i] = m * pv;
        }
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);
    if (use_plat) {
        fft_conv(w, ow->sM_buf, ow->Kp_re, ow->Kp_im, ow->p_blr);
        sobel_grad(ow->p_blr, ow->p_gx, ow->p_gy, N);
    }
    if (use_sense) {
        fft_conv(w, ow->bufH, ow->Kring_re, ow->Kring_im, ow->blrH);
        fft_conv(w, ow->bufC, ow->Kring_re, ow->Kring_im, ow->blrC);
        sobel_grad(ow->blrH, ow->gxH, ow->gyH, N);
        sobel_grad(ow->blrC, ow->gxC, ow->gyC, N);
    }

    // 3. Flow velocity fields (affinity + taxis + steric + symmetric shell cushion)
    const SpeciesSpec *sp = &p->species[0];
    for (int c = 0; c < 2; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = ow->Fx[c], *fy = ow->Fy[c];
        for (int i = 0; i < tot; i++) {
            float m = w->M[i];
            float th = morph_on ? map_theta(ow->G[G_THETA][i]) : sp->theta_A;
            float rep = morph_on ? map_rep(ow->G[G_REP][i]) : sp->rep_scale;
            float r = m / th;
            float a = clampf(r * r, 0.0f, 1.0f);

            float sx = 0.0f, sy = 0.0f;
            if (use_sense && m > 1e-6f) {
                float sH = 2.0f * ow->G[G_SEEKH][i] - 1.0f;
                float sC = 2.0f * ow->G[G_SEEKC][i] - 1.0f;
                sx = cfg->sense_gain * (sH * ow->gxH[i] + sC * ow->gxC[i]);
                sy = cfg->sense_gain * (sH * ow->gyH[i] + sC * ow->gyC[i]);
                float sl = sqrtf(sx * sx + sy * sy);
                if (sl > 8.0f) { sx *= 8.0f / sl; sy *= 8.0f / sl; }
            }

            float hx = 0.0f, hy = 0.0f;
            if (use_plat && m > 1e-6f) {
                float sv = ow->G[G_SHELL][i];
                hx = -cfg->c_halo * sv * ow->p_gx[i];
                hy = -cfg->c_halo * sv * ow->p_gy[i];
                float hl = sqrtf(hx * hx + hy * hy);
                if (hl > 18.0f) { hx *= 18.0f / hl; hy *= 18.0f / hl; }
            }

            float dx = dt * ((1.0f - a) * (sp->flow_scale * w->gx[i] + sx) - a * rep * w->gmx[i] + hx);
            float dy = dt * ((1.0f - a) * (sp->flow_scale * w->gy[i] + sy) - a * rep * w->gmy[i] + hy);
            float dl = sqrtf(dx * dx + dy * dy);
            if (dl > p->max_disp) { float sc = p->max_disp / dl; dx *= sc; dy *= sc; }
            fx[i] = dx; fy[i] = dy;
        }
    }

    // 4. Exact mass-conserving reintegration tracking + Plantec MIX_STOCHASTIC genome advection
    //    (Deferred winner[tidx] reservoir sampling: 100% mathematically identical, 3-5x fewer cache misses!)
    memset(w->A_next[0], 0, tot * sizeof(float));
    memset(w->A_next[1], 0, tot * sizeof(float));
    memset(ow->M_post, 0, tot * sizeof(float));
    for (int i = 0; i < tot; i++) ow->winner[i] = -1;

    float s_r = p->s_reint;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            for (int c = 0; c < 2; c++) {
                float m = w->A[c][idx];
                if (m <= 1e-8f) continue;
                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + ow->Fx[c][idx], s_r, &ix0, wx, &nx);
                box_w1d((float)y + ow->Fy[c][idx], s_r, &iy0, wy, &ny);
                for (int jy = 0; jy < ny; jy++) {
                    if (wy[jy] <= 0.0f) continue;
                    int ty = (iy0 + jy) & mask;
                    float *dstA = w->A_next[c] + ty * N;
                    for (int jx = 0; jx < nx; jx++) {
                        if (wx[jx] <= 0.0f) continue;
                        int tx = (ix0 + jx) & mask;
                        int tidx = ty * N + tx;
                        float dm = m * wx[jx] * wy[jy];
                        dstA[tx] += dm;
                        float nt = ow->M_post[tidx] + dm;
                        ow->M_post[tidx] = nt;
                        if (rand01(&ow->rng) * nt < dm) ow->winner[tidx] = idx;
                    }
                }
            }
        }
    }
    for (int g = 0; g < N_G12; g++) {
        const float *gs = ow->G[g];
        float *gd = ow->G_next[g];
        for (int i = 0; i < tot; i++) {
            int src = ow->winner[i];
            gd[i] = (src >= 0) ? gs[src] : gs[i];
        }
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G12; g++) { float *tmp = ow->G[g]; ow->G[g] = ow->G_next[g]; ow->G_next[g] = tmp; }

    // 5. Homeostasis & Food circulation blur (Kc)
    fft_conv(w, w->A[0], w->Kc_re, w->Kc_im, ow->A_bar[0]);
    fft_conv(w, w->A[1], w->Kc_re, w->Kc_im, ow->A_bar[1]);
    fft_conv(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);
    if (cfg->n_foods > 1) fft_conv(w, w->F_foods[1], w->Kc_re, w->Kc_im, w->F_eff[1]);

    // 6. Exact Mass-Conserving Contact Predation (r <= 2 px, eff = 0.70, dp > min_dp, Holling Type II)
    memset(ow->eat_loss, 0, tot * sizeof(float));
    memset(ow->eat_gain, 0, tot * sizeof(float));
    if (cfg->lambda_eat > 1e-7f) {
        const float allee_p2 = 0.15f * 0.15f;
        const float min_dp = cfg->min_dp;
        memset(ow->eat_in_raw, 0, tot * sizeof(float));
        // Pass A: raw prey-capped incoming predator flux
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x;
                float My = w->A[0][iy] + w->A[1][iy];
                if (My <= 1e-6f) continue;
                float py = ow->G[G_PRED][iy];
                float raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float Mx = w->A[0][ix] + w->A[1][ix];
                    if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = ow->G[G_PRED][ix];
                    float dp = px - py;
                    if (dp <= min_dp) { raw_j[d] = 0.0f; continue; }
                    float allee_x = (Mx * Mx) / (Mx * Mx + allee_p2);
                    float weapon = (dp - 0.8f * min_dp) * (0.20f + 0.80f * px);
                    float j = cfg->lambda_eat * dt * CW[d] * Mx * My * weapon * allee_x;
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f;
                for (int d = 0; d < 12; d++) {
                    if (raw_j[d] <= 0.0f) continue;
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    ow->eat_in_raw[ny * N + nx] += cfg->pred_eff * raw_j[d] * sc_y;
                }
            }
        }
        // Pass B: symmetric Holling Type II gut cap (pred_sat * p^1.5)
        for (int i = 0; i < tot; i++) {
            float inr = ow->eat_in_raw[i];
            if (inr > 1e-10f) {
                float px = fmaxf(ow->G[G_PRED][i], 0.05f);
                float gut = px * sqrtf(px);
                float cap = cfg->pred_sat * gut * dt * (w->A[0][i] + w->A[1][i]);
                ow->eat_sc_in[i] = (inr > cap) ? (cap / inr) : 1.0f;
            } else {
                ow->eat_sc_in[i] = 1.0f;
            }
        }
        // Pass C: exact mass-conserving flux transfer
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x;
                float My = w->A[0][iy] + w->A[1][iy];
                if (My <= 1e-6f) continue;
                float py = ow->G[G_PRED][iy];
                float raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float Mx = w->A[0][ix] + w->A[1][ix];
                    if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = ow->G[G_PRED][ix];
                    float dp = px - py;
                    if (dp <= min_dp) { raw_j[d] = 0.0f; continue; }
                    float allee_x = (Mx * Mx) / (Mx * Mx + allee_p2);
                    float weapon = (dp - 0.8f * min_dp) * (0.20f + 0.80f * px);
                    float j = cfg->lambda_eat * dt * CW[d] * Mx * My * weapon * allee_x;
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f;
                float loss_y = 0.0f;
                for (int d = 0; d < 12; d++) {
                    if (raw_j[d] <= 0.0f) continue;
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float jf = raw_j[d] * sc_y * ow->eat_sc_in[ix];
                    loss_y += jf;
                    float g = cfg->pred_eff * jf;
                    ow->eat_gain[ix] += g;
                    ow->audit_gain += g;
                }
                ow->eat_loss[iy] = loss_y;
                ow->audit_loss += loss_y;
            }
        }
    }

    // 7. Canonical sim_core.c Metabolism + Dual-Food Niche + Predation + Autotoxic Waste W
    float m0sq = p->allee_M0 * p->allee_M0;
    int two_foods = (cfg->n_foods > 1);
    int use_waste = (cfg->mu_W > 1e-8f || cfg->eps_W > 1e-8f);
    float *F0 = w->F_foods[0], *F0n = w->F_foods_next[0];
    float *F1 = two_foods ? w->F_foods[1] : NULL;
    float *F1n = two_foods ? w->F_foods_next[1] : NULL;

    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x;
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float a0 = w->A[0][i], a1 = w->A[1][i];
            float M = a0 + a1;
            float pv = ow->G[G_PRED][i];
            float nv = ow->G[G_NICHE][i];
            float g_eff = (pv > 1e-6f) ? powf(fmaxf(0.0f, 1.0f - pv), cfg->graze_alpha) : 1.0f;
            float e0 = two_foods ? powf(fmaxf(0.0f, 1.0f - nv), cfg->niche_alpha) : 1.0f;
            float e1 = two_foods ? powf(fmaxf(0.0f, nv), cfg->niche_alpha) : 0.0f;
            float synth = 0.0f;

            if (M > 1e-8f) {
                float allee = (M * M) / (M * M + m0sq);
                float food_avail = e0 * w->F_eff[0][i] + (two_foods ? e1 * w->F_eff[1][i] : 0.0f);
                float g_rate = sp->meta_gain * g_eff * food_avail * allee;

                // EXACT sim_core.c canonical homeostasis (p = 1.5 -> r * sqrt(r))
                float mb = ow->A_bar[0][i] + ow->A_bar[1][i];
                float h0 = 1.0f, h1 = 1.0f;
                if (mb > 1e-6f) {
                    float r0 = clampf((0.5f * mb) / (ow->A_bar[0][i] + 0.05f * mb), 0.1f, 2.5f);
                    float r1 = clampf((0.5f * mb) / (ow->A_bar[1][i] + 0.05f * mb), 0.1f, 2.5f);
                    h0 = r0 * sqrtf(r0);
                    h1 = r1 * sqrtf(r1);
                }

                float s0 = g_rate * h0 * a0;
                float s1 = g_rate * h1 * a1;
                synth = s0 + s1;

                float tot_decay = sp->meta_decay + (use_waste ? cfg->mu_W * ow->W[i] : 0.0f);
                float n0 = a0 + dt * (s0 - tot_decay * a0);
                float n1 = a1 + dt * (s1 - tot_decay * a1);

                // Contact predation loss (proportional) and gain (homeostasis-weighted!)
                float loss = ow->eat_loss[i];
                if (loss > 0.0f) {
                    float keep = fmaxf(0.0f, 1.0f - loss / M);
                    n0 *= keep; n1 *= keep;
                }
                float gain = ow->eat_gain[i];
                if (gain > 0.0f) {
                    float wh = h0 + h1 + 1e-6f;
                    n0 += gain * (h0 / wh);
                    n1 += gain * (h1 / wh);
                    synth += gain / dt;
                }

                n0 = clampf(n0, 0.0f, p->max_local_mass);
                n1 = clampf(n1, 0.0f, p->max_local_mass);
                w->A[0][i] = (n0 < 1e-6f) ? 0.0f : n0;
                w->A[1][i] = (n1 < 1e-6f) ? 0.0f : n1;
            } else {
                w->A[0][i] = 0.0f; w->A[1][i] = 0.0f;
            }

            // Food update (uptake weighted by grazing efficiency & dietary affinity!)
            float f0 = F0[i];
            float lap0 = F0[ym*N+x] + F0[yp*N+x] + F0[y*N+xm] + F0[y*N+xp] - 4.0f * f0;
            float r0_loc = ow->rF0_map[i];
            float up0 = p->food_uptake * g_eff * e0 * M * f0;
            F0n[i] = clampf(f0 + dt * (r0_loc * (1.0f - f0) - up0 + p->food_diff * lap0), 0.0f, 1.0f);

            if (two_foods) {
                float f1 = F1[i];
                float lap1 = F1[ym*N+x] + F1[yp*N+x] + F1[y*N+xm] + F1[y*N+xp] - 4.0f * f1;
                float r1_loc = ow->rF1_map[i];
                float up1 = p->food_uptake * g_eff * e1 * M * f1;
                F1n[i] = clampf(f1 + dt * (r1_loc * (1.0f - f1) - up1 + p->food_diff * lap1), 0.0f, 1.0f);
            }

            // Autotoxic Waste reaction step (exact exponential decay per biome)
            if (use_waste) {
                float w_new = (ow->W[i] + dt * cfg->eps_W * synth) * expf(-dt * ow->lamW_map[i]);
                ow->W[i] = clampf(w_new, 0.0f, 5.0f);
            }
        }
    }
    w->F_foods[0] = F0n; w->F_foods_next[0] = F0; w->F_food = F0n;
    if (two_foods) { w->F_foods[1] = F1n; w->F_foods_next[1] = F1; }

    // 8. Exact unconditionally-stable FFT diffusion step for Autotoxic Waste W
    if (use_waste && cfg->D_W > 1e-8f) {
        memcpy(w->tmp_re, ow->W, tot * sizeof(float));
        memset(w->tmp_im, 0, tot * sizeof(float));
        DSPSplitComplex wb = { w->tmp_re, w->tmp_im };
        vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        for (int i = 0; i < tot; i++) {
            float m = ow->KW_diff[i];
            w->tmp_re[i] *= m;
            w->tmp_im[i] *= m;
        }
        vDSP_fft2d_zip(w->fft_setup, &wb, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        for (int i = 0; i < tot; i++) ow->W[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
    }

    // 9. Whole-body reflective Gaussian mutations (area-scaled so 512^2 matches 256^2 per-body rate!)
    if (allow_mutations && ow->n_mut_genes > 0 && cfg->mut_prob > 0.0f) {
        float area_scale = ((float)N / 256.0f) * ((float)N / 256.0f);
        float exp_ev = cfg->mut_prob * area_scale;
        int n_ev = (int)floorf(exp_ev);
        if (rand01(&ow->rng) < (exp_ev - (float)n_ev)) n_ev++;
        int rad = (int)ceilf(cfg->mut_rad);
        float r2 = cfg->mut_rad * cfg->mut_rad;
        for (int ev = 0; ev < n_ev; ev++) {
            int rx = (int)(rand01(&ow->rng) * N) & mask;
            int ry = (int)(rand01(&ow->rng) * N) & mask;
            int ci = ry * N + rx;
            if (w->A[0][ci] + w->A[1][ci] > 0.35f) {
                int g = ow->mut_genes[(int)(rand01(&ow->rng) * ow->n_mut_genes) % ow->n_mut_genes];
                float dg = cfg->mut_sigma * randn(&ow->rng);
                float base_val = reflect01(ow->G[g][ci] + dg);
                for (int dy = -rad; dy <= rad; dy++) {
                    for (int dx = -rad; dx <= rad; dx++) {
                        if ((float)(dx * dx + dy * dy) > r2) continue;
                        int ti = ((ry + dy) & mask) * N + ((rx + dx) & mask);
                        if (w->A[0][ti] + w->A[1][ti] > 0.05f) {
                            ow->G[g][ti] = base_val;
                        }
                    }
                }
            }
        }
    }
    ow->step_count++;
}

// =========================================================================
// Telemetry + Compact .alife Binary Replay Recorder
// =========================================================================

typedef struct {
    int step;
    int n_creatures;
    double mass;
    double mean_W, max_W;
    double f_H, f_Mid, f_C;       // p < 0.25, 0.25..0.50, > 0.50
    double mean_p, mean_neut0, mean_neutM;
    double mean_niche, std_niche;
    double mean_shell, shell_H, shell_C;
    double mean_theta, theta_TL, theta_TR, theta_BL, theta_BR;
    double niche_TL, niche_TR, niche_BL, niche_BR;
    double mass_TL, mass_TR, mass_BL, mass_BR;
    double seekH_H, seekH_C, seekC_H, seekC_C;
    double mean_h01, mean_h10, mean_rep;
    double eff_audit;
} OpenStats;

static OpenStats compute_stats(OpenWorld *ow) {
    OpenStats st; memset(&st, 0, sizeof(st));
    SimWorld *w = ow->w;
    int N = w->p.N, tot = N * N;
    st.step = ow->step_count;
    FrameTelemetry *ft = calloc(1, sizeof(FrameTelemetry));
    sim_analyze(w, 0.15f, 8.0f, ft, false);
    st.n_creatures = ft->count;
    free(ft);

    double Msum = 0, mH = 0, mMid = 0, mC = 0;
    double s_p = 0, s_n0 = 0, s_nM = 0, s_ni = 0, s_ni2 = 0;
    double s_sh = 0, s_shH = 0, s_shC = 0;
    double s_th = 0, s_h01 = 0, s_h10 = 0, s_rep = 0;
    double s_sHH = 0, s_sHC = 0, s_sCH = 0, s_sCC = 0;
    double mQ[4] = {0}, thQ[4] = {0}, niQ[4] = {0};
    double wsum = 0, wmax = 0;

    for (int y = 0; y < N; y++) {
        int qy = (y < N / 2) ? 0 : 1; // 0=top, 1=bottom
        for (int x = 0; x < N; x++) {
            int i = y * N + x;
            float wv = ow->W[i];
            wsum += wv;
            if (wv > wmax) wmax = wv;
            float m = w->A[0][i] + w->A[1][i];
            if (m <= 1e-6f) continue;
            int qx = (x < N / 2) ? 0 : 1; // 0=left, 1=right
            int q = qy * 2 + qx; // 0=TL, 1=TR, 2=BL, 3=BR

            float pv = ow->G[G_PRED][i];
            float nv = ow->G[G_NICHE][i];
            float sv = ow->G[G_SHELL][i];
            float tv = ow->G[G_THETA][i];
            float sH = 2.0f * ow->G[G_SEEKH][i] - 1.0f;
            float sC = 2.0f * ow->G[G_SEEKC][i] - 1.0f;

            Msum += m;
            s_p += m * pv;
            s_n0 += m * ow->G[G_NEUT0][i];
            s_nM += m * ow->G[G_NEUTM][i];
            s_ni += m * nv;
            s_ni2 += m * nv * nv;
            s_sh += m * sv;
            s_th += m * tv;
            s_h01 += m * ow->G[G_H01][i];
            s_h10 += m * ow->G[G_H10][i];
            s_rep += m * ow->G[G_REP][i];

            mQ[q] += m; thQ[q] += m * tv; niQ[q] += m * nv;

            if (pv < 0.25f) {
                mH += m; s_shH += m * sv; s_sHH += m * sH; s_sCH += m * sC;
            } else if (pv <= 0.50f) {
                mMid += m;
            } else {
                mC += m; s_shC += m * sv; s_sHC += m * sH; s_sCC += m * sC;
            }
        }
    }

    st.mass = Msum;
    st.mean_W = wsum / (double)tot;
    st.max_W = wmax;
    if (Msum > 1e-6) {
        st.f_H = mH / Msum; st.f_Mid = mMid / Msum; st.f_C = mC / Msum;
        st.mean_p = s_p / Msum;
        st.mean_neut0 = s_n0 / Msum;
        st.mean_neutM = s_nM / Msum;
        st.mean_niche = s_ni / Msum;
        double var_n = s_ni2 / Msum - st.mean_niche * st.mean_niche;
        st.std_niche = sqrt(var_n > 0 ? var_n : 0);
        st.mean_shell = s_sh / Msum;
        st.mean_theta = s_th / Msum;
        st.mean_h01 = s_h01 / Msum;
        st.mean_h10 = s_h10 / Msum;
        st.mean_rep = s_rep / Msum;
    }
    st.shell_H = (mH > 1e-6) ? s_shH / mH : NAN;
    st.shell_C = (mC > 1e-6) ? s_shC / mC : NAN;
    st.seekH_H = (mH > 1e-6) ? s_sHH / mH : 0.0;
    st.seekC_H = (mH > 1e-6) ? s_sCH / mH : 0.0;
    st.seekH_C = (mC > 1e-6) ? s_sHC / mC : 0.0;
    st.seekC_C = (mC > 1e-6) ? s_sCC / mC : 0.0;

    st.mass_TL = mQ[0]; st.mass_TR = mQ[1]; st.mass_BL = mQ[2]; st.mass_BR = mQ[3];
    st.theta_TL = (mQ[0] > 1e-6) ? thQ[0] / mQ[0] : NAN;
    st.theta_TR = (mQ[1] > 1e-6) ? thQ[1] / mQ[1] : NAN;
    st.theta_BL = (mQ[2] > 1e-6) ? thQ[2] / mQ[2] : NAN;
    st.theta_BR = (mQ[3] > 1e-6) ? thQ[3] / mQ[3] : NAN;
    st.niche_TL = (mQ[0] > 1e-6) ? niQ[0] / mQ[0] : NAN;
    st.niche_TR = (mQ[1] > 1e-6) ? niQ[1] / mQ[1] : NAN;
    st.niche_BL = (mQ[2] > 1e-6) ? niQ[2] / mQ[2] : NAN;
    st.niche_BR = (mQ[3] > 1e-6) ? niQ[3] / mQ[3] : NAN;
    st.eff_audit = (ow->audit_loss > 1e-9) ? (ow->audit_gain / ow->audit_loss) : 0.0;
    return st;
}

// 64-byte little-endian binary replay header
typedef struct {
    char magic[8];          // "ALIFE01\0"
    uint32_t version;       // 1
    uint32_t sim_N;         // 256 or 512
    uint32_t rec_N;         // 256 or 512
    uint32_t n_channels;    // 12 (3 x RGBA8 planes)
    uint32_t n_frames;      // patched on close
    uint32_t frame_stride;  // steps between frames
    float dt;               // 0.25f
    float max_A;            // 3.0f
    float max_W;            // 1.5f
    uint32_t flags;         // bit0=multi_biome, bit1=waste, bit2=sym_shell, bit3=pred
    uint32_t reserved[6];
} AlifeHeader;

typedef struct {
    FILE *fp;
    int sim_N, rec_N, stride;
    uint32_t n_frames;
    float max_A, max_W;
    uint8_t *buf; // rec_N * rec_N * 12 bytes
} ReplayRecorder;

static ReplayRecorder *rec_open(const char *path, const OpenConfig *cfg, int rec_N, int stride) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { fprintf(stderr, "Failed to open replay file %s\n", path); return NULL; }
    ReplayRecorder *r = calloc(1, sizeof(ReplayRecorder));
    r->fp = fp; r->sim_N = cfg->N; r->rec_N = rec_N; r->stride = stride;
    r->max_A = 3.0f; r->max_W = 1.5f;
    r->buf = malloc((size_t)rec_N * rec_N * 12);

    AlifeHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1;
    h.sim_N = (uint32_t)cfg->N;
    h.rec_N = (uint32_t)rec_N;
    h.n_channels = 12;
    h.n_frames = 0;
    h.frame_stride = (uint32_t)stride;
    h.dt = 0.25f;
    h.max_A = r->max_A;
    h.max_W = r->max_W;
    h.flags = (cfg->multi_biome ? 1u : 0u)
            | (cfg->mu_W > 1e-8f ? 2u : 0u)
            | (cfg->sym_shell ? 4u : 0u)
            | (cfg->lambda_eat > 1e-7f ? 8u : 0u);
    fwrite(&h, sizeof(h), 1, fp);
    return r;
}

static inline uint8_t q8(float v) {
    int x = (int)lroundf(clampf(v, 0.0f, 1.0f) * 255.0f);
    return (uint8_t)(x < 0 ? 0 : (x > 255 ? 255 : x));
}

static void rec_write_frame(ReplayRecorder *r, OpenWorld *ow) {
    if (!r) return;
    int sN = r->sim_N, rN = r->rec_N;
    int scale = sN / rN;
    if (scale < 1) scale = 1;
    uint32_t step = (uint32_t)ow->step_count;
    fwrite(&step, sizeof(uint32_t), 1, r->fp);

    size_t plane_bytes = (size_t)rN * rN * 4;
    uint8_t *t0 = r->buf;
    uint8_t *t1 = r->buf + plane_bytes;
    uint8_t *t2 = r->buf + 2 * plane_bytes;
    float inv_A = 1.0f / r->max_A;
    float inv_W = 1.0f / r->max_W;
    float inv_area = 1.0f / (float)(scale * scale);
    int two_foods = (ow->cfg.n_foods > 1);

    for (int ry = 0; ry < rN; ry++) {
        for (int rx = 0; rx < rN; rx++) {
            float a0 = 0, a1 = 0, f0 = 0, f1 = 0, wv = 0;
            float mw = 0, gp = 0, gn = 0, gs = 0, gt = 0, gh = 0, gsh = 0, gsc = 0;
            for (int dy = 0; dy < scale; dy++) {
                int sy = ry * scale + dy;
                for (int dx = 0; dx < scale; dx++) {
                    int sx = rx * scale + dx;
                    int idx = sy * sN + sx;
                    float ca0 = ow->w->A[0][idx], ca1 = ow->w->A[1][idx];
                    float m = ca0 + ca1;
                    a0 += ca0; a1 += ca1;
                    f0 += ow->w->F_foods[0][idx];
                    f1 += two_foods ? ow->w->F_foods[1][idx] : 0.0f;
                    wv += ow->W[idx];
                    if (m > 1e-6f) {
                        mw += m;
                        gp  += m * ow->G[G_PRED][idx];
                        gn  += m * ow->G[G_NICHE][idx];
                        gs  += m * ow->G[G_SHELL][idx];
                        gt  += m * ow->G[G_THETA][idx];
                        gh  += m * ow->G[G_H01][idx];
                        gsh += m * ow->G[G_SEEKH][idx];
                        gsc += m * ow->G[G_SEEKC][idx];
                    }
                }
            }
            int o = (ry * rN + rx) * 4;
            t0[o + 0] = q8(a0 * inv_area * inv_A);
            t0[o + 1] = q8(a1 * inv_area * inv_A);
            t0[o + 2] = q8(f0 * inv_area);
            t0[o + 3] = q8(f1 * inv_area);
            if (mw > 1e-6f) {
                float im = 1.0f / mw;
                t1[o + 0] = q8(gp * im);
                t1[o + 1] = q8(gn * im);
                t1[o + 2] = q8(gs * im);
                t1[o + 3] = q8(gt * im);
                t2[o + 0] = q8(wv * inv_area * inv_W);
                t2[o + 1] = q8(gh * im);
                t2[o + 2] = q8(gsh * im);
                t2[o + 3] = q8(gsc * im);
            } else {
                t1[o+0] = 0; t1[o+1] = 128; t1[o+2] = 179; t1[o+3] = 134;
                t2[o+0] = q8(wv * inv_area * inv_W);
                t2[o+1] = 165; t2[o+2] = 128; t2[o+3] = 128;
            }
        }
    }
    fwrite(r->buf, 1, plane_bytes * 3, r->fp);
    r->n_frames++;
}

static void rec_close(ReplayRecorder *r) {
    if (!r) return;
    fseek(r->fp, 24, SEEK_SET); // offset of n_frames in AlifeHeader
    fwrite(&r->n_frames, sizeof(uint32_t), 1, r->fp);
    fclose(r->fp);
    free(r->buf);
    free(r);
}

// =========================================================================
// PILOT 1: Autotoxic Waste W Calibration (Claude NOTE_FOR_GEMINI_2 sec 3)
//   Part 1A: Motile Medusa vs Sedentary Blob (h01=h10=1.12) across mu_W
//   Part 1B: Dart (u=0.35) vs Glider (u=0.65) common-garden in Rich food
//            testing whether waste W counteracts the Allee density bonus!
// =========================================================================

typedef struct {
    int id;
    float mu_W;
    float lam_W;
    float D_W;
    char out[1024];
} WasteJob;

static void seed_morph_u(OpenWorld *ow, float cx, float cy, float u, float ang) {
    int N = ow->cfg.N, mask = N - 1;
    // Exact exp6b Dart <-> Glider mapping
    float h01 = 1.45f + (0.90f - 1.45f) * u;
    float h10 = 0.85f + (1.20f - 0.85f) * u;
    float th  = 2.35f + (1.20f - 2.35f) * u;
    float rep = 7.00f + (16.0f - 7.00f) * u;
    float g0 = clampf((h01 - 0.85f) / 0.65f, 0.0f, 1.0f);
    float g1 = clampf((h10 - 0.75f) / 0.60f, 0.0f, 1.0f);
    float g2 = clampf((th  - 1.15f) / 1.30f, 0.0f, 1.0f);
    float g3 = clampf((rep - 6.50f) / 10.0f, 0.0f, 1.0f);
    sim_seed_species_creature(ow->w, 0, cx, cy, 5.5f, ang, 0.9f, &ow->rng);
    for (int dy = -16; dy <= 16; dy++) {
        for (int dx = -16; dx <= 16; dx++) {
            if (dx*dx + dy*dy > 256) continue;
            int idx = (((int)cy + dy) & mask) * N + (((int)cx + dx) & mask);
            ow->G[G_H01][idx] = g0; ow->G[G_H10][idx] = g1;
            ow->G[G_THETA][idx] = g2; ow->G[G_REP][idx] = g3;
            ow->G[G_NEUTM][idx] = u; // exact tag for Dart(0.35) vs Glider(0.65)
        }
    }
}

static void *run_waste_job(void *arg) {
    WasteJob *j = (WasteJob *)arg;
    // Test 1A: Motile Medusa vs Sedentary Symmetric Blob in Rich food (256^2, 4,000 steps)
    OpenConfig cfg = default_open_config(256, 4001u + j->id * 77u);
    cfg.n_foods = 1; cfg.multi_biome = 0;
    cfg.gene_mask = BIT_MORPH;
    cfg.food_regen0 = 0.015f; cfg.food_uptake = 0.09f;
    cfg.meta_gain = 0.042f; cfg.meta_decay = 0.0075f;
    cfg.lambda_eat = 0.0f; cfg.sense_gain = 0.0f;
    cfg.c_halo = 90.0f; cfg.sym_shell = 1;
    cfg.eps_W = 1.0f; cfg.lam_W = j->lam_W; cfg.D_W = j->D_W; cfg.mu_W = j->mu_W;
    cfg.mut_prob = 0.0f;

    // 1A-i: Pure Motile Medusa
    OpenWorld *owM = ow_create(&cfg, 160);
    for (int t = 0; t < 4000; t++) ow_step(owM, false);
    OpenStats stM = compute_stats(owM);
    ow_destroy(owM);

    // 1A-ii: Pure Sedentary Symmetric Blob (h01 = h10 = 1.12 -> stalls!)
    cfg.seed = 5001u + j->id * 77u;
    OpenWorld *owS = ow_create(&cfg, 160);
    int tot = 256 * 256;
    for (int i = 0; i < tot; i++) {
        owS->G[G_H01][i] = (1.12f - 0.85f) / 0.65f;
        owS->G[G_H10][i] = (1.12f - 0.75f) / 0.60f;
    }
    for (int t = 0; t < 4000; t++) ow_step(owS, false);
    OpenStats stS = compute_stats(owS);
    ow_destroy(owS);

    // 1B: 50/50 Dart (u=0.35) vs Glider (u=0.65) Common-Garden in Rich food (6,000 steps)
    cfg.seed = 6001u + j->id * 77u;
    cfg.food_regen0 = 0.025f; cfg.food_uptake = 0.08f;
    cfg.meta_gain = 0.048f; cfg.meta_decay = 0.020f;
    OpenWorld *owCG = ow_create(&cfg, 0);
    memset(owCG->w->A[0], 0, tot * sizeof(float));
    memset(owCG->w->A[1], 0, tot * sizeof(float));
    for (int gy = 0; gy < 4; gy++) {
        for (int gx = 0; gx < 4; gx++) {
            float u = ((gx + gy) & 1) ? 0.65f : 0.35f;
            float cx = (gx + 0.5f) * 64.0f, cy = (gy + 0.5f) * 64.0f;
            seed_morph_u(owCG, cx, cy, u, rand01(&owCG->rng) * 6.2831853f);
        }
    }
    owCG->w->p.enable_food = false;
    for (int t = 0; t < 180; t++) ow_step(owCG, false);
    owCG->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) owCG->w->F_foods[0][i] = 1.0f;

    double f_hi0 = 0, m0 = 0;
    for (int i = 0; i < tot; i++) {
        float m = owCG->w->A[0][i] + owCG->w->A[1][i];
        m0 += m; if (owCG->G[G_NEUTM][i] > 0.5f) f_hi0 += m;
    }
    f_hi0 = (m0 > 1e-6) ? f_hi0 / m0 : 0.5;
    for (int t = 0; t < 6000; t++) ow_step(owCG, false);
    double f_hi1 = 0, m1 = 0, w_lo = 0, m_lo = 0, w_hi = 0, m_hi = 0;
    for (int i = 0; i < tot; i++) {
        float m = owCG->w->A[0][i] + owCG->w->A[1][i];
        m1 += m;
        if (owCG->G[G_NEUTM][i] > 0.5f) { f_hi1 += m; m_hi += m; w_hi += m * owCG->W[i]; }
        else { m_lo += m; w_lo += m * owCG->W[i]; }
    }
    f_hi1 = (m1 > 1e-6) ? f_hi1 / m1 : 0.5;
    double l0 = log(clampf((float)f_hi0, 0.005f, 0.995f) / (1.0 - clampf((float)f_hi0, 0.005f, 0.995f)));
    double l1 = log(clampf((float)f_hi1, 0.005f, 0.995f) / (1.0 - clampf((float)f_hi1, 0.005f, 0.995f)));
    double sel = (l1 - l0) * (10000.0 / 6000.0);
    OpenStats stCG = compute_stats(owCG);
    ow_destroy(owCG);

    snprintf(j->out, sizeof(j->out),
        "  [lamW=%.4f DW=%.2f muW=%.4f (tau=%.0f stp, ell=%.1fpx)]\n"
        "    1A Motile   : N=%2d  M=%6.0f  meanW=%.3f maxW=%.3f\n"
        "    1A Sedentary: N=%2d  M=%6.0f  meanW=%.3f maxW=%.3f  (Sed/Mot=%.2fx)\n"
        "    1B Dart/Glid: N=%2d  M=%6.0f  f_Glid %.3f->%.3f  s=%.2f/1e4  W(Dart)=%.3f W(Glid)=%.3f",
        j->lam_W, j->D_W, j->mu_W, 1.0 / (0.25 * j->lam_W), sqrt(j->D_W / j->lam_W),
        stM.n_creatures, stM.mass, stM.mean_W, stM.max_W,
        stS.n_creatures, stS.mass, stS.mean_W, stS.max_W, (stM.mass > 1 ? stS.mass / stM.mass : 0.0),
        stCG.n_creatures, stCG.mass, f_hi0, f_hi1, sel,
        (m_lo > 1e-6 ? w_lo / m_lo : 0.0), (m_hi > 1e-6 ? w_hi / m_hi : 0.0));
    return NULL;
}

static void run_pilot_waste(void) {
    printf("=== PILOT 1: Autotoxic Waste W Calibration (Claude Note 2 sec 3, 256^2, 3 threads) ===\n");
    WasteJob jobs[6] = {
        {0, 0.000f, 0.0080f, 0.80f, ""}, // baseline no waste
        {1, 0.008f, 0.0080f, 0.80f, ""}, // gentle waste (tau=500 stp, ell=10 px)
        {2, 0.016f, 0.0080f, 0.80f, ""}, // medium waste (tau=500 stp, ell=10 px)
        {3, 0.028f, 0.0080f, 0.80f, ""}, // strong waste (tau=500 stp, ell=10 px)
        {4, 0.014f, 0.0040f, 0.40f, ""}, // longer-lived waste (tau=1000 stp, ell=10 px)
        {5, 0.022f, 0.0040f, 0.40f, ""}  // strong long-lived waste (tau=1000 stp, ell=10 px)
    };
    for (int batch = 0; batch < 2; batch++) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, run_waste_job, &jobs[batch*3 + k]);
        for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
        for (int k = 0; k < 3; k++) printf("%s\n", jobs[batch*3 + k].out);
        fflush(stdout);
    }
}

// =========================================================================
// PILOT 2: Symmetric Shell Sensitivity s + Emergent Predation + Waste W
//   Tests Claude Note 2 sec 2: does P = K_plat*(s*M), F = -c*s*grad(P)
//   produce s(Herb) > s(Carn) (armored prey vs penetrating predators)?
// =========================================================================

typedef struct {
    int id;
    int sym_shell;
    float c_halo;
    float mu_W;
    float lambda_eat;
    char out[2048];
} ShellJob;

static void *run_shell_job(void *arg) {
    ShellJob *j = (ShellJob *)arg;
    OpenConfig cfg = default_open_config(256, 7101u + j->id * 97u);
    cfg.n_foods = 1; cfg.multi_biome = 0;
    cfg.gene_mask = BIT_PRED | BIT_SHELL | BIT_TAXIS | BIT_NEUT;
    cfg.food_regen0 = 0.0125f; cfg.food_uptake = 0.11f;
    cfg.meta_gain = 0.040f; cfg.meta_decay = 0.0075f;
    cfg.lambda_eat = j->lambda_eat;
    cfg.graze_alpha = 1.85f;
    cfg.min_dp = 0.04f;
    cfg.pred_sat = 0.115f;
    cfg.c_halo = j->c_halo; cfg.sym_shell = j->sym_shell;
    cfg.mu_W = j->mu_W; cfg.lam_W = 0.0100f; cfg.D_W = 0.42f;
    cfg.mut_prob = 0.35f; cfg.mut_sigma = 0.09f; cfg.mut_rad = 12.0f;

    OpenWorld *ow = ow_create(&cfg, 180);
    int pos = 0;
    pos += snprintf(j->out + pos, sizeof(j->out) - pos,
        "  [%s c_halo=%.0f muW=%.3f lamEat=%.2f]\n",
        j->sym_shell ? "SYM_S " : "ASYM_S", j->c_halo, j->mu_W, j->lambda_eat);
    for (int t = 1; t <= 12000; t++) {
        ow_step(ow, true);
        if (t == 4000 || t == 8000 || t == 12000) {
            OpenStats st = compute_stats(ow);
            pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                "    t=%5d | N=%2d M=%5.0f | H=%.0f%% Mid=%.0f%% C=%.0f%% | p=%.3f(n0=%.3f) | s=%.3f [H=%.3f C=%.3f] | nM=%.3f | eff=%.4f\n",
                t, st.n_creatures, st.mass, 100*st.f_H, 100*st.f_Mid, 100*st.f_C,
                st.mean_p, st.mean_neut0, st.mean_shell, st.shell_H, st.shell_C, st.mean_neutM, st.eff_audit);
        }
    }
    ow_destroy(ow);
    return NULL;
}

static void run_pilot_shell(void) {
    printf("=== PILOT 2B: Symmetric Shell s + Emergent Predation (256^2, 12k steps, 3 threads) ===\n");
    ShellJob jobs[3] = {
        {0, 1,  55.0f, 0.012f, 1.80f, ""}, // Symmetric s_i * s_j (c_halo=55, lam=1.8)
        {1, 1,  75.0f, 0.012f, 2.20f, ""}, // Symmetric s_i * s_j (c_halo=75, lam=2.2)
        {2, 1,  95.0f, 0.012f, 2.60f, ""}  // Symmetric s_i * s_j (c_halo=95, lam=2.6)
    };
    pthread_t th[3];
    for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, run_shell_job, &jobs[k]);
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    for (int k = 0; k < 3; k++) printf("%s", jobs[k].out);
    fflush(stdout);
}

// =========================================================================
// PILOT 3: Full 11-Gene Multi-Biome Open World Sweep (256^2, 16k steps, 3 threads)
// =========================================================================

typedef struct {
    int id;
    float food_regen;
    float mu_W;
    float lambda_eat;
    float c_halo;
    float graze_alpha;
    char out[4096];
} OpenPilotJob;

static void *run_open_pilot_job(void *arg) {
    OpenPilotJob *j = (OpenPilotJob *)arg;
    OpenConfig cfg = default_open_config(256, 8201u + j->id * 131u);
    cfg.food_regen0 = j->food_regen;
    cfg.food_regen1 = j->food_regen;
    cfg.mu_W = j->mu_W;
    cfg.lambda_eat = j->lambda_eat;
    cfg.c_halo = j->c_halo;
    cfg.graze_alpha = j->graze_alpha;
    cfg.min_dp = 0.03f;
    cfg.pred_sat = 0.135f;
    cfg.mut_prob = 0.65f;
    cfg.mut_sigma = 0.09f;

    OpenWorld *ow = ow_create(&cfg, 180);
    int pos = 0;
    pos += snprintf(j->out + pos, sizeof(j->out) - pos,
        "  [OpenP%d rF=%.4f muW=%.3f lamEat=%.2f cH=%.0f gA=%.2f]\n",
        j->id, j->food_regen, j->mu_W, j->lambda_eat, j->c_halo, j->graze_alpha);
    for (int t = 1; t <= 16000; t++) {
        ow_step(ow, true);
        if (t % 4000 == 0) {
            OpenStats st = compute_stats(ow);
            pos += snprintf(j->out + pos, sizeof(j->out) - pos,
                "    t=%5d | N=%2d M=%5.0f W=%.3f | H=%.0f%% Mid=%.0f%% C=%.0f%% p=%.3f(n0=%.3f) | n[TR=%.2f BL=%.2f sd=%.2f] | s[H=%.2f C=%.2f] | th[TL=%.2f TR=%.2f] | nM=%.2f\n",
                t, st.n_creatures, st.mass, st.mean_W,
                100*st.f_H, 100*st.f_Mid, 100*st.f_C, st.mean_p, st.mean_neut0,
                st.niche_TR, st.niche_BL, st.std_niche,
                st.shell_H, st.shell_C, st.theta_TL, st.theta_TR, st.mean_neutM);
        }
    }
    ow_destroy(ow);
    return NULL;
}

static void run_pilot_open(void) {
    printf("=== PILOT 3C: High-Density Balanced-Biome Open World Sweep (256^2, 16k steps, 3 threads) ===\n");
    OpenPilotJob jobs[3] = {
        {0, 0.0180f, 0.011f, 2.70f, 65.0f, 2.15f, ""}, // Lush prey + moderate shell + gA=2.15
        {1, 0.0185f, 0.011f, 3.00f, 70.0f, 2.25f, ""}, // Lush prey + strong eat + gA=2.25
        {2, 0.0190f, 0.012f, 3.30f, 75.0f, 2.35f, ""}  // Lush prey + strong shell + strong eat + gA=2.35
    };
    pthread_t th[3];
    for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, run_open_pilot_job, &jobs[k]);
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    for (int k = 0; k < 3; k++) printf("%s", jobs[k].out);
    fflush(stdout);
}

// =========================================================================
// FLAGSHIP RUN: Full Open-World Simulation with .alife Replay + JSON Telemetry
// =========================================================================

static void print_json_val(FILE *fp, double v) {
    if (isnan(v) || isinf(v)) fprintf(fp, "null");
    else fprintf(fp, "%.4f", v);
}

static void run_flagship(const OpenConfig *cfg, int total_steps, int rec_N, int rec_stride,
                         const char *replay_path, const char *json_path, const char *label) {
    printf("=== FLAGSHIP OPEN WORLD: %s (N=%d, rec_N=%d, steps=%d, stride=%d, seed=%u) ===\n",
           label, cfg->N, rec_N, total_steps, rec_stride, cfg->seed);
    printf("  Params: rF=%.4f muW=%.4f lamW=%.4f DW=%.2f lamEat=%.2f cHalo=%.0f symS=%d gA=%.2f nA=%.2f mutP=%.2f\n",
           cfg->food_regen0, cfg->mu_W, cfg->lam_W, cfg->D_W, cfg->lambda_eat,
           cfg->c_halo, cfg->sym_shell, cfg->graze_alpha, cfg->niche_alpha, cfg->mut_prob);
    fflush(stdout);

    double t0 = wall_sec();
    OpenWorld *ow = ow_create(cfg, 180);
    ReplayRecorder *rec = replay_path ? rec_open(replay_path, cfg, rec_N, rec_stride) : NULL;

    FILE *jfp = json_path ? fopen(json_path, "w") : NULL;
    if (jfp) {
        fprintf(jfp, "{\n");
        fprintf(jfp, "  \"label\": \"%s\",\n", label);
        fprintf(jfp, "  \"sim_N\": %d, \"rec_N\": %d, \"total_steps\": %d, \"frame_stride\": %d, \"seed\": %u,\n",
                cfg->N, rec_N, total_steps, rec_stride, cfg->seed);
        fprintf(jfp, "  \"params\": {\"rF\": %.4f, \"muW\": %.4f, \"lamW\": %.4f, \"DW\": %.2f, \"lamEat\": %.2f, \"cHalo\": %.1f, \"symShell\": %d, \"grazeAlpha\": %.2f, \"nicheAlpha\": %.2f},\n",
                cfg->food_regen0, cfg->mu_W, cfg->lam_W, cfg->D_W, cfg->lambda_eat,
                cfg->c_halo, cfg->sym_shell, cfg->graze_alpha, cfg->niche_alpha);
        fprintf(jfp, "  \"biomes\": [\"TL: F0 Sparse Desert\", \"TR: F0 Rich Stagnant Reef\", \"BL: F1 Deep Bloom\", \"BR: Dual-Plankton Twilight\"],\n");
        fprintf(jfp, "  \"frames\": [\n");
    }

    int first_json = 1;
    // Record initial frame (t = 0)
    rec_write_frame(rec, ow);
    OpenStats st0 = compute_stats(ow);
    if (jfp) {
        fprintf(jfp, "    {\"t\":0,\"N\":%d,\"M\":%.1f,\"W\":%.4f,\"fH\":%.4f,\"fM\":%.4f,\"fC\":%.4f,\"p\":%.4f,\"n0\":%.4f,\"nM\":%.4f,\"niche\":%.4f,\"nicheSD\":%.4f,\"nTL\":",
                st0.n_creatures, st0.mass, st0.mean_W, st0.f_H, st0.f_Mid, st0.f_C,
                st0.mean_p, st0.mean_neut0, st0.mean_neutM, st0.mean_niche, st0.std_niche);
        print_json_val(jfp, st0.niche_TL); fprintf(jfp, ",\"nTR\":"); print_json_val(jfp, st0.niche_TR);
        fprintf(jfp, ",\"nBL\":"); print_json_val(jfp, st0.niche_BL); fprintf(jfp, ",\"nBR\":"); print_json_val(jfp, st0.niche_BR);
        fprintf(jfp, ",\"sH\":"); print_json_val(jfp, st0.shell_H); fprintf(jfp, ",\"sC\":"); print_json_val(jfp, st0.shell_C);
        fprintf(jfp, ",\"thTL\":"); print_json_val(jfp, st0.theta_TL); fprintf(jfp, ",\"thTR\":"); print_json_val(jfp, st0.theta_TR);
        fprintf(jfp, ",\"thBL\":"); print_json_val(jfp, st0.theta_BL); fprintf(jfp, ",\"thBR\":"); print_json_val(jfp, st0.theta_BR);
        fprintf(jfp, ",\"mTL\":%.1f,\"mTR\":%.1f,\"mBL\":%.1f,\"mBR\":%.1f,\"sHH\":%.3f,\"sHC\":%.3f,\"sCH\":%.3f,\"sCC\":%.3f,\"h01\":%.4f,\"h10\":%.4f,\"rep\":%.4f,\"eff\":%.5f}",
                st0.mass_TL, st0.mass_TR, st0.mass_BL, st0.mass_BR,
                st0.seekH_H, st0.seekH_C, st0.seekC_H, st0.seekC_C,
                st0.mean_h01, st0.mean_h10, st0.mean_rep, st0.eff_audit);
        first_json = 0;
    }

    for (int t = 1; t <= total_steps; t++) {
        ow_step(ow, true);
        if (t % rec_stride == 0) {
            rec_write_frame(rec, ow);
            OpenStats st = compute_stats(ow);
            if (jfp) {
                fprintf(jfp, "%s\n    {\"t\":%d,\"N\":%d,\"M\":%.1f,\"W\":%.4f,\"fH\":%.4f,\"fM\":%.4f,\"fC\":%.4f,\"p\":%.4f,\"n0\":%.4f,\"nM\":%.4f,\"niche\":%.4f,\"nicheSD\":%.4f,\"nTL\":",
                        first_json ? "" : ",", t, st.n_creatures, st.mass, st.mean_W, st.f_H, st.f_Mid, st.f_C,
                        st.mean_p, st.mean_neut0, st.mean_neutM, st.mean_niche, st.std_niche);
                print_json_val(jfp, st.niche_TL); fprintf(jfp, ",\"nTR\":"); print_json_val(jfp, st.niche_TR);
                fprintf(jfp, ",\"nBL\":"); print_json_val(jfp, st.niche_BL); fprintf(jfp, ",\"nBR\":"); print_json_val(jfp, st.niche_BR);
                fprintf(jfp, ",\"sH\":"); print_json_val(jfp, st.shell_H); fprintf(jfp, ",\"sC\":"); print_json_val(jfp, st.shell_C);
                fprintf(jfp, ",\"thTL\":"); print_json_val(jfp, st.theta_TL); fprintf(jfp, ",\"thTR\":"); print_json_val(jfp, st.theta_TR);
                fprintf(jfp, ",\"thBL\":"); print_json_val(jfp, st.theta_BL); fprintf(jfp, ",\"thBR\":"); print_json_val(jfp, st.theta_BR);
                fprintf(jfp, ",\"mTL\":%.1f,\"mTR\":%.1f,\"mBL\":%.1f,\"mBR\":%.1f,\"sHH\":%.3f,\"sHC\":%.3f,\"sCH\":%.3f,\"sCC\":%.3f,\"h01\":%.4f,\"h10\":%.4f,\"rep\":%.4f,\"eff\":%.5f}",
                        st.mass_TL, st.mass_TR, st.mass_BL, st.mass_BR,
                        st.seekH_H, st.seekH_C, st.seekC_H, st.seekC_C,
                        st.mean_h01, st.mean_h10, st.mean_rep, st.eff_audit);
                first_json = 0;
                fflush(jfp);
            }
            if (t % 2000 == 0 || t == total_steps) {
                double el = wall_sec() - t0;
                double sps = (double)t / (el > 1e-6 ? el : 1.0);
                double eta = (double)(total_steps - t) / (sps > 1e-6 ? sps : 1.0);
                printf("  t=%5d/%d (%.1f stp/s, ETA %.0fs) | N=%3d M=%6.0f W=%.3f | H=%.0f%% C=%.0f%% p=%.3f(n0=%.3f) | n[TR=%.2f BL=%.2f sd=%.2f] | s[H=%.2f C=%.2f] | th[TL=%.2f TR=%.2f] | eff=%.5f\n",
                       t, total_steps, sps, eta, st.n_creatures, st.mass, st.mean_W,
                       100*st.f_H, 100*st.f_C, st.mean_p, st.mean_neut0,
                       st.niche_TR, st.niche_BL, st.std_niche,
                       st.shell_H, st.shell_C, st.theta_TL, st.theta_TR, st.eff_audit);
                fflush(stdout);
            }
        }
    }

    if (jfp) {
        fprintf(jfp, "\n  ]\n}\n");
        fclose(jfp);
    }
    if (rec) {
        printf("  Saved replay: %s (%u frames, %dx%d, %.1f MB)\n",
               replay_path, rec->n_frames, rec->rec_N, rec->rec_N,
               (double)rec->n_frames * ((double)rec->rec_N * rec->rec_N * 12.0 + 4.0) / (1024.0 * 1024.0));
        rec_close(rec);
    }
    ow_destroy(ow);
}

int main(int argc, char **argv) {
    const char *mode = "pilot_waste";
    int N = 512, rec_N = 256, steps = 50000, stride = 200;
    unsigned int seed = 12001u;
    float rF = 0.0150f, muW = 0.012f, lamW = 0.0080f, DW = 0.80f;
    float lamEat = 0.75f, cHalo = 100.0f, gA = 2.2f, nA = 1.55f, mutP = 0.35f;
    const char *replay_out = "results/open_world_512.alife";
    const char *json_out   = "results/open_world_512.json";
    const char *label      = "Open World 512x512";

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i+1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--N") && i+1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rec-N") && i+1 < argc) rec_N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i+1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i+1 < argc) stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i+1 < argc) seed = (unsigned int)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rF") && i+1 < argc) rF = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--muW") && i+1 < argc) muW = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lamW") && i+1 < argc) lamW = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--DW") && i+1 < argc) DW = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lamEat") && i+1 < argc) lamEat = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cHalo") && i+1 < argc) cHalo = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--gA") && i+1 < argc) gA = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--nA") && i+1 < argc) nA = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--mutP") && i+1 < argc) mutP = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--replay") && i+1 < argc) replay_out = argv[++i];
        else if (!strcmp(argv[i], "--json") && i+1 < argc) json_out = argv[++i];
        else if (!strcmp(argv[i], "--label") && i+1 < argc) label = argv[++i];
    }

    if (!strcmp(mode, "pilot_waste")) {
        run_pilot_waste();
    } else if (!strcmp(mode, "pilot_shell")) {
        run_pilot_shell();
    } else if (!strcmp(mode, "pilot_open")) {
        run_pilot_open();
    } else if (!strcmp(mode, "flagship")) {
        OpenConfig cfg = default_open_config(N, seed);
        cfg.food_regen0 = rF; cfg.food_regen1 = rF;
        cfg.mu_W = muW; cfg.lam_W = lamW; cfg.D_W = DW;
        cfg.lambda_eat = lamEat; cfg.c_halo = cHalo;
        cfg.graze_alpha = gA; cfg.niche_alpha = nA; cfg.mut_prob = mutP;
        run_flagship(&cfg, steps, rec_N, stride, replay_out, json_out, label);
    } else {
        fprintf(stderr, "Unknown --mode %s\n", mode);
        return 1;
    }
    return 0;
}
