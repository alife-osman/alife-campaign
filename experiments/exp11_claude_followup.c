#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 11: Direct Follow-Up to Claude's NOTE_FOR_GEMINI.md (2026-12-13)
//
//   Part A (Question 3 — Dart T1 Viability Audit):
//     Tests evolved sparse-food Dart morphs (u = 0.05, 0.10, 0.15) vs
//     u = 0.50 & founder u = 0.80 in:
//       (1) SOLO 3,000-step test (256^2, conserved mass)
//       (2) CROWD 3,000-step collision test (16 bodies, 256^2, 3 seeds)
//           both without plateau (c=0) and with plateau (c=120, r0=15).
//     Reports: N_start -> N_end, total mass, radius, matched-centroid speed,
//              fast fraction (>= 0.10 px/step).
//
//   Part B (Question 1 — Common-Garden Opposite-Response Gate near u = 0.50):
//     Exact 50/50 common-garden competition (u_low = 0.35 vs u_high = 0.65,
//     centered at u = 0.50, ZERO mutation, Plantec MIX_STOCHASTIC, 256^2,
//     8,000 steps, 3 seeds each!) measuring selection rate s = d(logit f_hi)/1e4:
//       - Env 1: SPARSE_CTRL (r_F=0.0026, c_halo=0) -> verify s < 0 (Darts win)
//       - Env 2: RICH_PLAT   (r_F=0.025, uptake=0.08, gain=0.048, decay=0.024, c=120, cap=6.0)
//       - Env 3: RICH_PLAT_HI(r_F=0.032, uptake=0.05, gain=0.042, decay=0.024, c=120, cap=6.0)
//       - Env 4: RICH_CAP22  (r_F=0.020, uptake=0.08, gain=0.055, decay=0.024, c=120, cap=2.2)
//     Reports exact seed, N, Mass, Speed, f_high(t=0 -> t=8k), and s/1e4!
// =========================================================================

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float rand01(unsigned int *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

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

// Exact exp6b Dart <-> Glider morph mapping (u in [0, 1])
static inline float morph_h1(float u)    { return 1.4500f + (0.9000f - 1.4500f) * u; }
static inline float morph_h2(float u)    { return 0.8500f + (1.2000f - 0.8500f) * u; }
static inline float morph_theta(float u) { return 2.3500f + (1.2000f - 2.3500f) * u; }
static inline float morph_rep(float u)   { return 7.0000f + (16.000f - 7.0000f) * u; }

typedef struct {
    SimWorld *w;
    float *U0, *U1, *A_bar[2], *Fx[2], *Fy[2], *M_post;
    float *G, *G_next; // pointwise u in [0, 1]
    float *Kp_re, *Kp_im, *p_blr, *p_gx, *p_gy;
    float c_halo, r_halo;
    unsigned int rng;
} MorphPlatWorld;

static MorphPlatWorld *mpw_create(int N, bool enable_food, float regen, float uptake, float gain, float decay, float cap, float c_halo, float r_halo, unsigned int seed) {
    MorphPlatWorld *mw = calloc(1, sizeof(MorphPlatWorld));
    SimParams p; memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.K_count = 4; p.R = 13.0f; p.dt = 0.25f; p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.8352f; p.n_steric = 2.0f; p.flow_scale = 22.5024f; p.rep_scale = 9.9429f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = enable_food; p.n_foods = 1;
    p.food_regen = regen; p.food_diff = 0.015f; p.food_uptake = uptake;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = cap;
    p.n_species = 1;
    KernelSpec ks[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(p.kernels, ks, sizeof(ks));
    p.species[0] = (SpeciesSpec){0, 2, 22.50f, 9.9429f, 1.8352f, {1,0},{0,0}, gain, decay, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};

    mw->w = sim_create(&p);
    mw->c_halo = c_halo; mw->r_halo = r_halo; mw->rng = seed;
    int tot = N * N;
    mw->A_bar[0] = malloc(tot*4); mw->A_bar[1] = malloc(tot*4);
    mw->Fx[0] = malloc(tot*4); mw->Fy[0] = malloc(tot*4);
    mw->Fx[1] = malloc(tot*4); mw->Fy[1] = malloc(tot*4);
    mw->M_post = malloc(tot*4);
    mw->G = malloc(tot*4); mw->G_next = malloc(tot*4);
    mw->Kp_re = calloc(tot, 4); mw->Kp_im = calloc(tot, 4);
    mw->p_blr = malloc(tot*4); mw->p_gx = malloc(tot*4); mw->p_gy = malloc(tot*4);

    double ks_sum = 0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N/2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N/2) ? x : x - N;
            float r = sqrtf((float)(dx*dx + dy*dy)) / r_halo;
            float r4 = r*r*r*r;
            float v = (r4 < 25.0f) ? expf(-r4) : 0.0f;
            mw->Kp_re[y*N+x] = v; ks_sum += v;
        }
    }
    for (int i = 0; i < tot; i++) mw->Kp_re[i] /= (float)ks_sum;
    DSPSplitComplex kb = { mw->Kp_re, mw->Kp_im };
    vDSP_fft2d_zip(mw->w->fft_setup, &kb, 1, 0, p.log2N, p.log2N, FFT_FORWARD);
    for (int i = 0; i < tot; i++) mw->w->F_foods[0][i] = 1.0f;
    return mw;
}

static void mpw_destroy(MorphPlatWorld *mw) {
    free(mw->A_bar[0]); free(mw->A_bar[1]); free(mw->Fx[0]); free(mw->Fy[0]); free(mw->Fx[1]); free(mw->Fy[1]);
    free(mw->M_post); free(mw->G); free(mw->G_next);
    free(mw->Kp_re); free(mw->Kp_im); free(mw->p_blr); free(mw->p_gx); free(mw->p_gy);
    sim_destroy(mw->w); free(mw);
}

static void mpw_step(MorphPlatWorld *mw) {
    SimWorld *w = mw->w;
    const SimParams *p = &w->p;
    int N = p->N, tot = N*N, mask = N-1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    for (int c = 0; c < 2; c++) {
        memcpy(w->A_re[c], w->A[c], tot*4); memset(w->A_im[c], 0, tot*4);
        DSPSplitComplex b = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &b, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        memset(w->U[c], 0, tot*4);
    }
    for (int k = 0; k < 4; k++) {
        const KernelSpec *ks = &p->kernels[k];
        DSPSplitComplex s = { w->A_re[ks->src], w->A_im[ks->src] }, kr = { w->K_re[k], w->K_im[k] }, tmp = { w->tmp_re, w->tmp_im };
        vDSP_zvmul(&s, 1, &kr, 1, &tmp, 1, tot, 1);
        vDSP_fft2d_zip(w->fft_setup, &tmp, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        float *Ud = w->U[ks->dst];
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h0 = ks->h;
        for (int i = 0; i < tot; i++) {
            float d = w->tmp_re[i] * inv_t - mu;
            float h = h0;
            if (k == 1) h = morph_h1(mw->G[i]);
            else if (k == 2) h = morph_h2(mw->G[i]);
            Ud[i] += h * (2.0f * expf(-d*d*inv2s2) - 1.0f);
        }
    }
    for (int i = 0; i < tot; i++) w->M[i] = w->A[0][i] + w->A[1][i];
    sobel_grad(w->M, w->gmx, w->gmy, N);
    if (mw->c_halo > 1e-6f) {
        fft_conv(w, w->M, mw->Kp_re, mw->Kp_im, mw->p_blr);
        sobel_grad(mw->p_blr, mw->p_gx, mw->p_gy, N);
    }
    const SpeciesSpec *sp = &p->species[0];
    for (int c = 0; c < 2; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = mw->Fx[c], *fy = mw->Fy[c];
        for (int i = 0; i < tot; i++) {
            float u = mw->G[i];
            float th = morph_theta(u), rep = morph_rep(u);
            float r = w->M[i] / th, a = clampf(r*r, 0.0f, 1.0f);
            float hx = 0.0f, hy = 0.0f;
            if (mw->c_halo > 1e-6f) {
                hx = -mw->c_halo * mw->p_gx[i]; hy = -mw->c_halo * mw->p_gy[i];
                float hl = sqrtf(hx*hx + hy*hy);
                if (hl > 18.0f) { hx *= 18.0f/hl; hy *= 18.0f/hl; }
            }
            float dx = dt * ((1.0f - a) * sp->flow_scale * w->gx[i] - a * rep * w->gmx[i] + hx);
            float dy = dt * ((1.0f - a) * sp->flow_scale * w->gy[i] - a * rep * w->gmy[i] + hy);
            float dl = sqrtf(dx*dx + dy*dy);
            if (dl > p->max_disp) { float sc = p->max_disp / dl; dx *= sc; dy *= sc; }
            fx[i] = dx; fy[i] = dy;
        }
    }
    memset(w->A_next[0], 0, tot*4); memset(w->A_next[1], 0, tot*4); memset(mw->M_post, 0, tot*4);
    memcpy(mw->G_next, mw->G, tot*4);
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y*N+x;
            for (int c = 0; c < 2; c++) {
                float m = w->A[c][idx]; if (m <= 1e-8f) continue;
                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + mw->Fx[c][idx], p->s_reint, &ix0, wx, &nx);
                box_w1d((float)y + mw->Fy[c][idx], p->s_reint, &iy0, wy, &ny);
                for (int jy = 0; jy < ny; jy++) {
                    if (wy[jy] <= 0.0f) continue;
                    int ty = (iy0 + jy) & mask;
                    for (int jx = 0; jx < nx; jx++) {
                        if (wx[jx] <= 0.0f) continue;
                        int tidx = ty*N + ((ix0 + jx) & mask);
                        float dm = m * wx[jx] * wy[jy];
                        w->A_next[c][tidx] += dm;
                        float nt = mw->M_post[tidx] + dm;
                        mw->M_post[tidx] = nt;
                        if (rand01(&mw->rng) * nt < dm) mw->G_next[tidx] = mw->G[idx];
                    }
                }
            }
        }
    }
    { float *t = w->A[0]; w->A[0] = w->A_next[0]; w->A_next[0] = t;
      t = w->A[1]; w->A[1] = w->A_next[1]; w->A_next[1] = t;
      t = mw->G; mw->G = mw->G_next; mw->G_next = t; }

    if (p->enable_food) {
        fft_conv(w, w->A[0], w->Kc_re, w->Kc_im, mw->A_bar[0]);
        fft_conv(w, w->A[1], w->Kc_re, w->Kc_im, mw->A_bar[1]);
        fft_conv(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);
        float m0sq = p->allee_M0 * p->allee_M0;
        float *F0 = w->F_foods[0], *Fn = w->F_foods_next[0];
        for (int y = 0; y < N; y++) {
            int ym = (y-1)&mask, yp = (y+1)&mask;
            for (int x = 0; x < N; x++) {
                int i = y*N+x, xm = (x-1)&mask, xp = (x+1)&mask;
                float a0 = w->A[0][i], a1 = w->A[1][i], M = a0 + a1;
                if (M > 1e-8f) {
                    float gate = (M*M) / (M*M + m0sq);
                    // Exact sim_core.c canonical homeostasis (ratio = 0.5*mb / (b + 0.05*mb), clamped [0.1, 2.5])
                    float mb = mw->A_bar[0][i] + mw->A_bar[1][i];
                    float h0 = 1.0f, h1 = 1.0f;
                    if (mb > 1e-6f) {
                        h0 = powf(clampf((0.5f * mb) / (mw->A_bar[0][i] + 0.05f * mb), 0.1f, 2.5f), p->homeo_power);
                        h1 = powf(clampf((0.5f * mb) / (mw->A_bar[1][i] + 0.05f * mb), 0.1f, 2.5f), p->homeo_power);
                    }
                    float gr = sp->meta_gain * w->F_eff[0][i] * gate;
                    float n0 = clampf(a0 + dt * (gr * h0 * a0 - sp->meta_decay * a0), 0.0f, p->max_local_mass);
                    float n1 = clampf(a1 + dt * (gr * h1 * a1 - sp->meta_decay * a1), 0.0f, p->max_local_mass);
                    w->A[0][i] = n0 < 1e-6f ? 0.0f : n0;
                    w->A[1][i] = n1 < 1e-6f ? 0.0f : n1;
                } else { w->A[0][i] = 0.0f; w->A[1][i] = 0.0f; }
                float f = F0[i], lap = F0[ym*N+x]+F0[yp*N+x]+F0[y*N+xm]+F0[y*N+xp]-4.0f*f;
                Fn[i] = clampf(f + dt * (p->food_regen*(1.0f - f) - p->food_uptake*M*f + p->food_diff*lap), 0.0f, 1.0f);
            }
        }
        w->F_foods[0] = Fn; w->F_foods_next[0] = F0; w->F_food = Fn;
    }
    w->step_count++;
}

static void measure_true_speed(MorphPlatWorld *mw, int *out_n, float *out_rad, float *out_spd, float *out_fast_frac) {
    FrameTelemetry f0, f1;
    sim_analyze(mw->w, 0.12f, 12.0f, &f0, false);
    for (int t = 0; t < 30; t++) mpw_step(mw);
    sim_analyze(mw->w, 0.12f, 12.0f, &f1, false);
    double ssum = 0, rsum = 0; int scnt = 0, fast = 0;
    for (int a = 0; a < f1.count; a++) {
        rsum += sqrtf(f1.items[a].area / 3.14159f);
        float best = 1e9f;
        for (int b = 0; b < f0.count; b++) {
            float dx = fabsf(f1.items[a].cx - f0.items[b].cx); if (dx > 128) dx = 256 - dx;
            float dy = fabsf(f1.items[a].cy - f0.items[b].cy); if (dy > 128) dy = 256 - dy;
            float d = sqrtf(dx*dx + dy*dy);
            if (d < best) best = d;
        }
        if (best < 20.0f) {
            float v = best / 30.0f;
            ssum += v; scnt++;
            if (v >= 0.10f) fast++;
        }
    }
    *out_n = f1.count;
    *out_rad = f1.count > 0 ? (float)(rsum / f1.count) : 0.0f;
    *out_spd = scnt > 0 ? (float)(ssum / scnt) : 0.0f;
    *out_fast_frac = scnt > 0 ? (float)fast / (float)scnt : 0.0f;
}

// ---------- Part A: Solo + Crowd T1 Audit ----------
typedef struct {
    float u;
    int n_seed;
    float c_halo;
    unsigned int seed;
    int n0, n1;
    float mass0, mass1, rad, spd, fast_frac;
} T1Job;

static void *run_t1(void *arg) {
    T1Job *j = (T1Job *)arg;
    MorphPlatWorld *mw = mpw_create(256, false, 0, 0, 0, 0, 6.0f, j->c_halo, 15.0f, j->seed);
    for (int i = 0; i < 256*256; i++) mw->G[i] = j->u;
    if (j->n_seed == 1) {
        sim_seed_species_creature(mw->w, 0, 128.0f, 128.0f, 5.5f, 0.4f, 0.9f, &mw->rng);
    } else {
        for (int i = 0; i < j->n_seed; i++) {
            float cx = ((i%4)+0.5f)*64.0f + (rand01(&mw->rng)-0.5f)*16.0f;
            float cy = ((i/4)+0.5f)*64.0f + (rand01(&mw->rng)-0.5f)*16.0f;
            sim_seed_species_creature(mw->w, 0, cx, cy, 5.5f, rand01(&mw->rng)*6.28318f, 0.9f, &mw->rng);
        }
    }
    for (int t = 0; t < 200; t++) mpw_step(mw);
    FrameTelemetry f0; sim_analyze(mw->w, 0.12f, 12.0f, &f0, false);
    j->n0 = f0.count; j->mass0 = f0.total_mass;
    for (int t = 0; t < 2800; t++) mpw_step(mw);
    measure_true_speed(mw, &j->n1, &j->rad, &j->spd, &j->fast_frac);
    double mt = 0; for (int i = 0; i < 256*256; i++) mt += mw->w->A[0][i] + mw->w->A[1][i];
    j->mass1 = (float)mt;
    mpw_destroy(mw);
    return NULL;
}

// ---------- Part B: Common-Garden Competition (u=0.35 vs u=0.65, centered at u=0.50!) ----------
typedef struct {
    const char *label;
    float regen, uptake, gain, decay, cap, c_halo;
    unsigned int seed;
    int steps;
    float f_hi_0, f_hi_1, s_per_1e4;
    int n_end;
    float mass_end, food_end, spd_end;
} CGJob;

static void *run_cg(void *arg) {
    CGJob *j = (CGJob *)arg;
    MorphPlatWorld *mw = mpw_create(256, false, j->regen, j->uptake, j->gain, j->decay, j->cap, j->c_halo, 15.0f, j->seed);
    // Seed 16 bodies: exact 8 at u_low=0.35 and 8 at u_high=0.65 (interleaved checkerboard!)
    for (int i = 0; i < 16; i++) {
        int gx = i % 4, gy = i / 4;
        float cx = (gx + 0.5f)*64.0f + (rand01(&mw->rng)-0.5f)*12.0f;
        float cy = (gy + 0.5f)*64.0f + (rand01(&mw->rng)-0.5f)*12.0f;
        sim_seed_species_creature(mw->w, 0, cx, cy, 5.5f, rand01(&mw->rng)*6.28318f, 0.9f, &mw->rng);
        float uv = ((gx + gy) % 2 == 0) ? 0.35f : 0.65f;
        for (int dy = -22; dy <= 22; dy++) for (int dx = -22; dx <= 22; dx++) {
            if (dx*dx + dy*dy <= 484) {
                int tx = ((int)roundf(cx) + dx + 512) & 255;
                int ty = ((int)roundf(cy) + dy + 512) & 255;
                mw->G[ty*256 + tx] = uv;
            }
        }
    }
    for (int t = 0; t < 150; t++) mpw_step(mw);
    // Measure exact initial f_high
    double ml = 0, mh = 0;
    for (int i = 0; i < 256*256; i++) {
        float m = mw->w->A[0][i] + mw->w->A[1][i];
        if (mw->G[i] > 0.50f) mh += m; else ml += m;
    }
    j->f_hi_0 = (mh + ml > 1e-6) ? (float)(mh / (mh + ml)) : 0.5f;

    mw->w->p.enable_food = true;
    for (int t = 0; t < j->steps; t++) mpw_step(mw);

    ml = 0; mh = 0; double ftot = 0;
    for (int i = 0; i < 256*256; i++) {
        float m = mw->w->A[0][i] + mw->w->A[1][i];
        if (mw->G[i] > 0.50f) mh += m; else ml += m;
        ftot += mw->w->F_foods[0][i];
    }
    j->mass_end = (float)(mh + ml);
    j->food_end = (float)(ftot / (256.0*256.0));
    j->f_hi_1 = (mh + ml > 1e-6) ? (float)(mh / (mh + ml)) : 0.5f;
    float p0 = clampf(j->f_hi_0, 0.005f, 0.995f), p1 = clampf(j->f_hi_1, 0.005f, 0.995f);
    j->s_per_1e4 = (logf(p1/(1.0f-p1)) - logf(p0/(1.0f-p0))) / ((float)j->steps / 10000.0f);
    float dummy_r, dummy_ff;
    measure_true_speed(mw, &j->n_end, &dummy_r, &j->spd_end, &dummy_ff);
    mpw_destroy(mw);
    return NULL;
}

int main(void) {
    printf("=== EXP 11 PART A: EVOLVED DART T1 SOLO & CROWD VIABILITY (256^2, 3000 steps) ===\n");
    T1Job t1[9] = {
        {0.05f,  1,   0.0f, 301, 0,0,0,0,0,0,0},
        {0.10f,  1,   0.0f, 302, 0,0,0,0,0,0,0},
        {0.50f,  1,   0.0f, 303, 0,0,0,0,0,0,0},
        {0.05f, 16,   0.0f, 401, 0,0,0,0,0,0,0},
        {0.10f, 16,   0.0f, 402, 0,0,0,0,0,0,0},
        {0.10f, 16,   0.0f, 403, 0,0,0,0,0,0,0},
        {0.10f, 16, 120.0f, 402, 0,0,0,0,0,0,0},
        {0.50f, 16,   0.0f, 404, 0,0,0,0,0,0,0},
        {0.80f, 16,   0.0f, 405, 0,0,0,0,0,0,0}
    };
    pthread_t th[3];
    for (int b = 0; b < 3; b++) {
        for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, run_t1, &t1[b*3+i]);
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
    }
    printf("u    | Mode  | c_halo | Seed | N0->N1 | Mass0->Mass1 | Rad  | Spd   | Fast(>=0.10)\n");
    printf("-----+-------+--------+------+--------+--------------+------+-------+-------------\n");
    for (int i = 0; i < 9; i++) {
        printf("%.2f | %-5s | %6.0f | %4u | %2d->%-2d | %5.0f->%-5.0f | %4.1f | %.3f | %5.1f%%\n",
               t1[i].u, t1[i].n_seed==1?"SOLO":"CROWD", t1[i].c_halo, t1[i].seed,
               t1[i].n0, t1[i].n1, t1[i].mass0, t1[i].mass1, t1[i].rad, t1[i].spd, 100*t1[i].fast_frac);
    }

    printf("\n=== EXP 11 PART B: COMMON-GARDEN OPPOSITE-RESPONSE GATE (u=0.35 vs u=0.65, 8000 steps, 256^2) ===\n");
    CGJob cg[12] = {
        {"SPARSE_CTRL",  0.0026f, 0.18f, 0.082f, 0.025f, 6.0f,   0.0f, 501, 8000, 0,0,0,0,0,0,0},
        {"SPARSE_CTRL",  0.0026f, 0.18f, 0.082f, 0.025f, 6.0f,   0.0f, 502, 8000, 0,0,0,0,0,0,0},
        {"SPARSE_CTRL",  0.0026f, 0.18f, 0.082f, 0.025f, 6.0f,   0.0f, 503, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT",    0.0250f, 0.08f, 0.048f, 0.024f, 6.0f, 120.0f, 501, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT",    0.0250f, 0.08f, 0.048f, 0.024f, 6.0f, 120.0f, 502, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT",    0.0250f, 0.08f, 0.048f, 0.024f, 6.0f, 120.0f, 503, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT_HI", 0.0320f, 0.05f, 0.042f, 0.024f, 6.0f, 120.0f, 501, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT_HI", 0.0320f, 0.05f, 0.042f, 0.024f, 6.0f, 120.0f, 502, 8000, 0,0,0,0,0,0,0},
        {"RICH_PLAT_HI", 0.0320f, 0.05f, 0.042f, 0.024f, 6.0f, 120.0f, 503, 8000, 0,0,0,0,0,0,0},
        {"RICH_CAP22",   0.0200f, 0.08f, 0.055f, 0.024f, 2.2f, 120.0f, 501, 8000, 0,0,0,0,0,0,0},
        {"RICH_CAP22",   0.0200f, 0.08f, 0.055f, 0.024f, 2.2f, 120.0f, 502, 8000, 0,0,0,0,0,0,0},
        {"RICH_CAP22",   0.0200f, 0.08f, 0.055f, 0.024f, 2.2f, 120.0f, 503, 8000, 0,0,0,0,0,0,0}
    };
    for (int b = 0; b < 4; b++) {
        for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, run_cg, &cg[b*3+i]);
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
        double s_mean = 0, m_mean = 0, n_mean = 0;
        for (int i = 0; i < 3; i++) {
            CGJob *g = &cg[b*3+i];
            printf("  %-12s s=%u | f_hi: %.3f->%.3f | s/1e4 = %+6.2f | N=%3d M=%5.0f F=%.2f spd=%.3f\n",
                   g->label, g->seed, g->f_hi_0, g->f_hi_1, g->s_per_1e4, g->n_end, g->mass_end, g->food_end, g->spd_end);
            s_mean += g->s_per_1e4; m_mean += g->mass_end; n_mean += g->n_end;
        }
        printf("  ==> %-12s 3-seed mean: s/1e4 = %+6.2f | N = %.1f | Mass = %.0f\n\n",
               cg[b*3].label, s_mean/3.0, n_mean/3.0, m_mean/3.0);
        fflush(stdout);
    }
    return 0;
}
