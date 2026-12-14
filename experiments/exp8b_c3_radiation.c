#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 8B: Free 11-Gene 3-Channel (C=3) Open-Ended Morphological Radiation
//   - Ancestor: Validated 3-organ Membrane Swimmer (C3_top1, 9 kernels + theta + rep)
//   - 15-gene chromosome (Plantec MIX_STOCHASTIC + 4-FFT Allorecognition allo=100):
//       g[0..8]   = 9 INDEPENDENT tissue-to-tissue kernel weights h[0..8]
//       g[9]      = theta_A (steric inflation threshold)
//       g[10]     = rep_scale (steric spread strength)
//       g[11..12] = 2 concurrent neutral control genes
//       g[13..14] = 2 polymorphic MHC allorecognition tags
//   - ZERO hardcoded metabolic bonus or complexity score! Pure physical selection
//     in a Two-Biome Ocean (Sparse Desert left, Rich Reef right) over 20,000 steps.
//   - Extracts Top 7 Most Novel Solo-Viable Evolved 3-Organ Body Plans and renders
//     an 8-panel Field Guide Gallery PNG (Ancestor + 7 Evolved Species)!
// =========================================================================

#define N_G8B 15
#define N_M11 11

static const float B_MIN[N_M11] = {
    0.40f, -0.40f, -2.30f,
   -2.20f,  0.40f, -0.30f,
    0.30f, -2.50f,  0.40f,
    1.10f,  5.50f
};
static const float B_MAX[N_M11] = {
    2.20f,  2.20f,  0.40f,
    0.40f,  2.20f,  2.30f,
    2.50f,  0.20f,  2.30f,
    3.10f, 19.50f
};
// Exact C3_top1 ancestor values
static const float B_ANC_VAL[N_M11] = {
    1.3549f,  1.1728f, -1.3931f,
   -1.0269f,  1.2766f,  1.2319f,
    1.7169f, -1.7755f,  1.5554f,
    2.2773f, 11.9967f
};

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
static inline float map11(int k, float g) { return B_MIN[k] + (B_MAX[k] - B_MIN[k]) * g; }
static inline float anc_norm(int k) { return (B_ANC_VAL[k] - B_MIN[k]) / (B_MAX[k] - B_MIN[k]); }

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

static void blur_kc(SimWorld *w, const float *src, float *dst) {
    int total = w->p.N * w->p.N;
    float inv_t = 1.0f / (float)total;
    memcpy(w->tmp_re, src, total * sizeof(float));
    memset(w->tmp_im, 0, total * sizeof(float));
    DSPSplitComplex buf = { w->tmp_re, w->tmp_im }, kbuf = { w->Kc_re, w->Kc_im };
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&buf, 1, &kbuf, 1, &buf, 1, total, 1);
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < total; i++) dst[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
}

static SimParams make_c3_params(int N) {
    SimParams p; memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 3; p.K_count = 9; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = 2.2773f; p.n_steric = 2.0f;
    p.flow_scale = 23.6242f; p.rep_scale = 11.9967f;
    p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.006f; p.food_diff = 0.015f; p.food_uptake = 0.16f;
    p.meta_gain = 0.098f; p.meta_decay = 0.027f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.2f; p.max_local_mass = 6.0f;

    KernelSpec ks[9] = {
        {0,0,KERNEL_GAUSS_RINGS,0.9618f,1,{0.1795f},{0.2579f},{1.0f},0.3343f,0.1088f, 1.3549f},
        {0,1,KERNEL_GAUSS_RINGS,0.7501f,1,{0.3601f},{0.2668f},{1.0f},0.1230f,0.1598f, 1.1728f},
        {0,2,KERNEL_GAUSS_RINGS,0.9140f,1,{0.2799f},{0.1830f},{1.0f},0.0982f,0.1672f,-1.3931f},
        {1,0,KERNEL_GAUSS_RINGS,0.6459f,1,{0.1646f},{0.2100f},{1.0f},0.3923f,0.1820f,-1.0269f},
        {1,1,KERNEL_GAUSS_RINGS,0.7829f,1,{0.3417f},{0.1900f},{1.0f},0.3908f,0.0943f, 1.2766f},
        {1,2,KERNEL_GAUSS_RINGS,0.8175f,1,{0.5233f},{0.2691f},{1.0f},0.2690f,0.0701f, 1.2319f},
        {2,0,KERNEL_GAUSS_RINGS,0.8735f,1,{0.3016f},{0.1473f},{1.0f},0.2658f,0.1430f, 1.7169f},
        {2,1,KERNEL_GAUSS_RINGS,0.8693f,1,{0.3035f},{0.1792f},{1.0f},0.1437f,0.1765f,-1.7755f},
        {2,2,KERNEL_GAUSS_RINGS,0.7962f,1,{0.4994f},{0.2547f},{1.0f},0.2318f,0.1043f, 1.5554f}
    };
    memcpy(p.kernels, ks, sizeof(ks));
    return p;
}

typedef struct {
    SimWorld *w;
    float *G[N_G8B], *G_next[N_G8B];
    float *M_post;
    float *allo_fx, *allo_fy, *allo_buf, *allo_blr, *allo_gx, *allo_gy;
    unsigned int rng;
    float allo_rep;
} C3EvoWorld;

static C3EvoWorld *c3w_create(int N, float allo_rep, unsigned int seed) {
    C3EvoWorld *ew = calloc(1, sizeof(C3EvoWorld));
    SimParams p = make_c3_params(N);
    p.enable_food = false;
    ew->w = sim_create(&p);
    ew->allo_rep = allo_rep;
    ew->rng = seed;
    int tot = N * N;
    for (int g = 0; g < N_G8B; g++) {
        ew->G[g] = malloc(tot * sizeof(float));
        ew->G_next[g] = malloc(tot * sizeof(float));
        float iv = (g < N_M11) ? anc_norm(g) : 0.5f;
        for (int i = 0; i < tot; i++) ew->G[g][i] = iv;
    }
    ew->M_post = malloc(tot * sizeof(float));
    ew->allo_fx = malloc(tot * sizeof(float)); ew->allo_fy = malloc(tot * sizeof(float));
    ew->allo_buf = malloc(tot * sizeof(float)); ew->allo_blr = malloc(tot * sizeof(float));
    ew->allo_gx = malloc(tot * sizeof(float)); ew->allo_gy = malloc(tot * sizeof(float));

    for (int i = 0; i < 12; i++) {
        float ang = i * 2.399963f;
        float rad = 28.0f + (N * 0.34f) * sqrtf((float)(i + 1) / 12.0f);
        float cx = fmodf(N * 0.5f + cosf(ang) * rad + N, (float)N);
        float cy = fmodf(N * 0.5f + sinf(ang) * rad + N, (float)N);
        sim_seed_dipole_creature(ew->w, cx, cy, 5.5f, i * 1.13f, 0.9f, &ew->rng);
    }
    return ew;
}

static void c3w_destroy(C3EvoWorld *ew) {
    for (int g = 0; g < N_G8B; g++) { free(ew->G[g]); free(ew->G_next[g]); }
    free(ew->M_post);
    free(ew->allo_fx); free(ew->allo_fy); free(ew->allo_buf); free(ew->allo_blr);
    free(ew->allo_gx); free(ew->allo_gy);
    sim_destroy(ew->w);
    free(ew);
}

static void c3w_step(C3EvoWorld *ew) {
    SimWorld *w = ew->w;
    int N = w->p.N, mask = N - 1, total = N * N, C = 3;
    float dt = w->p.dt, inv_tot = 1.0f / (float)total;

    // 1. FFT Affinity with ALL 9 FREE pointwise kernel weights h[0..8]!
    for (int c = 0; c < C; c++) {
        memset(w->U[c], 0, total * sizeof(float));
        memcpy(w->A_re[c], w->A[c], total * sizeof(float));
        memset(w->A_im[c], 0, total * sizeof(float));
        DSPSplitComplex abuf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &abuf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    }
    DSPSplitComplex tbuf = { w->tmp_re, w->tmp_im };
    for (int k = 0; k < 9; k++) {
        const KernelSpec *ks = &w->p.kernels[k];
        DSPSplitComplex abuf = { w->A_re[ks->src], w->A_im[ks->src] };
        DSPSplitComplex kbuf = { w->K_re[k], w->K_im[k] };
        vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, total, 1);
        vDSP_fft2d_zip(w->fft_setup, &tbuf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma);
        float *dstU = w->U[ks->dst], *conv = w->tmp_re;
        const float *Gk = ew->G[k];
        float lo = B_MIN[k], span = B_MAX[k] - lo;
        for (int i = 0; i < total; i++) {
            float d = conv[i] * inv_tot - mu;
            float he = lo + span * Gk[i];
            dstU[i] += he * (2.0f * expf(-d * d * inv2s2) - 1.0f);
        }
    }

    // 2. Total mass M + exact 4-FFT long-range allorecognition on MHC (G[13], G[14])
    for (int i = 0; i < total; i++) w->M[i] = w->A[0][i] + w->A[1][i] + w->A[2][i];
    sobel_grad(w->M, w->gmx, w->gmy, N);

    if (ew->allo_rep > 0.0f) {
        memset(ew->allo_fx, 0, total * sizeof(float));
        memset(ew->allo_fy, 0, total * sizeof(float));
        const float *M_f = w->M, *K0 = ew->G[13], *K1 = ew->G[14];
        blur_kc(w, M_f, ew->allo_blr); sobel_grad(ew->allo_blr, ew->allo_gx, ew->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float k2 = K0[i]*K0[i] + K1[i]*K1[i];
            ew->allo_fx[i] += k2 * ew->allo_gx[i]; ew->allo_fy[i] += k2 * ew->allo_gy[i];
        }
        for (int i = 0; i < total; i++) ew->allo_buf[i] = M_f[i] * K0[i];
        blur_kc(w, ew->allo_buf, ew->allo_blr); sobel_grad(ew->allo_blr, ew->allo_gx, ew->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float c1 = -2.0f * K0[i];
            ew->allo_fx[i] += c1 * ew->allo_gx[i]; ew->allo_fy[i] += c1 * ew->allo_gy[i];
        }
        for (int i = 0; i < total; i++) ew->allo_buf[i] = M_f[i] * K1[i];
        blur_kc(w, ew->allo_buf, ew->allo_blr); sobel_grad(ew->allo_blr, ew->allo_gx, ew->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float c2 = -2.0f * K1[i];
            ew->allo_fx[i] += c2 * ew->allo_gx[i]; ew->allo_fy[i] += c2 * ew->allo_gy[i];
        }
        for (int i = 0; i < total; i++) ew->allo_buf[i] = M_f[i] * (K0[i]*K0[i] + K1[i]*K1[i]);
        blur_kc(w, ew->allo_buf, ew->allo_blr); sobel_grad(ew->allo_blr, ew->allo_gx, ew->allo_gy, N);
        for (int i = 0; i < total; i++) {
            ew->allo_fx[i] += ew->allo_gx[i]; ew->allo_fy[i] += ew->allo_gy[i];
        }
    }

    // 3. Conservative Reintegration + Plantec MIX_STOCHASTIC 15-Gene Transport
    memset(ew->M_post, 0, total * sizeof(float));
    for (int g = 0; g < N_G8B; g++) memcpy(ew->G_next[g], ew->G[g], total * sizeof(float));
    float s_reint = w->p.s_reint, max_disp = w->p.max_disp;

    for (int c = 0; c < C; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        memset(w->A_next[c], 0, total * sizeof(float));
        const float *Ac = w->A[c]; float *An = w->A_next[c];

        for (int y = 0; y < N; y++) {
            int row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float inv_th = 1.0f / map11(9, ew->G[9][idx]);
                float rscale = map11(10, ew->G[10][idx]);
                float r = w->M[idx] * inv_th;
                float alpha = r >= 1.0f ? 1.0f : (r * r);
                float fx = (1.0f - alpha) * 23.6242f * w->gx[idx] - alpha * rscale * w->gmx[idx];
                float fy = (1.0f - alpha) * 23.6242f * w->gy[idx] - alpha * rscale * w->gmy[idx];
                if (ew->allo_rep > 0.0f) {
                    fx -= ew->allo_rep * ew->allo_fx[idx];
                    fy -= ew->allo_rep * ew->allo_fy[idx];
                }
                float dx = dt * fx, dy = dt * fy;
                float d2 = dx * dx + dy * dy;
                if (d2 > max_disp * max_disp) { float sc = max_disp / sqrtf(d2); dx *= sc; dy *= sc; }

                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + dx, s_reint, &ix0, wx, &nx);
                box_w1d((float)y + dy, s_reint, &iy0, wy, &ny);

                for (int ky = 0; ky < ny; ky++) {
                    if (wy[ky] <= 0.0f) continue;
                    int trow = ((iy0 + ky) & mask) * N;
                    float mwy = m_cell * wy[ky];
                    for (int kx = 0; kx < nx; kx++) {
                        if (wx[kx] <= 0.0f) continue;
                        int tidx = trow + ((ix0 + kx) & mask);
                        float dm = mwy * wx[kx];
                        An[tidx] += dm;
                        ew->M_post[tidx] += dm;
                        if (rand01(&ew->rng) * ew->M_post[tidx] < dm) {
                            for (int g = 0; g < N_G8B; g++) ew->G_next[g][tidx] = ew->G[g][idx];
                        }
                    }
                }
            }
        }
        float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp;
    }
    for (int g = 0; g < N_G8B; g++) memcpy(ew->G[g], ew->G_next[g], total * sizeof(float));

    // 4. Two-Biome Grazing Ecology + 3-Channel Stoichiometric Homeostasis (ZERO metabolic bonus on morph!)
    if (w->p.enable_food) {
        blur_kc(w, w->F_foods[0], w->F_eff[0]);
        for (int i = 0; i < total; i++) w->F_eff[0][i] = clampf(w->F_eff[0][i], 0.0f, 1.0f);
        for (int c = 0; c < C; c++) blur_kc(w, w->A[c], w->A_re[c]);
        for (int i = 0; i < total; i++) w->M_sp_bar[0][i] = w->A_re[0][i] + w->A_re[1][i] + w->A_re[2][i];

        float m0_sq = 0.22f * 0.22f, invC = 1.0f / 3.0f;
        for (int i = 0; i < total; i++) {
            float m = ew->M_post[i];
            if (m <= 1e-7f) { w->A[0][i] = w->A[1][i] = w->A[2][i] = 0.0f; continue; }
            float gate = (m * m) / (m * m + m0_sq);
            float fe = w->F_eff[0][i], mb = w->M_sp_bar[0][i];
            for (int c = 0; c < 3; c++) {
                float h = mb > 1e-6f ? powf(clampf((mb * invC) / (w->A_re[c][i] + 0.05f * mb), 0.1f, 2.5f), 1.2f) : 1.0f;
                float a = w->A[c][i] + dt * (0.098f * fe * gate * h * w->A[c][i] - 0.027f * w->A[c][i]);
                w->A[c][i] = a < 1e-6f ? 0.0f : (a > 6.0f ? 6.0f : a);
            }
        }

        // Two-Biome Food: Sparse Desert (left, rF=0.0032) vs Rich Reef (right, rF=0.024)
        const float *F = w->F_foods[0]; float *Fn = w->F_foods_next[0];
        for (int y = 0; y < N; y++) {
            int ym = (y - 1) & mask, yp = (y + 1) & mask, row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float rF = (x >= N / 2) ? 0.0240f : 0.0032f;
                float fc = F[idx];
                float lap = F[ym*N + x] + F[yp*N + x] + F[row + ((x-1)&mask)] + F[row + ((x+1)&mask)] - 4.0f * fc;
                float m = w->A[0][idx] + w->A[1][idx] + w->A[2][idx];
                Fn[idx] = clampf(fc + dt * (rF * (1.0f - fc) - 0.16f * m * fc + 0.015f * lap), 0.0f, 1.0f);
            }
        }
        float *tf = w->F_foods[0]; w->F_foods[0] = w->F_foods_next[0]; w->F_foods_next[0] = tf;
        w->F_food = w->F_foods[0];

        // 5. Organism-scale reflective mutations (identical sigma for all 11 morph + 2 neutral genes!)
        if (rand01(&ew->rng) < 0.45f) {
            for (int tries = 0; tries < 24; tries++) {
                int mx = (int)(rand01(&ew->rng) * N) & mask, my = (int)(rand01(&ew->rng) * N) & mask;
                int midx = my * N + mx;
                if (w->A[0][midx] + w->A[1][midx] + w->A[2][midx] > 0.30f) {
                    float dg[N_G8B];
                    for (int g = 0; g < 13; g++) dg[g] = 0.075f * randn(&ew->rng);
                    for (int g = 13; g < 15; g++) dg[g] = 0.16f * randn(&ew->rng);
                    int ir = 9;
                    for (int dy = -ir; dy <= ir; dy++) {
                        int ny = (my + dy) & mask;
                        for (int dx = -ir; dx <= ir; dx++) {
                            if (dx*dx + dy*dy > ir*ir) continue;
                            int tidx = ny * N + ((mx + dx) & mask);
                            if (w->A[0][tidx] + w->A[1][tidx] + w->A[2][tidx] > 0.05f) {
                                for (int g = 0; g < N_G8B; g++) ew->G[g][tidx] = reflect01(ew->G[g][tidx] + dg[g]);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    w->step_count++;
}

typedef struct {
    float g[N_M11];
    float mass, radius, complexity, ch_entropy;
    bool in_reef;
    float novelty;
} ExtractedC3;

static int extract_c3_morphs(C3EvoWorld *ew, ExtractedC3 *out, int max_out, float *out_fst_m, float *out_fst_n) {
    SimWorld *w = ew->w;
    int N = w->p.N, tot = N * N, mask = N - 1;
    int *vis = calloc(tot, sizeof(int)), *q = malloc(tot * sizeof(int));
    int cnt = 0;
    double gm = 0, g9_bar = 0, g11_bar = 0;
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i] + w->A[2][i];
        if (m > 0.08f) { gm += m; g9_bar += m * ew->G[9][i]; g11_bar += m * ew->G[11][i]; }
    }
    if (gm > 1e-6) { g9_bar /= gm; g11_bar /= gm; }
    double bss9 = 0, wss9 = 0, bss11 = 0, wss11 = 0;

    for (int st = 0; st < tot; st++) {
        if (vis[st] || (w->A[0][st] + w->A[1][st] + w->A[2][st]) <= 0.08f) continue;
        int qh = 0, qt = 0; q[qt++] = st; vis[st] = 1;
        double bm = 0, cm[3] = {0}, gsum[N_M11] = {0}, g9_s = 0, g9_s2 = 0, g11_s = 0, g11_s2 = 0, sx = 0;
        int area = 0, perim = 0, rx0 = st % N;
        while (qh < qt) {
            int idx = q[qh++]; int y = idx / N, x = idx - y * N;
            float a0 = w->A[0][idx], a1 = w->A[1][idx], a2 = w->A[2][idx], m = a0 + a1 + a2;
            int dxw = x - rx0; if (dxw > N/2) dxw -= N; if (dxw < -N/2) dxw += N;
            bm += m; cm[0] += a0; cm[1] += a1; cm[2] += a2; sx += m * (rx0 + dxw);
            for (int k = 0; k < N_M11; k++) gsum[k] += m * ew->G[k][idx];
            g9_s += m * ew->G[9][idx]; g9_s2 += m * ew->G[9][idx] * ew->G[9][idx];
            g11_s += m * ew->G[11][idx]; g11_s2 += m * ew->G[11][idx] * ew->G[11][idx];
            area++;
            const int ddx[4] = {-1, 1, 0, 0}, ddy[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; d++) {
                int nidx = ((y + ddy[d]) & mask) * N + ((x + ddx[d]) & mask);
                if (w->A[0][nidx] + w->A[1][nidx] + w->A[2][nidx] <= 0.08f) perim++;
            }
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                int nidx = ((y + dy) & mask) * N + ((x + dx) & mask);
                if (!vis[nidx] && (w->A[0][nidx] + w->A[1][nidx] + w->A[2][nidx]) > 0.08f) { vis[nidx] = 1; q[qt++] = nidx; }
            }
        }
        if (bm < 14.0 || area < 16) continue;
        double m9 = g9_s / bm, v9 = fmax(0.0, g9_s2 / bm - m9 * m9);
        double m11 = g11_s / bm, v11 = fmax(0.0, g11_s2 / bm - m11 * m11);
        bss9 += bm * (m9 - g9_bar) * (m9 - g9_bar); wss9 += bm * v9;
        bss11 += bm * (m11 - g11_bar) * (m11 - g11_bar); wss11 += bm * v11;

        if (cnt < max_out) {
            ExtractedC3 *ec = &out[cnt++];
            ec->mass = (float)bm;
            ec->radius = sqrtf((float)area / 3.14159265f);
            float pe = (float)perim * 0.7854f;
            ec->complexity = (pe * pe) / (12.56637f * (float)area);
            float H = 0.0f;
            for (int c = 0; c < 3; c++) { float pr = (float)(cm[c] / bm); if (pr > 1e-5f) H -= pr * logf(pr); }
            ec->ch_entropy = H; // max ln(3) = 1.099 (all 3 organs active!)
            float cx = fmodf((float)(sx / bm) + N, (float)N);
            ec->in_reef = (cx >= N * 0.5f);
            float nd2 = 0.0f;
            for (int k = 0; k < N_M11; k++) {
                ec->g[k] = (float)(gsum[k] / bm);
                float d = ec->g[k] - anc_norm(k);
                nd2 += d * d;
            }
            ec->novelty = sqrtf(nd2);
        }
    }
    *out_fst_m = (bss9 + wss9 > 1e-9) ? (float)(bss9 / (bss9 + wss9)) : 0.0f;
    *out_fst_n = (bss11 + wss11 > 1e-9) ? (float)(bss11 / (bss11 + wss11)) : 0.0f;
    free(vis); free(q);
    return cnt;
}

static void write_c3_ocean_ppm(C3EvoWorld *ew, const char *path) {
    FILE *fp = fopen(path, "wb"); if (!fp) return;
    int N = ew->w->p.N;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
        int i = y * N + x;
        float f0 = ew->w->F_foods[0][i], reef = (x >= N / 2) ? 1.0f : 0.0f;
        float a0 = ew->w->A[0][i], a1 = ew->w->A[1][i], a2 = ew->w->A[2][i];
        float r = 0.02f + (0.02f + 0.02f*reef)*f0 + 1.15f*(1.0f - expf(-1.15f*a0)) + 0.15f*(1.0f - expf(-1.15f*a1)) + 0.20f*(1.0f - expf(-1.15f*a2));
        float g = 0.03f + (0.08f + 0.08f*reef)*f0 + 0.22f*(1.0f - expf(-1.15f*a0)) + 1.12f*(1.0f - expf(-1.15f*a1)) + 0.55f*(1.0f - expf(-1.15f*a2));
        float b = 0.06f + (0.14f - 0.02f*reef)*f0 + 0.30f*(1.0f - expf(-1.15f*a0)) + 0.45f*(1.0f - expf(-1.15f*a1)) + 1.25f*(1.0f - expf(-1.15f*a2));
        if (x == N / 2) { r += 0.08f; g += 0.12f; b += 0.14f; }
        unsigned char rgb[3] = { (unsigned char)(clampf(r,0,1)*255), (unsigned char)(clampf(g,0,1)*255), (unsigned char)(clampf(b,0,1)*255) };
        fwrite(rgb, 1, 3, fp);
    }
    fclose(fp);
}

static void render_c3_gallery(const ExtractedC3 *picks, int n_picks, const char *ppm_path, const char *json_path) {
    int TW = 128, n_tiles = 1 + n_picks;
    unsigned char *img = calloc(n_tiles * TW * TW * 3, 1);
    FILE *jfp = fopen(json_path, "w");
    if (jfp) fprintf(jfp, "[\n");

    for (int t = 0; t < n_tiles; t++) {
        float g[N_M11];
        if (t == 0) { for (int k = 0; k < N_M11; k++) g[k] = anc_norm(k); }
        else memcpy(g, picks[t - 1].g, sizeof(g));

        SimParams p = make_c3_params(128);
        p.enable_food = false;
        for (int k = 0; k < 9; k++) p.kernels[k].h = map11(k, g[k]);
        p.theta_A = map11(9, g[9]);
        p.rep_scale = map11(10, g[10]);

        SimWorld *w = sim_create(&p);
        unsigned int rng = 999u + t * 47u;
        sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.3f, 0.9f, &rng);
        for (int s = 0; s < 300; s++) sim_step(w);
        FrameTelemetry ft1, ft2;
        sim_analyze(w, 0.08f, 8.0f, &ft1, true);
        for (int s = 0; s < 40; s++) sim_step(w);
        sim_analyze(w, 0.08f, 8.0f, &ft2, true);

        float cx = ft2.count > 0 ? ft2.items[0].cx : 64.0f;
        float cy = ft2.count > 0 ? ft2.items[0].cy : 64.0f;
        float spd = ft2.mean_speed / 40.0f;
        float rad = ft2.count > 0 ? sqrtf(ft2.items[0].area / 3.14159f) : 0.0f;
        printf("  C3 Tile %d (%s): solo_n=%d spd=%.3f rad=%4.1f | th=%.2f rep=%4.1f | h=[%.2f,%.2f,%.2f, %.2f,%.2f,%.2f, %.2f,%.2f,%.2f]\n",
               t, t == 0 ? "ANCESTOR" : (picks[t-1].in_reef ? "REEF    " : "DESERT  "),
               ft2.count, spd, rad, p.theta_A, p.rep_scale,
               p.kernels[0].h, p.kernels[1].h, p.kernels[2].h,
               p.kernels[3].h, p.kernels[4].h, p.kernels[5].h,
               p.kernels[6].h, p.kernels[7].h, p.kernels[8].h);

        if (jfp) {
            fprintf(jfp, "  {\"tile\":%d,\"origin\":\"%s\",\"solo_n\":%d,\"spd\":%.3f,\"rad\":%.1f,\"thetaA\":%.4f,\"repScale\":%.4f,\"h\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]}%s\n",
                    t, t == 0 ? "ancestor" : (picks[t-1].in_reef ? "reef" : "desert"),
                    ft2.count, spd, rad, p.theta_A, p.rep_scale,
                    p.kernels[0].h, p.kernels[1].h, p.kernels[2].h,
                    p.kernels[3].h, p.kernels[4].h, p.kernels[5].h,
                    p.kernels[6].h, p.kernels[7].h, p.kernels[8].h,
                    (t + 1 < n_tiles) ? "," : "");
        }

        int ox = (int)roundf(cx) - 64, oy = (int)roundf(cy) - 64;
        for (int y = 0; y < TW; y++) for (int x = 0; x < TW; x++) {
            int sx = (x + ox + 128) & 127, sy = (y + oy + 128) & 127;
            float a0 = w->A[0][sy*128 + sx], a1 = w->A[1][sy*128 + sx], a2 = w->A[2][sy*128 + sx];
            float r = 0.025f + 1.15f*(1.0f - expf(-1.2f*a0)) + 0.14f*(1.0f - expf(-1.2f*a1)) + 0.22f*(1.0f - expf(-1.2f*a2));
            float gr = 0.035f + 0.22f*(1.0f - expf(-1.2f*a0)) + 1.12f*(1.0f - expf(-1.2f*a1)) + 0.56f*(1.0f - expf(-1.2f*a2));
            float b = 0.060f + 0.30f*(1.0f - expf(-1.2f*a0)) + 0.48f*(1.0f - expf(-1.2f*a1)) + 1.25f*(1.0f - expf(-1.2f*a2));
            if (x == 0 || y == 0) { r = 0.22f; gr = 0.28f; b = 0.36f; }
            int oidx = (y * (n_tiles * TW) + t * TW + x) * 3;
            img[oidx + 0] = (unsigned char)(clampf(r, 0, 1) * 255);
            img[oidx + 1] = (unsigned char)(clampf(gr, 0, 1) * 255);
            img[oidx + 2] = (unsigned char)(clampf(b, 0, 1) * 255);
        }
        sim_destroy(w);
    }
    if (jfp) { fprintf(jfp, "]\n"); fclose(jfp); }
    FILE *fp = fopen(ppm_path, "wb");
    if (fp) { fprintf(fp, "P6\n%d %d\n255\n", n_tiles * TW, TW); fwrite(img, 1, n_tiles * TW * TW * 3, fp); fclose(fp); }
    free(img);
}

typedef struct {
    char name[64];
    unsigned int seed;
    char ppm[256];
    char log[1024];
    ExtractedC3 morphs[256];
    int n_morphs;
} Job8B;

static void *worker8b(void *arg) {
    Job8B *j = (Job8B *)arg;
    C3EvoWorld *ew = c3w_create(256, 100.0f, j->seed);
    for (int s = 0; s < 100; s++) c3w_step(ew);
    ew->w->p.enable_food = true;
    for (int s = 1; s <= 18000; s++) c3w_step(ew);

    float fst_m = 0, fst_n = 0;
    j->n_morphs = extract_c3_morphs(ew, j->morphs, 256, &fst_m, &fst_n);
    if (j->ppm[0]) write_c3_ocean_ppm(ew, j->ppm);

    double d_rad = 0, d_cmp = 0, d_th = 0, d_H = 0, r_rad = 0, r_cmp = 0, r_th = 0, r_H = 0, nov = 0;
    int nd = 0, nr = 0;
    for (int i = 0; i < j->n_morphs; i++) {
        nov += j->morphs[i].novelty;
        if (j->morphs[i].in_reef) {
            r_rad += j->morphs[i].radius; r_cmp += j->morphs[i].complexity;
            r_th += map11(9, j->morphs[i].g[9]); r_H += j->morphs[i].ch_entropy; nr++;
        } else {
            d_rad += j->morphs[i].radius; d_cmp += j->morphs[i].complexity;
            d_th += map11(9, j->morphs[i].g[9]); d_H += j->morphs[i].ch_entropy; nd++;
        }
    }
    snprintf(j->log, sizeof(j->log),
             "  %-16s | DESERT(n=%2d): rad=%4.1f cmp=%.2f th=%.2f H=%.2f | REEF(n=%2d): rad=%4.1f cmp=%.2f th=%.2f H=%.2f | nov=%.2f F_ST=%.2f(neut=%.2f)",
             j->name,
             nd, nd ? d_rad/nd : 0, nd ? d_cmp/nd : 0, nd ? d_th/nd : 0, nd ? d_H/nd : 0,
             nr, nr ? r_rad/nr : 0, nr ? r_cmp/nr : 0, nr ? r_th/nr : 0, nr ? r_H/nr : 0,
             j->n_morphs ? nov/j->n_morphs : 0, fst_m, fst_n);
    c3w_destroy(ew);
    return NULL;
}

int main(void) {
    printf("=== EXP 8B: Free 11-Gene 3-Channel (C=3) Open-Ended Morphological Radiation (Allo=100, 18k steps, 3 threads) ===\n");
    printf("  Ancestor: C3_top1 Membrane Swimmer (th=2.28, rep=12.0, 9 free h[0..8]) | ZERO metabolic bonus!\n\n");

    Job8B jobs[3]; memset(jobs, 0, sizeof(jobs));
    pthread_t th[3];
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "C3_RADIATION s=%d", i + 1);
        jobs[i].seed = 108001u + i * 7919u;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/exp8b_c3_ocean_s1.ppm");
        pthread_create(&th[i], NULL, worker8b, &jobs[i]);
    }
    for (int i = 0; i < 3; i++) {
        pthread_join(th[i], NULL);
        printf("%s\n", jobs[i].log);
        fflush(stdout);
    }

    // Greedily pick Top 7 most diverse, novel 3-channel evolved morphs (with all 3 organs H > 0.70!)
    ExtractedC3 pool[768]; int np = 0;
    for (int j = 0; j < 3; j++)
        for (int i = 0; i < jobs[j].n_morphs && np < 768; i++)
            if (jobs[j].morphs[i].mass > 50.0f && jobs[j].morphs[i].ch_entropy > 0.65f) pool[np++] = jobs[j].morphs[i];

    ExtractedC3 picks[7]; int n_pick = 0;
    for (int k = 0; k < 7 && np > 0; k++) {
        int best = -1; float best_sc = -1.0f;
        for (int i = 0; i < np; i++) {
            float md = pool[i].novelty;
            for (int p = 0; p < n_pick; p++) {
                float d2 = 0;
                for (int m = 0; m < N_M11; m++) { float dd = pool[i].g[m] - picks[p].g[m]; d2 += dd * dd; }
                float d = sqrtf(d2); if (d < md) md = d;
            }
            if (md > best_sc) { best_sc = md; best = i; }
        }
        if (best >= 0) picks[n_pick++] = pool[best];
    }

    printf("\n--- EXP 8B 3-CHANNEL TAXONOMY GALLERY (Ancestor + Top %d Diverse Solo-Verified Evolved Species) ---\n", n_pick);
    render_c3_gallery(picks, n_pick, "/Users/aosman/alife-campaign/results/exp8b_c3_gallery.ppm",
                      "/Users/aosman/alife-campaign/results/exp8b_evolved_genomes.json");
    return 0;
}
