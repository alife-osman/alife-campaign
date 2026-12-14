#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 8A: Free 6-Gene Physical Morphology Radiation in a Two-Biome Ocean
//         (Sparse Desert vs. Rich Reef) x (No Predators vs. Conservative Mantas)
//   - Prey (ch 0-1) carries 10 advected genes (Plantec MIX_STOCHASTIC):
//       g[0..5] = 6 INDEPENDENT physical body-plan genes (ZERO metabolic bonus!):
//                 h00, h01, h10, h11, theta_A, rep_scale
//       g[6..7] = 2 concurrent neutral control genes
//       g[8..9] = 2 MHC allorecognition surface tags (exact 4-FFT non-self bounce)
//   - Extracts evolved genomes, runs SOLO viability tests, and renders a
//     side-by-side Taxonomy Gallery PNG (Ancestor vs. Evolved Morphologies)!
// =========================================================================

#define N_G8A 10
#define N_MORPH 6

static const float G_MIN[N_MORPH] = { 0.25f, 0.60f, 0.45f, 0.55f, 1.05f,  5.5f };
static const float G_MAX[N_MORPH] = { 1.35f, 1.70f, 1.55f, 1.65f, 2.55f, 17.5f };
// Clonal Medusa ancestor encoded in [0,1]^6:
//   h00=0.6122, h01=1.2694, h10=0.9802, h11=1.0802, theta=1.8352, rep=9.9429
static const float G_ANC[N_MORPH] = { 0.3293f, 0.6085f, 0.4820f, 0.4820f, 0.5235f, 0.3702f };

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
static inline float map_gene(int k, float g) { return G_MIN[k] + (G_MAX[k] - G_MIN[k]) * g; }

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

typedef struct {
    SimWorld *w;
    float *G[N_G8A], *G_next[N_G8A];
    float *M_post;
    float *allo_fx, *allo_fy, *allo_buf, *allo_blr, *allo_gx, *allo_gy;
    unsigned int rng;
    bool has_pred;
    float allo_rep;
} MorphWorld8A;

static SimParams make_8a_params(int N, bool has_pred) {
    SimParams p; memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = has_pred ? 4 : 2; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.006f; p.food_diff = 0.015f; p.food_uptake = 0.14f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = has_pred ? 2 : 1;

    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = med[i];
    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f,0},{0,0}, 0.084f, 0.025f, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};

    if (has_pred) {
        KernelSpec man[4] = {
            {2, 2, KERNEL_GAUSS_RINGS, 0.6582f, 1, {0.3293f}, {0.1791f}, {1.0f}, 0.3430f, 0.0787f, 1.2369f},
            {2, 3, KERNEL_GAUSS_RINGS, 0.9477f, 1, {0.2888f}, {0.2015f}, {1.0f}, 0.1242f, 0.1323f, 1.0688f},
            {3, 2, KERNEL_GAUSS_RINGS, 0.9311f, 1, {0.5322f}, {0.1286f}, {1.0f}, 0.2508f, 0.0763f, 1.4069f},
            {3, 3, KERNEL_GAUSS_RINGS, 0.7409f, 1, {0.3060f}, {0.2707f}, {1.0f}, 0.4100f, 0.1135f, 1.1719f}
        };
        for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = man[i];
        p.kernels[p.K_count++] = (KernelSpec){0, 2, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.55f}, {0.30f}, {1.0f}, 0.16f, 0.15f, 0.42f};
        p.kernels[p.K_count++] = (KernelSpec){0, 3, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.55f}, {0.30f}, {1.0f}, 0.16f, 0.15f, 0.42f};
        p.kernels[p.K_count++] = (KernelSpec){2, 0, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.55f}, {0.30f}, {1.0f}, 0.15f, 0.15f, -0.36f};
        p.kernels[p.K_count++] = (KernelSpec){2, 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.55f}, {0.30f}, {1.0f}, 0.15f, 0.15f, -0.36f};
        p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0,0},{0,0}, 0.0f, 0.0045f, 1.5f, 0.22f, 0,0,0,0, true, 0.22f, 0.70f, 2.0f};
    }
    return p;
}

static MorphWorld8A *mw8a_create(int N, bool has_pred, float allo_rep, unsigned int seed) {
    MorphWorld8A *mw = calloc(1, sizeof(MorphWorld8A));
    SimParams p = make_8a_params(N, has_pred);
    p.enable_food = false;
    mw->w = sim_create(&p);
    mw->has_pred = has_pred;
    mw->allo_rep = allo_rep;
    mw->rng = seed;
    int tot = N * N;
    for (int g = 0; g < N_G8A; g++) {
        mw->G[g] = malloc(tot * sizeof(float));
        mw->G_next[g] = malloc(tot * sizeof(float));
        float initv = (g < N_MORPH) ? G_ANC[g] : 0.5f;
        for (int i = 0; i < tot; i++) mw->G[g][i] = initv;
    }
    mw->M_post = malloc(tot * sizeof(float));
    mw->allo_fx = malloc(tot * sizeof(float)); mw->allo_fy = malloc(tot * sizeof(float));
    mw->allo_buf = malloc(tot * sizeof(float)); mw->allo_blr = malloc(tot * sizeof(float));
    mw->allo_gx = malloc(tot * sizeof(float)); mw->allo_gy = malloc(tot * sizeof(float));

    // Seed 14 clonal Medusa prey (+ 5 Mantas if has_pred)
    int n_tot = has_pred ? 19 : 14;
    for (int i = 0; i < n_tot; i++) {
        int sp = (i < 14) ? 0 : 1;
        float ang = i * 2.399963f;
        float rad = 30.0f + (N * 0.34f) * sqrtf((float)(i + 1) / (float)n_tot);
        float cx = fmodf(N * 0.5f + cosf(ang) * rad + N, (float)N);
        float cy = fmodf(N * 0.5f + sinf(ang) * rad + N, (float)N);
        sim_seed_species_creature(mw->w, sp, cx, cy, 5.5f, i * 1.13f, 0.9f, &mw->rng);
    }
    return mw;
}

static void mw8a_destroy(MorphWorld8A *mw) {
    for (int g = 0; g < N_G8A; g++) { free(mw->G[g]); free(mw->G_next[g]); }
    free(mw->M_post);
    free(mw->allo_fx); free(mw->allo_fy); free(mw->allo_buf); free(mw->allo_blr);
    free(mw->allo_gx); free(mw->allo_gy);
    sim_destroy(mw->w);
    free(mw);
}

static void mw8a_step(MorphWorld8A *mw) {
    SimWorld *w = mw->w;
    int N = w->p.N, mask = N - 1, total = N * N, C = w->p.C;
    float dt = w->p.dt, inv_tot = 1.0f / (float)total;

    // 1. FFT Affinity with 4 FREE pointwise evolvable kernel weights h00..h11 for prey (k=0..3)!
    for (int c = 0; c < C; c++) {
        memset(w->U[c], 0, total * sizeof(float));
        memcpy(w->A_re[c], w->A[c], total * sizeof(float));
        memset(w->A_im[c], 0, total * sizeof(float));
        DSPSplitComplex abuf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &abuf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    }
    DSPSplitComplex tbuf = { w->tmp_re, w->tmp_im };
    for (int k = 0; k < w->p.K_count; k++) {
        const KernelSpec *ks = &w->p.kernels[k];
        DSPSplitComplex abuf = { w->A_re[ks->src], w->A_im[ks->src] };
        DSPSplitComplex kbuf = { w->K_re[k], w->K_im[k] };
        vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, total, 1);
        vDSP_fft2d_zip(w->fft_setup, &tbuf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
        float *dstU = w->U[ks->dst], *conv = w->tmp_re;
        if (k < 4) {
            const float *Gk = mw->G[k];
            float lo = G_MIN[k], span = G_MAX[k] - lo;
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_tot - mu;
                float he = lo + span * Gk[i];
                dstU[i] += he * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        } else {
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_tot - mu;
                dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        }
    }

    // 2. Shared steric mass M + exact 4-FFT long-range allorecognition on prey MHC (G[8], G[9])
    memset(w->M, 0, total * sizeof(float));
    for (int c = 0; c < C; c++) for (int i = 0; i < total; i++) w->M[i] += w->A[c][i];
    sobel_grad(w->M, w->gmx, w->gmy, N);

    if (mw->allo_rep > 0.0f) {
        memset(mw->allo_fx, 0, total * sizeof(float));
        memset(mw->allo_fy, 0, total * sizeof(float));
        const float *K0 = mw->G[8], *K1 = mw->G[9];
        // Use prey mass only for prey-prey allorecognition!
        for (int i = 0; i < total; i++) mw->allo_buf[i] = w->A[0][i] + w->A[1][i];
        blur_kc(w, mw->allo_buf, mw->allo_blr);
        sobel_grad(mw->allo_blr, mw->allo_gx, mw->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float k2 = K0[i] * K0[i] + K1[i] * K1[i];
            mw->allo_fx[i] += k2 * mw->allo_gx[i]; mw->allo_fy[i] += k2 * mw->allo_gy[i];
        }
        for (int i = 0; i < total; i++) mw->allo_buf[i] = (w->A[0][i] + w->A[1][i]) * K0[i];
        blur_kc(w, mw->allo_buf, mw->allo_blr); sobel_grad(mw->allo_blr, mw->allo_gx, mw->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float c1 = -2.0f * K0[i];
            mw->allo_fx[i] += c1 * mw->allo_gx[i]; mw->allo_fy[i] += c1 * mw->allo_gy[i];
        }
        for (int i = 0; i < total; i++) mw->allo_buf[i] = (w->A[0][i] + w->A[1][i]) * K1[i];
        blur_kc(w, mw->allo_buf, mw->allo_blr); sobel_grad(mw->allo_blr, mw->allo_gx, mw->allo_gy, N);
        for (int i = 0; i < total; i++) {
            float c2 = -2.0f * K1[i];
            mw->allo_fx[i] += c2 * mw->allo_gx[i]; mw->allo_fy[i] += c2 * mw->allo_gy[i];
        }
        for (int i = 0; i < total; i++) mw->allo_buf[i] = (w->A[0][i] + w->A[1][i]) * (K0[i]*K0[i] + K1[i]*K1[i]);
        blur_kc(w, mw->allo_buf, mw->allo_blr); sobel_grad(mw->allo_blr, mw->allo_gx, mw->allo_gy, N);
        for (int i = 0; i < total; i++) {
            mw->allo_fx[i] += mw->allo_gx[i]; mw->allo_fy[i] += mw->allo_gy[i];
        }
    }

    // 3. Conservative Reintegration + Plantec MIX_STOCHASTIC 10-Gene Transport for Prey
    memset(mw->M_post, 0, total * sizeof(float));
    for (int g = 0; g < N_G8A; g++) memcpy(mw->G_next[g], mw->G[g], total * sizeof(float));
    float s_reint = w->p.s_reint, max_disp = w->p.max_disp;

    for (int c = 0; c < C; c++) {
        int sp = (c < 2) ? 0 : 1;
        sobel_grad(w->U[c], w->gx, w->gy, N);
        memset(w->A_next[c], 0, total * sizeof(float));
        const float *Ac = w->A[c]; float *An = w->A_next[c];
        float f_pred = w->p.species[1].flow_scale, r_pred = w->p.species[1].rep_scale;
        float inv_th_pred = 1.0f / (w->p.species[1].theta_A > 0.1f ? w->p.species[1].theta_A : 1.9f);

        for (int y = 0; y < N; y++) {
            int row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float fscale, rscale, inv_th;
                if (sp == 0) {
                    fscale = 22.5024f;
                    inv_th = 1.0f / map_gene(4, mw->G[4][idx]); // FREE theta_A gene!
                    rscale = map_gene(5, mw->G[5][idx]);        // FREE rep_scale gene!
                } else {
                    fscale = f_pred; rscale = r_pred; inv_th = inv_th_pred;
                }
                float r = w->M[idx] * inv_th;
                float alpha = r >= 1.0f ? 1.0f : (r * r);
                float fx = (1.0f - alpha) * fscale * w->gx[idx] - alpha * rscale * w->gmx[idx];
                float fy = (1.0f - alpha) * fscale * w->gy[idx] - alpha * rscale * w->gmy[idx];
                if (sp == 0 && mw->allo_rep > 0.0f) {
                    fx -= mw->allo_rep * mw->allo_fx[idx];
                    fy -= mw->allo_rep * mw->allo_fy[idx];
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
                        if (sp == 0) {
                            mw->M_post[tidx] += dm;
                            if (rand01(&mw->rng) * mw->M_post[tidx] < dm) {
                                for (int g = 0; g < N_G8A; g++) mw->G_next[g][tidx] = mw->G[g][idx];
                            }
                        }
                    }
                }
            }
        }
        float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp;
    }
    for (int g = 0; g < N_G8A; g++) memcpy(mw->G[g], mw->G_next[g], total * sizeof(float));

    // 4. Two-Biome Grazing + Homeostasis + Conservative Contact Predation (ZERO metabolic tax on morph!)
    if (w->p.enable_food) {
        blur_kc(w, w->F_foods[0], w->F_eff[0]);
        for (int i = 0; i < total; i++) w->F_eff[0][i] = clampf(w->F_eff[0][i], 0.0f, 1.0f);
        for (int c = 0; c < C; c++) blur_kc(w, w->A[c], w->A_re[c]);
        for (int i = 0; i < total; i++) {
            w->M_sp_bar[0][i] = w->A_re[0][i] + w->A_re[1][i];
            if (mw->has_pred) w->M_sp_bar[1][i] = w->A_re[2][i] + w->A_re[3][i];
        }
        float m0_sq = 0.22f * 0.22f;
        for (int i = 0; i < total; i++) {
            float m = mw->M_post[i];
            if (m <= 1e-7f) { w->A[0][i] = w->A[1][i] = 0.0f; continue; }
            float gate = (m * m) / (m * m + m0_sq);
            float fe = w->F_eff[0][i], mb = w->M_sp_bar[0][i];
            for (int c = 0; c < 2; c++) {
                float h = mb > 1e-6f ? powf(clampf((mb * 0.5f) / (w->A_re[c][i] + 0.05f * mb), 0.1f, 2.5f), 1.5f) : 1.0f;
                float a = w->A[c][i] + dt * (0.084f * fe * gate * h * w->A[c][i] - 0.025f * w->A[c][i]);
                w->A[c][i] = a < 1e-6f ? 0.0f : (a > 6.0f ? 6.0f : a);
            }
        }
        if (mw->has_pred) {
            for (int i = 0; i < total; i++) {
                for (int c = 2; c < 4; c++) {
                    float a = w->A[c][i] * (1.0f - dt * 0.0045f);
                    w->A[c][i] = a < 1e-6f ? 0.0f : a;
                }
            }
            // Exact r <= 2.0 px contact predation (eff = 0.7000)
            float wker[5][5]; double wsum = 0.0;
            float inv2s2 = 1.0f / (2.0f * 1.3f * 1.3f);
            for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
                float d2 = (float)(dx * dx + dy * dy);
                float wv = (d2 <= 4.0f) ? expf(-d2 * inv2s2) : 0.0f;
                wker[dy + 2][dx + 2] = wv; wsum += wv;
            }
            for (int dy = 0; dy < 5; dy++) for (int dx = 0; dx < 5; dx++) wker[dy][dx] /= (float)wsum;
            float *Mp = w->M_sp[0], *Ms = w->M_sp[1];
            for (int i = 0; i < total; i++) { Mp[i] = w->A[0][i] + w->A[1][i]; Ms[i] = w->A[2][i] + w->A[3][i]; }
            float *plost = w->tmp_re, *pgain = w->tmp_im;
            memset(plost, 0, total * sizeof(float)); memset(pgain, 0, total * sizeof(float));
            float eat_dt = dt * 0.22f, eff = 0.70f;
            for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
                int idx = y * N + x; float mp = Mp[idx]; if (mp <= 1e-7f) continue;
                float sp_s = 0.0f;
                for (int dy = -2; dy <= 2; dy++) {
                    int rrow = ((y + dy) & mask) * N;
                    for (int dx = -2; dx <= 2; dx++) {
                        float wv = wker[dy + 2][dx + 2];
                        if (wv > 0.0f) sp_s += wv * Ms[rrow + ((x + dx) & mask)];
                    }
                }
                if (sp_s <= 1e-7f) continue;
                float frac = fminf(0.90f, eat_dt * sp_s), lost = mp * frac;
                plost[idx] = lost; w->audit_prey_lost += lost;
                float coeff = (eff * lost) / sp_s;
                for (int dy = -2; dy <= 2; dy++) {
                    int rrow = ((y + dy) & mask) * N;
                    for (int dx = -2; dx <= 2; dx++) {
                        float wv = wker[dy + 2][dx + 2];
                        if (wv > 0.0f) {
                            int nidx = rrow + ((x + dx) & mask);
                            float ga = coeff * wv * Ms[nidx];
                            pgain[nidx] += ga; w->audit_pred_gained += ga;
                        }
                    }
                }
            }
            for (int i = 0; i < total; i++) {
                if (plost[i] > 0.0f && Mp[i] > 1e-7f) {
                    float keep = fmaxf(0.0f, 1.0f - plost[i] / Mp[i]);
                    w->A[0][i] *= keep; w->A[1][i] *= keep;
                }
                if (pgain[i] > 0.0f && Ms[i] > 1e-7f) {
                    float mb = w->M_sp_bar[1][i];
                    float w2 = w->A[2][i] * (mb > 1e-6f ? powf(clampf((mb*0.5f)/(w->A_re[2][i]+0.05f*mb), 0.1f, 2.5f), 1.5f) : 1.0f);
                    float w3 = w->A[3][i] * (mb > 1e-6f ? powf(clampf((mb*0.5f)/(w->A_re[3][i]+0.05f*mb), 0.1f, 2.5f), 1.5f) : 1.0f);
                    float ws = w2 + w3;
                    if (ws > 1e-8f) {
                        w->A[2][i] = fminf(6.0f, w->A[2][i] + pgain[i] * (w2 / ws));
                        w->A[3][i] = fminf(6.0f, w->A[3][i] + pgain[i] * (w3 / ws));
                    }
                }
            }
        }

        // Two-Biome Food Update: Left half (x < N/2) = Sparse Desert (rF=0.0026), Right half = Rich Reef (rF=0.022)!
        const float *F = w->F_foods[0]; float *Fn = w->F_foods_next[0];
        for (int y = 0; y < N; y++) {
            int ym = (y - 1) & mask, yp = (y + 1) & mask, row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                // Smooth sinusoidal transition between Desert (x ~ N/4) and Reef (x ~ 3N/4)
                float s_biome = 0.5f - 0.5f * cosf(6.2831853f * (float)x / (float)N); // 0 at x=0, 1 at x=N/2
                float rF = 0.0026f + (0.0220f - 0.0026f) * (x >= N / 2 ? 1.0f : 0.0f);
                (void)s_biome;
                float fc = F[idx];
                float lap = F[ym*N + x] + F[yp*N + x] + F[row + ((x-1)&mask)] + F[row + ((x+1)&mask)] - 4.0f * fc;
                float mp = w->A[0][idx] + w->A[1][idx];
                Fn[idx] = clampf(fc + dt * (rF * (1.0f - fc) - 0.14f * mp * fc + 0.015f * lap), 0.0f, 1.0f);
            }
        }
        float *tf = w->F_foods[0]; w->F_foods[0] = w->F_foods_next[0]; w->F_foods_next[0] = tf;
        w->F_food = w->F_foods[0];

        // 5. Organism-scale reflective mutations across ALL 10 genes (identical sigma for morph & neutral!)
        if (rand01(&mw->rng) < 0.45f) {
            for (int tries = 0; tries < 24; tries++) {
                int mx = (int)(rand01(&mw->rng) * N) & mask, my = (int)(rand01(&mw->rng) * N) & mask;
                if (w->A[0][my*N + mx] + w->A[1][my*N + mx] > 0.30f) {
                    float dg[N_G8A];
                    for (int g = 0; g < 8; g++) dg[g] = 0.08f * randn(&mw->rng);
                    for (int g = 8; g < 10; g++) dg[g] = 0.16f * randn(&mw->rng);
                    int ir = 9;
                    for (int dy = -ir; dy <= ir; dy++) {
                        int ny = (my + dy) & mask;
                        for (int dx = -ir; dx <= ir; dx++) {
                            if (dx*dx + dy*dy > ir*ir) continue;
                            int tidx = ny*N + ((mx + dx) & mask);
                            if (w->A[0][tidx] + w->A[1][tidx] > 0.05f) {
                                for (int g = 0; g < N_G8A; g++) mw->G[g][tidx] = reflect01(mw->G[g][tidx] + dg[g]);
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
    float g[N_MORPH];
    float mass, radius, complexity, dipole, cx;
    bool in_reef;
    float novelty; // Euclidean dist from G_ANC in 6D morph space
} ExtractedMorph;

static int extract_prey_morphs(MorphWorld8A *mw, ExtractedMorph *out, int max_out, float *out_fst_morph, float *out_fst_neut) {
    SimWorld *w = mw->w;
    int N = w->p.N, tot = N * N, mask = N - 1;
    int *vis = calloc(tot, sizeof(int)), *q = malloc(tot * sizeof(int));
    int cnt = 0;

    // Grand means for F_ST (on gene 4 = theta_A and gene 6 = neutral)
    double gm = 0, g4_bar = 0, g6_bar = 0;
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        if (m > 0.08f) { gm += m; g4_bar += m * mw->G[4][i]; g6_bar += m * mw->G[6][i]; }
    }
    if (gm > 1e-6) { g4_bar /= gm; g6_bar /= gm; }
    double bss4 = 0, wss4 = 0, bss6 = 0, wss6 = 0;

    for (int st = 0; st < tot; st++) {
        if (vis[st] || (w->A[0][st] + w->A[1][st]) <= 0.08f) continue;
        int qh = 0, qt = 0; q[qt++] = st; vis[st] = 1;
        double bm = 0, gsum[N_MORPH] = {0}, g4_s = 0, g4_s2 = 0, g6_s = 0, g6_s2 = 0;
        double m0 = 0, m1 = 0, x0 = 0, y0 = 0, x1 = 0, y1 = 0, sx = 0;
        int area = 0, perim = 0;
        int rx0 = st % N, ry0 = st / N;

        while (qh < qt) {
            int idx = q[qh++]; int y = idx / N, x = idx - y * N;
            float a0 = w->A[0][idx], a1 = w->A[1][idx], m = a0 + a1;
            int dxw = x - rx0; if (dxw > N/2) dxw -= N; if (dxw < -N/2) dxw += N;
            int dyw = y - ry0; if (dyw > N/2) dyw -= N; if (dyw < -N/2) dyw += N;
            bm += m; sx += m * (rx0 + dxw);
            m0 += a0; x0 += a0 * dxw; y0 += a0 * dyw;
            m1 += a1; x1 += a1 * dxw; y1 += a1 * dyw;
            for (int k = 0; k < N_MORPH; k++) gsum[k] += m * mw->G[k][idx];
            g4_s += m * mw->G[4][idx]; g4_s2 += m * mw->G[4][idx] * mw->G[4][idx];
            g6_s += m * mw->G[6][idx]; g6_s2 += m * mw->G[6][idx] * mw->G[6][idx];
            area++;
            // Count 4-connected boundary edges for perimeter P -> shape complexity P^2 / (4*pi*A)!
            int nb_out = 0;
            const int ddx[4] = {-1, 1, 0, 0}, ddy[4] = {0, 0, -1, 1};
            for (int d = 0; d < 4; d++) {
                int nidx = ((y + ddy[d]) & mask) * N + ((x + ddx[d]) & mask);
                if (w->A[0][nidx] + w->A[1][nidx] <= 0.08f) nb_out++;
            }
            perim += nb_out;
            for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                int nidx = ((y + dy) & mask) * N + ((x + dx) & mask);
                if (!vis[nidx] && (w->A[0][nidx] + w->A[1][nidx]) > 0.08f) { vis[nidx] = 1; q[qt++] = nidx; }
            }
        }
        if (bm < 12.0 || area < 16) continue;
        double m4 = g4_s / bm, v4 = fmax(0.0, g4_s2 / bm - m4 * m4);
        double m6 = g6_s / bm, v6 = fmax(0.0, g6_s2 / bm - m6 * m6);
        bss4 += bm * (m4 - g4_bar) * (m4 - g4_bar); wss4 += bm * v4;
        bss6 += bm * (m6 - g6_bar) * (m6 - g6_bar); wss6 += bm * v6;

        if (cnt < max_out) {
            ExtractedMorph *em = &out[cnt++];
            em->mass = (float)bm;
            em->radius = sqrtf((float)area / 3.14159265f);
            // Normalized isoperimetric quotient P^2 / (4*pi*A) adjusted by pi/4 for Manhattan perimeter (~1.0 for disk!)
            float p_euclid = (float)perim * 0.7854f;
            em->complexity = (p_euclid * p_euclid) / (12.56637f * (float)area);
            em->dipole = (m0 > 1e-4 && m1 > 1e-4) ? hypotf((float)(x0/m0 - x1/m1), (float)(y0/m0 - y1/m1)) : 0.0f;
            float cx = fmodf((float)(sx / bm) + N, (float)N);
            em->cx = cx; em->in_reef = (cx >= N * 0.5f);
            float nd2 = 0.0f;
            for (int k = 0; k < N_MORPH; k++) {
                em->g[k] = (float)(gsum[k] / bm);
                float d = em->g[k] - G_ANC[k];
                nd2 += d * d;
            }
            em->novelty = sqrtf(nd2);
        }
    }
    *out_fst_morph = (bss4 + wss4 > 1e-9) ? (float)(bss4 / (bss4 + wss4)) : 0.0f;
    *out_fst_neut  = (bss6 + wss6 > 1e-9) ? (float)(bss6 / (bss6 + wss6)) : 0.0f;
    free(vis); free(q);
    return cnt;
}

static void write_ocean_ppm(MorphWorld8A *mw, const char *path) {
    FILE *fp = fopen(path, "wb"); if (!fp) return;
    int N = mw->w->p.N;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) {
        int i = y * N + x;
        float f0 = mw->w->F_foods[0][i];
        float a0 = mw->w->A[0][i], a1 = mw->w->A[1][i];
        float a2 = mw->has_pred ? mw->w->A[2][i] : 0.0f, a3 = mw->has_pred ? mw->w->A[3][i] : 0.0f;
        // Subtle tint distinguishing Desert (left, deep navy) vs Reef (right, lush emerald)
        float reef = (x >= N / 2) ? 1.0f : 0.0f;
        float r = 0.02f + (0.02f + 0.02f * reef) * f0;
        float g = 0.03f + (0.09f + 0.08f * reef) * f0;
        float b = 0.06f + (0.14f - 0.02f * reef) * f0;
        if (x == N / 2) { r += 0.08f; g += 0.12f; b += 0.14f; } // faint biome divider line
        // Color prey cap/core subtly by evolved theta_A (g[4]: 0=crimson/cyan inflated <-> 1=gold/teal compact)
        float gt = mw->G[4][i];
        r += a0 * (1.15f - 0.15f * gt) + a1 * (0.10f + 0.35f * (1.0f - gt));
        g += a0 * (0.22f + 0.55f * gt) + a1 * (0.85f + 0.15f * gt);
        b += a0 * (0.45f - 0.35f * gt) + a1 * (1.05f - 0.25f * (1.0f - gt));
        // Predator: vibrant magenta/white
        r += a2 * 1.15f + a3 * 0.95f;
        g += a2 * 0.15f + a3 * 0.85f;
        b += a2 * 1.10f + a3 * 0.25f;
        unsigned char rgb[3] = {
            (unsigned char)(clampf(r, 0, 1) * 255),
            (unsigned char)(clampf(g, 0, 1) * 255),
            (unsigned char)(clampf(b, 0, 1) * 255)
        };
        fwrite(rgb, 1, 3, fp);
    }
    fclose(fp);
}

// Render a 6-panel Taxonomy Gallery PPM (6 x 128x128 tiles = 768x128): Tile 0 = Ancestor, Tiles 1..5 = Solo-grown evolved morphs!
static void render_taxonomy_gallery(const ExtractedMorph *picks, int n_picks, const char *path) {
    int TW = 128, n_tiles = 1 + n_picks;
    unsigned char *img = calloc(n_tiles * TW * TW * 3, 1);

    for (int t = 0; t < n_tiles; t++) {
        float g[N_MORPH];
        if (t == 0) memcpy(g, G_ANC, sizeof(g));
        else memcpy(g, picks[t - 1].g, sizeof(g));

        SimParams p = make_8a_params(128, false);
        p.enable_food = false;
        for (int k = 0; k < 4; k++) p.kernels[k].h = map_gene(k, g[k]);
        p.theta_A = map_gene(4, g[4]);
        p.rep_scale = map_gene(5, g[5]);
        SimWorld *w = sim_create(&p);
        unsigned int rng = 777u + t * 31u;
        sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.4f, 0.9f, &rng);
        for (int s = 0; s < 280; s++) sim_step(w);
        FrameTelemetry ft1, ft2;
        sim_analyze(w, 0.08f, 8.0f, &ft1, true);
        for (int s = 0; s < 40; s++) sim_step(w);
        sim_analyze(w, 0.08f, 8.0f, &ft2, true);

        float cx = ft2.count > 0 ? ft2.items[0].cx : 64.0f;
        float cy = ft2.count > 0 ? ft2.items[0].cy : 64.0f;
        float spd = ft2.mean_speed / 40.0f;
        float rad = ft2.count > 0 ? sqrtf(ft2.items[0].area / 3.14159f) : 0.0f;
        printf("  Gallery Tile %d (%s): solo_n=%d spd=%.3f rad=%4.1f dip=%.2f | h=[%.2f,%.2f,%.2f,%.2f] th=%.2f rep=%.1f\n",
               t, t == 0 ? "ANCESTOR" : (picks[t-1].in_reef ? "REEF    " : "DESERT  "),
               ft2.count, spd, rad, ft2.mean_dipole,
               map_gene(0,g[0]), map_gene(1,g[1]), map_gene(2,g[2]), map_gene(3,g[3]), map_gene(4,g[4]), map_gene(5,g[5]));

        // Center creature nicely in 128x128 tile
        int ox = (int)roundf(cx) - 64, oy = (int)roundf(cy) - 64;
        for (int y = 0; y < TW; y++) for (int x = 0; x < TW; x++) {
            int sx = (x + ox + 128) & 127, sy = (y + oy + 128) & 127;
            float a0 = w->A[0][sy * 128 + sx], a1 = w->A[1][sy * 128 + sx];
            float r = 0.025f + 1.15f * (1.0f - expf(-1.2f * a0)) + 0.15f * (1.0f - expf(-1.2f * a1));
            float gr = 0.035f + 0.42f * (1.0f - expf(-1.2f * a0)) + 0.95f * (1.0f - expf(-1.2f * a1));
            float b = 0.060f + 0.12f * (1.0f - expf(-1.2f * a0)) + 1.15f * (1.0f - expf(-1.2f * a1));
            if (x == 0 || y == 0) { r = 0.22f; gr = 0.28f; b = 0.36f; } // clean tile border
            int oidx = (y * (n_tiles * TW) + t * TW + x) * 3;
            img[oidx + 0] = (unsigned char)(clampf(r, 0, 1) * 255);
            img[oidx + 1] = (unsigned char)(clampf(gr, 0, 1) * 255);
            img[oidx + 2] = (unsigned char)(clampf(b, 0, 1) * 255);
        }
        sim_destroy(w);
    }
    FILE *fp = fopen(path, "wb");
    if (fp) {
        fprintf(fp, "P6\n%d %d\n255\n", n_tiles * TW, TW);
        fwrite(img, 1, n_tiles * TW * TW * 3, fp);
        fclose(fp);
    }
    free(img);
}

typedef struct {
    char name[64];
    bool has_pred;
    unsigned int seed;
    char ppm[256];
    char log[1024];
    ExtractedMorph morphs[256];
    int n_morphs;
} Job8A;

static void *worker8a(void *arg) {
    Job8A *j = (Job8A *)arg;
    MorphWorld8A *mw = mw8a_create(256, j->has_pred, 100.0f, j->seed);
    for (int s = 0; s < 100; s++) mw8a_step(mw);
    mw->w->p.enable_food = true;
    mw->w->audit_prey_lost = 0; mw->w->audit_pred_gained = 0;
    for (int s = 1; s <= 18000; s++) mw8a_step(mw);

    float fst_m = 0, fst_n = 0;
    j->n_morphs = extract_prey_morphs(mw, j->morphs, 256, &fst_m, &fst_n);
    if (j->ppm[0]) write_ocean_ppm(mw, j->ppm);

    // Compute Desert vs Reef statistics + neutral comparison
    double d_rad = 0, d_cmp = 0, d_th = 0, d_rep = 0, r_rad = 0, r_cmp = 0, r_th = 0, r_rep = 0;
    int nd = 0, nr = 0;
    double mean_nov = 0;
    for (int i = 0; i < j->n_morphs; i++) {
        mean_nov += j->morphs[i].novelty;
        if (j->morphs[i].in_reef) {
            r_rad += j->morphs[i].radius; r_cmp += j->morphs[i].complexity;
            r_th += map_gene(4, j->morphs[i].g[4]); r_rep += map_gene(5, j->morphs[i].g[5]); nr++;
        } else {
            d_rad += j->morphs[i].radius; d_cmp += j->morphs[i].complexity;
            d_th += map_gene(4, j->morphs[i].g[4]); d_rep += map_gene(5, j->morphs[i].g[5]); nd++;
        }
    }
    double m_pred = 0;
    if (j->has_pred) for (int i = 0; i < 256*256; i++) m_pred += mw->w->A[2][i] + mw->w->A[3][i];
    double eff = mw->w->audit_prey_lost > 1e-6 ? mw->w->audit_pred_gained / mw->w->audit_prey_lost : 0.0;

    snprintf(j->log, sizeof(j->log),
             "  %-18s | DESERT(n=%2d): rad=%4.1f cmp=%.2f th=%.2f rep=%4.1f | REEF(n=%2d): rad=%4.1f cmp=%.2f th=%.2f rep=%4.1f\n"
             "                     | nov=%.2f F_ST=%.2f(neut=%.2f) | PredM=%4.0f eff=%.4f",
             j->name,
             nd, nd ? d_rad/nd : 0, nd ? d_cmp/nd : 0, nd ? d_th/nd : 0, nd ? d_rep/nd : 0,
             nr, nr ? r_rad/nr : 0, nr ? r_cmp/nr : 0, nr ? r_th/nr : 0, nr ? r_rep/nr : 0,
             j->n_morphs ? mean_nov/j->n_morphs : 0, fst_m, fst_n, m_pred, eff);
    mw8a_destroy(mw);
    return NULL;
}

int main(void) {
    printf("=== EXP 8A: Free 6-Gene Morphology Radiation (Two-Biome Desert/Reef x Predation, Allo=100, 18k steps) ===\n");
    printf("  Ancestor: h=[0.61,1.27,0.98,1.08] th=1.84 rep=9.9 | ZERO metabolic bonus on any morph gene!\n\n");

    Job8A jobs[6]; memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "NOPRED_2BIOME s=%d", i + 1);
        jobs[i].has_pred = false; jobs[i].seed = 91001u + i * 7919u;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/exp8a_nopred_s1.ppm");
    }
    for (int i = 0; i < 3; i++) {
        int idx = 3 + i;
        snprintf(jobs[idx].name, 64, "PRED_2BIOME   s=%d", i + 1);
        jobs[idx].has_pred = true; jobs[idx].seed = 95001u + i * 7919u;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/exp8a_pred_s1.ppm");
    }

    // Strictly capped at 3 threads!
    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, worker8a, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }

    // Pick top 5 diverse, novel evolved morphs across all runs (greedily maximizing pairwise 6D distance!)
    ExtractedMorph pool[1536]; int np = 0;
    for (int j = 0; j < 6; j++)
        for (int i = 0; i < jobs[j].n_morphs && np < 1536; i++)
            if (jobs[j].morphs[i].mass > 50.0f) pool[np++] = jobs[j].morphs[i];

    ExtractedMorph picks[5]; int n_pick = 0;
    for (int k = 0; k < 5 && np > 0; k++) {
        int best = -1; float best_score = -1.0f;
        for (int i = 0; i < np; i++) {
            float min_d = pool[i].novelty;
            for (int p = 0; p < n_pick; p++) {
                float d2 = 0;
                for (int m = 0; m < N_MORPH; m++) { float dd = pool[i].g[m] - picks[p].g[m]; d2 += dd * dd; }
                float d = sqrtf(d2);
                if (d < min_d) min_d = d;
            }
            if (min_d > best_score) { best_score = min_d; best = i; }
        }
        if (best >= 0) picks[n_pick++] = pool[best];
    }

    printf("\n--- EXP 8A TAXONOMY GALLERY (Solo Viability Verification of Most Distinct Evolved Morphs) ---\n");
    render_taxonomy_gallery(picks, n_pick, "/Users/aosman/alife-campaign/results/exp8a_gallery.ppm");
    return 0;
}
