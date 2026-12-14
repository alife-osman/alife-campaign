#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 6C: Predator-Prey Coevolution on Exact Mass-Conserving Contact Eating
//   - Prey (Medusa, ch 0-1): evolves g_prey in [0,1] -> Flee reflex + Escape burst
//                            vs. metabolic alertness cost (0.006 * g^2)
//   - Pred (Manta,  ch 2-3): evolves g_pred in [0,1] -> Pursuit steering + Chase speed
//                            vs. metabolic hunting cost (0.0035 * g^2)
//   - Concurrent neutral gene (identical init=0.25, mutation, Plantec MIX_STOCHASTIC)
//     in BOTH species + matched NO_PRED_CTRL (3 seeds) without predators!
//   - Exact r <= 2.0 px contact predation with eff = 0.70 < 1 (audited!)
// =========================================================================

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
    float u1 = rand01(s) + 1e-7f, u2 = rand01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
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
    int lo = (int)floorf(p - s + 0.5f);
    int hi = (int)floorf(p + s + 0.5f);
    float inv2s = 1.0f / (2.0f * s);
    *i0 = lo;
    int k = 0;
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
    DSPSplitComplex buf = { w->tmp_re, w->tmp_im };
    DSPSplitComplex kbuf = { w->Kc_re, w->Kc_im };
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&buf, 1, &kbuf, 1, &buf, 1, total, 1);
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < total; i++) dst[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
}

typedef struct {
    SimWorld *w;
    float *G_prey[2], *G_prey_next[2]; // [0]=evasion, [1]=neutral
    float *G_pred[2], *G_pred_next[2]; // [0]=pursuit, [1]=neutral
    float *M_post[2];
    unsigned int rng;
    bool has_pred;
} CoevoWorld;

static SimParams make_coevo_params(void) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = 256; p.log2N = 8; p.C = 4; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.007f; p.food_diff = 0.015f; p.food_uptake = 0.14f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 2;

    // 0..3: Medusa (Prey, ch 0-1)
    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    // 4..7: Manta (Predator, ch 2-3)
    KernelSpec man[4] = {
        {2, 2, KERNEL_GAUSS_RINGS, 0.6582f, 1, {0.3293f}, {0.1791f}, {1.0f}, 0.3430f, 0.0787f, 1.2369f},
        {2, 3, KERNEL_GAUSS_RINGS, 0.9477f, 1, {0.2888f}, {0.2015f}, {1.0f}, 0.1242f, 0.1323f, 1.0688f},
        {3, 2, KERNEL_GAUSS_RINGS, 0.9311f, 1, {0.5322f}, {0.1286f}, {1.0f}, 0.2508f, 0.0763f, 1.4069f},
        {3, 3, KERNEL_GAUSS_RINGS, 0.7409f, 1, {0.3060f}, {0.2707f}, {1.0f}, 0.4100f, 0.1135f, 1.1719f}
    };
    for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = med[i];
    for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = man[i];
    // 8..9: Pursuit (Prey ch0 -> Pred ch2,3), weight modulated pointwise by G_pred[0]!
    p.kernels[p.K_count++] = (KernelSpec){0, 2, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, 1.0f};
    p.kernels[p.K_count++] = (KernelSpec){0, 3, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, 1.0f};
    // 10..11: Flight (Pred ch2 -> Prey ch0,1), weight modulated pointwise by G_prey[0]!
    p.kernels[p.K_count++] = (KernelSpec){2, 0, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, -1.0f};
    p.kernels[p.K_count++] = (KernelSpec){2, 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, -1.0f};

    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f,0.0f}, {0,0}, 0.084f, 0.022f, 1.5f, 0.22f, -1, 0,0,0, false, 0,0,0};
    p.species[1] = (SpeciesSpec){2, 2, 20.5956f, 11.7793f, 1.9112f, {0.0f,0.0f}, {0,0}, 0.000f, 0.0030f, 1.5f, 0.22f, 0, 0,0,0, true, 0.24f, 0.70f, 2.0f};
    return p;
}

static CoevoWorld *coevo_create(bool has_pred, unsigned int seed, float init_prey, float init_pred) {
    CoevoWorld *cw = calloc(1, sizeof(CoevoWorld));
    SimParams p = make_coevo_params();
    p.enable_food = false;
    cw->w = sim_create(&p);
    cw->has_pred = has_pred;
    cw->rng = seed;
    int tot = 256 * 256;
    for (int g = 0; g < 2; g++) {
        cw->G_prey[g] = malloc(tot * sizeof(float));
        cw->G_prey_next[g] = malloc(tot * sizeof(float));
        cw->G_pred[g] = malloc(tot * sizeof(float));
        cw->G_pred_next[g] = malloc(tot * sizeof(float));
        for (int i = 0; i < tot; i++) {
            cw->G_prey[g][i] = init_prey;
            cw->G_pred[g][i] = init_pred;
        }
    }
    cw->M_post[0] = malloc(tot * sizeof(float));
    cw->M_post[1] = malloc(tot * sizeof(float));

    // Seed 14 Prey + (5 Predators if has_pred)
    int n_seed = has_pred ? 19 : 14;
    for (int i = 0; i < n_seed; i++) {
        int sp = (i < 14) ? 0 : 1;
        float ang = i * 2.399963f;
        float rad = 32.0f + 85.0f * sqrtf((float)(i + 1) / (float)n_seed);
        float cx = fmodf(128.0f + cosf(ang) * rad + 256.0f, 256.0f);
        float cy = fmodf(128.0f + sinf(ang) * rad + 256.0f, 256.0f);
        sim_seed_species_creature(cw->w, sp, cx, cy, 5.5f, i * 1.13f, 0.9f, &cw->rng);
    }
    return cw;
}

static void coevo_destroy(CoevoWorld *cw) {
    for (int g = 0; g < 2; g++) {
        free(cw->G_prey[g]); free(cw->G_prey_next[g]);
        free(cw->G_pred[g]); free(cw->G_pred_next[g]);
    }
    free(cw->M_post[0]); free(cw->M_post[1]);
    sim_destroy(cw->w);
    free(cw);
}

static void coevo_step(CoevoWorld *cw) {
    SimWorld *w = cw->w;
    int N = w->p.N, mask = N - 1, total = N * N, C = 4;
    float dt = w->p.dt, inv_tot = 1.0f / (float)total;

    // 1. FFT Affinity with pointwise evolvable chase_h (k=8,9) & flee_h (k=10,11)!
    for (int c = 0; c < C; c++) {
        memset(w->U[c], 0, total * sizeof(float));
        memcpy(w->A_re[c], w->A[c], total * sizeof(float));
        memset(w->A_im[c], 0, total * sizeof(float));
        DSPSplitComplex abuf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &abuf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    }
    DSPSplitComplex tbuf = { w->tmp_re, w->tmp_im };
    for (int k = 0; k < w->p.K_count; k++) {
        if (!cw->has_pred && k >= 4) continue;
        const KernelSpec *ks = &w->p.kernels[k];
        DSPSplitComplex abuf = { w->A_re[ks->src], w->A_im[ks->src] };
        DSPSplitComplex kbuf = { w->K_re[k], w->K_im[k] };
        vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, total, 1);
        vDSP_fft2d_zip(w->fft_setup, &tbuf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
        float *dstU = w->U[ks->dst], *conv = w->tmp_re;
        if (k == 8 || k == 9) {
            // Predator pursuit steering: 0.05 (blind) -> 1.00 (sharp hunter)
            const float *gp = cw->G_pred[0];
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_tot - mu;
                float he = 0.05f + 0.95f * gp[i];
                dstU[i] += he * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        } else if (k == 10 || k == 11) {
            // Prey flight reflex: -0.05 (unwary) -> -1.20 (hyper-vigilant)
            const float *gy = cw->G_prey[0];
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_tot - mu;
                float he = -0.05f - 1.15f * gy[i];
                dstU[i] += he * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        } else {
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_tot - mu;
                dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
            }
        }
    }

    // 2. Shared steric mass M & gradient
    memset(w->M, 0, total * sizeof(float));
    for (int c = 0; c < (cw->has_pred ? 4 : 2); c++)
        for (int i = 0; i < total; i++) w->M[i] += w->A[c][i];
    sobel_grad(w->M, w->gmx, w->gmy, N);

    // 3. Conservative Reintegration + Per-Species Unbiased Plantec MIX_STOCHASTIC Genome Transport
    memset(cw->M_post[0], 0, total * sizeof(float));
    memset(cw->M_post[1], 0, total * sizeof(float));
    for (int g = 0; g < 2; g++) {
        memcpy(cw->G_prey_next[g], cw->G_prey[g], total * sizeof(float));
        memcpy(cw->G_pred_next[g], cw->G_pred[g], total * sizeof(float));
    }
    float s_reint = w->p.s_reint, max_disp = w->p.max_disp;

    for (int c = 0; c < (cw->has_pred ? 4 : 2); c++) {
        int sp = (c < 2) ? 0 : 1;
        sobel_grad(w->U[c], w->gx, w->gy, N);
        memset(w->A_next[c], 0, total * sizeof(float));
        const float *Ac = w->A[c];
        float *An = w->A_next[c];
        float *Mp_post = cw->M_post[sp];
        float *G0 = (sp == 0) ? cw->G_prey[0] : cw->G_pred[0];
        float *G1 = (sp == 0) ? cw->G_prey[1] : cw->G_pred[1];
        float *Gn0 = (sp == 0) ? cw->G_prey_next[0] : cw->G_pred_next[0];
        float *Gn1 = (sp == 0) ? cw->G_prey_next[1] : cw->G_pred_next[1];
        float base_f = w->p.species[sp].flow_scale;
        float base_r = w->p.species[sp].rep_scale;
        float inv_th = 1.0f / w->p.species[sp].theta_A;

        for (int y = 0; y < N; y++) {
            int row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float g_tr = G0[idx], g_nt = G1[idx];
                // Modest evolvable speed boost tied to evasion/pursuit (proportional rep_scale keeps body size constant!)
                float fscale = (sp == 0) ? (17.5f + 9.0f * g_tr) : (15.0f + 10.0f * g_tr);
                float rscale = base_r * (fscale / base_f);

                float r = w->M[idx] * inv_th;
                float alpha = r >= 1.0f ? 1.0f : (r * r);
                float fx = (1.0f - alpha) * fscale * w->gx[idx] - alpha * rscale * w->gmx[idx];
                float fy = (1.0f - alpha) * fscale * w->gy[idx] - alpha * rscale * w->gmy[idx];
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
                        Mp_post[tidx] += dm;
                        // Unbiased Plantec et al. (2023) weighted reservoir sampling!
                        if (rand01(&cw->rng) * Mp_post[tidx] < dm) {
                            Gn0[tidx] = g_tr;
                            Gn1[tidx] = g_nt;
                        }
                    }
                }
            }
        }
        float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp;
    }
    for (int g = 0; g < 2; g++) {
        memcpy(cw->G_prey[g], cw->G_prey_next[g], total * sizeof(float));
        memcpy(cw->G_pred[g], cw->G_pred_next[g], total * sizeof(float));
    }

    // 4. Grazing + Homeostasis + Trait Metabolic Costs + Exact Conservative Contact Predation!
    if (w->p.enable_food) {
        blur_kc(w, w->F_foods[0], w->F_eff[0]);
        for (int i = 0; i < total; i++) w->F_eff[0][i] = clampf(w->F_eff[0][i], 0.0f, 1.0f);
        for (int c = 0; c < (cw->has_pred ? 4 : 2); c++) blur_kc(w, w->A[c], w->A_re[c]);
        for (int i = 0; i < total; i++) {
            w->M_sp_bar[0][i] = w->A_re[0][i] + w->A_re[1][i];
            w->M_sp_bar[1][i] = cw->has_pred ? (w->A_re[2][i] + w->A_re[3][i]) : 0.0f;
        }

        float m0_sq = 0.22f * 0.22f;
        // Prey grazing & alertness cost
        for (int i = 0; i < total; i++) {
            float m = cw->M_post[0][i];
            if (m <= 1e-7f) { w->A[0][i] = w->A[1][i] = 0.0f; continue; }
            float gate = (m * m) / (m * m + m0_sq);
            float fe = w->F_eff[0][i];
            float g = cw->G_prey[0][i];
            float dec = 0.022f + 0.006f * g * g;
            float mb = w->M_sp_bar[0][i];
            for (int c = 0; c < 2; c++) {
                float h = mb > 1e-6f ? powf(clampf((mb * 0.5f) / (w->A_re[c][i] + 0.05f * mb), 0.1f, 2.5f), 1.5f) : 1.0f;
                float a = w->A[c][i] + dt * (0.084f * fe * gate * h * w->A[c][i] - dec * w->A[c][i]);
                w->A[c][i] = a < 1e-6f ? 0.0f : (a > 6.0f ? 6.0f : a);
            }
        }
        // Predator basal decay + hunting cost (ZERO algae gain!)
        if (cw->has_pred) {
            for (int i = 0; i < total; i++) {
                float m = cw->M_post[1][i];
                if (m <= 1e-7f) { w->A[2][i] = w->A[3][i] = 0.0f; continue; }
                float g = cw->G_pred[0][i];
                float dec = 0.0030f + 0.0035f * g * g;
                for (int c = 2; c < 4; c++) {
                    float a = w->A[c][i] * (1.0f - dt * dec);
                    w->A[c][i] = a < 1e-6f ? 0.0f : a;
                }
            }

            // Exact Mass-Conserving r <= 2.0 px Symmetric Contact Predation (eff = 0.70 < 1)
            float wker[5][5]; double wsum = 0.0;
            float inv2s2 = 1.0f / (2.0f * 1.3f * 1.3f);
            for (int dy = -2; dy <= 2; dy++)
                for (int dx = -2; dx <= 2; dx++) {
                    float d2 = (float)(dx * dx + dy * dy);
                    float wv = (d2 <= 4.0f) ? expf(-d2 * inv2s2) : 0.0f;
                    wker[dy + 2][dx + 2] = wv; wsum += wv;
                }
            for (int dy = 0; dy < 5; dy++)
                for (int dx = 0; dx < 5; dx++) wker[dy][dx] /= (float)wsum;

            float *Mp = w->M_sp[0], *Ms = w->M_sp[1];
            for (int i = 0; i < total; i++) {
                Mp[i] = w->A[0][i] + w->A[1][i];
                Ms[i] = w->A[2][i] + w->A[3][i];
            }
            float *prey_lost = w->tmp_re, *pred_gain = w->tmp_im;
            memset(prey_lost, 0, total * sizeof(float));
            memset(pred_gain, 0, total * sizeof(float));

            float eat_dt = dt * 0.24f, eff = 0.70f;
            for (int y = 0; y < N; y++) {
                for (int x = 0; x < N; x++) {
                    int idx = y * N + x;
                    float mp = Mp[idx];
                    if (mp <= 1e-7f) continue;
                    float sp_sum = 0.0f;
                    for (int dy = -2; dy <= 2; dy++) {
                        int row = ((y + dy) & mask) * N;
                        for (int dx = -2; dx <= 2; dx++) {
                            float wv = wker[dy + 2][dx + 2];
                            if (wv > 0.0f) sp_sum += wv * Ms[row + ((x + dx) & mask)];
                        }
                    }
                    if (sp_sum <= 1e-7f) continue;
                    float frac = eat_dt * sp_sum;
                    if (frac > 0.90f) frac = 0.90f;
                    float lost = mp * frac;
                    prey_lost[idx] = lost;
                    w->audit_prey_lost += lost;
                    float coeff = (eff * lost) / sp_sum;
                    for (int dy = -2; dy <= 2; dy++) {
                        int row = ((y + dy) & mask) * N;
                        for (int dx = -2; dx <= 2; dx++) {
                            float wv = wker[dy + 2][dx + 2];
                            if (wv > 0.0f) {
                                int nidx = row + ((x + dx) & mask);
                                float gadd = coeff * wv * Ms[nidx];
                                pred_gain[nidx] += gadd;
                                w->audit_pred_gained += gadd;
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < total; i++) {
                float lost = prey_lost[i];
                if (lost > 0.0f && Mp[i] > 1e-7f) {
                    float keep = fmaxf(0.0f, 1.0f - lost / Mp[i]);
                    w->A[0][i] *= keep; w->A[1][i] *= keep;
                }
                float gain = pred_gain[i];
                if (gain > 0.0f && Ms[i] > 1e-7f) {
                    float mb = w->M_sp_bar[1][i];
                    float w2 = w->A[2][i] * (mb > 1e-6f ? powf(clampf((mb * 0.5f) / (w->A_re[2][i] + 0.05f * mb), 0.1f, 2.5f), 1.5f) : 1.0f);
                    float w3 = w->A[3][i] * (mb > 1e-6f ? powf(clampf((mb * 0.5f) / (w->A_re[3][i] + 0.05f * mb), 0.1f, 2.5f), 1.5f) : 1.0f);
                    float ws = w2 + w3;
                    if (ws > 1e-8f) {
                        w->A[2][i] = fminf(6.0f, w->A[2][i] + gain * (w2 / ws));
                        w->A[3][i] = fminf(6.0f, w->A[3][i] + gain * (w3 / ws));
                    }
                }
            }
        }

        // Food update (only Prey grazes F0)
        const float *F = w->F_foods[0];
        float *Fn = w->F_foods_next[0];
        for (int y = 0; y < N; y++) {
            int ym = (y - 1) & mask, yp = (y + 1) & mask, row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float fc = F[idx];
                float lap = F[ym * N + x] + F[yp * N + x] + F[row + ((x - 1) & mask)] + F[row + ((x + 1) & mask)] - 4.0f * fc;
                float mp = w->A[0][idx] + w->A[1][idx];
                Fn[idx] = clampf(fc + dt * (0.007f * (1.0f - fc) - 0.14f * mp * fc + 0.015f * lap), 0.0f, 1.0f);
            }
        }
        float *tf = w->F_foods[0]; w->F_foods[0] = w->F_foods_next[0]; w->F_foods_next[0] = tf;
        w->F_food = w->F_foods[0];

        // 5. Growth-gated organism-scale reflective mutations (IDENTICAL for trait & neutral!)
        for (int sp = 0; sp < (cw->has_pred ? 2 : 1); sp++) {
            if (rand01(&cw->rng) < 0.35f) {
                int c0 = sp * 2;
                float **Gs = (sp == 0) ? cw->G_prey : cw->G_pred;
                for (int tries = 0; tries < 24; tries++) {
                    int mx = (int)(rand01(&cw->rng) * N) & mask;
                    int my = (int)(rand01(&cw->rng) * N) & mask;
                    int midx = my * N + mx;
                    if (w->A[c0][midx] + w->A[c0 + 1][midx] > 0.30f) {
                        float d0 = 0.09f * randn(&cw->rng);
                        float d1 = 0.09f * randn(&cw->rng);
                        int ir = 9;
                        for (int dy = -ir; dy <= ir; dy++) {
                            int ny = (my + dy) & mask;
                            for (int dx = -ir; dx <= ir; dx++) {
                                if (dx * dx + dy * dy > ir * ir) continue;
                                int tidx = ny * N + ((mx + dx) & mask);
                                if (w->A[c0][tidx] + w->A[c0 + 1][tidx] > 0.05f) {
                                    Gs[0][tidx] = reflect01(Gs[0][tidx] + d0);
                                    Gs[1][tidx] = reflect01(Gs[1][tidx] + d1);
                                }
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    w->step_count++;
}

static void write_coevo_ppm(CoevoWorld *cw, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    int N = 256;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    for (int i = 0; i < N * N; i++) {
        float f0 = cw->w->F_foods[0][i];
        float a0 = cw->w->A[0][i], a1 = cw->w->A[1][i];
        float a2 = cw->w->A[2][i], a3 = cw->w->A[3][i];
        float gp = cw->G_prey[0][i], gq = cw->G_pred[0][i];
        // Background dark teal plankton
        float r = 0.02f + 0.04f * f0, g = 0.04f + 0.14f * f0, b = 0.07f + 0.15f * f0;
        // Prey: slate-blue (gp=0) -> vivid cyan/gold (gp=1)
        r += a0 * (0.30f + 0.70f * gp) + a1 * (0.15f + 0.10f * gp);
        g += a0 * (0.45f + 0.50f * gp) + a1 * (0.55f + 0.45f * gp);
        b += a0 * (0.60f - 0.45f * gp) + a1 * (0.75f + 0.25f * gp);
        // Predator: dark maroon (gq=0) -> bright crimson/magenta (gq=1)
        r += a2 * (0.55f + 0.45f * gq) + a3 * (0.45f + 0.55f * gq);
        g += a2 * (0.12f + 0.10f * gq) + a3 * (0.10f + 0.35f * gq);
        b += a2 * (0.20f + 0.65f * gq) + a3 * (0.35f + 0.65f * gq);
        unsigned char rgb[3] = {
            (unsigned char)(clampf(r, 0, 1) * 255.0f),
            (unsigned char)(clampf(g, 0, 1) * 255.0f),
            (unsigned char)(clampf(b, 0, 1) * 255.0f)
        };
        fwrite(rgb, 1, 3, fp);
    }
    fclose(fp);
}

typedef struct {
    char name[64];
    bool has_pred;
    unsigned int seed;
    int steps;
    char ppm[256];
    char log[1024];
    float prey_g, prey_n, pred_g, pred_n;
} CoevoJob;

static void *coevo_worker(void *arg) {
    CoevoJob *j = (CoevoJob *)arg;
    CoevoWorld *cw = coevo_create(j->has_pred, j->seed, 0.25f, 0.25f);
    for (int s = 0; s < 100; s++) coevo_step(cw);
    cw->w->p.enable_food = true;
    cw->w->audit_prey_lost = 0.0;
    cw->w->audit_pred_gained = 0.0;

    for (int s = 1; s <= j->steps; s++) coevo_step(cw);

    // Measure mass-weighted trait & neutral means
    double m0 = 0, g0 = 0, n0 = 0, m1 = 0, g1 = 0, n1 = 0;
    for (int i = 0; i < 256 * 256; i++) {
        float mp = cw->w->A[0][i] + cw->w->A[1][i];
        float mq = cw->w->A[2][i] + cw->w->A[3][i];
        if (mp > 0.05f) { m0 += mp; g0 += mp * cw->G_prey[0][i]; n0 += mp * cw->G_prey[1][i]; }
        if (mq > 0.05f) { m1 += mq; g1 += mq * cw->G_pred[0][i]; n1 += mq * cw->G_pred[1][i]; }
    }
    j->prey_g = m0 > 1e-6 ? (float)(g0 / m0) : 0;
    j->prey_n = m0 > 1e-6 ? (float)(n0 / m0) : 0;
    j->pred_g = m1 > 1e-6 ? (float)(g1 / m1) : 0;
    j->pred_n = m1 > 1e-6 ? (float)(n1 / m1) : 0;

    FrameTelemetry ft;
    sim_analyze(cw->w, 0.08f, 8.0f, &ft, false);
    double eff = cw->w->audit_prey_lost > 1e-6 ? (cw->w->audit_pred_gained / cw->w->audit_prey_lost) : 0.0;
    if (j->ppm[0]) write_coevo_ppm(cw, j->ppm);

    if (j->has_pred) {
        snprintf(j->log, sizeof(j->log),
                 "  %-16s | PREY(n=%2d M=%4.0f): EVADE=%.3f (neut=%.3f) | PRED(n=%2d M=%4.0f): CHASE=%.3f (neut=%.3f) | eff=%.4f",
                 j->name, ft.species_count[0], m0, j->prey_g, j->prey_n,
                 ft.species_count[1], m1, j->pred_g, j->pred_n, eff);
    } else {
        snprintf(j->log, sizeof(j->log),
                 "  %-16s | PREY(n=%2d M=%4.0f): EVADE=%.3f (neut=%.3f) | (NO PREDATORS CONTROL)",
                 j->name, ft.species_count[0], m0, j->prey_g, j->prey_n);
    }
    coevo_destroy(cw);
    return NULL;
}

int main(void) {
    printf("=== EXP 6C: Predator-Prey Coevolution (Exact Conservative r<=2px Contact, Plantec MIX_STOCHASTIC, 18k steps) ===\n");
    printf("  Both species start at init=0.25 (trait AND concurrent neutral marker)\n\n");

    CoevoJob jobs[6];
    memset(jobs, 0, sizeof(jobs));
    for (int i = 0; i < 3; i++) {
        snprintf(jobs[i].name, 64, "COEVO_PRED  s=%d", i + 1);
        jobs[i].has_pred = true;
        jobs[i].seed = 55001u + i * 7919u;
        jobs[i].steps = 18000;
        if (i == 0) snprintf(jobs[i].ppm, 256, "/Users/aosman/alife-campaign/results/evo6c_coevo_s1.ppm");
    }
    for (int i = 0; i < 3; i++) {
        int idx = 3 + i;
        snprintf(jobs[idx].name, 64, "NO_PRED_CTL s=%d", i + 1);
        jobs[idx].has_pred = false;
        jobs[idx].seed = 65001u + i * 7919u;
        jobs[idx].steps = 18000;
        if (i == 0) snprintf(jobs[idx].ppm, 256, "/Users/aosman/alife-campaign/results/evo6c_nopred_s1.ppm");
    }

    for (int base = 0; base < 6; base += 3) {
        pthread_t th[3];
        for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, coevo_worker, &jobs[base + k]);
        for (int k = 0; k < 3; k++) {
            pthread_join(th[k], NULL);
            printf("%s\n", jobs[base + k].log);
            fflush(stdout);
        }
    }
    float avg_ev_pred = (jobs[0].prey_g + jobs[1].prey_g + jobs[2].prey_g) / 3.0f;
    float avg_ev_ctrl = (jobs[3].prey_g + jobs[4].prey_g + jobs[5].prey_g) / 3.0f;
    float avg_chase   = (jobs[0].pred_g + jobs[1].pred_g + jobs[2].pred_g) / 3.0f;
    float avg_ch_neut = (jobs[0].pred_n + jobs[1].pred_n + jobs[2].pred_n) / 3.0f;
    printf("\nSUMMARY 6C: Prey EVADE with Pred=%.3f vs No-Pred=%.3f (diff=%+.3f) | Pred CHASE=%.3f vs Neut=%.3f (diff=%+.3f)\n",
           avg_ev_pred, avg_ev_ctrl, avg_ev_pred - avg_ev_ctrl, avg_chase, avg_ch_neut, avg_chase - avg_ch_neut);
    return 0;
}
