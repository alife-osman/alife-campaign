#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 9: De Novo Emergence of Predation, Trophic Speciation & Pursuit/Flight
//        from 100% Clonal Blind Herbivores (Single Species, C=2, Zero MHC!)
//
//   - ALL organisms live in the SAME 2-channel Medusa physics (A[0], A[1]).
//   - ZERO hardcoded predator species. ZERO MHC allorecognition (no rarity bias).
//   - IDENTICAL basal decay for herbivores and carnivores (zero free discount).
//   - 5 advected genes (Plantec et al. 2023 unbiased MIX_STOCHASTIC):
//       G[0] = g_pred    in [0, 1] : carnivory (init 0.00 = 100% pure herbivores!)
//       G[1] = g_seek_H  in [0, 1] : taxis to herbivores s_H = 2*g1-1 (init 0.50 = blind)
//       G[2] = g_seek_C  in [0, 1] : taxis to carnivores s_C = 2*g2-1 (init 0.50 = blind)
//       G[3] = g_neut_0  in [0, 1] : matched boundary neutral control (init 0.00)
//       G[4] = g_neut_m  in [0, 1] : matched interior neutral control (init 0.50)
//   - Tradeoff:
//       Grazing efficiency = (1 - p)^alpha  (convex, alpha = 1.6)
//       Exact pairwise contact digestion (r <= 2 px, eps = 0.70 < 1, Allee-gated):
//         J_{y -> x} = lambda * dt * K_contact(x-y) * M_x * M_y * max(0, p_x - p_y) * allee(M_x)
//         -> exact 0 self-eating inside clonal bodies!
//         -> exact sum(gain) / sum(loss) == 0.700000 audited every run!
//   - Outer-ring sensory field (r_ring = 14 px, w = 3.5 px, outside self body):
//       H_ring = K_ring * (M * (1 - p)),  C_ring = K_ring * (M * p)
//       f_sense = sense_gain * (s_H * grad(H_ring) + s_C * grad(C_ring))
// =========================================================================

#define N_G9 5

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

static void fft_convolve(SimWorld *w, const float *src, const float *kr, const float *ki, float *dst) {
    int total = w->p.N * w->p.N;
    float inv_t = 1.0f / (float)total;
    memcpy(w->tmp_re, src, total * sizeof(float));
    memset(w->tmp_im, 0, total * sizeof(float));
    DSPSplitComplex buf = { w->tmp_re, w->tmp_im };
    DSPSplitComplex kbuf = { (float *)kr, (float *)ki };
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&buf, 1, &kbuf, 1, &buf, 1, total, 1);
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < total; i++) dst[i] = fmaxf(0.0f, w->tmp_re[i] * inv_t);
}

typedef struct {
    SimWorld *w;
    float *G[N_G9], *G_next[N_G9];
    float *A_bar[2], *Fx[2], *Fy[2];
    float *M_post, *eat_loss, *eat_gain, *eat_in_raw, *eat_sc_in;
    float *Kring_re, *Kring_im;
    float *bufH, *bufC, *blrH, *blrC, *gxH, *gyH, *gxC, *gyC;
    float lambda_eat;
    float pred_eff;
    float pred_sat;
    float graze_alpha;
    float sense_gain;
    float mut_prob, mut_sigma, mut_rad;
    double audit_loss, audit_gain;
    unsigned int rng;
} TrophicWorld;

static SimParams make_trophic_params(int N) {
    SimParams p; memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = 2; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.0110f; p.food_diff = 0.015f; p.food_uptake = 0.12f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 1;

    // Validated C2_top1 Medusa
    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = med[i];
    // Uniform basal decay (0.0075 -> 370-step hunting half-life!) for ALL trophic levels (zero discount for carnivory!)
    // With meta_gain = 0.036 & graze_alpha = 2.4, any p > 0.48 has negative growth even at F = 1.0!
    p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f,0},{0,0}, 0.036f, 0.0075f, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};
    return p;
}

static TrophicWorld *tw_create(int N, float lambda_eat, float graze_alpha, float sense_gain, unsigned int seed) {
    TrophicWorld *tw = calloc(1, sizeof(TrophicWorld));
    SimParams p = make_trophic_params(N);
    p.enable_food = false; // warm up cleanly first
    tw->w = sim_create(&p);
    tw->lambda_eat = lambda_eat;
    tw->pred_eff = 0.70f;
    tw->pred_sat = 0.095f; // Symmetric gut tradeoff: meat stomach capacity scales as pred_sat * p^1.5!
    tw->graze_alpha = graze_alpha;
    tw->sense_gain = sense_gain;
    tw->mut_prob = 0.22f;
    tw->mut_sigma = 0.09f;
    tw->mut_rad = 9.0f;
    tw->rng = seed;

    int tot = N * N;
    for (int g = 0; g < N_G9; g++) {
        tw->G[g] = malloc(tot * sizeof(float));
        tw->G_next[g] = malloc(tot * sizeof(float));
        float initv = (g == 0 || g == 3) ? 0.00f : 0.50f;
        for (int i = 0; i < tot; i++) tw->G[g][i] = initv;
    }
    for (int c = 0; c < 2; c++) {
        tw->A_bar[c] = malloc(tot * sizeof(float));
        tw->Fx[c]    = malloc(tot * sizeof(float));
        tw->Fy[c]    = malloc(tot * sizeof(float));
    }
    tw->M_post     = malloc(tot * sizeof(float));
    tw->eat_loss   = malloc(tot * sizeof(float));
    tw->eat_gain   = malloc(tot * sizeof(float));
    tw->eat_in_raw = malloc(tot * sizeof(float));
    tw->eat_sc_in  = malloc(tot * sizeof(float));
    tw->Kring_re = calloc(tot, sizeof(float));
    tw->Kring_im = calloc(tot, sizeof(float));
    tw->bufH = malloc(tot * sizeof(float)); tw->bufC = malloc(tot * sizeof(float));
    tw->blrH = malloc(tot * sizeof(float)); tw->blrC = malloc(tot * sizeof(float));
    tw->gxH  = malloc(tot * sizeof(float)); tw->gyH  = malloc(tot * sizeof(float));
    tw->gxC  = malloc(tot * sizeof(float)); tw->gyC  = malloc(tot * sizeof(float));

    // Precompute FFT of hollow outer sensory ring (r0 = 18.0 px, w = 3.5 px -> cleanly outside self body!)
    double rsum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N/2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N/2) ? x : x - N;
            float dist = sqrtf((float)(dx*dx + dy*dy));
            float d = (dist - 18.0f) / 3.5f;
            float v = (dist >= 10.0f && dist <= 28.0f) ? expf(-0.5f * d * d) : 0.0f;
            tw->Kring_re[y * N + x] = v;
            rsum += v;
        }
    }
    float invr = (rsum > 1e-12) ? (float)(1.0 / rsum) : 0.0f;
    for (int i = 0; i < tot; i++) tw->Kring_re[i] *= invr;
    DSPSplitComplex kbuf = { tw->Kring_re, tw->Kring_im };
    vDSP_fft2d_zip(tw->w->fft_setup, &kbuf, 1, 0, tw->w->p.log2N, tw->w->p.log2N, FFT_FORWARD);

    // Seed 16 identical clonal blind herbivores (g_pred = 0.0, s_H = 0.0, s_C = 0.0)
    int n_seed = 16;
    for (int i = 0; i < n_seed; i++) {
        int gx = i % 4, gy = i / 4;
        float cx = (gx + 0.5f) * (N / 4.0f) + (rand01(&tw->rng) - 0.5f) * 16.0f;
        float cy = (gy + 0.5f) * (N / 4.0f) + (rand01(&tw->rng) - 0.5f) * 16.0f;
        float ang = rand01(&tw->rng) * 6.2831853f;
        sim_seed_species_creature(tw->w, 0, cx, cy, 5.5f, ang, 0.9f, &tw->rng);
    }
    for (int t = 0; t < 180; t++) sim_step(tw->w);
    tw->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) tw->w->F_foods[0][i] = 1.0f;
    return tw;
}

static void tw_destroy(TrophicWorld *tw) {
    for (int g = 0; g < N_G9; g++) { free(tw->G[g]); free(tw->G_next[g]); }
    for (int c = 0; c < 2; c++) { free(tw->A_bar[c]); free(tw->Fx[c]); free(tw->Fy[c]); }
    free(tw->M_post); free(tw->eat_loss); free(tw->eat_gain); free(tw->eat_in_raw); free(tw->eat_sc_in);
    free(tw->Kring_re); free(tw->Kring_im);
    free(tw->bufH); free(tw->bufC); free(tw->blrH); free(tw->blrC);
    free(tw->gxH); free(tw->gyH); free(tw->gxC); free(tw->gyC);
    sim_destroy(tw->w); free(tw);
}

// 12-neighbor contact disk offsets (1 <= dx^2 + dy^2 <= 4) with Gaussian weights summing to 1
static const int CDX[12] = {-1, 1, 0, 0, -1, -1, 1, 1, -2, 2, 0, 0};
static const int CDY[12] = { 0, 0,-1, 1, -1,  1,-1, 1,  0, 0,-2, 2};
static const float CW[12] = {
    0.11456f, 0.11456f, 0.11456f, 0.11456f,
    0.08914f, 0.08914f, 0.08914f, 0.08914f,
    0.04630f, 0.04630f, 0.04630f, 0.04630f
}; // sum = 4*(0.11456 + 0.08914 + 0.04630) = 1.00000

static void tw_step(TrophicWorld *tw) {
    SimWorld *w = tw->w;
    const SimParams *p = &w->p;
    int N = p->N, tot = N * N, mask = N - 1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    // 1. FFT forward of A[0], A[1]
    for (int c = 0; c < 2; c++) {
        memcpy(w->A_re[c], w->A[c], tot * sizeof(float));
        memset(w->A_im[c], 0, tot * sizeof(float));
        DSPSplitComplex buf = { w->A_re[c], w->A_im[c] };
        vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, p->log2N, p->log2N, FFT_FORWARD);
        memset(w->U[c], 0, tot * sizeof(float));
    }
    for (int k = 0; k < p->K_count; k++) {
        const KernelSpec *ks = &p->kernels[k];
        DSPSplitComplex src = { w->A_re[ks->src], w->A_im[ks->src] };
        DSPSplitComplex ker = { w->K_re[k], w->K_im[k] };
        DSPSplitComplex tmp = { w->tmp_re, w->tmp_im };
        vDSP_zvmul(&src, 1, &ker, 1, &tmp, 1, tot, 1);
        vDSP_fft2d_zip(w->fft_setup, &tmp, 1, 0, p->log2N, p->log2N, FFT_INVERSE);
        float *Ud = w->U[ks->dst];
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
        for (int i = 0; i < tot; i++) {
            float d = w->tmp_re[i] * inv_t - mu;
            Ud[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
        }
    }

    // 2. Outer-ring sensory fields (H_ring and C_ring)
    for (int i = 0; i < tot; i++) {
        float m = w->A[0][i] + w->A[1][i];
        w->M[i] = m;
        float pv = tw->G[0][i];
        tw->bufH[i] = m * (1.0f - pv);
        tw->bufC[i] = m * pv;
    }
    if (tw->sense_gain > 1e-6f) {
        fft_convolve(w, tw->bufH, tw->Kring_re, tw->Kring_im, tw->blrH);
        fft_convolve(w, tw->bufC, tw->Kring_re, tw->Kring_im, tw->blrC);
        sobel_grad(tw->blrH, tw->gxH, tw->gyH, N);
        sobel_grad(tw->blrC, tw->gxC, tw->gyC, N);
    }

    // 3. Flow gradients + outer-ring taxis + steric repulsion
    sobel_grad(w->M, w->gmx, w->gmy, N);
    const SpeciesSpec *sp = &p->species[0];
    float inv_th = 1.0f / sp->theta_A;
    for (int c = 0; c < 2; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = tw->Fx[c], *fy = tw->Fy[c];
        float *gux = w->gx, *guy = w->gy;
        for (int i = 0; i < tot; i++) {
            float r = w->M[i] * inv_th;
            float a = clampf(r * r, 0.0f, 1.0f);
            float sx = 0.0f, sy = 0.0f;
            if (tw->sense_gain > 1e-6f && w->M[i] > 1e-6f) {
                float sH = 2.0f * tw->G[1][i] - 1.0f;
                float sC = 2.0f * tw->G[2][i] - 1.0f;
                sx = tw->sense_gain * (sH * tw->gxH[i] + sC * tw->gxC[i]);
                sy = tw->sense_gain * (sH * tw->gyH[i] + sC * tw->gyC[i]);
                float sl = sqrtf(sx * sx + sy * sy);
                if (sl > 8.0f) { sx *= 8.0f / sl; sy *= 8.0f / sl; }
            }
            float vx = (1.0f - a) * (sp->flow_scale * gux[i] + sx) - a * sp->rep_scale * w->gmx[i];
            float vy = (1.0f - a) * (sp->flow_scale * guy[i] + sy) - a * sp->rep_scale * w->gmy[i];
            float dx = dt * vx, dy = dt * vy;
            float dl = sqrtf(dx * dx + dy * dy);
            if (dl > p->max_disp) { float s = p->max_disp / dl; dx *= s; dy *= s; }
            fx[i] = dx; fy[i] = dy;
        }
    }

    // 4. Exact mass-conserving reintegration tracking + Plantec unbiased MIX_STOCHASTIC genome advection
    for (int c = 0; c < 2; c++) memset(w->A_next[c], 0, tot * sizeof(float));
    memset(tw->M_post, 0, tot * sizeof(float));
    for (int g = 0; g < N_G9; g++) memcpy(tw->G_next[g], tw->G[g], tot * sizeof(float));
    float s_r = p->s_reint;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            for (int c = 0; c < 2; c++) {
                float m = w->A[c][idx];
                if (m <= 1e-8f) continue;
                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + tw->Fx[c][idx], s_r, &ix0, wx, &nx);
                box_w1d((float)y + tw->Fy[c][idx], s_r, &iy0, wy, &ny);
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
                        float new_tot = tw->M_post[tidx] + dm;
                        tw->M_post[tidx] = new_tot;
                        if (rand01(&tw->rng) * new_tot < dm) {
                            for (int g = 0; g < N_G9; g++) tw->G_next[g][tidx] = tw->G[g][idx];
                        }
                    }
                }
            }
        }
    }
    for (int c = 0; c < 2; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    for (int g = 0; g < N_G9; g++) { float *tmp = tw->G[g]; tw->G[g] = tw->G_next[g]; tw->G_next[g] = tmp; }

    // 5. Homeostasis & Food circulation blur (Kc)
    for (int c = 0; c < 2; c++) fft_convolve(w, w->A[c], w->Kc_re, w->Kc_im, tw->A_bar[c]);
    fft_convolve(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);

    // 6. Exact Mass-Conserving Local Contact Predation (r <= 2 px, eps = 0.70, Allee-gated + Holling Type II satiation!)
    memset(tw->eat_loss, 0, tot * sizeof(float));
    memset(tw->eat_gain, 0, tot * sizeof(float));
    if (tw->lambda_eat > 1e-7f) {
        const float allee_p2 = 0.15f * 0.15f;
        memset(tw->eat_in_raw, 0, tot * sizeof(float));
        // Pass A: compute prey-capped raw incoming predator gain per pixel x
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x;
                float My = w->A[0][iy] + w->A[1][iy];
                if (My <= 1e-6f) continue;
                float py = tw->G[0][iy];
                float raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float Mx = w->A[0][ix] + w->A[1][ix];
                    if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = tw->G[0][ix];
                    float dp = px - py;
                    if (dp <= 1e-5f) { raw_j[d] = 0.0f; continue; }
                    float allee_x = (Mx * Mx) / (Mx * Mx + allee_p2);
                    float weapon = dp * (0.20f + 0.80f * px);
                    float j = tw->lambda_eat * dt * CW[d] * Mx * My * weapon * allee_x;
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f;
                for (int d = 0; d < 12; d++) {
                    if (raw_j[d] <= 0.0f) continue;
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    tw->eat_in_raw[ny * N + nx] += tw->pred_eff * raw_j[d] * sc_y;
                }
            }
        }
        // Pass B: Holling Type II stomach satiation scaled by meat-gut specialization p^1.5!
        for (int i = 0; i < tot; i++) {
            float inr = tw->eat_in_raw[i];
            if (inr > 1e-10f) {
                float px = tw->G[0][i];
                float gut = powf(fmaxf(px, 0.05f), 1.5f);
                float cap = tw->pred_sat * gut * dt * (w->A[0][i] + w->A[1][i]);
                tw->eat_sc_in[i] = (inr > cap) ? (cap / inr) : 1.0f;
            } else {
                tw->eat_sc_in[i] = 1.0f;
            }
        }
        // Pass C: exact mass-conserving flux application (sum gain / sum loss == 0.700000!)
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int iy = y * N + x;
                float My = w->A[0][iy] + w->A[1][iy];
                if (My <= 1e-6f) continue;
                float py = tw->G[0][iy];
                float raw_j[12], raw_sum = 0.0f;
                for (int d = 0; d < 12; d++) {
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float Mx = w->A[0][ix] + w->A[1][ix];
                    if (Mx <= 1e-6f) { raw_j[d] = 0.0f; continue; }
                    float px = tw->G[0][ix];
                    float dp = px - py;
                    if (dp <= 1e-5f) { raw_j[d] = 0.0f; continue; }
                    float allee_x = (Mx * Mx) / (Mx * Mx + allee_p2);
                    float weapon = dp * (0.20f + 0.80f * px);
                    float j = tw->lambda_eat * dt * CW[d] * Mx * My * weapon * allee_x;
                    raw_j[d] = j; raw_sum += j;
                }
                if (raw_sum <= 1e-10f) continue;
                float sc_y = (raw_sum > 0.45f * My) ? (0.45f * My / raw_sum) : 1.0f;
                float loss_y = 0.0f;
                for (int d = 0; d < 12; d++) {
                    if (raw_j[d] <= 0.0f) continue;
                    int nx = (x + CDX[d]) & mask, ny = (y + CDY[d]) & mask;
                    int ix = ny * N + nx;
                    float jf = raw_j[d] * sc_y * tw->eat_sc_in[ix];
                    loss_y += jf;
                    float g = tw->pred_eff * jf;
                    tw->eat_gain[ix] += g;
                    tw->audit_gain += g;
                }
                tw->eat_loss[iy] = loss_y;
                tw->audit_loss += loss_y;
            }
        }
    }

    // 7. Grazing (convex (1-p)^alpha tradeoff) + Identical Basal Decay + Apply Contact Digestion
    float m0sq = p->allee_M0 * p->allee_M0;
    float *F0 = w->F_foods[0], *Fnext = w->F_foods_next[0];
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x;
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float a0 = w->A[0][i], a1 = w->A[1][i];
            float M = a0 + a1;
            float pv = tw->G[0][i];
            float g_eff = powf(fmaxf(0.0f, 1.0f - pv), tw->graze_alpha);

            if (M > 1e-8f) {
                float allee = (M * M) / (M * M + m0sq);
                float g_rate = sp->meta_gain * g_eff * w->F_eff[0][i] * allee;
                float b0 = fmaxf(tw->A_bar[0][i], 1e-4f), b1 = fmaxf(tw->A_bar[1][i], 1e-4f);
                float h0 = powf(b1 / b0, p->homeo_power);
                float h1 = powf(b0 / b1, p->homeo_power);
                float n0 = a0 * (1.0f + dt * (g_rate * h0 - sp->meta_decay));
                float n1 = a1 * (1.0f + dt * (g_rate * h1 - sp->meta_decay));

                // Apply exact contact predation loss (proportional) and gain (homeostasis-balanced!)
                float loss = tw->eat_loss[i];
                if (loss > 0.0f) {
                    float keep = fmaxf(0.0f, 1.0f - loss / M);
                    n0 *= keep; n1 *= keep;
                }
                float gain = tw->eat_gain[i];
                if (gain > 0.0f) {
                    float w0 = a0 * h0 + 1e-7f, w1 = a1 * h1 + 1e-7f;
                    float ws = w0 + w1;
                    n0 += gain * (w0 / ws);
                    n1 += gain * (w1 / ws);
                }

                n0 = fmaxf(0.0f, n0); n1 = fmaxf(0.0f, n1);
                if (n0 + n1 > p->max_local_mass) {
                    float sc = p->max_local_mass / (n0 + n1);
                    n0 *= sc; n1 *= sc;
                }
                w->A[0][i] = n0; w->A[1][i] = n1;
            } else {
                w->A[0][i] = 0.0f; w->A[1][i] = 0.0f;
            }

            float f = F0[i];
            float lap = F0[ym*N + x] + F0[yp*N + x] + F0[y*N + xm] + F0[y*N + xp] - 4.0f * f;
            float uptake = p->food_uptake * g_eff * M * f;
            Fnext[i] = clampf(f + dt * (p->food_regen * (1.0f - f) - uptake + p->food_diff * lap), 0.0f, 1.0f);
        }
    }
    w->F_foods[0] = Fnext; w->F_foods_next[0] = F0; w->F_food = Fnext;

    // 8. Identical Body-Scale Mutation Bursts across ALL 5 genes (including neutral controls!)
    if (rand01(&tw->rng) < tw->mut_prob) {
        int cx = (int)(rand01(&tw->rng) * N), cy = (int)(rand01(&tw->rng) * N);
        if (w->A[0][cy * N + cx] + w->A[1][cy * N + cx] > 0.08f) {
            float dg[N_G9];
            for (int g = 0; g < N_G9; g++) dg[g] = randn(&tw->rng) * tw->mut_sigma;
            int ir = (int)ceilf(tw->mut_rad);
            float r2 = tw->mut_rad * tw->mut_rad;
            for (int dy = -ir; dy <= ir; dy++) {
                int ty = (cy + dy) & mask;
                for (int dx = -ir; dx <= ir; dx++) {
                    if (dx*dx + dy*dy > r2) continue;
                    int idx = ty * N + ((cx + dx) & mask);
                    if (w->A[0][idx] + w->A[1][idx] > 1e-4f) {
                        for (int g = 0; g < N_G9; g++) tw->G[g][idx] = reflect01(tw->G[g][idx] + dg[g]);
                    }
                }
            }
        }
    }
    w->step_count++;
}

typedef struct {
    float mass, food;
    int n_bodies;
    float mean_speed;
    float mean_p, mean_n0, mean_nm;
    float frac_herb, frac_mid, frac_carn; // p<0.25, 0.30<=p<=0.60, p>0.65
    float sH_herb, sC_herb, sH_carn, sC_carn;
    float sH_all, sC_all;
    float n0_high; // fraction of neutral_0 > 0.65
} TrophicStats;

static void tw_analyze(TrophicWorld *tw, TrophicStats *st, bool upd_prev) {
    SimWorld *w = tw->w;
    int N = w->p.N, tot = N * N;
    memset(st, 0, sizeof(*st));
    FrameTelemetry ft; sim_analyze(w, 0.15f, 15.0f, &ft, upd_prev);
    st->n_bodies = ft.count;
    st->mean_speed = ft.mean_speed;

    double msum = 0, fsum = 0, psum = 0, n0sum = 0, nmsum = 0;
    double mh = 0, mm = 0, mc = 0, n0hi = 0;
    double sH_h = 0, sC_h = 0, sH_c = 0, sC_c = 0, sH_a = 0, sC_a = 0;
    for (int i = 0; i < tot; i++) {
        fsum += w->F_foods[0][i];
        float m = w->A[0][i] + w->A[1][i];
        if (m <= 1e-5f) continue;
        float pv = tw->G[0][i];
        float sH = 2.0f * tw->G[1][i] - 1.0f;
        float sC = 2.0f * tw->G[2][i] - 1.0f;
        msum += m; psum += m * pv; n0sum += m * tw->G[3][i]; nmsum += m * tw->G[4][i];
        sH_a += m * sH; sC_a += m * sC;
        if (tw->G[3][i] > 0.65f) n0hi += m;
        if (pv < 0.25f) { mh += m; sH_h += m * sH; sC_h += m * sC; }
        else if (pv >= 0.30f && pv <= 0.60f) { mm += m; }
        else if (pv > 0.65f) { mc += m; sH_c += m * sH; sC_c += m * sC; }
    }
    st->mass = (float)msum;
    st->food = (float)(fsum / tot);
    if (msum > 1e-6) {
        st->mean_p  = (float)(psum / msum);
        st->mean_n0 = (float)(n0sum / msum);
        st->mean_nm = (float)(nmsum / msum);
        st->frac_herb = (float)(mh / msum);
        st->frac_mid  = (float)(mm / msum);
        st->frac_carn = (float)(mc / msum);
        st->n0_high   = (float)(n0hi / msum);
        st->sH_all = (float)(sH_a / msum);
        st->sC_all = (float)(sC_a / msum);
    }
    if (mh > 1e-6) { st->sH_herb = (float)(sH_h / mh); st->sC_herb = (float)(sC_h / mh); }
    if (mc > 1e-6) { st->sH_carn = (float)(sH_c / mc); st->sC_carn = (float)(sC_c / mc); }
}

static void tw_write_ppm(const TrophicWorld *tw, const char *path) {
    const SimWorld *w = tw->w;
    int N = w->p.N;
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    for (int i = 0; i < N * N; i++) {
        float f = clampf(w->F_foods[0][i], 0.0f, 1.0f);
        float a0 = w->A[0][i], a1 = w->A[1][i], m = a0 + a1;
        float pv = tw->G[0][i];
        // Background dark ocean + teal plankton
        float r = 0.02f + 0.03f * f;
        float g = 0.04f + 0.14f * f;
        float b = 0.07f + 0.16f * f;
        if (m > 0.01f) {
            float e0 = 1.0f - expf(-1.25f * a0);
            float e1 = 1.0f - expf(-1.25f * a1);
            // Smooth colormap by trophic level:
            //   p = 0 (Herbivore): Emerald-Cyan body + Gold core
            //   p = 0.5 (Omnivore): Amber-Orange
            //   p = 1 (Carnivore): Crimson-Magenta predator!
            float hr = 0.15f * e0 + 0.95f * e1, hg = 0.95f * e0 + 0.85f * e1, hb = 0.72f * e0 + 0.25f * e1;
            float cr = 1.00f * e0 + 0.95f * e1, cg = 0.15f * e0 + 0.35f * e1, cb = 0.38f * e0 + 0.95f * e1;
            float t = clampf(pv, 0.0f, 1.0f);
            r = fminf(1.0f, r + (1.0f - t) * hr + t * cr);
            g = fminf(1.0f, g + (1.0f - t) * hg + t * cg);
            b = fminf(1.0f, b + (1.0f - t) * hb + t * cb);
        }
        unsigned char rgb[3] = {
            (unsigned char)(clampf(r, 0.0f, 1.0f) * 255.0f),
            (unsigned char)(clampf(g, 0.0f, 1.0f) * 255.0f),
            (unsigned char)(clampf(b, 0.0f, 1.0f) * 255.0f)
        };
        fwrite(rgb, 1, 3, fp);
    }
    fclose(fp);
}

typedef struct {
    const char *label;
    float lambda_eat, graze_alpha, sense_gain;
    unsigned int seed;
    int steps;
    const char *ppm_path;
    TrophicStats final_st;
    double audit_ratio;
    double audit_loss;
} RunJob;

static void *run_job_thread(void *arg) {
    RunJob *j = (RunJob *)arg;
    TrophicWorld *tw = tw_create(256, j->lambda_eat, j->graze_alpha, j->sense_gain, j->seed);
    TrophicStats st;
    for (int s = 1; s <= j->steps; s++) {
        tw_step(tw);
        if (s % 2500 == 0 || s == j->steps) {
            tw_analyze(tw, &st, true);
            printf("  [%s] t=%5d | M=%6.0f N=%2d spd=%.2f F=%.2f | p=%.3f (neut0=%.3f) | H=%.0f%% Mid=%.0f%% C=%.0f%% | sH(H/C)=%+.2f/%+.2f sC(H/C)=%+.2f/%+.2f\n",
                   j->label, s, st.mass, st.n_bodies, st.mean_speed, st.food,
                   st.mean_p, st.mean_n0,
                   100.0f*st.frac_herb, 100.0f*st.frac_mid, 100.0f*st.frac_carn,
                   st.sH_herb, st.sH_carn, st.sC_herb, st.sC_carn);
            fflush(stdout);
        } else if (s % 2500 == 2490) {
            tw_analyze(tw, &st, true); // prime speed prev positions
        }
    }
    j->final_st = st;
    j->audit_loss = tw->audit_loss;
    j->audit_ratio = (tw->audit_loss > 1e-6) ? (tw->audit_gain / tw->audit_loss) : 0.0;
    if (j->ppm_path) tw_write_ppm(tw, j->ppm_path);
    tw_destroy(tw);
    return NULL;
}

int main(int argc, char **argv) {
    int mode = (argc > 1) ? atoi(argv[1]) : 0;
    if (mode == 0) {
        // Quick 2-thread pilot v5 (10,000 steps): symmetric gut tradeoff (plankton=(1-p)^2.4, meat_cap=0.095*p^1.5)
        printf("=== EXP 9 PILOT v5 (symmetric gut cap=0.095*p^1.5, decay=0.0075, alpha=2.4, 2 threads, 10000 steps) ===\n");
        RunJob jobs[2] = {
            {"PILOT_L1.0", 1.00f, 2.4f, 2.2f, 901, 10000, NULL, {0}, 0, 0},
            {"PILOT_L1.6", 1.60f, 2.4f, 2.2f, 902, 10000, NULL, {0}, 0, 0}
        };
        pthread_t th[2];
        for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_job_thread, &jobs[i]);
        for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);
        for (int i = 0; i < 2; i++) {
            printf("SUMMARY [%s]: audit_eff=%.6f (loss=%.1f) | p=%.3f vs neut0=%.3f | H=%.1f%% Mid=%.1f%% C=%.1f%%\n",
                   jobs[i].label, jobs[i].audit_ratio, jobs[i].audit_loss,
                   jobs[i].final_st.mean_p, jobs[i].final_st.mean_n0,
                   100*jobs[i].final_st.frac_herb, 100*jobs[i].final_st.frac_mid, 100*jobs[i].final_st.frac_carn);
        }
    } else {
        float lam = (argc > 2) ? (float)atof(argv[2]) : 1.80f;
        float alp = (argc > 3) ? (float)atof(argv[3]) : 1.60f;
        int steps = (argc > 4) ? atoi(argv[4]) : 20000;
        printf("=== EXP 9 FULL SUITE (lambda=%.2f, alpha=%.2f, steps=%d, max 3 threads) ===\n", lam, alp, steps);
        RunJob jobs[5] = {
            {"TREAT_S1", lam,   alp, 2.2f, 9101, steps, "results/exp9_treat_s1.ppm", {0}, 0, 0},
            {"TREAT_S2", lam,   alp, 2.2f, 9102, steps, "results/exp9_treat_s2.ppm", {0}, 0, 0},
            {"TREAT_S3", lam,   alp, 2.2f, 9103, steps, "results/exp9_treat_s3.ppm", {0}, 0, 0},
            {"CTRL_S1",  0.00f, alp, 2.2f, 9201, steps, "results/exp9_ctrl_s1.ppm",  {0}, 0, 0},
            {"CTRL_S2",  0.00f, alp, 2.2f, 9202, steps, NULL,                        {0}, 0, 0}
        };
        // Batch 1: 3 treatment seeds (3 threads max!)
        pthread_t th[3];
        for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, run_job_thread, &jobs[i]);
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
        // Batch 2: 2 control seeds (2 threads!)
        for (int i = 0; i < 2; i++) pthread_create(&th[i], NULL, run_job_thread, &jobs[3+i]);
        for (int i = 0; i < 2; i++) pthread_join(th[i], NULL);

        printf("\n=== EXP 9 FINAL SUMMARY ===\n");
        for (int i = 0; i < 5; i++) {
            TrophicStats *s = &jobs[i].final_st;
            printf("%-10s | eff=%.6f | M=%5.0f N=%2d spd=%.2f | p=%.3f (neut0=%.3f) | H=%4.1f%% Mid=%4.1f%% C=%4.1f%% | sH(H/C)=%+.2f/%+.2f sC(H/C)=%+.2f/%+.2f\n",
                   jobs[i].label, jobs[i].audit_ratio, s->mass, s->n_bodies, s->mean_speed,
                   s->mean_p, s->mean_n0,
                   100*s->frac_herb, 100*s->frac_mid, 100*s->frac_carn,
                   s->sH_herb, s->sH_carn, s->sC_herb, s->sC_carn);
        }
    }
    return 0;
}
