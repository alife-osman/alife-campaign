#include "evo_core.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float rand01(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}

static inline float randn(unsigned int *s) {
    float u1 = rand01(s) + 1e-7f;
    float u2 = rand01(s);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void *alloc_f32(size_t n) {
    void *p = aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

static void compute_sobel_grad(const float *f, float *gx, float *gy, int N) {
    int mask = N - 1;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = f + ym * N, *r0 = f + y * N, *rp = f + yp * N;
        float *ogx = gx + y * N, *ogy = gy + y * N;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            ogx[x] = ((rm[xp] + 2.0f * r0[xp] + rp[xp]) - (rm[xm] + 2.0f * r0[xm] + rp[xm])) * 0.125f;
            ogy[x] = ((rp[xm] + 2.0f * rp[x]  + rp[xp]) - (rm[xm] + 2.0f * rm[x]  + rm[xp])) * 0.125f;
        }
    }
}

static inline void box_weights_1d(float p, float s, int *j0, float w[5], int *count) {
    int c = (int)floorf(p + 0.5f);
    int r = (int)ceilf(s + 0.5f);
    if (r > 2) r = 2;
    *j0 = c - r;
    int n = 2 * r + 1;
    *count = n;
    float lo = p - s, hi = p + s, inv_w = 1.0f / (2.0f * s);
    for (int k = 0; k < n; k++) {
        int j = c - r + k;
        float ov = fminf(hi, (float)j + 0.5f) - fmaxf(lo, (float)j - 0.5f);
        w[k] = ov > 0.0f ? ov * inv_w : 0.0f;
    }
}

static void blur_field_kc(SimWorld *w, const float *src, float *dst) {
    int total = w->p.N * w->p.N;
    float inv_tot = 1.0f / (float)total;
    memcpy(w->tmp_re, src, total * sizeof(float));
    memset(w->tmp_im, 0, total * sizeof(float));
    DSPSplitComplex buf = { w->tmp_re, w->tmp_im };
    DSPSplitComplex kcbuf = { w->Kc_re, w->Kc_im };
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    vDSP_zvmul(&buf, 1, &kcbuf, 1, &buf, 1, total, 1);
    vDSP_fft2d_zip(w->fft_setup, &buf, 1, 0, w->p.log2N, w->p.log2N, FFT_INVERSE);
    for (int i = 0; i < total; i++) {
        float v = w->tmp_re[i] * inv_tot;
        dst[i] = v > 0.0f ? v : 0.0f;
    }
}

EvoWorld *evo_create(const EvoParams *ep, unsigned int seed) {
    EvoWorld *ew = calloc(1, sizeof(EvoWorld));
    ew->ep = *ep;
    ew->w = sim_create(&ep->base);
    ew->rng = seed ? seed : 1337u;
    int total = ep->base.N * ep->base.N;
    for (int g = 0; g < MAX_GENES; g++) {
        ew->G[g] = alloc_f32(total);
        ew->G_next[g] = alloc_f32(total);
    }
    ew->M_prev = alloc_f32(total);
    ew->M_post = alloc_f32(total);
    return ew;
}

void evo_destroy(EvoWorld *ew) {
    if (!ew) return;
    sim_destroy(ew->w);
    for (int g = 0; g < MAX_GENES; g++) {
        free(ew->G[g]);
        free(ew->G_next[g]);
    }
    free(ew->M_prev);
    free(ew->M_post);
    free(ew);
}

void evo_seed_ancestor(EvoWorld *ew, int count, float init_g0, float init_g1, float init_g2) {
    SimWorld *w = ew->w;
    int N = w->p.N;
    int total = N * N;
    sim_clear(w);

    // Initialize entire genome field to exact clonal ancestor values
    for (int i = 0; i < total; i++) {
        ew->G[0][i] = init_g0;
        ew->G[1][i] = init_g1;
        ew->G[2][i] = init_g2;
        ew->G[3][i] = 0.5f;
        ew->G[4][i] = 0.5f;
    }

    int cols = (int)ceilf(sqrtf((float)count));
    int rows = (count + cols - 1) / cols;
    for (int i = 0; i < count; i++) {
        float cx = ((i % cols) + 0.5f) * ((float)N / cols) + (rand01(&ew->rng) - 0.5f) * 16.0f;
        float cy = ((i / cols) + 0.5f) * ((float)N / rows) + (rand01(&ew->rng) - 0.5f) * 16.0f;
        float ang = rand01(&ew->rng) * 6.2831853f;
        sim_seed_dipole_creature(w, cx, cy, 5.5f, ang, 0.9f, &ew->rng);
    }
}

void evo_step(EvoWorld *ew) {
    SimWorld *w = ew->w;
    int N = w->p.N, mask = N - 1, total = N * N, C = w->p.C;
    float dt = w->p.dt;
    float inv_total = 1.0f / (float)total;

    // 1. Compute affinities U[c] via FFT convolutions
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
        float mu = ks->mu, inv_2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
        float *dstU = w->U[ks->dst], *conv = w->tmp_re;
        if (ew->ep.evolve_morph) {
            float h0 = ew->ep.morph_h0[k], dh = ew->ep.morph_h1[k] - h0;
            const float *G0 = ew->G[0];
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_total - mu;
                float h_eff = h0 + dh * G0[i];
                dstU[i] += h_eff * (2.0f * expf(-d * d * inv_2s2) - 1.0f);
            }
        } else {
            for (int i = 0; i < total; i++) {
                float d = conv[i] * inv_total - mu;
                dstU[i] += h * (2.0f * expf(-d * d * inv_2s2) - 1.0f);
            }
        }
    }

    // 2. Total local mass M and steric gradient
    memset(w->M, 0, total * sizeof(float));
    for (int c = 0; c < C; c++) {
        const float *Ac = w->A[c];
        for (int i = 0; i < total; i++) w->M[i] += Ac[i];
    }
    compute_sobel_grad(w->M, w->gmx, w->gmy, N);

    // 3. Conservative Reintegration Tracking of BOTH Matter A[c] AND Genomes G[0..2]!
    //    Uses local flow_scale/rep_scale/theta_A modulated by Gene 0 if evolve_drive or evolve_morph is enabled!
    float base_th = w->p.theta_A > 1e-5f ? w->p.theta_A : 1.0f;
    float inv_th = 1.0f / base_th;
    float base_fscale = w->p.flow_scale > 1e-5f ? w->p.flow_scale : 22.5f;
    float inv_base_fscale = 1.0f / base_fscale;
    float base_rscale = w->p.rep_scale;
    float s_reint = w->p.s_reint;
    float max_disp = w->p.max_disp > 0.0f ? w->p.max_disp : 1.6f;
    bool ev_drv = ew->ep.evolve_drive;
    bool drv_srep = ew->ep.drive_scale_rep;
    bool ev_morph = ew->ep.evolve_morph;
    float fmin = ew->ep.drive_flow_min, fspan = ew->ep.drive_flow_max - ew->ep.drive_flow_min;
    float m_th0 = ew->ep.morph_theta0, m_dth = ew->ep.morph_theta1 - m_th0;
    float m_r0  = ew->ep.morph_rep0,   m_dr  = ew->ep.morph_rep1 - m_r0;
    float m_f0  = ew->ep.morph_flow0,  m_df  = ew->ep.morph_flow1 - m_f0;

    memset(ew->M_post, 0, total * sizeof(float));
    memset(ew->M_prev, 0, total * sizeof(float)); // tracks max incoming dm for MIX_WTA
    for (int g = 0; g < MAX_GENES; g++) memset(ew->G_next[g], 0, total * sizeof(float));
    MixMode mm = ew->ep.mix_mode;

    // Exact Long-Range Allorecognition Field (4-FFT exact expansion of K_circ * (M * ||k_y - k_x||^2)):
    //   Zero force between identical/clonal pixels (exact algebraic cancellation!);
    //   Smooth magnetic deflection at sigma=9px range BEFORE non-self bodies ever overlap!
    float allo_rep = ew->ep.allo_rep;
    float *allo_fx = NULL, *allo_fy = NULL;
    if (allo_rep > 0.0f) {
        allo_fx = calloc(total, sizeof(float));
        allo_fy = calloc(total, sizeof(float));
        float *buf = malloc(total * sizeof(float));
        float *blr = malloc(total * sizeof(float));
        float *gx0 = malloc(total * sizeof(float)), *gy0 = malloc(total * sizeof(float));
        const float *M_f = w->M, *K0 = ew->G[3], *K1 = ew->G[4];

        // Term 0: +(k0^2 + k1^2) * grad(K * M)
        blur_field_kc(w, M_f, blr);
        compute_sobel_grad(blr, gx0, gy0, N);
        for (int i = 0; i < total; i++) {
            float k2 = K0[i] * K0[i] + K1[i] * K1[i];
            allo_fx[i] += k2 * gx0[i];
            allo_fy[i] += k2 * gy0[i];
        }
        // Term 1: -2 * k0 * grad(K * (M * k0))
        for (int i = 0; i < total; i++) buf[i] = M_f[i] * K0[i];
        blur_field_kc(w, buf, blr);
        compute_sobel_grad(blr, gx0, gy0, N);
        for (int i = 0; i < total; i++) {
            float c1 = -2.0f * K0[i];
            allo_fx[i] += c1 * gx0[i];
            allo_fy[i] += c1 * gy0[i];
        }
        // Term 2: -2 * k1 * grad(K * (M * k1))
        for (int i = 0; i < total; i++) buf[i] = M_f[i] * K1[i];
        blur_field_kc(w, buf, blr);
        compute_sobel_grad(blr, gx0, gy0, N);
        for (int i = 0; i < total; i++) {
            float c2 = -2.0f * K1[i];
            allo_fx[i] += c2 * gx0[i];
            allo_fy[i] += c2 * gy0[i];
        }
        // Term 3: +grad(K * (M * (k0^2 + k1^2)))
        for (int i = 0; i < total; i++) buf[i] = M_f[i] * (K0[i] * K0[i] + K1[i] * K1[i]);
        blur_field_kc(w, buf, blr);
        compute_sobel_grad(blr, gx0, gy0, N);
        for (int i = 0; i < total; i++) {
            allo_fx[i] += gx0[i];
            allo_fy[i] += gy0[i];
        }
        free(buf); free(blr); free(gx0); free(gy0);
    }

    for (int c = 0; c < C; c++) {
        compute_sobel_grad(w->U[c], w->gx, w->gy, N);
        memset(w->A_next[c], 0, total * sizeof(float));

        const float *Ac = w->A[c];
        float *An = w->A_next[c];

        for (int y = 0; y < N; y++) {
            int row = y * N;
            for (int x = 0; x < N; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float g0 = ew->G[0][idx], g1 = ew->G[1][idx], g2 = ew->G[2][idx];
                float g3 = ew->G[3][idx], g4 = ew->G[4][idx];
                float fscale = base_fscale;
                float rscale = base_rscale;
                float inv_th_loc = inv_th;
                if (ev_morph) {
                    fscale = m_f0 + m_df * g0;
                    rscale = m_r0 + m_dr * g0;
                    float th = m_th0 + m_dth * g0;
                    inv_th_loc = 1.0f / (th > 0.2f ? th : 0.2f);
                } else if (ev_drv) {
                    fscale = fmin + fspan * g0;
                    if (drv_srep) rscale = base_rscale * (fscale * inv_base_fscale);
                }
                float r = w->M[idx] * inv_th_loc;
                float alpha = r >= 1.0f ? 1.0f : (r * r);
                float fx = (1.0f - alpha) * fscale * w->gx[idx] - alpha * rscale * w->gmx[idx];
                float fy = (1.0f - alpha) * fscale * w->gy[idx] - alpha * rscale * w->gmy[idx];

                if (allo_rep > 0.0f) {
                    fx -= allo_rep * allo_fx[idx];
                    fy -= allo_rep * allo_fy[idx];
                }

                float dx = dt * fx, dy = dt * fy;
                float d2 = dx * dx + dy * dy;
                if (d2 > max_disp * max_disp) {
                    float sc = max_disp / sqrtf(d2);
                    dx *= sc; dy *= sc;
                }

                float px = (float)x + dx, py = (float)y + dy;
                int ix0, iy0, nx, ny;
                float wx[5], wy[5];
                box_weights_1d(px, s_reint, &ix0, wx, &nx);
                box_weights_1d(py, s_reint, &iy0, wy, &ny);

                for (int ky = 0; ky < ny; ky++) {
                    float wyk = wy[ky];
                    if (wyk <= 0.0f) continue;
                    int ty = (iy0 + ky) & mask;
                    int trow = ty * N;
                    float m_wy = m_cell * wyk;
                    for (int kx = 0; kx < nx; kx++) {
                        float wxk = wx[kx];
                        if (wxk <= 0.0f) continue;
                        int tx = (ix0 + kx) & mask;
                        int tidx = trow + tx;
                        float dm = m_wy * wxk;
                        An[tidx] += dm;
                        ew->M_post[tidx] += dm;
                        if (mm == MIX_AVERAGE) {
                            ew->G_next[0][tidx] += dm * g0;
                            ew->G_next[1][tidx] += dm * g1;
                            ew->G_next[2][tidx] += dm * g2;
                            ew->G_next[3][tidx] += dm * g3;
                            ew->G_next[4][tidx] += dm * g4;
                        } else if (mm == MIX_WTA) {
                            if (dm > ew->M_prev[tidx]) {
                                ew->M_prev[tidx] = dm;
                                ew->G_next[0][tidx] = g0;
                                ew->G_next[1][tidx] = g1;
                                ew->G_next[2][tidx] = g2;
                                ew->G_next[3][tidx] = g3;
                                ew->G_next[4][tidx] = g4;
                            }
                        } else { // MIX_STOCHASTIC: exact Plantec et al. (2023) weighted reservoir sampling!
                            if (rand01(&ew->rng) * ew->M_post[tidx] < dm) {
                                ew->G_next[0][tidx] = g0;
                                ew->G_next[1][tidx] = g1;
                                ew->G_next[2][tidx] = g2;
                                ew->G_next[3][tidx] = g3;
                                ew->G_next[4][tidx] = g4;
                            }
                        }
                    }
                }
            }
        }
    }

    if (allo_fx) { free(allo_fx); free(allo_fy); }

    for (int c = 0; c < C; c++) {
        float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp;
    }

    // Recover advected genomes according to active mix_mode
    for (int i = 0; i < total; i++) {
        float mp = ew->M_post[i];
        if (mp <= 1e-6f) continue;
        if (mm == MIX_AVERAGE) {
            float inv_mp = 1.0f / mp;
            for (int g = 0; g < MAX_GENES; g++)
                ew->G[g][i] = clampf(ew->G_next[g][i] * inv_mp, 0.0f, 1.0f);
        } else {
            for (int g = 0; g < MAX_GENES; g++)
                ew->G[g][i] = clampf(ew->G_next[g][i], 0.0f, 1.0f);
        }
    }

    // 4. Grazing Ecology with Genome-Dependent Metabolism & Diet + Homeostasis!
    if (w->p.enable_food) {
        int n_fd = w->p.n_foods > 0 ? w->p.n_foods : 1;
        for (int f = 0; f < n_fd; f++) {
            blur_field_kc(w, w->F_foods[f], w->F_eff[f]);
            for (int i = 0; i < total; i++) w->F_eff[f][i] = clampf(w->F_eff[f][i], 0.0f, 1.0f);
        }
        // Blur channels for body-scale stoichiometric homeostasis
        for (int c = 0; c < C; c++) blur_field_kc(w, w->A[c], w->A_re[c]);
        memset(w->M_sp_bar[0], 0, total * sizeof(float));
        for (int c = 0; c < C; c++)
            for (int i = 0; i < total; i++) w->M_sp_bar[0][i] += w->A_re[c][i];

        float eta = w->p.meta_gain;
        float base_decay = w->p.meta_decay;
        float drive_cost = ew->ep.evolve_drive ? ew->ep.drive_cost : 0.0f;
        bool ev_niche = ew->ep.evolve_niche;
        float n_alpha = ew->ep.niche_alpha > 0.1f ? ew->ep.niche_alpha : 1.6f;
        float m0_sq = w->p.allee_M0 * w->p.allee_M0;
        float hp = w->p.homeo_power;
        float inv_C = 1.0f / (float)C;
        float mmax = w->p.max_local_mass > 0.0f ? w->p.max_local_mass : 6.0f;

        // Precompute per-pixel diet weights (d0, d1) and net food uptake
        float *up0 = w->gx; // scratch
        float *up1 = w->gy; // scratch
        float kappa = w->p.food_uptake;

        for (int i = 0; i < total; i++) {
            float m = ew->M_post[i];
            if (m <= 1e-7f) {
                for (int c = 0; c < C; c++) w->A[c][i] = 0.0f;
                up0[i] = 0.0f; up1[i] = 0.0f;
                continue;
            }
            float g0 = ew->G[0][i];
            float g1 = ew->G[1][i];

            float d0 = 1.0f, d1 = 0.0f;
            if (ev_niche && n_fd >= 2) {
                d0 = powf(fmaxf(0.0f, 1.0f - g1), n_alpha);
                d1 = powf(fmaxf(0.0f, g1), n_alpha);
            } else if (n_fd >= 2) {
                d0 = 0.5f; d1 = 0.5f;
            }

            float f_energy = d0 * w->F_eff[0][i] + (n_fd >= 2 ? d1 * w->F_eff[1][i] : 0.0f);
            float gate = (m0_sq > 0.0f) ? (m * m / (m * m + m0_sq)) : 1.0f;
            float decay = base_decay + drive_cost * (g0 * g0);
            float mb = w->M_sp_bar[0][i];

            for (int c = 0; c < C; c++) {
                float a = w->A[c][i];
                float h = 1.0f;
                if (hp > 0.0f && mb > 1e-6f) {
                    float ratio = (mb * inv_C) / (w->A_re[c][i] + 0.05f * mb);
                    h = powf(clampf(ratio, 0.1f, 2.5f), hp);
                }
                float next_a = a + dt * (eta * f_energy * gate * h * a - decay * a);
                if (next_a < 1e-6f) next_a = 0.0f;
                if (next_a > mmax) next_a = mmax;
                w->A[c][i] = next_a;
            }
            up0[i] = kappa * d0 * m;
            up1[i] = kappa * d1 * m;
        }

        // Update food fields
        float D_F = w->p.food_diff;
        for (int f = 0; f < n_fd; f++) {
            float r_F = w->p.food_regen_per[f] > 0.0f ? w->p.food_regen_per[f] : w->p.food_regen;
            const float *F = w->F_foods[f];
            float *Fn = w->F_foods_next[f];
            const float *up = (f == 0) ? up0 : up1;
            for (int y = 0; y < N; y++) {
                int ym = (y - 1) & mask, yp = (y + 1) & mask;
                for (int x = 0; x < N; x++) {
                    int xm = (x - 1) & mask, xp = (x + 1) & mask;
                    int idx = y * N + x;
                    float fv = F[idx];
                    float lap = F[ym * N + x] + F[yp * N + x] + F[y * N + xm] + F[y * N + xp] - 4.0f * fv;
                    Fn[idx] = clampf(fv + dt * (r_F * (1.0f - fv) + D_F * lap - up[idx] * fv), 0.0f, 1.0f);
                }
            }
            float *tmp = w->F_foods[f]; w->F_foods[f] = w->F_foods_next[f]; w->F_foods_next[f] = tmp;
        }
        w->F_food = w->F_foods[0];

        // 5. Growth-Gated Spatially Coherent Heritable Mutation!
        //    Applied with IDENTICAL distribution to ALL genes (including neutral gene 2!).
        //    Only triggers on living cells (M > 0.25) so variation arises strictly inside growing organisms!
        if (ew->ep.mut_prob > 0.0f && ew->ep.mut_sigma > 0.0f) {
            // Expected events per step = mut_prob (can be e.g. 0.15 -> ~1 organism-patch mutation every 6-7 steps)
            int n_try = (int)floorf(ew->ep.mut_prob) + (rand01(&ew->rng) < (ew->ep.mut_prob - floorf(ew->ep.mut_prob)) ? 1 : 0);
            int rad = (int)ceilf(ew->ep.mut_radius > 1.0f ? ew->ep.mut_radius : 8.0f);
            float r2max = (float)(rad * rad);
            for (int m_i = 0; m_i < n_try; m_i++) {
                int cx = (int)(rand01(&ew->rng) * N) & mask;
                int cy = (int)(rand01(&ew->rng) * N) & mask;
                // Only mutate if landing on living biomass!
                if (ew->M_post[cy * N + cx] < 0.25f) continue;

                // Identical zero-mean Gaussian perturbation for genes 0..2; MHC tags 3..4 use allo_mut_sigma
                float dg[MAX_GENES];
                float a_sig = ew->ep.allo_mut_sigma > 0.0f ? ew->ep.allo_mut_sigma : ew->ep.mut_sigma;
                for (int g = 0; g < 3; g++) dg[g] = randn(&ew->rng) * ew->ep.mut_sigma;
                for (int g = 3; g < MAX_GENES; g++) dg[g] = randn(&ew->rng) * a_sig;

                for (int dy = -rad; dy <= rad; dy++) {
                    int ty = (cy + dy) & mask;
                    for (int dx = -rad; dx <= rad; dx++) {
                        if ((float)(dx * dx + dy * dy) > r2max) continue;
                        int tx = (cx + dx) & mask;
                        int tidx = ty * N + tx;
                        if (ew->M_post[tidx] <= 0.02f) continue;
                        for (int g = 0; g < MAX_GENES; g++) {
                            float v = ew->G[g][tidx] + dg[g];
                            // Reflective boundaries at 0 and 1 so neutral drift has ZERO edge-accumulation bias!
                            if (v < 0.0f) v = -v;
                            if (v > 1.0f) v = 2.0f - v;
                            ew->G[g][tidx] = clampf(v, 0.0f, 1.0f);
                        }
                    }
                }
            }
        }
    }

    w->step_count++;
}

void evo_analyze(EvoWorld *ew, EvoStats *out, bool update_prev) {
    SimWorld *w = ew->w;
    int total = w->p.N * w->p.N, C = w->p.C;
    memset(out, 0, sizeof(*out));

    FrameTelemetry ft;
    sim_analyze(w, 0.08f, 8.0f, &ft, update_prev);
    out->total_mass = ft.total_mass;
    out->creature_count = ft.count;
    out->fast_count = ft.species_fast[0];
    out->mean_speed = ft.mean_speed / 15.0f;
    out->mean_food[0] = ft.mean_food_per[0];
    out->mean_food[1] = ft.mean_food_per[1];

    double tm = 0.0;
    double sum[MAX_GENES] = {0}, sum2[MAX_GENES] = {0};
    double lo[MAX_GENES] = {0}, mid[MAX_GENES] = {0}, hi[MAX_GENES] = {0};

    for (int i = 0; i < total; i++) {
        float m = 0.0f;
        for (int c = 0; c < C; c++) m += w->A[c][i];
        if (m <= 0.05f) continue;
        tm += m;
        for (int g = 0; g < MAX_GENES; g++) {
            float v = ew->G[g][i];
            sum[g] += m * v;
            sum2[g] += m * v * v;
            if (v < 0.25f) lo[g] += m;
            if (v >= 0.35f && v <= 0.65f) mid[g] += m;
            if (v > 0.75f) hi[g] += m;
        }
    }
    if (tm > 1e-4) {
        for (int g = 0; g < MAX_GENES; g++) {
            double mn = sum[g] / tm;
            double vr = fmax(0.0, sum2[g] / tm - mn * mn);
            out->mean[g] = (float)mn;
            out->sd[g] = (float)sqrt(vr);
            out->frac_low[g]  = (float)(lo[g]  / tm);
            out->frac_mid[g]  = (float)(mid[g] / tm);
            out->frac_high[g] = (float)(hi[g]  / tm);
        }
    }
}

void evo_write_ppm(const EvoWorld *ew, int color_by_gene, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    SimWorld *w = ew->w;
    int N = w->p.N;
    int n_fd = w->p.n_foods > 0 ? w->p.n_foods : 1;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    unsigned char *row = malloc(N * 3);

    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            float r = 0.015f, g = 0.020f, b = 0.032f;
            if (w->p.enable_food) {
                float f0 = w->F_foods[0][idx];
                g += 0.13f * f0; b += 0.10f * f0;
                if (n_fd >= 2) {
                    float f1 = w->F_foods[1][idx];
                    r += 0.10f * f1; b += 0.13f * f1;
                }
            }
            float a0 = w->A[0][idx], a1 = w->A[1][idx];
            float m = a0 + a1;
            if (m > 1e-4f) {
                float gv = ew->G[color_by_gene][idx]; // 0 = Amber/Cyan, 1 = Violet/Gold (or Blue->Red)
                // Channel 0 (cap): interpolates Amber(1.1,0.35,0.08) -> Violet(0.95,0.18,1.15)
                float c0r = 1.10f * (1.0f - gv) + 0.95f * gv;
                float c0g = 0.36f * (1.0f - gv) + 0.16f * gv;
                float c0b = 0.08f * (1.0f - gv) + 1.15f * gv;
                // Channel 1 (core): interpolates Cyan(0.08,0.88,1.15) -> Gold(1.10,0.95,0.16)
                float c1r = 0.08f * (1.0f - gv) + 1.10f * gv;
                float c1g = 0.88f * (1.0f - gv) + 0.95f * gv;
                float c1b = 1.15f * (1.0f - gv) + 0.16f * gv;
                r += a0 * c0r + a1 * c1r;
                g += a0 * c0g + a1 * c1g;
                b += a0 * c0b + a1 * c1b;
            }
            row[3 * x + 0] = (unsigned char)(clampf(r, 0.0f, 1.0f) * 255.0f);
            row[3 * x + 1] = (unsigned char)(clampf(g, 0.0f, 1.0f) * 255.0f);
            row[3 * x + 2] = (unsigned char)(clampf(b, 0.0f, 1.0f) * 255.0f);
        }
        fwrite(row, 1, N * 3, fp);
    }
    free(row);
    fclose(fp);
}
