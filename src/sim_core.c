#include "sim_core.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float rand01(unsigned int *state) {
    unsigned int x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}

static void *alloc_f32(size_t n) {
    void *p = aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

static float eval_kernel_val(const KernelSpec *k, float r_px, float R_base) {
    float Rk = k->R_rel * R_base;
    if (Rk <= 1e-5f || r_px >= Rk) return 0.0f;
    float r = r_px / Rk;
    if (k->type == KERNEL_EXP_BUMP) {
        float B = (float)k->n_rings;
        float Br = B * r;
        int idx = (int)floorf(Br);
        if (idx < 0 || idx >= k->n_rings) return 0.0f;
        float frac = Br - (float)idx;
        if (frac <= 1e-6f || frac >= 1.0f - 1e-6f) return 0.0f;
        float bump = expf(4.0f - 1.0f / (frac * (1.0f - frac)));
        return k->ring_b[idx] * bump;
    } else {
        float sum = 0.0f;
        for (int b = 0; b < k->n_rings; b++) {
            float d = (r - k->ring_r[b]) / k->ring_w[b];
            sum += k->ring_b[b] * expf(-0.5f * d * d);
        }
        return sum;
    }
}

void sim_rebuild_kernels(SimWorld *w) {
    int N = w->p.N;
    int total = N * N;
    int half = N / 2;

    for (int k = 0; k < w->p.K_count; k++) {
        float *kre = w->K_re[k];
        float *kim = w->K_im[k];
        memset(kre, 0, total * sizeof(float));
        memset(kim, 0, total * sizeof(float));

        double sum = 0.0;
        for (int y = 0; y < N; y++) {
            int dy = (y <= half) ? y : (y - N);
            for (int x = 0; x < N; x++) {
                int dx = (x <= half) ? x : (x - N);
                float dist = sqrtf((float)(dx * dx + dy * dy));
                float v = eval_kernel_val(&w->p.kernels[k], dist, w->p.R);
                kre[y * N + x] = v;
                sum += v;
            }
        }
        if (sum > 1e-12) {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < total; i++) kre[i] *= inv;
        }
        DSPSplitComplex kbuf = { kre, kim };
        vDSP_fft2d_zip(w->fft_setup, &kbuf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    }

    if (w->Kc_re && w->Kc_im) {
        memset(w->Kc_re, 0, total * sizeof(float));
        memset(w->Kc_im, 0, total * sizeof(float));
        float sig = w->p.food_circ_radius > 0.5f ? w->p.food_circ_radius
                  : (w->p.crowd_radius > 0.5f ? w->p.crowd_radius : 9.0f);
        float inv2s2 = 1.0f / (2.0f * sig * sig);
        double sum = 0.0;
        for (int y = 0; y < N; y++) {
            int dy = (y <= half) ? y : (y - N);
            for (int x = 0; x < N; x++) {
                int dx = (x <= half) ? x : (x - N);
                float r2 = (float)(dx * dx + dy * dy);
                float v = expf(-r2 * inv2s2);
                w->Kc_re[y * N + x] = v;
                sum += v;
            }
        }
        if (sum > 1e-12) {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < total; i++) w->Kc_re[i] *= inv;
        }
        DSPSplitComplex kcbuf = { w->Kc_re, w->Kc_im };
        vDSP_fft2d_zip(w->fft_setup, &kcbuf, 1, 0, w->p.log2N, w->p.log2N, FFT_FORWARD);
    }
}

SimWorld *sim_create(const SimParams *params) {
    SimWorld *w = calloc(1, sizeof(SimWorld));
    w->p = *params;
    int N = w->p.N;
    int total = N * N;
    w->fft_setup = vDSP_create_fftsetup(w->p.log2N, FFT_RADIX2);

    for (int c = 0; c < MAX_CHANNELS; c++) {
        w->A[c] = alloc_f32(total);
        w->A_next[c] = alloc_f32(total);
        w->U[c] = alloc_f32(total);
        w->A_re[c] = alloc_f32(total);
        w->A_im[c] = alloc_f32(total);
    }
    w->M = alloc_f32(total);
    for (int f = 0; f < MAX_FOODS; f++) {
        w->F_foods[f] = alloc_f32(total);
        w->F_foods_next[f] = alloc_f32(total);
        w->F_eff[f] = alloc_f32(total);
        for (int i = 0; i < total; i++) w->F_foods[f][i] = 1.0f;
    }
    w->F_food = w->F_foods[0];
    for (int s = 0; s < MAX_SPECIES; s++) {
        w->M_sp[s] = alloc_f32(total);
        w->M_sp_bar[s] = alloc_f32(total);
    }

    w->gx = alloc_f32(total);
    w->gy = alloc_f32(total);
    w->gmx = alloc_f32(total);
    w->gmy = alloc_f32(total);
    w->tmp_re = alloc_f32(total);
    w->tmp_im = alloc_f32(total);

    for (int k = 0; k < MAX_KERNELS; k++) {
        w->K_re[k] = alloc_f32(total);
        w->K_im[k] = alloc_f32(total);
    }
    w->Kc_re = alloc_f32(total);
    w->Kc_im = alloc_f32(total);

    sim_rebuild_kernels(w);
    return w;
}

void sim_destroy(SimWorld *w) {
    if (!w) return;
    if (w->fft_setup) vDSP_destroy_fftsetup(w->fft_setup);
    for (int c = 0; c < MAX_CHANNELS; c++) {
        free(w->A[c]); free(w->A_next[c]); free(w->U[c]);
        free(w->A_re[c]); free(w->A_im[c]);
    }
    free(w->M);
    for (int f = 0; f < MAX_FOODS; f++) {
        free(w->F_foods[f]); free(w->F_foods_next[f]); free(w->F_eff[f]);
    }
    for (int s = 0; s < MAX_SPECIES; s++) {
        free(w->M_sp[s]); free(w->M_sp_bar[s]);
    }
    free(w->gx); free(w->gy); free(w->gmx); free(w->gmy);
    free(w->tmp_re); free(w->tmp_im);
    for (int k = 0; k < MAX_KERNELS; k++) {
        free(w->K_re[k]); free(w->K_im[k]);
    }
    free(w->Kc_re); free(w->Kc_im);
    free(w);
}

void sim_clear(SimWorld *w) {
    int total = w->p.N * w->p.N;
    for (int c = 0; c < w->p.C; c++) {
        memset(w->A[c], 0, total * sizeof(float));
        memset(w->U[c], 0, total * sizeof(float));
    }
    for (int f = 0; f < MAX_FOODS; f++) {
        for (int i = 0; i < total; i++) w->F_foods[f][i] = 1.0f;
    }
    w->prev_count = 0;
    w->step_count = 0;
}

static void compute_sobel_grad(const float *f, float *gx, float *gy, int N) {
    int mask = N - 1;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask;
        int yp = (y + 1) & mask;
        const float *rm = f + ym * N;
        const float *r0 = f + y * N;
        const float *rp = f + yp * N;
        float *ogx = gx + y * N;
        float *ogy = gy + y * N;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask;
            int xp = (x + 1) & mask;
            float tl = rm[xm], tc = rm[x], tr = rm[xp];
            float ml = r0[xm],             mr = r0[xp];
            float bl = rp[xm], bc = rp[x], br = rp[xp];
            ogx[x] = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f;
            ogy[x] = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f;
        }
    }
}

static inline void box_weights_1d(int x, float dx, float s, int *j0, float w[5], int *count) {
    int dc = (int)floorf(dx + 0.5f);
    int r = (int)ceilf(s + 0.5f);
    if (r > 2) r = 2;
    *j0 = x + dc - r;
    int n = 2 * r + 1;
    *count = n;
    float frac = dx - (float)dc;
    float lo = frac - s;
    float hi = frac + s;
    float inv_w = 1.0f / (2.0f * s);
    float wsum = 0.0f;
    for (int k = 0; k < n; k++) {
        float off = (float)(k - r);
        float ov = fminf(hi, off + 0.5f) - fmaxf(lo, off - 0.5f);
        w[k] = ov > 0.0f ? ov * inv_w : 0.0f;
        wsum += w[k];
    }
    if (wsum > 0.0f) {
        float inv_s = 1.0f / wsum;
        for (int k = 0; k < n; k++) w[k] *= inv_s;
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

static void compute_affinities(SimWorld *w) {
    int N = w->p.N;
    int total = N * N;
    int C = w->p.C;
    float inv_total = 1.0f / (float)total;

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

        float mu = ks->mu;
        float inv_2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma);
        float h = ks->h;
        float *dstU = w->U[ks->dst];
        float *conv = w->tmp_re;

        for (int i = 0; i < total; i++) {
            float u = conv[i] * inv_total;
            float d = u - mu;
            float g = 2.0f * expf(-d * d * inv_2s2) - 1.0f;
            dstU[i] += h * g;
        }
    }
}

static int channel_species(const SimParams *p, int c) {
    if (p->n_species <= 0) return 0;
    for (int s = 0; s < p->n_species; s++) {
        if (c >= p->species[s].ch_start && c < p->species[s].ch_start + p->species[s].ch_count)
            return s;
    }
    return 0;
}

void sim_step(SimWorld *w) {
    int N = w->p.N;
    int mask = N - 1;
    int total = N * N;
    int C = w->p.C;
    float dt = w->p.dt;

    // 1. Compute affinities U[c]
    compute_affinities(w);

    if (w->p.mode == MODE_CLASSICAL_LENIA) {
        for (int c = 0; c < C; c++) {
            float *A = w->A[c];
            float *U = w->U[c];
            float cmax = w->p.clip_max > 0 ? w->p.clip_max : 1.0f;
            for (int i = 0; i < total; i++) {
                A[i] = clampf(A[i] + dt * U[i], 0.0f, cmax);
            }
        }
        w->step_count++;
        return;
    }

    // 2. Shared total steric mass M = sum_c A[c] (ALL species share physical space!)
    memset(w->M, 0, total * sizeof(float));
    for (int c = 0; c < C; c++) {
        const float *A = w->A[c];
        for (int i = 0; i < total; i++) w->M[i] += A[i];
    }

    // 3. Pressure / steric gradient
    if (w->p.crowd_rep_scale > 0.0f) {
        blur_field_kc(w, w->M, w->tmp_re);
        float cth = w->p.crowd_thresh;
        for (int i = 0; i < total; i++) {
            float ex = w->tmp_re[i] - cth;
            w->tmp_re[i] = ex > 0.0f ? ex * ex : 0.0f;
        }
        compute_sobel_grad(w->tmp_re, w->gmx, w->gmy, N);
    } else if (w->p.decoupled_pressure) {
        float th = w->p.theta_A;
        float n = w->p.n_steric;
        for (int i = 0; i < total; i++) {
            float ex = w->M[i] - th;
            w->tmp_re[i] = ex > 0.0f ? powf(ex, n) : 0.0f;
        }
        compute_sobel_grad(w->tmp_re, w->gmx, w->gmy, N);
    } else {
        compute_sobel_grad(w->M, w->gmx, w->gmy, N);
    }

    // 4. Advect each channel via exact conservative reintegration tracking
    float n_st = w->p.n_steric;
    float s_reint = w->p.s_reint;
    float max_disp = w->p.max_disp > 0.0f ? w->p.max_disp : 1.6f;

    for (int c = 0; c < C; c++) {
        int sp = channel_species(&w->p, c);
        float fscale = (w->p.n_species > 0 && w->p.species[sp].flow_scale > 0.0f) ? w->p.species[sp].flow_scale : w->p.flow_scale;
        float rscale = (w->p.n_species > 0 && w->p.species[sp].rep_scale > 0.0f)  ? w->p.species[sp].rep_scale  : w->p.rep_scale;
        float th_A   = (w->p.n_species > 0 && w->p.species[sp].theta_A > 0.0f)    ? w->p.species[sp].theta_A    : w->p.theta_A;
        float inv_th = 1.0f / (th_A > 1e-5f ? th_A : 1.0f);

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

                float fx, fy;
                if (w->p.crowd_rep_scale > 0.0f) {
                    fx = fscale * w->gx[idx] - w->p.crowd_rep_scale * w->gmx[idx];
                    fy = fscale * w->gy[idx] - w->p.crowd_rep_scale * w->gmy[idx];
                } else if (w->p.decoupled_pressure) {
                    fx = fscale * w->gx[idx] - rscale * w->gmx[idx];
                    fy = fscale * w->gy[idx] - rscale * w->gmy[idx];
                } else {
                    float r = w->M[idx] * inv_th;
                    float alpha = r >= 1.0f ? 1.0f : powf(r, n_st);
                    fx = (1.0f - alpha) * fscale * w->gx[idx] - alpha * rscale * w->gmx[idx];
                    fy = (1.0f - alpha) * fscale * w->gy[idx] - alpha * rscale * w->gmy[idx];
                }

                float dx = dt * fx;
                float dy = dt * fy;
                float d2 = dx * dx + dy * dy;
                if (w->p.crowd_rep_scale > 0.0f && fscale == 0.0f && d2 < 1e-12f) {
                    An[idx] += m_cell;
                    continue;
                }
                if (d2 > max_disp * max_disp) {
                    float sc = max_disp / sqrtf(d2);
                    dx *= sc;
                    dy *= sc;
                }

                int ix0, iy0, nx, ny;
                float wx[5], wy[5];
                box_weights_1d(x, dx, s_reint, &ix0, wx, &nx);
                box_weights_1d(y, dy, s_reint, &iy0, wy, &ny);

                for (int ky = 0; ky < ny; ky++) {
                    float wyk = wy[ky];
                    if (wyk <= 0.0f) continue;
                    int ty = (iy0 + ky) & mask;
                    float *dst_row = An + ty * N;
                    float m_wy = m_cell * wyk;
                    for (int kx = 0; kx < nx; kx++) {
                        float wxk = wx[kx];
                        if (wxk <= 0.0f) continue;
                        int tx = (ix0 + kx) & mask;
                        dst_row[tx] += m_wy * wxk;
                    }
                }
            }
        }
    }

    for (int c = 0; c < C; c++) {
        float *tmp = w->A[c];
        w->A[c] = w->A_next[c];
        w->A_next[c] = tmp;
    }

    // 5. Optional hybrid Lenia reaction term
    if (w->p.mode == MODE_HYBRID_REACTION_ADVECTION && w->p.react_rate > 0.0f) {
        compute_affinities(w);
        float rr = dt * w->p.react_rate;
        float cmax = w->p.clip_max > 0.0f ? w->p.clip_max : 2.5f;
        for (int c = 0; c < C; c++) {
            float *A = w->A[c];
            const float *U = w->U[c];
            for (int i = 0; i < total; i++) A[i] = clampf(A[i] + rr * U[i], 0.0f, cmax);
        }
    }

    // 6. Multi-Species Grazing & Trophic Ecology
    if (w->p.enable_food) {
        int n_sp = w->p.n_species > 0 ? w->p.n_species : 1;
        int n_fd = w->p.n_foods > 0 ? w->p.n_foods : 1;
        if (n_fd > MAX_FOODS) n_fd = MAX_FOODS;

        // Build effective species descriptors (single-species fallback if n_species == 0)
        SpeciesSpec sp_eff[MAX_SPECIES];
        if (w->p.n_species > 0) {
            memcpy(sp_eff, w->p.species, n_sp * sizeof(SpeciesSpec));
        } else {
            memset(&sp_eff[0], 0, sizeof(SpeciesSpec));
            sp_eff[0].ch_start = 0;
            sp_eff[0].ch_count = C;
            sp_eff[0].diet[0] = 1.0f;
            sp_eff[0].prey_species = -1;
            sp_eff[0].homeo_power = -1.0f;
            sp_eff[0].allee_M0 = -1.0f;
        }

        // Compute per-species local mass M_sp[s] and total mass M
        memset(w->M, 0, total * sizeof(float));
        for (int s = 0; s < n_sp; s++) {
            memset(w->M_sp[s], 0, total * sizeof(float));
            int c0 = sp_eff[s].ch_start;
            int cc = sp_eff[s].ch_count;
            for (int c = c0; c < c0 + cc; c++) {
                const float *Ac = w->A[c];
                for (int i = 0; i < total; i++) {
                    w->M_sp[s][i] += Ac[i];
                    w->M[i] += Ac[i];
                }
            }
        }

        // Blur food fields F_eff[f] = K_circ * F_foods[f]
        for (int f = 0; f < n_fd; f++) {
            if (w->p.food_circ_radius > 0.5f) {
                blur_field_kc(w, w->F_foods[f], w->F_eff[f]);
                for (int i = 0; i < total; i++) w->F_eff[f][i] = clampf(w->F_eff[f][i], 0.0f, 1.0f);
            } else {
                memcpy(w->F_eff[f], w->F_foods[f], total * sizeof(float));
            }
        }

        // Blur channel fields A_bar[c] (stored in A_re[c]) and per-species M_sp_bar[s]
        bool need_ch_bar = (w->p.food_circ_radius > 0.5f);
        if (need_ch_bar) {
            for (int c = 0; c < C; c++) blur_field_kc(w, w->A[c], w->A_re[c]);
            for (int s = 0; s < n_sp; s++) {
                memset(w->M_sp_bar[s], 0, total * sizeof(float));
                int c0 = sp_eff[s].ch_start, cc = sp_eff[s].ch_count;
                for (int c = c0; c < c0 + cc; c++) {
                    for (int i = 0; i < total; i++) w->M_sp_bar[s][i] += w->A_re[c][i];
                }
            }
        }

        // Compute legacy (non-conservative) predation drain on each prey species
        for (int s = 0; s < n_sp; s++) memset(w->A_im[s], 0, total * sizeof(float));
        for (int s = 0; s < n_sp; s++) {
            int prey = sp_eff[s].prey_species;
            if (!sp_eff[s].pred_conservative && prey >= 0 && prey < n_sp && sp_eff[s].pred_drain > 0.0f) {
                const float *pred_m = need_ch_bar ? w->M_sp_bar[s] : w->M_sp[s];
                float drain = sp_eff[s].pred_drain;
                float *prey_loss = w->A_im[prey];
                for (int i = 0; i < total; i++) prey_loss[i] += drain * pred_m[i];
            }
        }

        float mmax = w->p.max_local_mass > 0.0f ? w->p.max_local_mass : 6.0f;

        // Update each species' channels
        for (int s = 0; s < n_sp; s++) {
            int c0 = sp_eff[s].ch_start;
            int cc = sp_eff[s].ch_count;
            float eta = sp_eff[s].meta_gain > 0.0f ? sp_eff[s].meta_gain : w->p.meta_gain;
            float decay = sp_eff[s].meta_decay > 0.0f ? sp_eff[s].meta_decay : w->p.meta_decay;
            float hp = sp_eff[s].homeo_power >= 0.0f ? sp_eff[s].homeo_power : w->p.homeo_power;
            float m0 = sp_eff[s].allee_M0 >= 0.0f ? sp_eff[s].allee_M0 : w->p.allee_M0;
            float m0_sq = m0 * m0;
            float inv_cc = 1.0f / (float)cc;
            float inv_ccm1 = cc > 1 ? 1.0f / (float)(cc - 1) : 1.0f;
            float beta = clampf(w->p.stoich_beta, 0.0f, 1.0f);
            float hyper = clampf(w->p.stoich_hyper, 0.0f, 1.0f);

            int prey = sp_eff[s].prey_species;
            float pred_gain = sp_eff[s].pred_gain;
            float pred_sat = sp_eff[s].pred_sat > 1e-4f ? sp_eff[s].pred_sat : 0.25f;
            const float *prey_m_bar = (prey >= 0 && prey < n_sp) ? (need_ch_bar ? w->M_sp_bar[prey] : w->M_sp[prey]) : NULL;
            const float *loss_rate = w->A_im[s];
            const float *ms = w->M_sp[s];
            const float *ms_bar = w->M_sp_bar[s];

            for (int c = c0; c < c0 + cc; c++) {
                float *A = w->A[c];
                const float *A_bar_c = w->A_re[c];
                for (int i = 0; i < total; i++) {
                    float m = ms[i];
                    if (m <= 1e-7f) { A[i] = 0.0f; continue; }
                    float a = A[i];

                    // Effective resource energy from algae F_0, F_1
                    float food_energy = 0.0f;
                    for (int f = 0; f < n_fd; f++) {
                        if (sp_eff[s].diet[f] > 0.0f) {
                            food_energy += sp_eff[s].diet[f] * w->F_eff[f][i];
                        }
                    }

                    // Optional legacy (non-conservative) trophic predation energy
                    float trophic_rate = eta * food_energy;
                    if (!sp_eff[s].pred_conservative && prey_m_bar != NULL && pred_gain > 0.0f) {
                        float pm = prey_m_bar[i];
                        trophic_rate += pred_gain * (pm / (pm + pred_sat));
                    }

                    float gate = 1.0f;
                    if (m0_sq > 0.0f) {
                        float m2 = m * m;
                        gate = m2 / (m2 + m0_sq);
                    }

                    float template_a = a;
                    if (hyper > 0.0f && cc > 1) {
                        float a_other = (m - a) * inv_ccm1;
                        template_a = (1.0f - hyper) * a + hyper * a_other;
                    } else if (beta > 0.0f) {
                        template_a = (1.0f - beta) * a + beta * m * inv_cc;
                    }

                    float homeo = 1.0f;
                    if (hp > 0.0f && need_ch_bar) {
                        float mb = ms_bar[i];
                        if (mb > 1e-6f) {
                            float ratio = (mb * inv_cc) / (A_bar_c[i] + 0.05f * mb);
                            homeo = powf(clampf(ratio, 0.1f, 2.5f), hp);
                        }
                    }

                    float synth = trophic_rate * gate * homeo * template_a;
                    float total_decay = decay + loss_rate[i];
                    a = a + dt * (synth - total_decay * a);
                    if (a < 1e-6f) a = 0.0f;
                    if (a > mmax) a = mmax;
                    A[i] = a;
                }
            }
        }

        // Exact Mass-Conserving Contact Predation (symmetric bilinear contact flux J(x->y), eff < 1)
        // Executed on post-grazing biomass so sum(pred_gained) == eff * sum(prey_lost) to machine precision!
        for (int s = 0; s < n_sp; s++) {
            int prey = sp_eff[s].prey_species;
            if (!sp_eff[s].pred_conservative || prey < 0 || prey >= n_sp || sp_eff[s].pred_eat_rate <= 0.0f)
                continue;

            float cr = sp_eff[s].pred_contact_r > 0.5f ? sp_eff[s].pred_contact_r : 2.0f;
            int ir = (int)ceilf(cr);
            if (ir > 3) ir = 3;
            float wker[7][7];
            double wsum = 0.0;
            float inv2s2 = 1.0f / (2.0f * (cr * 0.65f) * (cr * 0.65f));
            for (int dy = -ir; dy <= ir; dy++) {
                for (int dx = -ir; dx <= ir; dx++) {
                    float d2 = (float)(dx * dx + dy * dy);
                    float wv = (d2 <= cr * cr) ? expf(-d2 * inv2s2) : 0.0f;
                    wker[dy + 3][dx + 3] = wv;
                    wsum += wv;
                }
            }
            float inv_ws = wsum > 1e-12 ? (float)(1.0 / wsum) : 0.0f;
            for (int dy = -ir; dy <= ir; dy++)
                for (int dx = -ir; dx <= ir; dx++)
                    wker[dy + 3][dx + 3] *= inv_ws;

            // Refresh exact current species masses M_prey and M_pred
            int pc0 = sp_eff[prey].ch_start, pcc = sp_eff[prey].ch_count;
            int sc0 = sp_eff[s].ch_start,    scc = sp_eff[s].ch_count;
            float *Mp = w->M_sp[prey];
            float *Ms = w->M_sp[s];
            memset(Mp, 0, total * sizeof(float));
            memset(Ms, 0, total * sizeof(float));
            for (int c = pc0; c < pc0 + pcc; c++)
                for (int i = 0; i < total; i++) Mp[i] += w->A[c][i];
            for (int c = sc0; c < sc0 + scc; c++)
                for (int i = 0; i < total; i++) Ms[i] += w->A[c][i];

            // Compute exact pairwise contact flux using tmp_re (prey_lost) and tmp_im (pred_gained)
            // First compute raw contact density of predator seen by each prey pixel -> safe per-pixel scale factor
            // so prey never goes negative AND predator receives EXACTLY eff * what prey actually lost!
            float *prey_lost = w->tmp_re;
            float *pred_gain_buf = w->tmp_im;
            memset(prey_lost, 0, total * sizeof(float));
            memset(pred_gain_buf, 0, total * sizeof(float));

            float eat_dt = dt * sp_eff[s].pred_eat_rate;
            float eff = clampf(sp_eff[s].pred_eff, 0.0f, 0.999f);
            double step_lost = 0.0, step_gained = 0.0;

            for (int y = 0; y < N; y++) {
                for (int x = 0; x < N; x++) {
                    int idx = y * N + x;
                    float mp = Mp[idx];
                    if (mp <= 1e-7f) continue;

                    // Sum weighted contacting predator mass in r <= cr
                    float sum_pred = 0.0f;
                    for (int dy = -ir; dy <= ir; dy++) {
                        int ny = (y + dy) & mask;
                        int row = ny * N;
                        for (int dx = -ir; dx <= ir; dx++) {
                            float wv = wker[dy + 3][dx + 3];
                            if (wv <= 0.0f) continue;
                            int nx = (x + dx) & mask;
                            sum_pred += wv * Ms[row + nx];
                        }
                    }
                    if (sum_pred <= 1e-7f) continue;

                    // Cap prey fractional loss at 0.90 per step so it stays strictly non-negative
                    float frac = eat_dt * sum_pred;
                    if (frac > 0.90f) frac = 0.90f;
                    float lost = mp * frac;
                    prey_lost[idx] = lost;
                    step_lost += lost;

                    // Distribute EXACTLY eff * lost proportionally to contacting predator pixels!
                    float coeff = (eff * lost) / sum_pred;
                    for (int dy = -ir; dy <= ir; dy++) {
                        int ny = (y + dy) & mask;
                        int row = ny * N;
                        for (int dx = -ir; dx <= ir; dx++) {
                            float wv = wker[dy + 3][dx + 3];
                            if (wv <= 0.0f) continue;
                            int nx = (x + dx) & mask;
                            float ms_nb = Ms[row + nx];
                            if (ms_nb <= 1e-7f) continue;
                            float g = coeff * wv * ms_nb;
                            pred_gain_buf[row + nx] += g;
                            step_gained += g;
                        }
                    }
                }
            }

            // Apply prey mass removal proportionally across prey channels
            for (int i = 0; i < total; i++) {
                float lost = prey_lost[i];
                if (lost <= 0.0f) continue;
                float keep = fmaxf(0.0f, 1.0f - lost / (Mp[i] + 1e-12f));
                for (int c = pc0; c < pc0 + pcc; c++) {
                    float a = w->A[c][i] * keep;
                    w->A[c][i] = a < 1e-6f ? 0.0f : a;
                }
            }

            // Apply predator mass gain across predator channels using normalized homeostatic weights
            // (sum_c weight_c == 1.0 exactly -> 100% exact mass conservation!)
            float hp = sp_eff[s].homeo_power >= 0.0f ? sp_eff[s].homeo_power : w->p.homeo_power;
            float inv_scc = 1.0f / (float)scc;
            for (int i = 0; i < total; i++) {
                float gain = pred_gain_buf[i];
                if (gain <= 0.0f) continue;
                float u[MAX_CHANNELS];
                float usum = 0.0f;
                float mb = need_ch_bar ? w->M_sp_bar[s][i] : Ms[i];
                for (int c = 0; c < scc; c++) {
                    int ch = sc0 + c;
                    float h = 1.0f;
                    if (hp > 0.0f && need_ch_bar && mb > 1e-6f) {
                        float ratio = (mb * inv_scc) / (w->A_re[ch][i] + 0.05f * mb);
                        h = powf(clampf(ratio, 0.1f, 2.5f), hp);
                    }
                    // Route digested nutrients along homeostatic body balance
                    float base_w = 0.70f * w->A[ch][i] + 0.30f * (need_ch_bar ? w->A_re[ch][i] : w->A[ch][i]);
                    u[c] = h * (base_w + 1e-6f);
                    usum += u[c];
                }
                float inv_u = 1.0f / (usum + 1e-12f);
                for (int c = 0; c < scc; c++) {
                    int ch = sc0 + c;
                    float a = w->A[ch][i] + gain * (u[c] * inv_u);
                    if (a > mmax) a = mmax;
                    w->A[ch][i] = a;
                }
            }

            w->audit_prey_lost += step_lost;
            w->audit_pred_gained += step_gained;
        }

        // Update food fields (regen + diffusion - weighted species uptake)
        float D_F = w->p.food_diff;
        for (int f = 0; f < n_fd; f++) {
            float r_F = w->p.food_regen_per[f] > 0.0f ? w->p.food_regen_per[f] : w->p.food_regen;
            const float *F = w->F_foods[f];
            float *Fn = w->F_foods_next[f];

            // Compute total weighted uptake kappa_eff(x,y) into tmp_re
            memset(w->tmp_re, 0, total * sizeof(float));
            for (int s = 0; s < n_sp; s++) {
                float k_sf = sp_eff[s].uptake[f] > 0.0f
                           ? sp_eff[s].uptake[f]
                           : (w->p.food_uptake * sp_eff[s].diet[f]);
                if (k_sf <= 0.0f) continue;
                const float *ms = w->M_sp[s];
                for (int i = 0; i < total; i++) w->tmp_re[i] += k_sf * ms[i];
            }

            for (int y = 0; y < N; y++) {
                int ym = (y - 1) & mask;
                int yp = (y + 1) & mask;
                for (int x = 0; x < N; x++) {
                    int xm = (x - 1) & mask;
                    int xp = (x + 1) & mask;
                    int idx = y * N + x;
                    float fv = F[idx];
                    float lap = F[ym * N + x] + F[yp * N + x] + F[y * N + xm] + F[y * N + xp] - 4.0f * fv;
                    float df = r_F * (1.0f - fv) + D_F * lap - w->tmp_re[idx] * fv;
                    Fn[idx] = clampf(fv + dt * df, 0.0f, 1.0f);
                }
            }
            float *tmp = w->F_foods[f];
            w->F_foods[f] = w->F_foods_next[f];
            w->F_foods_next[f] = tmp;
        }
        w->F_food = w->F_foods[0];
    }

    w->step_count++;
}

// =========================================================================
// Seeding utilities
// =========================================================================

static const float ORBIUM_20[20][20] = {
    {0,0,0,0,0,0,0.1f,0.14f,0.1f,0,0,0.03f,0.03f,0,0,0.3f,0,0,0,0},
    {0,0,0,0,0,0.08f,0.24f,0.3f,0.3f,0.18f,0.14f,0.15f,0.16f,0.15f,0.09f,0.2f,0,0,0,0},
    {0,0,0,0,0,0.15f,0.34f,0.44f,0.46f,0.38f,0.18f,0.14f,0.11f,0.13f,0.19f,0.18f,0.45f,0,0,0},
    {0,0,0,0,0.06f,0.13f,0.39f,0.5f,0.5f,0.37f,0.06f,0,0,0,0.02f,0.16f,0.68f,0,0,0},
    {0,0,0,0.11f,0.17f,0.17f,0.33f,0.4f,0.38f,0.28f,0.14f,0,0,0,0,0,0.18f,0.42f,0,0},
    {0,0,0.09f,0.18f,0.13f,0.06f,0.08f,0.26f,0.32f,0.32f,0.27f,0,0,0,0,0,0,0.82f,0,0},
    {0.27f,0,0.16f,0.12f,0,0,0,0.25f,0.38f,0.44f,0.45f,0.34f,0,0,0,0,0,0.22f,0.17f,0},
    {0,0.07f,0.2f,0.02f,0,0,0,0.31f,0.48f,0.57f,0.6f,0.57f,0,0,0,0,0,0,0.49f,0},
    {0,0.59f,0.19f,0,0,0,0,0.2f,0.57f,0.69f,0.76f,0.76f,0.49f,0,0,0,0,0,0.36f,0},
    {0,0.58f,0.19f,0,0,0,0,0,0.67f,0.83f,0.9f,0.92f,0.87f,0.12f,0,0,0,0,0.22f,0.07f},
    {0,0,0.46f,0,0,0,0,0,0.7f,0.93f,1.0f,1.0f,1.0f,0.61f,0,0,0,0,0.18f,0.11f},
    {0,0,0.82f,0,0,0,0,0,0.47f,1.0f,1.0f,0.98f,1.0f,0.88f,0,0,0,0,0.19f,0.1f},
    {0,0,0.46f,0,0,0,0,0,0.25f,1.0f,1.0f,0.84f,0.92f,0.97f,0.54f,0.14f,0.04f,0.1f,0.21f,0.05f},
    {0,0,0,0.4f,0,0,0,0,0.09f,0.8f,1.0f,0.82f,0.8f,0.85f,0.63f,0.31f,0.18f,0.19f,0.2f,0.01f},
    {0,0,0,0.36f,0.1f,0,0,0,0.05f,0.54f,0.86f,0.79f,0.74f,0.72f,0.6f,0.39f,0.28f,0.24f,0.13f,0},
    {0,0,0,0.01f,0.3f,0.07f,0,0,0.08f,0.36f,0.64f,0.7f,0.64f,0.6f,0.51f,0.39f,0.29f,0.19f,0.04f,0},
    {0,0,0,0,0.1f,0.24f,0.14f,0.1f,0.15f,0.29f,0.45f,0.53f,0.52f,0.46f,0.4f,0.31f,0.21f,0.08f,0,0},
    {0,0,0,0,0,0.08f,0.21f,0.21f,0.22f,0.29f,0.36f,0.42f,0.42f,0.36f,0.28f,0.18f,0.09f,0,0,0},
    {0,0,0,0,0,0,0.03f,0.13f,0.19f,0.22f,0.24f,0.24f,0.23f,0.18f,0.13f,0.05f,0,0,0,0},
    {0,0,0,0,0,0,0,0,0.02f,0.06f,0.08f,0.09f,0.07f,0.05f,0.01f,0,0,0,0,0}
};

void sim_seed_orbium(SimWorld *w, float cx, float cy, float angle_rad, float scale) {
    int N = w->p.N, mask = N - 1;
    float cs = cosf(angle_rad), sn = sinf(angle_rad);
    int rad = (int)ceilf(12.0f * scale);
    for (int dy = -rad; dy <= rad; dy++) {
        for (int dx = -rad; dx <= rad; dx++) {
            float sx = (dx * cs + dy * sn) / scale + 9.5f;
            float sy = (-dx * sn + dy * cs) / scale + 9.5f;
            if (sx < 0.0f || sx >= 19.0f || sy < 0.0f || sy >= 19.0f) continue;
            int x0 = (int)floorf(sx), y0 = (int)floorf(sy);
            float fx = sx - x0, fy = sy - y0;
            float v = (1 - fx) * (1 - fy) * ORBIUM_20[y0][x0]
                    + fx * (1 - fy) * ORBIUM_20[y0][x0 + 1]
                    + (1 - fx) * fy * ORBIUM_20[y0 + 1][x0]
                    + fx * fy * ORBIUM_20[y0 + 1][x0 + 1];
            int tx = ((int)roundf(cx) + dx) & mask;
            int ty = ((int)roundf(cy) + dy) & mask;
            float cur = w->A[0][ty * N + tx] + v;
            w->A[0][ty * N + tx] = cur > 1.0f ? 1.0f : cur;
        }
    }
}

void sim_seed_blob(SimWorld *w, int ch, float cx, float cy, float radius, float amp) {
    int N = w->p.N, mask = N - 1;
    int rad = (int)ceilf(radius * 2.5f);
    float inv2r2 = 1.0f / (2.0f * radius * radius);
    for (int dy = -rad; dy <= rad; dy++) {
        for (int dx = -rad; dx <= rad; dx++) {
            float r2 = (float)(dx * dx + dy * dy);
            float v = amp * expf(-r2 * inv2r2);
            int tx = ((int)roundf(cx) + dx) & mask;
            int ty = ((int)roundf(cy) + dy) & mask;
            w->A[ch][ty * N + tx] += v;
        }
    }
}

void sim_seed_species_creature(SimWorld *w, int sp_idx, float cx, float cy, float radius, float angle_rad, float amp, unsigned int *rng) {
    int c0 = 0, cc = w->p.C;
    if (w->p.n_species > 0 && sp_idx >= 0 && sp_idx < w->p.n_species) {
        c0 = w->p.species[sp_idx].ch_start;
        cc = w->p.species[sp_idx].ch_count;
    }
    float dx = cosf(angle_rad) * radius * 0.65f;
    float dy = sinf(angle_rad) * radius * 0.65f;
    if (cc == 1) {
        sim_seed_blob(w, c0, cx, cy, radius, amp);
    } else if (cc == 2) {
        sim_seed_blob(w, c0,     cx + dx, cy + dy, radius * 0.7f, amp);
        sim_seed_blob(w, c0 + 1, cx - dx, cy - dy, radius * 0.7f, amp);
    } else {
        sim_seed_blob(w, c0,     cx + dx, cy + dy, radius * 0.65f, amp);
        sim_seed_blob(w, c0 + 1, cx,      cy,      radius * 0.65f, amp);
        sim_seed_blob(w, c0 + 2, cx - dx, cy - dy, radius * 0.65f, amp);
    }
    if (rng) {
        int N = w->p.N, mask = N - 1;
        int rad = (int)ceilf(radius);
        for (int c = c0; c < c0 + cc; c++) {
            for (int y = -rad; y <= rad; y++) {
                for (int x = -rad; x <= rad; x++) {
                    if (x * x + y * y <= rad * rad) {
                        int tx = ((int)roundf(cx) + x) & mask;
                        int ty = ((int)roundf(cy) + y) & mask;
                        w->A[c][ty * N + tx] *= (0.85f + 0.30f * rand01(rng));
                    }
                }
            }
        }
    }
}

void sim_seed_dipole_creature(SimWorld *w, float cx, float cy, float radius, float angle_rad, float amp, unsigned int *rng) {
    sim_seed_species_creature(w, 0, cx, cy, radius, angle_rad, amp, rng);
}

void sim_seed_random_patches(SimWorld *w, int n_patches, float radius, float amp, unsigned int *rng) {
    int N = w->p.N;
    for (int i = 0; i < n_patches; i++) {
        float cx = rand01(rng) * N;
        float cy = rand01(rng) * N;
        float ang = rand01(rng) * 6.2831853f;
        sim_seed_dipole_creature(w, cx, cy, radius, ang, amp, rng);
    }
}

SimParams preset_orbium(int N) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, tmp = N; while (tmp > 1) { tmp >>= 1; l2++; }
    p.log2N = l2;
    p.C = 1; p.K_count = 1; p.R = 13.0f; p.dt = 0.1f;
    p.mode = MODE_CLASSICAL_LENIA; p.clip_max = 1.0f;
    KernelSpec *k = &p.kernels[0];
    k->src = 0; k->dst = 0; k->type = KERNEL_EXP_BUMP;
    k->R_rel = 1.0f; k->n_rings = 1; k->ring_b[0] = 1.0f;
    k->mu = 0.15f; k->sigma = 0.017f; k->h = 1.0f;
    return p;
}

// =========================================================================
// Periodic Connected-Component Telemetry (Per-Species Aware!)
// =========================================================================

static float periodic_delta(float a, float b, float N) {
    float d = a - b;
    if (d > 0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

void sim_analyze(SimWorld *w, float body_thresh, float min_mass, FrameTelemetry *out, bool update_prev) {
    int N = w->p.N, total = N * N, C = w->p.C;
    int n_sp = w->p.n_species > 0 ? w->p.n_species : 1;
    int n_fd = w->p.n_foods > 0 ? w->p.n_foods : 1;
    memset(out, 0, sizeof(*out));

    double tot_m = 0.0;
    double tot_f[MAX_FOODS] = {0};
    double sp_m_tot[MAX_SPECIES] = {0};

    for (int i = 0; i < total; i++) {
        float m = 0.0f;
        for (int c = 0; c < C; c++) {
            float ac = w->A[c][i];
            m += ac;
            sp_m_tot[channel_species(&w->p, c)] += ac;
        }
        w->M[i] = m;
        tot_m += m;
        for (int f = 0; f < n_fd; f++) tot_f[f] += w->F_foods[f][i];
    }
    out->total_mass = (float)tot_m;
    for (int s = 0; s < n_sp; s++) out->species_mass[s] = (float)sp_m_tot[s];
    for (int f = 0; f < n_fd; f++) out->mean_food_per[f] = (float)(tot_f[f] / total);
    out->mean_food = out->mean_food_per[0];

    // Run per-species connected components so touching creatures of DIFFERENT species are counted separately!
    int *vis = calloc(total, sizeof(int));
    int *queue = malloc(total * sizeof(int));
    float *sp_buf = malloc(total * sizeof(float));
    int mask = N - 1;
    const float two_pi_over_N = 6.28318530718f / (float)N;

    for (int s = 0; s < n_sp; s++) {
        int c0 = w->p.n_species > 0 ? w->p.species[s].ch_start : 0;
        int cc = w->p.n_species > 0 ? w->p.species[s].ch_count : C;

        for (int i = 0; i < total; i++) {
            float ms = 0.0f;
            for (int c = c0; c < c0 + cc; c++) ms += w->A[c][i];
            sp_buf[i] = ms;
        }
        memset(vis, 0, total * sizeof(int));

        for (int start = 0; start < total; start++) {
            if (vis[start] || sp_buf[start] <= body_thresh) continue;
            int qh = 0, qt = 0;
            queue[qt++] = start;
            vis[start] = 1;

            double mass = 0.0;
            double ch_m[MAX_CHANNELS] = {0};
            double sx = 0, cx_sum = 0, sy = 0, cy_sum = 0;
            double ch_sx[MAX_CHANNELS] = {0}, ch_cx[MAX_CHANNELS] = {0};
            double ch_sy[MAX_CHANNELS] = {0}, ch_cy[MAX_CHANNELS] = {0};
            int area = 0;

            while (qh < qt) {
                int idx = queue[qh++];
                int y = idx / N, x = idx - y * N;
                float m = sp_buf[idx];
                mass += m; area++;

                float ax = x * two_pi_over_N, ay = y * two_pi_over_N;
                float cosx = cosf(ax), sinx = sinf(ax), cosy = cosf(ay), siny = sinf(ay);
                cx_sum += m * cosx; sx += m * sinx;
                cy_sum += m * cosy; sy += m * siny;

                for (int c = c0; c < c0 + cc; c++) {
                    float ac = w->A[c][idx];
                    ch_m[c] += ac;
                    ch_cx[c] += ac * cosx; ch_sx[c] += ac * sinx;
                    ch_cy[c] += ac * cosy; ch_sy[c] += ac * siny;
                }

                for (int dy = -1; dy <= 1; dy++) {
                    int ny = (y + dy) & mask;
                    for (int dx = -1; dx <= 1; dx++) {
                        if (dx == 0 && dy == 0) continue;
                        int nx = (x + dx) & mask;
                        int nidx = ny * N + nx;
                        if (!vis[nidx] && sp_buf[nidx] > body_thresh) {
                            vis[nidx] = 1;
                            queue[qt++] = nidx;
                        }
                    }
                }
            }

            if (mass < min_mass || out->count >= MAX_CREATURES) continue;

            CreatureStats *cs = &out->items[out->count];
            cs->id = out->count;
            cs->species_id = s;
            cs->mass = (float)mass;
            cs->area = area;
            for (int c = c0; c < c0 + cc; c++) cs->ch_mass[c] = (float)ch_m[c];

            float angx = atan2f((float)sx, (float)cx_sum);
            float angy = atan2f((float)sy, (float)cy_sum);
            if (angx < 0) angx += 6.28318530718f;
            if (angy < 0) angy += 6.28318530718f;
            cs->cx = angx / two_pi_over_N;
            cs->cy = angy / two_pi_over_N;
            cs->radius = sqrtf((float)area / 3.14159265f);

            float ch_pos_x[MAX_CHANNELS], ch_pos_y[MAX_CHANNELS];
            bool ch_ok[MAX_CHANNELS] = {false};
            for (int c = c0; c < c0 + cc; c++) {
                if (ch_m[c] > 0.05 * mass) {
                    float axc = atan2f((float)ch_sx[c], (float)ch_cx[c]);
                    float ayc = atan2f((float)ch_sy[c], (float)ch_cy[c]);
                    if (axc < 0) axc += 6.28318530718f;
                    if (ayc < 0) ayc += 6.28318530718f;
                    ch_pos_x[c] = axc / two_pi_over_N;
                    ch_pos_y[c] = ayc / two_pi_over_N;
                    ch_ok[c] = true;
                }
            }
            float max_dip = 0.0f;
            for (int a = c0; a < c0 + cc; a++) {
                if (!ch_ok[a]) continue;
                for (int b = a + 1; b < c0 + cc; b++) {
                    if (!ch_ok[b]) continue;
                    float dx = periodic_delta(ch_pos_x[a], ch_pos_x[b], (float)N);
                    float dy = periodic_delta(ch_pos_y[a], ch_pos_y[b], (float)N);
                    float d = sqrtf(dx * dx + dy * dy);
                    if (d > max_dip) max_dip = d;
                }
            }
            cs->dipole = max_dip;

            // Match to previous frame centroid of the SAME species
            float best_d2 = 1e9f;
            int best_j = -1;
            for (int j = 0; j < w->prev_count; j++) {
                if (w->prev_sp[j] != s) continue;
                float dx = periodic_delta(cs->cx, w->prev_cx[j], (float)N);
                float dy = periodic_delta(cs->cy, w->prev_cy[j], (float)N);
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; best_j = j; }
            }
            if (best_j >= 0 && best_d2 < 1024.0f) {
                cs->vx = periodic_delta(cs->cx, w->prev_cx[best_j], (float)N);
                cs->vy = periodic_delta(cs->cy, w->prev_cy[best_j], (float)N);
                cs->speed = sqrtf(cs->vx * cs->vx + cs->vy * cs->vy);
            }

            out->species_count[s]++;
            out->species_speed[s] += cs->speed;
            if (cs->speed > 1.8f) out->species_fast[s]++; // >0.12 px/step over 15 steps
            out->count++;
        }
    }

    float sum_spd = 0.0f, max_spd = 0.0f, sum_dip = 0.0f;
    for (int i = 0; i < out->count; i++) {
        sum_spd += out->items[i].speed;
        if (out->items[i].speed > max_spd) max_spd = out->items[i].speed;
        sum_dip += out->items[i].dipole;
    }
    if (out->count > 0) {
        out->mean_speed = sum_spd / out->count;
        out->max_speed = max_spd;
        out->mean_dipole = sum_dip / out->count;
    }
    for (int s = 0; s < n_sp; s++) {
        if (out->species_count[s] > 0) out->species_speed[s] /= out->species_count[s];
    }

    if (update_prev) {
        w->prev_count = out->count;
        for (int i = 0; i < out->count; i++) {
            w->prev_cx[i] = out->items[i].cx;
            w->prev_cy[i] = out->items[i].cy;
            w->prev_sp[i] = out->items[i].species_id;
        }
    }

    free(vis); free(queue); free(sp_buf);
}

void sim_write_ppm(const SimWorld *w, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    int N = w->p.N;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    unsigned char *row = malloc(N * 3);
    int n_fd = w->p.n_foods > 0 ? w->p.n_foods : 1;

    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            float r = 0.015f, g = 0.022f, b = 0.032f;
            if (w->p.enable_food) {
                float f0 = w->F_foods[0][idx];
                g += 0.14f * f0; b += 0.11f * f0;
                if (n_fd >= 2) {
                    float f1 = w->F_foods[1][idx];
                    r += 0.11f * f1; b += 0.14f * f1;
                }
            }
            if (w->p.C == 1) {
                float a = w->A[0][idx];
                r += a * 1.1f; g += a * 0.75f; b += a * 0.3f;
            } else if (w->p.C == 2) {
                float a0 = w->A[0][idx], a1 = w->A[1][idx];
                r += a0 * 1.1f + a1 * 0.1f;
                g += a0 * 0.35f + a1 * 0.85f;
                b += a0 * 0.15f + a1 * 1.1f;
            } else if (w->p.C == 4) {
                // Species 0: Orange/Cyan Jellyfish; Species 1: Magenta/Gold Swimmer (or Crimson Hunter)
                float a0 = w->A[0][idx], a1 = w->A[1][idx];
                float a2 = w->A[2][idx], a3 = w->A[3][idx];
                r += a0 * 1.10f + a1 * 0.08f + a2 * 1.05f + a3 * 1.00f;
                g += a0 * 0.35f + a1 * 0.85f + a2 * 0.15f + a3 * 0.92f;
                b += a0 * 0.12f + a1 * 1.10f + a2 * 1.05f + a3 * 0.18f;
            } else if (w->p.C >= 5) {
                // Species 0 (Orange/Cyan), Species 1 (Violet/Lime), Species 2 (Crimson/Gold)
                float a0 = w->A[0][idx], a1 = w->A[1][idx];
                float a2 = w->A[2][idx], a3 = w->A[3][idx];
                float a4 = w->A[4][idx], a5 = (w->p.C > 5 ? w->A[5][idx] : 0.0f);
                r += a0 * 1.1f + a2 * 0.75f + a3 * 0.35f + a4 * 1.2f + a5 * 1.1f;
                g += a0 * 0.38f + a1 * 0.88f + a2 * 0.2f + a3 * 1.15f + a4 * 0.12f + a5 * 0.85f;
                b += a1 * 1.15f + a2 * 1.15f + a3 * 0.45f + a4 * 0.25f + a5 * 0.12f;
            } else {
                r += w->A[0][idx] * 1.1f;
                g += w->A[1][idx] * 1.1f;
                b += w->A[2][idx] * 1.1f;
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
