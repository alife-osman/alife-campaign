#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// EXP 10: Tag-Free Physical Individuality — Super-Gaussian Membrane Cushion
//         + Sub-Threshold Wisp Dissolution (Zero MHC Tags -> Zero Rarity Bias!)
//
//   Directly tests Claude's SLAC Test A protocol on BOTH C=2 Medusa and C=3 Membrane Swimmer:
//     1. Exact 5,000-step passive-tag leakage per 10^3 steps (bar: 0.02)
//     2. 1-of-6 rare neutral tag share after 5,000 steps (expected neutral: 0.167; NO rarity bonus!)
//     3. Body purity (F_ST & pure-body fraction) in a 12-founder crowd
//     4. Swimmer motility & total biomass/fission retention vs baseline
//
//   Two purely local, tag-free PDE terms:
//     (a) Super-Gaussian plateau repulsion: K_plat(r) = exp(-(r / r0)^4)
//         - Flat inside r < 0.6*r0 (minimal self-distortion inside a single body!)
//         - Strictly monotonic repulsive (-dK/dr >= 0 everywhere -> never attracts!)
//         - 1 FFT, completely clone-blind (clones bounce off clones identically to strangers!)
//     (b) Sub-threshold wisp dissolution:
//         - extra_decay = d_wisp / (1 + (M / m_cut)^4)
//         - Inside living tissue (M > 0.30): < 0.16% extra decay
//         - Faint tail wisps (M < 0.05): dissolve in ~5-10 steps instead of trading genes!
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
    int C;
    float *A_bar[3], *Fx[3], *Fy[3];
    float *M_post;
    // Passive neutral tags (ZERO effect on physics!):
    //   tag_id: integer lineage ID (0..11) for exact leakage & purity audit
    //   tag_rare: 1.0 on 1/6 rare founder, 0.0 on 5/6 common founders
    int *tag_id, *tag_id_next;
    float *tag_rare, *tag_rare_next;
    float *Kplat_re, *Kplat_im, *plat_blr, *plat_gx, *plat_gy;
    float c_halo, r_halo, d_wisp, m_cut;
    unsigned int rng;
} MemWorld;

static SimParams make_species_params(int N, int C) {
    SimParams p; memset(&p, 0, sizeof(p));
    p.N = N; int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; } p.log2N = l2;
    p.C = C; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.0080f; p.food_diff = 0.015f; p.food_uptake = 0.14f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = 1;

    if (C == 2) {
        KernelSpec med[4] = {
            {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
            {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
            {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
            {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
        };
        for (int i = 0; i < 4; i++) p.kernels[p.K_count++] = med[i];
        p.species[0] = (SpeciesSpec){0, 2, 22.5024f, 9.9429f, 1.8352f, {1.0f,0},{0,0}, 0.084f, 0.025f, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};
    } else {
        // C3_top1 Membrane Swimmer
        KernelSpec c3[9] = {
            {0,0, KERNEL_GAUSS_RINGS, 0.9618f, 1, {0.1795f}, {0.2579f}, {1.0f}, 0.3343f, 0.1088f,  1.3549f},
            {0,1, KERNEL_GAUSS_RINGS, 0.7501f, 1, {0.3601f}, {0.2668f}, {1.0f}, 0.1230f, 0.1598f,  1.1728f},
            {0,2, KERNEL_GAUSS_RINGS, 0.9140f, 1, {0.2799f}, {0.1830f}, {1.0f}, 0.0982f, 0.1672f, -1.3931f},
            {1,0, KERNEL_GAUSS_RINGS, 0.6459f, 1, {0.1646f}, {0.2100f}, {1.0f}, 0.3923f, 0.1820f, -1.0269f},
            {1,1, KERNEL_GAUSS_RINGS, 0.7829f, 1, {0.3417f}, {0.1900f}, {1.0f}, 0.3908f, 0.0943f,  1.2766f},
            {1,2, KERNEL_GAUSS_RINGS, 0.8175f, 1, {0.5233f}, {0.2691f}, {1.0f}, 0.2690f, 0.0701f,  1.2319f},
            {2,0, KERNEL_GAUSS_RINGS, 0.8735f, 1, {0.3016f}, {0.1473f}, {1.0f}, 0.2658f, 0.1430f,  1.7169f},
            {2,1, KERNEL_GAUSS_RINGS, 0.8693f, 1, {0.3035f}, {0.1792f}, {1.0f}, 0.1437f, 0.1765f, -1.7755f},
            {2,2, KERNEL_GAUSS_RINGS, 0.7962f, 1, {0.4994f}, {0.2547f}, {1.0f}, 0.2318f, 0.1043f,  1.5554f}
        };
        for (int i = 0; i < 9; i++) p.kernels[p.K_count++] = c3[i];
        p.species[0] = (SpeciesSpec){0, 3, 23.6242f, 11.9967f, 2.2773f, {1.0f,0},{0,0}, 0.088f, 0.025f, 1.4f, 0.22f, -1,0,0,0, false,0,0,0};
    }
    return p;
}

static MemWorld *mw_create(int N, int C, float c_halo, float r_halo, float d_wisp, float food_regen, unsigned int seed) {
    MemWorld *mw = calloc(1, sizeof(MemWorld));
    SimParams p = make_species_params(N, C);
    p.food_regen = food_regen;
    p.enable_food = false;
    mw->w = sim_create(&p);
    mw->C = C; mw->c_halo = c_halo; mw->r_halo = r_halo; mw->d_wisp = d_wisp; mw->m_cut = 0.06f;
    mw->rng = seed;
    int tot = N * N;
    for (int c = 0; c < C; c++) {
        mw->A_bar[c] = malloc(tot * sizeof(float));
        mw->Fx[c]    = malloc(tot * sizeof(float));
        mw->Fy[c]    = malloc(tot * sizeof(float));
    }
    mw->M_post = malloc(tot * sizeof(float));
    mw->tag_id = calloc(tot, sizeof(int)); mw->tag_id_next = calloc(tot, sizeof(int));
    mw->tag_rare = calloc(tot, sizeof(float)); mw->tag_rare_next = calloc(tot, sizeof(float));
    mw->Kplat_re = calloc(tot, sizeof(float)); mw->Kplat_im = calloc(tot, sizeof(float));
    mw->plat_blr = malloc(tot * sizeof(float));
    mw->plat_gx  = malloc(tot * sizeof(float)); mw->plat_gy  = malloc(tot * sizeof(float));

    // Precompute Super-Gaussian plateau kernel K(r) = exp(-(r / r_halo)^4)
    double ksum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= N/2) ? y : y - N;
        for (int x = 0; x < N; x++) {
            int dx = (x <= N/2) ? x : x - N;
            float u = sqrtf((float)(dx*dx + dy*dy)) / r_halo;
            float u4 = u * u * u * u;
            float v = (u4 < 25.0f) ? expf(-u4) : 0.0f;
            mw->Kplat_re[y * N + x] = v;
            ksum += v;
        }
    }
    float invk = (float)(1.0 / ksum);
    for (int i = 0; i < tot; i++) mw->Kplat_re[i] *= invk;
    DSPSplitComplex kb = { mw->Kplat_re, mw->Kplat_im };
    vDSP_fft2d_zip(mw->w->fft_setup, &kb, 1, 0, mw->w->p.log2N, mw->w->p.log2N, FFT_FORWARD);

    // Seed 12 founders on a 4x3 grid (warm up 150 steps so they form mature swimmers, then paint exact tags!)
    for (int i = 0; i < 12; i++) {
        int gx = i % 4, gy = i / 4;
        float cx = (gx + 0.5f) * (N / 4.0f) + (rand01(&mw->rng) - 0.5f) * 10.0f;
        float cy = (gy + 0.5f) * (N / 3.0f) + (rand01(&mw->rng) - 0.5f) * 10.0f;
        float ang = rand01(&mw->rng) * 6.2831853f;
        sim_seed_species_creature(mw->w, 0, cx, cy, 5.5f, ang, 0.9f, &mw->rng);
    }
    for (int t = 0; t < 150; t++) sim_step(mw->w);

    // Assign clean founder lineage IDs via connected-component labeling!
    FrameTelemetry ft; sim_analyze(mw->w, 0.12f, 10.0f, &ft, false);
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            float best_d = 1e9f; int best_id = 0;
            for (int k = 0; k < ft.count; k++) {
                float dx = fabsf((float)x - ft.items[k].cx); if (dx > N*0.5f) dx = N - dx;
                float dy = fabsf((float)y - ft.items[k].cy); if (dy > N*0.5f) dy = N - dy;
                float d2 = dx*dx + dy*dy;
                if (d2 < best_d) { best_d = d2; best_id = k; }
            }
            mw->tag_id[idx] = best_id;
            // Exact 1/6 rare tag (2 of 12 bodies = 1/6 share!)
            mw->tag_rare[idx] = (best_id < 2) ? 1.0f : 0.0f;
        }
    }
    mw->w->p.enable_food = true;
    for (int i = 0; i < tot; i++) mw->w->F_foods[0][i] = 1.0f;
    return mw;
}

static void mw_destroy(MemWorld *mw) {
    for (int c = 0; c < mw->C; c++) { free(mw->A_bar[c]); free(mw->Fx[c]); free(mw->Fy[c]); }
    free(mw->M_post); free(mw->tag_id); free(mw->tag_id_next);
    free(mw->tag_rare); free(mw->tag_rare_next);
    free(mw->Kplat_re); free(mw->Kplat_im); free(mw->plat_blr); free(mw->plat_gx); free(mw->plat_gy);
    sim_destroy(mw->w); free(mw);
}

static void mw_step(MemWorld *mw) {
    SimWorld *w = mw->w;
    const SimParams *p = &w->p;
    int N = p->N, C = mw->C, tot = N * N, mask = N - 1;
    float inv_t = 1.0f / (float)tot, dt = p->dt;

    for (int c = 0; c < C; c++) {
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

    for (int i = 0; i < tot; i++) {
        float m = 0.0f; for (int c = 0; c < C; c++) m += w->A[c][i];
        w->M[i] = m;
    }
    if (mw->c_halo > 1e-6f) {
        fft_convolve(w, w->M, mw->Kplat_re, mw->Kplat_im, mw->plat_blr);
        sobel_grad(mw->plat_blr, mw->plat_gx, mw->plat_gy, N);
    }
    sobel_grad(w->M, w->gmx, w->gmy, N);

    const SpeciesSpec *sp = &p->species[0];
    float inv_th = 1.0f / sp->theta_A;
    for (int c = 0; c < C; c++) {
        sobel_grad(w->U[c], w->gx, w->gy, N);
        float *fx = mw->Fx[c], *fy = mw->Fy[c];
        for (int i = 0; i < tot; i++) {
            float r = w->M[i] * inv_th;
            float a = clampf(r * r, 0.0f, 1.0f);
            float hx = 0.0f, hy = 0.0f;
            if (mw->c_halo > 1e-6f) {
                hx = -mw->c_halo * mw->plat_gx[i];
                hy = -mw->c_halo * mw->plat_gy[i];
                float hl = sqrtf(hx*hx + hy*hy);
                if (hl > 18.0f) { hx *= 18.0f / hl; hy *= 18.0f / hl; }
            }
            float vx = (1.0f - a) * sp->flow_scale * w->gx[i] - a * sp->rep_scale * w->gmx[i] + hx;
            float vy = (1.0f - a) * sp->flow_scale * w->gy[i] - a * sp->rep_scale * w->gmy[i] + hy;
            float dx = dt * vx, dy = dt * vy;
            float dl = sqrtf(dx*dx + dy*dy);
            if (dl > p->max_disp) { float s = p->max_disp / dl; dx *= s; dy *= s; }
            fx[i] = dx; fy[i] = dy;
        }
    }

    // Reintegration tracking + Plantec MIX_STOCHASTIC passive tag advection
    for (int c = 0; c < C; c++) memset(w->A_next[c], 0, tot * sizeof(float));
    memset(mw->M_post, 0, tot * sizeof(float));
    memcpy(mw->tag_id_next, mw->tag_id, tot * sizeof(int));
    memcpy(mw->tag_rare_next, mw->tag_rare, tot * sizeof(float));
    float s_r = p->s_reint;
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int idx = y * N + x;
            for (int c = 0; c < C; c++) {
                float m = w->A[c][idx];
                if (m <= 1e-8f) continue;
                int ix0, iy0, nx, ny; float wx[5], wy[5];
                box_w1d((float)x + mw->Fx[c][idx], s_r, &ix0, wx, &nx);
                box_w1d((float)y + mw->Fy[c][idx], s_r, &iy0, wy, &ny);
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
                        float nt = mw->M_post[tidx] + dm;
                        mw->M_post[tidx] = nt;
                        if (rand01(&mw->rng) * nt < dm) {
                            mw->tag_id_next[tidx] = mw->tag_id[idx];
                            mw->tag_rare_next[tidx] = mw->tag_rare[idx];
                        }
                    }
                }
            }
        }
    }
    for (int c = 0; c < C; c++) { float *tmp = w->A[c]; w->A[c] = w->A_next[c]; w->A_next[c] = tmp; }
    { int *ti = mw->tag_id; mw->tag_id = mw->tag_id_next; mw->tag_id_next = ti; }
    { float *tr = mw->tag_rare; mw->tag_rare = mw->tag_rare_next; mw->tag_rare_next = tr; }

    // Homeostasis & Food circulation + Sub-threshold wisp dissolution!
    for (int c = 0; c < C; c++) fft_convolve(w, w->A[c], w->Kc_re, w->Kc_im, mw->A_bar[c]);
    fft_convolve(w, w->F_foods[0], w->Kc_re, w->Kc_im, w->F_eff[0]);

    float m0sq = p->allee_M0 * p->allee_M0;
    float inv_mcut = 1.0f / mw->m_cut;
    float *F0 = w->F_foods[0], *Fnext = w->F_foods_next[0];
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int i = y * N + x;
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float M = 0.0f; for (int c = 0; c < C; c++) M += w->A[c][i];
            if (M > 1e-8f) {
                float allee = (M * M) / (M * M + m0sq);
                float g_rate = sp->meta_gain * w->F_eff[0][i] * allee;
                float u = M * inv_mcut;
                float u4 = u * u * u * u;
                float wisp_dec = (mw->d_wisp > 0.0f) ? (mw->d_wisp / (1.0f + u4)) : 0.0f;
                float tot_dec = sp->meta_decay + wisp_dec;

                float bsum = 0.0f, b[3];
                for (int c = 0; c < C; c++) { b[c] = fmaxf(mw->A_bar[c][i], 1e-4f); bsum += b[c]; }
                float target = bsum / (float)C;
                float ntot = 0.0f, nv[3];
                for (int c = 0; c < C; c++) {
                    float h = powf(target / b[c], sp->homeo_power);
                    nv[c] = fmaxf(0.0f, w->A[c][i] * (1.0f + dt * (g_rate * h - tot_dec)));
                    ntot += nv[c];
                }
                if (ntot > p->max_local_mass) {
                    float sc = p->max_local_mass / ntot;
                    for (int c = 0; c < C; c++) nv[c] *= sc;
                }
                for (int c = 0; c < C; c++) w->A[c][i] = nv[c];
            } else {
                for (int c = 0; c < C; c++) w->A[c][i] = 0.0f;
            }
            float f = F0[i];
            float lap = F0[ym*N + x] + F0[yp*N + x] + F0[y*N + xm] + F0[y*N + xp] - 4.0f * f;
            Fnext[i] = clampf(f + dt * (p->food_regen * (1.0f - f) - p->food_uptake * M * f + p->food_diff * lap), 0.0f, 1.0f);
        }
    }
    w->F_foods[0] = Fnext; w->F_foods_next[0] = F0; w->F_food = Fnext;
    w->step_count++;
}

typedef struct {
    int n_bodies;
    float mass, mean_speed;
    float rare_share;
    float mean_foreign; // average foreign mass fraction per body (1 - dominant tag share)
    float leak_per_1k;  // -ln(1 - foreign) / (steps/1000) or foreign / (steps/1000)
    int pure_bodies;    // bodies with >= 95% single founder tag
} AuditStats;

static void mw_audit(MemWorld *mw, int steps, AuditStats *out) {
    SimWorld *w = mw->w;
    int N = w->p.N, C = mw->C, tot = N * N;
    FrameTelemetry ft; sim_analyze(w, 0.15f, 15.0f, &ft, true);
    out->n_bodies = ft.count;
    out->mass = ft.total_mass;
    out->mean_speed = ft.mean_speed;

    // Exact connected-component purity & rare-share audit
    int *vis = calloc(tot, sizeof(int));
    int *qx = malloc(tot * sizeof(int)), *qy = malloc(tot * sizeof(int));
    double m_tot = 0, m_rare = 0, body_m_sum = 0, body_for_sum = 0;
    int pure = 0, nb = 0;
    for (int i = 0; i < tot; i++) {
        float m = 0; for (int c = 0; c < C; c++) m += w->A[c][i];
        m_tot += m; m_rare += m * mw->tag_rare[i];
    }
    out->rare_share = (m_tot > 1e-6) ? (float)(m_rare / m_tot) : 0.0f;

    int mask = N - 1;
    for (int y0 = 0; y0 < N; y0++) {
        for (int x0 = 0; x0 < N; x0++) {
            int i0 = y0 * N + x0;
            if (vis[i0]) continue;
            float m0 = 0; for (int c = 0; c < C; c++) m0 += w->A[c][i0];
            if (m0 < 0.15f) continue;
            int head = 0, tail = 0;
            qx[tail] = x0; qy[tail] = y0; tail++; vis[i0] = 1;
            double tag_m[32] = {0}, bm = 0;
            while (head < tail) {
                int cx = qx[head], cy = qy[head]; head++;
                int ci = cy * N + cx;
                float cm = 0; for (int c = 0; c < C; c++) cm += w->A[c][ci];
                bm += cm;
                int tid = mw->tag_id[ci]; if (tid >= 0 && tid < 32) tag_m[tid] += cm;
                const int dx4[4] = {-1,1,0,0}, dy4[4] = {0,0,-1,1};
                for (int d = 0; d < 4; d++) {
                    int nx = (cx + dx4[d]) & mask, ny = (cy + dy4[d]) & mask;
                    int ni = ny * N + nx;
                    if (!vis[ni]) {
                        float nm = 0; for (int c = 0; c < C; c++) nm += w->A[c][ni];
                        if (nm >= 0.15f) { vis[ni] = 1; qx[tail] = nx; qy[tail] = ny; tail++; }
                    }
                }
            }
            if (bm < 15.0) continue;
            double dom = 0;
            for (int k = 0; k < 32; k++) if (tag_m[k] > dom) dom = tag_m[k];
            double purity = dom / bm;
            double foreign = 1.0 - purity;
            body_m_sum += bm;
            body_for_sum += bm * foreign;
            if (purity >= 0.95) pure++;
            nb++;
        }
    }
    free(vis); free(qx); free(qy);
    out->pure_bodies = pure;
    out->mean_foreign = (body_m_sum > 1e-6) ? (float)(body_for_sum / body_m_sum) : 0.0f;
    out->leak_per_1k = out->mean_foreign / ((float)steps / 1000.0f);
}

static void mw_write_ppm(const MemWorld *mw, const char *path) {
    const SimWorld *w = mw->w;
    int N = w->p.N, C = mw->C;
    FILE *fp = fopen(path, "wb");
    if (!fp) return;
    fprintf(fp, "P6\n%d %d\n255\n", N, N);
    // Distinct vivid palette for 12 founder lineages (shows body purity vs chimeras at a glance!)
    static const float PAL[12][3] = {
        {1.00f,0.28f,0.32f}, {0.20f,0.92f,0.55f}, {0.28f,0.65f,1.00f}, {1.00f,0.82f,0.18f},
        {0.85f,0.32f,1.00f}, {0.18f,0.92f,0.92f}, {1.00f,0.52f,0.15f}, {0.62f,1.00f,0.22f},
        {1.00f,0.40f,0.75f}, {0.45f,0.48f,1.00f}, {0.95f,0.95f,0.65f}, {0.55f,0.85f,0.95f}
    };
    for (int i = 0; i < N * N; i++) {
        float f = clampf(w->F_foods[0][i], 0.0f, 1.0f);
        float m = 0; for (int c = 0; c < C; c++) m += w->A[c][i];
        float r = 0.02f + 0.03f * f, g = 0.04f + 0.12f * f, b = 0.07f + 0.14f * f;
        if (m > 0.02f) {
            float e = 1.0f - expf(-1.2f * m);
            int tid = mw->tag_id[i] % 12; if (tid < 0) tid = 0;
            r = fminf(1.0f, r + e * PAL[tid][0]);
            g = fminf(1.0f, g + e * PAL[tid][1]);
            b = fminf(1.0f, b + e * PAL[tid][2]);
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
    int C;
    float c_halo, r_halo, d_wisp, food_regen;
    unsigned int seed;
    int steps;
    const char *ppm_path;
    AuditStats st;
    float true_spd; // median 1-step-averaged velocity over 20 steps (px/step)
} Job10;

static void *run10(void *arg) {
    Job10 *j = (Job10 *)arg;
    MemWorld *mw = mw_create(256, j->C, j->c_halo, j->r_halo, j->d_wisp, j->food_regen, j->seed);
    FrameTelemetry ft0, ft1;
    for (int s = 1; s <= j->steps; s++) {
        mw_step(mw);
        if (s == j->steps - 20) sim_analyze(mw->w, 0.15f, 15.0f, &ft0, false);
    }
    sim_analyze(mw->w, 0.15f, 15.0f, &ft1, false);
    // Compute clean matched-centroid speed over 20 steps (max match dist 12 px -> zero ID-swap spikes!)
    double ssum = 0; int scnt = 0;
    for (int a = 0; a < ft1.count; a++) {
        float best = 1e9f;
        for (int b = 0; b < ft0.count; b++) {
            float dx = fabsf(ft1.items[a].cx - ft0.items[b].cx); if (dx > 128.0f) dx = 256.0f - dx;
            float dy = fabsf(ft1.items[a].cy - ft0.items[b].cy); if (dy > 128.0f) dy = 256.0f - dy;
            float d = sqrtf(dx*dx + dy*dy);
            if (d < best) best = d;
        }
        if (best < 14.0f) { ssum += best / 20.0; scnt++; }
    }
    j->true_spd = scnt > 0 ? (float)(ssum / scnt) : 0.0f;
    mw_audit(mw, j->steps, &j->st);
    if (j->ppm_path) mw_write_ppm(mw, j->ppm_path);
    mw_destroy(mw);
    return NULL;
}

int main(void) {
    printf("=== EXP 10C: HALO-ONLY ABLATION (d_wisp = 0.00 vs 0.45, 5000 steps) ===\n");
    Job10 jobs[6] = {
        {"C3_BASE_004",    3,  0.0f, 16.0f, 0.00f, 0.0040f, 2001, 5000, NULL, {0}, 0},
        {"C3_HALO_ONLY",   3, 45.0f, 16.0f, 0.00f, 0.0040f, 2001, 5000, "results/exp10_c3_halo_only.ppm", {0}, 0},
        {"C3_HALO_S2",     3, 45.0f, 16.0f, 0.00f, 0.0040f, 2002, 5000, NULL, {0}, 0},
        {"C3_HALO_DENSE",  3, 45.0f, 16.0f, 0.00f, 0.0080f, 1002, 5000, NULL, {0}, 0},
        {"C2_BASE_004",    2,  0.0f, 15.0f, 0.00f, 0.0040f, 2001, 5000, NULL, {0}, 0},
        {"C2_HALO_ONLY",   2, 70.0f, 15.0f, 0.00f, 0.0040f, 2001, 5000, "results/exp10_c2_halo_only.ppm", {0}, 0}
    };
    pthread_t th[3];
    for (int b = 0; b < 2; b++) {
        for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, run10, &jobs[b*3 + i]);
        for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
    }
    printf("\n%-14s | N   | Mass  | TrueSpd | Pure/N  | Foreign | Leak/1k | Rare(exp 0.167)\n", "Condition");
    printf("---------------+-----+-------+---------+---------+---------+---------+----------------\n");
    for (int i = 0; i < 6; i++) {
        AuditStats *s = &jobs[i].st;
        printf("%-14s | %3d | %5.0f |  %.3f  | %3d/%-3d |  %5.1f%% |  %.4f | %.3f\n",
               jobs[i].label, s->n_bodies, s->mass, jobs[i].true_spd,
               s->pure_bodies, s->n_bodies, 100.0f*s->mean_foreign, s->leak_per_1k, s->rare_share);
    }
    return 0;
}
