#include "porg_core.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float porg_rand01(unsigned int *state) {
    unsigned int x = *state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *state = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}

static float porg_randn(unsigned int *state) {
    float u1 = porg_rand01(state);
    float u2 = porg_rand01(state);
    return sqrtf(-2.0f * logf(u1 + 1e-7f)) * cosf(6.28318530718f * u2);
}

static void *alloc_f32(size_t n) {
    void *p = aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

// =========================================================================
// Default Medusa (C2_top1) genome & EXP3B C2mot_e076 parameters
// =========================================================================
PorgGenome porg_medusa_genome(void) {
    PorgGenome g;
    memset(&g, 0, sizeof(g));
    g.R = 13.0f;
    g.flow_scale = 22.5024f;
    g.rep_scale  = 9.9429f;
    g.theta_A    = 1.8352f;
    g.n_steric   = 2.0f;
    g.neut[0] = 1.0f; g.neut[1] = 1.0f; g.neut[2] = 1.0f;
    KernelSpec med[4] = {
        {0, 0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {0, 1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {1, 0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {1, 1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    memcpy(g.kernels, med, sizeof(med));
    return g;
}

PorgParams porg_default_params(int N, unsigned int seed) {
    PorgParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N;
    while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
    p.max_orgs = (N >= 512) ? 384 : 192;
    p.n_threads = 1;

    p.dt = 0.25f;
    p.s_reint = 0.55f;
    p.max_disp = 1.6f;
    p.disable_steric = false;

    // EXP3B C2mot_e076 ecology
    p.enable_food = true;
    p.eta = 0.076f;
    p.mu_decay = 0.026f;
    p.r_F = 0.005f;
    p.kappa = 0.14f;
    p.D_F = 0.015f;
    p.allee_M0 = 0.22f;
    p.homeo_power = 1.5f;
    p.food_circ_radius = 9.0f;
    p.max_local_mass = 6.0f;

    // Bookkeeping (every L = 20 steps, W1f starvation death)
    p.enable_bookkeeping = true;
    p.bookkeep_interval = 20;
    p.M1_ref = 159.6f;
    p.comp_thresh = 0.08f;
    p.viable_frac = 0.40f;
    p.split_hold_steps = 100;
    p.border_band = 8;
    p.starve_frac = 0.60f;
    p.starve_hold_steps = 200;
    p.tiny_death_frac = 0.10f;
    p.relative_starve = false;

    p.enable_mutation = false;
    p.mut_sigma = 0.06f;
    p.mut_genes_per_birth = 2;
    p.seed = seed ? seed : 12345u;
    return p;
}

// =========================================================================
// Exact sim_core.c math primitives (kernel eval, Sobel, box reintegration)
// =========================================================================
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

static void build_gaussian_fft(FFTSetup setup, int N, int log2N, float sig, float *re, float *im) {
    int total = N * N, half = N / 2;
    memset(re, 0, total * sizeof(float));
    memset(im, 0, total * sizeof(float));
    float inv2s2 = 1.0f / (2.0f * sig * sig);
    double sum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= half) ? y : (y - N);
        for (int x = 0; x < N; x++) {
            int dx = (x <= half) ? x : (x - N);
            float v = expf(-(float)(dx * dx + dy * dy) * inv2s2);
            re[y * N + x] = v;
            sum += v;
        }
    }
    if (sum > 1e-12) {
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < total; i++) re[i] *= inv;
    }
    DSPSplitComplex buf = { re, im };
    vDSP_fft2d_zip(setup, &buf, 1, 0, log2N, log2N, FFT_FORWARD);
}

static void compute_sobel_grad(const float *f, float *gx, float *gy, int N) {
    int mask = N - 1;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = f + ym * N, *r0 = f + y * N, *rp = f + yp * N;
        float *ogx = gx + y * N, *ogy = gy + y * N;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float tl = rm[xm], tc = rm[x], tr = rm[xp];
            float ml = r0[xm],             mr = r0[xp];
            float bl = rp[xm], bc = rp[x], br = rp[xp];
            ogx[x] = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f;
            ogy[x] = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f;
        }
    }
}

static inline void box_weights_1d_rel(int x, float dx, float s, int *j0, float w[5], int *count) {
    int dc = (int)floorf(dx + 0.5f);
    int r = (int)ceilf(s + 0.5f);
    if (r > 2) r = 2;
    *j0 = x + dc - r;
    int n = 2 * r + 1;
    *count = n;
    float frac = dx - (float)dc;
    float lo = frac - s, hi = frac + s, inv_w = 1.0f / (2.0f * s);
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

static void fft_convolve_2d(FFTSetup setup, int N, int log2N,
                            const float *src, const float *kr, const float *ki,
                            float *tmp_re, float *tmp_im, float *dst) {
    int total = N * N;
    float inv = 1.0f / (float)total;
    memcpy(tmp_re, src, total * sizeof(float));
    memset(tmp_im, 0, total * sizeof(float));
    DSPSplitComplex buf = { tmp_re, tmp_im };
    DSPSplitComplex ker = { (float *)kr, (float *)ki };
    vDSP_fft2d_zip(setup, &buf, 1, 0, log2N, log2N, FFT_FORWARD);
    vDSP_zvmul(&buf, 1, &ker, 1, &buf, 1, total, 1);
    vDSP_fft2d_zip(setup, &buf, 1, 0, log2N, log2N, FFT_INVERSE);
    for (int i = 0; i < total; i++) {
        float v = tmp_re[i] * inv;
        dst[i] = v > 0.0f ? v : 0.0f;
    }
}

// =========================================================================
// Lifecycle
// =========================================================================
static void alloc_scratch(PorgScratch *s) {
    int tt = PORG_TILE_SIZE * PORG_TILE_SIZE;
    for (int c = 0; c < PORG_CHANNELS; c++) {
        s->A_next[c] = alloc_f32(tt);
        s->A_re[c]   = alloc_f32(tt);
        s->A_im[c]   = alloc_f32(tt);
        s->U[c]      = alloc_f32(tt);
        s->A_bar[c]  = alloc_f32(tt);
    }
    s->M_own   = alloc_f32(tt);
    s->M_tilde = alloc_f32(tt);
    s->gx  = alloc_f32(tt); s->gy  = alloc_f32(tt);
    s->gmx = alloc_f32(tt); s->gmy = alloc_f32(tt);
    s->tmp_re = alloc_f32(tt); s->tmp_im = alloc_f32(tt);
    s->F_tile = alloc_f32(tt);
}

static void free_scratch(PorgScratch *s) {
    for (int c = 0; c < PORG_CHANNELS; c++) {
        free(s->A_next[c]); free(s->A_re[c]); free(s->A_im[c]);
        free(s->U[c]); free(s->A_bar[c]);
    }
    free(s->M_own); free(s->M_tilde);
    free(s->gx); free(s->gy); free(s->gmx); free(s->gmy);
    free(s->tmp_re); free(s->tmp_im); free(s->F_tile);
}

PorgWorld *porg_create(const PorgParams *params) {
    PorgWorld *pw = calloc(1, sizeof(PorgWorld));
    pw->p = *params;
    if (pw->p.max_orgs <= 0 || pw->p.max_orgs > PORG_MAX_ORGS) pw->p.max_orgs = 256;
    if (pw->p.n_threads < 1) pw->p.n_threads = 1;
    if (pw->p.n_threads > 3) pw->p.n_threads = 3; // Strict 3-thread cap

    int N = pw->p.N, wtot = N * N;
    int T = PORG_TILE_SIZE, ttot = T * T;
    pw->rng = pw->p.seed ? pw->p.seed : 12345u;
    pw->next_id = 1;

    pw->fft_world = vDSP_create_fftsetup(pw->p.log2N, FFT_RADIX2);
    pw->fft_tile  = vDSP_create_fftsetup(PORG_TILE_LOG2, FFT_RADIX2);

    pw->F      = alloc_f32(wtot);
    pw->F_next = alloc_f32(wtot);
    pw->F_eff  = alloc_f32(wtot);
    pw->Mw     = alloc_f32(wtot);
    pw->Kc_world_re = alloc_f32(wtot);
    pw->Kc_world_im = alloc_f32(wtot);
    pw->wtmp_re = alloc_f32(wtot);
    pw->wtmp_im = alloc_f32(wtot);
    for (int i = 0; i < wtot; i++) pw->F[i] = 1.0f;

    pw->Kc_tile_re = alloc_f32(ttot);
    pw->Kc_tile_im = alloc_f32(ttot);

    float sig = pw->p.food_circ_radius > 0.5f ? pw->p.food_circ_radius : 9.0f;
    build_gaussian_fft(pw->fft_world, N, pw->p.log2N, sig, pw->Kc_world_re, pw->Kc_world_im);
    build_gaussian_fft(pw->fft_tile,  T, PORG_TILE_LOG2, sig, pw->Kc_tile_re,  pw->Kc_tile_im);

    pw->max_orgs = pw->p.max_orgs;
    pw->orgs = calloc(pw->max_orgs, sizeof(PorgOrg));

    pw->n_scratch = pw->p.n_threads;
    for (int s = 0; s < pw->n_scratch; s++) alloc_scratch(&pw->scratch[s]);
    return pw;
}

static void free_org_buffers(PorgOrg *org) {
    for (int c = 0; c < PORG_CHANNELS; c++) { free(org->A[c]); org->A[c] = NULL; }
    for (int k = 0; k < PORG_KERNELS; k++) {
        free(org->K_re[k]); org->K_re[k] = NULL;
        free(org->K_im[k]); org->K_im[k] = NULL;
    }
}

void porg_destroy(PorgWorld *pw) {
    if (!pw) return;
    if (pw->fft_world) vDSP_destroy_fftsetup(pw->fft_world);
    if (pw->fft_tile)  vDSP_destroy_fftsetup(pw->fft_tile);
    free(pw->F); free(pw->F_next); free(pw->F_eff); free(pw->Mw);
    free(pw->Kc_world_re); free(pw->Kc_world_im);
    free(pw->wtmp_re); free(pw->wtmp_im);
    free(pw->Kc_tile_re); free(pw->Kc_tile_im);
    for (int i = 0; i < pw->max_orgs; i++) free_org_buffers(&pw->orgs[i]);
    free(pw->orgs);
    for (int s = 0; s < pw->n_scratch; s++) free_scratch(&pw->scratch[s]);
    free(pw);
}

// =========================================================================
// Organism management
// =========================================================================
void porg_rebuild_org_kernels(PorgWorld *pw, PorgOrg *org) {
    int T = PORG_TILE_SIZE, ttot = T * T, half = T / 2;
    for (int k = 0; k < PORG_KERNELS; k++) {
        if (!org->K_re[k]) org->K_re[k] = alloc_f32(ttot);
        if (!org->K_im[k]) org->K_im[k] = alloc_f32(ttot);
        float *kre = org->K_re[k], *kim = org->K_im[k];
        memset(kre, 0, ttot * sizeof(float));
        memset(kim, 0, ttot * sizeof(float));
        double sum = 0.0;
        for (int y = 0; y < T; y++) {
            int dy = (y <= half) ? y : (y - T);
            for (int x = 0; x < T; x++) {
                int dx = (x <= half) ? x : (x - T);
                float dist = sqrtf((float)(dx * dx + dy * dy));
                float v = eval_kernel_val(&org->genome.kernels[k], dist, org->genome.R);
                kre[y * T + x] = v;
                sum += v;
            }
        }
        if (sum > 1e-12) {
            float inv = (float)(1.0 / sum);
            for (int i = 0; i < ttot; i++) kre[i] *= inv;
        }
        DSPSplitComplex kbuf = { kre, kim };
        vDSP_fft2d_zip(pw->fft_tile, &kbuf, 1, 0, PORG_TILE_LOG2, PORG_TILE_LOG2, FFT_FORWARD);
    }
    org->kernels_dirty = false;
}

static void mutate_one_gene(PorgGenome *g, int idx, float sig, unsigned int *rng) {
    float mult = expf(sig * porg_randn(rng));
    if (idx < 20) {
        int k = idx / 5, f = idx % 5;
        if (f == 0)      g->kernels[k].R_rel      = clampf(g->kernels[k].R_rel      * mult, 0.40f, 1.35f);
        else if (f == 1) g->kernels[k].ring_r[0]  = clampf(g->kernels[k].ring_r[0]  * mult, 0.12f, 0.85f);
        else if (f == 2) g->kernels[k].mu         = clampf(g->kernels[k].mu         * mult, 0.03f, 0.90f);
        else if (f == 3) g->kernels[k].sigma      = clampf(g->kernels[k].sigma      * mult, 0.03f, 0.50f);
        else             g->kernels[k].h          = clampf(g->kernels[k].h          * mult, 0.15f, 2.80f);
    } else if (idx == 20) {
        g->flow_scale = clampf(g->flow_scale * mult, 6.0f, 55.0f);
    } else if (idx == 21) {
        g->rep_scale  = clampf(g->rep_scale  * mult, 2.5f, 28.0f);
    } else if (idx == 22) {
        g->theta_A    = clampf(g->theta_A    * mult, 0.60f, 3.80f);
    }
}

static void mutate_genome_lognormal(PorgGenome *g, float sig, int n_genes, unsigned int *rng) {
    if (sig <= 0.0f) return;
    const int N_PHYS = 23;
    if (n_genes <= 0 || n_genes >= N_PHYS) {
        for (int i = 0; i < N_PHYS; i++) mutate_one_gene(g, i, sig, rng);
        for (int j = 0; j < 3; j++) g->neut[j] = clampf(g->neut[j] * expf(sig * porg_randn(rng)), 0.10f, 10.0f);
    } else {
        for (int m = 0; m < n_genes; m++) {
            int idx = (int)(porg_rand01(rng) * (float)N_PHYS);
            if (idx >= N_PHYS) idx = N_PHYS - 1;
            mutate_one_gene(g, idx, sig, rng);
        }
        // Matched per-gene mutation probability on each neutral control gene!
        float p_gene = (float)n_genes / (float)N_PHYS;
        for (int j = 0; j < 3; j++) {
            if (porg_rand01(rng) < p_gene) {
                g->neut[j] = clampf(g->neut[j] * expf(sig * porg_randn(rng)), 0.10f, 10.0f);
            }
        }
    }
}

int porg_spawn_empty(PorgWorld *pw, const PorgGenome *g, int ox, int oy, int parent_id, int generation) {
    int slot = -1;
    for (int i = 0; i < pw->max_orgs; i++) {
        if (!pw->orgs[i].alive) { slot = i; break; }
    }
    if (slot < 0) {
        pw->slot_overflows++;
        return -1;
    }
    int maskN = pw->p.N - 1;
    int ttot = PORG_TILE_SIZE * PORG_TILE_SIZE;
    PorgOrg *org = &pw->orgs[slot];
    for (int c = 0; c < PORG_CHANNELS; c++) {
        if (!org->A[c]) org->A[c] = alloc_f32(ttot);
        else memset(org->A[c], 0, ttot * sizeof(float));
    }
    org->alive = true;
    org->id = pw->next_id++;
    org->parent_id = parent_id;
    org->founder_id = (parent_id == 0) ? org->id : 0;
    org->generation = generation;
    org->birth_step = pw->step_count;
    org->ox = ox & maskN;
    org->oy = oy & maskN;
    org->genome = *g;
    org->kernels_dirty = true;
    org->multi_comp_steps = 0;
    org->starve_steps = 0;
    org->last_mass = 0.0f;
    org->peak_mass = 0.0f;
    org->has_prev_pos = false;
    org->clean_steps = 0;
    org->last_speed = 0.0f;
    porg_rebuild_org_kernels(pw, org);
    return slot;
}

int porg_seed_medusa(PorgWorld *pw, const PorgGenome *g, float wx, float wy, float angle) {
    int T = PORG_TILE_SIZE, half = T / 2, maskT = T - 1, maskN = pw->p.N - 1;
    int ox = ((int)roundf(wx) - half) & maskN;
    int oy = ((int)roundf(wy) - half) & maskN;
    int slot = porg_spawn_empty(pw, g, ox, oy, 0, 0);
    if (slot < 0) return -1;

    PorgOrg *org = &pw->orgs[slot];
    float radius = 5.5f, amp = 0.9f;
    float cx = (float)half, cy = (float)half;
    float dx = cosf(angle) * radius * 0.65f;
    float dy = sinf(angle) * radius * 0.65f;
    float rblob = radius * 0.7f;
    int rad = (int)ceilf(rblob * 2.5f);
    float inv2r2 = 1.0f / (2.0f * rblob * rblob);
    for (int c = 0; c < 2; c++) {
        float bcx = (c == 0) ? (cx + dx) : (cx - dx);
        float bcy = (c == 0) ? (cy + dy) : (cy - dy);
        for (int jy = -rad; jy <= rad; jy++) {
            for (int jx = -rad; jx <= rad; jx++) {
                float r2 = (float)(jx * jx + jy * jy);
                float v = amp * expf(-r2 * inv2r2);
                int tx = ((int)roundf(bcx) + jx) & maskT;
                int ty = ((int)roundf(bcy) + jy) & maskT;
                org->A[c][ty * T + tx] += v;
            }
        }
    }
    int nrad = (int)ceilf(radius);
    for (int c = 0; c < 2; c++) {
        for (int jy = -nrad; jy <= nrad; jy++) {
            for (int jx = -nrad; jx <= nrad; jx++) {
                if (jx * jx + jy * jy <= nrad * nrad) {
                    int tx = (half + jx) & maskT;
                    int ty = (half + jy) & maskT;
                    org->A[c][ty * T + tx] *= (0.85f + 0.30f * porg_rand01(&pw->rng));
                }
            }
        }
    }
    porg_recenter_org(pw, org);
    float m = (float)porg_org_mass(org);
    org->last_mass = m;
    org->peak_mass = m;
    return slot;
}

// =========================================================================
// Exact circular-COM recentring (integer pixel roll, world origin updated)
// =========================================================================
static void recenter_org_with_buf(PorgWorld *pw, PorgOrg *org, float *tmp) {
    int T = PORG_TILE_SIZE, maskT = T - 1, maskN = pw->p.N - 1;
    const double two_pi_over_T = 6.2831853071795864769 / (double)T;
    double cx_c = 0.0, cx_s = 0.0, cy_c = 0.0, cy_s = 0.0, mtot = 0.0;
    double cos_tab[PORG_TILE_SIZE], sin_tab[PORG_TILE_SIZE];
    for (int i = 0; i < T; i++) {
        cos_tab[i] = cos((double)i * two_pi_over_T);
        sin_tab[i] = sin((double)i * two_pi_over_T);
    }
    for (int y = 0; y < T; y++) {
        const float *a0 = org->A[0] + y * T;
        const float *a1 = org->A[1] + y * T;
        double row_m = 0.0;
        for (int x = 0; x < T; x++) {
            double m = (double)a0[x] + (double)a1[x];
            if (m <= 0.0) continue;
            row_m += m;
            cx_c += m * cos_tab[x];
            cx_s += m * sin_tab[x];
        }
        mtot += row_m;
        cy_c += row_m * cos_tab[y];
        cy_s += row_m * sin_tab[y];
    }
    if (mtot <= 1e-12) return;

    double ax = atan2(cx_s, cx_c); if (ax < 0.0) ax += 6.2831853071795864769;
    double ay = atan2(cy_s, cy_c); if (ay < 0.0) ay += 6.2831853071795864769;
    int mx = (int)llround(ax / two_pi_over_T) & maskT;
    int my = (int)llround(ay / two_pi_over_T) & maskT;

    int dx = mx - (T / 2);
    if (dx >= T / 2) dx -= T;
    if (dx < -T / 2) dx += T;
    int dy = my - (T / 2);
    if (dy >= T / 2) dy -= T;
    if (dy < -T / 2) dy += T;
    if (dx == 0 && dy == 0) return;

    for (int c = 0; c < PORG_CHANNELS; c++) {
        const float *src = org->A[c];
        for (int y = 0; y < T; y++) {
            int sy = (y + dy) & maskT;
            const float *srow = src + sy * T;
            float *drow = tmp + y * T;
            for (int x = 0; x < T; x++) {
                drow[x] = srow[(x + dx) & maskT];
            }
        }
        memcpy(org->A[c], tmp, T * T * sizeof(float));
    }
    org->ox = (org->ox + dx) & maskN;
    org->oy = (org->oy + dy) & maskN;
}

void porg_recenter_org(PorgWorld *pw, PorgOrg *org) {
    recenter_org_with_buf(pw, org, pw->scratch[0].tmp_re);
}

// =========================================================================
// World mass scatter
// =========================================================================
void porg_scatter_world_mass(PorgWorld *pw) {
    int N = pw->p.N, maskN = N - 1, T = PORG_TILE_SIZE;
    memset(pw->Mw, 0, (size_t)N * N * sizeof(float));
    for (int i = 0; i < pw->max_orgs; i++) {
        PorgOrg *org = &pw->orgs[i];
        if (!org->alive) continue;
        int ox = org->ox, oy = org->oy;
        const float *a0 = org->A[0], *a1 = org->A[1];
        for (int ty = 0; ty < T; ty++) {
            int wy = (oy + ty) & maskN;
            float *wrow = pw->Mw + wy * N;
            const float *r0 = a0 + ty * T;
            const float *r1 = a1 + ty * T;
            for (int tx = 0; tx < T; tx++) {
                float m = r0[tx] + r1[tx];
                if (m > 0.0f) wrow[(ox + tx) & maskN] += m;
            }
        }
    }
}

// =========================================================================
// Parallel per-organism step helpers (Pass A: flow, Pass B: ecology+recentre)
// =========================================================================
static void org_step_flow(PorgWorld *pw, PorgOrg *org, PorgScratch *sc) {
    int T = PORG_TILE_SIZE, ttot = T * T, maskT = T - 1;
    int N = pw->p.N, maskN = N - 1;
    float inv_ttot = 1.0f / (float)ttot;
    float dt = pw->p.dt, s_reint = pw->p.s_reint, max_disp = pw->p.max_disp;

    if (org->kernels_dirty) porg_rebuild_org_kernels(pw, org);

    // 1. Dust cut A <= 1e-8 -> 0, compute M_own and M_tilde = M_own + O_i
    int ox = org->ox, oy = org->oy;
    for (int ty = 0; ty < T; ty++) {
        int wy = (oy + ty) & maskN;
        const float *wrow = pw->Mw + wy * N;
        int row = ty * T;
        for (int tx = 0; tx < T; tx++) {
            int idx = row + tx;
            float a0 = org->A[0][idx], a1 = org->A[1][idx];
            if (a0 <= 1e-8f) { a0 = 0.0f; org->A[0][idx] = 0.0f; }
            if (a1 <= 1e-8f) { a1 = 0.0f; org->A[1][idx] = 0.0f; }
            float mi = a0 + a1;
            sc->M_own[idx] = mi;
            float mw = wrow[(ox + tx) & maskN];
            float oi = mw - mi;
            if (oi < 0.0f) oi = 0.0f;
            sc->M_tilde[idx] = mi + oi;
        }
    }

    // 3. Affinity U_i from organism i's OWN kernels on A_i only
    for (int c = 0; c < PORG_CHANNELS; c++) {
        memset(sc->U[c], 0, ttot * sizeof(float));
        memcpy(sc->A_re[c], org->A[c], ttot * sizeof(float));
        memset(sc->A_im[c], 0, ttot * sizeof(float));
        DSPSplitComplex abuf = { sc->A_re[c], sc->A_im[c] };
        vDSP_fft2d_zip(pw->fft_tile, &abuf, 1, 0, PORG_TILE_LOG2, PORG_TILE_LOG2, FFT_FORWARD);
    }
    DSPSplitComplex tbuf = { sc->tmp_re, sc->tmp_im };
    for (int k = 0; k < PORG_KERNELS; k++) {
        const KernelSpec *ks = &org->genome.kernels[k];
        DSPSplitComplex abuf = { sc->A_re[ks->src], sc->A_im[ks->src] };
        DSPSplitComplex kbuf = { org->K_re[k], org->K_im[k] };
        vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, ttot, 1);
        vDSP_fft2d_zip(pw->fft_tile, &tbuf, 1, 0, PORG_TILE_LOG2, PORG_TILE_LOG2, FFT_INVERSE);
        float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
        float *dstU = sc->U[ks->dst];
        for (int i = 0; i < ttot; i++) {
            float d = sc->tmp_re[i] * inv_ttot - mu;
            dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
        }
    }

    // 4. Steric gate and pressure on M_tilde = M_i + O_i
    compute_sobel_grad(sc->M_tilde, sc->gmx, sc->gmy, T);
    float fscale = org->genome.flow_scale;
    float rscale = pw->p.disable_steric ? 0.0f : org->genome.rep_scale;
    float inv_th = 1.0f / (org->genome.theta_A > 1e-5f ? org->genome.theta_A : 1.0f);
    float n_st   = org->genome.n_steric;
    bool no_st   = pw->p.disable_steric;

    // 5. Conservative reintegration (s_reint = 0.55) on organism i's own matter only
    for (int c = 0; c < PORG_CHANNELS; c++) {
        compute_sobel_grad(sc->U[c], sc->gx, sc->gy, T);
        memset(sc->A_next[c], 0, ttot * sizeof(float));
        const float *Ac = org->A[c];
        float *An = sc->A_next[c];
        for (int y = 0; y < T; y++) {
            int row = y * T;
            for (int x = 0; x < T; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float alpha = 0.0f;
                if (!no_st) {
                    float r = sc->M_tilde[idx] * inv_th;
                    alpha = (r >= 1.0f) ? 1.0f : powf(r, n_st);
                }
                float fx = (1.0f - alpha) * fscale * sc->gx[idx] - alpha * rscale * sc->gmx[idx];
                float fy = (1.0f - alpha) * fscale * sc->gy[idx] - alpha * rscale * sc->gmy[idx];
                float dx = dt * fx, dy = dt * fy;
                float d2 = dx * dx + dy * dy;
                if (d2 > max_disp * max_disp) {
                    float s = max_disp / sqrtf(d2);
                    dx *= s; dy *= s;
                }
                int ix0, iy0, nx, ny;
                float wx[5], wy[5];
                box_weights_1d_rel(x, dx, s_reint, &ix0, wx, &nx);
                box_weights_1d_rel(y, dy, s_reint, &iy0, wy, &ny);
                for (int ky = 0; ky < ny; ky++) {
                    float wyk = wy[ky];
                    if (wyk <= 0.0f) continue;
                    int ty = (iy0 + ky) & maskT;
                    float *drow = An + ty * T;
                    float m_wy = m_cell * wyk;
                    for (int kx = 0; kx < nx; kx++) {
                        float wxk = wx[kx];
                        if (wxk <= 0.0f) continue;
                        drow[(ix0 + kx) & maskT] += m_wy * wxk;
                    }
                }
            }
        }
        memcpy(org->A[c], sc->A_next[c], ttot * sizeof(float));
    }
}

static void org_step_eco_and_recenter(PorgWorld *pw, PorgOrg *org, PorgScratch *sc) {
    int T = PORG_TILE_SIZE, ttot = T * T;
    int N = pw->p.N, maskN = N - 1;

    if (pw->p.enable_food) {
        float dt = pw->p.dt;
        float eta = pw->p.eta, mu = pw->p.mu_decay;
        float m0_sq = pw->p.allee_M0 * pw->p.allee_M0;
        float hp = pw->p.homeo_power, mmax = pw->p.max_local_mass;

        for (int i = 0; i < ttot; i++) sc->M_own[i] = org->A[0][i] + org->A[1][i];
        fft_convolve_2d(pw->fft_tile, T, PORG_TILE_LOG2, org->A[0],
                        pw->Kc_tile_re, pw->Kc_tile_im, sc->tmp_re, sc->tmp_im, sc->A_bar[0]);
        fft_convolve_2d(pw->fft_tile, T, PORG_TILE_LOG2, org->A[1],
                        pw->Kc_tile_re, pw->Kc_tile_im, sc->tmp_re, sc->tmp_im, sc->A_bar[1]);

        int ox = org->ox, oy = org->oy;
        for (int ty = 0; ty < T; ty++) {
            const float *frow = pw->F_eff + ((oy + ty) & maskN) * N;
            float *ftrow = sc->F_tile + ty * T;
            for (int tx = 0; tx < T; tx++) ftrow[tx] = frow[(ox + tx) & maskN];
        }

        for (int c = 0; c < PORG_CHANNELS; c++) {
            float *Ac = org->A[c];
            const float *Ab = sc->A_bar[c];
            const float *Ab0 = sc->A_bar[0], *Ab1 = sc->A_bar[1];
            for (int i = 0; i < ttot; i++) {
                float m = sc->M_own[i];
                if (m <= 1e-7f) { Ac[i] = 0.0f; continue; }
                float a = Ac[i];
                float gate = (m0_sq > 0.0f) ? ((m * m) / (m * m + m0_sq)) : 1.0f;
                float homeo = 1.0f;
                if (hp > 0.0f) {
                    float mb = Ab0[i] + Ab1[i];
                    if (mb > 1e-6f) {
                        float ratio = (0.5f * mb) / (Ab[i] + 0.05f * mb);
                        homeo = powf(clampf(ratio, 0.1f, 2.5f), hp);
                    }
                }
                float synth = eta * sc->F_tile[i] * gate * homeo * a;
                a = a + dt * (synth - mu * a);
                if (a < 1e-6f) a = 0.0f;
                if (a > mmax) a = mmax;
                Ac[i] = a;
            }
        }
    }

    // 7. Recentre every step (exact integer pixel roll)
    recenter_org_with_buf(pw, org, sc->tmp_re);
}

typedef struct {
    PorgWorld *pw;
    int tid;
    int n_threads;
    int phase; // 0 = flow, 1 = eco + recenter
} PorgWorkerArg;

static void *porg_worker(void *arg) {
    PorgWorkerArg *a = (PorgWorkerArg *)arg;
    PorgWorld *pw = a->pw;
    PorgScratch *sc = &pw->scratch[a->tid];
    for (int i = a->tid; i < pw->max_orgs; i += a->n_threads) {
        if (!pw->orgs[i].alive) continue;
        if (a->phase == 0) org_step_flow(pw, &pw->orgs[i], sc);
        else               org_step_eco_and_recenter(pw, &pw->orgs[i], sc);
    }
    return NULL;
}

static void run_parallel_phase(PorgWorld *pw, int phase) {
    int nt = pw->n_scratch;
    if (nt <= 1) {
        PorgWorkerArg a = { pw, 0, 1, phase };
        porg_worker(&a);
        return;
    }
    pthread_t th[3];
    PorgWorkerArg args[3];
    for (int t = 0; t < nt; t++) {
        args[t] = (PorgWorkerArg){ pw, t, nt, phase };
        pthread_create(&th[t], NULL, porg_worker, &args[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

void porg_step(PorgWorld *pw) {
    // 1-2. World scatter Mw (pre-flow)
    porg_scatter_world_mass(pw);

    // 3-5. Per-organism affinity, steric flow on M_i + O_i, reintegration
    run_parallel_phase(pw, 0);

    // 6. World food blur + update (using post-flow Mw)
    if (pw->p.enable_food) {
        int N = pw->p.N, wtot = N * N, maskN = N - 1;
        porg_scatter_world_mass(pw); // Post-flow scatter for grazing
        fft_convolve_2d(pw->fft_world, N, pw->p.log2N, pw->F,
                        pw->Kc_world_re, pw->Kc_world_im, pw->wtmp_re, pw->wtmp_im, pw->F_eff);
        for (int i = 0; i < wtot; i++) pw->F_eff[i] = clampf(pw->F_eff[i], 0.0f, 1.0f);

        float dt = pw->p.dt, r_F = pw->p.r_F, D_F = pw->p.D_F, kappa = pw->p.kappa;
        bool two_biome = (pw->p.r_F_west > 0.0f && pw->p.r_F_east > 0.0f);
        float rF_col[1024];
        if (two_biome && N <= 1024) {
            int halfN = N / 2;
            for (int x = 0; x < N; x++) {
                // Smooth 16-px cosine transition across x=0 and x=N/2
                int d0 = (x < halfN) ? x : (N - x);
                int d1 = abs(x - halfN);
                float t_east = (x >= halfN) ? 1.0f : 0.0f;
                if (d0 < 8)      t_east = 0.5f * (1.0f - cosf(3.14159265f * ((float)(x < halfN ? 8 - x : 8 + (N - x)) / 16.0f)));
                else if (d1 < 8) t_east = 0.5f * (1.0f - cosf(3.14159265f * ((float)(x - (halfN - 8)) / 16.0f)));
                rF_col[x] = pw->p.r_F_west * (1.0f - t_east) + pw->p.r_F_east * t_east;
            }
        }
        const float *F = pw->F, *Mw = pw->Mw;
        float *Fn = pw->F_next;
        for (int y = 0; y < N; y++) {
            int ym = (y - 1) & maskN, yp = (y + 1) & maskN;
            for (int x = 0; x < N; x++) {
                int xm = (x - 1) & maskN, xp = (x + 1) & maskN;
                int idx = y * N + x;
                float fv = F[idx];
                float rf_loc = two_biome ? rF_col[x] : r_F;
                float lap = F[ym * N + x] + F[yp * N + x] + F[y * N + xm] + F[y * N + xp] - 4.0f * fv;
                float df = rf_loc * (1.0f - fv) + D_F * lap - kappa * Mw[idx] * fv;
                Fn[idx] = clampf(fv + dt * df, 0.0f, 1.0f);
            }
        }
        float *tmp = pw->F; pw->F = pw->F_next; pw->F_next = tmp;
    }

    // 6b-7. Per-organism ecology (reads F_eff) + exact circular-COM recentre
    run_parallel_phase(pw, 1);

    pw->step_count++;

    // Host bookkeeping every L steps
    if (pw->p.enable_bookkeeping && pw->p.bookkeep_interval > 0 &&
        (pw->step_count % pw->p.bookkeep_interval) == 0) {
        porg_bookkeep(pw);
    }
}

// =========================================================================
// Exact 2D Periodic Squared-Euclidean Distance Transform (Felzenszwalb 2012)
// =========================================================================
static void edt_1d_exact(const float *f, float *d, int n) {
    int v[3 * PORG_TILE_SIZE];
    float z[3 * PORG_TILE_SIZE + 1];
    int k = 0;
    v[0] = 0;
    z[0] = -1e30f;
    z[1] =  1e30f;
    for (int q = 1; q < n; q++) {
        float fq = f[q];
        float s;
        while (1) {
            int vk = v[k];
            s = ((fq + (float)(q * q)) - (f[vk] + (float)(vk * vk))) / (float)(2 * (q - vk));
            if (s <= z[k]) {
                k--;
                if (k < 0) { k = 0; break; }
            } else {
                break;
            }
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e30f;
    }
    k = 0;
    for (int q = 0; q < n; q++) {
        while (z[k + 1] < (float)q) k++;
        float dq = (float)(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

static void periodic_edt2_2d(const uint8_t *mask, float *d2_out) {
    int T = PORG_TILE_SIZE, T3 = 3 * T;
    float tmp[PORG_TILE_SIZE * PORG_TILE_SIZE];
    float f1[3 * PORG_TILE_SIZE], d1[3 * PORG_TILE_SIZE];
    const float INF = 1e20f;

    // 1D along x (periodic via 3x tile)
    for (int y = 0; y < T; y++) {
        const uint8_t *mrow = mask + y * T;
        for (int x = 0; x < T; x++) {
            float v = mrow[x] ? 0.0f : INF;
            f1[x] = v; f1[x + T] = v; f1[x + 2 * T] = v;
        }
        edt_1d_exact(f1, d1, T3);
        memcpy(tmp + y * T, d1 + T, T * sizeof(float));
    }
    // 1D along y (periodic via 3x tile)
    for (int x = 0; x < T; x++) {
        for (int y = 0; y < T; y++) {
            float v = tmp[y * T + x];
            f1[y] = v; f1[y + T] = v; f1[y + 2 * T] = v;
        }
        edt_1d_exact(f1, d1, T3);
        for (int y = 0; y < T; y++) d2_out[y * T + x] = d1[y + T];
    }
}

// =========================================================================
// Host Bookkeeping (every L = 20 steps): death, debris, periodic Voronoi split
// =========================================================================
static void return_org_mass_to_food(PorgWorld *pw, PorgOrg *org) {
    int T = PORG_TILE_SIZE, N = pw->p.N, maskN = N - 1;
    double c = (pw->p.eta > 1e-8f) ? ((double)pw->p.kappa / (double)pw->p.eta) : 0.0;
    for (int ty = 0; ty < T; ty++) {
        int wy = (org->oy + ty) & maskN;
        float *frow = pw->F + wy * N;
        const float *r0 = org->A[0] + ty * T;
        const float *r1 = org->A[1] + ty * T;
        for (int tx = 0; tx < T; tx++) {
            double m = (double)r0[tx] + (double)r1[tx];
            if (m <= 0.0) continue;
            if (pw->p.enable_food && c > 0.0) {
                int wx = (org->ox + tx) & maskN;
                float f_old = frow[wx];
                float f_new = clampf(f_old + (float)(c * m), 0.0f, 1.0f);
                frow[wx] = f_new;
                double returned = ((double)f_new - (double)f_old) / c;
                double excess = m - returned;
                if (excess > 0.0) pw->removed_dust_cap += excess;
                pw->returned_food_mass += returned;
            } else {
                pw->removed_dust_debris += m;
            }
        }
    }
    memset(org->A[0], 0, T * T * sizeof(float));
    memset(org->A[1], 0, T * T * sizeof(float));
    org->alive = false;
}

void porg_bookkeep(PorgWorld *pw) {
    int T = PORG_TILE_SIZE, ttot = T * T, maskT = T - 1;
    int N = pw->p.N;
    int L = pw->p.bookkeep_interval > 0 ? pw->p.bookkeep_interval : 20;
    float M1 = pw->p.M1_ref;
    float thresh = pw->p.comp_thresh;
    float viable_m = pw->p.viable_frac * M1;
    int bband = pw->p.border_band;

    static const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy8[8] = {-1,-1,-1,  0, 0,  1, 1, 1};

    int *labels = malloc((size_t)ttot * sizeof(int));
    int *queue  = malloc((size_t)ttot * sizeof(int));
    uint8_t *cmask = malloc((size_t)ttot);
    float *best_d2 = malloc((size_t)ttot * sizeof(float));
    float *cur_d2  = malloc((size_t)ttot * sizeof(float));
    int *owner     = malloc((size_t)ttot * sizeof(int));

    // Snapshot initial max slot so newborn daughters created this tick aren't re-checked twice
    int active_ids[PORG_MAX_ORGS];
    int n_active = 0;
    for (int i = 0; i < pw->max_orgs; i++) {
        if (pw->orgs[i].alive) active_ids[n_active++] = i;
    }

    for (int ai = 0; ai < n_active; ai++) {
        int slot = active_ids[ai];
        PorgOrg *org = &pw->orgs[slot];
        if (!org->alive) continue;

        double mtot = porg_org_mass(org);
        org->last_mass = (float)mtot;
        if ((float)mtot > org->peak_mass) org->peak_mass = (float)mtot;

        // 1. Immediate tiny death (< 0.1 M1)
        if (mtot < (double)(pw->p.tiny_death_frac * M1)) {
            return_org_mass_to_food(pw, org);
            pw->total_deaths_tiny++;
            continue;
        }

        // 2. W1f Starvation death (< 0.6 M1 for >= 200 steps; or size-neutral relative to peak_mass)
        double starve_thresh = pw->p.relative_starve
            ? (double)fmaxf(35.0f, pw->p.starve_frac * org->peak_mass)
            : (double)(pw->p.starve_frac * M1);
        float org_viable_m = pw->p.relative_starve
            ? fmaxf(35.0f, pw->p.viable_frac * fmaxf(org->peak_mass, 70.0f))
            : viable_m;
        if (mtot < starve_thresh) {
            org->starve_steps += L;
            if (org->starve_steps >= pw->p.starve_hold_steps) {
                return_org_mass_to_food(pw, org);
                pw->total_deaths_starve++;
                continue;
            }
        } else {
            org->starve_steps = 0;
        }

        // 3. 8-connected components of M_i > 0.08 on tile torus
        for (int i = 0; i < ttot; i++) labels[i] = -1;
        double comp_mass[256];
        bool comp_border[256];
        double comp_cx_c[256], comp_cx_s[256], comp_cy_c[256], comp_cy_s[256];
        int n_comp = 0;
        const double two_pi_T = 6.2831853071795864769 / (double)T;

        for (int y = 0; y < T; y++) {
            for (int x = 0; x < T; x++) {
                int idx = y * T + x;
                if (labels[idx] >= 0) continue;
                float m = org->A[0][idx] + org->A[1][idx];
                if (m <= thresh) continue;

                int cid = (n_comp < 256) ? n_comp++ : 255;
                if (cid == n_comp - 1) {
                    comp_mass[cid] = 0.0; comp_border[cid] = false;
                    comp_cx_c[cid] = comp_cx_s[cid] = comp_cy_c[cid] = comp_cy_s[cid] = 0.0;
                }
                int qh = 0, qt = 0;
                labels[idx] = cid;
                queue[qt++] = idx;
                while (qh < qt) {
                    int cur = queue[qh++];
                    int cy = cur / T, cx = cur % T;
                    double cm = (double)org->A[0][cur] + (double)org->A[1][cur];
                    comp_mass[cid] += cm;
                    comp_cx_c[cid] += cm * cos((double)cx * two_pi_T);
                    comp_cx_s[cid] += cm * sin((double)cx * two_pi_T);
                    comp_cy_c[cid] += cm * cos((double)cy * two_pi_T);
                    comp_cy_s[cid] += cm * sin((double)cy * two_pi_T);
                    if (cx < bband || cx >= T - bband || cy < bband || cy >= T - bband)
                        comp_border[cid] = true;
                    for (int d = 0; d < 8; d++) {
                        int nx = (cx + dx8[d]) & maskT;
                        int ny = (cy + dy8[d]) & maskT;
                        int ni = ny * T + nx;
                        if (labels[ni] >= 0) continue;
                        if (org->A[0][ni] + org->A[1][ni] > thresh) {
                            labels[ni] = cid;
                            queue[qt++] = ni;
                        }
                    }
                }
            }
        }

        if (n_comp == 0) continue;

        // Identify largest component & viable components (>= 0.4 M1)
        int largest = 0;
        for (int k = 1; k < n_comp; k++) {
            if (comp_mass[k] > comp_mass[largest]) largest = k;
        }

        // Update clean-window body-level speed (largest own component in world coords)
        {
            double ax = atan2(comp_cx_s[largest], comp_cx_c[largest]);
            if (ax < 0.0) ax += 6.2831853071795864769;
            double ay = atan2(comp_cy_s[largest], comp_cy_c[largest]);
            if (ay < 0.0) ay += 6.2831853071795864769;
            float wx = fmodf((float)org->ox + (float)(ax / two_pi_T), (float)N);
            float wy = fmodf((float)org->oy + (float)(ay / two_pi_T), (float)N);
            if (org->has_prev_pos) {
                float ddx = wx - org->prev_wx;
                float ddy = wy - org->prev_wy;
                if (ddx >  0.5f * N) ddx -= (float)N;
                if (ddx < -0.5f * N) ddx += (float)N;
                if (ddy >  0.5f * N) ddy -= (float)N;
                if (ddy < -0.5f * N) ddy += (float)N;
                org->last_speed = sqrtf(ddx * ddx + ddy * ddy) / (float)L;
                org->clean_steps += L;
            }
            org->prev_wx = wx; org->prev_wy = wy;
            org->has_prev_pos = true;
        }

        int viable_ids[64], n_viable = 0;
        bool forced_split = false;
        // Put largest viable first for deterministic tie-breaking!
        if (comp_mass[largest] >= (double)org_viable_m) viable_ids[n_viable++] = largest;
        for (int k = 0; k < n_comp; k++) {
            if (k == largest) continue;
            if (comp_mass[k] >= (double)org_viable_m) {
                if (n_viable < 64) viable_ids[n_viable++] = k;
                if (comp_border[k]) forced_split = true;
            }
        }

        // 4. Delete non-largest debris (< viable) touching the 8-px border band
        bool deleted_debris = false;
        for (int k = 0; k < n_comp; k++) {
            if (k == largest) continue;
            if (comp_mass[k] < (double)org_viable_m && comp_border[k]) {
                for (int i = 0; i < ttot; i++) {
                    if (labels[i] == k) {
                        pw->removed_dust_debris += (double)org->A[0][i] + (double)org->A[1][i];
                        org->A[0][i] = 0.0f;
                        org->A[1][i] = 0.0f;
                    }
                }
                deleted_debris = true;
            }
        }
        (void)deleted_debris;

        // 5. Split check (>= 2 viable for >= 100 steps, or immediately if forced)
        if (n_viable >= 2) {
            org->multi_comp_steps += L;
            if (org->multi_comp_steps >= pw->p.split_hold_steps || forced_split) {
                // Check free slots first so we never half-split
                int free_slots = 0;
                for (int s = 0; s < pw->max_orgs; s++) if (!pw->orgs[s].alive) free_slots++;
                if (free_slots >= n_viable - 1) {
                    // Exact periodic Euclidean Voronoi partition across all viable components
                    for (int i = 0; i < ttot; i++) { best_d2[i] = 1e30f; owner[i] = 0; }
                    for (int v = 0; v < n_viable; v++) {
                        int cid = viable_ids[v];
                        for (int i = 0; i < ttot; i++) cmask[i] = (labels[i] == cid) ? 1 : 0;
                        periodic_edt2_2d(cmask, cur_d2);
                        for (int i = 0; i < ttot; i++) {
                            if (cur_d2[i] < best_d2[i]) {
                                best_d2[i] = cur_d2[i];
                                owner[i] = v;
                            }
                        }
                    }

                    int parent_ox = org->ox, parent_oy = org->oy;
                    int parent_id = org->id, parent_gen = org->generation;
                    int parent_founder = org->founder_id;
                    PorgGenome parent_genome = org->genome;

                    // Spawn new organisms for v = 1..n_viable-1 (v = 0 is largest -> stays in parent slot!)
                    int dslots[64];
                    for (int v = 1; v < n_viable; v++) {
                        PorgGenome dg = parent_genome;
                        if (pw->p.enable_mutation) mutate_genome_lognormal(&dg, pw->p.mut_sigma, pw->p.mut_genes_per_birth, &pw->rng);
                        dslots[v] = porg_spawn_empty(pw, &dg, parent_ox, parent_oy, parent_id, parent_gen + 1);
                        if (dslots[v] >= 0) pw->orgs[dslots[v]].founder_id = parent_founder;
                        pw->total_births++;
                    }
                    // Partition pixels bit-exactly
                    for (int i = 0; i < ttot; i++) {
                        int v = owner[i];
                        if (v > 0 && dslots[v] >= 0) {
                            PorgOrg *d = &pw->orgs[dslots[v]];
                            d->A[0][i] = org->A[0][i];
                            d->A[1][i] = org->A[1][i];
                            org->A[0][i] = 0.0f;
                            org->A[1][i] = 0.0f;
                        }
                    }
                    // Recentre parent and daughters immediately & reset event counters
                    porg_recenter_org(pw, org);
                    org->multi_comp_steps = 0;
                    org->clean_steps = 0;
                    org->has_prev_pos = false;
                    org->last_mass = (float)porg_org_mass(org);
                    org->peak_mass = org->last_mass;
                    for (int v = 1; v < n_viable; v++) {
                        if (dslots[v] >= 0) {
                            PorgOrg *d = &pw->orgs[dslots[v]];
                            porg_recenter_org(pw, d);
                            d->last_mass = (float)porg_org_mass(d);
                            d->peak_mass = d->last_mass;
                        }
                    }
                    if (forced_split) pw->total_forced_splits++;
                    else              pw->total_normal_splits++;
                } else {
                    pw->slot_overflows++;
                }
            }
        } else {
            org->multi_comp_steps = 0;
        }
    }

    free(labels); free(queue); free(cmask);
    free(best_d2); free(cur_d2); free(owner);
}

// =========================================================================
// Diagnostics
// =========================================================================
double porg_org_mass(const PorgOrg *org) {
    if (!org || !org->alive) return 0.0;
    int ttot = PORG_TILE_SIZE * PORG_TILE_SIZE;
    double s = 0.0;
    for (int i = 0; i < ttot; i++) s += (double)org->A[0][i] + (double)org->A[1][i];
    return s;
}

double porg_total_mass(const PorgWorld *pw) {
    double s = 0.0;
    for (int i = 0; i < pw->max_orgs; i++) if (pw->orgs[i].alive) s += porg_org_mass(&pw->orgs[i]);
    return s;
}

double porg_total_food(const PorgWorld *pw) {
    int wtot = pw->p.N * pw->p.N;
    double s = 0.0;
    for (int i = 0; i < wtot; i++) s += (double)pw->F[i];
    return s;
}

int porg_alive_count(const PorgWorld *pw) {
    int c = 0;
    for (int i = 0; i < pw->max_orgs; i++) if (pw->orgs[i].alive) c++;
    return c;
}

double porg_overlap_fraction(PorgWorld *pw) {
    porg_scatter_world_mass(pw);
    int N = pw->p.N, maskN = N - 1, T = PORG_TILE_SIZE;
    double tot = 0.0, ov = 0.0;
    for (int i = 0; i < pw->max_orgs; i++) {
        const PorgOrg *org = &pw->orgs[i];
        if (!org->alive) continue;
        for (int ty = 0; ty < T; ty++) {
            const float *wrow = pw->Mw + ((org->oy + ty) & maskN) * N;
            for (int tx = 0; tx < T; tx++) {
                float mi = org->A[0][ty * T + tx] + org->A[1][ty * T + tx];
                if (mi <= 1e-6f) continue;
                tot += mi;
                float oi = wrow[(org->ox + tx) & maskN] - mi;
                if (oi > 0.01f) ov += mi;
            }
        }
    }
    return tot > 1e-9 ? (ov / tot) : 0.0;
}
