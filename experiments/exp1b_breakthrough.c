#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static inline float rand01(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return (x & 0xFFFFFFu) / 16777216.0f;
}
static inline float rand_range(unsigned int *s, float lo, float hi) {
    return lo + (hi - lo) * rand01(s);
}
static float periodic_dist(float x1, float y1, float x2, float y2, float N) {
    float dx = x1 - x2, dy = y1 - y2;
    if (dx > 0.5f * N) dx -= N; if (dx < -0.5f * N) dx += N;
    if (dy > 0.5f * N) dy -= N; if (dy < -0.5f * N) dy += N;
    return sqrtf(dx * dx + dy * dy);
}

// =========================================================================
// PART 1: Classical Orbium + Non-Local Overcrowding Repulsion Buffer
// =========================================================================
static float measure_solo_orbium_blur_max(float crowd_radius) {
    SimParams p = preset_orbium(128);
    p.crowd_radius = crowd_radius;
    SimWorld *w = sim_create(&p);
    sim_seed_orbium(w, 64.0f, 64.0f, 0.0f, 1.0f);
    for (int i = 0; i < 60; i++) sim_step(w);

    int total = 128 * 128;
    memcpy(w->tmp_re, w->A[0], total * sizeof(float));
    memset(w->tmp_im, 0, total * sizeof(float));
    DSPSplitComplex mbuf = { w->tmp_re, w->tmp_im };
    DSPSplitComplex kcbuf = { w->Kc_re, w->Kc_im };
    vDSP_fft2d_zip(w->fft_setup, &mbuf, 1, 0, 7, 7, FFT_FORWARD);
    vDSP_zvmul(&mbuf, 1, &kcbuf, 1, &mbuf, 1, total, 1);
    vDSP_fft2d_zip(w->fft_setup, &mbuf, 1, 0, 7, 7, FFT_INVERSE);
    float mx = 0.0f;
    for (int i = 0; i < total; i++) {
        float v = w->tmp_re[i] / (float)total;
        if (v > mx) mx = v;
    }
    sim_destroy(w);
    return mx;
}

static void test_orbium_nonlocal_buffer(void) {
    printf("=== PART 1: Classical Orbium + Non-Local Overcrowding Repulsion Buffer ===\n");
    // Determine exact heading of unrotated Orbium
    SimParams bp = preset_orbium(128);
    SimWorld *wb = sim_create(&bp);
    sim_seed_orbium(wb, 64.0f, 64.0f, 0.0f, 1.0f);
    for (int i = 0; i < 40; i++) sim_step(wb);
    FrameTelemetry t0, t1;
    sim_analyze(wb, 0.05f, 5.0f, &t0, true);
    for (int i = 0; i < 20; i++) sim_step(wb);
    sim_analyze(wb, 0.05f, 5.0f, &t1, true);
    float heading = atan2f(t1.items[0].vy, t1.items[0].vx);
    sim_destroy(wb);

    float radii[3] = {10.0f, 14.0f, 18.0f};
    float solo_max[3];
    for (int r = 0; r < 3; r++) {
        solo_max[r] = measure_solo_orbium_blur_max(radii[r]);
        printf("  Solo Orbium max(K_crowd * M) at sigma=%.0f px: %.4f\n", radii[r], solo_max[r]);
    }

    // Genuine head-on & grazing collision offsets (0 to 14 px, Orbium radius = 8 px)
    float offsets[8] = {0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f, 14.0f};

    struct { const char *name; int r_idx; float th_mult; float rep; } cfgs[] = {
        {"Classical Orbium (no buffer)", 0, 1.00f,   0.0f},
        {"Buffer r=10 th=1.05x rep=80",  0, 1.05f,  80.0f},
        {"Buffer r=10 th=1.05x rep=250", 0, 1.05f, 250.0f},
        {"Buffer r=14 th=1.03x rep=150", 1, 1.03f, 150.0f},
        {"Buffer r=14 th=1.03x rep=400", 1, 1.03f, 400.0f},
        {"Buffer r=14 th=1.03x rep=900", 1, 1.03f, 900.0f},
        {"Buffer r=18 th=1.02x rep=400", 2, 1.02f, 400.0f},
        {"Buffer r=18 th=1.02x rep=1200",2, 1.02f,1200.0f},
    };
    int ncfg = sizeof(cfgs) / sizeof(cfgs[0]);

    for (int ci = 0; ci < ncfg; ci++) {
        SimParams hp = preset_orbium(128);
        if (cfgs[ci].rep > 0.0f) {
            hp.mode = MODE_HYBRID_REACTION_ADVECTION;
            hp.react_rate = 1.0f;
            hp.flow_scale = 0.0f;
            hp.crowd_radius = radii[cfgs[ci].r_idx];
            hp.crowd_thresh = solo_max[cfgs[ci].r_idx] * cfgs[ci].th_mult;
            hp.crowd_rep_scale = cfgs[ci].rep;
            hp.s_reint = 0.6f;
            hp.max_disp = 1.5f;
        }

        // Pairwise collision trials (8 impact offsets)
        int surv2 = 0, surv1 = 0, surv0 = 0;
        float post_spd = 0.0f; int post_n = 0;
        for (int oi = 0; oi < 8; oi++) {
            SimWorld *wc = sim_create(&hp);
            sim_seed_orbium(wc, 36.0f, 64.0f - offsets[oi] * 0.5f, -heading, 1.0f);
            sim_seed_orbium(wc, 92.0f, 64.0f + offsets[oi] * 0.5f, -heading + 3.14159265f, 1.0f);
            for (int s = 0; s < 260; s++) sim_step(wc);
            FrameTelemetry c0, c1;
            sim_analyze(wc, 0.05f, 5.0f, &c0, true);
            for (int s = 0; s < 15; s++) sim_step(wc);
            sim_analyze(wc, 0.05f, 5.0f, &c1, true);
            if (c1.count >= 2) surv2++;
            else if (c1.count == 1) surv1++;
            else surv0++;
            if (c1.count > 0) { post_spd += c1.mean_speed / 15.0f; post_n++; }
            sim_destroy(wc);
        }

        // Crowded 256x256 arena with 16 Orbiums for 800 steps
        SimParams hp256 = hp;
        hp256.N = 256; hp256.log2N = 8;
        SimWorld *w256 = sim_create(&hp256);
        unsigned int rng = 777;
        for (int i = 0; i < 16; i++) {
            float cx = 24.0f + (i % 4) * 62.0f + rand_range(&rng, -8, 8);
            float cy = 24.0f + (i / 4) * 62.0f + rand_range(&rng, -8, 8);
            float ang = rand_range(&rng, 0.0f, 6.2831853f);
            sim_seed_orbium(w256, cx, cy, ang, 1.0f);
        }
        for (int s = 0; s < 800; s++) sim_step(w256);
        FrameTelemetry a0, a1;
        sim_analyze(w256, 0.05f, 5.0f, &a0, true);
        for (int s = 0; s < 15; s++) sim_step(w256);
        sim_analyze(w256, 0.05f, 5.0f, &a1, true);
        if (ci == 0) sim_write_ppm(w256, "/Users/aosman/alife-campaign/results/orbium_baseline_crowd.ppm");
        if (ci == 5) sim_write_ppm(w256, "/Users/aosman/alife-campaign/results/orbium_buffer_crowd.ppm");
        sim_destroy(w256);

        printf("  %-30s | coll(8): 2s=%d 1s=%d 0s=%d pspd=%.3f | crowd16@800: n=%2d spd=%.3f\n",
               cfgs[ci].name, surv2, surv1, surv0,
               post_n > 0 ? post_spd / post_n : 0.0f,
               a1.count, a1.mean_speed / 15.0f);
        fflush(stdout);
    }
    printf("\n");
}

// =========================================================================
// PART 2: Properly Scaled Non-Reciprocal Multi-Channel Flow-Lenia Swimmers
//         (Parallel 8-thread search!)
// =========================================================================
static SimParams make_nonreciprocal_swimmer_genome(int N, int C, unsigned int *rng) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
    p.C = C;
    p.R = 13.0f;
    p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = rand_range(rng, 1.2f, 2.5f);
    p.n_steric = 2.0f;
    // CRITICAL DIMENSIONAL SCALING: grad(U) ~ 1/R, so scale by O(R) ~ 10..28!
    p.flow_scale = rand_range(rng, 8.0f, 26.0f);
    p.rep_scale = rand_range(rng, 3.0f, 12.0f);
    p.s_reint = 0.55f;
    p.max_disp = 1.6f;
    p.decoupled_pressure = false;

    int k = 0;
    for (int src = 0; src < C; src++) {
        for (int dst = 0; dst < C; dst++) {
            KernelSpec *ks = &p.kernels[k++];
            ks->src = src;
            ks->dst = dst;
            ks->type = KERNEL_GAUSS_RINGS;
            ks->R_rel = rand_range(rng, 0.55f, 1.0f);
            ks->n_rings = 1;
            ks->ring_r[0] = rand_range(rng, 0.15f, 0.70f);
            ks->ring_w[0] = rand_range(rng, 0.12f, 0.28f);
            ks->ring_b[0] = 1.0f;

            if (src == dst) {
                // Strong self-cohesion to keep compact droplet/organ
                ks->mu = rand_range(rng, 0.15f, 0.45f);
                ks->sigma = rand_range(rng, 0.06f, 0.18f);
                ks->h = rand_range(rng, 0.6f, 1.6f);
            } else if ((dst == (src + 1) % C)) {
                // Chase direction: dst is ATTRACTED to src (or pushed depending on ring)
                ks->mu = rand_range(rng, 0.10f, 0.42f);
                ks->sigma = rand_range(rng, 0.06f, 0.20f);
                ks->h = rand_range(rng, 0.5f, 1.8f);
            } else {
                // Flee / asymmetric direction: negative coupling -> pushes front forward!
                ks->mu = rand_range(rng, 0.08f, 0.42f);
                ks->sigma = rand_range(rng, 0.06f, 0.20f);
                ks->h = rand_range(rng, -1.8f, -0.3f);
            }
        }
    }
    p.K_count = k;
    return p;
}

typedef struct {
    SimParams params;
    float speed;
    float inst_speed;
    float straightness;
    float dipole;
    float radius;
    float mass_fraction;
    int final_count;
    float score;
} CandRes;

static CandRes eval_swimmer(const SimParams *p, unsigned int seed) {
    CandRes res;
    memset(&res, 0, sizeof(res));
    res.params = *p;

    SimWorld *w = sim_create(p);
    unsigned int rng = seed;
    sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.35f, 0.9f, &rng);

    for (int s = 0; s < 140; s++) sim_step(w);

    FrameTelemetry ft0;
    sim_analyze(w, 0.05f, 5.0f, &ft0, true);
    if (ft0.count == 0 || ft0.count > 3) { sim_destroy(w); return res; }

    int main_idx = 0;
    for (int i = 1; i < ft0.count; i++)
        if (ft0.items[i].mass > ft0.items[main_idx].mass) main_idx = i;
    float prev_x = ft0.items[main_idx].cx, prev_y = ft0.items[main_idx].cy;
    float ux = 0, uy = 0, path_len = 0, sum_dip = 0, sum_rad = 0, sum_mf = 0;
    int samples = 0;
    bool broken = false;

    for (int seg = 0; seg < 24; seg++) {
        for (int s = 0; s < 10; s++) sim_step(w);
        FrameTelemetry ft;
        sim_analyze(w, 0.05f, 5.0f, &ft, false);
        if (ft.count == 0 || ft.count > 3) { broken = true; break; }
        int best = 0;
        for (int i = 1; i < ft.count; i++)
            if (ft.items[i].mass > ft.items[best].mass) best = i;
        float dx = ft.items[best].cx - prev_x;
        float dy = ft.items[best].cy - prev_y;
        if (dx > 64) dx -= 128; if (dx < -64) dx += 128;
        if (dy > 64) dy -= 128; if (dy < -64) dy += 128;
        float d = sqrtf(dx * dx + dy * dy);
        if (d > 28.0f) { broken = true; break; }
        ux += dx; uy += dy; path_len += d;
        prev_x = ft.items[best].cx; prev_y = ft.items[best].cy;
        sum_dip += ft.items[best].dipole;
        sum_rad += ft.items[best].radius;
        sum_mf += (ft.total_mass > 1e-4f) ? (ft.items[best].mass / ft.total_mass) : 0.0f;
        samples++;
        res.final_count = ft.count;
    }
    sim_destroy(w);
    if (broken || samples < 24) return res;

    float net_disp = sqrtf(ux * ux + uy * uy);
    res.speed = net_disp / 240.0f;
    res.inst_speed = path_len / 240.0f;
    res.straightness = path_len > 1e-4f ? (net_disp / path_len) : 0.0f;
    res.dipole = sum_dip / samples;
    res.radius = sum_rad / samples;
    res.mass_fraction = sum_mf / samples;

    if (res.mass_fraction > 0.80f && res.radius >= 3.5f && res.radius <= 16.0f && res.final_count == 1) {
        float dip_bonus = fminf(res.dipole / 2.5f, 1.5f);
        res.score = res.speed * (0.35f + 0.65f * res.straightness) * (0.5f + 0.5f * dip_bonus);
    }
    return res;
}

typedef struct {
    int tid;
    int count;
    int C;
    CandRes best[3];
} ThreadJob;

static void *search_worker(void *arg) {
    ThreadJob *job = (ThreadJob *)arg;
    unsigned int rng = 987654321u ^ (job->tid * 2654435761u) ^ (job->C * 12345u);
    memset(job->best, 0, sizeof(job->best));
    for (int i = 0; i < job->count; i++) {
        SimParams p = make_nonreciprocal_swimmer_genome(128, job->C, &rng);
        CandRes r = eval_swimmer(&p, rng ^ i);
        if (r.score > job->best[2].score) {
            job->best[2] = r;
            for (int j = 2; j > 0 && job->best[j].score > job->best[j - 1].score; j--) {
                CandRes tmp = job->best[j - 1];
                job->best[j - 1] = job->best[j];
                job->best[j] = tmp;
            }
        }
    }
    return NULL;
}

static void save_genome_json(const SimParams *p, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return;
    fprintf(fp, "{\n  \"C\": %d, \"K_count\": %d, \"R\": %.2f, \"dt\": %.3f, \"theta_A\": %.4f, \"n_steric\": %.2f, \"flow_scale\": %.4f, \"rep_scale\": %.4f, \"s_reint\": %.3f, \"max_disp\": %.3f,\n  \"kernels\": [\n",
            p->C, p->K_count, p->R, p->dt, p->theta_A, p->n_steric, p->flow_scale, p->rep_scale, p->s_reint, p->max_disp);
    for (int k = 0; k < p->K_count; k++) {
        const KernelSpec *ks = &p->kernels[k];
        fprintf(fp, "    {\"src\":%d,\"dst\":%d,\"R_rel\":%.4f,\"n_rings\":%d,\"ring_r\":[%.4f],\"ring_w\":[%.4f],\"ring_b\":[%.4f],\"mu\":%.4f,\"sigma\":%.4f,\"h\":%.4f}%s\n",
                ks->src, ks->dst, ks->R_rel, ks->n_rings,
                ks->ring_r[0], ks->ring_w[0], ks->ring_b[0],
                ks->mu, ks->sigma, ks->h, (k + 1 < p->K_count ? "," : ""));
    }
    fprintf(fp, "  ]\n}\n");
    fclose(fp);
}

static void stress_test_swimmer(const CandRes *cand, const char *tag) {
    // 1. Pairwise head-on & grazing collisions (8 offsets)
    SimParams p = cand->params;
    p.N = 128; p.log2N = 7;
    int surv2 = 0;
    float mean_pspd = 0.0f;
    unsigned int rng = 555;
    for (int t = 0; t < 8; t++) {
        SimWorld *w = sim_create(&p);
        float off = (t - 3.5f) * 3.0f;
        sim_seed_dipole_creature(w, 34.0f, 64.0f + off * 0.5f, 5.5f, 0.0f, 0.9f, &rng);
        sim_seed_dipole_creature(w, 94.0f, 64.0f - off * 0.5f, 5.5f, 3.14159265f, 0.9f, &rng);
        for (int s = 0; s < 350; s++) sim_step(w);
        FrameTelemetry a0, a1;
        sim_analyze(w, 0.05f, 5.0f, &a0, true);
        for (int s = 0; s < 15; s++) sim_step(w);
        sim_analyze(w, 0.05f, 5.0f, &a1, true);
        if (a1.count >= 2) surv2++;
        mean_pspd += a1.mean_speed / 15.0f;
        sim_destroy(w);
    }
    mean_pspd /= 8.0f;

    // 2. Crowded 256x256 arena with 16 swimmers for 1000 steps!
    SimParams p256 = cand->params;
    p256.N = 256; p256.log2N = 8;
    SimWorld *w256 = sim_create(&p256);
    rng = 8888;
    for (int i = 0; i < 16; i++) {
        float cx = 24.0f + (i % 4) * 62.0f + rand_range(&rng, -8, 8);
        float cy = 24.0f + (i / 4) * 62.0f + rand_range(&rng, -8, 8);
        float ang = rand_range(&rng, 0.0f, 6.2831853f);
        sim_seed_dipole_creature(w256, cx, cy, 5.5f, ang, 0.9f, &rng);
    }
    for (int s = 0; s < 1000; s++) sim_step(w256);
    FrameTelemetry c0, c1;
    sim_analyze(w256, 0.05f, 5.0f, &c0, true);
    for (int s = 0; s < 15; s++) sim_step(w256);
    sim_analyze(w256, 0.05f, 5.0f, &c1, true);

    char path[256];
    snprintf(path, sizeof(path), "/Users/aosman/alife-campaign/results/swimmer_%s_crowd.ppm", tag);
    sim_write_ppm(w256, path);
    snprintf(path, sizeof(path), "/Users/aosman/alife-campaign/results/swimmer_%s.json", tag);
    save_genome_json(&cand->params, path);

    printf("  [%s C=%d] solo_spd=%.3f (inst=%.3f str=%.2f dip=%.2f R=%.1f mf=%.2f) | coll(8): 2s=%d pspd=%.3f | crowd16@1000: n=%2d spd=%.3f max=%.3f dip=%.2f\n",
           tag, p.C, cand->speed, cand->inst_speed, cand->straightness, cand->dipole, cand->radius, cand->mass_fraction,
           surv2, mean_pspd, c1.count, c1.mean_speed / 15.0f, c1.max_speed / 15.0f, c1.mean_dipole);
    fflush(stdout);
    sim_destroy(w256);
}

int main(void) {
    test_orbium_nonlocal_buffer();

    printf("=== PART 2: 8-Thread Search for Properly-Scaled Non-Reciprocal Flow-Lenia Swimmers ===\n");
    for (int C = 2; C <= 3; C++) {
        pthread_t th[8];
        ThreadJob jobs[8];
        for (int t = 0; t < 8; t++) {
            jobs[t].tid = t;
            jobs[t].count = 60; // 480 candidates per C!
            jobs[t].C = C;
            pthread_create(&th[t], NULL, search_worker, &jobs[t]);
        }
        for (int t = 0; t < 8; t++) pthread_join(th[t], NULL);

        // Merge top 4 across threads
        CandRes top[4];
        memset(top, 0, sizeof(top));
        for (int t = 0; t < 8; t++) {
            for (int k = 0; k < 3; k++) {
                CandRes r = jobs[t].best[k];
                if (r.score > top[3].score) {
                    top[3] = r;
                    for (int j = 3; j > 0 && top[j].score > top[j - 1].score; j--) {
                        CandRes tmp = top[j - 1]; top[j - 1] = top[j]; top[j] = tmp;
                    }
                }
            }
        }
        printf("--- Top 4 Swimmers (C=%d, out of 480 candidates) ---\n", C);
        for (int i = 0; i < 4; i++) {
            if (top[i].score <= 0.0f) continue;
            char tag[32];
            snprintf(tag, sizeof(tag), "C%d_top%d", C, i + 1);
            stress_test_swimmer(&top[i], tag);
        }
    }
    return 0;
}
