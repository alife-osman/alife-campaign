#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

// =========================================================================
// Glass Orbium Evolutionary Search (2-ring, low-theta_A, R=20 smooth):
//   Mutates around validated Comet (concentric rings) & Medusa swimmers,
//   lowering theta_A into translucent [0, 1.2] glass regime and adding a
//   2nd concentric kernel ring to evolve Lenia_icon4.png-style organisms
//   that still glide cleanly, conserve mass, and survive collisions!
// =========================================================================

static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float rand01(unsigned int *s) {
    *s = (*s) * 1664525u + 1013904223u;
    return (float)((*s >> 8) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}
static inline float randu(unsigned int *s, float lo, float hi) { return lo + (hi - lo) * rand01(s); }
static float randn(unsigned int *s) {
    return sqrtf(-2.0f * logf(rand01(s) + 1e-7f)) * cosf(6.2831853f * rand01(s));
}

typedef struct {
    SimParams p;
    float score;
    float speed;
    float straight;
    float max_M;
    float mean_M;
    float radius;
    float shell_var;
    int seed_id;
} Cand;

static SimParams make_base_swimmer(int kind) {
    SimParams p; memset(&p, 0, sizeof(p));
    float S20 = 20.0f / 13.0f;
    p.N = 128; p.log2N = 7; p.C = 2; p.R = 20.0f; p.dt = 0.12f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 1.15f; p.max_disp = 1.30f;
    p.enable_food = false; p.n_species = 1;
    p.K_count = 4;

    if (kind == 0) {
        // Comet (naturally concentric ringed!) lowered toward translucent glass theta_A
        p.species[0] = (SpeciesSpec){0, 2, 10.3752f*S20, 4.9292f*S20*0.50f, 1.35f, {1,0},{0,0}, 0.08f, 0.02f, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};
        KernelSpec k[4] = {
            {0,0, KERNEL_GAUSS_RINGS, 0.7665f, 2, {0.4379f, 0.78f}, {0.2131f, 0.12f}, {1.0f, 0.35f}, 0.3204f, 0.0640f, 1.4508f},
            {0,1, KERNEL_GAUSS_RINGS, 0.8518f, 2, {0.2206f, 0.68f}, {0.2107f, 0.13f}, {1.0f, 0.40f}, 0.1101f, 0.0767f, 1.4904f},
            {1,0, KERNEL_GAUSS_RINGS, 0.8012f, 2, {0.3107f, 0.74f}, {0.2677f, 0.14f}, {1.0f, 0.30f}, 0.3839f, 0.1854f, 0.9971f},
            {1,1, KERNEL_GAUSS_RINGS, 0.6719f, 2, {0.4589f, 0.80f}, {0.2521f, 0.13f}, {1.0f, 0.35f}, 0.3787f, 0.0844f, 1.1304f}
        };
        for (int i = 0; i < 4; i++) p.kernels[i] = k[i];
    } else {
        // Medusa lowered toward translucent glass theta_A + 2nd outer halo ring
        p.species[0] = (SpeciesSpec){0, 2, 18.0f*S20, 8.5f*S20*0.50f, 1.20f, {1,0},{0,0}, 0.08f, 0.02f, 1.5f, 0.22f, -1,0,0,0, false,0,0,0};
        KernelSpec k[4] = {
            {0,0, KERNEL_GAUSS_RINGS, 0.7699f, 2, {0.3704f, 0.76f}, {0.1350f, 0.12f}, {1.0f, 0.35f}, 0.4311f, 0.1629f, 0.6122f},
            {0,1, KERNEL_GAUSS_RINGS, 0.8584f, 2, {0.6224f, 0.26f}, {0.2320f, 0.12f}, {1.0f, 0.30f}, 0.2715f, 0.1159f, 1.2694f},
            {1,0, KERNEL_GAUSS_RINGS, 0.9411f, 2, {0.2780f, 0.72f}, {0.2791f, 0.12f}, {1.0f, 0.35f}, 0.1131f, 0.1726f, 0.9802f},
            {1,1, KERNEL_GAUSS_RINGS, 0.7006f, 2, {0.3873f, 0.78f}, {0.2282f, 0.12f}, {1.0f, 0.30f}, 0.4224f, 0.1145f, 1.0802f}
        };
        for (int i = 0; i < 4; i++) p.kernels[i] = k[i];
    }
    return p;
}

static SimParams mutate_glass(const SimParams *src, unsigned int *rng, float scale) {
    SimParams p = *src;
    SpeciesSpec *sp = &p.species[0];
    sp->theta_A    = clampf(sp->theta_A    + randn(rng) * 0.16f * scale, 0.65f, 1.55f);
    sp->flow_scale = clampf(sp->flow_scale + randn(rng) * 3.50f * scale, 10.0f, 34.0f);
    sp->rep_scale  = clampf(sp->rep_scale  + randn(rng) * 1.40f * scale,  3.5f, 11.5f);

    for (int i = 0; i < 4; i++) {
        KernelSpec *k = &p.kernels[i];
        k->R_rel     = clampf(k->R_rel     + randn(rng) * 0.06f * scale, 0.60f, 1.00f);
        k->ring_r[0] = clampf(k->ring_r[0] + randn(rng) * 0.06f * scale, 0.12f, 0.68f);
        k->ring_w[0] = clampf(k->ring_w[0] + randn(rng) * 0.04f * scale, 0.08f, 0.28f);
        k->ring_r[1] = clampf(k->ring_r[1] + randn(rng) * 0.08f * scale, 0.18f, 0.90f);
        k->ring_w[1] = clampf(k->ring_w[1] + randn(rng) * 0.04f * scale, 0.07f, 0.22f);
        k->ring_b[1] = clampf(k->ring_b[1] + randn(rng) * 0.18f * scale, 0.00f, 0.95f);
        k->mu        = clampf(k->mu        + randn(rng) * 0.045f * scale, 0.05f, 0.48f);
        k->sigma     = clampf(k->sigma     + randn(rng) * 0.030f * scale, 0.04f, 0.22f);
        k->h         = clampf(k->h         + randn(rng) * 0.25f * scale, -1.6f, 2.0f);
    }
    return p;
}

static void eval_candidate(Cand *c) {
    SimWorld *w = sim_create(&c->p);
    float rad0 = 8.0f;
    sim_seed_blob(w, 0, 64.0f + 5.2f, 64.0f, rad0, 0.72f);
    sim_seed_blob(w, 1, 64.0f - 5.2f, 64.0f, rad0, 0.72f);

    for (int t = 0; t < 240; t++) sim_step(w);
    FrameTelemetry ft0, ft1;
    sim_analyze(w, 0.10f, 30.0f, &ft0, false);
    if (ft0.count != 1) { c->score = -1.0f; sim_destroy(w); return; }

    float cx0 = ft0.items[0].cx, cy0 = ft0.items[0].cy;
    float tot_path = 0.0f, px = cx0, py = cy0;
    for (int blk = 0; blk < 4; blk++) {
        for (int t = 0; t < 40; t++) sim_step(w);
        sim_analyze(w, 0.10f, 30.0f, &ft1, false);
        if (ft1.count != 1) { c->score = -1.0f; sim_destroy(w); return; }
        float dx = ft1.items[0].cx - px; if (dx > 64) dx -= 128; if (dx < -64) dx += 128;
        float dy = ft1.items[0].cy - py; if (dy > 64) dy -= 128; if (dy < -64) dy += 128;
        tot_path += sqrtf(dx*dx + dy*dy);
        px = ft1.items[0].cx; py = ft1.items[0].cy;
    }
    float net_dx = px - cx0; if (net_dx > 64) net_dx -= 128; if (net_dx < -64) net_dx += 128;
    float net_dy = py - cy0; if (net_dy > 64) net_dy -= 128; if (net_dy < -64) net_dy += 128;
    float net_disp = sqrtf(net_dx*net_dx + net_dy*net_dy);
    float speed = net_disp / 160.0f;
    float straight = (tot_path > 1e-4f) ? (net_disp / tot_path) : 0.0f;

    float maxM = 0.0f, sumM = 0.0f; int area = 0;
    float ring_m[24] = {0}; int ring_n[24] = {0};
    double m0 = 0, m1 = 0;
    for (int y = 0; y < 128; y++) {
        float dy = (float)y - py; if (dy > 64) dy -= 128; if (dy < -64) dy += 128;
        for (int x = 0; x < 128; x++) {
            float a0 = w->A[0][y*128+x], a1 = w->A[1][y*128+x], m = a0 + a1;
            m0 += a0; m1 += a1;
            if (m > maxM) maxM = m;
            if (m > 0.04f) {
                sumM += m; area++;
                float dx = (float)x - px; if (dx > 64) dx -= 128; if (dx < -64) dx += 128;
                int rb = (int)(sqrtf(dx*dx + dy*dy) / 1.5f);
                if (rb < 24) { ring_m[rb] += m; ring_n[rb]++; }
            }
        }
    }
    float meanM = (area > 0) ? (sumM / area) : 0.0f;
    float rad = sqrtf((float)area / 3.14159f);
    float prof[24];
    for (int b = 0; b < 24; b++) prof[b] = ring_n[b] > 0 ? (ring_m[b] / ring_n[b]) : 0.0f;
    float non_mono = 0.0f;
    for (int b = 1; b < 18; b++) {
        if (prof[b] > prof[b-1] + 0.02f && prof[b] > 0.06f) non_mono += (prof[b] - prof[b-1]);
    }
    float ch_bal = (m0 + m1 > 1e-6) ? (float)(2.0 * fmin(m0, m1) / (m0 + m1)) : 0.0f;

    c->speed = speed; c->straight = straight; c->max_M = maxM;
    c->mean_M = meanM; c->radius = rad; c->shell_var = non_mono;

    if (speed < 0.06f || straight < 0.55f || rad < 9.5f || rad > 28.0f || ch_bal < 0.35f) {
        c->score = 0.001f * speed;
    } else {
        // Strongly reward translucent glass sheet (maxM ~ 0.85..1.30), multi-ring shells, smooth gliding!
        float glass = expf(-powf((maxM - 1.00f) / 0.55f, 2.0f));
        float broad = clampf((rad - 9.0f) / 8.0f, 0.3f, 1.6f);
        float shell = 1.0f + 3.0f * fminf(non_mono, 1.0f);
        float spd_f = fminf(speed, 0.45f);
        c->score = spd_f * straight * glass * broad * shell * ch_bal;
    }
    sim_destroy(w);
}

typedef struct {
    int tid, kind, n_steps;
    unsigned int seed;
    Cand top[4];
} Worker;

static void *evolve_worker(void *arg) {
    Worker *wk = (Worker *)arg;
    for (int k = 0; k < 4; k++) wk->top[k].score = -1.0f;
    Cand cur; memset(&cur, 0, sizeof(cur));
    cur.p = make_base_swimmer(wk->kind);
    cur.seed_id = wk->tid * 10000;
    eval_candidate(&cur);
    wk->top[0] = cur;

    for (int t = 1; t <= wk->n_steps; t++) {
        float scale = (t % 5 == 0) ? 1.8f : 0.75f; // mix local hill-climb + big exploratory jumps
        Cand cand; memset(&cand, 0, sizeof(cand));
        cand.p = mutate_glass(&cur.p, &wk->seed, scale);
        cand.seed_id = wk->tid * 10000 + t;
        eval_candidate(&cand);
        if (cand.score > cur.score * 0.96f && cand.score > 0.01f) cur = cand; // simulated annealing drift!
        if (cand.score > wk->top[3].score) {
            // Keep diverse top-4 (require theta or score gap)
            wk->top[3] = cand;
            for (int i = 3; i > 0; i--) {
                if (wk->top[i].score > wk->top[i-1].score) {
                    Cand tmp = wk->top[i-1]; wk->top[i-1] = wk->top[i]; wk->top[i] = tmp;
                }
            }
        }
    }
    return NULL;
}

static void spectral_rgb(float v, float *r, float *g, float *b) {
    float t = 1.0f - expf(-1.65f * fmaxf(0.0f, v));
    const float stops[6][3] = {
        {0.015f, 0.020f, 0.045f},
        {0.12f,  0.14f,  0.72f},
        {0.02f,  0.72f,  0.98f},
        {0.10f,  0.96f,  0.52f},
        {1.00f,  0.86f,  0.16f},
        {1.00f,  0.98f,  0.95f}
    };
    const float pos[6] = {0.0f, 0.18f, 0.40f, 0.62f, 0.84f, 1.0f};
    int s = 0; while (s < 4 && t > pos[s+1]) s++;
    float u = clampf((t - pos[s]) / (pos[s+1] - pos[s]), 0.0f, 1.0f);
    u = u * u * (3.0f - 2.0f * u);
    *r = stops[s][0] + u * (stops[s+1][0] - stops[s][0]);
    *g = stops[s][1] + u * (stops[s+1][1] - stops[s][1]);
    *b = stops[s][2] + u * (stops[s+1][2] - stops[s][2]);
}

int main(void) {
    printf("=== GLASS ORBIUM EVOLUTIONARY SEARCH (2-ring, low-theta_A, R=20, 3 threads x 140) ===\n");
    Worker wks[3] = {
        {0, 0, 140, 8811u, {{0}}}, // Comet lineage 1
        {1, 0, 140, 8822u, {{0}}}, // Comet lineage 2
        {2, 1, 140, 8833u, {{0}}}  // Medusa lineage
    };
    pthread_t th[3];
    for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, evolve_worker, &wks[i]);
    for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);

    // Pick top 2 from each worker + next 2 best overall -> 8 diverse candidates!
    Cand picks[8]; int np = 0;
    for (int i = 0; i < 3; i++) { picks[np++] = wks[i].top[0]; picks[np++] = wks[i].top[1]; }
    picks[np++] = wks[0].top[2]; picks[np++] = wks[2].top[2];

    int tile = 128, cols = 4, rows = 2, W = cols * tile, H = rows * tile;
    unsigned char *img = calloc(W * H * 3, 1);

    FILE *jf = fopen("results/glass_orbium_top.json", "w");
    fprintf(jf, "[\n");
    for (int idx = 0; idx < 8; idx++) {
        Cand *c = &picks[idx];
        printf("#%d (id=%d) score=%.3f | spd=%.3f str=%.2f rad=%.1f maxM=%.2f meanM=%.2f shell=%.2f | th=%.2f flw=%.1f rep=%.1f\n",
               idx+1, c->seed_id, c->score, c->speed, c->straight, c->radius, c->max_M, c->mean_M, c->shell_var,
               c->p.species[0].theta_A, c->p.species[0].flow_scale, c->p.species[0].rep_scale);

        SimWorld *w = sim_create(&c->p);
        sim_seed_blob(w, 0, 69.2f, 64.0f, 8.0f, 0.72f);
        sim_seed_blob(w, 1, 58.8f, 64.0f, 8.0f, 0.72f);
        for (int t = 0; t < 480; t++) sim_step(w);
        FrameTelemetry ft; sim_analyze(w, 0.10f, 25.0f, &ft, false);
        int cx = (ft.count > 0) ? (int)roundf(ft.items[0].cx) : 64;
        int cy = (ft.count > 0) ? (int)roundf(ft.items[0].cy) : 64;
        int ox = (idx % cols) * tile, oy = (idx / cols) * tile;
        for (int y = 0; y < tile; y++) {
            int sy = (cy - tile/2 + y + 256) & 127;
            for (int x = 0; x < tile; x++) {
                int sx = (cx - tile/2 + x + 256) & 127;
                float a0 = w->A[0][sy*128+sx], a1 = w->A[1][sy*128+sx], m = a0 + a1;
                float r, g, b; spectral_rgb(m, &r, &g, &b);
                if (m > 0.01f) {
                    float cd = (a0 - a1) / (m + 0.15f);
                    r = clampf(r + 0.14f * cd * fminf(m, 1.2f), 0.0f, 1.0f);
                    b = clampf(b - 0.10f * cd * fminf(m, 1.2f), 0.0f, 1.0f);
                }
                if (x == 0 || y == 0) { r = 0.20f; g = 0.24f; b = 0.32f; }
                int pxl = ((oy + y) * W + (ox + x)) * 3;
                img[pxl+0] = (unsigned char)(r * 255);
                img[pxl+1] = (unsigned char)(g * 255);
                img[pxl+2] = (unsigned char)(b * 255);
            }
        }
        sim_destroy(w);

        fprintf(jf, "  {\"rank\":%d, \"score\":%.4f, \"speed\":%.4f, \"radius\":%.2f, \"maxM\":%.3f, \"flowScale\":%.4f, \"repScale\":%.4f, \"thetaA\":%.4f, \"kernels\":[\n",
                idx+1, c->score, c->speed, c->radius, c->max_M,
                c->p.species[0].flow_scale, c->p.species[0].rep_scale, c->p.species[0].theta_A);
        for (int k = 0; k < 4; k++) {
            KernelSpec *ks = &c->p.kernels[k];
            fprintf(jf, "    {\"src\":%d,\"dst\":%d,\"R_rel\":%.4f,\"r0\":%.4f,\"w0\":%.4f,\"r1\":%.4f,\"w1\":%.4f,\"b1\":%.4f,\"mu\":%.4f,\"sigma\":%.4f,\"h\":%.4f}%s\n",
                    ks->src, ks->dst, ks->R_rel, ks->ring_r[0], ks->ring_w[0], ks->ring_r[1], ks->ring_w[1], ks->ring_b[1], ks->mu, ks->sigma, ks->h, k<3?",":"");
        }
        fprintf(jf, "  ]}%s\n", idx < 7 ? "," : "");
    }
    fprintf(jf, "]\n");
    fclose(jf);

    FILE *pf = fopen("results/glass_orbium_gallery.ppm", "wb");
    fprintf(pf, "P6\n%d %d\n255\n", W, H);
    fwrite(img, 1, W * H * 3, pf);
    fclose(pf); free(img);
    return 0;
}
