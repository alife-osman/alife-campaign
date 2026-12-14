#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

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
    float dx = x1 - x2;
    float dy = y1 - y2;
    if (dx > 0.5f * N) dx -= N;
    if (dx < -0.5f * N) dx += N;
    if (dy > 0.5f * N) dy -= N;
    if (dy < -0.5f * N) dy += N;
    return sqrtf(dx * dx + dy * dy);
}

// -------------------------------------------------------------------------
// Part A: Classical Orbium solo + collision benchmark
// -------------------------------------------------------------------------
static void test_orbium_baseline_and_hybrid(void) {
    printf("=== PART A: Classical Orbium vs Reaction-Advection Hybrid ===\n");

    // 1. Solo Orbium verification
    SimParams p = preset_orbium(128);
    SimWorld *w = sim_create(&p);
    sim_seed_orbium(w, 64.0f, 64.0f, 0.0f, 1.0f);

    FrameTelemetry t0, t1;
    for (int i = 0; i < 50; i++) sim_step(w);
    sim_analyze(w, 0.05f, 5.0f, &t0, true);
    float x0 = t0.count > 0 ? t0.items[0].cx : 0;
    float y0 = t0.count > 0 ? t0.items[0].cy : 0;
    float vx_orb = 0, vy_orb = 0;

    for (int i = 0; i < 100; i++) sim_step(w);
    sim_analyze(w, 0.05f, 5.0f, &t1, true);
    if (t1.count > 0 && t0.count > 0) {
        float dx = t1.items[0].cx - x0;
        float dy = t1.items[0].cy - y0;
        if (dx > 64) dx -= 128; if (dx < -64) dx += 128;
        if (dy > 64) dy -= 128; if (dy < -64) dy += 128;
        vx_orb = dx / 100.0f;
        vy_orb = dy / 100.0f;
        printf("Solo Classical Orbium: count=%d mass=%.1f speed=%.4f px/step (v=(%.3f,%.3f), R=%.1f)\n",
               t1.count, t1.items[0].mass, sqrtf(vx_orb*vx_orb + vy_orb*vy_orb), vx_orb, vy_orb, t1.items[0].radius);
    } else {
        printf("Solo Classical Orbium FAILED (count=%d)\n", t1.count);
    }
    sim_destroy(w);

    // Heading of unrotated Orbium
    float heading = atan2f(vy_orb, vx_orb);

    // 2. Test collision survival across 8 impact offsets for Classical + Hybrid variants
    struct {
        const char *name;
        SimMode mode;
        float flow_scale;
        float rep_scale;
        float theta_A;
        float react_rate;
        bool decoupled;
    } configs[] = {
        {"Classical Lenia (baseline)",   MODE_CLASSICAL_LENIA,          0.0f, 0.0f, 1.0f, 1.0f, false},
        {"Hybrid rep=0.5 th=0.5 (dec)",  MODE_HYBRID_REACTION_ADVECTION,0.0f, 0.5f, 0.5f, 1.0f, true},
        {"Hybrid rep=1.5 th=0.4 (dec)",  MODE_HYBRID_REACTION_ADVECTION,0.0f, 1.5f, 0.4f, 1.0f, true},
        {"Hybrid rep=3.0 th=0.3 (dec)",  MODE_HYBRID_REACTION_ADVECTION,0.0f, 3.0f, 0.3f, 1.0f, true},
        {"Hybrid flow=0.5 rep=1.0",      MODE_HYBRID_REACTION_ADVECTION,0.5f, 1.0f, 0.8f, 0.7f, false},
        {"Hybrid flow=1.0 rep=1.5",      MODE_HYBRID_REACTION_ADVECTION,1.0f, 1.5f, 0.8f, 0.5f, false},
    };
    int ncfg = sizeof(configs) / sizeof(configs[0]);

    float offsets[8] = {0.0f, 3.0f, 6.0f, 9.0f, 12.0f, 15.0f, 18.0f, 21.0f};
    for (int ci = 0; ci < ncfg; ci++) {
        SimParams hp = preset_orbium(128);
        hp.mode = configs[ci].mode;
        hp.flow_scale = configs[ci].flow_scale;
        hp.rep_scale = configs[ci].rep_scale;
        hp.theta_A = configs[ci].theta_A;
        hp.n_steric = 2.0f;
        hp.s_reint = 0.65f;
        hp.max_disp = 1.5f;
        hp.react_rate = configs[ci].react_rate;
        hp.decoupled_pressure = configs[ci].decoupled;
        hp.clip_max = 1.0f;

        // First test solo stability & speed
        SimWorld *ws = sim_create(&hp);
        sim_seed_orbium(ws, 64.0f, 64.0f, -heading, 1.0f); // moving along +x
        for (int s = 0; s < 50; s++) sim_step(ws);
        FrameTelemetry a0, a1;
        sim_analyze(ws, 0.05f, 5.0f, &a0, true);
        for (int s = 0; s < 100; s++) sim_step(ws);
        sim_analyze(ws, 0.05f, 5.0f, &a1, true);
        float solo_spd = 0.0f;
        int solo_ok = (a0.count == 1 && a1.count == 1);
        if (solo_ok) {
            solo_spd = periodic_dist(a0.items[0].cx, a0.items[0].cy, a1.items[0].cx, a1.items[0].cy, 128.0f) / 100.0f;
        }
        sim_destroy(ws);

        // Collision trials (two Orbiums heading directly toward each other)
        int both_survived = 0, one_survived = 0, both_died = 0;
        float post_spd_sum = 0.0f;
        int post_spd_n = 0;
        for (int oi = 0; oi < 8; oi++) {
            SimWorld *wc = sim_create(&hp);
            // Left one moving +x, right one moving -x
            sim_seed_orbium(wc, 36.0f, 64.0f - offsets[oi] * 0.5f, -heading, 1.0f);
            sim_seed_orbium(wc, 92.0f, 64.0f + offsets[oi] * 0.5f, -heading + 3.14159265f, 1.0f);
            for (int s = 0; s < 350; s++) sim_step(wc);
            FrameTelemetry c0, c1;
            sim_analyze(wc, 0.05f, 5.0f, &c0, true);
            for (int s = 0; s < 40; s++) sim_step(wc);
            sim_analyze(wc, 0.05f, 5.0f, &c1, true);

            if (c1.count >= 2) both_survived++;
            else if (c1.count == 1) one_survived++;
            else both_died++;

            if (c1.count > 0) {
                post_spd_sum += c1.mean_speed / 40.0f;
                post_spd_n++;
            }
            sim_destroy(wc);
        }
        printf("  %-30s | solo_ok=%d solo_spd=%.3f | coll(8): 2surv=%d 1surv=%d 0surv=%d | post_spd=%.3f\n",
               configs[ci].name, solo_ok, solo_spd, both_survived, one_survived, both_died,
               post_spd_n > 0 ? post_spd_sum / post_spd_n : 0.0f);
    }
    printf("\n");
}

// -------------------------------------------------------------------------
// Part B: Search for Fast Multi-Part Non-Reciprocal Flow-Lenia Swimmers
// -------------------------------------------------------------------------
// Construct a structured 3-channel (or 2-channel) non-reciprocal Flow-Lenia genome
// where channel interactions break symmetry (e.g. ch0 chases ch1, ch1 chases ch2 or flees ch0)
// while keeping cohesion so creatures form tight, fast, self-propelled bodies.
static SimParams make_random_flow_genome(int N, int C, unsigned int *rng) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N; while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
    p.C = C;
    p.R = 13.0f;
    p.dt = 0.2f;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = 1.0f;
    p.n_steric = 2.0f;
    p.flow_scale = 1.0f;
    p.rep_scale = 1.0f;
    p.s_reint = 0.65f;
    p.max_disp = 1.8f;
    p.decoupled_pressure = false;

    int k = 0;
    // All src->dst pairs (C*C kernels)
    for (int src = 0; src < C; src++) {
        for (int dst = 0; dst < C; dst++) {
            KernelSpec *ks = &p.kernels[k++];
            ks->src = src;
            ks->dst = dst;
            ks->type = KERNEL_GAUSS_RINGS;
            ks->R_rel = rand_range(rng, 0.55f, 1.0f);
            ks->n_rings = 1 + (int)(rand01(rng) * 2.0f); // 1 or 2 rings
            for (int b = 0; b < ks->n_rings; b++) {
                ks->ring_r[b] = rand_range(rng, 0.15f, 0.85f);
                ks->ring_w[b] = rand_range(rng, 0.08f, 0.25f);
                ks->ring_b[b] = rand_range(rng, 0.3f, 1.0f);
            }
            if (src == dst) {
                // Self-cohesion kernel (positive weight, medium mu)
                ks->mu = rand_range(rng, 0.10f, 0.38f);
                ks->sigma = rand_range(rng, 0.03f, 0.14f);
                ks->h = rand_range(rng, 0.35f, 1.2f);
            } else {
                // Cross-channel kernel (can be attractive or repulsive, asymmetric!)
                ks->mu = rand_range(rng, 0.05f, 0.40f);
                ks->sigma = rand_range(rng, 0.03f, 0.16f);
                ks->h = rand_range(rng, -1.2f, 1.2f);
            }
        }
    }
    p.K_count = k;
    return p;
}

typedef struct {
    SimParams params;
    float speed;          // px/step sustained displacement
    float inst_speed;     // instantaneous path speed
    float straightness;   // net_disp / path_len
    float dipole;         // inter-channel separation (multi-part metric)
    float radius;
    float mass_fraction;  // fraction of total mass inside the main body
    int final_count;
    float score;
} CandidateResult;

static CandidateResult evaluate_flow_genome(const SimParams *p, unsigned int seed) {
    CandidateResult res;
    memset(&res, 0, sizeof(res));
    res.params = *p;

    SimWorld *w = sim_create(p);
    unsigned int rng = seed;
    // Seed a single asymmetric multi-channel creature in the center
    sim_seed_dipole_creature(w, 64.0f, 64.0f, 5.5f, 0.4f, 0.85f, &rng);

    // Warmup 150 steps so it self-organizes into its natural body
    for (int s = 0; s < 150; s++) sim_step(w);

    FrameTelemetry ft0;
    sim_analyze(w, 0.05f, 5.0f, &ft0, true);
    if (ft0.count == 0 || ft0.count > 3) {
        sim_destroy(w);
        return res;
    }

    // Track the largest creature over 250 steps (sampling every 10 steps)
    int main_idx = 0;
    for (int i = 1; i < ft0.count; i++) {
        if (ft0.items[i].mass > ft0.items[main_idx].mass) main_idx = i;
    }
    float prev_x = ft0.items[main_idx].cx;
    float prev_y = ft0.items[main_idx].cy;
    float ux = 0.0f, uy = 0.0f; // unwrapped displacement
    float path_len = 0.0f;
    float sum_dip = 0.0f;
    float sum_rad = 0.0f;
    float sum_mfrac = 0.0f;
    int samples = 0;
    bool broken = false;

    for (int seg = 0; seg < 25; seg++) {
        for (int s = 0; s < 10; s++) sim_step(w);
        FrameTelemetry ft;
        sim_analyze(w, 0.05f, 5.0f, &ft, false);
        if (ft.count == 0 || ft.count > 4) { broken = true; break; }
        int best = 0;
        for (int i = 1; i < ft.count; i++) {
            if (ft.items[i].mass > ft.items[best].mass) best = i;
        }
        float cx = ft.items[best].cx;
        float cy = ft.items[best].cy;
        float dx = cx - prev_x;
        float dy = cy - prev_y;
        if (dx > 64.0f) dx -= 128.0f; if (dx < -64.0f) dx += 128.0f;
        if (dy > 64.0f) dy -= 128.0f; if (dy < -64.0f) dy += 128.0f;
        float step_d = sqrtf(dx * dx + dy * dy);
        if (step_d > 25.0f) { broken = true; break; } // jump/split artifact
        ux += dx; uy += dy;
        path_len += step_d;
        prev_x = cx; prev_y = cy;
        sum_dip += ft.items[best].dipole;
        sum_rad += ft.items[best].radius;
        sum_mfrac += (ft.total_mass > 1e-4f) ? (ft.items[best].mass / ft.total_mass) : 0.0f;
        samples++;
        res.final_count = ft.count;
    }

    sim_destroy(w);
    if (broken || samples < 25) return res;

    float net_disp = sqrtf(ux * ux + uy * uy);
    res.speed = net_disp / 250.0f;
    res.inst_speed = path_len / 250.0f;
    res.straightness = path_len > 1e-4f ? (net_disp / path_len) : 0.0f;
    res.dipole = sum_dip / samples;
    res.radius = sum_rad / samples;
    res.mass_fraction = sum_mfrac / samples;

    // Score favors: fast sustained net speed, intact single body (mass_fraction ~ 1),
    // compact radius (4..18 px), multi-part dipole > 1.0 px, and decent straightness
    if (res.mass_fraction > 0.70f && res.radius >= 3.5f && res.radius <= 18.0f && res.final_count <= 2) {
        float dip_bonus = fminf(res.dipole / 3.0f, 1.5f);
        res.score = res.speed * (0.4f + 0.6f * res.straightness) * (0.5f + 0.5f * dip_bonus) * res.mass_fraction;
    }
    return res;
}

static void print_genome_json(const SimParams *p, FILE *fp) {
    fprintf(fp, "{\n  \"C\": %d, \"K_count\": %d, \"R\": %.2f, \"dt\": %.3f, \"theta_A\": %.3f, \"n_steric\": %.2f, \"s_reint\": %.3f,\n  \"kernels\": [\n",
            p->C, p->K_count, p->R, p->dt, p->theta_A, p->n_steric, p->s_reint);
    for (int k = 0; k < p->K_count; k++) {
        const KernelSpec *ks = &p->kernels[k];
        fprintf(fp, "    {\"src\":%d,\"dst\":%d,\"R_rel\":%.4f,\"n_rings\":%d,\"ring_r\":[%.4f,%.4f],\"ring_w\":[%.4f,%.4f],\"ring_b\":[%.4f,%.4f],\"mu\":%.4f,\"sigma\":%.4f,\"h\":%.4f}%s\n",
                ks->src, ks->dst, ks->R_rel, ks->n_rings,
                ks->ring_r[0], ks->ring_r[1], ks->ring_w[0], ks->ring_w[1], ks->ring_b[0], ks->ring_b[1],
                ks->mu, ks->sigma, ks->h, (k + 1 < p->K_count ? "," : ""));
    }
    fprintf(fp, "  ]\n}\n");
}

static void test_flow_crowd_and_collisions(const CandidateResult *cand, int rank) {
    // 1. Test 2-creature head-on/grazing collisions on 128x128
    SimParams p = cand->params;
    p.N = 128; p.log2N = 7;

    int survived_pairs = 0;
    float mean_post_spd = 0.0f;
    unsigned int rng = 9001 + rank * 17;
    for (int trial = 0; trial < 8; trial++) {
        SimWorld *w = sim_create(&p);
        float offset = (trial - 3.5f) * 3.0f;
        sim_seed_dipole_creature(w, 36.0f, 64.0f + offset * 0.5f, 5.5f, 0.0f, 0.85f, &rng);
        sim_seed_dipole_creature(w, 92.0f, 64.0f - offset * 0.5f, 5.5f, 3.14159265f, 0.85f, &rng);
        for (int s = 0; s < 400; s++) sim_step(w);
        FrameTelemetry t0, t1;
        sim_analyze(w, 0.05f, 5.0f, &t0, true);
        for (int s = 0; s < 30; s++) sim_step(w);
        sim_analyze(w, 0.05f, 5.0f, &t1, true);
        if (t1.count >= 2) survived_pairs++;
        mean_post_spd += t1.mean_speed / 30.0f;
        sim_destroy(w);
    }
    mean_post_spd /= 8.0f;

    // 2. Crowded 256x256 arena with 14 creatures for 1000 steps!
    SimParams p256 = cand->params;
    p256.N = 256; p256.log2N = 8;
    SimWorld *w256 = sim_create(&p256);
    rng = 4242 + rank;
    for (int i = 0; i < 14; i++) {
        float cx = 24.0f + (i % 4) * 60.0f + rand_range(&rng, -10, 10);
        float cy = 24.0f + (i / 4) * 60.0f + rand_range(&rng, -10, 10);
        float ang = rand_range(&rng, 0.0f, 6.2831853f);
        sim_seed_dipole_creature(w256, cx, cy, 5.5f, ang, 0.85f, &rng);
    }
    for (int s = 0; s < 1000; s++) sim_step(w256);
    FrameTelemetry c0, c1;
    sim_analyze(w256, 0.05f, 5.0f, &c0, true);
    for (int s = 0; s < 30; s++) sim_step(w256);
    sim_analyze(w256, 0.05f, 5.0f, &c1, true);

    char ppm_path[256];
    snprintf(ppm_path, sizeof(ppm_path), "/Users/aosman/alife-campaign/results/flow_top%d_crowd.ppm", rank);
    sim_write_ppm(w256, ppm_path);

    printf("  [Top #%d C=%d] solo_spd=%.3f (inst=%.3f, str=%.2f, dip=%.2f, R=%.1f, mfrac=%.2f) | coll(8): >=2surv=%d post_spd=%.3f | crowd256@1000: n=%d spd=%.3f max_spd=%.3f dip=%.2f\n",
           rank, p.C, cand->speed, cand->inst_speed, cand->straightness, cand->dipole, cand->radius, cand->mass_fraction,
           survived_pairs, mean_post_spd, c1.count, c1.mean_speed / 30.0f, c1.max_speed / 30.0f, c1.mean_dipole);

    sim_destroy(w256);
}

int main(void) {
    test_orbium_baseline_and_hybrid();

    printf("=== PART B: Searching Multi-Channel Non-Reciprocal Flow-Lenia Swimmers ===\n");
    unsigned int rng = 13372026;
    const int N_TRIALS = 240;
    CandidateResult top[5];
    memset(top, 0, sizeof(top));

    for (int i = 0; i < N_TRIALS; i++) {
        int C = (i < 120) ? 2 : 3;
        SimParams p = make_random_flow_genome(128, C, &rng);
        CandidateResult r = evaluate_flow_genome(&p, 7000 + i);
        if (r.score > top[4].score) {
            top[4] = r;
            // insertion sort
            for (int j = 4; j > 0 && top[j].score > top[j - 1].score; j--) {
                CandidateResult tmp = top[j - 1];
                top[j - 1] = top[j];
                top[j] = tmp;
            }
        }
        if ((i + 1) % 60 == 0) {
            printf("  ...evaluated %d/%d candidates (best score=%.4f, best spd=%.3f)\n",
                   i + 1, N_TRIALS, top[0].score, top[0].speed);
            fflush(stdout);
        }
    }

    printf("\n--- Top 5 Flow-Lenia Swimmers: Collision & 256x256 Crowd Stress Test ---\n");
    for (int i = 0; i < 5; i++) {
        if (top[i].score <= 0.0f) continue;
        test_flow_crowd_and_collisions(&top[i], i + 1);
        char json_path[256];
        snprintf(json_path, sizeof(json_path), "/Users/aosman/alife-campaign/results/flow_top%d.json", i + 1);
        FILE *fp = fopen(json_path, "w");
        if (fp) { print_genome_json(&top[i].params, fp); fclose(fp); }
    }
    return 0;
}
