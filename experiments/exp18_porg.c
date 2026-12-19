#include "../src/porg_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static SimParams shared_medusa_params(int N) {
    PorgGenome g = porg_medusa_genome();
    PorgParams pp = porg_default_params(N, 12345u);
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = N; p.log2N = pp.log2N;
    p.C = 2; p.K_count = 4; p.R = g.R; p.dt = pp.dt;
    p.mode = MODE_FLOW_LENIA;
    p.theta_A = g.theta_A; p.n_steric = g.n_steric;
    p.flow_scale = g.flow_scale; p.rep_scale = g.rep_scale;
    p.s_reint = pp.s_reint; p.max_disp = pp.max_disp;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = pp.r_F; p.food_diff = pp.D_F; p.food_uptake = pp.kappa;
    p.meta_gain = pp.eta; p.meta_decay = pp.mu_decay;
    p.allee_M0 = pp.allee_M0; p.food_circ_radius = pp.food_circ_radius;
    p.homeo_power = pp.homeo_power; p.max_local_mass = pp.max_local_mass;
    memcpy(p.kernels, g.kernels, sizeof(g.kernels));
    return p;
}

// =========================================================================
// TEST 1: Single organism in porg vs shared-matter sim_core.c (float32 parity!)
// =========================================================================
static int test1_single_org_parity(void) {
    printf("\n[TEST 1] Single Medusa: porg vs shared-matter sim_core.c (256x256, 10 steps incl. recentring)\n");
    int N = 256, maskN = N - 1;
    SimParams sp = shared_medusa_params(N);
    SimWorld *sw = sim_create(&sp);

    PorgParams pp = porg_default_params(N, 42u);
    pp.enable_bookkeeping = false;
    PorgWorld *pw = porg_create(&pp);
    PorgGenome g = porg_medusa_genome();

    // Seed an identical off-center Medusa into porg and copy bit-for-bit into shared SimWorld!
    int slot = porg_seed_medusa(pw, &g, 113.0f, 141.0f, 0.7f);
    PorgOrg *org = &pw->orgs[slot];
    // Shift origin slightly off COM so step 1 forces a non-zero recentring!
    int T = PORG_TILE_SIZE;
    for (int ty = 0; ty < T; ty++) {
        for (int tx = 0; tx < T; tx++) {
            int wx = (org->ox + tx) & maskN;
            int wy = (org->oy + ty) & maskN;
            sw->A[0][wy * N + wx] = org->A[0][ty * T + tx];
            sw->A[1][wy * N + wx] = org->A[1][ty * T + tx];
        }
    }
    int ox0 = org->ox, oy0 = org->oy;
    int recentered_count = 0;
    double max_step1 = 0.0, max_step7 = 0.0, max_food7 = 0.0;

    for (int step = 1; step <= 10; step++) {
        int prev_ox = org->ox, prev_oy = org->oy;
        sim_step(sw);
        porg_step(pw);
        if (org->ox != prev_ox || org->oy != prev_oy) recentered_count++;

        // Compare world-mapped A[0], A[1], and F
        double max_a = 0.0, max_f = 0.0;
        for (int wy = 0; wy < N; wy++) {
            for (int wx = 0; wx < N; wx++) {
                int wi = wy * N + wx;
                double df = fabs((double)pw->F[wi] - (double)sw->F_foods[0][wi]);
                if (df > max_f) max_f = df;
                int tx = (wx - org->ox) & maskN;
                int ty = (wy - org->oy) & maskN;
                float pa0 = (tx < T && ty < T) ? org->A[0][ty * T + tx] : 0.0f;
                float pa1 = (tx < T && ty < T) ? org->A[1][ty * T + tx] : 0.0f;
                double d0 = fabs((double)pa0 - (double)sw->A[0][wi]);
                double d1 = fabs((double)pa1 - (double)sw->A[1][wi]);
                if (d0 > max_a) max_a = d0;
                if (d1 > max_a) max_a = d1;
            }
        }
        if (step == 1) max_step1 = max_a;
        if (step == 7) { max_step7 = max_a; max_food7 = max_f; }
        if (step <= 7 || step == 10) {
            printf("  step %2d: max|dA|=%.3e  max|dF|=%.3e  origin=(%3d,%3d)\n",
                   step, max_a, max_f, org->ox, org->oy);
        }
    }
    int pass = (max_step1 < 1e-4 && max_step7 < 2e-3 && max_food7 < 1e-4 && recentered_count > 0);
    printf("  -> recentered=%d times (start %d,%d -> %d,%d) | %s\n",
           recentered_count, ox0, oy0, org->ox, org->oy, pass ? "PASS" : "FAIL");
    sim_destroy(sw);
    porg_destroy(pw);
    return pass;
}

// =========================================================================
// TEST 2: Two organisms in direct contact keep exact own mass (with & without steric)
// =========================================================================
static int test2_contact_mass_conservation(void) {
    printf("\n[TEST 2] Two Medusae in direct head-on contact (200 steps, food OFF): steric ON vs OFF\n");
    int all_pass = 1;
    for (int mode = 0; mode < 2; mode++) {
        PorgParams pp = porg_default_params(256, 77u);
        pp.enable_food = false;
        pp.enable_bookkeeping = false;
        pp.disable_steric = (mode == 1);
        PorgWorld *pw = porg_create(&pp);
        PorgGenome g = porg_medusa_genome();

        int s0 = porg_seed_medusa(pw, &g, 118.0f, 128.0f, 0.0f);       // facing +x
        int s1 = porg_seed_medusa(pw, &g, 138.0f, 128.0f, 3.1415926f); // facing -x (20 px apart -> immediate contact!)
        double m0_init = porg_org_mass(&pw->orgs[s0]);
        double m1_init = porg_org_mass(&pw->orgs[s1]);
        double max_ov = 0.0;
        for (int t = 0; t < 200; t++) {
            porg_step(pw);
            if (t % 10 == 0) {
                double ov = porg_overlap_fraction(pw);
                if (ov > max_ov) max_ov = ov;
            }
        }
        double m0_end = porg_org_mass(&pw->orgs[s0]);
        double m1_end = porg_org_mass(&pw->orgs[s1]);
        double rel0 = fabs(m0_end - m0_init) / m0_init;
        double rel1 = fabs(m1_end - m1_init) / m1_init;
        int pass = (rel0 < 1e-5 && rel1 < 1e-5 && max_ov > 0.01);
        printf("  steric=%-3s | M0: %.6f->%.6f (rel=%.2e) | M1: %.6f->%.6f (rel=%.2e) | peak_overlap=%.1f%% | %s\n",
               mode == 0 ? "ON" : "OFF", m0_init, m0_end, rel0, m1_init, m1_end, rel1, 100.0 * max_ov,
               pass ? "PASS" : "FAIL");
        if (!pass) all_pass = 0;
        porg_destroy(pw);
    }
    return all_pass;
}

// =========================================================================
// TEST 3: Split leaves world image bit-identical, sum == parent, exact Voronoi, genome copied
// =========================================================================
static int test3_split_exactness(void) {
    printf("\n[TEST 3] Split exactness: bit-identical world image, pixel partition, genome copy\n");
    int N = 256, wtot = N * N, T = PORG_TILE_SIZE, maskN = N - 1;
    PorgParams pp = porg_default_params(N, 99u);
    pp.enable_food = false;
    pp.split_hold_steps = 20; // Split on first bookkeep check
    PorgWorld *pw = porg_create(&pp);
    PorgGenome g = porg_medusa_genome();
    g.flow_scale = 23.456f; // Custom marker gene value to verify exact copy

    // Construct a single tile containing TWO well-separated viable bodies + faint debris halo
    int slot = porg_spawn_empty(pw, &g, 64, 64, 0, 3);
    PorgOrg *p = &pw->orgs[slot];
    for (int ty = 0; ty < T; ty++) {
        for (int tx = 0; tx < T; tx++) {
            float d1 = (float)((tx - 40)*(tx - 40) + (ty - 64)*(ty - 64));
            float d2 = (float)((tx - 88)*(tx - 88) + (ty - 64)*(ty - 64));
            float dd = (float)((tx - 64)*(tx - 64) + (ty - 44)*(ty - 44)); // debris between them
            p->A[0][ty * T + tx] = 1.2f * expf(-d1 / 32.0f) + 0.9f * expf(-d2 / 28.0f) + 0.05f * expf(-dd / 16.0f);
            p->A[1][ty * T + tx] = 1.0f * expf(-d1 / 32.0f) + 0.8f * expf(-d2 / 28.0f) + 0.04f * expf(-dd / 16.0f);
        }
    }

    // Snapshot world A0/A1 before split
    float *pre_A0 = calloc(wtot, sizeof(float));
    float *pre_A1 = calloc(wtot, sizeof(float));
    for (int ty = 0; ty < T; ty++) {
        for (int tx = 0; tx < T; tx++) {
            int wi = ((p->oy + ty) & maskN) * N + ((p->ox + tx) & maskN);
            pre_A0[wi] = p->A[0][ty * T + tx];
            pre_A1[wi] = p->A[1][ty * T + tx];
        }
    }
    double mass_before = porg_total_mass(pw);

    porg_bookkeep(pw);

    int alive_after = porg_alive_count(pw);
    float *post_A0 = calloc(wtot, sizeof(float));
    float *post_A1 = calloc(wtot, sizeof(float));
    int *own_cnt = calloc(wtot, sizeof(int));
    int genome_ok = 1, gen_ok = 0;
    for (int i = 0; i < pw->max_orgs; i++) {
        if (!pw->orgs[i].alive) continue;
        PorgOrg *o = &pw->orgs[i];
        if (memcmp(&o->genome, &g, sizeof(PorgGenome)) != 0) genome_ok = 0;
        if (i != slot && o->generation == 4 && o->parent_id == p->id) gen_ok = 1;
        for (int ty = 0; ty < T; ty++) {
            for (int tx = 0; tx < T; tx++) {
                float a0 = o->A[0][ty * T + tx], a1 = o->A[1][ty * T + tx];
                int wi = ((o->oy + ty) & maskN) * N + ((o->ox + tx) & maskN);
                post_A0[wi] += a0;
                post_A1[wi] += a1;
                if (a0 > 0.0f || a1 > 0.0f) own_cnt[wi]++;
            }
        }
    }
    double max_diff = 0.0;
    int multi_owned = 0;
    for (int i = 0; i < wtot; i++) {
        double d0 = fabs((double)post_A0[i] - (double)pre_A0[i]);
        double d1 = fabs((double)post_A1[i] - (double)pre_A1[i]);
        if (d0 > max_diff) max_diff = d0;
        if (d1 > max_diff) max_diff = d1;
        if (own_cnt[i] > 1) multi_owned++;
    }
    double mass_after = porg_total_mass(pw);
    int pass = (alive_after == 2 && max_diff == 0.0 && multi_owned == 0 && genome_ok && gen_ok);
    printf("  alive=%d | max|post-pre|=%.1e | mass=%.6f->%.6f | multi_owned=%d | genome_copy=%d | gen+1=%d | %s\n",
           alive_after, max_diff, mass_before, mass_after, multi_owned, genome_ok, gen_ok,
           pass ? "PASS" : "FAIL");
    free(pre_A0); free(pre_A1); free(post_A0); free(post_A1); free(own_cnt);
    porg_destroy(pw);
    return pass;
}

// =========================================================================
// TEST 4: Starvation return (W1f): tile mass + removed_dust + food/c conserved!
// =========================================================================
static int test4_starvation_conservation(void) {
    printf("\n[TEST 4] Starvation death food return (W1f): tile_mass + removed_dust + food/c exact\n");
    int all_pass = 1;
    const float f_inits[2] = { 0.20f, 0.85f }; // unsaturated vs cap-hitting!
    for (int ci = 0; ci < 2; ci++) {
        PorgParams pp = porg_default_params(256, 123u);
        pp.starve_hold_steps = 20; // Die on first bookkeep check
        PorgWorld *pw = porg_create(&pp);
        for (int i = 0; i < 256 * 256; i++) pw->F[i] = f_inits[ci];
        PorgGenome g = porg_medusa_genome();
        int slot = porg_seed_medusa(pw, &g, 128.0f, 128.0f, 0.3f);
        // Scale mass down to 0.45 M1 (~72) so it triggers W1f starvation (< 0.6 M1)
        PorgOrg *o = &pw->orgs[slot];
        int ttot = PORG_TILE_SIZE * PORG_TILE_SIZE;
        double m0 = porg_org_mass(o);
        float sc = (float)((0.45 * pp.M1_ref) / m0);
        for (int i = 0; i < ttot; i++) { o->A[0][i] *= sc; o->A[1][i] *= sc; }

        double c = (double)pp.kappa / (double)pp.eta;
        double m_before = porg_total_mass(pw);
        double f_before = porg_total_food(pw);
        double budget_before = m_before + pw->removed_dust_cap + pw->removed_dust_debris + f_before / c;

        porg_bookkeep(pw);

        double m_after = porg_total_mass(pw);
        double f_after = porg_total_food(pw);
        double dust_after = pw->removed_dust_cap + pw->removed_dust_debris;
        double budget_after = m_after + dust_after + f_after / c;
        double err = fabs(budget_after - budget_before);
        double recycled_pct = 100.0 * pw->returned_food_mass / m_before;
        int pass = (porg_alive_count(pw) == 0 && pw->total_deaths_starve == 1 && err < 1e-3);
        printf("  F_init=%.2f | M: %.2f->%.2f | returned=%.1f%% | cap_dust=%.2f | |dBudget|=%.3e | %s\n",
               f_inits[ci], m_before, m_after, recycled_pct, pw->removed_dust_cap, err,
               pass ? "PASS" : "FAIL");
        if (!pass) all_pass = 0;
        porg_destroy(pw);
    }
    return all_pass;
}

// =========================================================================
// GATE 4 REPRODUCTION (256x256, 3 seeds in parallel on <=3 threads, porg W1f vs shared)
// =========================================================================
typedef struct {
    int N, steps;
    unsigned int seed;
    double mean_mass, mean_alive, mean_overlap, fast_frac, comp_band_frac;
    double births_per_viable_1k, recycle_frac, ms_per_step;
    int max_gen, births_q4, total_births, total_starve, forced_splits, normal_splits, overflows;
    // Shared baseline stats
    double sh_mean_mass, sh_fast_frac, sh_comp_band_frac;
} Gate4Job;

static void *run_gate4_seed(void *arg) {
    Gate4Job *j = (Gate4Job *)arg;
    int N = j->N;
    PorgParams pp = porg_default_params(N, j->seed);
    pp.n_threads = 1; // 1 thread per seed x 3 seeds = 3 threads total!
    PorgWorld *pw = porg_create(&pp);
    PorgGenome g = porg_medusa_genome();

    // Seed 8 founders (standard 256^2 density)
    int n_init = (N >= 512) ? 32 : 8;
    int grid_s = (N >= 512) ? 6 : 3;
    unsigned int srng = j->seed ^ 0x9E3779B9u;
    for (int k = 0; k < n_init; k++) {
        srng = srng * 1664525u + 1013904223u;
        float jx = ((float)(srng >> 16) / 65536.0f - 0.5f) * 20.0f;
        srng = srng * 1664525u + 1013904223u;
        float jy = ((float)(srng >> 16) / 65536.0f - 0.5f) * 20.0f;
        srng = srng * 1664525u + 1013904223u;
        float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
        float wx = ((k % grid_s) + 0.5f) * ((float)N / (float)grid_s) + jx;
        float wy = ((k / grid_s) + 0.5f) * ((float)N / (float)grid_s) + jy;
        porg_seed_medusa(pw, &g, wx, wy, ang);
    }

    int q_start = j->steps / 2;     // Second half stationary window
    int q4_start = (j->steps * 3) / 4;
    int births_at_q4 = 0, births_at_half = 0;
    double mass_sum = 0.0, alive_sum = 0.0, ov_sum = 0.0, viable_body_steps = 0.0;
    int n_samp = 0;
    int clean_total = 0, clean_band = 0, clean_daughters = 0, clean_daughters_fast = 0;

    double t0 = now_sec();
    for (int t = 1; t <= j->steps; t++) {
        porg_step(pw);
        if (t == q_start) births_at_half = pw->total_births;
        if (t == q4_start) births_at_q4 = pw->total_births;
        if (t > q_start && (t % 200 == 0)) {
            mass_sum += porg_total_mass(pw);
            alive_sum += (double)porg_alive_count(pw);
            ov_sum += porg_overlap_fraction(pw);
            n_samp++;
            for (int i = 0; i < pw->max_orgs; i++) {
                PorgOrg *o = &pw->orgs[i];
                if (!o->alive) continue;
                if (o->generation > j->max_gen) j->max_gen = o->generation;
                if (o->last_mass >= 0.4f * pp.M1_ref) viable_body_steps += 1.0;
                // Clean window (>= 100 steps without split/birth)
                if (o->clean_steps >= 100) {
                    clean_total++;
                    if (o->last_mass >= 0.7f * pp.M1_ref && o->last_mass <= 1.05f * pp.M1_ref)
                        clean_band++;
                    if (o->generation >= 1) {
                        clean_daughters++;
                        if (o->last_speed > 0.12f) clean_daughters_fast++;
                    }
                }
            }
        }
    }
    double elapsed = now_sec() - t0;
    j->ms_per_step = 1000.0 * elapsed / (double)j->steps;
    j->mean_mass = n_samp > 0 ? mass_sum / n_samp : 0.0;
    j->mean_alive = n_samp > 0 ? alive_sum / n_samp : 0.0;
    j->mean_overlap = n_samp > 0 ? ov_sum / n_samp : 0.0;
    j->fast_frac = clean_daughters > 0 ? (double)clean_daughters_fast / clean_daughters : 0.0;
    j->comp_band_frac = clean_total > 0 ? (double)clean_band / clean_total : 0.0;
    double mean_viable = n_samp > 0 ? viable_body_steps / n_samp : 1.0;
    double half_k = (double)(j->steps - q_start) / 1000.0;
    j->births_per_viable_1k = (double)(pw->total_births - births_at_half) / (mean_viable * half_k + 1e-9);
    j->births_q4 = pw->total_births - births_at_q4;
    j->total_births = pw->total_births;
    j->total_starve = pw->total_deaths_starve;
    j->forced_splits = pw->total_forced_splits;
    j->normal_splits = pw->total_normal_splits;
    j->overflows = pw->slot_overflows;
    double tot_ret = pw->returned_food_mass + pw->removed_dust_cap;
    j->recycle_frac = tot_ret > 1e-6 ? pw->returned_food_mass / tot_ret : 0.0;
    porg_destroy(pw);

    // Matched shared-matter baseline (sim_core.c) on same seed & size
    SimParams sp = shared_medusa_params(N);
    SimWorld *sw = sim_create(&sp);
    srng = j->seed ^ 0x9E3779B9u;
    for (int k = 0; k < n_init; k++) {
        srng = srng * 1664525u + 1013904223u;
        float jx = ((float)(srng >> 16) / 65536.0f - 0.5f) * 20.0f;
        srng = srng * 1664525u + 1013904223u;
        float jy = ((float)(srng >> 16) / 65536.0f - 0.5f) * 20.0f;
        srng = srng * 1664525u + 1013904223u;
        float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
        float wx = ((k % grid_s) + 0.5f) * ((float)N / (float)grid_s) + jx;
        float wy = ((k / grid_s) + 0.5f) * ((float)N / (float)grid_s) + jy;
        sim_seed_dipole_creature(sw, wx, wy, 5.5f, ang, 0.9f, &srng);
    }
    double sm_sum = 0.0;
    int sh_n = 0, sh_tot = 0, sh_fast = 0, sh_band = 0;
    FrameTelemetry ft;
    for (int t = 1; t <= j->steps; t++) {
        sim_step(sw);
        if (t > q_start && (t % 20 == 0)) {
            sim_analyze(sw, 0.08f, 0.4f * pp.M1_ref, &ft, true);
            if (t % 200 == 0) {
                sm_sum += ft.total_mass;
                sh_n++;
                for (int c = 0; c < ft.count; c++) {
                    sh_tot++;
                    if (ft.items[c].speed / 20.0f > 0.12f) sh_fast++;
                    if (ft.items[c].mass >= 0.7f * pp.M1_ref && ft.items[c].mass <= 1.05f * pp.M1_ref)
                        sh_band++;
                }
            }
        }
    }
    j->sh_mean_mass = sh_n > 0 ? sm_sum / sh_n : 0.0;
    j->sh_fast_frac = sh_tot > 0 ? (double)sh_fast / sh_tot : 0.0;
    j->sh_comp_band_frac = sh_tot > 0 ? (double)sh_band / sh_tot : 0.0;
    sim_destroy(sw);
    return NULL;
}

static void run_gate4(int N, int steps, int n_seeds) {
    if (n_seeds < 1) n_seeds = 1;
    if (n_seeds > 3) n_seeds = 3; // Strict 3-thread cap
    printf("\n=== EXP 18 PORG W1f Gate 4 Check (%dx%d, %d steps, %d seeds) ===\n", N, N, steps, n_seeds);
    Gate4Job jobs[3];
    pthread_t th[3];
    for (int k = 0; k < n_seeds; k++) {
        memset(&jobs[k], 0, sizeof(Gate4Job));
        jobs[k].N = N; jobs[k].steps = steps; jobs[k].seed = 18001u + (unsigned int)k * 101u;
        pthread_create(&th[k], NULL, run_gate4_seed, &jobs[k]);
    }
    for (int k = 0; k < n_seeds; k++) pthread_join(th[k], NULL);

    for (int k = 0; k < n_seeds; k++) {
        Gate4Job *j = &jobs[k];
        double ratio = j->sh_mean_mass > 1.0 ? j->mean_mass / j->sh_mean_mass : 0.0;
        printf("  seed=%u | M=%.0f (%.2fx shared %.0f) | alive=%.1f | fast=%.2f (sh=%.2f) | band=%.2f (sh=%.2f) | b/v/1k=%.2f | Q4b=%d | maxG=%d | starve=%d | recyc=%.0f%% | ov=%.1f%% | %.2f ms/st\n",
               j->seed, j->mean_mass, ratio, j->sh_mean_mass, j->mean_alive,
               j->fast_frac, j->sh_fast_frac, j->comp_band_frac, j->sh_comp_band_frac,
               j->births_per_viable_1k, j->births_q4, j->max_gen, j->total_starve,
               100.0 * j->recycle_frac, 100.0 * j->mean_overlap, j->ms_per_step);
    }
}

// =========================================================================
// FREE-KERNEL MORPHOLOGY EVOLUTION (23 physical genes + 3 neutral controls)
// =========================================================================
typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t version;
    uint32_t sim_N;
    uint32_t rec_N;
    uint32_t n_channels;
    uint32_t n_frames;
    uint32_t frame_stride;
    float    dt;
    float    max_A;
    float    max_W;
    uint32_t flags;
    uint8_t  reserved[24];
} AlifeHeader;

static inline uint8_t q8(float v) {
    int x = (int)lroundf((v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v)) * 255.0f);
    return (uint8_t)(x < 0 ? 0 : (x > 255 ? 255 : x));
}

static int record_porg_cinema(PorgWorld *pw, const char *alife_path, const char *json_path,
                              const char *label, int n_frames, int stride) {
    int N = pw->p.N, tot = N * N, T = PORG_TILE_SIZE, maskN = N - 1;
    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    if (!fp || !jfp) { if (fp) fclose(fp); if (jfp) fclose(jfp); return 0; }

    AlifeHeader h; memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1; h.sim_N = (uint32_t)N; h.rec_N = (uint32_t)N; h.n_channels = 12;
    h.n_frames = (uint32_t)n_frames; h.frame_stride = (uint32_t)stride;
    h.dt = pw->p.dt; h.max_A = 3.0f; h.max_W = 1.5f; h.flags = 15;
    fwrite(&h, sizeof(h), 1, fp);
    fprintf(jfp, "{\"label\":\"%s\",\"sim_N\":%d,\"rec_N\":%d,\"frame_stride\":%d,\"frames\":[\n",
            label, N, N, stride);

    size_t pbytes = (size_t)tot * 4;
    uint8_t *buf = malloc(pbytes * 3);
    float *cA0 = malloc((size_t)tot * 4), *cA1 = malloc((size_t)tot * 4);
    float *cM  = malloc((size_t)tot * 4);
    float *cTh = malloc((size_t)tot * 4), *cFl = malloc((size_t)tot * 4);
    float *cH01= malloc((size_t)tot * 4), *cRr = malloc((size_t)tot * 4), *cLin = malloc((size_t)tot * 4);

    for (int fr = 0; fr < n_frames; fr++) {
        if (fr > 0) for (int s = 0; s < stride; s++) porg_step(pw);
        uint32_t step = (uint32_t)pw->step_count;
        fwrite(&step, 4, 1, fp);

        memset(cA0, 0, (size_t)tot * 4); memset(cA1, 0, (size_t)tot * 4);
        memset(cM,  0, (size_t)tot * 4); memset(cTh, 0, (size_t)tot * 4);
        memset(cFl, 0, (size_t)tot * 4); memset(cH01,0, (size_t)tot * 4);
        memset(cRr, 0, (size_t)tot * 4); memset(cLin,0, (size_t)tot * 4);

        double m_sum = 0.0, th_sum = 0.0, fl_sum = 0.0, rr_sum = 0.0, h01_sum = 0.0;
        int n_alive = 0, max_gen = 0;
        for (int i = 0; i < pw->max_orgs; i++) {
            PorgOrg *o = &pw->orgs[i];
            if (!o->alive) continue;
            n_alive++;
            if (o->generation > max_gen) max_gen = o->generation;
            float th_n  = (o->genome.theta_A - 0.8f) / 2.6f;
            float fl_n  = (o->genome.flow_scale - 10.0f) / 35.0f;
            float h01_n = (o->genome.kernels[1].h - 0.5f) / 1.8f;
            float rr_avg = 0.25f * (o->genome.kernels[0].R_rel + o->genome.kernels[1].R_rel +
                                    o->genome.kernels[2].R_rel + o->genome.kernels[3].R_rel);
            float rr_n  = (rr_avg - 0.55f) / 0.65f;
            float lin_n = (float)((o->founder_id - 1) & 7) / 7.0f;
            for (int ty = 0; ty < T; ty++) {
                int wy = (o->oy + ty) & maskN;
                for (int tx = 0; tx < T; tx++) {
                    float a0 = o->A[0][ty * T + tx], a1 = o->A[1][ty * T + tx], m = a0 + a1;
                    if (m <= 1e-6f) continue;
                    int wi = wy * N + ((o->ox + tx) & maskN);
                    cA0[wi] += a0; cA1[wi] += a1; cM[wi] += m;
                    cTh[wi] += m * th_n; cFl[wi] += m * fl_n;
                    cH01[wi] += m * h01_n; cRr[wi] += m * rr_n; cLin[wi] += m * lin_n;
                }
            }
            double om = porg_org_mass(o);
            m_sum += om; th_sum += om * o->genome.theta_A; fl_sum += om * o->genome.flow_scale;
            rr_sum += om * rr_avg; h01_sum += om * o->genome.kernels[1].h;
        }
        uint8_t *t0 = buf, *t1 = buf + pbytes, *t2 = buf + 2 * pbytes;
        for (int i = 0; i < tot; i++) {
            int o = i * 4;
            float inv = cM[i] > 1e-6f ? (1.0f / cM[i]) : 0.0f;
            t0[o+0] = q8(cA0[i] / 3.0f); t0[o+1] = q8(cA1[i] / 3.0f);
            t0[o+2] = q8(pw->F[i]);      t0[o+3] = 0;
            t1[o+0] = q8(cLin[i] * inv); t1[o+1] = 0;
            t1[o+2] = q8(cFl[i] * inv);  t1[o+3] = q8(cTh[i] * inv);
            t2[o+0] = 0;                 t2[o+1] = q8(cH01[i] * inv);
            t2[o+2] = q8(cRr[i] * inv);  t2[o+3] = 0;
        }
        fwrite(buf, 1, pbytes * 3, fp);
        fprintf(jfp, "  {\"step\":%u,\"mass\":%.1f,\"alive\":%d,\"max_gen\":%d,\"theta_A\":%.3f,\"flow_scale\":%.2f,\"R_rel\":%.3f,\"h01\":%.3f}%s\n",
                step, m_sum, n_alive, max_gen,
                m_sum > 1 ? th_sum / m_sum : 0, m_sum > 1 ? fl_sum / m_sum : 0,
                m_sum > 1 ? rr_sum / m_sum : 0, m_sum > 1 ? h01_sum / m_sum : 0,
                (fr + 1 < n_frames) ? "," : "");
    }
    fprintf(jfp, "]}\n");
    fclose(fp); fclose(jfp);
    free(buf); free(cA0); free(cA1); free(cM); free(cTh); free(cFl); free(cH01); free(cRr); free(cLin);
    return 1;
}

typedef struct {
    const char *label;
    int N, steps;
    bool two_biome;
    unsigned int seed;
    const char *alife_out;
    const char *json_out;
    char log[8192];
} EvoJob;

static void *run_evolve_job(void *arg) {
    EvoJob *j = (EvoJob *)arg;
    int N = j->N;
    PorgParams pp = porg_default_params(N, j->seed);
    pp.n_threads = 1;
    pp.relative_starve = true;   // Size-neutral starvation & split!
    pp.enable_mutation = true;
    pp.mut_sigma = 0.08f;
    pp.mut_genes_per_birth = 3;
    if (j->two_biome) {
        pp.r_F_west = 0.0025f;   // Sparse Desert (West)
        pp.r_F_east = 0.0085f;   // Rich Reef (East)
    }
    PorgWorld *pw = porg_create(&pp);
    PorgGenome g0 = porg_medusa_genome();
    double rr0 = 0.25 * (g0.kernels[0].R_rel + g0.kernels[1].R_rel + g0.kernels[2].R_rel + g0.kernels[3].R_rel);
    double mu0 = 0.25 * (g0.kernels[0].mu + g0.kernels[1].mu + g0.kernels[2].mu + g0.kernels[3].mu);

    unsigned int srng = j->seed ^ 0x517CC1B7u;
    for (int k = 0; k < 8; k++) {
        srng = srng * 1664525u + 1013904223u;
        float jx = ((float)(srng >> 16) / 65536.0f - 0.5f) * 16.0f;
        srng = srng * 1664525u + 1013904223u;
        float jy = ((float)(srng >> 16) / 65536.0f - 0.5f) * 16.0f;
        srng = srng * 1664525u + 1013904223u;
        float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
        // 4 in West, 4 in East
        float wx = ((k & 1) ? 0.75f : 0.25f) * (float)N + jx;
        float wy = (((k / 2) + 0.5f) * 0.25f) * (float)N + jy;
        porg_seed_medusa(pw, &g0, wx, wy, ang);
    }

    int pos = 0;
    pos += snprintf(j->log + pos, sizeof(j->log) - pos,
        "\n--- [%s] seed=%u %s (rel_starve=ON, mut=3g@0.08) ---\n",
        j->label, j->seed, j->two_biome ? "2-BIOME(W=0.0025/E=0.0085)" : "UNIFORM(rF=0.005)");

    double t0 = now_sec();
    for (int t = 1; t <= j->steps; t++) {
        porg_step(pw);
        if (t % 5000 == 0 || t == j->steps) {
            int alive = 0, maxG = 0, n_clean = 0, n_fast = 0;
            int founder_seen[16] = {0}, n_founders_alive = 0;
            double m_tot = 0, spd_sum = 0;
            double th_s = 0, fl_s = 0, rp_s = 0, rr_s = 0, h01_s = 0, h10_s = 0, mu_s = 0;
            double lth_s = 0, lth_q = 0, lfl_s = 0, lfl_q = 0, lrr_s = 0, lrr_q = 0, ln_s = 0, ln_q = 0;
            // West vs East biome stats
            int nW = 0, nE = 0;
            double mW = 0, mE = 0, thW = 0, thE = 0, flW = 0, flE = 0, rrW = 0, rrE = 0, spW = 0, spE = 0, ntW = 0, ntE = 0;
            int ncW = 0, ncE = 0;

            for (int i = 0; i < pw->max_orgs; i++) {
                PorgOrg *o = &pw->orgs[i];
                if (!o->alive) continue;
                alive++;
                if (o->generation > maxG) maxG = o->generation;
                if (o->founder_id >= 1 && o->founder_id <= 15 && !founder_seen[o->founder_id]) {
                    founder_seen[o->founder_id] = 1; n_founders_alive++;
                }
                double om = porg_org_mass(o);
                m_tot += om;
                double rra = 0.25 * (o->genome.kernels[0].R_rel + o->genome.kernels[1].R_rel +
                                     o->genome.kernels[2].R_rel + o->genome.kernels[3].R_rel);
                double mua = 0.25 * (o->genome.kernels[0].mu + o->genome.kernels[1].mu +
                                     o->genome.kernels[2].mu + o->genome.kernels[3].mu);
                th_s += o->genome.theta_A; fl_s += o->genome.flow_scale; rp_s += o->genome.rep_scale;
                rr_s += rra; h01_s += o->genome.kernels[1].h; h10_s += o->genome.kernels[2].h; mu_s += mua;

                double lth = log(o->genome.theta_A / g0.theta_A);
                double lfl = log(o->genome.flow_scale / g0.flow_scale);
                double lrr = log(rra / rr0);
                double ln  = log(o->genome.neut[0]);
                lth_s += lth; lth_q += lth * lth;
                lfl_s += lfl; lfl_q += lfl * lfl;
                lrr_s += lrr; lrr_q += lrr * lrr;
                ln_s  += ln;  ln_q  += ln * ln;

                if (o->clean_steps >= 100) {
                    n_clean++; spd_sum += o->last_speed;
                    if (o->last_speed > 0.12f) n_fast++;
                }
                int wx_center = (o->ox + PORG_TILE_SIZE / 2) & (N - 1);
                if (wx_center < N / 2) {
                    nW++; mW += om; thW += o->genome.theta_A; flW += o->genome.flow_scale; rrW += rra; ntW += ln;
                    if (o->clean_steps >= 100) { spW += o->last_speed; ncW++; }
                } else {
                    nE++; mE += om; thE += o->genome.theta_A; flE += o->genome.flow_scale; rrE += rra; ntE += ln;
                    if (o->clean_steps >= 100) { spE += o->last_speed; ncE++; }
                }
            }
            double inv = alive > 0 ? 1.0 / alive : 0.0;
            double sd_th = alive > 1 ? sqrt(fmax(0.0, lth_q * inv - (lth_s * inv)*(lth_s * inv))) : 0.0;
            double sd_fl = alive > 1 ? sqrt(fmax(0.0, lfl_q * inv - (lfl_s * inv)*(lfl_s * inv))) : 0.0;
            double sd_rr = alive > 1 ? sqrt(fmax(0.0, lrr_q * inv - (lrr_s * inv)*(lrr_s * inv))) : 0.0;
            double sd_nt = alive > 1 ? sqrt(fmax(0.0, ln_q  * inv - (ln_s  * inv)*(ln_s  * inv))) : 0.0;

            pos += snprintf(j->log + pos, sizeof(j->log) - pos,
                "  t=%5d | N=%2d M=%4.0f (m=%.0f) B=%3d G=%2d Lin=%d/8 | fast=%2.0f%% v=%.2f | th=%.2f(%+.2f) fl=%.1f(%+.2f) rp=%.1f Rr=%.2f(%+.2f) h01=%.2f h10=%.2f mu=%.2f | logSD(th/fl/Rr vs N)=%.2f/%.2f/%.2f vs %.2f | neut=%+.2f\n",
                t, alive, m_tot, m_tot * inv, pw->total_births, maxG, n_founders_alive,
                n_clean > 0 ? 100.0 * n_fast / n_clean : 0.0, n_clean > 0 ? spd_sum / n_clean : 0.0,
                th_s * inv, lth_s * inv, fl_s * inv, lfl_s * inv, rp_s * inv,
                rr_s * inv, lrr_s * inv, h01_s * inv, h10_s * inv, mu_s * inv,
                sd_th, sd_fl, sd_rr, sd_nt, ln_s * inv);
            if (j->two_biome && t == j->steps) {
                pos += snprintf(j->log + pos, sizeof(j->log) - pos,
                    "    BIOME SPLIT @30k | WEST(Sparse n=%2d): m=%5.1f v=%.3f th=%.3f fl=%5.2f Rr=%.3f neut=%+.3f | EAST(Rich n=%2d): m=%5.1f v=%.3f th=%.3f fl=%5.2f Rr=%.3f neut=%+.3f\n",
                    nW, nW ? mW/nW : 0, ncW ? spW/ncW : 0, nW ? thW/nW : 0, nW ? flW/nW : 0, nW ? rrW/nW : 0, nW ? ntW/nW : 0,
                    nE, nE ? mE/nE : 0, ncE ? spE/ncE : 0, nE ? thE/nE : 0, nE ? flE/nE : 0, nE ? rrE/nE : 0, nE ? ntE/nE : 0);
            }
            (void)mu0;
        }
    }
    double elapsed = now_sec() - t0;
    pos += snprintf(j->log + pos, sizeof(j->log) - pos,
        "  Done in %.1fs (%.2f ms/st) | births=%d (norm=%d forced=%d) starve=%d tiny=%d ovf=%d\n",
        elapsed, 1000.0 * elapsed / j->steps, pw->total_births, pw->total_normal_splits,
        pw->total_forced_splits, pw->total_deaths_starve, pw->total_deaths_tiny, pw->slot_overflows);

    if (j->alife_out && j->json_out) {
        if (record_porg_cinema(pw, j->alife_out, j->json_out, j->label, 120, 3)) {
            pos += snprintf(j->log + pos, sizeof(j->log) - pos, "  Saved 120-frame native 256x256 cinema -> %s\n", j->alife_out);
        } else {
            pos += snprintf(j->log + pos, sizeof(j->log) - pos, "  [warn] could not open %s for writing\n", j->alife_out);
        }
    }
    porg_destroy(pw);
    return NULL;
}

static void run_evolve(int steps) {
    printf("\n=== EXP 18 PORG FREE-KERNEL MORPHOLOGY EVOLUTION (256x256, %d steps, 3 parallel runs) ===\n", steps);
    EvoJob jobs[3] = {
        {"PORG-Uniform-s1", 256, steps, false, 18501u,
         "/Users/aosman/alife-campaign/results/porg_evo_uniform_256.alife",
         "/Users/aosman/alife-campaign/results/porg_evo_uniform_256.json", ""},
        {"PORG-2Biome-s1",  256, steps, true,  18601u,
         "/Users/aosman/alife-campaign/results/porg_evo_2biome_256.alife",
         "/Users/aosman/alife-campaign/results/porg_evo_2biome_256.json", ""},
        {"PORG-2Biome-s2",  256, steps, true,  18701u, NULL, NULL, ""}
    };
    pthread_t th[3];
    for (int k = 0; k < 3; k++) pthread_create(&th[k], NULL, run_evolve_job, &jobs[k]);
    for (int k = 0; k < 3; k++) pthread_join(th[k], NULL);
    for (int k = 0; k < 3; k++) printf("%s", jobs[k].log);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1 && !strcmp(argv[1], "--mode") && argc > 2) ? argv[2] : "tests";
    if (!strcmp(mode, "tests")) {
        int p1 = test1_single_org_parity();
        int p2 = test2_contact_mass_conservation();
        int p3 = test3_split_exactness();
        int p4 = test4_starvation_conservation();
        printf("\n=== UNIT TEST SUMMARY: %d/4 PASSED ===\n", p1 + p2 + p3 + p4);
        return (p1 && p2 && p3 && p4) ? 0 : 1;
    } else if (!strcmp(mode, "gate4")) {
        int steps = (argc > 3) ? atoi(argv[3]) : 10000;
        int seeds = (argc > 4) ? atoi(argv[4]) : 3;
        run_gate4(256, steps, seeds);
    } else if (!strcmp(mode, "evolve")) {
        int steps = (argc > 3) ? atoi(argv[3]) : 30000;
        run_evolve(steps);
    }
    return 0;
}
