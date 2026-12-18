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
    }
    return 0;
}
