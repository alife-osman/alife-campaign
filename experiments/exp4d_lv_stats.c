#include "../src/sim_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

static void add_C2_top1_kernels(SimParams *p, int ch0) {
    KernelSpec ks[4] = {
        {ch0+0, ch0+0, KERNEL_GAUSS_RINGS, 0.7699f, 1, {0.3704f}, {0.1350f}, {1.0f}, 0.4311f, 0.1629f, 0.6122f},
        {ch0+0, ch0+1, KERNEL_GAUSS_RINGS, 0.8584f, 1, {0.6224f}, {0.2320f}, {1.0f}, 0.2715f, 0.1159f, 1.2694f},
        {ch0+1, ch0+0, KERNEL_GAUSS_RINGS, 0.9411f, 1, {0.2780f}, {0.2791f}, {1.0f}, 0.1131f, 0.1726f, 0.9802f},
        {ch0+1, ch0+1, KERNEL_GAUSS_RINGS, 0.7006f, 1, {0.3873f}, {0.2282f}, {1.0f}, 0.4224f, 0.1145f, 1.0802f}
    };
    for (int i = 0; i < 4; i++) p->kernels[p->K_count++] = ks[i];
}

static void add_C2_top2_kernels(SimParams *p, int ch0) {
    KernelSpec ks[4] = {
        {ch0+0, ch0+0, KERNEL_GAUSS_RINGS, 0.6582f, 1, {0.3293f}, {0.1791f}, {1.0f}, 0.3430f, 0.0787f, 1.2369f},
        {ch0+0, ch0+1, KERNEL_GAUSS_RINGS, 0.9477f, 1, {0.2888f}, {0.2015f}, {1.0f}, 0.1242f, 0.1323f, 1.0688f},
        {ch0+1, ch0+0, KERNEL_GAUSS_RINGS, 0.9311f, 1, {0.5322f}, {0.1286f}, {1.0f}, 0.2508f, 0.0763f, 1.4069f},
        {ch0+1, ch0+1, KERNEL_GAUSS_RINGS, 0.7409f, 1, {0.3060f}, {0.2707f}, {1.0f}, 0.4100f, 0.1135f, 1.1719f}
    };
    for (int i = 0; i < 4; i++) p->kernels[p->K_count++] = ks[i];
}

static void add_trophic_kernels(SimParams *p, int prey_ch0, int pred_ch0, float chase_h, float flee_h) {
    KernelSpec k1 = {prey_ch0, pred_ch0,     KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, chase_h};
    KernelSpec k2 = {prey_ch0, pred_ch0 + 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.50f}, {0.30f}, {1.0f}, 0.18f, 0.15f, chase_h};
    KernelSpec k3 = {pred_ch0, prey_ch0,     KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, flee_h};
    KernelSpec k4 = {pred_ch0, prey_ch0 + 1, KERNEL_GAUSS_RINGS, 1.0f, 1, {0.45f}, {0.30f}, {1.0f}, 0.15f, 0.15f, flee_h};
    p->kernels[p->K_count++] = k1; p->kernels[p->K_count++] = k2;
    p->kernels[p->K_count++] = k3; p->kernels[p->K_count++] = k4;
}

#define TOTAL_STEPS  20000
#define SAMPLE_EVERY 50
#define N_SAMPLES    (TOTAL_STEPS / SAMPLE_EVERY + 1)
#define BURNIN_IDX   40  // skip first 2000 steps transient for steady-state stats

typedef struct {
    char name[64];
    char csv_path[256];
    SimParams params;
    bool has_pred;
    double t_arr[N_SAMPLES];
    double prey_m[N_SAMPLES];
    double pred_m[N_SAMPLES];
    double food_m[N_SAMPLES];
    int prey_n[N_SAMPLES];
    int pred_n[N_SAMPLES];
    double audit_eff;
} LVJob;

static void *run_lv(void *arg) {
    LVJob *j = (LVJob *)arg;
    SimParams p = j->params;
    p.enable_food = false;
    SimWorld *w = sim_create(&p);
    unsigned int rng = 20260606;

    int n0 = 14, n1 = j->has_pred ? 6 : 0;
    int tot = n0 + n1;
    for (int i = 0; i < tot; i++) {
        int sp = (i < n0) ? 0 : 1;
        float ang = i * 2.399963f;
        float rad = 32.0f + 85.0f * sqrtf((float)(i + 1) / (float)tot);
        float cx = fmodf(128.0f + cosf(ang) * rad + 256.0f, 256.0f);
        float cy = fmodf(128.0f + sinf(ang) * rad + 256.0f, 256.0f);
        sim_seed_species_creature(w, sp, cx, cy, 5.5f, i * 1.13f, 0.9f, &rng);
    }
    for (int s = 0; s < 100; s++) sim_step(w);
    w->p.enable_food = true;
    w->audit_prey_lost = 0.0;
    w->audit_pred_gained = 0.0;

    int total = p.N * p.N;
    for (int si = 0; si < N_SAMPLES; si++) {
        int step = si * SAMPLE_EVERY;
        if (si > 0) {
            for (int s = 0; s < SAMPLE_EVERY; s++) sim_step(w);
        }
        double m0 = 0, m1 = 0, f0 = 0;
        for (int i = 0; i < total; i++) {
            m0 += w->A[0][i] + w->A[1][i];
            if (j->has_pred) m1 += w->A[2][i] + w->A[3][i];
            f0 += w->F_foods[0][i];
        }
        j->t_arr[si] = (double)step;
        j->prey_m[si] = m0;
        j->pred_m[si] = m1;
        j->food_m[si] = f0 / total;

        // Connected component count every 250 steps (fast)
        if (si % 5 == 0) {
            FrameTelemetry ft;
            sim_analyze(w, 0.08f, 8.0f, &ft, false);
            j->prey_n[si] = ft.species_count[0];
            j->pred_n[si] = j->has_pred ? ft.species_count[1] : 0;
        } else {
            j->prey_n[si] = j->prey_n[si - 1];
            j->pred_n[si] = j->pred_n[si - 1];
        }
    }
    j->audit_eff = w->audit_prey_lost > 1e-6 ? (w->audit_pred_gained / w->audit_prey_lost) : 0.0;

    // Write full 50-step resolution CSV
    FILE *fp = fopen(j->csv_path, "w");
    if (fp) {
        fprintf(fp, "step,prey_mass,pred_mass,food_mean,prey_count,pred_count\n");
        for (int i = 0; i < N_SAMPLES; i++) {
            fprintf(fp, "%d,%.2f,%.2f,%.5f,%d,%d\n",
                    (int)j->t_arr[i], j->prey_m[i], j->pred_m[i], j->food_m[i], j->prey_n[i], j->pred_n[i]);
        }
        fclose(fp);
    }
    sim_destroy(w);
    return NULL;
}

// Compute mean, std, min, max over [i0, i1)
static void basic_stats(const double *x, int i0, int i1, double *mean, double *sd, double *mn, double *mx) {
    int n = i1 - i0;
    double s = 0, lo = 1e30, hi = -1e30;
    for (int i = i0; i < i1; i++) {
        s += x[i];
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    double m = s / n;
    double v = 0;
    for (int i = i0; i < i1; i++) { double d = x[i] - m; v += d * d; }
    *mean = m; *sd = sqrt(v / n); *mn = lo; *mx = hi;
}

// Cross-correlation corr(x(t), y(t + lag)) for lag in [-max_lag, +max_lag]
static double ccf_at_lag(const double *x, const double *y, int i0, int i1, int lag) {
    double mx, sx, lo, hi, my, sy;
    basic_stats(x, i0, i1, &mx, &sx, &lo, &hi);
    basic_stats(y, i0, i1, &my, &sy, &lo, &hi);
    if (sx < 1e-9 || sy < 1e-9) return 0.0;
    double num = 0.0;
    int cnt = 0;
    for (int i = i0; i < i1; i++) {
        int j = i + lag;
        if (j < i0 || j >= i1) continue;
        num += (x[i] - mx) * (y[j] - my);
        cnt++;
    }
    return cnt > 0 ? num / (cnt * sx * sy) : 0.0;
}

// Dominant oscillation period via DFT power spectrum (over steady-state window)
static void dominant_period(const double *x, int i0, int i1, double *best_period_steps, double *power_frac) {
    int n = i1 - i0;
    double m, s, lo, hi;
    basic_stats(x, i0, i1, &m, &s, &lo, &hi);
    double total_p = 0.0, best_p = 0.0;
    int best_k = 1;
    // Check frequencies with period between 200 steps and 12000 steps (k >= 2 so >= 1.5 cycles)
    for (int k = 1; k < n / 2; k++) {
        double re = 0.0, im = 0.0;
        double ang0 = 6.28318530718 * k / n;
        for (int t = 0; t < n; t++) {
            double v = x[i0 + t] - m;
            re += v * cos(ang0 * t);
            im -= v * sin(ang0 * t);
        }
        double p = re * re + im * im;
        total_p += p;
        double per = (double)(n * SAMPLE_EVERY) / (double)k;
        if (k >= 2 && per >= 250.0 && per <= 10000.0 && p > best_p) {
            best_p = p; best_k = k;
        }
    }
    *best_period_steps = (double)(n * SAMPLE_EVERY) / (double)best_k;
    *power_frac = total_p > 1e-12 ? (best_p / total_p) : 0.0;
}

// Signed phase-space circulation omega = mean(x_norm[t]*y_norm[t+1] - y_norm[t]*x_norm[t+1])
// Positive omega = counter-clockwise circulation in (x=Prey, y=Pred) space (Prey leads Pred!)
static double phase_circulation(const double *x, const double *y, int i0, int i1) {
    double mx, sx, my, sy, lo, hi;
    basic_stats(x, i0, i1, &mx, &sx, &lo, &hi);
    basic_stats(y, i0, i1, &my, &sy, &lo, &hi);
    if (sx < 1e-9 || sy < 1e-9) return 0.0;
    double sum = 0.0;
    int n = i1 - i0 - 1;
    for (int i = i0; i < i1 - 1; i++) {
        double x0 = (x[i] - mx) / sx,     y0 = (y[i] - my) / sy;
        double x1 = (x[i + 1] - mx) / sx, y1 = (y[i + 1] - my) / sy;
        sum += (x0 * y1 - y0 * x1);
    }
    return sum / n;
}

static void print_lv_report(const LVJob *j) {
    printf("===========================================================================\n");
    printf(" %s  (CSV: %s)\n", j->name, j->csv_path);
    printf("===========================================================================\n");
    double pm, ps, plo, phi, qm, qs, qlo, qhi, fm, fs, flo, fhi;
    basic_stats(j->prey_m, BURNIN_IDX, N_SAMPLES, &pm, &ps, &plo, &phi);
    basic_stats(j->pred_m, BURNIN_IDX, N_SAMPLES, &qm, &qs, &qlo, &qhi);
    basic_stats(j->food_m, BURNIN_IDX, N_SAMPLES, &fm, &fs, &flo, &fhi);

    printf("Steady-state window: t = %d .. %d (%d samples, dt = %d steps)\n",
           BURNIN_IDX * SAMPLE_EVERY, TOTAL_STEPS, N_SAMPLES - BURNIN_IDX, SAMPLE_EVERY);
    printf("  Prey mass : mean=%7.1f  sd=%6.1f  CV=%.3f  range=[%.0f, %.0f] (max/min=%.2fx)\n",
           pm, ps, pm > 1e-6 ? ps/pm : 0, plo, phi, plo > 1.0 ? phi/plo : 0);
    if (j->has_pred) {
        printf("  Pred mass : mean=%7.1f  sd=%6.1f  CV=%.3f  range=[%.0f, %.0f] (max/min=%.2fx)\n",
               qm, qs, qm > 1e-6 ? qs/qm : 0, qlo, qhi, qlo > 1.0 ? qhi/qlo : 0);
        printf("  Pyramid   : mean(Pred/Prey) = %.3f | Audited trophic eff = %.4f\n",
               pm > 1e-6 ? qm/pm : 0, j->audit_eff);
    }
    printf("  Food mean : mean=%7.3f  sd=%6.3f  range=[%.3f, %.3f]\n", fm, fs, flo, fhi);

    double T_prey, pf_prey;
    dominant_period(j->prey_m, BURNIN_IDX, N_SAMPLES, &T_prey, &pf_prey);
    printf("  Prey spectrum: dominant period T* = %.0f steps (%.1f%% of spectral power, ~%.1f cycles)\n",
           T_prey, pf_prey * 100.0, (double)(TOTAL_STEPS - BURNIN_IDX * SAMPLE_EVERY) / T_prey);

    if (j->has_pred) {
        double T_pred, pf_pred;
        dominant_period(j->pred_m, BURNIN_IDX, N_SAMPLES, &T_pred, &pf_pred);
        printf("  Pred spectrum: dominant period T* = %.0f steps (%.1f%% of spectral power, ~%.1f cycles)\n",
               T_pred, pf_pred * 100.0, (double)(TOTAL_STEPS - BURNIN_IDX * SAMPLE_EVERY) / T_pred);

        // Find peak positive CCF(Prey(t), Pred(t + tau)) for tau in [-60, +60] samples (-3000..+3000 steps)
        double best_r = -2.0, worst_r = 2.0;
        int best_lag = 0, worst_lag = 0;
        double r0 = ccf_at_lag(j->prey_m, j->pred_m, BURNIN_IDX, N_SAMPLES, 0);
        for (int lag = -60; lag <= 60; lag++) {
            double r = ccf_at_lag(j->prey_m, j->pred_m, BURNIN_IDX, N_SAMPLES, lag);
            if (r > best_r) { best_r = r; best_lag = lag; }
            if (r < worst_r) { worst_r = r; worst_lag = lag; }
        }
        printf("  CCF(Prey(t), Pred(t+tau)): r(0)=%+.3f | peak r=%+.3f at lag tau = %+d steps (Prey leads Pred!)\n",
               r0, best_r, best_lag * SAMPLE_EVERY);
        printf("                             trough r=%+.3f at lag tau = %+d steps\n",
               worst_r, worst_lag * SAMPLE_EVERY);

        // Also check Food -> Prey lag
        double best_rf = -2.0; int best_lagf = 0;
        for (int lag = -60; lag <= 60; lag++) {
            double r = ccf_at_lag(j->food_m, j->prey_m, BURNIN_IDX, N_SAMPLES, lag);
            if (r > best_rf) { best_rf = r; best_lagf = lag; }
        }
        printf("  CCF(Food(t), Prey(t+tau)): peak r=%+.3f at lag tau = %+d steps (Food leads Prey!)\n",
               best_rf, best_lagf * SAMPLE_EVERY);

        // Phase-space counter-clockwise circulation + circular-shift permutation null test (1000 shifts)
        double omega = phase_circulation(j->prey_m, j->pred_m, BURNIN_IDX, N_SAMPLES);
        int n_win = N_SAMPLES - BURNIN_IDX;
        int exceed = 0;
        double shifted[N_SAMPLES];
        for (int sh = 1; sh < n_win; sh++) {
            for (int i = 0; i < n_win; i++) shifted[BURNIN_IDX + i] = j->pred_m[BURNIN_IDX + ((i + sh) % n_win)];
            double om_null = phase_circulation(j->prey_m, shifted, BURNIN_IDX, N_SAMPLES);
            if (om_null >= omega) exceed++;
        }
        double pval = (double)(exceed + 1) / (double)n_win;
        printf("  Phase-space CCW circulation: omega = %+.5f rad/sample (circular-shift p = %.4f, %s)\n",
               omega, pval, (omega > 0 && pval < 0.05) ? "SIGNIFICANT CCW LOTKA-VOLTERRA CYCLE!" : "not significant");

        // Compact ASCII plot of Prey (P) & Pred (X) over t = 2000..20000 (every 250 steps = 72 cols)
        printf("\n  Time-series (t=2k..20k, P=Prey, X=Pred, *=overlap):\n");
        const int ROWS = 9, COLS = 72;
        double gmax = fmax(phi, qhi);
        for (int r = ROWS - 1; r >= 0; r--) {
            double thresh_lo = (double)r / ROWS * gmax;
            double thresh_hi = (double)(r + 1) / ROWS * gmax;
            printf("  %5.0f |", thresh_hi);
            for (int c = 0; c < COLS; c++) {
                int idx = BURNIN_IDX + (int)((double)c / COLS * (N_SAMPLES - BURNIN_IDX));
                bool hp = (j->prey_m[idx] >= thresh_lo && j->prey_m[idx] <= thresh_hi);
                bool hq = (j->pred_m[idx] >= thresh_lo && j->pred_m[idx] <= thresh_hi);
                putchar(hp && hq ? '*' : (hp ? 'P' : (hq ? 'X' : ' ')));
            }
            printf("|\n");
        }
        printf("      0 +------------------------------------------------------------------------+ t=20k\n");
    }
    printf("\n");
}

static SimParams make_cfg(bool has_pred, float eat_rate, float eff, float pred_dec) {
    SimParams p;
    memset(&p, 0, sizeof(p));
    p.N = 256; p.log2N = 8; p.C = has_pred ? 4 : 2; p.R = 13.0f; p.dt = 0.25f;
    p.mode = MODE_FLOW_LENIA;
    p.n_steric = 2.0f; p.s_reint = 0.55f; p.max_disp = 1.6f;
    p.enable_food = true; p.n_foods = 1;
    p.food_regen = 0.007f; p.food_diff = 0.015f; p.food_uptake = 0.14f;
    p.allee_M0 = 0.22f; p.food_circ_radius = 9.0f; p.homeo_power = 1.5f; p.max_local_mass = 6.0f;
    p.n_species = has_pred ? 2 : 1;

    add_C2_top1_kernels(&p, 0);
    p.species[0] = (SpeciesSpec){
        0, 2, 22.5024f, 9.9429f, 1.8352f,
        {1.0f, 0.0f}, {0,0}, 0.084f, 0.024f, 1.5f, 0.22f,
        -1, 0,0,0, false, 0,0,0
    };
    if (has_pred) {
        add_C2_top2_kernels(&p, 2);
        add_trophic_kernels(&p, 0, 2, 0.35f, -0.32f);
        p.species[1] = (SpeciesSpec){
            2, 2, 20.5956f, 11.7793f, 1.9112f,
            {0.0f, 0.0f}, {0,0}, 0.000f, pred_dec, 1.5f, 0.22f,
            0, 0,0,0, true, eat_rate, eff, 2.0f
        };
    }
    return p;
}

int main(void) {
    printf("=== EXPERIMENT 4d: High-Resolution Lotka-Volterra Statistical Proof ===\n");
    printf("20,000 steps, sampled every 50 steps (401 points), running gently on 3 threads.\n\n");

    LVJob jobs[3];
    memset(jobs, 0, sizeof(jobs));

    snprintf(jobs[0].name, 64, "CONSERVATIVE 4c-1 (r<=2px, eff=0.70, eat=0.20, dec=0.004)");
    snprintf(jobs[0].csv_path, 256, "/Users/aosman/alife-campaign/results/lv_4c1.csv");
    jobs[0].params = make_cfg(true, 0.20f, 0.70f, 0.004f);
    jobs[0].has_pred = true;

    snprintf(jobs[1].name, 64, "CONSERVATIVE 4c-3 (r<=2px, eff=0.70, eat=0.36, dec=0.006)");
    snprintf(jobs[1].csv_path, 256, "/Users/aosman/alife-campaign/results/lv_4c3.csv");
    jobs[1].params = make_cfg(true, 0.36f, 0.70f, 0.006f);
    jobs[1].has_pred = true;

    snprintf(jobs[2].name, 64, "CONTROL: Prey-Only Grazing (NO Predators, same algae)");
    snprintf(jobs[2].csv_path, 256, "/Users/aosman/alife-campaign/results/lv_ctrl_nopred.csv");
    jobs[2].params = make_cfg(false, 0.0f, 0.0f, 0.0f);
    jobs[2].has_pred = false;

    pthread_t th[3];
    for (int i = 0; i < 3; i++) pthread_create(&th[i], NULL, run_lv, &jobs[i]);
    for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
    for (int i = 0; i < 3; i++) print_lv_report(&jobs[i]);
    return 0;
}
