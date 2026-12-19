#ifndef PORG_CORE_H
#define PORG_CORE_H

#include "sim_core.h"
#include <stdint.h>
#include <stdbool.h>

#define PORG_TILE_SIZE   128
#define PORG_TILE_LOG2   7
#define PORG_MAX_ORGS    512
#define PORG_CHANNELS    2
#define PORG_KERNELS     4

typedef struct {
    float R;
    KernelSpec kernels[PORG_KERNELS];
    float flow_scale;   // lambda_u
    float rep_scale;    // lambda_p
    float theta_A;
    float n_steric;
    float neut[3];      // Matched neutral control genes (log-normal drift baseline)
} PorgGenome;

typedef struct {
    bool alive;
    int id;
    int parent_id;
    int founder_id;     // Exact clonal lineage ID (0..n_founders-1)
    int generation;
    int birth_step;
    int ox, oy;                  // World origin of tile pixel (0,0), in [0, N)

    float *A[PORG_CHANNELS];     // T x T tile fields
    PorgGenome genome;
    float *K_re[PORG_KERNELS];   // Per-organism FFT kernels on T x T
    float *K_im[PORG_KERNELS];
    bool kernels_dirty;

    // Host bookkeeping state (checked every L steps)
    int multi_comp_steps;
    int starve_steps;
    float last_mass;
    float peak_mass;

    // Clean-window body speed tracking (largest own component)
    bool has_prev_pos;
    float prev_wx, prev_wy;      // World position of largest own component
    int clean_steps;             // Steps since last split/birth/edge event
    float last_speed;            // px/step over clean window
} PorgOrg;

typedef struct {
    int N;                       // World size (power of 2, e.g. 256 or 512)
    int log2N;
    int max_orgs;                // Capacity (<= PORG_MAX_ORGS)
    int n_threads;               // Worker threads for per-organism step (1..3)

    // Physics
    float dt;                    // 0.25
    float s_reint;               // 0.55
    float max_disp;              // 1.6
    bool disable_steric;         // For unit test 2 (without steric term)

    // Ecology (EXP3B C2mot_e076 defaults)
    bool enable_food;
    float eta;                   // 0.076 (meta_gain)
    float mu_decay;              // 0.026 (meta_decay)
    float r_F;                   // 0.005 (food_regen, uniform default)
    float r_F_west;              // Optional 2-biome food regen (left half, if > 0)
    float r_F_east;              // Optional 2-biome food regen (right half, if > 0)
    float kappa;                 // 0.14  (food_uptake)
    float D_F;                   // 0.015 (food_diff)
    float allee_M0;              // 0.22
    float homeo_power;           // 1.5
    float food_circ_radius;      // 9.0
    float max_local_mass;        // 6.0

    // Host bookkeeping (every L = 20 steps)
    bool enable_bookkeeping;
    int bookkeep_interval;       // 20
    float M1_ref;                // 159.6 (Medusa median founder mass)
    float comp_thresh;           // 0.08
    float viable_frac;           // 0.40 (viable >= 0.4 M1)
    int split_hold_steps;        // 100  (5 checks)
    int border_band;             // 8    (forced split / debris deletion band)
    float starve_frac;           // 0.60 (W1f: < 0.6 M1)
    int starve_hold_steps;       // 200  (10 checks)
    float tiny_death_frac;       // 0.10 (< 0.1 M1 dies immediately)
    bool relative_starve;        // Optional: scale starve thresh to org peak_mass instead of fixed M1

    // Optional whole-daughter mutation at split (off in Gates 1-4)
    bool enable_mutation;
    float mut_sigma;             // Log-normal sigma on kernel & flow genes
    int mut_genes_per_birth;     // Number of physical genes mutated per birth (0 = all, default 2)
    unsigned int seed;
} PorgParams;

typedef struct {
    // Per-thread scratch for parallel tile updates (zero contention!)
    float *A_next[PORG_CHANNELS];
    float *A_re[PORG_CHANNELS];
    float *A_im[PORG_CHANNELS];
    float *U[PORG_CHANNELS];
    float *A_bar[PORG_CHANNELS];
    float *M_own;
    float *M_tilde;
    float *gx, *gy, *gmx, *gmy;
    float *tmp_re, *tmp_im;
    float *F_tile;
} PorgScratch;

typedef struct {
    PorgParams p;
    FFTSetup fft_world;
    FFTSetup fft_tile;

    // Shared world fields (N x N)
    float *F;
    float *F_next;
    float *F_eff;
    float *Mw;                   // Scatter of all alive organisms' mass
    float *Kc_world_re, *Kc_world_im;
    float *wtmp_re, *wtmp_im;

    // Shared tile homeostasis kernel (T x T, sigma = 9)
    float *Kc_tile_re, *Kc_tile_im;

    // Organism pool
    PorgOrg *orgs;
    int max_orgs;
    int next_id;
    int step_count;
    unsigned int rng;

    // Bookkeeping & conservation telemetry
    double removed_dust_debris;
    double removed_dust_cap;
    double removed_dust_cutoff;
    double returned_food_mass;   // Effective mass returned to F (in organism-mass units: dF / c)
    int total_births;
    int total_normal_splits;
    int total_forced_splits;
    int total_deaths_starve;
    int total_deaths_tiny;
    int slot_overflows;

    // Worker scratch buffers (up to 3 threads)
    int n_scratch;
    PorgScratch scratch[3];
} PorgWorld;

// Default Medusa (C2_top1) genome & EXP3B C2mot_e076 parameters
PorgGenome porg_medusa_genome(void);
PorgParams porg_default_params(int N, unsigned int seed);

// Lifecycle
PorgWorld *porg_create(const PorgParams *params);
void porg_destroy(PorgWorld *pw);

// Organism management
int  porg_spawn_empty(PorgWorld *pw, const PorgGenome *g, int ox, int oy, int parent_id, int generation);
int  porg_seed_medusa(PorgWorld *pw, const PorgGenome *g, float wx, float wy, float angle);
void porg_rebuild_org_kernels(PorgWorld *pw, PorgOrg *org);
void porg_recenter_org(PorgWorld *pw, PorgOrg *org);
void porg_scatter_world_mass(PorgWorld *pw);

// Core stepping & bookkeeping
void porg_step(PorgWorld *pw);
void porg_bookkeep(PorgWorld *pw);

// Helpers / diagnostics
double porg_org_mass(const PorgOrg *org);
double porg_total_mass(const PorgWorld *pw);
double porg_total_food(const PorgWorld *pw);
int    porg_alive_count(const PorgWorld *pw);
double porg_overlap_fraction(PorgWorld *pw);

#endif // PORG_CORE_H
