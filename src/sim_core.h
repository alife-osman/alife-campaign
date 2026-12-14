#ifndef SIM_CORE_H
#define SIM_CORE_H

#include <stdint.h>
#include <stdbool.h>
#include <Accelerate/Accelerate.h>

#define MAX_CHANNELS  6
#define MAX_KERNELS   36
#define MAX_RINGS     3
#define MAX_SPECIES   3
#define MAX_FOODS     2
#define MAX_CREATURES 512

typedef enum {
    KERNEL_EXP_BUMP = 0,   // Classic Lenia exp(4 - 1/(r'(1-r')))
    KERNEL_GAUSS_RINGS = 1 // Multi-ring Gaussian (Flow-Lenia standard)
} KernelType;

typedef enum {
    MODE_CLASSICAL_LENIA = 0,
    MODE_FLOW_LENIA = 1,
    MODE_HYBRID_REACTION_ADVECTION = 2
} SimMode;

typedef struct {
    int src;                 // source channel
    int dst;                 // target channel
    KernelType type;
    float R_rel;             // kernel radius as fraction of world R
    int n_rings;             // 1..MAX_RINGS
    float ring_r[MAX_RINGS]; // peak radius in [0,1]
    float ring_w[MAX_RINGS]; // ring width (sigma)
    float ring_b[MAX_RINGS]; // ring relative weight
    float mu;                // growth center
    float sigma;             // growth width
    float h;                 // interaction weight (signed allowed)
} KernelSpec;

typedef struct {
    int ch_start;            // inclusive channel index
    int ch_count;            // number of organs/channels for this species
    float flow_scale;        // per-species affinity flow scale (0 -> use global)
    float rep_scale;         // per-species steric repulsion scale (0 -> use global)
    float theta_A;           // per-species crowding threshold (0 -> use global)

    // Ecological traits
    float diet[MAX_FOODS];   // relative foraging efficiency on F_0, F_1
    float uptake[MAX_FOODS]; // consumption rate of F_0, F_1 (if <=0 uses global*diet)
    float meta_gain;         // eta (if <=0 uses global)
    float meta_decay;        // basal decay (if <=0 uses global)
    float homeo_power;       // stoichiometric homeostasis p (if <0 uses global)
    float allee_M0;          // Allee M0 (if <0 uses global)

    // Optional trophic predation on another species
    int prey_species;        // -1 = non-predator; >=0 = index of prey species
    float pred_gain;         // legacy non-conservative gain (used when pred_conservative == false)
    float pred_drain;        // legacy drain
    float pred_sat;          // legacy half-saturation
    bool pred_conservative;  // true: exact symmetric contact flux J(x->y), gain = eff * lost
    float pred_eat_rate;     // lambda_eat: contact eating rate
    float pred_eff;          // trophic efficiency epsilon in (0, 1), e.g. 0.65..0.75
    float pred_contact_r;    // contact stencil radius in px (1.5..2.5 px, true membrane touch!)
} SpeciesSpec;

typedef struct {
    int N;                   // grid size (power of 2, e.g. 128, 256, 512)
    int log2N;
    int C;                   // total matter channels (1..MAX_CHANNELS)
    int K_count;             // number of kernels (1..MAX_KERNELS)
    float R;                 // base kernel radius in pixels
    float dt;                // time step
    SimMode mode;

    // Flow-Lenia / advection defaults
    float theta_A;           // steric crowding threshold
    float n_steric;          // steric exponent (typically 2.0)
    float flow_scale;        // multiplier on affinity gradient
    float rep_scale;         // multiplier on steric repulsion gradient
    float s_reint;           // reintegration square half-width (e.g. 0.55)
    float max_disp;          // clamp on |dt * F| in pixels (e.g. 1.6)
    bool decoupled_pressure;

    // Hybrid reaction parameters
    float react_rate;
    float clip_max;
    float crowd_rep_scale;
    float crowd_thresh;
    float crowd_radius;

    // Ecology / food field parameters
    bool enable_food;
    int n_foods;             // 1 or 2 (0 defaults to 1 when enable_food is true)
    float food_regen;        // default r_F (also food_regen_per[0])
    float food_regen_per[MAX_FOODS]; // optional per-food regen (if >0)
    float food_diff;         // D_F
    float food_uptake;       // default kappa
    float meta_gain;         // default eta
    float meta_decay;        // default mu_decay
    float meta_move_cost;
    bool food_gated_by_affinity;
    float allee_M0;          // default cooperative Allee half-saturation
    float food_circ_radius;  // Gaussian circulation/homeostasis radius (e.g. 9.0)
    float stoich_beta;
    float stoich_hyper;
    float homeo_power;       // default homeostasis exponent p
    float max_local_mass;

    // Multi-species configuration (n_species == 0 -> single species owning 0..C-1)
    int n_species;
    SpeciesSpec species[MAX_SPECIES];

    KernelSpec kernels[MAX_KERNELS];
} SimParams;

typedef struct {
    int id;
    int species_id;          // dominant species index
    float mass;
    float ch_mass[MAX_CHANNELS];
    float cx, cy;
    float vx, vy;
    float speed;
    float radius;
    float dipole;
    int area;
} CreatureStats;

typedef struct {
    int count;
    int species_count[MAX_SPECIES];
    int species_fast[MAX_SPECIES];
    float species_mass[MAX_SPECIES];
    float species_speed[MAX_SPECIES];
    float total_mass;
    float mean_speed;
    float max_speed;
    float mean_dipole;
    float mean_food;
    float mean_food_per[MAX_FOODS];
    CreatureStats items[MAX_CREATURES];
} FrameTelemetry;

typedef struct {
    SimParams p;
    FFTSetup fft_setup;

    // Fields (size N*N each)
    float *A[MAX_CHANNELS];
    float *A_next[MAX_CHANNELS];
    float *U[MAX_CHANNELS];
    float *M;
    float *F_food;           // alias to F_foods[0] for backward compatibility
    float *F_foods[MAX_FOODS];
    float *F_foods_next[MAX_FOODS];
    float *F_eff[MAX_FOODS]; // blurred food fields
    float *M_sp[MAX_SPECIES];     // per-species local mass
    float *M_sp_bar[MAX_SPECIES]; // per-species blurred mass (for homeostasis & predation)

    // Gradient / scratch buffers
    float *gx;
    float *gy;
    float *gmx;
    float *gmy;

    // Precomputed kernel FFTs
    float *K_re[MAX_KERNELS];
    float *K_im[MAX_KERNELS];
    float *Kc_re;
    float *Kc_im;

    // FFT scratch buffers
    float *A_re[MAX_CHANNELS];
    float *A_im[MAX_CHANNELS];
    float *tmp_re;
    float *tmp_im;

    // Tracker state
    int prev_count;
    float prev_cx[MAX_CREATURES];
    float prev_cy[MAX_CREATURES];
    int prev_sp[MAX_CREATURES];
    int step_count;

    // Conservative predation audit accumulators
    double audit_prey_lost;
    double audit_pred_gained;
} SimWorld;

SimWorld *sim_create(const SimParams *params);
void sim_destroy(SimWorld *w);
void sim_rebuild_kernels(SimWorld *w);
void sim_clear(SimWorld *w);
void sim_step(SimWorld *w);

// Seeding utilities
void sim_seed_orbium(SimWorld *w, float cx, float cy, float angle_rad, float scale);
void sim_seed_blob(SimWorld *w, int ch, float cx, float cy, float radius, float amp);
void sim_seed_dipole_creature(SimWorld *w, float cx, float cy, float radius, float angle_rad, float amp, unsigned int *rng);
void sim_seed_species_creature(SimWorld *w, int sp_idx, float cx, float cy, float radius, float angle_rad, float amp, unsigned int *rng);
void sim_seed_random_patches(SimWorld *w, int n_patches, float radius, float amp, unsigned int *rng);

// Telemetry & Visualization
void sim_analyze(SimWorld *w, float body_thresh, float min_mass, FrameTelemetry *out, bool update_prev);
void sim_write_ppm(const SimWorld *w, const char *path);

// Presets
SimParams preset_orbium(int N);

#endif
