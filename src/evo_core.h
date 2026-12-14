#ifndef EVO_CORE_H
#define EVO_CORE_H

#include "sim_core.h"

#define MAX_GENES 5

// Gene slots:
//   g = 0 : drive/morph gene theta_0 in [0, 1]
//   g = 1 : niche gene       theta_1 in [0, 1] -> diet trade-off d0 = (1-g1)^alpha, d1 = g1^alpha
//   g = 2 : neutral gene     theta_2 in [0, 1] -> ZERO effect on physics (concurrent neutral control!)
//   g = 3,4 : MHC kin-recognition surface tags (k0, k1) in [0, 1]^2 (only active when allo_rep > 0!)

typedef enum {
    MIX_AVERAGE = 0,    // linear mass-weighted average (blending inheritance)
    MIX_WTA = 1,        // deterministic winner-take-all (max incoming mass packet)
    MIX_STOCHASTIC = 2  // Plantec et al. (2023) unbiased mass-proportional stochastic sampling
} MixMode;

typedef struct {
    SimParams base;

    // Evolution flags & trait mappings
    bool evolve_drive;       // if true, gene 0 maps to flow_scale & move cost
    bool drive_scale_rep;    // if true, scale rep_scale proportionally with flow_scale (pure speed, constant body size!)
    float drive_flow_min;    // flow_scale at gene0 = 0 (e.g. 1.0)
    float drive_flow_max;    // flow_scale at gene0 = 1 (e.g. 26.0)
    float drive_cost;        // extra basal decay = drive_cost * gene0^2

    bool evolve_morph;       // if true, gene 0 maps to physical kernel weights h_k & steric body plan (theta_A, rep_scale, flow_scale)!
    float morph_h0[MAX_KERNELS]; // kernel weights at gene0 = 0
    float morph_h1[MAX_KERNELS]; // kernel weights at gene0 = 1
    float morph_theta0, morph_theta1;
    float morph_rep0, morph_rep1;
    float morph_flow0, morph_flow1;

    bool evolve_niche;       // if true, gene 1 maps to dual-food diet trade-off
    float niche_alpha;       // convexity exponent (e.g. 1.6 -> specialist advantage)

    // Heritable mutation parameters (applied identically to ALL genes including neutral!)
    float mut_prob;          // probability per step of a localized growth-gated mutation burst
    float mut_sigma;         // std dev of heritable trait perturbation
    float mut_radius;        // spatial radius of mutation patch (organism/bud scale, e.g. 8 px)
    MixMode mix_mode;        // genome mixing rule during reintegration (default MIX_STOCHASTIC)

    // Physical Allorecognition ("Immune Membrane"): local non-self steric repulsion on MHC tags G[3..4]
    float allo_rep;          // repulsion strength (0.0 = off / standard Flow-Lenia; e.g. 25..45 = crisp non-self bounce)
    float allo_mut_sigma;    // mutation std dev for MHC tags G[3..4] (if 0, defaults to mut_sigma)
} EvoParams;

typedef struct {
    float mean[MAX_GENES];
    float sd[MAX_GENES];
    float frac_low[MAX_GENES];   // fraction of mass with gene < 0.25
    float frac_mid[MAX_GENES];   // fraction of mass with 0.35 <= gene <= 0.65
    float frac_high[MAX_GENES];  // fraction of mass with gene > 0.75
    float total_mass;
    int creature_count;
    int fast_count;
    float mean_speed;
    float mean_food[MAX_FOODS];
} EvoStats;

typedef struct {
    EvoParams ep;
    SimWorld *w;
    float *G[MAX_GENES];        // genome field in [0, 1], size N*N
    float *G_next[MAX_GENES];   // mass-weighted accumulator during reintegration
    float *M_prev;              // total species mass before advection
    float *M_post;              // total species mass after advection
    unsigned int rng;
} EvoWorld;

EvoWorld *evo_create(const EvoParams *ep, unsigned int seed);
void evo_destroy(EvoWorld *ew);
void evo_seed_ancestor(EvoWorld *ew, int count, float init_g0, float init_g1, float init_g2);
void evo_step(EvoWorld *ew);
void evo_analyze(EvoWorld *ew, EvoStats *out, bool update_prev);
void evo_write_ppm(const EvoWorld *ew, int color_by_gene, const char *path);

#endif
