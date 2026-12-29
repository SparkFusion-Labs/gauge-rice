#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gauge_rice/grice_format.hpp"

namespace gauge_rice {

enum class PrecondMode {
    NONE = 0,
    CLASSICAL_APE6 = 1,
    GAUGE_RICE_NEURAL = 2,
};

PrecondMode parse_precond_mode(const std::string& s);
std::string to_string(PrecondMode m);

struct PrecondConfig {
    int   L = 32;                   // Lattice side length (must be multiple of 4)
    std::string weights_path = "";  // Required for GAUGE_RICE_NEURAL; swappable at runtime
    int   nu_post = 6;              // Post-smoothing sweeps (RB-SOR default = 6)
    int   coarse_iters = 24;        // Coarse 8^4 BiCGstab iterations per V-cycle
    int   smoother_mode = 2;        // 0 = MR, 1 = Cheb, 2 = Red-Black FP16 SOR
    float omega_sor = 1.0f;         // SOR relaxation factor
    int   outer_solver = 0;         // 0 = PBiCGstab (2 V-cycles/it), 1 = FGCR(m_restart) (1 V-cycle/it)
    int   fgcr_m = 10;              // FGCR restart length (<= 16)
    bool  use_v3_quda_opt = true;   // EXP17 QUDA-borrowed EO-coalesced + CUDA-Graph + Blackwell FP8/INT8/NVFP4 engine
    int   link_prec = 1;            // Precond gauge links: 0=FP16 (100MB), 1=FP8-E4M3 (50MB, default), 2=NVFP4-E2M1 (25MB)
    int   spinor_prec = 0;          // Precond RB-SOR spinors: 0=FP16 (50MB, default), 1=INT8-QUARTER (27MB L2), 2=FP8-E4M3 (25MB)
    int   P_prec = 2;               // Precond prolongator P: 0=FP16 (301MB), 1=FP8-E4M3 (150MB), 2=NVFP4-E2M1 (75MB, default!)
    int   reuse_k = 1;              // Refresh neural prolongator P every k setups (1 = always)
    bool  antiperiodic_t = false;   // Flip sign on U_3(t = L-1) for antiperiodic temporal BCs
    bool  low_mem_mode = false;     // Auto-enabled for L >= 64: transient setup/solve scratch (~45 GB RAM cut on 64^4!)
    int   classical_n_ape = 6;      // APE sweeps for CLASSICAL_APE6 mode
    float classical_ape_alpha = 0.55f;
};

struct ModelMetadata {
    std::string name;
    std::string notes;
    uint64_t    n_params = 0;
    uint64_t    payload_fnv1a64 = 0;
    int         M_modes = 2;
    int         Nc = 12;
    int         d_model = 0;
    int         depth = 0;
    int         heads = 0;
    int         d_ff = 0;
    int         d_fine = 0;
    int         n_ape = 6;
    float       ape_alpha = 0.55f;
    bool        anchor_ape12 = false;
    int         rope_mode = 0;      // 0=none, 1=axial, 2=plane2d, 3=phys_axial, 4=phys_plane2d
};

struct SolveResult {
    int    iters = 0;
    int    outer_refinements = 0;
    double true_res = 1.0;
    double setup_ms = 0.0;
    double solve_ms = 0.0;
    bool   converged = false;
};

// Abstract swappable preconditioner interface (pure C++/CUDA, zero Python!)
class IPreconditioner {
public:
    virtual ~IPreconditioner() = default;

    virtual PrecondMode mode() const = 0;
    virtual std::string name() const = 0;
    virtual ModelMetadata metadata() const = 0;
    virtual int lattice_L() const = 0;
    virtual int Nc() const = 0;

    // Hot-swap weights at runtime (supports arbitrary architecture dims encoded in .grice header)
    virtual void reload_weights(const std::string& weights_path) = 0;

    // Setup preconditioner on a GPU gauge field U_lex: (4, L, L, L, L, 3, 3) complex64 (float2).
    // Returns setup wall-clock milliseconds.
    // If reuse_basis == true and a basis P is already built, skips neural inference and only
    // updates the 8^4 Galerkin coarse operator D_c = P^dag D[U] P (~70 ms).
    virtual double setup(const void* U_lex_gpu, float kappa, bool reuse_basis = false, cudaStream_t stream = 0) = 0;

    // Low-memory variant: frees *U_lex_gpu_ptr immediately after packing into SoA (saves 4.5 GiB at 64^4 setup peak!).
    virtual double setup_and_consume(void*& U_lex_gpu_ptr, float kappa, bool reuse_basis = false, cudaStream_t stream = 0) {
        double ms = setup(U_lex_gpu_ptr, kappa, reuse_basis, stream);
        if (U_lex_gpu_ptr) { cudaFree(U_lex_gpu_ptr); U_lex_gpu_ptr = nullptr; }
        return ms;
    }

    // Generate ONLY the orthonormal block prolongator P_aos (Nb, 256, Nc, 6) without assembling
    // Gauge-RICE's internal coarse operator D_c (~70 ms faster when feeding an external MG like QUDA-MG!).
    virtual double generate_basis_only(const void* U_lex_gpu, float kappa, cudaStream_t stream = 0) {
        return setup(U_lex_gpu, kappa, false, stream);
    }

    // Single two-level V-cycle application: z_soa_out = Gamma[U] r_soa_in  (SoA: (12, V) float2)
    virtual void apply_vcycle(void* z_soa_out, const void* r_soa_in, float kappa, bool dag, cudaStream_t stream = 0) = 0;

    // Exact FP32 Wilson-Dirac operator application: out_soa = D[U] in_soa  (SoA: (12, V) float2)
    virtual void apply_D_f32(const void* in_soa, void* out_soa, float kappa, bool dag, cudaStream_t stream = 0) = 0;

    // Solve direct system D[U] x = b (or D^dag x = b if dag=true) on full SoA spinors (12, V) float2
    virtual SolveResult solve_direct(
        void* x_soa, const void* b_soa, float kappa, bool dag,
        double tol = 1e-6, int max_iter = 200, cudaStream_t stream = 0
    ) = 0;

    // Solve normal equation (D^dag D) x = b via 2-step gamma_5-Hermitian direct solves.
    // If even_odd_mask == true and b has zeros on odd sites, masks odd sites between steps
    // to solve the exact even-odd Schur complement (M_ee^dag M_ee) x_e = b_e!
    virtual SolveResult solve_normop(
        void* x_soa, const void* b_soa, float kappa,
        double tol = 1e-6, int max_iter = 200, bool even_odd_mask = false, cudaStream_t stream = 0
    ) = 0;

    // Expose device pointer to current block prolongator P_aos (Nb, 256, Nc, 6) float2 for parity audits
    virtual const void* get_P_aos_gpu() const = 0;

    // CUDA-event per-kernel V-cycle profiling hook (optional; no-op for NullPreconditioner)
    virtual void profile_vcycle(const void* r_soa_in, void* z_soa_out, float kappa, bool dag, int n_rep = 10) {
        (void)r_soa_in; (void)z_soa_out; (void)kappa; (void)dag; (void)n_rep;
    }

    // Release transient Krylov solve scratch pools (no-op when not in low_mem_mode).
    // Allows external HMC fermion-force & gauge-drift stages to avoid overlapping with ~18.6 GiB of idle solve buffers on 64^4.
    virtual void release_solve_scratch() {}
};

// Factory: creates NONE, CLASSICAL_APE6, or GAUGE_RICE_NEURAL preconditioner (never conditional on kappa!)
std::unique_ptr<IPreconditioner> create_preconditioner(PrecondMode mode, const PrecondConfig& cfg);

// Utility: load a raw QUDA QDP-EO FP64 gauge configuration file (.bin) onto GPU in lex FP32 layout (4, V, 9) float2
void load_quda_bin_to_lex_gpu(const std::string& path, int L, void* d_U_lex_out, bool antiperiodic_t = false);

// Utility: convert QDP-EO FP64 GPU/host gauge or apply antiperiodic t-boundary sign in-place on lex GPU gauge
void apply_antiperiodic_t_lex_gpu(void* d_U_lex, int L, cudaStream_t stream = 0);

// Utility: convert QDP-EO (4, 2, Vh, 3, 3) complex128 (or complex64) on GPU to lex (4, V, 3, 3) float2
void qdp_eo_f64_to_lex_f32_gpu(const void* d_U_eo_f64, void* d_U_lex_f32, int L, bool antiperiodic_t, cudaStream_t stream = 0);
void qdp_eo_f32_to_lex_f32_gpu(const void* d_U_eo_f32, void* d_U_lex_f32, int L, bool antiperiodic_t, cudaStream_t stream = 0);

// Utility: convert between QUDA even-parity complex128 spinor (Vh, 4, 3) and Gauge-RICE full SoA (12, V) float2
// (handles QUDA DeGrand-Rossi <-> Gauge-RICE chiral gamma basis automatically!)
void quda_even_f64_to_gr_soa_f32(const void* d_even_f64, void* d_soa_f32, int L, cudaStream_t stream = 0);
void gr_soa_f32_to_quda_even_f64(const void* d_soa_f32, void* d_even_f64, int L, cudaStream_t stream = 0);
void gr_soa_f32_add_to_quda_even_f64(const void* d_soa_f32, void* d_even_f64, double scale, int L, cudaStream_t stream = 0);

// Utility: expand Gauge-RICE orthonormal block prolongator P_aos (Nb, 256, Nc, 6) complex64
// into vector k_vec in [0, n_vec) of QUDA's full-lattice DeGrand-Rossi SPACE_SPIN_COLOR EO FP32 layout (2, Vh, 4, 3) float2
// using exact Clifford map S = gamma_1^QUDA * gamma_5 and smooth orthogonal 4D intra-block harmonics.
void expand_P_aos_to_quda_full_eo_f32(
    const void* d_P_aos, int L, int Nc, int n_vec, int k_vec,
    void* d_out_full_eo_f32, cudaStream_t stream = 0
);
void expand_P_aos_to_gr_soa_f32(
    const void* d_P_aos, int L, int Nc, int n_vec, int k_vec,
    void* d_out_gr_soa_f32, cudaStream_t stream = 0
);
void gr_soa_f32_to_quda_full_eo_f32(
    const void* d_gr_soa_f32, int L, void* d_out_full_eo_f32, cudaStream_t stream = 0
);

// Utility: formal local SU(3) gauge equivariance audit (returns eps_equiv across all 8V gauge params!)
double measure_local_su3_equivariance(IPreconditioner& precond, const void* d_U_lex, float kappa, uint64_t seed = 777);

} // namespace gauge_rice
