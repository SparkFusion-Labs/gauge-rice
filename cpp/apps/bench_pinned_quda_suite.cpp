// bench_pinned_quda_suite.cpp — Apples-to-Apples Reproducibility Benchmark Suite
// Linked strictly against unmodified upstream lattice/quda (commit c8e10c3cb) + libgauge_rice.so.
//
// Enforces strict operator, precision, and tolerance parity:
//   [Suite A] Exact FP64 Normal-Equation Force Solve: M_ee^dag M_ee x_e = b_e (tol = 1e-8)
//             - QUDA EO-CG (FP64, FP32, FP16 sloppy with exact FP64 outer)
//             - Gauge-RICE (FP16-all, FP8+FP16+FP4, FP4+INT8Q+FP4) inside exact FP64 QUDA defect correction
//   [Suite B] Matched FP32 Direct Dirac Solve: D x = b (tol = 1e-6)
//             - QUDA EO-BiCGStab (FP32)
//             - QUDA-MG (2-level 4^4, nvec=24, GCR+MG; skipped safely on L>=64 OOM)
//             - Gauge-RICE (FP8+FP16+FP4, FP4+INT8Q+FP4) direct solve
//   [Suite C] Exact FP64 Propagator Parity: D x = b (tol = 1e-10, DeGrand-Rossi basis)
//             - QUDA BiCGStab (FP64) vs. Gauge-RICE exact FP64 defect correction

#include <quda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "gauge_rice/preconditioner.hpp"

using namespace gauge_rice;

static double get_mem_available_gib() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    size_t kb = 0;
    while (f >> k) {
        if (k == "MemAvailable:") { f >> kb; return (double)kb / 1048576.0; }
        f.ignore(256, '\n');
    }
    return 0.0;
}

static double get_mem_total_gib() {
    std::ifstream f("/proc/meminfo");
    std::string k;
    size_t kb = 0;
    while (f >> k) {
        if (k == "MemTotal:") { f >> kb; return (double)kb / 1048576.0; }
        f.ignore(256, '\n');
    }
    return 119.68;
}

static bool load_raw_gauge(const std::string &path, std::vector<double> &buf, size_t expected_doubles) {
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", path.c_str()); return false; }
    buf.resize(expected_doubles);
    size_t nr = fread(buf.data(), sizeof(double), expected_doubles, f);
    fclose(f);
    if (nr != expected_doubles) {
        fprintf(stderr, "ERROR: %s had %zu doubles, expected %zu\n", path.c_str(), nr, expected_doubles);
        return false;
    }
    return true;
}

static bool load_tiled_32_gauge(const std::string &path32, int L, std::vector<double> &out_eo) {
    const int L0 = 32;
    const size_t V0 = (size_t)L0 * L0 * L0 * L0, V0h = V0 >> 1;
    std::vector<double> buf32;
    if (!load_raw_gauge(path32, buf32, 4 * V0 * 18)) return false;
    const size_t V = (size_t)L * L * L * L, Vh = V >> 1;
    out_eo.assign(4 * V * 18, 0.0);
    for (int t = 0; t < L; ++t) {
        int t0 = t & 31;
        for (int z = 0; z < L; ++z) {
            int z0 = z & 31;
            for (int y = 0; y < L; ++y) {
                int y0 = y & 31;
                for (int x = 0; x < L; ++x) {
                    int x0 = x & 31;
                    size_t lex  = (((size_t)t * L + z) * L + y) * L + x;
                    size_t lex0 = (((size_t)t0 * L0 + z0) * L0 + y0) * L0 + x0;
                    size_t eo  = ((x + y + z + t) & 1) * Vh + (lex >> 1);
                    size_t eo0 = ((x0 + y0 + z0 + t0) & 1) * V0h + (lex0 >> 1);
                    for (int mu = 0; mu < 4; ++mu) {
                        memcpy(&out_eo[((size_t)mu * V + eo) * 18], &buf32[((size_t)mu * V0 + eo0) * 18], 18 * sizeof(double));
                    }
                }
            }
        }
    }
    return true;
}

static void fill_random_spinor_f64(std::vector<double> &v, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    double n2 = 0.0;
    for (size_t i = 0; i < v.size(); ++i) { v[i] = dist(rng); n2 += v[i] * v[i]; }
    double inv = 1.0 / std::sqrt(n2);
    for (size_t i = 0; i < v.size(); ++i) v[i] *= inv;
}

static double vec_norm(const std::vector<double> &v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

static double vec_rel_diff(const std::vector<double> &a, const std::vector<double> &b) {
    double d2 = 0.0, b2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = a[i] - b[i];
        d2 += d * d;
        b2 += b[i] * b[i];
    }
    return std::sqrt(d2 / std::max(b2, 1e-30));
}

// Host full-spinor conversions between QUDA DeGrand-Rossi EO double (2, Vh, 4, 3, 2)
// and Gauge-RICE Chiral SoA float2 (12, V) using exact Clifford map S = gamma_1^QUDA * gamma_5:
//   v_GR   = S^dag v_QUDA = (-v_q[3], +v_q[2], -v_q[1], +v_q[0])
//   x_QUDA = S x_GR       = (+x_gr[3], -x_gr[2], +x_gr[1], -x_gr[0])
static void host_quda_full_eo_f64_to_gr_soa_f32(const std::vector<double> &eo_f64, std::vector<float2> &soa_f32, int L, double inv_scale) {
    const size_t V = (size_t)L * L * L * L;
    const size_t Vh = V >> 1;
    soa_f32.resize(12 * V);
    const int src_sp[4] = {3, 2, 1, 0};
    const double src_sgn[4] = {-1.0, 1.0, -1.0, 1.0};
    for (int t = 0; t < L; ++t) {
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < L; ++y) {
                for (int x = 0; x < L; ++x) {
                    size_t lex = (((size_t)t * L + z) * L + y) * L + x;
                    size_t parity = (x + y + z + t) & 1;
                    size_t eo_site = parity * Vh + (lex >> 1);
                    const double *src = eo_f64.data() + eo_site * 24;
                    for (int gsp = 0; gsp < 4; ++gsp) {
                        int qsp = src_sp[gsp];
                        double sg = src_sgn[gsp] * inv_scale;
                        for (int c = 0; c < 3; ++c) {
                            soa_f32[(size_t)(gsp * 3 + c) * V + lex] =
                                make_float2((float)(sg * src[(qsp * 3 + c) * 2]),
                                            (float)(sg * src[(qsp * 3 + c) * 2 + 1]));
                        }
                    }
                }
            }
        }
    }
}

static void host_gr_soa_f32_add_to_quda_full_eo_f64(const std::vector<float2> &soa_f32, std::vector<double> &eo_f64, int L, double scale) {
    const size_t V = (size_t)L * L * L * L;
    const size_t Vh = V >> 1;
    const int src_sp[4] = {3, 2, 1, 0};
    const double src_sgn[4] = {1.0, -1.0, 1.0, -1.0};
    for (int t = 0; t < L; ++t) {
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < L; ++y) {
                for (int x = 0; x < L; ++x) {
                    size_t lex = (((size_t)t * L + z) * L + y) * L + x;
                    size_t parity = (x + y + z + t) & 1;
                    size_t eo_site = parity * Vh + (lex >> 1);
                    double *dst = eo_f64.data() + eo_site * 24;
                    for (int qsp = 0; qsp < 4; ++qsp) {
                        int gsp = src_sp[qsp];
                        double sg = src_sgn[qsp] * scale;
                        for (int c = 0; c < 3; ++c) {
                            float2 v = soa_f32[(size_t)(gsp * 3 + c) * V + lex];
                            dst[(qsp * 3 + c) * 2]     += sg * (double)v.x;
                            dst[(qsp * 3 + c) * 2 + 1] += sg * (double)v.y;
                        }
                    }
                }
            }
        }
    }
}

struct RowOut {
    std::string suite;
    std::string op_prec;
    std::string method;
    double kappa = 0.0;
    double tol = 0.0;
    int iters = 0;
    int outer_cycles = 0;
    double setup_s = 0.0;
    double solve_s = 0.0;
    double wall_s = 0.0;
    double true_res = 1.0;
    double rel_diff_vs_quda = -1.0;
    double peak_ram_gib = 0.0;
    bool pass = false;
    std::string note;
};

int main(int argc, char **argv) {
    int L = 32;
    std::string conf_path;
    bool tile_from_32 = false;
    std::string weights_path;
    std::string out_json;
    std::string suites_str = "A,B";
    std::vector<double> kappas = {0.1560, 0.1595, 0.1601};
    double tol_A = 1e-8;
    double tol_B = 1e-6;
    double tol_C = 1e-10;
    bool run_fp64_cg = true;
    bool run_quda_mg = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return argv[++i]; };
        if (a == "--L") L = std::stoi(next());
        else if (a == "--conf") conf_path = next();
        else if (a == "--tile-from-32") tile_from_32 = true;
        else if (a == "--weights") weights_path = next();
        else if (a == "--out-json") out_json = next();
        else if (a == "--suites") suites_str = next();
        else if (a == "--no-fp64-cg") run_fp64_cg = false;
        else if (a == "--no-quda-mg") run_quda_mg = false;
        else if (a == "--kappas") {
            kappas.clear();
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) if (!tok.empty()) kappas.push_back(std::stod(tok));
        }
    }
    if (conf_path.empty() || weights_path.empty() || out_json.empty()) {
        fprintf(stderr, "Usage: %s --L <32|48|64> --conf <path.bin> --weights <f.grice> --out-json <out.json> [--kappas ...] [--suites A,B,C] [--tile-from-32] [--no-fp64-cg] [--no-quda-mg]\n", argv[0]);
        return 2;
    }

    const bool do_A = (suites_str.find('A') != std::string::npos);
    const bool do_B = (suites_str.find('B') != std::string::npos);
    const bool do_C = (suites_str.find('C') != std::string::npos);
    const double mem_total = get_mem_total_gib();
    const size_t V = (size_t)L * L * L * L;
    const size_t Vh = V >> 1;
    const size_t gauge_doubles = 4 * V * 18;
    const size_t spinor_doubles = V * 24;
    const size_t even_doubles = Vh * 24;

    int grid[4] = {1, 1, 1, 1};
    initCommsGridQuda(4, grid, nullptr, nullptr);
    initQuda(0);
    setVerbosityQuda(QUDA_SILENT, "", stdout);

    std::vector<double> gauge_buf;
    bool ok = tile_from_32 ? load_tiled_32_gauge(conf_path, L, gauge_buf)
                           : load_raw_gauge(conf_path, gauge_buf, gauge_doubles);
    if (!ok) { endQuda(); return 1; }

    void *gauge_ptrs[4];
    for (int d = 0; d < 4; ++d) gauge_ptrs[d] = gauge_buf.data() + (size_t)d * V * 18;

    QudaGaugeParam gp = newQudaGaugeParam();
    for (int d = 0; d < 4; ++d) gp.X[d] = L;
    gp.anisotropy = 1.0;
    gp.type = QUDA_WILSON_LINKS;
    gp.gauge_order = QUDA_QDP_GAUGE_ORDER;
    gp.t_boundary = QUDA_PERIODIC_T;
    gp.cpu_prec = QUDA_DOUBLE_PRECISION;
    gp.cuda_prec = QUDA_DOUBLE_PRECISION;
    gp.reconstruct = QUDA_RECONSTRUCT_NO;
    gp.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
    gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
    gp.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
    gp.reconstruct_precondition = QUDA_RECONSTRUCT_12;
    gp.cuda_prec_refinement_sloppy = QUDA_SINGLE_PRECISION;
    gp.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_12;
    gp.gauge_fix = QUDA_GAUGE_FIXED_NO;
    gp.ga_pad = 0;

    loadGaugeQuda(gauge_ptrs, &gp);
    double plaq_arr[3] = {0.0, 0.0, 0.0};
    plaqQuda(plaq_arr);
    const double avg_plaq = plaq_arr[0];

    printf("====================================================================================================\n");
    printf("  PINNED UPSTREAM QUDA (c8e10c3cb) BENCHMARK SUITE | L=%d^4 | source=%s | <P>=%.6f\n",
           L, tile_from_32 ? "tiled_32" : "untiled", avg_plaq);
    printf("  Config: %s\n", conf_path.c_str());
    printf("====================================================================================================\n");

    auto make_ip = [&](QudaInverterType inv_t, QudaSolveType solve_t, QudaSolutionType sol_t,
                       QudaPrecision outer_p, QudaPrecision sloppy_p, double kappa, double tol, int maxit) {
        QudaInvertParam ip = newQudaInvertParam();
        ip.dslash_type = QUDA_WILSON_DSLASH;
        ip.inv_type = inv_t;
        ip.solve_type = solve_t;
        ip.matpc_type = QUDA_MATPC_EVEN_EVEN;
        ip.solution_type = sol_t;
        ip.mass_normalization = QUDA_KAPPA_NORMALIZATION;
        ip.solver_normalization = QUDA_DEFAULT_NORMALIZATION;
        ip.dagger = QUDA_DAG_NO;
        ip.kappa = kappa;
        ip.mass = 0.5 / kappa - 4.0;
        ip.cpu_prec = QUDA_DOUBLE_PRECISION;
        ip.cuda_prec = outer_p;
        ip.cuda_prec_sloppy = sloppy_p;
        ip.cuda_prec_precondition = sloppy_p;
        ip.cuda_prec_refinement_sloppy = sloppy_p;
        ip.cuda_prec_eigensolver = QUDA_SINGLE_PRECISION;
        ip.preserve_source = QUDA_PRESERVE_SOURCE_YES;
        ip.gamma_basis = QUDA_DEGRAND_ROSSI_GAMMA_BASIS;
        ip.dirac_order = QUDA_DIRAC_ORDER;
        ip.input_location = QUDA_CPU_FIELD_LOCATION;
        ip.output_location = QUDA_CPU_FIELD_LOCATION;
        ip.tol = tol;
        ip.tol_restart = 5e3 * tol;
        ip.maxiter = maxit;
        ip.reliable_delta = 0.1;
        ip.compute_true_res = 1;
        ip.verbosity = QUDA_SILENT;
        ip.Ls = 1;
        return ip;
    };

    // Build lex FP32 GPU copy of U for Gauge-RICE
    float2 *d_U_lex = nullptr;
    {
        double2 *d_U_eo = nullptr;
        cudaMalloc(&d_U_eo, 4 * V * 9 * sizeof(double2));
        cudaMalloc(&d_U_lex, 4 * V * 9 * sizeof(float2));
        cudaMemcpy(d_U_eo, gauge_buf.data(), 4 * V * 9 * sizeof(double2), cudaMemcpyHostToDevice);
        qdp_eo_f64_to_lex_f32_gpu(d_U_eo, d_U_lex, L, false, 0);
        cudaDeviceSynchronize();
        cudaFree(d_U_eo);
    }

    std::vector<RowOut> rows;

    // Helper: run Gauge-RICE exact FP64 outer defect correction for M_ee^dag M_ee x_e = b_e using QUDA matDagMatQuda
    auto run_gr_exact_mdagm = [&](const std::string &label, int lp, int sp, int pp,
                                  double kappa, double tol, const std::vector<double> &b_full_eo) -> RowOut {
        PrecondConfig cfg;
        cfg.L = L; cfg.weights_path = weights_path;
        cfg.nu_post = 6; cfg.coarse_iters = 24; cfg.smoother_mode = 2; cfg.omega_sor = 1.0f;
        cfg.use_v3_quda_opt = true; cfg.link_prec = lp; cfg.spinor_prec = sp; cfg.P_prec = pp;
        cfg.low_mem_mode = (L >= 48);
        auto pre = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);

        double2 *d_even_f64 = nullptr;
        float2 *d_b_soa = nullptr, *d_dx_soa = nullptr;
        cudaMalloc(&d_even_f64, Vh * 12 * sizeof(double2));
        cudaMalloc(&d_b_soa, 12 * V * sizeof(float2));
        cudaMalloc(&d_dx_soa, 12 * V * sizeof(float2));

        // Warmup setup once so cuBLAS/kernels are hot
        pre->setup(d_U_lex, (float)kappa, false, 0);
        cudaDeviceSynchronize();

        auto t_setup0 = std::chrono::steady_clock::now();
        double setup_ms = pre->setup(d_U_lex, (float)kappa, false, 0);
        cudaDeviceSynchronize();
        double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_setup0).count();
        (void)setup_ms;

        // Exact FP64 QUDA matDagMatQuda setup (on even-odd spinor; odd half = 0)
        QudaInvertParam ip_op = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, QUDA_MATPCDAG_MATPC_SOLUTION,
                                        QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, kappa, tol, 1);

        std::vector<double> x_e(even_doubles, 0.0);
        std::vector<double> r_e(b_full_eo.begin(), b_full_eo.begin() + even_doubles);
        std::vector<double> tmp_e(even_doubles, 0.0);
        double bnorm = vec_norm(r_e);
        double rnorm = bnorm;
        double true_res = 1.0;

        int total_iters = 0, cycles = 0;
        double min_avail = get_mem_available_gib();
        auto t_sol0 = std::chrono::steady_clock::now();
        for (int ref = 0; ref < 6; ++ref) {
            for (size_t i = 0; i < even_doubles; ++i) tmp_e[i] = r_e[i] / rnorm;
            cudaMemcpy(d_even_f64, tmp_e.data(), Vh * 12 * sizeof(double2), cudaMemcpyHostToDevice);
            quda_even_f64_to_gr_soa_f32(d_even_f64, d_b_soa, L, 0);
            double rem = tol / std::max(true_res, 1e-30);
            double inner_tol = (ref == 0) ? std::clamp(std::sqrt(tol) * 0.20, 2e-5, 2e-4)
                                          : std::clamp(0.10 * rem, 5e-6, 3e-4);
            auto sr = pre->solve_normop(d_dx_soa, d_b_soa, (float)kappa, inner_tol, 160, true, 0);
            total_iters += sr.iters;
            cycles++;
            min_avail = std::min(min_avail, get_mem_available_gib());

            gr_soa_f32_to_quda_even_f64(d_dx_soa, d_even_f64, L, 0);
            cudaMemcpy(tmp_e.data(), d_even_f64, Vh * 12 * sizeof(double2), cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < even_doubles; ++i) x_e[i] += rnorm * tmp_e[i];

            // Exact FP64 QUDA M_ee^dag M_ee application!
            MatDagMatQuda(tmp_e.data(), x_e.data(), &ip_op);
            double r2 = 0.0;
            for (size_t i = 0; i < even_doubles; ++i) {
                r_e[i] = b_full_eo[i] - tmp_e[i];
                r2 += r_e[i] * r_e[i];
            }
            rnorm = std::sqrt(r2);
            true_res = rnorm / bnorm;
            if (true_res <= tol) break;
        }
        double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sol0).count();
        min_avail = std::min(min_avail, get_mem_available_gib());

        cudaFree(d_even_f64); cudaFree(d_b_soa); cudaFree(d_dx_soa);
        RowOut ro;
        ro.suite = "A_exact_fp64_mdagm";
        ro.op_prec = "M_ee^dag M_ee (FP64 outer)";
        ro.method = label;
        ro.kappa = kappa; ro.tol = tol;
        ro.iters = total_iters; ro.outer_cycles = cycles;
        ro.setup_s = setup_s; ro.solve_s = solve_s; ro.wall_s = setup_s + solve_s;
        ro.true_res = true_res; ro.pass = (true_res <= tol);
        ro.peak_ram_gib = mem_total - min_avail;
        printf("  [Suite A] %-24s k=%.4f | it=%4d (%dc) | setup=%5.2fs solve=%6.2fs wall=%6.2fs | res=%.2e (%s) | peak=%.1fGiB\n",
               label.c_str(), kappa, ro.iters, cycles, setup_s, solve_s, ro.wall_s, true_res, ro.pass ? "PASS" : "FAIL", ro.peak_ram_gib);
        fflush(stdout);
        return ro;
    };

    // Helper: run Gauge-RICE FP32 direct Dx = b (tol = 1e-6)
    auto run_gr_direct_f32 = [&](const std::string &label, int lp, int sp, int pp,
                                 double kappa, double tol, const std::vector<float2> &h_b_soa) -> RowOut {
        PrecondConfig cfg;
        cfg.L = L; cfg.weights_path = weights_path;
        cfg.nu_post = 6; cfg.coarse_iters = 24; cfg.smoother_mode = 2; cfg.omega_sor = 1.0f;
        cfg.use_v3_quda_opt = true; cfg.link_prec = lp; cfg.spinor_prec = sp; cfg.P_prec = pp;
        cfg.low_mem_mode = (L >= 48);
        auto pre = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);

        float2 *d_b = nullptr, *d_x = nullptr;
        cudaMalloc(&d_b, 12 * V * sizeof(float2));
        cudaMalloc(&d_x, 12 * V * sizeof(float2));
        cudaMemcpy(d_b, h_b_soa.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);

        pre->setup(d_U_lex, (float)kappa, false, 0);
        cudaDeviceSynchronize();
        auto ts0 = std::chrono::steady_clock::now();
        pre->setup(d_U_lex, (float)kappa, false, 0);
        cudaDeviceSynchronize();
        double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

        double min_avail = get_mem_available_gib();
        auto t0 = std::chrono::steady_clock::now();
        auto sr = pre->solve_direct(d_x, d_b, (float)kappa, false, tol, 250, 0);
        cudaDeviceSynchronize();
        double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        min_avail = std::min(min_avail, get_mem_available_gib());

        cudaFree(d_b); cudaFree(d_x);
        RowOut ro;
        ro.suite = "B_direct_fp32_D";
        ro.op_prec = "Direct D (FP32)";
        ro.method = label;
        ro.kappa = kappa; ro.tol = tol;
        ro.iters = sr.iters; ro.outer_cycles = 1;
        ro.setup_s = setup_s; ro.solve_s = solve_s; ro.wall_s = setup_s + solve_s;
        ro.true_res = sr.true_res; ro.pass = (sr.true_res <= tol);
        ro.peak_ram_gib = mem_total - min_avail;
        printf("  [Suite B] %-24s k=%.4f | it=%4d | setup=%5.2fs solve=%6.2fs wall=%6.2fs | res=%.2e (%s) | peak=%.1fGiB\n",
               label.c_str(), kappa, ro.iters, setup_s, solve_s, ro.wall_s, sr.true_res, ro.pass ? "PASS" : "FAIL", ro.peak_ram_gib);
        fflush(stdout);
        return ro;
    };

    // Prepare random RHS vectors
    std::vector<double> b_full(spinor_doubles), x_full(spinor_doubles);
    fill_random_spinor_f64(b_full, 424242);
    std::vector<double> b_even(even_doubles), x_even(even_doubles);
    for (size_t i = 0; i < even_doubles; ++i) b_even[i] = b_full[i];
    double bn_e = vec_norm(b_even);
    for (size_t i = 0; i < even_doubles; ++i) b_even[i] /= bn_e;

    std::vector<float2> b_soa_f32(12 * V);
    for (size_t i = 0; i < 12 * V; ++i) b_soa_f32[i] = make_float2((float)b_full[2*i], (float)b_full[2*i+1]);

    // Warmup QUDA EO-CG on kappas[0] (gauge is loaded in DOUBLE outer / SINGLE sloppy)
    {
        auto ipw = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, QUDA_MATPCDAG_MATPC_SOLUTION,
                           QUDA_DOUBLE_PRECISION, QUDA_SINGLE_PRECISION, kappas[0], 1e-4, 50);
        invertQuda(x_even.data(), b_even.data(), &ipw);
    }

    // ==================== SUITE A: Exact FP64 M_ee^dag M_ee (tol=1e-8) ====================
    if (do_A) {
        for (double kappa : kappas) {
            printf("\n--- Suite A: Exact FP64 M_ee^dag M_ee (L=%d^4, kappa=%.4f, tol=%.1e) ---\n", L, kappa, tol_A);
            // Reload gauge with exact sloppy precision per QUDA baseline
            std::vector<std::pair<std::string, QudaPrecision>> q_modes;
            if (run_fp64_cg) q_modes.push_back({"QUDA_EO_CG_FP64", QUDA_DOUBLE_PRECISION});
            q_modes.push_back({"QUDA_EO_CG_FP32", QUDA_SINGLE_PRECISION});
            q_modes.push_back({"QUDA_EO_CG_FP16", QUDA_HALF_PRECISION});

            for (auto &[mname, sprec] : q_modes) {
                gp.cuda_prec = QUDA_DOUBLE_PRECISION;
                gp.cuda_prec_sloppy = sprec;
                gp.cuda_prec_precondition = sprec;
                gp.cuda_prec_refinement_sloppy = sprec;
                gp.reconstruct_sloppy = (sprec == QUDA_DOUBLE_PRECISION) ? QUDA_RECONSTRUCT_NO : QUDA_RECONSTRUCT_12;
                freeGaugeQuda();
                loadGaugeQuda(gauge_ptrs, &gp);

                // Warmup this exact precision/reconstruct combo so QUDA autotuning never contaminates timing!
                {
                    auto ip_w = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, QUDA_MATPCDAG_MATPC_SOLUTION,
                                        QUDA_DOUBLE_PRECISION, sprec, kappa, 1e-2, 20);
                    std::fill(x_even.begin(), x_even.end(), 0.0);
                    invertQuda(x_even.data(), b_even.data(), &ip_w);
                }

                int maxit = (sprec == QUDA_HALF_PRECISION) ? 8000 : 12000;
                auto ip = make_ip(QUDA_CG_INVERTER, QUDA_NORMOP_PC_SOLVE, QUDA_MATPCDAG_MATPC_SOLUTION,
                                  QUDA_DOUBLE_PRECISION, sprec, kappa, tol_A, maxit);
                std::fill(x_even.begin(), x_even.end(), 0.0);
                double min_av = get_mem_available_gib();
                auto t0 = std::chrono::steady_clock::now();
                invertQuda(x_even.data(), b_even.data(), &ip);
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                min_av = std::min(min_av, get_mem_available_gib());

                RowOut ro;
                ro.suite = "A_exact_fp64_mdagm";
                ro.op_prec = "M_ee^dag M_ee (FP64 outer)";
                ro.method = mname; ro.kappa = kappa; ro.tol = tol_A;
                ro.iters = ip.iter; ro.solve_s = secs; ro.wall_s = secs;
                ro.true_res = ip.true_res[0]; ro.pass = (ip.true_res[0] <= tol_A);
                ro.peak_ram_gib = mem_total - min_av;
                printf("  [Suite A] %-24s k=%.4f | it=%4d | solve=%6.2fs wall=%6.2fs | res=%.2e (%s) | peak=%.1fGiB\n",
                       mname.c_str(), kappa, ro.iters, secs, secs, ro.true_res, ro.pass ? "PASS" : "FAIL", ro.peak_ram_gib);
                fflush(stdout);
                rows.push_back(ro);
            }

            // Reload clean FP64 gauge for Gauge-RICE exact outer matDagMatQuda
            gp.cuda_prec = QUDA_DOUBLE_PRECISION;
            gp.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
            gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
            freeGaugeQuda();
            loadGaugeQuda(gauge_ptrs, &gp);

            if (L == 32) {
                rows.push_back(run_gr_exact_mdagm("GR_FP16_ALL", 0, 0, 0, kappa, tol_A, b_even));
            }
            rows.push_back(run_gr_exact_mdagm("GR_FP8U_FP16S_FP4P", 1, 0, 2, kappa, tol_A, b_even));
            rows.push_back(run_gr_exact_mdagm("GR_FP4U_INT8Q_FP4P", 2, 1, 2, kappa, tol_A, b_even));
        }
    }

    // ==================== SUITE B: Matched FP32 Direct D x = b (tol=1e-6) ====================
    if (do_B) {
        gp.cuda_prec = QUDA_SINGLE_PRECISION;
        gp.reconstruct = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_sloppy = QUDA_SINGLE_PRECISION;
        gp.reconstruct_sloppy = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_precondition = QUDA_SINGLE_PRECISION;
        gp.reconstruct_precondition = QUDA_RECONSTRUCT_12;
        gp.cuda_prec_refinement_sloppy = QUDA_SINGLE_PRECISION;
        gp.reconstruct_refinement_sloppy = QUDA_RECONSTRUCT_12;
        freeGaugeQuda();
        loadGaugeQuda(gauge_ptrs, &gp);
        {
            auto ipb = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                               QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, kappas[0], 1e-4, 50);
            invertQuda(x_full.data(), b_full.data(), &ipb);
        }

        for (double kappa : kappas) {
            printf("\n--- Suite B: Matched FP32 Direct D x = b (L=%d^4, kappa=%.4f, tol=%.1e) ---\n", L, kappa, tol_B);
            // 1. QUDA EO-BiCGStab (FP32)
            {
                auto ip = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                                  QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, kappa, tol_B, 6000);
                std::fill(x_full.begin(), x_full.end(), 0.0);
                double min_av = get_mem_available_gib();
                auto t0 = std::chrono::steady_clock::now();
                invertQuda(x_full.data(), b_full.data(), &ip);
                double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                min_av = std::min(min_av, get_mem_available_gib());
                RowOut ro;
                ro.suite = "B_direct_fp32_D"; ro.op_prec = "Direct D (FP32)";
                ro.method = "QUDA_EO_BiCGStab_FP32"; ro.kappa = kappa; ro.tol = tol_B;
                ro.iters = ip.iter; ro.solve_s = secs; ro.wall_s = secs;
                ro.true_res = ip.true_res[0]; ro.pass = (ip.true_res[0] <= tol_B);
                ro.peak_ram_gib = mem_total - min_av;
                printf("  [Suite B] %-24s k=%.4f | it=%4d | solve=%6.2fs wall=%6.2fs | res=%.2e (%s) | peak=%.1fGiB\n",
                       ro.method.c_str(), kappa, ro.iters, secs, secs, ro.true_res, ro.pass ? "PASS" : "FAIL", ro.peak_ram_gib);
                fflush(stdout);
                rows.push_back(ro);
            }

            // 2. QUDA-MG (2-level 4^4, nvec=24, GCR+MG) — only when L <= 48 (64^4 OOMs 128 GB)
            if (run_quda_mg && L <= 48) {
                QudaInvertParam mg_ip = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_SOLVE, QUDA_MAT_SOLUTION,
                                                QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, kappa, tol_B, 500);
                mg_ip.gcrNkrylov = 10;
                QudaMultigridParam mgp = newQudaMultigridParam();
                mgp.invert_param = &mg_ip;
                mgp.n_level = 2;
                mgp.setup_type = QUDA_NULL_VECTOR_SETUP;
                mgp.pre_orthonormalize = QUDA_BOOLEAN_FALSE;
                mgp.post_orthonormalize = QUDA_BOOLEAN_TRUE;
                mgp.compute_null_vector = QUDA_COMPUTE_NULL_VECTOR_YES;
                mgp.generate_all_levels = QUDA_BOOLEAN_TRUE;
                mgp.run_verify = QUDA_BOOLEAN_FALSE;
                for (int d = 0; d < 4; ++d) mgp.geo_block_size[0][d] = 4;
                mgp.n_vec[0] = 24; mgp.spin_block_size[0] = 2;
                mgp.nu_pre[0] = 0; mgp.nu_post[0] = 4;
                mgp.smoother[0] = QUDA_MR_INVERTER; mgp.smoother_tol[0] = 0.25;
                mgp.smoother_solve_type[0] = QUDA_DIRECT_PC_SOLVE;
                mgp.setup_inv_type[0] = QUDA_BICGSTAB_INVERTER; mgp.setup_tol[0] = 5e-6;
                mgp.setup_maxiter[0] = 500; mgp.num_setup_iter[0] = 1; mgp.n_block_ortho[0] = 1;
                mgp.precision_null[0] = QUDA_SINGLE_PRECISION;
                mgp.coarse_solver[0] = QUDA_GCR_INVERTER; mgp.coarse_solver_tol[0] = 0.25;
                mgp.coarse_solver_maxiter[0] = 16; mgp.coarse_grid_solution_type[0] = QUDA_MATPC_SOLUTION;
                mgp.location[0] = QUDA_CUDA_FIELD_LOCATION; mgp.setup_location[0] = QUDA_CUDA_FIELD_LOCATION;
                mgp.smoother[1] = QUDA_GCR_INVERTER; mgp.smoother_tol[1] = 0.25;
                mgp.smoother_solve_type[1] = QUDA_DIRECT_PC_SOLVE;
                mgp.coarse_solver[1] = QUDA_GCR_INVERTER; mgp.coarse_solver_tol[1] = 0.25;
                mgp.coarse_solver_maxiter[1] = 16; mgp.coarse_grid_solution_type[1] = QUDA_MATPC_SOLUTION;
                mgp.location[1] = QUDA_CUDA_FIELD_LOCATION; mgp.setup_location[1] = QUDA_CUDA_FIELD_LOCATION;
                for (int lv = 0; lv < QUDA_MAX_MG_LEVEL; ++lv) {
                    mgp.cycle_type[lv] = QUDA_MG_CYCLE_RECURSIVE;
                    mgp.verbosity[lv] = QUDA_SILENT;
                    mgp.transfer_type[lv] = QUDA_TRANSFER_AGGREGATE;
                    mgp.n_vec_batch[lv] = 1; mgp.omega[lv] = 0.85;
                    mgp.setup_ca_basis[lv] = QUDA_POWER_BASIS; mgp.setup_ca_basis_size[lv] = 4;
                    mgp.coarse_solver_ca_basis[lv] = QUDA_POWER_BASIS; mgp.coarse_solver_ca_basis_size[lv] = 4;
                    mgp.smoother_halo_precision[lv] = QUDA_INVALID_PRECISION;
                }
                // Warmup QUDA-MG kernels once per run so autotuning never contaminates setup/solve timing
                static bool mg_warmed = false;
                if (!mg_warmed) {
                    void *mg_w = newMultigridQuda(&mgp);
                    auto ip_w = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                                        QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, kappa, 1e-2, 10);
                    ip_w.preconditioner = mg_w; ip_w.inv_type_precondition = QUDA_MG_INVERTER; ip_w.gcrNkrylov = 10;
                    std::fill(x_full.begin(), x_full.end(), 0.0);
                    invertQuda(x_full.data(), b_full.data(), &ip_w);
                    destroyMultigridQuda(mg_w);
                    mg_warmed = true;
                }
                double min_av = get_mem_available_gib();
                auto ts0 = std::chrono::steady_clock::now();
                void *mg = newMultigridQuda(&mgp);
                double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
                min_av = std::min(min_av, get_mem_available_gib());

                auto ip_mg = make_ip(QUDA_GCR_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                                     QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, kappa, tol_B, 500);
                ip_mg.preconditioner = mg; ip_mg.inv_type_precondition = QUDA_MG_INVERTER; ip_mg.gcrNkrylov = 10;
                std::fill(x_full.begin(), x_full.end(), 0.0);
                auto t0 = std::chrono::steady_clock::now();
                invertQuda(x_full.data(), b_full.data(), &ip_mg);
                double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                min_av = std::min(min_av, get_mem_available_gib());
                destroyMultigridQuda(mg);

                RowOut ro;
                ro.suite = "B_direct_fp32_D"; ro.op_prec = "Direct D (FP32)";
                ro.method = "QUDA_MG_2L_nvec24"; ro.kappa = kappa; ro.tol = tol_B;
                ro.iters = ip_mg.iter; ro.setup_s = setup_s; ro.solve_s = solve_s; ro.wall_s = setup_s + solve_s;
                ro.true_res = ip_mg.true_res[0]; ro.pass = (ip_mg.true_res[0] <= tol_B);
                ro.peak_ram_gib = mem_total - min_av;
                printf("  [Suite B] %-24s k=%.4f | it=%4d | setup=%5.2fs solve=%6.2fs wall=%6.2fs | res=%.2e (%s) | peak=%.1fGiB\n",
                       ro.method.c_str(), kappa, ro.iters, setup_s, solve_s, ro.wall_s, ro.true_res, ro.pass ? "PASS" : "FAIL", ro.peak_ram_gib);
                fflush(stdout);
                rows.push_back(ro);
            }

            // 3. Gauge-RICE FP32 Direct D
            rows.push_back(run_gr_direct_f32("GR_FP8U_FP16S_FP4P", 1, 0, 2, kappa, tol_B, b_soa_f32));
            rows.push_back(run_gr_direct_f32("GR_FP4U_INT8Q_FP4P", 2, 1, 2, kappa, tol_B, b_soa_f32));
        }
    }

    // ==================== SUITE C: Exact FP64 Propagator Parity (Dx = b, tol=1e-10) ====================
    if (do_C) {
        gp.cuda_prec = QUDA_DOUBLE_PRECISION;
        gp.reconstruct = QUDA_RECONSTRUCT_NO;
        gp.cuda_prec_sloppy = QUDA_DOUBLE_PRECISION;
        gp.reconstruct_sloppy = QUDA_RECONSTRUCT_NO;
        freeGaugeQuda();
        loadGaugeQuda(gauge_ptrs, &gp);

        // Warmup FP64 BiCGStab & MatQuda before timing Suite C
        {
            auto ip_w = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                                QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, kappas[0], 1e-2, 20);
            std::vector<double> xw(spinor_doubles, 0.0);
            invertQuda(xw.data(), b_full.data(), &ip_w);
        }

        double kappa = kappas[0];
        printf("\n--- Suite C: Exact FP64 Direct D Parity (L=%d^4, kappa=%.4f, tol=%.1e) ---\n", L, kappa, tol_C);
        auto ip_ref = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_PC_SOLVE, QUDA_MAT_SOLUTION,
                              QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, kappa, tol_C, 8000);
        std::vector<double> x_ref(spinor_doubles, 0.0);
        auto t0 = std::chrono::steady_clock::now();
        invertQuda(x_ref.data(), b_full.data(), &ip_ref);
        double q_secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        RowOut ro;
        ro.suite = "C_exact_fp64_parity"; ro.op_prec = "Direct D (FP64)";
        ro.method = "QUDA_BiCGStab_FP64"; ro.kappa = kappa; ro.tol = tol_C;
        ro.iters = ip_ref.iter; ro.solve_s = q_secs; ro.wall_s = q_secs;
        ro.true_res = ip_ref.true_res[0]; ro.rel_diff_vs_quda = 0.0; ro.pass = (ip_ref.true_res[0] <= tol_C);
        printf("  [Suite C] %-24s k=%.4f | it=%4d | solve=%6.2fs | res=%.2e (%s)\n",
               ro.method.c_str(), kappa, ro.iters, q_secs, ro.true_res, ro.pass ? "PASS" : "FAIL");
        fflush(stdout);
        rows.push_back(ro);

        // Now run Gauge-RICE FP8+FP16+FP4 inside exact FP64 MatQuda outer defect correction!
        {
            PrecondConfig cfg;
            cfg.L = L; cfg.weights_path = weights_path;
            cfg.nu_post = 6; cfg.coarse_iters = 24; cfg.smoother_mode = 2; cfg.omega_sor = 1.0f;
            cfg.use_v3_quda_opt = true; cfg.link_prec = 1; cfg.spinor_prec = 0; cfg.P_prec = 2;
            cfg.low_mem_mode = (L >= 48);
            auto pre = create_preconditioner(PrecondMode::GAUGE_RICE_NEURAL, cfg);

            float2 *d_b_soa = nullptr, *d_dx_soa = nullptr;
            cudaMalloc(&d_b_soa, 12 * V * sizeof(float2));
            cudaMalloc(&d_dx_soa, 12 * V * sizeof(float2));
            pre->setup(d_U_lex, (float)kappa, false, 0);
            cudaDeviceSynchronize();
            auto ts0 = std::chrono::steady_clock::now();
            pre->setup(d_U_lex, (float)kappa, false, 0);
            cudaDeviceSynchronize();
            double setup_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();

            QudaInvertParam ip_mat = make_ip(QUDA_BICGSTAB_INVERTER, QUDA_DIRECT_SOLVE, QUDA_MAT_SOLUTION,
                                             QUDA_DOUBLE_PRECISION, QUDA_DOUBLE_PRECISION, kappa, tol_C, 1);

            std::vector<double> x_gr(spinor_doubles, 0.0);
            std::vector<double> r_gr = b_full;
            std::vector<double> Dx_gr(spinor_doubles, 0.0);
            std::vector<float2> h_b_soa, h_dx_soa(12 * V);
            double bnorm = vec_norm(b_full);
            double rnorm = bnorm;
            double true_res = 1.0;
            int total_iters = 0, cycles = 0;

            auto t_sol0 = std::chrono::steady_clock::now();
            for (int ref = 0; ref < 6; ++ref) {
                host_quda_full_eo_f64_to_gr_soa_f32(r_gr, h_b_soa, L, 1.0 / rnorm);
                cudaMemcpy(d_b_soa, h_b_soa.data(), 12 * V * sizeof(float2), cudaMemcpyHostToDevice);
                double rem = tol_C / std::max(true_res, 1e-30);
                double inner_tol = (ref == 0) ? 1e-4 : std::clamp(0.1 * rem, 5e-6, 1e-4);
                auto sr = pre->solve_direct(d_dx_soa, d_b_soa, (float)kappa, false, inner_tol, 160, 0);
                total_iters += sr.iters;
                cycles++;
                cudaMemcpy(h_dx_soa.data(), d_dx_soa, 12 * V * sizeof(float2), cudaMemcpyDeviceToHost);
                host_gr_soa_f32_add_to_quda_full_eo_f64(h_dx_soa, x_gr, L, rnorm);

                MatQuda(Dx_gr.data(), x_gr.data(), &ip_mat);
                double r2 = 0.0;
                for (size_t i = 0; i < spinor_doubles; ++i) {
                    r_gr[i] = b_full[i] - Dx_gr[i];
                    r2 += r_gr[i] * r_gr[i];
                }
                rnorm = std::sqrt(r2);
                true_res = rnorm / bnorm;
                if (true_res <= tol_C) break;
            }
            double solve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sol0).count();
            double rel_diff = vec_rel_diff(x_gr, x_ref);
            cudaFree(d_b_soa); cudaFree(d_dx_soa);

            RowOut rg;
            rg.suite = "C_exact_fp64_parity"; rg.op_prec = "Direct D (FP64 outer)";
            rg.method = "GR_FP8U_FP16S_FP4P"; rg.kappa = kappa; rg.tol = tol_C;
            rg.iters = total_iters; rg.outer_cycles = cycles;
            rg.setup_s = setup_s; rg.solve_s = solve_s; rg.wall_s = setup_s + solve_s;
            rg.true_res = true_res; rg.rel_diff_vs_quda = rel_diff; rg.pass = (true_res <= tol_C && rel_diff < 1e-8);
            printf("  [Suite C] %-24s k=%.4f | it=%4d (%dc) | setup=%5.2fs solve=%6.2fs wall=%6.2fs | res=%.2e | rel_diff=%.2e (%s)\n",
                   rg.method.c_str(), kappa, rg.iters, cycles, setup_s, solve_s, rg.wall_s, true_res, rel_diff, rg.pass ? "PASS" : "FAIL");
            fflush(stdout);
            rows.push_back(rg);
        }
    }

    cudaFree(d_U_lex);
    freeGaugeQuda();
    endQuda();

    // Write structured JSON receipt
    std::ofstream jf(out_json);
    jf << std::setprecision(8);
    jf << "{\n";
    jf << "  \"quda_commit\": \"c8e10c3cba5c1313d98d0f43f74f272d3d2ad412\",\n";
    jf << "  \"L\": " << L << ",\n";
    jf << "  \"config_path\": \"" << conf_path << "\",\n";
    jf << "  \"config_source\": \"" << (tile_from_32 ? "tiled_32" : "untiled") << "\",\n";
    jf << "  \"avg_plaquette\": " << avg_plaq << ",\n";
    jf << "  \"weights\": \"" << weights_path << "\",\n";
    jf << "  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto &r = rows[i];
        jf << "    {\"suite\": \"" << r.suite << "\", \"op_prec\": \"" << r.op_prec
           << "\", \"method\": \"" << r.method << "\", \"kappa\": " << r.kappa
           << ", \"tol\": " << r.tol << ", \"iters\": " << r.iters
           << ", \"outer_cycles\": " << r.outer_cycles
           << ", \"setup_s\": " << r.setup_s << ", \"solve_s\": " << r.solve_s
           << ", \"wall_s\": " << r.wall_s << ", \"true_res\": " << r.true_res
           << ", \"rel_diff_vs_quda\": " << r.rel_diff_vs_quda
           << ", \"peak_ram_gib\": " << r.peak_ram_gib
           << ", \"pass\": " << (r.pass ? "true" : "false") << "}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
    jf.close();
    printf("\nSaved pinned-QUDA suite receipt -> %s\n", out_json.c_str());
    return 0;
}
