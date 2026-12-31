#ifndef MAGNETICFIELDANALYZER_H
#define MAGNETICFIELDANALYZER_H

// Define _USE_MATH_DEFINES before cmath for M_PI on Windows MSVC
#define _USE_MATH_DEFINES
#include <cmath>

// Define M_PI if not available (Windows MSVC compatibility)
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <Eigen/Sparse>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>
#include <functional>
#include <memory>
#include <string>
#include <map>
#include <unordered_map>
#include <vector>
#include <variant>
#include <tinyexpr.h>

#include "AsyncWriter.h"
#include "SolverDiagnostics.h"
#include "DiscreteStencil.h"

namespace openmagfdm { namespace detail { struct AmperianGrid; } }

// AMGCL headers for advanced iterative solvers
// The `builtin` backend supports OpenMP-parallel SpMV / vector operations
// inside CG and AMG smoothing. We switched from `backend::eigen` because the
// latter is single-threaded. The crs_tuple adapter lets us feed
// (rows, ptr, col, val) tuples derived from Eigen sparse matrices.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/ilu0.hpp>      // Phase BE candidate: incomplete LU(0)
#include <amgcl/relaxation/gauss_seidel.hpp> // Phase BE candidate: GS (~SSOR)
#include <amgcl/solver/cg.hpp>

#define SOLVER_TOLERANCE (1e-6)
#define SOLVER_MAX_ITERATIONS (5000)
namespace omfdm { struct TangentKrylovWorkspace; }
namespace omfdm { namespace fem { class FemEngine; } }
namespace omfdm { struct IronLossGrid; }

/**
 * @brief 2D Magnetic Field Analyzer using Finite Difference Method
 *
 * This class implements magnetic field analysis using vector potential method
 * in Cartesian coordinate system.
 */
class MagneticFieldAnalyzer {
public:
    friend class omfdm::fem::FemEngine;
    /**
     * @brief Constructor
     * @param config_path Path to YAML configuration file
     * @param image_path Path to material image file
     */
    MagneticFieldAnalyzer(const std::string& config_path, const std::string& image_path);

    /**
     * @brief Solve the FDM equation system
     */
    void solve();
    // Complete queued exports, including the static-analysis path, before
    // reporting success or recording end-to-end timings. Propagates I/O errors.
    void drainOutput() { if (async_writer_) async_writer_->drain(); }

    // ---- v1.6 domain-decomposition accessors (used by the dd_bench orchestrator) ----
    // Persistent patch instances re-solved per Schwarz sweep: read/write Az, update the
    // per-edge transmission profile, and query the polar geometry.
    void setAz(const Eigen::MatrixXd& a) { Az = a; }
    int getNr() const { return nr; }
    int getNtheta() const { return ntheta; }
    double getDr() const { return dr; }
    double getDtheta() const { return dtheta; }
    double getRStart() const { return r_start; }
    double getREnd() const { return r_end; }
    std::string getROrientation() const { return r_orientation; }
    // DD parallelism/conditioning instrumentation: accumulated AMGCL-CG iterations across all linear
    // solves since construction (proxy for spectral conditioning; read deltas around solve()).
    long getTotalLinearIters() const { return total_linear_iters_; }
    int  getNumLinearSolves()  const { return num_linear_solves_; }
    const std::vector<int>& getLastChunkOpenMPTeams() const { return last_chunk_openmp_teams_; }
    // Number of outer nonlinear iterations used by the most recent solve.
    // The transient logger uses this for a concise per-step summary when
    // nonlinear_solver.verbose is false.
    int  getLastNonlinearIterations() const { return last_nonlinear_iterations_; }
    // Fixed-point fallback steps taken by the most recent Newton-Krylov solve.
    int  getLastFixedPointSteps() const { return last_fixed_point_steps_; }
    double getLastNonlinearResidual() const { return last_nonlinear_residual_; }
    bool lastNonlinearConverged() const { return last_nonlinear_converged_; }
    bool lastNonlinearWarmStartSafe() const { return last_nonlinear_warm_start_safe_; }
    bool analysisConverged() const { return analysis_convergence_ok_; }
    long total_linear_iters_ = 0;
    int  num_linear_solves_  = 0;
    int  last_nonlinear_iterations_ = 0;
    int  last_fixed_point_steps_ = 0;
    double last_nonlinear_residual_ = 0.0;
    bool last_nonlinear_converged_ = true;
    bool last_nonlinear_warm_start_safe_ = false;
    bool analysis_convergence_ok_ = true;
    // Update a radial (inner/outer, len ntheta) or theta (theta_min/theta_max, len nr) transmission
    // profile in-place between Schwarz sweeps. edge in {inner,outer,theta_min,theta_max}.
    void setBoundaryProfile(const std::string& edge, const std::vector<double>& prof);
    // r-weighted material-pair flux linkage from the CURRENT Az (polar): <Az>_a - <Az>_b.
    double fluxLinkageMaterialPair(int rgb_key_a, int rgb_key_b) const;
    // When true, solveNonlinearNewtonKrylov starts the NK from the current member Az (warm) and
    // SKIPS the linear init guess -- for the DD Schwarz outer loop's per-patch re-solves.
    void setDDWarmStart(bool b) { dd_warm_start_ = b; }
    // Suppress the per-call "[Solver] AMGCL..." stdout lines (parallel DD runs
    // many concurrent sub-solves; interleaved prints garble the log).
    void setQuietSolver(bool b) { quiet_solver_ = b; }
    bool quiet_solver_ = false;
    // DD flattened-Schwarz control: cap (or restore) this analyzer's NK
    // iteration budget. Used by solveDomainDecomposition to run capped
    // sub-solves during sweeps and one uncapped polish sweep at the end.
    void setNKMaxIterations(int m) { nonlinear_config.max_iterations = m; }
    int  getNKMaxIterations() const { return nonlinear_config.max_iterations; }
    // v1.6 DD coarse space: update mu from the current member Az and assemble the polar operator A,b
    // (A*Az_solution = b). Used by the orchestrator to form the global residual r = b - A*Az_vec for
    // the 2-level coarse correction. Az_vec ordering matches buildMatrixPolar: idx = i_r*ntheta + j_th.
    void buildPolarOperator(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& b);

    /**
     * @brief Export all results to folder structure
     * @param base_folder Base folder name (e.g., "output")
     * @param step_number Step number for transient analysis (default: 0)
     */
    void exportResults(const std::string& base_folder, int step_number = 0);
    void exportActiveOnlyResults(const std::string& base_folder, int step_number = 0);

    /**
     * @brief Perform transient analysis with image sliding
     * @param output_dir Output directory for results
     */
    void performTransientAnalysis(const std::string& output_dir);
    // Chunked sweep parallelism (transient.parallel_chunks > 1): restrict this
    // instance to global steps [begin, end) as a chunk worker. Also forces the
    // instance's own parallel_chunks to 1 (no recursive chunking) and flags it
    // as a worker so per-sweep summary artifacts (flux CSV) are written by the
    // owning instance only.
    void setTransientChunkRange(int begin, int end, bool is_worker) {
        transient_step_begin_ = begin;
        transient_step_end_   = end;
        transient_chunk_worker_ = is_worker;
        transient_config.parallel_chunks = 1;
    }
    const std::map<std::string, std::vector<double>>& getFluxLinkageResults() const {
        return flux_linkage_results;
    }
    struct TransientSolverStatus {
        int step = 0;
        bool nonlinear = false;
        bool converged = true;
        bool state_reusable = true;
        int iterations = 0;
        double residual = 0.0;
    };
    const std::vector<TransientSolverStatus>& getTransientSolverStatuses() const {
        return transient_solver_status_results;
    }
    // Iron loss (IronLoss.h; block iron_loss and materials.<name>.iron_loss).
    // beginIronLoss reads the configuration (an error throws) and prepares the
    // record for the pixels of the current image, that of the first step: call
    // it before the first slide. It does nothing without the block. Every step
    // is recorded, in any order; the chunks of a sweep share one record.
    void beginIronLoss();
    std::shared_ptr<omfdm::IronLossGrid> ironLossGrid() const { return iron_loss_grid_; }
    void setIronLossGrid(std::shared_ptr<omfdm::IronLossGrid> grid) { iron_loss_grid_ = std::move(grid); }
    // The flux density of the FDM solution of this step.
    void recordIronLoss(int step);
    // The flux density at grid point (row j, column i) from another solver:
    // (Bx, By), polar (Br, Btheta); false when it has none. Called from threads.
    // material: that of the grid point, an index of ironLossMaterials().
    using IronLossField = std::function<bool(int j, int i, int material, double* b)>;
    void recordIronLoss(int step, const IronLossField& field);
    std::vector<std::string> ironLossMaterials() const;
    // The loss from the record, written to output_dir/IronLoss.
    void finishIronLoss(const std::string& output_dir);
    std::shared_ptr<omfdm::IronLossGrid> iron_loss_grid_;
    int transient_step_begin_ = 0;    // global step range [begin, end) run by this instance
    int transient_step_end_   = -1;   // -1 = full range (dispatcher may split into chunks)
    bool transient_chunk_worker_ = false;

    /**
     * @brief Export Az (vector potential) array to CSV file
     * @param output_path Output CSV file path
     */
    void exportAzToCSV(const std::string& output_path) const;

    /**
     * @brief Export permeability distribution to CSV file
     * @param output_path Output CSV file path
     */
    void exportMuToCSV(const std::string& output_path) const;

    /**
     * @brief Export magnetic field intensity |H| distribution to CSV file
     * @param output_path Output CSV file path
     * @note Only available after nonlinear solve (H_map is populated)
     */
    void exportHToCSV(const std::string& output_path) const;

    /**
     * @brief Export current density distribution to CSV file
     * @param output_path Output CSV file path
     */
    void exportJzToCSV(const std::string& output_path) const;

    /**
     * @brief Export boundary detection visualization
     * @param output_path Output image file path
     */
    void exportBoundaryImage(const std::string& output_path) const;

    /**
     * @brief Get the Az matrix (vector potential)
     * @return Eigen matrix containing vector potential values
     */
    const Eigen::MatrixXd& getAz() const { return Az; }

    /**
     * @brief Get the permeability distribution
     * @return Eigen matrix containing permeability values [H/m]
     */
    const Eigen::MatrixXd& getMu() const { return mu_map; }

    /**
     * @brief Calculate Maxwell stress and electromagnetic forces (Sobel-based)
     * @param step Step number for field caching (-1 for static analysis)
     * @deprecated Use calculateForces() instead (default method)
     */
    void calculateMaxwellStress(int step = -1);

    /**
     * @brief Calculate Maxwell stress using edge-based integration (more robust)
     * @param step Step number for field caching (-1 for static analysis)
     * @deprecated Use calculateForces() instead (default method)
     *
     * This method uses cell-edge-based integration which is more accurate
     * than Sobel-based normal estimation, especially for:
     * - Uniform permeability materials (should give zero force)
     * - Boundaries crossing periodic boundaries
     * - Rectangular/axis-aligned geometries
     */
    void calculateMaxwellStressEdgeBased(int step = -1);

    /**
     * @brief Calculate electromagnetic force using volume integral method
     * @param step Step number for field caching (-1 for static analysis)
     * @deprecated Use calculateForces() instead (default method)
     *
     * This method uses volume integral of force density:
     *   f = J×B + (M·∇)B
     * where M = (μr - 1)·H is the magnetization.
     *
     * Advantages over surface integral (Maxwell stress tensor):
     * - No boundary normal vector evaluation required
     * - More robust against jaggy boundaries
     * - Naturally handles permeability discontinuities
     * - Numerically more stable
     *
     * Results are stored in force_results_volume member.
     */
    void calculateForceVolumeIntegral(int step = -1);

    /**
     * @brief Calculate electromagnetic force using face-flux method (Maxwell stress divergence)
     * @param step Step number for field caching (-1 for static analysis)
     * @deprecated Use calculateForces() instead (default method)
     *
     * This method uses face-flux discretization of Maxwell stress tensor divergence:
     *   F = ∫_V ∇·T dV = Σ_faces (T·n) * A_face
     * where T = B⊗H - (1/2)(B·H)I is the Maxwell stress tensor.
     *
     * Advantages:
     * - Discrete divergence theorem is satisfied (conservation)
     * - Face-averaged fluxes reduce boundary noise from jaggy geometries
     * - Theoretically consistent with energy method
     * - Automatically zero for uniform field
     *
     * Results are stored in force_results_flux member.
     */
    void calculateForceMaxwellStressFaceFlux(int step = -1);

    /**
     * @brief Calculate electromagnetic force using Shell Volume Integration method
     * @param step Step number for field caching (-1 for static analysis)
     * @param shell_thickness Number of pixels for shell thickness (default: 3)
     * @deprecated Use calculateForces() instead (default method)
     *
     * This method uses weighted volume integration in the air shell surrounding
     * the material, avoiding direct boundary calculations:
     *   F = ∫_Ω_shell T · ∇G dS
     * where G is a smooth weight function (1 at material surface, 0 at shell outer edge).
     *
     * Key advantages:
     * - Avoids jaggy boundary normal vector evaluation
     * - All calculations in air (μ₀), avoiding material discontinuities
     * - Spatial averaging reduces numerical noise
     * - Uses image processing (morphology, distance transform) for robust shell generation
     *
     * Mathematically equivalent to surface integral via divergence theorem,
     * but numerically more stable.
     *
     * Results are stored in force_results_shell member.
     */
    void calculateForceShellIntegration(int step = -1, int shell_thickness = 3);

    /**
     * Single-state, body-local Amperian force (per unit axial depth).
     * Includes free current, prescribed permanent magnetization and induced
     * magnetization using the field operator's face reluctivity/gradient.
     * Each calc_force material owns its sources BEFORE differentiation.
     * Summed touching-material loads are additive; individual contact loads
     * are not certified mechanical interface tractions.
     * Magnetized bodies must not touch a nonperiodic domain boundary.
     * sigma_smooth is retained for source compatibility; only zero is supported.
     * No neighbouring time steps, smoothing or additional field solves are used.
     */
    void calculateForceDistributedAmperian(int step = -1, double sigma_smooth = 0.0);

    /**
     * Contact virtual work (default; ContactForce.h): every calc_force
     * material gets the virtual work of its own rigid motion, touching other
     * bodies, a side or a periodic seam or not; between touching bodies the
     * force across a vanishing air gap. Rows, other bodies and sides balance.
     */
    void calculateForceContactVirtualWork(int step = -1);

    /**
     * The Forces rows of the configured method, solver.fdm.force_method:
     * virtual_work (default) or amperian (calculateForceDistributedAmperian).
     */
    void calculateForces(int step = -1);

    /**
     * @brief Calculate total magnetic co-energy of the system
     *
     * For current-source systems (Jz specified): F = +∂W'/∂x|_I
     * Co-energy W' = ∫B dH (for nonlinear materials, Simpson integration)
     * For linear materials: W' = W = B²/(2μ)
     *
     * @param step Step number for field caching (-1 for static analysis)
     * @return Total magnetic co-energy [J/m] (per unit depth)
     */
    double calculateTotalMagneticEnergy(int step = -1);

    /**
     * @brief Export force results to CSV file
     * @param output_path Output CSV file path
     */
    void exportForcesToCSV(const std::string& output_path) const;

    /**
     * @brief Export boundary stress vectors to CSV file for visualization
     * @param output_path Output CSV file path
     */
    void exportBoundaryStressVectors(const std::string& output_path) const;

    // Structure to hold sampled field values at a physical point (public for method return type)
    struct PolarSample {
        double x_phys, y_phys;       // Cartesian physical coordinates
        double r_phys, theta_phys;   // Polar physical coordinates
        double Bx, By;               // Cartesian B components
        double Br, Btheta;           // Polar B components (for reference)
        double mu;                   // Permeability at this point
    };

    // Nonlinear permeability representation (public for Newton-Krylov access)
    enum class MuType {
        STATIC,   // Constant mu_r value (linear material)
        FORMULA,  // Mathematical expression with $H variable (|H| in A/m)
        TABLE     // Table [H_values, mu_r_values]; PCHIP interpolation of B(H)
    };

    struct MuValue {
        MuType type;
        double static_value;           // For STATIC type (mu_r)
        std::string formula;           // For FORMULA type (mu_r as function of $H)
        std::vector<double> H_table;   // For TABLE type: |H| values [A/m] (must be monotonically increasing)
        std::vector<double> mu_table;  // For TABLE type: mu_r values (recommended monotonically decreasing)

        // Extrapolation for differential permeability dμ_r/dH (outside table domain)
        bool has_dmu_extrapolation;     // True if user specified extrapolation
        double dmu_r_extrap_const;      // Constant extrapolation value (default: 1.0)
        std::string dmu_r_extrap_formula; // Formula for dμ_r/dH(H) extrapolation

        // Precomputed B(H) samples + PCHIP slopes for the TABLE branch of
        // evaluateMu. Pure functions of H_table/mu_table, so computed once at
        // load instead of being reallocated + recomputed per cell per call
        // (was ~40% of updateFieldAndMu wall on the 1.34M-DOF IEEJ-D case).
        std::vector<double> B_table_cache;      // B_i = μ₀·mu_table_i·H_table_i
        std::vector<double> pchip_slopes_cache; // PCHIP slopes of B(H)

        MuValue() : type(MuType::STATIC), static_value(1.0),
                    has_dmu_extrapolation(false), dmu_r_extrap_const(1.0),
                    dmu_r_extrap_formula("") {}
    };

    // B-H relationship tables (generated from mu_r(H))
    struct BHTable {
        std::vector<double> H_values;   // |H| [A/m]
        std::vector<double> B_values;   // |B| [T]
        std::vector<double> mu_values;  // μ [H/m] = μ_r * μ_0

        // Cumulative co-energy Wc_i = ∫₀^{H_i} B dH (trapezoid on the table),
        // so the energy-objective line search can evaluate W'(H) in O(log n)
        // per cell instead of the 100-point Simpson in integrateMagneticCoEnergy.
        std::vector<double> Wc_values;

        // Cached for fast interpolation
        bool is_valid;

        BHTable() : is_valid(false) {}
    };

    /**
     * @brief Evaluate effective permeability μ_eff = B/H at given |H| magnitude
     * @param mu_val Nonlinear permeability specification (μ_eff table from catalog)
     * @param H_magnitude Magnetic field intensity |H| [A/m]
     * @return Effective permeability μ_eff = B/H (dimensionless)
     */
    double evaluateMu(const MuValue& mu_val, double H_magnitude);
    // Fill MuValue::B_table_cache / pchip_slopes_cache once at material load
    // (evaluateMu's TABLE branch reads them per cell; see MuValue comment).
    static void precomputeMuTableCache(MuValue& mu_val);

    /**
     * @brief Evaluate derivative dμ_r/dH at given |H| magnitude
     * @param mu_val Nonlinear permeability specification
     * @param H_magnitude Magnetic field intensity |H| [A/m]
     * @return Derivative dμ_r/dH [m/A] (needed for Newton-Krylov Jacobian)
     */
    double evaluateMuDerivative(const MuValue& mu_val, double H_magnitude);

    /**
     * @brief Constant permeability of the fixed-point (polarization) fallback.
     *
     * Samples B(H) of a material and returns 1/nu_FP [H/m], where nu_FP is
     * the mid-range of the sampled differential and secant reluctivities
     * [lo, hi]. A STATIC material returns its own permeability.
     */
    double fixedPointPermeability(const MuValue& mu_val);

    // ---- Model access for the FEM engine (solver.engine: fem) ----------
    // FemEngine builds this analyzer from the same configuration and reads
    // the model from it (variables, materials, magnetization patterns,
    // transient slides), so both engines interpret a configuration alike.
    // Nothing here changes the FDM path.
    // The configuration after `$variable` expansion.
    const YAML::Node& modelConfig() const { return config; }
    // The image of the current step: RGB, rows top-down (as loaded), slid.
    const cv::Mat& modelImage() const { return image; }
    // Per-pixel +1/-1 of the antiperiodic slide wrap (CV_8S, image rows
    // top-down); empty before the first slide.
    const cv::Mat& modelSlideSign() const { return slide_sign_map; }
    // Material sources of step `step` (0-based): jz_map and Mx_map/My_map,
    // (ny, nx) with row j at y = j*dy, slide signs applied.
    void modelPrepareStep(int step) { setupMaterialPropertiesForStep(step); }
    void modelAdvanceSlide() { slideImageRegion(); }
    const Eigen::MatrixXd& modelJz() const { return jz_map; }
    // Permeability [H/m] per pixel as set up (anti-aliased pixels included).
    const Eigen::MatrixXd& modelMuMap() const { return mu_map; }
    // coordinate_system: polar lattice as set up: r_i = r_start + i*dr,
    // theta_j = theta_offset + j*dtheta (dtheta = theta_range/ntheta).
    bool modelPolar() const { return coordinate_system == "polar"; }
    void modelPolarGeometry(double& rStart, double& rEnd, double& drOut, double& dthetaOut,
                            double& thetaRange, double& thetaOffset, bool& rOnColumns) const {
        rStart = r_start; rEnd = r_end; drOut = dr; dthetaOut = dtheta;
        thetaRange = theta_range; thetaOffset = theta_offset;
        rOnColumns = r_orientation == "horizontal";
    }
    const Eigen::MatrixXd& modelMx() const { return Mx_map; }
    const Eigen::MatrixXd& modelMy() const { return My_map; }
    // Current density of a material at a step (before slide signs).
    double modelMaterialJz(const std::string& name, int step) {
        auto it = material_jz.find(name);
        return it == material_jz.end() ? 0.0 : evaluateJz(it->second, step, name);
    }
    // Permeability law of a material (nullptr: none parsed, mu_r = 1).
    const MuValue* modelMu(const std::string& name) const {
        auto it = material_mu.find(name);
        return it == material_mu.end() ? nullptr : &it->second;
    }
    // |H|(|B|) table the FDM interpolates linearly for a nonlinear material
    // (PCHIP B(H) of the mu_r law sampled densely); nullptr for linear ones.
    const BHTable* modelBHTable(const std::string& name) const {
        auto it = material_bh_tables.find(name);
        return it == material_bh_tables.end() || !it->second.is_valid ? nullptr : &it->second;
    }
    bool modelMagnetized(const std::string& name) const {
        auto it = material_magnetization.find(name);
        return it != material_magnetization.end() && it->second.enabled;
    }
    bool modelTransient() const { return transient_config.enabled; }
    bool modelSliding() const { return transient_config.enable_sliding; }
    int modelTotalSteps() const { return transient_config.total_steps; }
    int modelParallelChunks() const { return transient_config.parallel_chunks; }
    const std::vector<std::string>& modelExportFields() const { return transient_config.export_fields; }

    // A YAML number or an expression of numbers (pi, e, mu0 and the usual
    // operators/functions; $variables are expanded before). False when the
    // text is neither or the value is not finite.
    static bool evaluateNumberText(const std::string& text, double& value);

private:
    // "_GROUP:a+b" Forces rows: touching bodies with a calc_force member as
    // one body (see calculateForceDistributedAmperian; the FEM writes the same).
    void calculateForceGroupsAmperian(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b1,
                                      const Eigen::MatrixXd& b2, const openmagfdm::detail::AmperianGrid& g,
                                      const cv::Mat& flipped, bool transpose);
    omfdm::LinearSolveCounters linear_profile_;
    std::vector<int> last_chunk_openmp_teams_;
    using RowMatrix = Eigen::SparseMatrix<double, Eigen::RowMajor>;
    RowMatrix stencil_pattern_;
    std::string stencil_pattern_key_;
    std::string tangent_pattern_key_;
    double evaluateMuValueDerivative(const MuValue& material, double H);
    double inverseBHDerivative(const BHTable& table, double B) const;
    // Lifetime: one NK solve only. Material images/maps are immutable within
    // that solve; a slide starts a new workspace, even on the same grid.
    struct TangentMaterialWorkspace {
        std::string pattern_key;
        std::vector<const MuValue*> materials;
        std::vector<const BHTable*> tables;
        Eigen::VectorXd scaled_b1, scaled_b2;
    };
    void buildConsistentTangent(RowMatrix& J, const Eigen::VectorXd& state,
                                TangentMaterialWorkspace* workspace = nullptr);
    bool solveTangentSystem(const RowMatrix& J, const RowMatrix& secant,
                            const Eigen::VectorXd& rhs, double tolerance,
                            Eigen::VectorXd& direction,
                            omfdm::TangentKrylovWorkspace* workspace = nullptr);
    template<class Scalar, class MuAccessor>
    omfdm::StencilRow<Scalar> cartesianRow(int k, const MuAccessor& mu) const;
    template<class Scalar, class MuAccessor>
    omfdm::StencilRow<Scalar> polarRow(int k, const MuAccessor& mu) const;
    void buildRowSystem(RowMatrix& A, Eigen::VectorXd& rhs, bool polar);
    void evaluateDiscreteResidual(const Eigen::VectorXd& state,
                                  Eigen::VectorXd& residual, Eigen::VectorXd& rhs,
                                  bool polar) const;
    Eigen::VectorXd solveLinearSystem(const RowMatrix& A, const Eigen::VectorXd& rhs,
                                      const Eigen::VectorXd& initial_guess = Eigen::VectorXd(),
                                      double tolerance = -1.0);
    template<class Matrix>
    Eigen::VectorXd solveLinearSystemImpl(const Matrix& A, const Eigen::VectorXd& rhs,
                                          const Eigen::VectorXd& initial_guess, double tolerance);
    // Definitions of the old triplet operators exist only in the test binary.
    friend struct SolverNumericsTest;
    void buildMatrixReference(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);
    void buildMatrixPolarReference(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);
    // Dynamic current density representation
    enum class JzType {
        STATIC,   // Constant value
        FORMULA,  // Mathematical expression with $step variable
        ARRAY     // Array of values indexed by step
    };

    struct JzValue {
        JzType type;
        double static_value;           // For STATIC type
        std::string formula;           // For FORMULA type
        std::vector<double> array;     // For ARRAY type

        JzValue() : type(JzType::STATIC), static_value(0.0) {}
    };

    // Material pixel information (for formula variables $N, $A)
    struct MaterialPixelInfo {
        int pixel_count;        // Number of pixels (N)
        double area;            // Physical cross-sectional area [m²] (A = N * cell_area)

        MaterialPixelInfo() : pixel_count(0), area(0.0) {}
    };

    // Anti-aliasing material information (for gradient pixel interpolation)
    struct AntialiasableMaterial {
        std::string name;       // Material name
        cv::Vec3b rgb;          // Material RGB color
        double mu_r;            // Relative permeability (linear or last evaluated)
    };

    // Anderson acceleration configuration. It is an opt-in, safeguarded
    // experimental accelerator for Newton-Krylov and also configures the
    // legacy `solver_type: anderson` Picard-Anderson path.
    struct AndersonConfig {
        bool enabled;       // Enable Anderson acceleration (default: false)
        int depth;          // History depth (default: 5)
        double beta;        // Mixing parameter (Picard: 1.0, Newton-Krylov: 0.3)

        AndersonConfig() : enabled(false), depth(5), beta(1.0) {}
    };

    // Nonlinear solver configuration
    struct NonlinearSolverConfig {
        bool enabled;               // Enable nonlinear solver (default: true, used with has_nonlinear_materials)
        std::string solver_type;    // Solver type: "picard", "newton-krylov" (default: "newton-krylov")
        int max_iterations;         // Maximum nonlinear iterations (default: 50)
        double tolerance;           // Convergence tolerance (relative) (default: 5e-4)
        double relaxation;          // Relaxation factor (0.5 ~ 0.8) (default: 0.7) - for Picard
        AndersonConfig anderson;    // Safeguarded NK accelerator; legacy Picard-Anderson settings
        int gmres_restart;          // GMRES restart parameter (default: 30) - for Newton-Krylov
        double line_search_c;       // Line search Armijo parameter (default: 1e-4) - for Newton-Krylov
        double line_search_alpha_init;    // Initial step length (default: 1.0) - for Newton-Krylov
        double line_search_alpha_min;     // Minimum step length (default: 1e-3) - for Newton-Krylov
        double line_search_rho;           // Backtracking factor (default: 0.65) - for Newton-Krylov
        int line_search_max_trials;       // Maximum line search trials (default: 50) - for Newton-Krylov
        bool line_search_adaptive;        // Use adaptive initial step length (default: true) - for Newton-Krylov
        bool verbose;               // Print iteration details (default: false)
        bool export_convergence;    // Export convergence history (default: false)
        bool use_galerkin_coarsening;  // Phase 4: Use Galerkin A_c=R*A_f*P instead of geometric coarsening (default: true)
        bool use_matrix_free_jv;       // Phase 5: Use matrix-free Jv for Newton step (solves oscillation issue)

        // Phase 6: Preconditioned JFNK - use Galerkin coarse matrix as preconditioner for matrix-free GMRES
        bool use_phase6_precond_jfnk;     // Enable preconditioned JFNK (default: true)
        int precond_update_frequency;     // How often to update preconditioner: 1=every Newton iter (default: 1)
        bool precond_verbose;             // Print preconditioner statistics (default: false)

        // Fine finishing: full-grid Newton iterations after coarse convergence
        int fine_finishing_iterations;    // Number of full-grid Newton steps after coarse solve (default: 0 = disabled)
        double fine_finishing_tolerance;  // Convergence tolerance for fine finishing (default: -1 = use tolerance)

        // [Phase BJ-5] Strict convergence enforcement.
        // When using Phase 6 + Galerkin coarsening on saturated polar problems
        // (e.g. IEEJ-D IPMSM), the coarse plateau detector at residual ~2-4e-1
        // accepts a solution whose fine residual stays an order of magnitude
        // above TOL and whose iron region is under-saturated by ~50000x.
        // The flux magnitude on such a "converged" solve is ~1/10 of the true
        // (Standard-path) value — see README "適応粗大化が IEEJ-D class motor
        // で有効でない理由" / Phase BJ-5 note. When this flag is true, the
        // post-fine-finishing residual check throws std::runtime_error
        // instead of just warning, so production pipelines can catch the
        // wrong-answer case loudly. Default false to preserve v1.5.0 behaviour
        // — users who haven't seen the new diagnostic see only the warning.
        bool strict_convergence;

        // Phase BC: Eisenstat-Walker inexact-Newton forcing for the inner
        // AMGCL linear solve. When enabled, eta_k = gamma * (||R_k|| / ||R_{k-1}||)^alpha,
        // clipped to [eta_min, eta_max]. Lets CG stop early in iterations
        // where outer Newton residual is still large, avoiding pointless
        // 1e-6 inner accuracy. Disabled by default to preserve existing
        // behaviour for users who haven't opted in.
        bool eisenstat_walker_enabled;
        double eisenstat_walker_gamma;    // EW γ (default 0.9)
        double eisenstat_walker_alpha;    // EW α (default 2.0, Choice 2)
        double eisenstat_walker_eta_min;  // floor (default 1e-6, matches SOLVER_TOLERANCE)
        double eisenstat_walker_eta_max;  // initial / cap (default 0.1)
        // Line-search merit function. "residual" (default with secant) = classic Armijo on
        // ||A(μ(x))x − b||. "energy" = Armijo on the CONVEX energy functional
        // W(Az) (see computeEnergyObjective): since B(H) is monotone the
        // problem is convex minimization with ∇W = R, and ||R|| is NOT
        // monotone along descent paths of a non-quadratic convex function —
        // rejecting steps because ||R|| transiently rises is what pins α at
        // ~0.1 and produces the linear-rate crawl. Energy mode starts every
        // iteration at α=1 (no ratchet). Default with the tangent Jacobian.
        bool line_search_energy;

        // Newton matrix: "tangent" (default; consistent tangent: A plus
        // per-cell rank-one (nu_d - nu)(g g^T) corrections capturing the B-H
        // curve's differential reluctivity) or "secant" (the frozen-mu
        // operator A plus the r-weighted diagonal correction — the former
        // default). The tangent defaults to line_search_objective: energy — the Stage G gate
        // measured 25 true-tolerance iterations with alpha=1 accepted for the
        // exact-Jacobian x energy-merit pairing, vs 48 plateau-stalled
        // iterations for secant x residual).
        bool jacobian_tangent;

        // Residual-proportional cap: η ≤ max(eta_min, residual_cap·||R||_rel).
        // The classic ratio formula never tightens in a linear-rate crawl
        // (γ·ratio^α stays ≈0.78 → clamped to eta_max forever). This knob ties
        // the cap to the outer residual instead. Benchmarked NEUTRAL-NEGATIVE
        // on IEEJ-D (iterations unchanged 48→49, wall +64% from the tighter
        // inner CG, plateau floor unmoved — the floor is set by μ-interpolation
        // nonsmoothness, not inner accuracy), so it ships DISABLED (-1);
        // kept as an experimentation knob. ≤0 disables.
        double eisenstat_walker_residual_cap; // default -1 (off)

        NonlinearSolverConfig() :
            enabled(true), solver_type("newton-krylov"), max_iterations(50), tolerance(5e-4),
            relaxation(0.7), anderson(), gmres_restart(30), line_search_c(1e-4),
            line_search_alpha_init(1.0), line_search_alpha_min(1e-3), line_search_rho(0.65),
            line_search_max_trials(50), line_search_adaptive(true),
            verbose(false), export_convergence(false), use_galerkin_coarsening(false),
            use_matrix_free_jv(true),
            use_phase6_precond_jfnk(true), precond_update_frequency(1), precond_verbose(false),
            fine_finishing_iterations(0), fine_finishing_tolerance(-1.0),
            strict_convergence(false),
            eisenstat_walker_enabled(false),
            eisenstat_walker_gamma(0.9), eisenstat_walker_alpha(2.0),
            eisenstat_walker_eta_min(1e-6), eisenstat_walker_eta_max(0.1),
            line_search_energy(false),
            jacobian_tangent(false),
            eisenstat_walker_residual_cap(-1.0) {}
    };

    // Maxwell stress and force calculation
    struct ForceResult {
        std::string material_name;
        cv::Scalar rgb;
        double force_x;        // Force in X direction [N/m]
        double force_y;        // Force in Y direction [N/m]
        double force_radial;   // Radial force (outward) [N/m] - for polar coordinates
        double torque;         // Torque (backward compatibility, equals torque_origin)
        double torque_origin;  // Torque about origin [N] (per unit depth)
        double torque_center;  // Torque about image center [N] (per unit depth)
        int pixel_count;
        double magnetic_energy; // Magnetic potential energy [J/m] (per unit depth)
    };

    // Boundary stress vector for visualization
    struct BoundaryStressPoint {
        int i_pixel;          // Pixel coordinate i (analysis coords, flipped)
        int j_pixel;          // Pixel coordinate j (analysis coords, flipped)
        double x_phys;        // Physical x coordinate [m]
        double y_phys;        // Physical y coordinate [m]
        double fx;            // Force per unit length in x [N/m]
        double fy;            // Force per unit length in y [N/m]
        double ds;            // Boundary segment length [m]
        double nx;            // Normal vector x component (outward)
        double ny;            // Normal vector y component (outward)
        double Bx;            // Magnetic field x component [T]
        double By;            // Magnetic field y component [T]
        double B_magnitude;   // |B| [T]
        std::string material; // Material name
    };

    std::vector<ForceResult> force_results;           // Results from surface integral (Maxwell stress)
    std::vector<ForceResult> force_results_volume;    // Results from volume integral (f = J×B + (M·∇)B)
    std::vector<ForceResult> force_results_flux;      // Results from face-flux method (∇·T with T=B⊗H-(1/2)(B·H)I)
    std::vector<ForceResult> force_results_shell;     // Results from shell volume integration (T·∇G in air shell)
    std::vector<ForceResult> force_results_amperian;  // Forces rows (contact virtual work or Amperian, see force_method_used)
    std::string force_method_used;   // method of force_results_amperian (empty: none computed)
    std::vector<BoundaryStressPoint> boundary_stress_vectors;  // Stress vectors at boundaries
    cv::Mat boundary_image;  // Cached boundary detection visualization
    double system_total_energy;  // Total magnetic energy of the entire system [J/m]

    // Flux linkage calculation path. Two variants, distinguished by
    // `use_material`:
    //   - use_material == false (default): the existing point-to-point
    //     path. Φ = Az(end) - Az(start) with bilinear interpolation at
    //     the two physical coordinates.
    //   - use_material == true (Phase B.3, v1.5): pixel-region variant
    //     for thick coils. Phi = mean(Az over material A pixels) -
    //     mean(Az over material B pixels). Either side may be omitted for
    //     antiperiodic half-period models: a missing side contributes zero.
    //     Material names are resolved at parse time so each step only scans
    //     the image.
    struct FluxLinkagePath {
        std::string name;           // Path identifier (e.g., "phase_U")
        bool use_material = false;
        // Path variant
        double x_start = 0.0, y_start = 0.0;
        double x_end   = 0.0, y_end   = 0.0;
        // Material variant
        std::string material_a, material_b;
        int rgb_key_a = -1, rgb_key_b = -1;  // (R<<16)|(G<<8)|B, -1 = omitted
    };

    // Flux linkage calculation
    std::vector<FluxLinkagePath> flux_linkage_paths;  // Defined paths for flux linkage
    std::map<std::string, std::vector<double>> flux_linkage_results;  // Results per path per step
    std::vector<TransientSolverStatus> transient_solver_status_results;

    // Boundary detection optimization for transient analysis (incremental update)
    cv::Mat cached_boundaries;  // Cached boundary detection result (binary mask)
    bool boundary_cache_valid;  // Whether the cache is valid

    // Phase B.5: per-pixel sign factor for antiperiodic slide wrap.
    // Initialised to +1 on first slide; cells that cross the wrap seam
    // in an antiperiodic-mode slide have their sign flipped, and
    // setupMaterialPropertiesForStep multiplies jz_map (and the
    // magnetisation grids) by this sign so the source term reflects the
    // pole-pair polarity flip after the wrap. CV_8S, same dimensions as
    // `image` (cv::Mat, rows × cols, BGR Y-down).
    cv::Mat slide_sign_map;

    // Pixels (columns, image rows) by which the slides have moved the content
    // of each image pixel since the first step. Moves with the image, like
    // slide_sign_map; not reduced to the image, so that a wrap can be seen.
    // computeMagnetizationGrids reads it: a magnet carries its magnetisation
    // along; so does the iron loss, whose record belongs to the material.
    // CV_32SC2; empty before the first slide and without either.
    cv::Mat slide_shift_map;

    // Where the content of a grid point was in the first step, from the two maps.
    struct SlideOrigins {
        const cv::Mat &shift, &sign;
        int rows, cols;
        bool anti_rows = false, anti_cols = false; // the wrap along the rows' (columns') axis reverses
        bool moved = false, has_signs = false;     // the maps exist
        // Grid point (row j counted upwards, column i) -> (j0, i0); true when
        // the content came round through an anti-periodic side and is the
        // neighbouring, reversed copy.
        bool find(int j, int i, int& j0, int& i0) const {
            j0 = j;
            i0 = i;
            bool reversed = has_signs && sign.at<schar>(rows - 1 - j, i) < 0;
            if (moved) {
                // The number of whole axis lengths in k, rounded down.
                auto turns = [](int k, int n) { return k >= 0 ? k / n : -((n - 1 - k) / n); };
                const cv::Vec2i by = shift.at<cv::Vec2i>(rows - 1 - j, i);
                i0 -= by[0];
                j0 += by[1];  // image rows count downwards
                const int round_j = turns(j0, rows), round_i = turns(i0, cols);
                j0 -= round_j * rows;
                i0 -= round_i * cols;
                // Also with wrap_mode: periodic (the old slide_* keys),
                // which leaves slide_sign_map alone.
                if ((anti_rows && round_j % 2 != 0) != (anti_cols && round_i % 2 != 0)) reversed = true;
            }
            return reversed;
        }
    };
    SlideOrigins slideOrigins() const;

    // A material's keys over those of its preset (nested maps are merged).
    YAML::Node withMaterialPreset(const YAML::Node& material) const;

    // Last transient nonlinear state accepted by the warm-start quality gate.
    // A mildly tolerance-limited but stable best iterate remains useful; a
    // divergent state is exported only for diagnostics and cannot contaminate
    // later steps. The image snapshot belongs to the same accepted solve as mu.
    Eigen::MatrixXd last_accepted_mu_map;
    cv::Mat last_accepted_material_image;
    bool have_last_accepted_transient_state = false;
    // One-shot eligibility, set only immediately before a transient solve whose
    // preceding step strictly converged. Consumed at NK entry, including errors.
    bool transient_newton_seed_ready_ = false;
    bool transient_newton_predictor_ready_ = false;
    std::string nonlinearPredictionKey() const;

    // Phase B.6: per-rectangle-slide cumulative displacement state.
    // dx / dy can be tinyexpr formulas in $step, so we accumulate the
    // float velocity into a float position and take the integer shift
    // per step as the delta between consecutive rounded values. This
    // way fractional velocities ("0.5") still produce coherent pixel
    // motion (alternating 0 / 1 shifts) rather than being silently
    // rounded to zero each step.
    struct RectSlideState {
        double cum_x = 0.0;
        double cum_y = 0.0;
        int    prev_int_x = 0;
        int    prev_int_y = 0;
    };
    std::vector<RectSlideState> rect_slide_states;  // index aligned with transient_config.slides
    int slide_step_counter = 0;  // increments at every slideImageRegion() call

    // Boundary conditions structure
    struct BoundaryCondition {
        std::string type;     // "dirichlet", "neumann", "periodic", or "robin"
        double value;         // Boundary value for Dirichlet

        // Robin BC parameters: alpha*Az + beta*(dAz/dn) = gamma
        double alpha;         // Coefficient for Az (default: 1.0)
        double beta;          // Coefficient for dAz/dn (default: 0.0)
        double gamma;         // RHS value (default: 0.0)

        // v1.6 domain-decomposition (optimized Schwarz): optional per-cell
        // boundary profile that overrides the scalar along the boundary.
        // For a radial boundary (inner/outer) it is indexed by theta-index j
        // and has length ntheta; if empty the scalar value/gamma is used
        // (backward compatible). Loaded from a CSV path in YAML:
        //   dirichlet -> value_profile, robin -> gamma_profile.
        std::vector<double> profile;

        BoundaryCondition() : type("dirichlet"), value(0.0),
                              alpha(1.0), beta(0.0), gamma(0.0) {}
    };

    // v1.6 domain decomposition (optimized Schwarz, polar only). Opt-in
    // variable-resolution ACCURACY mode: keep the air gap / saturated zone
    // FINE, coarsen smooth radial bands on their own uniform grid, couple via
    // symmetric Robin transmission iterated to consistency. NOT a speed default
    // (uniform downsampling is faster); use when full-res gap accuracy matters.
    struct DDConfig {
        // Column range [c0,c1), radial & theta coarsen factors, and the number of
        // theta sectors the band is split into (1 = full-theta ring, the classic
        // banded mode). Sectoring is only allowed for FINE bands (cf=1): the
        // sector patches are then exact-resolution (write-back is a plain copy,
        // no mortar), which is the parallelization configuration — many small
        // cache-resident patches solved concurrently (additive Schwarz).
        struct Band { int c0, c1, cf_r, cf_theta, sectors; };
        bool   enabled   = false;
        std::vector<Band> bands;  // radial bands (cf_theta=1 => r-only coarsening, preserves slots/magnets)
        double robin_p   = 12.0;  // Robin transmission coefficient (alpha); interfaces should sit in iron
        int    overlap   = 4;     // band overlap in fine columns
        int    max_outer = 20;    // max Schwarz sweeps
        double tol       = 2e-3;  // convergence tol on the relative Schwarz residual ||G-Gprev||/||G||
        double relax     = 1.0;   // outer under-relaxation omega (1.0 = none; <1 damps a 2-cycle)
        // Additive Schwarz + OpenMP over patches: every patch reads the sweep-
        // start snapshot (independent solves, disjoint-core write-back) and the
        // patch loop runs `omp parallel for` with the inner AMGCL solves forced
        // single-threaded. Small patches are cache-resident, so this scales far
        // better than AMGCL's memory-bandwidth-bound intra-solve threading
        // (measured 7.7x vs 3.8x on 24 cores in the dd_bench study). Additive
        // transmission converges somewhat slower per sweep than multiplicative.
        bool   parallel  = false;
        // Robin coefficient for THETA interfaces of sectored patches. The theta
        // face coupling c=1/(r·μ·dθ) is ~40x the radial c=r/(μ·dr) on this class
        // of geometry, so the optimal theta alpha is ~robin_p/40 (dd_bench S3
        // tuning). <0 = auto (robin_p/40).
        double robin_p_theta = -1.0;
        // Material-safe theta cut positions (global theta pixel rows). Applied to
        // every sectored band; when empty, sectors are split uniformly. Cuts must
        // pass through IRON (tooth centers) — never through coils or magnets.
        std::vector<int> theta_cuts;
        // Two-level Galerkin coarse space (bilinear r x theta prolongation,
        // Ac = P^T A(mu(G)) P rebuilt each sweep, G += damp*P*Ac^-1*P^T(b-A*G)).
        // Bounds the outer sweep count for many-sector configs (1-level theta
        // Schwarz contracts at only ~0.9/sweep). Requires FINE patches under
        // the correction — coarsened patches cannot smooth the fine-scale
        // residual the correction injects (dd_bench: diverges). coarse = [CR,
        // CTH] cell aggregation factors; 0/absent = off.
        int    coarse_r    = 0;
        int    coarse_th   = 0;
        double coarse_damp = 1.0;
        // Analytic air-gap link (rotor|stator split): gap_link = [cR, cS] takes
        // the annulus BETWEEN radial columns cR and cS OUT of the FD mesh and
        // couples the two sides through the EXACT harmonic (Laplace) solution
        // of the source-free air annulus — the derivative term of each side's
        // Robin gamma comes from the analytic transfer map instead of a finite
        // difference across the gap. The annulus must be magnetically air
        // (mu_r=1, jz=0, no magnetization) at every theta. Bands must tile
        // [0, cR] and [cS, nr) and may be coarsened UNIFORMLY on each side —
        // the gap, which is what forbids coarsening in the plain banded mode,
        // is no longer part of any band. -1 = off.
        int    gap_r0 = -1;   // cR: rotor-side boundary column (its band core must end at cR+1)
        int    gap_r1 = -1;   // cS: stator-side boundary column (its band core must start at cS)
        // Cap on NK iterations per band per sweep ("flattened" Schwarz). Nesting a
        // full NK solve inside every Schwarz sweep multiplies the two iteration
        // counts (measured: the fine band re-paid 80-90 NK iterations EVERY sweep
        // because each sweep's interface wiggle kicks the residual back to O(1)
        // and NK crawls back down at its fixed ~0.9/iter rate -> 315 s vs 37 s
        // monolithic on IEEJ-D). Capping the inner solve pushes the nonlinear
        // relaxation into the sweeps themselves (nonlinear block Gauss-Seidel),
        // making the DD cost ~ aggregate-DOF-proportional. A final uncapped
        // polish sweep runs after the loop. <=0 = uncapped (legacy nested mode).
        int    max_inner = 3;
    };

    // Configuration and input
    YAML::Node config;
    std::string config_path;        // retained so DD can reload the raw base config for sub-domains
    std::string image_path_;        // retained so chunked-transient workers can be constructed
    cv::Mat image;
    DDConfig dd_config;             // parsed from the 'domain_decomposition' YAML block
    std::string coordinate_system;  // "cartesian" or "polar"

    // Mesh parameters (Cartesian)
    int nx, ny;        // Number of grid points
    double dx = 0.0, dy = 0.0;     // Mesh spacing (Cartesian)

    // Polar coordinate parameters
    int nr, ntheta;    // Number of grid points (radial, angular)
    double dr, dtheta; // Mesh spacing
    double r_start, r_end;  // Radial domain
    double theta_range;     // Angular range [rad] (default: 2*pi, sector: pi/2, etc.)
    double theta_offset = 0.0;  // v1.6 DD: absolute angle [rad] of local theta=0, so a theta-sector
                                // subdomain computes theta-dependent sources (magnetization atan2)
                                // at the correct GLOBAL angle. theta_phys = j_theta*dtheta + theta_offset.
    std::string r_orientation;  // "horizontal" or "vertical"
    std::vector<double> r_coords;  // Radial coordinates
    bool dd_warm_start_ = false;   // v1.6 DD: NK warm-starts from member Az, skips init guess

    // Boundary conditions
    BoundaryCondition bc_left, bc_right, bc_bottom, bc_top;  // Cartesian
    BoundaryCondition bc_inner, bc_outer;  // Polar (radial direction)
    BoundaryCondition bc_theta_min, bc_theta_max;  // Polar (angular direction)

    // Phase B.2: a single sliding region. Multi-slide support is exposed
    // through the `slides` vector on TransientConfig; for a single slide
    // the loader fills both the vector and the legacy scalar fields from
    // the same source so the polar transient code paths keep working
    // unchanged while the cartesian image-domain slide loops over every
    // entry in the vector.
    //
    // Phase B.5: each slide also picks a wrap_mode that controls what
    // happens to content (and source terms) that crosses the seam:
    //   - "periodic"     : circular shift (current behaviour). The
    //                      material identity wraps unchanged.
    //   - "antiperiodic" : circular shift, AND every pixel that crossed
    //                      the seam gets jz / magnetisation sign-flipped.
    //                      This matches the algebra of an anti-periodic
    //                      theta BC -- the next pole is the opposite
    //                      polarity.
    //   - "vacuum"       : NO wrap. Cells vacated on the inlet side
    //                      get filled with the configured vacuum_rgb
    //                      (default white = air). Matches a Dirichlet
    //                      BC on the wrap axis.
    //   - "auto"         : inspect the corresponding BC type/value and
    //                      pick periodic/antiperiodic/vacuum so the
    //                      slide stays self-consistent with the field
    //                      boundary. Default for new yamls.
    struct SlideRegion {
        std::string name = "slide";
        // Phase B.6: "band" (existing — slides a vertical/horizontal strip with a
        // fixed integer pixels_per_step) or "rectangle" (slides a 2-D rectangular
        // cut-out by per-step (dx, dy), supporting tinyexpr formulas).
        std::string kind = "band";
        // Band variant
        std::string direction = "vertical";  // "vertical" | "horizontal"
        int region_start = 0;
        int region_end = 0;
        int pixels_per_step = 0;
        // Physical-unit region bounds: a DECIMAL literal (0.05) in
        // slide_region_start/end means METRES; an INTEGER literal (212) keeps
        // the legacy pixel-index meaning. Metre bounds are resolved to pixel
        // indices once the mesh spacing is known (finalizeSlideRegionUnits):
        // polar r-axis via (r - r_start)/dr, cartesian via dx / dy.
        bool   region_in_metres = false;
        double region_start_m = 0.0;
        double region_end_m = 0.0;
        // [v1.6 Stage 0] Resolution-independent rotor rotation (polar only).
        // If use_angle, the per-step theta shift is computed as
        // round(angle_rad / dtheta) once the polar mesh is known
        // (finalizeSlideRotationForResolution), overwriting pixels_per_step, so
        // the SAME physical rotation is applied at any mesh resolution. This is
        // what makes downsampled / multi-fidelity transient runs comparable.
        bool use_angle = false;
        double angle_rad = 0.0;
        // Common
        std::string wrap_mode = "auto";
        std::vector<int> vacuum_rgb = {255, 255, 255};  // air, used by vacuum mode
        // Phase B.6 rectangle variant — image-coordinate (BGR Y-down) rect.
        // The rectangle's content is cut from this position, vacuum-filled in
        // place, and pasted at (rect + cumulative_displacement). The dx / dy
        // formulas are evaluated PER STEP with $step bound; users can write
        // either a constant ("5") or an expression ("$omega * cos(2*pi*$step/$N)").
        int rect_x_start = 0, rect_x_end = 0;
        int rect_y_start = 0, rect_y_end = 0;
        std::string dx_formula = "0";
        std::string dy_formula = "0";
    };

    // Transient analysis configuration
    struct TransientConfig {
        bool enabled;
        bool enable_sliding;          // Enable/disable image sliding
        int total_steps;

        // Phase B.2: explicit list of sliding regions. The cartesian slide
        // path iterates this vector, applying each region's shift
        // independently to its [region_start, region_end] interval.
        std::vector<SlideRegion> slides;

        // Legacy single-slide fields. Populated from `slides[0]` (if any)
        // during the loader pass and kept around because the polar
        // permutation / Δb / Gaussian-smoothing code paths assume one
        // sliding region. Polar multi-slide is left as a TODO for v1.6.
        std::string slide_direction;  // "vertical" or "horizontal"
        int slide_region_start;       // Pixel position (x for vertical, y for horizontal)
        int slide_region_end;         // Pixel position (x for vertical, y for horizontal)
        int slide_pixels_per_step;    // Pixels to shift per step

        // Output field selection (empty = export all, backward compat).
        // Valid names: "Az", "Mu", "H", "Jz", "InputImg", "BoundaryImg", "Forces", "EnergyDensity"
        std::vector<std::string> export_fields;

        // Chunked sweep parallelism: split the step range into K contiguous
        // chunks and run them CONCURRENTLY, each on its own analyzer instance
        // (independent state, disjoint global step numbers -> no output
        // collisions). Within a chunk the mu carry-over amortization is
        // preserved (measured ~37 iters/step vs ~54 cold); each chunk's first
        // step is cold, costing ~2-3% over a 124-step sweep. Aggregate
        // speedup is memory-bandwidth-bound (~1.9x measured on 3 concurrent
        // 1.34M-DOF solves). 1 = sequential (default, behavior unchanged).
        int parallel_chunks;

        TransientConfig() : enabled(false), enable_sliding(true), total_steps(0),
                           slide_direction("vertical"), slide_region_start(0),
                           slide_region_end(0), slide_pixels_per_step(0),
                           parallel_chunks(1) {}
    };

    TransientConfig transient_config;

    // Result export configuration ("how" results are written;
    // the "what" stays in TransientConfig::export_fields).
    //
    // Defaults (v1.4): TIFF + async. Both were verified bit-exact against
    // the legacy CSV path over the Phase 1..5 work. Set `format: both`
    // explicitly in yaml if a downstream tool still consumes CSV directly.
    struct ExportConfig {
        enum class Format { CSV, TIFF, BOTH };
        enum class Precision { F32, F64 };
        Format format = Format::TIFF;
        Precision precision = Precision::F64;
        bool async = true;
        int async_queue_depth = 4;
        int tiff_compression = 8;  // libtiff COMPRESSION_DEFLATE
        int tiff_predictor   = 3;  // floating-point predictor
    };

    ExportConfig export_config;

    // Background writer thread for transient-step output.
    // Created on demand in loadConfig() when ExportConfig::async is true.
    // Drained at performTransientAnalysis() exit so its destructor never
    // runs with pending jobs.
    std::unique_ptr<AsyncWriter> async_writer_;

    // Material properties
    Eigen::MatrixXd mu_map;   // Permeability distribution (updated during nonlinear iteration)
    Eigen::MatrixXd jz_map;   // Current density distribution
    std::map<std::string, JzValue> material_jz;  // Dynamic Jz values per material
    std::map<std::string, MuValue> material_mu;  // Nonlinear permeability values per material
    std::map<std::string, BHTable> material_bh_tables;  // B-H tables per nonlinear material
    std::map<std::string, MaterialPixelInfo> material_pixel_info;  // Pixel count and area per material
    std::vector<AntialiasableMaterial> antialias_materials;  // Materials with antialias enabled
    std::map<std::string, YAML::Node> material_presets;  // Material presets (reusable B-H curves/properties)

    // RGB→material lookup table for O(1) material matching in hot loops (OpenMP-safe)
    struct MaterialLookupEntry {
        std::string name;
    };
    std::unordered_map<int, MaterialLookupEntry> rgb_to_material;  // key: (R<<16)|(G<<8)|B

    // Adaptive mesh coarsening configuration
    struct CoarsenConfig {
        bool enabled;       // Enable coarsening for this material
        int ratio;          // Coarsening ratio (area reduction factor)
        int skip_x;         // Max skip ratio in x/r direction (auto-calculated, power of 2)
        int skip_y;         // Max skip ratio in y/theta direction (auto-calculated, power of 2)
        int max_skip_iso;   // min(skip_x, skip_y) for gradient coarsening levels

        CoarsenConfig() : enabled(false), ratio(1), skip_x(1), skip_y(1), max_skip_iso(1) {}
    };
    std::map<std::string, CoarsenConfig> material_coarsen;  // Coarsening config per material

    // Permanent magnet magnetization model
    struct MagnetizationConfig {
        bool enabled = false;
        double Hc = 0.0;          // Effective magnetization magnitude [A/m] (resolved from Br or Hc in YAML)
        std::string pattern;       // "parallel", "radial", "tangential", "halbach_continuous", "polar_anisotropy", "radial_array", "parallel_array", "custom"
        double angle_deg = 0.0;    // Magnetization angle [deg] (parallel, parallel_array)
        // Phase J: p is the number of POLES (not pole pairs). A 4-pole
        // machine uses p=4. Should be even for a closed NS alternation
        // (odd values are accepted but the M field doesn't close at
        // θ=2π and the user typically wants p even). The halbach
        // pattern turns by p/2 rounds against the radius; the array /
        // polar_anisotropy patterns use p sectors / p OJ centres directly.
        int p = 4;
        double cx = 0.0, cy = 0.0; // Rotation center [m]
        double R_pc = 0.0;         // Pitch circle radius [m] (polar_anisotropy)
        // Phase E.4: per-pattern direction sign. +1 = outward / first
        // pole positive (default, backward compat); -1 = inward / first
        // pole negative. Applies to radial / tangential (uniform flip)
        // and halbach_continuous / radial_array / parallel_array (sets
        // pole 0's sign before alternation).
        double direction_sign = 1.0;
        // Phase D.7: orientation offset for halbach_continuous and
        // polar_anisotropy. Rotates the first pole's orientation centre
        // (OJ in Kano 2025) by this angle around the rotor centre,
        // letting the user align the pole structure with an arbitrary
        // rotor initial angle. Defaults to 0.0 for backward compat.
        // NOTE: distinct from the *transient* theta_offset in
        // applyMaterials() which tracks cumulative sliding rotation
        // between steps.
        double orientation_offset_deg = 0.0;
        std::string Mx_expr, My_expr;  // tinyexpr expressions for Mx, My (parallel/halbach/custom)
    };
    std::map<std::string, MagnetizationConfig> material_magnetization;
    Eigen::MatrixXd Mx_map;      // (ny, nx) or (ntheta, nr) — magnetization x-component
    Eigen::MatrixXd My_map;      // same shape — magnetization y-component
    Eigen::MatrixXd Jz_mag_map;  // equivalent magnetization current (curl of M)

    // Adaptive mesh coarsening data
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> active_cells;  // True if cell is active (not coarsened)
    Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic> cell_skip_level;  // Per-cell skip level (1,2,4,8...)
    Eigen::MatrixXd local_dx, local_dy;  // Local mesh spacing at each active cell
    std::vector<std::pair<int, int>> coarse_to_fine;  // coarse_idx -> (i, j) in full grid
    std::map<std::pair<int, int>, int> fine_to_coarse;  // (i, j) -> coarse_idx
    int n_active_cells;  // Number of active cells in coarsened mesh
    bool coarsening_enabled;  // Global flag: true if any material has coarsening enabled
    std::vector<bool> active_row_flags;  // True if row has interior active cells (for interpolation)
    int max_coarsen_skip = 1;  // Maximum skip across all coarsened materials (for locality check)
    int coarsen_boundary_shell = 1;      // Edge dilation radius [pixels] for boundary protection (YAML: coarsening.boundary_shell)
    int coarsen_smooth_iterations = 0;   // Post-interpolation Laplacian smoothing iterations (YAML: coarsening.smooth_iterations)
    bool coarsen_auto_bump_skip = false; // [Phase BJ-4] When true, calculateOptimalSkipRatios bumps min(skip_x, skip_y) to 2 if the rounding would have produced 1, preventing silent no-op coarsening at the cost of overshooting the requested ratio. Opt-in only because the Phase 6 + Galerkin path that the bumped mask routes through has a known accuracy regression on saturated nonlinear polar problems (see README "適応粗大化が IEEJ-D class motor で有効でない理由"). YAML: coarsening.auto_bump_skip

    // [v1.6 Stage 2] Field-adaptive material-conforming coarsening (polar).
    // When enabled, the coarse mask is built AFTER an initial full solve from the
    // |B| field: a block is coarsened only if it is material-homogeneous, the
    // material is coarsen-eligible, and the |B| variation within it is below
    // adaptive_field_tol [T] -- so saturated / high-gradient iron + air gap +
    // boundaries stay fine (correct mu) while smooth bulk iron is coarsened.
    bool adaptive_mesh_enabled = false;     // YAML: adaptive_mesh.enabled
    double adaptive_field_tol = 0.1;        // YAML: adaptive_mesh.field_tol  [Tesla]
    int adaptive_coarsen_skip = 2;          // YAML: adaptive_mesh.skip  (block size S)
    void generateAdaptiveCoarseningMask();  // builds active_cells/cell_skip_level from |B| + material
    // [v1.6 Stage 1e / A1] Compute B, H, mu at the ACTIVE cells from the COARSE curl
    // of the coarse Az (findNextActive spacing), writing Br/Btheta/H_map/mu_map there.
    // Replaces the per-iter interpolate-to-full + full-grid field/mu in the coarse NK:
    // makes mu consistent with the coarse operator (correct flux) and is O(n_active)
    // (per-iteration speedup). Polar only; member Az must hold the coarse values at
    // active cells.
    void updateCoarseFieldAndMu();

    // Phase 4: Full-grid residual evaluation cache (for coarsened Newton-Krylov convergence)
    Eigen::SparseMatrix<double> A_full_cached;   // Cached full-grid matrix
    Eigen::VectorXd rhs_full_cached;              // Cached full-grid RHS
    bool full_matrix_cache_valid = false;         // Cache validity flag

    // Phase 4: Multigrid-style operators for Galerkin projection (A_c = R * A_f * P)
    Eigen::SparseMatrix<double> P_prolongation;   // n_full x n_active (coarse -> fine)
    Eigen::SparseMatrix<double> R_restriction;    // n_active x n_full (fine -> coarse, = P^T)
    bool multigrid_operators_built = false;       // Operators built flag

    // CSR (row-major) copies for OpenMP-parallel SpMV (see parallelSpMV)
    // Eigen's default CSC format does not support row-parallel matvec.
    // These are kept in sync with their CSC counterparts and used in the
    // hot path (defect correction residual + line search, ~5 SpMV/Newton iter).
    Eigen::SparseMatrix<double, Eigen::RowMajor> A_full_cached_csr;
    Eigen::SparseMatrix<double, Eigen::RowMajor> P_prolongation_csr;
    Eigen::SparseMatrix<double, Eigen::RowMajor> R_restriction_csr;

    // Phase 7: Hermite interpolation gradients at active cells
    Eigen::MatrixXd dAz_dx_active;  // ∂Az/∂x at active cells (full grid size, zeros at inactive)
    Eigen::MatrixXd dAz_dy_active;  // ∂Az/∂y at active cells

    // Phase 6: Preconditioner cache for Preconditioned JFNK
    Eigen::SparseLU<Eigen::SparseMatrix<double>> precond_solver;  // LU factorization of A_c
    Eigen::SparseMatrix<double> A_coarse_precond;  // Cached coarse matrix for preconditioner
    int precond_newton_iter = -1;                   // Newton iteration at which preconditioner was built
    bool precond_factorization_valid = false;       // Whether preconditioner is ready to use

    // User-defined variables (from YAML "variables" section)
    std::map<std::string, double> user_variables;  // Variable name -> evaluated value

    // Nonlinear solver
    NonlinearSolverConfig nonlinear_config;
    bool has_nonlinear_materials;  // Flag to enable nonlinear solver
    Eigen::MatrixXd H_map;  // Magnetic field intensity |H| [A/m] (for nonlinear iteration)

    // Solution
    Eigen::MatrixXd Az;       // Vector potential (z-component)

    // Transient analysis optimization: reuse matrix pattern (direct solver)
    Eigen::SparseLU<Eigen::SparseMatrix<double>> transient_solver;
    bool transient_solver_initialized;
    int transient_matrix_nnz;  // Track non-zero count for pattern verification

    // Transient analysis optimization: warm start (iterative solver)
    Eigen::VectorXd previous_solution;  // x_{k-1}: previous step solution
    Eigen::VectorXd previous_previous_solution;  // x_{k-2}: for AR(1) linear extrapolation
    Eigen::VectorXd previous_rhs;       // Previous RHS for Δb correction
    Eigen::SparseMatrix<double> previous_matrix;  // Previous matrix for ΔA diagnostic
    bool use_iterative_solver;  // Use iterative solver with warm start (faster for step > 0)

    // Persistent linear solver for nonlinear iteration pattern reuse (SparseLU path)
    Eigen::SparseLU<Eigen::SparseMatrix<double>> nl_solver_;
    bool nl_solver_pattern_valid_ = false;
    int nl_solver_last_n_ = 0;

    // Adaptive linear solver selection threshold.
    // The original design called for direct (SparseLU) below ~10k DOFs and
    // iterative (AMGCL) above; this restores that policy after the threshold
    // drifted to 30k during the AMGCL migration. SparseLU's O(n^1.5) factor
    // time wins for very small problems where AMG hierarchy build overhead
    // dominates, while AMGCL with OpenMP-parallel builtin backend wins for
    // anything bigger -- including the 250k-DOF Jacobians that show up
    // inside Newton-Krylov outer iterations.
    static constexpr int AMGCL_THRESHOLD = 10000;

    // Export field selection check (used by exportResults). Empty list = export all (backward compat).
    bool shouldExportField(const std::string& field_name) const;

    // Optimized matrix-to-CSV writer: builds the full payload in memory with snprintf
    // and writes it in a single call. ~3-5x faster than per-element operator<< on Windows
    // (where each tiny stdio call incurs significant overhead).
    static void writeMatrixCSV(const Eigen::MatrixXd& m, const std::string& output_path);

    // TIFF writer (IEEE 754 float/double native). Precision is selected by
    // opts.precision (F32 -> CV_32FC1, F64 -> CV_64FC1). NaN/Inf bit patterns
    // pass through unchanged. Compression is libtiff's COMPRESSION_* code.
    static void writeMatrixTIFF(const Eigen::MatrixXd& m, const std::string& output_path,
                                const ExportConfig& opts);

    // Dispatch writer: takes a base path WITHOUT extension and routes to CSV/TIFF
    // writers based on ExportConfig.format.
    void writeMatrix(const Eigen::MatrixXd& m, const std::string& base_path,
                     const ExportConfig& opts) const;

    // Unified linear solver: AMGCL for large problems, SparseLU (with pattern reuse) for small.
    // Phase BC: tolerance > 0 overrides SOLVER_TOLERANCE for this call only. Used by
    // Eisenstat-Walker forcing in the Newton-Krylov outer loop to loosen the inner
    // AMGCL CG tolerance when the outer residual is still large -- no point
    // converging the linear system to 1e-6 when the Newton residual is at 1e+1.
    Eigen::VectorXd solveLinearSystem(const Eigen::SparseMatrix<double>& A,
                                      const Eigen::VectorXd& rhs,
                                      const Eigen::VectorXd& initial_guess = Eigen::VectorXd(),
                                      double tolerance = -1.0);

    // Private methods
    void loadConfig(const std::string& config_path);
    void loadImage(const std::string& image_path);
    void parseUserVariables();  // Parse and evaluate user-defined variables from YAML
    // v1.5 / Phase B.1: walk every YAML node and substitute "$name" tokens
    // with the corresponding value from user_variables. Lets the user write
    // e.g. `mesh: { dx: $cell_size }` or `transient: { total_steps: $N }`
    // without each field having to opt in to substitution. Must be called
    // AFTER parseUserVariables() (otherwise the variable map is empty).
    void expandUserVariablesGlobally();
    void expandUserVariablesInNode(YAML::Node node);
    std::string substituteDollarVarsInString(const std::string& s) const;
    void setupCartesianSystem();
    void setupPolarSystem();
    void setupMaterialProperties();
    void setupMaterialPropertiesForStep(int step);  // Update Jz for given step
    // Chunked-transient dispatcher: spawns worker analyzer instances for
    // chunks 1..K-1, runs chunk 0 on this instance, merges the flux CSV.
    void runTransientChunks(const std::string& output_dir);
    void validateBoundaryConditions();

    // Transient analysis methods
    void slideImageRegion();
    // Phase B.5: resolves SlideRegion.wrap_mode for "auto" by inspecting
    // the field BC perpendicular to the slide axis. Returns one of
    // "periodic", "antiperiodic", "vacuum".
    std::string resolveSlideWrapMode(const SlideRegion& slide) const;
    // Phase B.6: evaluates a rectangle slide's dx / dy formula at the
    // given step. The formula's $name tokens were globally substituted
    // at load time, so only $step is bound here.
    double evaluateSlideFormula(const std::string& formula, int step) const;

    // Dynamic Jz evaluation
    JzValue parseJzValue(const YAML::Node& jz_node);
    double evaluateJz(const JzValue& jz_val, int step, const std::string& material_name = "");

    // Nonlinear permeability methods
    MuValue parseMuValue(const YAML::Node& mu_node);
    // Note: evaluateMu() and evaluateMuDerivative() are now public (needed for Newton-Krylov)
    void generateBHTable(const std::string& material_name, const MuValue& mu_val);
    void validateMuTable(const std::vector<double>& H_vals, const std::vector<double>& mu_vals, const std::string& material_name);
    double interpolateH_from_B(const BHTable& table, double B_magnitude);
    double interpolateB_from_H(const BHTable& table, double H_magnitude);
    double integrateMagneticCoEnergy(const BHTable& table, double H_magnitude);  // W' = ∫₀^H B(H') dH'
    double coenergyFromTable(const BHTable& table, double H) const;  // fast O(log n) Wc via cumulative table
    // Convex energy functional W(Az) = Σ w(|B|)·vol − Σ (Jz+Jz_mag)·Az·vol whose
    // gradient is the Picard residual — merit function for the energy line search.
    double computeEnergyObjective();
    double calculateCoEnergyDensity(int j, int i, double B_magnitude);  // Co-energy density w' [J/m³]
    void calculateHField();  // Calculate |H| from Bx, By (or Br, Btheta)
    void updateMuDistribution();  // Update mu_map based on current H_map

    // Permanent magnet magnetization model
    void computeMagnetizationGrids();  // Build Mx_map, My_map of the current image; slid magnets keep their magnetisation (slide_shift_map).
    void computeMagnetizationCurl();         // Cartesian: Jz_mag = ∂My/∂x - ∂Mx/∂y
    void computeMagnetizationCurlPolar();    // Polar: Jz_mag = (1/r)∂(r·Mθ)/∂r - (1/r)∂Mr/∂θ

    // Anti-aliasing interpolation methods
    double calculateRGBDistance(const cv::Vec3b& a, const cv::Vec3b& b) const;
    bool isPointOnLineSegment(const cv::Vec3b& pixel, const cv::Vec3b& a, const cv::Vec3b& b, double tolerance = 15.0) const;
    double interpolateAntialiasedMu(const cv::Vec3b& pixel, double& out_mu_r) const;

    // Phase N: parse the transient: block after $name expansion so
    // formulas (mu0 * 1000, ntheta / 2, pi/4, ...) and $variable
    // references in fields like total_steps, slide_pixels_per_step,
    // and the per-slide region / pixels_per_step entries resolve
    // through tinyexpr instead of failing the strict .as<int>() path.
    void parseTransientConfig();
    // [v1.6 Stage 0] Convert any angle-specified rotor rotation (SlideRegion
    // use_angle) into an integer theta-pixel shift now that dtheta is known.
    // Called once after setupPolarSystem(); polar only.
    void finalizeSlideRotationForResolution();
    // Resolve metre-valued slide_region_start/end (decimal YAML literals) to
    // pixel indices once the mesh spacing (dr / dx / dy) is known. No-op for
    // legacy integer (pixel) bounds.
    void finalizeSlideRegionUnits();
    void warnUnanchoredNetCurrent() const;
    void parseBoundarySide(const YAML::Node& node, BoundaryCondition& bc_out,
                           const std::string& key, bool allow_periodic, bool polar) const;
    // Tinyexpr-aware scalar evaluation helpers used by parseTransientConfig.
    double evaluateScalarAsDouble(const YAML::Node& node, double fallback) const;
    int    evaluateScalarAsInt   (const YAML::Node& node, int    fallback) const;
    // As evaluateScalarAsDouble for a physical setting that must not fall
    // back silently: absent -> fallback, otherwise a number or an expression
    // of numbers, else an error naming `key`.
    double requireScalarAsDouble(const YAML::Node& node, double fallback, const std::string& key) const;

    // Flux linkage calculation methods
    void parseFluxLinkagePaths();           // Parse flux_linkage section from YAML
    double interpolateAz(double x_phys, double y_phys) const;  // Bilinear interpolation of Az
    void applyAntialiasPass(const cv::Mat& image_flipped, bool verbose);  // material setup PASS 3
    double calculateFluxLinkage(const FluxLinkagePath& path) const;  // Φ = Az(end) - Az(start)
    void calculateAllFluxLinkages(int step);  // Calculate and store all flux linkages
    void exportFluxLinkageCSV(const std::string& output_dir) const;  // Export to CSV
    void exportFluxLinkageStatusCSV(const std::string& output_dir) const;

    // Adaptive mesh coarsening methods
    cv::Mat detectMaterialBoundaries();  // Detect material boundaries using edge detection
    void calculateOptimalSkipRatios();   // Calculate skip_x, skip_y from aspect ratio
    void generateCoarseningMask();       // Generate mask of active/inactive cells
    void generateCoarseningMaskCartesian(const cv::Mat& boundaries, const cv::Mat& dist_map);  // Cartesian mask generation
    void generateCoarseningMaskPolar(const cv::Mat& boundaries, const cv::Mat& dist_map);      // Polar mask generation
    void polarToImageIndices(int i_r, int j_theta, int& img_i, int& img_j) const;  // Polar->Image coordinate transform
    void buildCoarseIndexMaps();         // Build coarse <-> fine index mappings
    void calculateLocalMeshSpacing();    // Calculate h_minus/h_plus for each active cell
    int findNextActiveX(int i, int j, int direction) const;  // Find next active cell in X
    int findNextActiveY(int i, int j, int direction) const;  // Find next active cell in Y
    int findNextActiveRadial(int i_r, int j_theta, int direction) const;  // Find next active cell in r
    int findNextActiveTheta(int i_r, int j_theta, int direction) const;   // Find next active cell in theta
    std::pair<int, int> findActiveNeighbor(int i, int j, int di, int dj) const;  // Find active neighbor
    double bilinearInterpolateFromCoarse(int i, int j, const Eigen::VectorXd& Az_coarse) const;  // Interpolate inactive cell
    double bilinearInterpolateFromCoarsePolar(int i_r, int j_theta, const Eigen::VectorXd& Az_coarse) const;  // Polar 4-corner bilinear
    double hermiteInterpolateFromCoarse(int i, int j, const Eigen::VectorXd& Az_coarse) const;  // C^1 Hermite interpolation
    void computeAzGradientsAtActiveCells(const Eigen::VectorXd& Az_coarse);  // Compute ∂Az/∂x, ∂Az/∂y at active cells
    double interpolateFromCoarseGridPolar(int i_r, int j_theta, const Eigen::VectorXd& Az_coarse) const;  // Polar coarse grid interpolation
    double calculateThetaDistance(int j_from, int j_to) const;  // Calculate theta distance (periodic-aware)
    double calculateThetaInterpolationWeight(int j_theta, int j_prev, int j_next) const;  // Theta interpolation weight

    // Nonlinear solver methods
    void solveNonlinear();  // Main nonlinear Picard iteration solver
    void solveNonlinearWithAnderson();  // Picard with Anderson acceleration
    void solveNonlinearNewtonKrylov();  // Newton-Krylov (Jacobian-free GMRES)

    // v1.6 domain decomposition (polar, opt-in): banded variable-resolution
    // optimized Schwarz. Builds per-band sub-analyzers (crop + coarsen on their
    // own uniform grid), iterates symmetric-Robin transmission to consistency,
    // and writes the composite solution into the member Az. Defined in
    // MagneticFieldAnalyzer_dd.cpp. (Implementation ported from dd_bench.)
    void solveDomainDecomposition();

    // Unified mu accessors (coordinate-system aware)
    double muAtGrid(int i, int j) const;  // i=col, j=row
    double getMuAtInterfaceSym(int i, int j, const std::string& direction) const;

    // Legacy accessors (will be deprecated)
    double getMuAtInterface(int i, int j, const std::string& direction) const;
    double getMuAtInterfacePolar(double r_idx, int theta_idx, const std::string& direction) const;

    void buildAndSolveSystem();
    void buildAndSolveSystemPolar();
    void buildAndSolveCartesianPseudoPolar();  // Hybrid initialization for polar Newton-Krylov

    // Matrix building methods (without solving) for transient optimization
    void buildMatrix(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);
    void buildMatrixPolar(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);

    // Adaptive mesh coarsening solver methods
    void buildMatrixCoarsened(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);
    void buildMatrixPolarCoarsened(Eigen::SparseMatrix<double>& A, Eigen::VectorXd& rhs);
    void buildAndSolveSystemCoarsened();
    void buildAndSolveSystemPolarCoarsened();
    void interpolateToFullGrid(const Eigen::VectorXd& Az_coarse);
    void interpolateToFullGridPolar(const Eigen::VectorXd& Az_coarse);
    void smoothInactiveCells(int iterations);  // Post-interpolation Laplacian smoothing at inactive cells
    void interpolateMuToFullGrid();  // IDW harmonic mean μ interpolation at inactive cells
    void interpolateInactiveCells(const Eigen::VectorXd& Az_coarse);  // Update only inactive cells (for nonlinear iteration)
    void interpolateInactiveCellsPolar(const Eigen::VectorXd& Az_coarse);  // Polar version
    void exportCoarseningMask(const std::string& output_dir, int step_number);  // Export binary mask: active=255, coarsened=0

    // Phase 8: Wide-stencil B/H/μ at active cells only (stripe-free nonlinear coarsening)
    // Computes B using only active cell Az values (wide stencil, no inactive cell dependency)
    void calculateBFieldAtActiveCells(const Eigen::VectorXd& Az_coarse,
                                       Eigen::VectorXd& Bx_active,
                                       Eigen::VectorXd& By_active);
    // Computes H from B at active cells via material B-H tables
    void calculateHFieldAtActiveCells(const Eigen::VectorXd& Bx_active,
                                       const Eigen::VectorXd& By_active,
                                       Eigen::VectorXd& H_active);
    // Updates mu_map at active cells only from H (inactive cells unchanged)
    void updateMuAtActiveCells(const Eigen::VectorXd& H_active);
    // Updates mu_map at active cells with differential permeability μ_diff = dB/dH / μ₀
    // Used for Newton correction in Phase 6: A(μ_diff) * δAz = -R(μ_eff)
    void updateMuDiffAtActiveCells(const Eigen::VectorXd& H_active);
    // Full-grid version: updates mu_map for ALL pixels using H_map(j,i).
    // Used for Newton correction in fine finishing after coarse convergence.
    void updateMuDiffDistribution();

    // Phase 4: Full-grid residual evaluation for coarsened Newton-Krylov convergence
    void updateFullMatrixCache();  // Rebuild A_full_cached and rhs_full_cached
    double computeFullGridResidual(double& out_b_norm);  // Compute ||A_f * Az - b_f|| on full grid

    // OpenMP-parallel sparse matrix-vector product y = A * x.
    // Requires a row-major (CSR) matrix; iterates rows in parallel.
    // Used in the defect-correction hot path and line search.
    Eigen::VectorXd parallelSpMV(
        const Eigen::SparseMatrix<double, Eigen::RowMajor>& A,
        const Eigen::VectorXd& x) const;

    // Phase 4: Prolongation/Restriction operators for Galerkin projection
    void buildProlongationMatrix();  // Build P_prolongation (n_full x n_active) and R_restriction (P^T)
    void buildInterpolationWeights(int i, int j, int fine_idx,
        std::vector<Eigen::Triplet<double>>& triplets);  // Helper: Cartesian interpolation weights
    void buildInterpolationWeightsPolar(int i_r, int j_theta, int fine_idx,
        std::vector<Eigen::Triplet<double>>& triplets);  // Helper: Polar interpolation weights
    void buildProlongationMatrixPolar(std::vector<Eigen::Triplet<double>>& triplets);  // Polar version

    // Phase 4: Galerkin coarse matrix (A_c = R * A_f * P)
    void buildMatrixGalerkin(Eigen::SparseMatrix<double>& A_coarse, Eigen::VectorXd& rhs_coarse);

    // Phase 5: Matrix-free Jacobian-vector product for coarsened Newton-Krylov
    // Root solution for oscillating convergence: J*v computed via finite differences
    // J_c*v ≈ R * (F_full(P*(x + ε*v)) - F_full(P*x)) / ε
    Eigen::VectorXd assembleFullGridResidualVector(const Eigen::VectorXd& Az_full_vec,
        const Eigen::MatrixXd& mu_full);  // Compute F(Az) = A(μ)*Az - b on full grid
    void computeBHmuFromAzVector(const Eigen::VectorXd& Az_full_vec,
        Eigen::MatrixXd& mu_out, Eigen::MatrixXd& Bx_out, Eigen::MatrixXd& By_out,
        Eigen::MatrixXd& H_out);  // Compute B, H, μ from Az vector
    Eigen::VectorXd matrixFreeJv(const Eigen::VectorXd& x_c, const Eigen::VectorXd& v_c);
        // Matrix-free J*v for coarsened system
    Eigen::VectorXd solveWithMatrixFreeGMRES(const Eigen::VectorXd& x_c,
        const Eigen::VectorXd& rhs, int max_iter, double tol);
        // GMRES solver using matrix-free Jv

    // Phase 6: Preconditioned JFNK (uses Galerkin coarse matrix as preconditioner)
    // Combines matrix-free Jv correctness with efficient preconditioner
    void updatePreconditioner(int newton_iter);  // Build/update A_c preconditioner
    Eigen::VectorXd applyPreconditioner(const Eigen::VectorXd& v_c);  // Compute A_c^{-1} * v
    Eigen::VectorXd solveWithPreconditionedGMRES(const Eigen::VectorXd& x_c,
        const Eigen::VectorXd& rhs, int max_iter, double tol);
        // Right-preconditioned GMRES: J * M^{-1} * y = rhs, delta = M^{-1} * y

    // Maxwell stress calculation methods
    cv::Mat detectBoundaries();
    void calculateMagneticField();
    void calculateMagneticFieldPolar();

    // Sampling method for consistent B and μ evaluation at physical points
    PolarSample sampleFieldsAtPhysicalPoint(double x_phys, double y_phys);

    // Overload for polar coordinates: directly use r_phys, theta_phys to avoid atan2 inconsistency
    PolarSample sampleFieldsAtPolarPoint(double r_phys, double theta_phys);

    // Helper method for periodic boundary-aware filtering
    void applyLaplacianWithPeriodicBC(const cv::Mat& src, cv::Mat& dst, int ksize = 3);
    void applySobelWithPeriodicBC(const cv::Mat& src, cv::Mat& dst, int dx, int dy, int ksize = 3);

    // Magnetic field components
    Eigen::MatrixXd Bx, By;  // Magnetic flux density components (Cartesian)
    Eigen::MatrixXd Br, Btheta;  // Magnetic flux density components (Polar)

    // Step tracking for magnetic field calculations
    int current_field_step;  // Current step for which Bx,By (or Br,Btheta) are calculated (-1 = not calculated or static)
};

#endif // MAGNETICFIELDANALYZER_H
