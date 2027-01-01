#pragma once
// Phase 1: linear (and basic nonlinear-source) FEM engine for 2D magnetostatics.
// Invoked from MagFDMsolver when solver.engine == "fem".
#ifndef FEMENGINE_H
#define FEMENGINE_H

#include "FemMesh.h"
#include "FemConstants.h"

#include <Eigen/Sparse>
#include <opencv2/opencv.hpp>
#include <yaml-cpp/yaml.h>
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <atomic>

class MagneticFieldAnalyzer;

namespace omfdm {
struct IronLossGrid;
namespace fem {

// Validate and normalise a soft-magnetic B-H table in place (see FemEngine.cpp).
// Returns false with an FEM_INVALID_BH / FEM_UNSUPPORTED message on rejection.
bool normalizeBHTable(std::vector<double>& H, std::vector<double>& B,
                      const std::string& name, std::string& err);

struct FemEngineResult {
    int exitCode = 0;
    // fem_report.json status: completed | nonconverged | solve_failed |
    // config_error | mesh_failed | rejected | export_failed | ...
    std::string status;
    std::string error;
    int nodes = 0;
    int triangles = 0;
    double solveTimeMs = 0;
};

class FemEngine {
public:
    FemEngine(const std::string& configPath, const std::string& imagePath);
    ~FemEngine();
    // Run the full pipeline and write results under outDir. Returns exit code.
    int run(const std::string& outDir, FemEngineResult* info = nullptr);

    // Solve (linear or nonlinear depending on materials). Returns 0 on success.
    int solve();
    // Node fixing the level of A_z when nothing else does (see buildMesh).
    int gaugeNode() const { return gaugeNode_; }

    // Accessors for tests.
    const FemMesh& mesh() const { return mesh_; }
    const Eigen::VectorXd& solution() const { return A_; }
    const std::vector<double>& nodeMu() const { return nodeMu_; }
    const std::vector<double>& elementMu() const { return elemMu_; }
    std::array<double,2> remanentMagnetization(int materialIndex) const;
    double residual() const { return lastResidual_; }
    bool converged() const { return lastConverged_; }
    int iterations() const { return lastIterations_; }
    // Fixed-point (polarization) steps taken after Newton line-search failures.
    int fixedPointSteps() const { return lastFixedPointSteps_; }
    // Largest guaranteed contraction factor q of the fixed-point map over the
    // nonlinear materials (0 when no B-H material is present).
    double fixedPointContraction() const { return fixedPointContraction_; }
    // Fixed-point reluctivity nu_FP of a material (constant nu for linear ones).
    double fixedPointNu(int mid) const;
    // Reluctivity |H|/|B| of a material at |B| (test hook for the B-H curve).
    double reluctivity(int mid, double B) const { return evalNu(B, mid); }
    // Test hook: largest |difference| between the matrix-free residual used by
    // the line search and the assembled K(A)A - rhs at the current solution,
    // relative to the largest assembled entry.
    double residualAgreement();
    // Test hook: unknowns above which Newton steps are solved by AMG + CG
    // (< 0: the default) and CG's iteration limit, and the steps of the last
    // solve that were.
    void setNewtonIterative(long long unknowns, int maxIterations = kAmgMaxIterations) {
        newtonIterativeUnknowns_ = unknowns;
        newtonAmgIterations_ = maxIterations;
    }
    int iterativeSteps() const { return lastIterativeSteps_; }
    // Test hook: override the source J_z(x,y) (used by MMS).
    void setSourceFunction(std::function<double(double,double)> f) { sourceFn_ = f; }
    double dx() const { return dx_; }
    double dy() const { return dy_; }
    int nx() const { return nx_; }
    int ny() const { return ny_; }

private:
    std::string configPath_;
    std::string imagePath_;
    YAML::Node config_;

    // mesh / grid
    cv::Mat imageRaw_;
    cv::Mat imageFlippedRgb_;
    std::vector<MaterialDesc> materials_;
    std::vector<int> mask_;
    FemMesh mesh_;
    int nx_ = 0, ny_ = 0;
    double dx_ = 0, dy_ = 0;

    // per-material data parsed from config
    struct MatData {
        std::string name;
        std::array<uint8_t,3> rgb = {255,255,255};
        double mu_r = 1.0;
        double jz = 0.0;
        bool hasMagnetization = false;
        bool calcForce = false;  // calc_force: write a Forces row (FDM contract)
        double femMaxSpacing = 0.0; // fem_max_spacing [m]: element size inside; 0: solver.fem.mesh.max_spacing
        // mu0 * M0 [T] of the law B = mu0*mu_r*(H + M0), as the FDM model:
        // Hc*mu0 for a coercivity Hc, Br/mu_r for a remanence Br (Br itself
        // for a nonlinear mu_r law, which has no single recoil slope).
        double Br = 0.0;
        double magAngle = 0.0;
        // jz is a formula or an array of the step (evaluated by the model).
        bool jzOfStep = false;
        // B-H table (optional): pairs (H, B), monotone.
        std::vector<double> bhH, bhB;
        bool hasBH() const { return bhH.size() >= 2 && bhH.size() == bhB.size(); }
        double recoilMuR() const { return !hasBH() && mu_r > 0.0 ? mu_r : 1.0; }
        // Magnetically active (needs the reduced-potential source or a nonunit
        // permeability); air and pure conductors are not.
        bool isMagnetic() const {
            return hasMagnetization || hasBH() || std::fabs(mu_r - 1.0) > (jzOfStep || jz != 0.0 ? kConductorMuTolerance : kUnityMuTolerance);
        }
        // A body of the force clusters and the gap mesh: a current (in any
        // step), a magnetization or a nonunit permeability.
        bool isBody() const { return jzOfStep || jz != 0.0 || isMagnetic(); }
        // An anti-aliased colour of no configured material (not reported).
        bool antiAliased = false;
    };
    std::vector<MatData> matData_;
    std::vector<double> nodeMu_;   // per-vertex mu (for export)
    std::vector<double> jzScale_;  // per-material current-conservation scale for thin regions
    std::vector<double> elemMu_;   // per-element secant mu
    // Per-element source magnetization M_source [A/m] (zero outside magnets).
    std::vector<double> elemMx_, elemMy_;
    // The FDM model of the same configuration (variables, materials,
    // magnetization patterns, transient slides); null if it could not be
    // built, in which case only constant properties are supported.
    std::unique_ptr<MagneticFieldAnalyzer> model_;
    int step_ = 0; // 0-based analysis step
    // Transient analysis (transient.enabled, through the model).
    bool transient_ = false;
    int totalSteps_ = 1;
    std::vector<std::string> exportFields_; // empty: all
    size_t baseMaterials_ = 0; // matData_ beyond this are sign twins
    cv::Mat inputImageBgr_;    // the image of the current step, as given
    Eigen::MatrixXd prevAz_;   // last exported Az lattice (nx, ny): next step's initial guess
    // Flux linkage rows of all steps (rewritten after every step).
    std::vector<std::string> fluxNames_;
    std::vector<std::vector<double>> fluxRows_;
    struct StepStatus { int step; bool nonlinear, converged; int iterations; double residual;
                        int nodes, triangles;
                        std::string refinement; int rounds; double forceChange;
                        bool forceGoal; }; // forceGoal: the forces were measured
    std::vector<StepStatus> stepStatus_;
    // The mesh of Mesh/mesh.json (the first step's; a transient run remeshes
    // every step), for the mesh block of fem_report.json.
    struct ReportMesh { bool valid = false; int step = 0, nodes = 0, triangles = 0; bool passed = false; double minAngle = 0.0; };
    mutable ReportMesh reportMesh_;
    // transient.parallel_chunks: this engine solves steps [chunkBegin_,
    // chunkEnd_) of the sweep; workers leave the shared files (flux linkage,
    // status, report) to the engine that runs the first chunk.
    bool chunked_ = false, chunkWorker_ = false;
    int chunkBegin_ = 0, chunkEnd_ = -1;
    // OpenMP team size of a chunk worker's thread (0: unchanged). Applied
    // after the model is built: its constructor resets the team size.
    int chunkOmpThreads_ = 0;
    // Shared by the chunks of one sweep: set when one fails, so the others
    // stop at their next step.
    std::shared_ptr<std::atomic<bool>> cancel_;
    // Iron loss: the record the first chunk's engine made (null: none).
    std::shared_ptr<omfdm::IronLossGrid> ironLossGrid_;
    // The flux density of the solved step at the pixels of lossy materials.
    void recordIronLoss();
    void writeFluxFiles(const std::string& outDir) const;
    std::vector<std::vector<int>> vertexTriangles_; // vertex -> incident elements
    // Gauge node of a domain without a Dirichlet side: in the air farthest
    // from the bodies (a pin inside a body takes its node's source load out
    // of the problem). gaugePinned_: the last dirichletNodes() used it.
    int gaugeNode_ = 0;
    mutable bool gaugePinned_ = false;
    int solveField();
    std::vector<std::vector<int>> triangleGrid_;    // uniform point-location grid
    double triangleCell_ = 0.0;
    int gridNx_ = 0, gridNy_ = 0;

    Eigen::VectorXd A_;            // solution (nodal A_z)
    Eigen::VectorXd rhs_;
    Eigen::SparseMatrix<double, Eigen::RowMajor> K_;
    std::function<double(double,double)> sourceFn_; // optional MMS source

    // parsed mesh params
    std::string engine_ = "fem";
    MeshBuildOptions meshOpts_;
    // nonlinear config
    bool nonlinearEnabled_ = true;
    int nonlinearMaxIter_ = kDefaultNonlinearMaxIterations;
    double nonlinearTol_ = kDefaultNonlinearTolerance;
    double relaxation_ = kDefaultRelaxation;          // parsed/validated for shared FDM configs; unused by FEM
    std::string jacobianMode_ = "tangent"; // only "tangent"; "secant" warns and uses tangent
    double lineSearchC_ = kDefaultLineSearchC;
    double lineSearchRho_ = kDefaultLineSearchRho;
    int lineSearchMax_ = kDefaultLineSearchTrials;
    // Robin BCs: list of (edge endpoints index pair, alpha,beta,gamma)
    struct RobinEdge { int i, j; double alpha,beta,gamma; };
    std::vector<RobinEdge> robinEdges_;
    std::vector<std::pair<int,int>> periodicPairs_;
    std::vector<int> periodicSigns_; // +1 periodic, -1 antiperiodic
    // refinement config
    bool refinementEnabled_ = false;
    // solver.fem.mesh_only: build, check and export the mesh without solving.
    bool meshOnly_ = false;
    int refinementMaxRounds_ = kDefaultRefinementRounds;
    double refinementTheta_ = kDefaultRefinementTheta;
    double refinementTarget_ = kDefaultRefinementTarget;
    // Force-goal refinement (see kDefaultForceTolerance): stop when the
    // virtual-work forces converge; forceRefinementAuto_ when it was enabled
    // by a calc_force material rather than by solver.fem.refinement.
    bool forceRefinement_ = false, forceRefinementAuto_ = false;
    double forceTolerance_ = kDefaultForceTolerance;
    // Outcome of the last refine(): status, rounds and the last relative
    // force change (-1: not measured).
    std::string refineStatus_;
    int refineRounds_ = 0;
    double refineForceChange_ = -1.0;
    bool refineForceGoal_ = false; // the forces were measured at least once
    bool noForceBodiesWarned_ = false; // warned once per run: no body to measure
    bool maxNodesGiven_ = false; // solver.fem.mesh.max_nodes is set
    std::vector<Point2D> extraInteriorPoints_;
    int lastIterations_ = 0;
    int lastFixedPointSteps_ = 0;
    long long newtonIterativeUnknowns_ = -1;
    int newtonAmgIterations_ = kAmgMaxIterations;
    int lastIterativeSteps_ = 0;
    double fixedPointContraction_ = 0.0;
    double lastResidual_ = 0.0;
    bool lastConverged_ = false;

    // helpers
    // Per-material current-conservation scale (see assemble()).
    std::vector<double> currentScales() const;
    // Mesh inspection artifacts under outDir/Mesh: nodes.csv, triangles.csv,
    // mesh.png (overlay on the input image) and mesh.json with the quality
    // gate and logical checks. Also written for a mesh that failed the gate.
    void exportMeshArtifacts(const std::string& outDir, int missingSamples) const;
    // outDir/fem_report.json: run status, mesh summary and solver statistics.
    void writeReport(const std::string& outDir, const std::string& status,
                     const std::string& error, int exitCode) const;
    bool anyNonlinear() const;
    void parseNonlinearConfig();
    // Fails if opposite periodic sides do not have matching nodes.
    bool parseRobinPeriodic(std::string& err);
    double evalNu(double Bmag, int mid) const;
    double evalDnu(double Bmag, int mid) const;
    double coEnergyDensity(double Bmag, int mid) const;
    DomainRect domain() const {
        return domainRect(nx_, ny_, dx_, dy_, meshOpts_.periodicX, meshOpts_.periodicY);
    }
    // coordinate_system: polar. The image is a lattice in (r, theta) mapped
    // to metres by meshOpts_.polar; dx_ = dy_ = dr, so that domain() is the
    // lattice rectangle scaled by dr. Cartesian: the identity.
    bool polar() const { return meshOpts_.polar.enabled; }
    // Lattice coordinates (pixel units) of a point in metres.
    Point2D latticeOf(const Point2D& p) const {
        return polar() ? meshOpts_.polar.toLattice(p) : Point2D{p.x / dx_, p.y / dy_};
    }
    // Pixel point (i, j) (j from the bottom) in metres.
    Point2D pixelPoint(double i, double j) const {
        return polar() ? meshOpts_.polar.toPhysical(i, j) : Point2D{i * dx_, j * dy_};
    }
    // Position compared with the sides of domain(): the lattice position
    // scaled by dr in polar.
    Point2D sideCoord(const Point2D& p) const {
        if (!polar()) return p;
        const Point2D l = meshOpts_.polar.toLattice(p);
        return {l.x * dx_, l.y * dy_};
    }
    // Nearest pixel (clamped) of a point in metres.
    std::pair<int,int> pixelOf(const Point2D& p) const {
        const Point2D l = latticeOf(p);
        return {std::max(0, std::min(nx_ - 1, (int)std::llround(l.x))),
                std::max(0, std::min(ny_ - 1, (int)std::llround(l.y)))};
    }
    // Area [m^2] of pixel (i, j) inside the domain (half cells on a
    // nonperiodic side).
    double pixelCellArea(int i, int j) const {
        const double inside = ((!meshOpts_.periodicX && (i == 0 || i == nx_ - 1)) ? 0.5 : 1.0) *
                              ((!meshOpts_.periodicY && (j == 0 || j == ny_ - 1)) ? 0.5 : 1.0);
        if (!polar()) return inside * dx_ * dy_;
        const bool rOnColumns = meshOpts_.polar.rOnColumns;
        const bool thetaPeriodic = rOnColumns ? meshOpts_.periodicY : meshOpts_.periodicX;
        const int b = rOnColumns ? j : i, nb = rOnColumns ? ny_ : nx_;
        const double thetaPart = (!thetaPeriodic && (b == 0 || b == nb - 1)) ? 0.5 : 1.0;
        return thetaPart * meshOpts_.polar.pixelArea(i, j, nx_, ny_);
    }
    // Bounding box of the domain in metres (the triangle index, force cells).
    DomainRect physicalBox() const { return polar() ? polarBox_ : domain(); }
    DomainRect polarBox_;
    // theta_min/theta_max periodic over the full turn: one seam, no sides.
    bool polarFullTurn() const { return polar() && meshOpts_.polar.fullTurn; }
    // Synthesizes boundary_conditions (left/right/bottom/top of the lattice)
    // from polar_domain and polar_boundary_conditions.
    bool setupPolar(std::string& err);
    // Periodic partners are one unknown: A_v = sign[v] * A_root[v].
    void periodicClasses(std::vector<int>& root, std::vector<int>& sign) const;
    // False if nothing fixes the level of A_z, so no net current can flow.
    bool hasCurrentReturn() const;
    bool checkNetCurrent(std::string& err) const;
    std::map<int,double> dirichletNodes() const;
    std::vector<int> periodicDofRoots(const std::map<int,double>& fixed,
                                      std::vector<int>& freeNodes,
                                      std::vector<int>& signs) const;
    void assembleJacobian(Eigen::SparseMatrix<double,Eigen::RowMajor>& J) const;
    // Constant fixed-point matrix: element stiffness with nu_FP, plus the same
    // Robin terms as assemble().
    void assembleFixedPointMatrix(Eigen::SparseMatrix<double,Eigen::RowMajor>& K) const;
    void appendRobinTriplets(std::vector<Eigen::Triplet<double>>& trips) const;
    bool robinEdge(const RobinEdge& re, double& len, double& nu) const;
    double appliedJz(int mid) const;

    bool parseConfig(std::string& err);
    // Constant mu_r or B-H curve of a material from the model.
    bool modelPermeability(MatData& md, std::string& err);
    bool loadImage(std::string& err);
    bool buildMesh(std::string& err);
    void buildTriangleIndex();
    // elemMx_/elemMy_ of the current mesh: the model's magnetization grid at
    // each element (its own material's nearest pixel), or the material's
    // uniform parallel magnetization without a model.
    void computeElementMagnetization();
    int findTriangle(double x, double y) const;
    void assemble();
    // K(A_) A_ - rhs_ without assembling K. rhs_ does not depend on A_ and
    // must come from a previous assemble() on the same mesh.
    Eigen::VectorXd residualMatrixFree() const;
    bool solveLinear();
    // Adaptive loop; leaves A_ solved on the final mesh. Returns the solve()
    // code (0/1/2), or 3 with err set when the mesh state cannot be restored.
    // A failed remesh rolls back to the previous valid mesh and stops.
    int refine(const std::string& outDir, std::string& err);
    void exportResults(const std::string& outDir);
    // Force, torque about the origin and triangle count of a body.
    struct BodyForce { double fx = 0.0, fy = 0.0, tq = 0.0; int count = 0; };
    // A Forces row: a calc_force material, or a group of touching bodies
    // ("_GROUP:a+b") with a calc_force member.
    struct ForceRow { std::string name; std::array<uint8_t,3> rgb = {255,255,255}; bool group = false; BodyForce f; };
    // Contact clusters: maximal sets of body elements (MatData::isBody)
    // joined through shared nodes (periodic partners are one node).
    struct ForceClusters {
        struct Cluster {
            std::vector<int> names; // base materials, sorted (anti-aliased colours left out)
            bool force = false;     // a calc_force material is a member
            bool wall = false;      // touches a nonperiodic side
            int triangles = 0;
        };
        std::vector<int> root;        // node -> periodic class
        std::vector<int> sign;        // A(node) = sign * A(root): -1 across an anti-periodic seam
        std::vector<int> nodeCluster; // class -> cluster, -1 off the bodies
        std::vector<char> wall;       // class on a nonperiodic side
        std::vector<Cluster> clusters;
    };
    ForceClusters forceClusters() const;
    // Contact virtual work: the force of each configured material's solid
    // elements (body, by base material) and of each contact cluster
    // (cluster), touching other bodies or walls or not, for the clusters with
    // a calc_force member (zero for the others); all bodies and the walls
    // balance exactly. See contactForces in FemEngine.cpp.
    struct ContactForces { std::vector<BodyForce> body, cluster; };
    ContactForces contactForces(const ForceClusters& fc) const;
    // The configured material of element material mid (a sign twin's base),
    // -1 for an anti-aliased colour or implicit air.
    int baseMaterialOf(int mid) const;
    // Nodes on a nonperiodic side (the polar apex is not one).
    std::vector<char> wallNodeFlags() const;
    // Forces rows of the current field state: calc_force materials in
    // configuration order, then the groups.
    std::vector<ForceRow> computeBodyForces();
    void updateFluxLinkage(const Eigen::MatrixXd& Az, const std::string& outDir);
    // Model image, sources and sign twins of a transient step: pixels of a
    // source material that crossed an antiperiodic seam an odd number of
    // times become a twin material (same name and law, negated sources) with
    // an unused colour, so that the mesh follows the sign change.
    bool prepareStep(int step, std::string& err);
    // Pixels of no configured colour that the model gave a permeability
    // (anti_aliasing) become constant-mu materials of their colour.
    void addAntialiasMaterials(const cv::Mat& bgr);
    bool exportEnabled(const char* field) const;
};

} // namespace fem
} // namespace omfdm

#endif // FEMENGINE_H
