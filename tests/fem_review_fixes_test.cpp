// Regression tests for the PR #9 prbot review findings (head 9277dfc):
//   #1 mesh coverage area (factor 2, deficit and excess detection)
//   #2 implicit air (unconfigured RGB must not alias material 0)
//   #3 B-H table origin / reluctivity validation
//   #4 adaptive remesh failure rolls back to the previous valid mesh
//   #6 solve() keeps the caller's initial guess (adaptive warm start)
//   #7 nonlinear options: jacobian validation, fixed-point (polarization)
//      fallback after Newton line-search failure
// Follow-ups: mesh angle defaults (refinement target, min_angle_deg limit),
// adaptive refinement (per-material recovery, Ruppert-consistent insertion),
// Amperian forces per body (#5: analytic wires, action-reaction, split body,
// calc_force rows, rejection of magnetized bodies on a nonperiodic side).
#include "FemEngine.h"
#include "FemMesh.h"

#include <opencv2/opencv.hpp>
#define _USE_MATH_DEFINES
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace omfdm::fem;
namespace fs = std::filesystem;

static int fail(const std::string& msg) { std::cerr << "FAIL: " << msg << std::endl; return 1; }

static double triArea(const FemMesh& m, const MeshTriangle& t) {
    const auto& a = m.vertices[t.v[0]].p;
    const auto& b = m.vertices[t.v[1]].p;
    const auto& c = m.vertices[t.v[2]].p;
    return 0.5 * std::fabs((b.x-a.x)*(c.y-a.y) - (c.x-a.x)*(b.y-a.y));
}

static std::string readFile(const fs::path& p) {
    std::ifstream f(p);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

// White background with a centred square of colour (r,g,b) (BGR storage).
static cv::Mat squareImage(int n, int r, int g, int b) {
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
    for (int y = n/3; y < 2*n/3; ++y)
        for (int x = n/3; x < 2*n/3; ++x) img.at<cv::Vec3b>(y,x) = cv::Vec3b(b, g, r);
    return img;
}

static void writeConfig(const fs::path& path, double dx, const std::string& materials,
                        const std::string& extraSolver = "", const std::string& extraTop = "") {
    std::ofstream c(path);
    c << "coordinate_system: cartesian\n";
    c << "mesh: { dx: " << dx << ", dy: " << dx << " }\n";
    c << "materials:\n" << materials;
    c << "boundary_conditions:\n";
    c << "  left: { type: dirichlet, value: 0.0 }\n  right: { type: dirichlet, value: 0.0 }\n";
    c << "  bottom: { type: dirichlet, value: 0.0 }\n  top: { type: dirichlet, value: 0.0 }\n";
    c << "solver:\n  engine: fem\n";
    c << "  fem:\n    mesh: { min_spacing: " << dx << ", max_spacing: " << (dx*3) << ", min_angle_deg: 10 }\n";
    c << extraSolver;
    c << extraTop;
    c << "export: { format: csv, async: false }\n";
}

// ---------------------------------------------------------------- #1
static int testCoverage() {
    const double d = 0.001;
    std::vector<MaterialDesc> mats = { {"air",{255,255,255},false}, {"mat",{255,0,0},false} };
    MeshBuildOptions opts; opts.minAngleDeg = 10.0;
    FemMesh m = MeshBuilder::build(squareImage(32, 255,0,0), mats, d, d, opts);
    if (!m.quality.passed) return fail("coverage: valid mesh rejected: " + m.quality.failureReason);
    double sum = 0.0;
    for (const auto& t : m.triangles) sum += triArea(m, t);
    const double domain = (m.nx-1)*d * (m.ny-1)*d;
    if (std::fabs(sum - domain) > 1e-9 * domain)
        return fail("coverage: triangle area " + std::to_string(sum) + " != domain " + std::to_string(domain));
    if (std::fabs(m.quality.coverageError) > 1e-9)
        return fail("coverage: coverageError should be ~0, got " + std::to_string(m.quality.coverageError));

    // Deficit: drop one triangle.
    FemMesh hole = m;
    hole.triangles.erase(hole.triangles.begin() + hole.triangles.size()/2);
    MeshBuilder::evaluateQuality(hole, opts);
    if (hole.quality.passed) return fail("coverage: missing triangle accepted");
    if (!(hole.quality.coverageError < -kCoverageTolerance))
        return fail("coverage: missing triangle not reported as deficit");

    // Excess: an overlapping duplicate triangle.
    FemMesh over = m;
    over.triangles.push_back(over.triangles[over.triangles.size()/2]);
    MeshBuilder::evaluateQuality(over, opts);
    if (over.quality.passed) return fail("coverage: overlapping triangle accepted");
    if (!(over.quality.coverageError > kCoverageTolerance))
        return fail("coverage: overlapping triangle not reported as excess");

    // Re-evaluating the untouched mesh is stable.
    FemMesh same = m;
    MeshBuilder::evaluateQuality(same, opts);
    if (!same.quality.passed) return fail("coverage: re-evaluation rejected a valid mesh");
    std::cout << "coverage: OK deficit=" << hole.quality.coverageError
              << " excess=" << over.quality.coverageError << std::endl;
    return 0;
}

// ---------------------------------------------------------------- #2
static int testImplicitAirMesh() {
    const double d = 0.001;
    const int n = 30;
    // Only the coil colour is configured; the white background is implicit air.
    std::vector<MaterialDesc> mats = { {"coil",{255,0,0},false} };
    MeshBuildOptions opts; opts.minAngleDeg = 10.0;
    FemMesh m = MeshBuilder::build(squareImage(n, 255,0,0), mats, d, d, opts);
    if (!m.quality.passed) return fail("implicit air mesh: rejected: " + m.quality.failureReason);
    if (std::fabs(m.quality.coverageError) > 1e-9)
        return fail("implicit air mesh: does not cover the domain, coverageError=" + std::to_string(m.quality.coverageError));
    double coilArea = 0.0, airArea = 0.0;
    for (const auto& t : m.triangles) {
        if (t.material == 0) coilArea += triArea(m, t);
        else if (t.material == kImplicitAirMaterial) airArea += triArea(m, t);
        else return fail("implicit air mesh: unexpected material id " + std::to_string(t.material));
    }
    const double domain = (n-1)*d * (n-1)*d;
    const double coilPx = (double)(2*n/3 - n/3) * (2*n/3 - n/3) * d * d; // 10x10 px
    if (airArea <= 0.5 * domain) return fail("implicit air mesh: background not meshed as air");
    if (coilArea > 1.5 * coilPx) return fail("implicit air mesh: coil material leaked into the background");
    std::cout << "implicit air mesh: OK coil=" << coilArea << " air=" << airArea << std::endl;
    return 0;
}

static int testImplicitAirEngine(const fs::path& root) {
    const int n = 30;
    const double dx = 0.01 / (n - 1);
    const fs::path dir = root / "implicit_air";
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), squareImage(n, 255,0,0));
    const std::string coil = "  coil: { rgb: [255,0,0], mu_r: 1.0, jz: 1.0e6 }\n";
    writeConfig(dir / "explicit.yaml", dx, "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n" + coil);
    writeConfig(dir / "implicit.yaml", dx, coil);

    FemEngine expl((dir / "explicit.yaml").string(), (dir / "model.png").string());
    FemEngine impl((dir / "implicit.yaml").string(), (dir / "model.png").string());
    if (expl.run((dir / "out_explicit").string()) != 0) return fail("implicit air: explicit run failed");
    if (impl.run((dir / "out_implicit").string()) != 0) return fail("implicit air: implicit run failed");
    const auto& a = expl.solution();
    const auto& b = impl.solution();
    if (a.size() != b.size())
        return fail("implicit air: explicit/implicit meshes differ (" + std::to_string(a.size()) +
                    " vs " + std::to_string(b.size()) + " nodes)");
    const double scale = std::max(a.cwiseAbs().maxCoeff(), 1e-30);
    const double diff = (a - b).cwiseAbs().maxCoeff() / scale;
    if (diff > 1e-9)
        return fail("implicit air: solution differs from explicit air by " + std::to_string(diff));
    std::cout << "implicit air engine: OK maxRelDiff=" << diff << std::endl;
    return 0;
}

// ---------------------------------------------------------------- #3
static int testBHValidation(const fs::path& root) {
    struct Case { std::vector<double> H, B; bool ok; const char* what; };
    const std::vector<Case> cases = {
        {{0,100,1000}, {0,0.5,1.2}, true,  "origin table"},
        {{100,1000},   {0.5,1.2},   true,  "implicit origin prepended"},
        {{0,100},      {0.5,1.2},   false, "remanence B(H=0)!=0"},
        {{100,1000},   {0.0,1.2},   false, "B=0 at H>0"},
        {{-100,0,100}, {0,0.5,1.0}, false, "demagnetization curve"},
        {{0,0,100},    {0,0.5,1.0}, false, "zero initial reluctivity"},
        {{0,100,50},   {0,0.5,1.0}, false, "decreasing H"},
        {{0,100,200},  {0,0.5,0.5}, false, "non-increasing B"},
        {{0,100},      {0},         false, "length mismatch"},
    };
    for (const auto& c : cases) {
        std::vector<double> H = c.H, B = c.B;
        std::string err;
        const bool ok = normalizeBHTable(H, B, "m", err);
        if (ok != c.ok) return fail(std::string("bh: ") + c.what + (ok ? " accepted" : " rejected: " + err));
        if (ok && (H.front() != 0.0 || B.front() != 0.0 || H[1] <= 0.0))
            return fail(std::string("bh: ") + c.what + " not normalised to the origin");
    }
    {
        std::vector<double> H = {100,1000}, B = {0.5,1.2};
        std::string err;
        normalizeBHTable(H, B, "m", err);
        if (H.size() != 3) return fail("bh: implicit origin not prepended");
    }

    // End to end: a table without the origin point solves and converges.
    const int n = 24;
    const double dx = 0.01 / (n - 1);
    const fs::path dir = root / "bh";
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), squareImage(n, 0,0,255));
    writeConfig(dir / "config.yaml", dx,
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [0,0,255], jz: 1.0e6, B-H: [[100,1000,10000],[0.5,1.2,1.6]] }\n",
        "", "nonlinear_solver: { enabled: true }\n");
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    if (eng.run((dir / "out").string()) != 0 || !eng.converged())
        return fail("bh: table without origin did not solve");
    for (double mu : eng.elementMu())
        if (!(mu > 0.0) || !std::isfinite(mu)) return fail("bh: non-positive or non-finite element mu");

    writeConfig(dir / "remanent.yaml", dx,
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [0,0,255], jz: 1.0e6, B-H: [[0,1000],[0.5,1.2]] }\n");
    // A curve with remanence is a permanent magnet, as in the FDM (its
    // remanence and recoil permeability; parallel at 0 deg by default).
    FemEngine magnet((dir / "remanent.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (magnet.run((dir / "out_magnet").string(), &info) != 0)
        return fail("bh: remanent table did not run as a magnet: " + info.error);
    std::cout << "bh validation: OK" << std::endl;
    return 0;
}

// ---------------------------------------------------------------- #4
static int testRefinementRollback(const fs::path& root) {
    const int n = 24;
    const double dx = 0.01 / (n - 1);
    const fs::path dir = root / "rollback";
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), squareImage(n, 255,0,0));
    const std::string mats =
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  coil: { rgb: [255,0,0], mu_r: 1.0, jz: 1.0e6 }\n";

    writeConfig(dir / "base.yaml", dx, mats);
    FemEngine base((dir / "base.yaml").string(), (dir / "model.png").string());
    FemEngineResult baseInfo;
    if (base.run((dir / "out_base").string(), &baseInfo) != 0) return fail("rollback: base run failed");

    // Node budget lets the initial mesh pass but not any refined mesh.
    std::ostringstream cfg;
    cfg << "    refinement: { enabled: true, max_rounds: 3, theta: 1.0, target_relative_error: 1.0e-12 }\n";
    writeConfig(dir / "refine.yaml", dx, mats, cfg.str());
    {
        std::string text = readFile(dir / "refine.yaml");
        const std::string key = "min_angle_deg: 10 }";
        text.replace(text.find(key), key.size(),
                     "min_angle_deg: 10, max_nodes: " + std::to_string(baseInfo.nodes) + " }");
        std::ofstream(dir / "refine.yaml") << text;
    }
    FemEngine eng((dir / "refine.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    const int rc = eng.run((dir / "out").string(), &info);
    if (rc != 0) return fail("rollback: run failed rc=" + std::to_string(rc) + " " + info.error);
    if (info.nodes != baseInfo.nodes)
        return fail("rollback: final mesh is not the previous valid mesh (" + std::to_string(info.nodes) +
                    " vs " + std::to_string(baseInfo.nodes) + ")");
    if (eng.mesh().hash() != base.mesh().hash()) return fail("rollback: mesh hash differs from base mesh");
    const double diff = (eng.solution() - base.solution()).cwiseAbs().maxCoeff();
    if (diff > 1e-12 * std::max(1e-30, base.solution().cwiseAbs().maxCoeff()))
        return fail("rollback: solution is not the solution on the restored mesh");
    const std::string json = readFile(dir / "out" / "Mesh" / "refinement.json");
    if (json.find("\"status\":\"remesh_failed\"") == std::string::npos)
        return fail("rollback: refinement.json lacks remesh_failed status: " + json);
    std::cout << "refinement rollback: OK nodes=" << info.nodes << std::endl;
    return 0;
}

// ---------------------------------------------------------------- #6 / #7
static int testNonlinearOptions(const fs::path& root) {
    const int n = 24;
    const double dx = 0.01 / (n - 1);
    const fs::path dir = root / "nonlinear";
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), squareImage(n, 0,0,255));
    const std::string mats =
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [0,0,255], jz: 3.0e7, B-H: [[0,100,300,1000,5000,20000],[0,0.6,1.1,1.4,1.7,1.9]] }\n";

    // #6: solve() keeps the current solution as the Newton initial guess.
    writeConfig(dir / "newton.yaml", dx, mats, "", "nonlinear_solver: { enabled: true, tolerance: 1.0e-8 }\n");
    FemEngine eng((dir / "newton.yaml").string(), (dir / "model.png").string());
    if (eng.run((dir / "out_newton").string()) != 0 || !eng.converged())
        return fail("nonlinear: Newton run failed");
    const int coldIters = eng.iterations();
    if (coldIters < 2) return fail("nonlinear: fixture is not nonlinear enough (iterations=" + std::to_string(coldIters) + ")");
    if (eng.solve() != 0 || !eng.converged()) return fail("nonlinear: warm re-solve failed");
    if (eng.iterations() != 1)
        return fail("nonlinear: warm start lost (re-solve took " + std::to_string(eng.iterations()) +
                    " iterations, cold " + std::to_string(coldIters) + ")");

    // #7: with a single line-search trial the full Newton step from A=0 is
    // rejected (the initial-permeability linear solution overshoots into
    // saturation). The fallback is the fixed-point (polarization) iteration
    // with the constant matrix K_FP; Newton resumes once the residual has
    // decreased. The result must be the same solution as plain Newton.
    {
        // nu_FP is the mid-range of the B-H slopes [lo, hi]; contraction
        // q = (hi-lo)/(hi+lo) < 1 for a strictly increasing table.
        // The table is the FDM's PCHIP curve: hi is the slope above it
        // (1/mu0); lo, its steepest part, lies below the first secant.
        const double mu0 = 4e-7 * M_PI;
        const double hi = 1.0 / mu0, secant = 100.0 / 0.6;
        const int ironId = 1; // materials keep YAML order: air = 0, iron = 1
        if (std::fabs(eng.fixedPointNu(0) - 1.0 / mu0) > 1e-9 / mu0)
            return fail("nonlinear: nu_FP of linear air is not its reluctivity");
        const double nu = eng.fixedPointNu(ironId), q = eng.fixedPointContraction();
        const double lo = 2.0 * nu - hi;
        if (!(lo > 0.0 && lo <= secant * (1 + 1e-9)))
            return fail("nonlinear: nu_FP " + std::to_string(nu) + " is not the mid-range of the B-H slopes");
        if (std::fabs(q - (hi - lo) / (hi + lo)) > 1e-12 || !(q < 1.0))
            return fail("nonlinear: fixed-point contraction factor wrong: " + std::to_string(q));
    }
    writeConfig(dir / "fixed_point.yaml", dx, mats, "",
        "nonlinear_solver: { enabled: true, tolerance: 1.0e-8, max_iterations: 200, line_search_max_trials: 1 }\n");
    FemEngine fp((dir / "fixed_point.yaml").string(), (dir / "model.png").string());
    const int fprc = fp.run((dir / "out_fixed_point").string());
    if (fp.fixedPointSteps() < 1) return fail("nonlinear: fixed-point fallback never used");
    if (fprc != 0 || !fp.converged())
        return fail("nonlinear: Newton + fixed-point fallback did not converge (rc=" + std::to_string(fprc) +
                    " residual=" + std::to_string(fp.residual()) + ")");
    {
        const double scale = std::max(eng.solution().cwiseAbs().maxCoeff(), 1e-30);
        const double diff = (fp.solution() - eng.solution()).cwiseAbs().maxCoeff() / scale;
        if (diff > 1e-5) return fail("nonlinear: fixed-point fallback reached a different solution, rel diff " + std::to_string(diff));
    }

    // Budget exhausted (max_iterations 1 -> 20 fixed-point steps): exit 2 with
    // the best state, whose residual never exceeds the starting residual (1).
    writeConfig(dir / "fixed_point_budget.yaml", dx, mats, "",
        "nonlinear_solver: { enabled: true, tolerance: 1.0e-12, max_iterations: 1, line_search_max_trials: 1 }\n");
    FemEngine bud((dir / "fixed_point_budget.yaml").string(), (dir / "model.png").string());
    const int brc = bud.run((dir / "out_fixed_point_budget").string());
    if (brc != 2 || bud.converged()) return fail("nonlinear: exhausted budget should exit 2, got " + std::to_string(brc));
    if (!(bud.residual() <= 1.0 + 1e-12) || !bud.solution().allFinite())
        return fail("nonlinear: non-converged state has residual above the start or is not finite");

    // jacobian: secant is accepted (warning, tangent used); unknown values are rejected.
    writeConfig(dir / "secant.yaml", dx, mats, "", "nonlinear_solver: { enabled: true, jacobian: secant }\n");
    FemEngine sec((dir / "secant.yaml").string(), (dir / "model.png").string());
    if (sec.run((dir / "out_secant").string()) != 0) return fail("nonlinear: jacobian secant rejected");
    writeConfig(dir / "bogus.yaml", dx, mats, "", "nonlinear_solver: { enabled: true, jacobian: broyden }\n");
    FemEngine bog((dir / "bogus.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (bog.run((dir / "out_bogus").string(), &info) == 0) return fail("nonlinear: unknown jacobian accepted");
    if (info.error.find("FEM_UNSUPPORTED") == std::string::npos)
        return fail("nonlinear: unknown jacobian error lacks FEM_UNSUPPORTED: " + info.error);
    std::cout << "nonlinear options: OK coldIters=" << coldIters
              << " fixedPointSteps=" << fp.fixedPointSteps() << " (newton+fp iterations " << fp.iterations()
              << ") budgetResidual=" << bud.residual() << std::endl;
    return 0;
}

// ------------------------------------------------- mesh angle defaults
static cv::Mat slantedBarImage(int n) {
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
    for (int y = n/5; y < 4*n/5; ++y)
        for (int x = 0; x < n; ++x)
            if (std::fabs((x - n/2.0) - 0.37*(y - n/2.0)) < n/10.0) img.at<cv::Vec3b>(y,x) = cv::Vec3b(0,0,255);
    return img;
}

static int testMeshAngleDefaults(const fs::path& root) {
    if (refinementTargetDeg(5.0) != 20.0 || refinementTargetDeg(25.0) != 26.0 ||
        refinementTargetDeg(30.0) != 31.0 || refinementTargetDeg(40.0) != kRefineTargetCapDeg)
        return fail("angle: refinement target formula changed");

    // Default gate (25 deg, target 26 deg) must mesh a round shape. The old
    // 35 deg target exceeded max_nodes (FEM_MESH_TOO_LARGE).
    const int n = 64;
    const double dx = 0.01 / (n - 1);
    const fs::path dir = root / "angle";
    fs::create_directories(dir);
    cv::Mat disc(n, n, CV_8UC3, cv::Scalar(255,255,255));
    cv::circle(disc, cv::Point(n/2, n/2), n/4, cv::Scalar(0,0,255), -1);
    cv::imwrite((dir / "disc.png").string(), disc);
    const std::string mats =
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [255,0,0], mu_r: 100.0, jz: 1.0e6 }\n";
    {
        std::ofstream c(dir / "default.yaml");
        c << "coordinate_system: cartesian\nmesh: { dx: " << dx << ", dy: " << dx << " }\nmaterials:\n" << mats
          << "boundary_conditions:\n  left: { type: dirichlet, value: 0.0 }\n  right: { type: dirichlet, value: 0.0 }\n"
          << "  bottom: { type: dirichlet, value: 0.0 }\n  top: { type: dirichlet, value: 0.0 }\n"
          << "solver:\n  engine: fem\nexport: { format: csv, async: false }\n";
    }
    FemEngine def((dir / "default.yaml").string(), (dir / "disc.png").string());
    FemEngineResult info;
    if (def.run((dir / "out_default").string(), &info) != 0)
        return fail("angle: default mesh settings failed: " + info.error);
    if (def.mesh().quality.minAngleDeg + 0.05 < 25.0)
        return fail("angle: default mesh below the 25 deg gate: " + std::to_string(def.mesh().quality.minAngleDeg));

    // Gates above the supported maximum are rejected up front.
    writeConfig(dir / "steep.yaml", dx, mats);
    {
        std::string text = readFile(dir / "steep.yaml");
        const std::string key = "min_angle_deg: 10";
        text.replace(text.find(key), key.size(), "min_angle_deg: 31");
        std::ofstream(dir / "steep.yaml") << text;
    }
    FemEngine steep((dir / "steep.yaml").string(), (dir / "disc.png").string());
    FemEngineResult sinfo;
    if (steep.run((dir / "out_steep").string(), &sinfo) == 0) return fail("angle: min_angle_deg 31 accepted");
    if (sinfo.error.find("FEM_UNSUPPORTED") == std::string::npos)
        return fail("angle: min_angle_deg 31 error lacks FEM_UNSUPPORTED: " + sinfo.error);

    // Slanted bar at 256 px: points on a constraint up to rounding used to
    // leave zero-area slivers (FEM_MESH_FAILED: non-conforming edges).
    std::vector<MaterialDesc> md = { {"air",{255,255,255},false}, {"bar",{255,0,0},false} };
    MeshBuildOptions opts; opts.minAngleDeg = 25.0;
    const double d = 0.02 / 255.0;
    opts.minSpacing = d; opts.maxSpacing = 4.0 * d;
    FemMesh m = MeshBuilder::build(slantedBarImage(256), md, d, d, opts);
    if (!m.quality.passed) return fail("angle: slanted bar 256 px rejected: " + m.quality.failureReason);
    std::cout << "mesh angle defaults: OK default minAngle=" << def.mesh().quality.minAngleDeg
              << " slanted minAngle=" << m.quality.minAngleDeg << std::endl;
    return 0;
}

// ------------------------------------------------- pixel-edge geometry
// Interfaces lie on pixel edges: a body of k pixels (not touching the domain
// boundary) covers exactly k*dx*dy, touching materials share their interface
// (no strip between them), and the material layout does not depend on the
// mesh (extra refinement points leave every material area unchanged).
static int testPixelEdgeGeometry() {
    const int n = 40;
    const double d = 0.001;
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
    for (int y = 12; y < 28; ++y) {
        for (int x = 10; x < 20; ++x) img.at<cv::Vec3b>(y,x) = cv::Vec3b(0,0,255);   // A: 10x16
        for (int x = 20; x < 27; ++x) img.at<cv::Vec3b>(y,x) = cv::Vec3b(0,255,0);   // B: 7x16, touching A
    }
    std::vector<MaterialDesc> mats = { {"air",{255,255,255},false}, {"A",{255,0,0},false}, {"B",{0,255,0},false} };
    MeshBuildOptions opts; opts.minAngleDeg = 20.0;
    auto areas = [&](const FemMesh& m) {
        std::vector<double> a(3, 0.0);
        for (const auto& t : m.triangles) if (t.material >= 0 && t.material < 3) a[t.material] += triArea(m, t);
        return a;
    };
    FemMesh m = MeshBuilder::build(img, mats, d, d, opts);
    if (!m.quality.passed) return fail("pixel-edge: mesh rejected: " + m.quality.failureReason);
    const auto a = areas(m);
    if (std::fabs(a[1] - 160*d*d) > 1e-12 || std::fabs(a[2] - 112*d*d) > 1e-12)
        return fail("pixel-edge: material areas " + std::to_string(a[1]/(d*d)) + "/" + std::to_string(a[2]/(d*d)) +
                    " px, expected 160/112");
    std::vector<Point2D> extra;
    for (int k = 0; k < 40; ++k) extra.push_back({(9.7 + 0.43*k) * d, (11.6 + 0.29*k) * d});
    FemMesh r = MeshBuilder::build(img, mats, d, d, opts, extra);
    if (!r.quality.passed) return fail("pixel-edge: refined mesh rejected: " + r.quality.failureReason);
    const auto b = areas(r);
    for (int k = 0; k < 3; ++k)
        if (std::fabs(a[k] - b[k]) > 1e-12) return fail("pixel-edge: material area changed with extra points");
    if (r.vertices.size() <= m.vertices.size()) return fail("pixel-edge: extra points not inserted");
    std::cout << "pixel-edge geometry: OK A=" << a[1]/(d*d) << " px B=" << a[2]/(d*d) << " px" << std::endl;
    return 0;
}

// ------------------------------------------------- adaptive refinement
static int testAdaptiveRefinement(const fs::path& root) {
    const int n = 64;
    const double dx = 0.02 / (n - 1);
    const fs::path dir = root / "adaptive";
    fs::create_directories(dir);
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
    for (int y = n/3; y < 2*n/3; ++y) for (int x = n/3; x < 2*n/3; ++x) img.at<cv::Vec3b>(y,x) = cv::Vec3b(0,0,255);
    for (int y = n/4; y < 3*n/4; ++y) for (int x = n/8; x < n/8 + 3; ++x) img.at<cv::Vec3b>(y,x) = cv::Vec3b(255,0,0);
    cv::imwrite((dir / "model.png").string(), img);
    writeConfig(dir / "config.yaml", dx,
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [255,0,0], mu_r: 100.0, jz: 0.0 }\n"
        "  coil: { rgb: [0,0,255], mu_r: 1.0, jz: 1.0e6 }\n",
        "    refinement: { enabled: true, max_rounds: 4, theta: 0.3, target_relative_error: 1.0e-6 }\n");
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (eng.run((dir / "out").string(), &info) != 0) return fail("adaptive: run failed: " + info.error);
    const std::string json = readFile(dir / "out" / "Mesh" / "refinement.json");
    if (json.find("\"status\":\"rounds_exhausted\"") == std::string::npos)
        return fail("adaptive: refinement stopped early (remesh failure?): " + json);
    std::vector<double> etas;
    for (size_t pos = json.find("\"eta_rel\":"); pos != std::string::npos; pos = json.find("\"eta_rel\":", pos + 1))
        etas.push_back(std::stod(json.substr(pos + 10)));
    if (etas.size() != 4) return fail("adaptive: expected 4 recorded rounds: " + json);
    for (size_t i = 1; i < etas.size(); ++i)
        if (!(etas[i] < etas[i-1])) return fail("adaptive: eta_rel did not decrease: " + json);
    if (eng.mesh().quality.minAngleDeg + 0.05 < 10.0) return fail("adaptive: refined mesh below the angle gate");
    std::cout << "adaptive refinement: OK eta_rel " << etas.front() << " -> " << etas.back()
              << " nodes=" << info.nodes << std::endl;
    return 0;
}

// ------------------------------------------------------------- forces
struct ForceRow { double fx = 0.0, fy = 0.0; };
static std::map<std::string, ForceRow> readForces(const fs::path& csv) {
    std::map<std::string, ForceRow> rows;
    std::ifstream f(csv);
    std::string line;
    std::getline(f, line); // header
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> cols;
        std::stringstream ss(line);
        for (std::string c; std::getline(ss, c, ',');) cols.push_back(c);
        if (cols.size() >= 6) rows[cols[0]] = {std::stod(cols[4]), std::stod(cols[5])};
    }
    return rows;
}

static void fillRect(cv::Mat& img, int x0, int x1, int y0, int y1, cv::Vec3b bgr) {
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) img.at<cv::Vec3b>(y,x) = bgr;
}

static int fillDisc(cv::Mat& img, int cx, int cy, int r, cv::Vec3b bgr) {
    int count = 0;
    for (int y = cy - r; y <= cy + r; ++y)
        for (int x = cx - r; x <= cx + r; ++x)
            if ((x-cx)*(x-cx) + (y-cy)*(y-cy) <= r*r) { img.at<cv::Vec3b>(y,x) = bgr; ++count; }
    return count;
}

static int runForceCase(const fs::path& dir, const cv::Mat& img, double dx, const std::string& materials,
                        std::map<std::string, ForceRow>& rows, const std::string& extraSolver = "") {
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), img);
    writeConfig(dir / "config.yaml", dx, materials, extraSolver);
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (eng.run((dir / "out").string(), &info) != 0) return fail("forces: run failed in " + dir.string() + ": " + info.error);
    rows = readForces(dir / "out" / "Forces" / "step_0001.csv");
    return 0;
}

// Amperian forces per body (own open-space field removed, mutual forces
// antisymmetrized): parallel wires against the analytic force,
// action-reaction for a magnet on iron (both bodies sum to the force on the
// pair, which is zero but for the small pull of the walls), a lone magnet
// gets no force from itself, a source-free material gets no force, and
// splitting one body into two identical materials keeps the sum
// (up to the mesh change the split causes).
static int testForces(const fs::path& root) {
    const int n = 128;
    const double L = 0.02, dx = L / (n - 1), mu0 = 4e-7 * M_PI;
    const std::string air = "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0, calc_force: true }\n";
    const cv::Vec3b red(0,0,255), blue(255,0,0), green(0,128,0), cyan(200,200,0), purple(128,0,128);
    std::map<std::string, ForceRow> f;

    // Two parallel wires, equal currents: attraction mu0 Ia Ib / (2 pi d).
    {
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        const int r = 4, d = 16;
        const int na = fillDisc(img, n/2, n/2 - d/2, r, red);
        const int nb = fillDisc(img, n/2, n/2 + d/2, r, blue);
        const double J = 1.0e8;
        std::ostringstream m;
        m << air << "  wa: { rgb: [255,0,0], mu_r: 1.0, jz: " << J << ", calc_force: true }\n"
                 << "  wb: { rgb: [0,0,255], mu_r: 1.0, jz: " << J << ", calc_force: true }\n";
        if (int rc = runForceCase(root / "force_wires", img, dx, m.str(), f)) return rc;
        const double Ia = J * na * dx * dx, Ib = J * nb * dx * dx;
        const double ref = mu0 * Ia * Ib / (2.0 * M_PI * d * dx);
        // wa is the upper wire in the image (larger y): pulled down.
        const double errA = (-f["wa"].fy - ref) / ref, errB = (f["wb"].fy - ref) / ref;
        if (std::fabs(errA) > 0.02 || std::fabs(errB) > 0.02)
            return fail("forces: wire force vs analytic " + std::to_string(errA) + ", " + std::to_string(errB));
        if (f["air"].fx != 0.0 || f["air"].fy != 0.0) return fail("forces: source-free material got a force (wires)");
        std::cout << "forces wires: OK err " << errA << ", " << errB << std::endl;
    }
    // Magnet on iron: the two rows balance, the transverse force vanishes.
    double pmIronForce = 0.0;
    {
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 60, 70, 54, 74, cyan);
        fillRect(img, 70, 80, 54, 74, green);
        const std::string m = air +
            "  pm: { rgb: [0,200,200], mu_r: 1.05, jz: 0.0, calc_force: true, magnetization: { Br: 1.0, pattern: parallel, angle: 0 } }\n"
            "  iron: { rgb: [0,128,0], mu_r: 1000.0, jz: 0.0, calc_force: true }\n";
        if (int rc = runForceCase(root / "force_pm_iron", img, dx, m, f)) return rc;
        const double scale = std::fabs(f["pm"].fx);
        pmIronForce = scale;
        const double imbalance = std::hypot(f["pm"].fx + f["iron"].fx, f["pm"].fy + f["iron"].fy) / scale;
        const double transverse = std::fabs(f["pm"].fy) / scale;
        if (!(f["pm"].fx > 0.0 && f["iron"].fx < 0.0)) return fail("forces: magnet and iron do not attract");
        if (imbalance > 0.005 || transverse > 0.03)
            return fail("forces: magnet on iron imbalance " + std::to_string(imbalance) +
                        " transverse " + std::to_string(transverse));
        if (f["air"].fx != 0.0 || f["air"].fy != 0.0) return fail("forces: source-free material got a force (pm)");
        std::cout << "forces magnet on iron: OK pm " << f["pm"].fx << " iron " << f["iron"].fx
                  << " imbalance " << imbalance << " transverse " << transverse << std::endl;
    }
    // Contact rows against the vanishing air gap (the same bodies 1 and 2 px
    // apart at 2x and 4x the pixels, extrapolated linearly to no gap).
    // A coil on iron: the coil's row is its Lorentz force (from the virtual
    // work it was 6 % high), the iron's the rest of the pair's.
    {
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 60, 70, 54, 74, red);
        fillRect(img, 70, 80, 54, 74, green);
        const std::string m = air +
            "  wa: { rgb: [255,0,0], mu_r: 1.0, jz: 3.0e7, calc_force: true }\n"
            "  iron: { rgb: [0,128,0], mu_r: 1000.0, jz: 0.0, calc_force: true }\n";
        if (int rc = runForceCase(root / "force_coil_iron", img, dx, m, f)) return rc;
        const double coilGap = 1.3601, ironGap = -1.3228; // [N/m], 4x the pixels
        const double coilErr = f["wa"].fx / coilGap - 1.0, ironErr = f["iron"].fx / ironGap - 1.0;
        if (std::fabs(coilErr) > 0.01 || std::fabs(ironErr) > 0.01)
            return fail("forces: coil on iron " + std::to_string(f["wa"].fx) + ", iron " + std::to_string(f["iron"].fx) +
                        " against the gap model " + std::to_string(coilGap) + ", " + std::to_string(ironGap));
        if (!f.count("_GROUP:wa+iron")) return fail("forces: no group row for the coil on iron");
        const auto& g = f["_GROUP:wa+iron"];
        if (std::hypot(f["wa"].fx + f["iron"].fx - g.fx, f["wa"].fy + f["iron"].fy - g.fy) > 1e-12 * std::fabs(coilGap))
            return fail("forces: coil and iron rows do not add up to the group");
        std::cout << "forces coil on iron: OK coil " << f["wa"].fx << " (" << coilErr << ") iron " << f["iron"].fx
                  << " (" << ironErr << ")" << std::endl;
    }
    // A magnet magnetised at 45 deg on the middle of an iron face: the shear
    // is small and along the magnetisation (about 2.1 N/m; the magnetised
    // bodies as joint owners of the contact gave -45, the wrong way).
    {
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 64, 70, 52, 76, cyan);
        fillRect(img, 70, 80, 40, 88, green);
        const std::string m = air +
            "  pm: { rgb: [0,200,200], mu_r: 1.05, jz: 0.0, calc_force: true, magnetization: { Br: 1.0, pattern: parallel, angle: 45 } }\n"
            "  iron: { rgb: [0,128,0], mu_r: 1000.0, jz: 0.0, calc_force: true }\n";
        if (int rc = runForceCase(root / "force_pm_tilted", img, dx, m, f)) return rc;
        if (!(f["pm"].fy > 1.1 && f["pm"].fy < 3.1))
            return fail("forces: tilted magnet on iron shear " + std::to_string(f["pm"].fy) + " (about 2.1)");
        std::cout << "forces tilted magnet on iron: OK shear " << f["pm"].fy << " (about 2.1), normal " << f["pm"].fx << std::endl;
    }
    // The same magnet alone, magnetized obliquely: no force from its own
    // field (the former evaluation gave 0.0024 here, first order in h).
    {
        cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 60, 70, 54, 74, cyan);
        const std::string m = air +
            "  pm: { rgb: [0,200,200], mu_r: 1.05, jz: 0.0, calc_force: true, magnetization: { Br: 1.0, pattern: parallel, angle: 30 } }\n";
        if (int rc = runForceCase(root / "force_pm_alone", img, dx, m, f)) return rc;
        const double rel = std::hypot(f["pm"].fx, f["pm"].fy) / pmIronForce;
        if (!(rel < 0.001)) return fail("forces: lone magnet force " + std::to_string(rel) + " of the magnet-on-iron force");
        std::cout << "forces lone magnet: OK |F| " << rel << " of the magnet-on-iron force" << std::endl;
    }
    // One iron block next to a conductor, whole and split into two
    // identical materials.
    {
        double whole[2] = {0.0, 0.0};
        for (int split = 0; split < 2; ++split) {
            cv::Mat img(n, n, CV_8UC3, cv::Scalar(255,255,255));
            fillDisc(img, 40, n/2, 4, red);
            fillRect(img, 60, 70, 54, 74, green);
            fillRect(img, 70, 80, 54, 74, split ? purple : green);
            std::string m = air + "  wa: { rgb: [255,0,0], mu_r: 1.0, jz: 3.0e7, calc_force: true }\n"
                                  "  ia: { rgb: [0,128,0], mu_r: 1000.0, jz: 0.0, calc_force: true }\n";
            if (split) m += "  ib: { rgb: [128,0,128], mu_r: 1000.0, jz: 0.0, calc_force: true }\n";
            if (int rc = runForceCase(root / (split ? "force_split" : "force_whole"), img, dx, m, f)) return rc;
            if (!split) { whole[0] = f["ia"].fx; whole[1] = f["ia"].fy; continue; }
            // The two touching halves are one body: its _GROUP row is the
            // virtual work of the pair, as the whole body's row. The split
            // adds an interface constraint, so the meshes (and fields) differ:
            // equal only to discretisation level.
            if (!f.count("_GROUP:ia+ib")) return fail("forces: no group row for the split body");
            const auto& g = f["_GROUP:ia+ib"];
            const double norm = std::hypot(whole[0], whole[1]);
            const double diff = std::hypot(g.fx - whole[0], g.fy - whole[1]) / norm;
            if (diff > 1e-2) return fail("forces: split body group differs from whole body by " + std::to_string(diff));
            // The halves' rows are the forces across a vanishing gap between
            // them; they add up to the group exactly.
            const double sum = std::hypot(f["ia"].fx + f["ib"].fx - g.fx, f["ia"].fy + f["ib"].fy - g.fy) / norm;
            if (sum > 1e-12) return fail("forces: split halves sum differs from the group by " + std::to_string(sum));
            if (!(f["ia"].fx < 0.0 && f["ib"].fx < 0.0)) return fail("forces: split halves not attracted to the conductor");
            std::cout << "forces split body: OK whole " << whole[0] << " group " << g.fx << " (diff " << diff
                      << ") halves " << f["ia"].fx << " + " << f["ib"].fx << " (vs group " << sum << ")" << std::endl;
        }
    }
    // Bodies on a wall get their virtual work like any other body (the wall
    // nodes under a body move with it), and rows are written only for
    // calc_force materials. Mirror check: iron on the A = 0 side next to a
    // wire feels half the tangential force of the doubled iron, with the
    // mirrored (opposite) wire, in the doubled domain.
    {
        const double J = 3.0e7;
        cv::Mat half(n, n, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(half, 0, 10, 54, 74, green);
        fillDisc(half, 30, 90, 4, red);
        cv::Mat twice(n, 2*n - 1, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(twice, n - 10, n + 9, 54, 74, green);
        fillDisc(twice, n - 1 + 30, 90, 4, red);
        fillDisc(twice, n - 1 - 30, 90, 4, blue);
        auto materials = [&](bool ironForce) {
            std::ostringstream m;
            m << "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
              << "  iron: { rgb: [0,128,0], mu_r: 1000.0, jz: 0.0, calc_force: " << (ironForce ? "true" : "false") << " }\n"
              << "  wa: { rgb: [255,0,0], mu_r: 1.0, jz: " << J << ", calc_force: true }\n"
              << "  wb: { rgb: [0,0,255], mu_r: 1.0, jz: " << -J << ", calc_force: true }\n";
            return m.str();
        };
        std::map<std::string, ForceRow> h, t;
        if (int rc = runForceCase(root / "force_wall_half", half, dx, materials(true), h)) return rc;
        if (int rc = runForceCase(root / "force_wall_twice", twice, dx, materials(true), t)) return rc;
        if (!h.count("iron") || !t.count("iron")) return fail("forces: no row for iron on the wall");
        const double mirror = std::fabs(h["iron"].fy - 0.5 * t["iron"].fy) / std::fabs(0.5 * t["iron"].fy);
        if (!(std::fabs(t["iron"].fy) > 0.0) || mirror > 0.02)
            return fail("forces: iron on the wall " + std::to_string(h["iron"].fy) + " vs half the doubled iron " +
                        std::to_string(0.5 * t["iron"].fy));
        // On one mesh (no refinement, whose goal follows the reported bodies)
        // the wire's row does not depend on whether the iron is reported.
        const std::string fixedMesh = "    refinement: { enabled: false }\n";
        std::map<std::string, ForceRow> marked;
        if (int rc = runForceCase(root / "force_wall_marked", half, dx, materials(true), marked, fixedMesh)) return rc;
        if (int rc = runForceCase(root / "force_wall_unmarked", half, dx, materials(false), f, fixedMesh)) return rc;
        if (f.count("air") || f.count("iron")) return fail("forces: row written for a material without calc_force");
        if (std::fabs(f["wa"].fx - marked["wa"].fx) > 1e-12 * std::fabs(marked["wa"].fx) ||
            std::fabs(f["wa"].fy - marked["wa"].fy) > 1e-12 * std::fabs(marked["wa"].fx))
            return fail("forces: the wire's row depends on whether the iron is reported");
        std::cout << "forces on a wall: OK iron fy " << h["iron"].fy << " vs half the doubled " << 0.5 * t["iron"].fy
                  << " (" << mirror << "), wire row independent of the iron's calc_force" << std::endl;
    }
    return 0;
}

// ------------------------------------------------ boundary / output review
static std::vector<std::vector<double>> readGrid(const fs::path& csv) {
    std::ifstream in(csv);
    std::vector<std::vector<double>> rows;
    for (std::string line; std::getline(in, line);) {
        std::vector<double> row;
        std::stringstream ss(line);
        for (std::string cell; std::getline(ss, cell, ',');) row.push_back(std::stod(cell));
        if (!row.empty()) rows.push_back(row);
    }
    return rows;
}

struct BoundaryCase {
    std::string leftRight = "{ type: neumann }", bottomTop = "{ type: neumann }";
    std::string left, right;       // override leftRight per side
    std::string meshExtra;         // appended inside solver.fem.mesh
    std::string solverExtra, topExtra;
};

static const double kDx = 1.0e-3;
static const char* kBoundaryMaterials =
    "  coil: { rgb: [255,0,0], mu_r: 1.0, jz: 1.0e6 }\n"
    "  iron: { rgb: [0,0,255], mu_r: 1000 }\n"
    "  air: { rgb: [255,255,255], mu_r: 1.0 }\n";

static int runBoundaryCase(const fs::path& dir, const cv::Mat& img, const BoundaryCase& bc) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), img);
    std::ofstream c(dir / "c.yaml");
    c << "coordinate_system: cartesian\nmesh: { dx: " << kDx << ", dy: " << kDx << " }\n"
      << "materials:\n" << kBoundaryMaterials << "boundary_conditions:\n"
      << "  left: " << (bc.left.empty() ? bc.leftRight : bc.left) << "\n"
      << "  right: " << (bc.right.empty() ? bc.leftRight : bc.right) << "\n"
      << "  bottom: " << bc.bottomTop << "\n  top: " << bc.bottomTop << "\n"
      << "solver:\n  engine: fem\n  fem:\n    mesh: { min_spacing: " << kDx << ", max_spacing: " << 3 * kDx
      << ", min_angle_deg: 10" << bc.meshExtra << " }\n"
      << bc.solverExtra << bc.topExtra << "export: { format: csv, async: false }\n";
    c.close();
    FemEngine eng((dir / "c.yaml").string(), (dir / "model.png").string());
    return eng.run((dir / "out").string());
}

static double maxAbs(const std::vector<std::vector<double>>& a) {
    double m = 0.0;
    for (const auto& r : a) for (double v : r) m = std::max(m, std::fabs(v));
    return m;
}

// The image shifted cyclically by s pixels towards +x (or +y, image row 0 on top).
static cv::Mat shifted(const cv::Mat& img, int s, bool alongX) {
    cv::Mat out(img.size(), img.type());
    for (int r = 0; r < img.rows; ++r)
        for (int c = 0; c < img.cols; ++c)
            out.at<cv::Vec3b>(r, c) = alongX ? img.at<cv::Vec3b>(r, (c - s + img.cols) % img.cols)
                                             : img.at<cv::Vec3b>((r + s) % img.rows, c);
    return out;
}

// Largest |B(p) - A(p - s)| relative to max|A|, with period = the pixel count;
// samples that wrapped around are multiplied by sign.
static double shiftMismatch(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b,
                            int s, double sign, bool alongX) {
    double m = 0.0;
    const int ny = (int)a.size(), nx = (int)a[0].size(), n = alongX ? nx : ny;
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            int k = (alongX ? i : j) - s;
            const double f = k < 0 ? sign : 1.0;
            if (k < 0) k += n;
            m = std::max(m, std::fabs(b[j][i] - f * (alongX ? a[j][k] : a[k][i])));
        }
    return m / maxAbs(a);
}

static double columnSpread(const std::vector<std::vector<double>>& a) {
    double m = 0.0;
    for (size_t i = 0; i < a[0].size(); ++i) {
        double lo = a[0][i], hi = a[0][i];
        for (const auto& r : a) { lo = std::min(lo, r[i]); hi = std::max(hi, r[i]); }
        m = std::max(m, hi - lo);
    }
    return m / maxAbs(a);
}

static int testBoundaryReview(const fs::path& root) {
    const int n = 64;
    const double L = (n - 1) * kDx, mu = 4.0e-7 * M_PI;
    const cv::Vec3b coil(0, 0, 255), iron(255, 0, 0); // BGR
    auto blank = [&] { return cv::Mat(n, n, CV_8UC3, cv::Scalar(255, 255, 255)); };
    // Full-height strip off centre: the solution depends on x only.
    cv::Mat strip = blank();
    fillRect(strip, 8, 20, 0, n, coil);
    const double current = 1.0e6 * 12 * kDx, centroid = 13.5 * kDx;
    const fs::path dir = root / "boundary";

    // Any negative periodic value is anti-periodic, written as int or float.
    for (const auto& v : std::vector<std::pair<std::string, double>>{
             {"1", 1.0}, {"1.0", 1.0}, {"-1", -1.0}, {"-1.0", -1.0}, {"-2", -1.0}}) {
        BoundaryCase bc;
        bc.leftRight = "{ type: periodic, value: " + v.first + " }";
        if (v.second > 0) bc.bottomTop = "{ type: dirichlet, value: 0.0 }";
        if (runBoundaryCase(dir / "value", strip, bc) != 0) return fail("periodic value " + v.first + " rejected");
        const auto A = readGrid(dir / "value" / "out" / "Az" / "step_0001.csv");
        // The strip does not wrap, so the shift also holds for anti-periodic.
        if (runBoundaryCase(dir / "value", shifted(strip, 40, true), bc) != 0)
            return fail("periodic value " + v.first + " rejected when shifted");
        const auto B = readGrid(dir / "value" / "out" / "Az" / "step_0001.csv");
        const double miss = shiftMismatch(A, B, 40, v.second, true);
        if (miss > 2e-2) return fail("periodic value " + v.first + ": shift mismatch " + std::to_string(miss));
    }
    // Anti-periodic: no gauge pin. A(0) = mu I (L/2 - centroid) / 2.
    {
        BoundaryCase bc;
        bc.leftRight = "{ type: periodic, value: -1 }";
        if (runBoundaryCase(dir / "anti", strip, bc) != 0) return fail("anti-periodic run failed");
        const auto A = readGrid(dir / "anti" / "out" / "Az" / "step_0001.csv");
        // Period n*dx: A at x = -dx/2 is mu I (P/2 - d) / 2, d from that side,
        // and A is linear in x outside the strip.
        const double P = n * kDx, side = mu * current * (P / 2 - (centroid + kDx / 2)) / 2;
        const double exact = side + mu * current / 2 * (kDx / 2), got = A[n / 2][0];
        if (std::fabs(got / exact - 1.0) > 0.01 || columnSpread(A) > 0.01)
            return fail("anti-periodic: A(0)/exact " + std::to_string(got / exact) +
                        ", y-variation " + std::to_string(columnSpread(A)));
    }
    // Robin with alpha != 0 fixes the level too: A(0) = beta mu I / alpha.
    {
        BoundaryCase bc;
        bc.left = "{ type: robin, alpha: 100.0, beta: 1.0, gamma: 0.0 }";
        bc.right = "{ type: neumann }";
        if (runBoundaryCase(dir / "robin", strip, bc) != 0) return fail("robin run failed");
        const auto A = readGrid(dir / "robin" / "out" / "Az" / "step_0001.csv");
        const double exact = mu * current / 100.0;
        if (std::fabs(A[n / 2][0] / exact - 1.0) > 0.01 || columnSpread(A) > 0.01)
            return fail("robin: A(0)/exact " + std::to_string(A[n / 2][0] / exact));
    }
    // Different materials on the two sides: every node still has its partner.
    {
        cv::Mat img = blank();
        fillRect(img, 0, 6, 13, 42, iron);
        fillRect(img, 30, 40, 20, 45, coil);
        for (int pass = 0; pass < 3; ++pass) {
            BoundaryCase bc;
            const bool alongX = pass != 1;
            const std::string per = std::string("{ type: periodic, value: ") + (pass == 2 ? "-1" : "1") + " }";
            const std::string dirichlet = "{ type: dirichlet, value: 0.0 }";
            bc.leftRight = alongX ? per : dirichlet;
            bc.bottomTop = alongX ? dirichlet : per;
            cv::Mat model = img;
            if (!alongX) cv::rotate(img, model, cv::ROTATE_90_CLOCKWISE);
            if (pass == 2) bc.solverExtra = "    refinement: { enabled: true, max_rounds: 3 }\n";
            if (runBoundaryCase(dir / "pair", model, bc) != 0) return fail("periodic pairing run failed");
            const auto A = readGrid(dir / "pair" / "out" / "Az" / "step_0001.csv");
            // Nothing wraps for a shift of 20 along x (the rotated model's y).
            if (runBoundaryCase(dir / "pair", shifted(model, 20, alongX), bc) != 0)
                return fail("periodic pairing shifted run failed");
            const auto B = readGrid(dir / "pair" / "out" / "Az" / "step_0001.csv");
            const double miss = shiftMismatch(A, B, 20, pass == 2 ? -1.0 : 1.0, alongX);
            std::cout << "  periodic shift pass " << pass << " mismatch " << miss << std::endl;
            if (miss > 2e-2) return fail("periodic pairing pass " + std::to_string(pass) + ": " + std::to_string(miss));
        }
    }
    // Non-finite settings are rejected before solving.
    for (const auto& s : std::vector<BoundaryCase>{
             {"{ type: neumann }", "{ type: dirichlet, value: 0.0 }", "", "", "", "", "nonlinear_solver: { tolerance: .inf }\n"},
             {"{ type: neumann }", "{ type: dirichlet, value: 0.0 }", "", "", "", "", "nonlinear_solver: { tolerance: .nan }\n"},
             {"{ type: neumann }", "{ type: dirichlet, value: 0.0 }", "", "", ", boundary_tolerance: -.inf", "", ""},
             {"{ type: neumann }", "{ type: dirichlet, value: 0.0 }", "", "", ", max_growth_ratio: .nan", "", ""},
             {"{ type: neumann }", "{ type: dirichlet, value: 0.0 }", "", "", "", "    refinement: { theta: .nan }\n", ""},
             {"{ type: periodic, value: .nan }", "{ type: dirichlet, value: 0.0 }", "", "", "", "", ""}}) {
        if (runBoundaryCase(dir / "nonfinite", strip, s) == 0) return fail("a non-finite setting was accepted");
    }
    const std::string zero = "{ type: dirichlet, value: 0.0 }";
    // A conductor on the domain edge is not rescaled: its half cells lie outside.
    {
        cv::Mat img = blank();
        fillRect(img, 0, 4, 20, 44, coil);
        BoundaryCase bc;
        bc.leftRight = bc.bottomTop = zero;
        if (runBoundaryCase(dir / "edge", img, bc) != 0) return fail("edge conductor run failed");
        const double jmax = maxAbs(readGrid(dir / "edge" / "out" / "Jz" / "step_0001.csv"));
        if (std::fabs(jmax / 1.0e6 - 1.0) > 1e-9) return fail("edge conductor Jz scaled: " + std::to_string(jmax));
    }
    // Where simplification loses area, the exported Jz is the rescaled density
    // that was solved, so it still integrates to the pixel current.
    {
        cv::Mat img = blank();
        const int pixels = fillDisc(img, n / 2, n / 2, 8, coil);
        BoundaryCase bc;
        bc.leftRight = bc.bottomTop = zero;
        bc.meshExtra = ", boundary_tolerance: 2.5e-3";
        if (runBoundaryCase(dir / "scaled", img, bc) != 0) return fail("scaled conductor run failed");
        const auto J = readGrid(dir / "scaled" / "out" / "Jz" / "step_0001.csv");
        double total = 0.0;
        for (const auto& r : J) for (double v : r) total += v;
        const double ratio = total / (1.0e6 * pixels);
        std::cout << "  scaled conductor: Jz max/jz " << maxAbs(J) / 1.0e6 << ", integral ratio " << ratio << std::endl;
        if (maxAbs(J) < 1.05e6) return fail("fixture did not engage the current scale");
        if (std::fabs(ratio - 1.0) > 0.05) return fail("exported Jz does not match the assembled current");

        // An output that cannot be written is an error, not a partial success.
        for (const char* name : {"Energy.txt", "Forces/step_0001.csv"}) {
            const fs::path blocked = dir / "blocked";
            fs::remove_all(blocked);
            fs::create_directories(blocked / "out" / name);
            FemEngine eng((dir / "scaled" / "c.yaml").string(), (dir / "scaled" / "model.png").string());
            if (eng.run((blocked / "out").string()) == 0) return fail(std::string("unwritable ") + name + " reported success");
        }
    }
    return 0;
}

// One config per case; returns run()'s code and, optionally, what went to stderr.
static int runCase(const fs::path& dir, const cv::Mat& img, const std::string& yaml, std::string* log = nullptr) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), img);
    std::ofstream(dir / "c.yaml") << yaml;
    std::ostringstream captured;
    std::streambuf* old = std::cerr.rdbuf(captured.rdbuf());
    FemEngine eng((dir / "c.yaml").string(), (dir / "model.png").string());
    const int rc = eng.run((dir / "out").string());
    std::cerr.rdbuf(old);
    if (log) *log = captured.str();
    return rc;
}

static std::string yamlCase(const std::string& materials, const std::string& left, const std::string& right,
                            const std::string& bottomTop, double maxSpacing, const std::string& extra = "",
                            const std::string& format = "csv") {
    std::ostringstream c;
    c << "coordinate_system: cartesian\nmesh: { dx: " << kDx << ", dy: " << kDx << " }\nmaterials:\n" << materials
      << "boundary_conditions:\n  left: " << left << "\n  right: " << right << "\n  bottom: " << bottomTop
      << "\n  top: " << bottomTop << "\nsolver:\n  engine: fem\n  fem:\n    mesh: { min_spacing: " << kDx
      << ", max_spacing: " << maxSpacing << ", min_angle_deg: 10 }\n"
      << extra << "export: { format: " << format << ", async: false }\n";
    return c.str();
}

// Largest |A - value*x/L| over the lattice, relative to value.
static double linearFieldError(const std::vector<std::vector<double>>& a, double value) {
    double m = 0.0;
    for (const auto& r : a)
        for (size_t i = 0; i < r.size(); ++i)
            m = std::max(m, std::fabs(r[i] - value * (double)i / (double)(r.size() - 1)));
    return m / std::fabs(value);
}

static int testSecondReview(const fs::path& root) {
    const fs::path dir = root / "review2";
    const std::string zero = "{ type: dirichlet, value: 0.0 }", neumann = "{ type: neumann }",
                      periodic = "{ type: periodic }";
    const std::string air = "  air: { rgb: [255,255,255], mu_r: 1.0 }\n";
    const cv::Mat small(32, 32, CV_8UC3, cv::Scalar(255, 255, 255));
    std::string log;

    // Above 30000 free nodes the linear solve is AMG; it has to converge by
    // itself, not only through the SparseLU fallback.
    {
        const int n = 200;
        cv::Mat blank(n, n, CV_8UC3, cv::Scalar(255, 255, 255));
        if (runCase(dir / "amg_linear", blank,
                    yamlCase(air, zero, "{ type: dirichlet, value: 1.0 }", neumann, kDx), &log) != 0)
            return fail("amg: run failed: " + log);
        if (log.find("AMG did not converge") != std::string::npos) return fail("amg: fell back to SparseLU");
        const double e = linearFieldError(readGrid(dir / "amg_linear" / "out" / "Az" / "step_0001.csv"), 1.0);
        std::cout << "  amg linear field error " << e << std::endl;
        if (!(e < 1e-6)) return fail("amg: wrong solution " + std::to_string(e));

        cv::Mat img = blank.clone();
        fillRect(img, 20, 60, 70, 130, cv::Vec3b(0, 0, 255));
        fillRect(img, 100, 160, 40, 160, cv::Vec3b(255, 0, 0));
        if (runCase(dir / "amg_periodic", img, yamlCase(kBoundaryMaterials, periodic, periodic, zero, kDx), &log) != 0)
            return fail("amg periodic: run failed: " + log);
        if (log.find("AMG did not converge") != std::string::npos) return fail("amg periodic: fell back to SparseLU");
        const auto A = readGrid(dir / "amg_periodic" / "out" / "Az" / "step_0001.csv");
        if (runCase(dir / "amg_periodic", shifted(img, 90, true),
                    yamlCase(kBoundaryMaterials, periodic, periodic, zero, kDx), &log) != 0)
            return fail("amg periodic: shifted run failed: " + log);
        const double m = shiftMismatch(A, readGrid(dir / "amg_periodic" / "out" / "Az" / "step_0001.csv"), 90, 1.0, true);
        std::cout << "  amg periodic shift mismatch " << m << std::endl;
        if (!(m < 5e-3)) return fail("amg periodic: shift mismatch " + std::to_string(m));
    }
    // B-H material with no source, driven by a Dirichlet value small enough
    // that the unsolved residual is below the tolerance as an absolute number.
    // 1.0e-1 is deep in saturation (B about 3 T). The curve is the FDM's PCHIP
    // curve, nonlinear at every B, so the tolerance bounds the field error.
    for (const char* value : {"1.0e-1", "1.0e-2", "1.0e-12", "1.0e-14"}) {
        const std::string iron = "  air: { rgb: [255,255,255], B-H: [[100,1000,10000],[0.5,1.2,1.6]] }\n";
        if (runCase(dir / "bh_dirichlet", small,
                    yamlCase(iron, zero, std::string("{ type: dirichlet, value: ") + value + " }", neumann, 3 * kDx,
                             "nonlinear_solver: { enabled: true, tolerance: 1.0e-8 }\n"), &log) != 0)
            return fail(std::string("dirichlet-driven B-H failed at ") + value + ": " + log);
        const double e = linearFieldError(readGrid(dir / "bh_dirichlet" / "out" / "Az" / "step_0001.csv"),
                                          std::stod(value));
        if (!(e < 1e-3)) return fail(std::string("dirichlet-driven B-H left unsolved at ") + value);
    }
    // periodic on one side only is a setting error.
    if (runCase(dir / "one_left", small, yamlCase(air, periodic, zero, zero, 3 * kDx)) == 0)
        return fail("periodic on the left side only accepted");
    if (runCase(dir / "one_right", small, yamlCase(air, zero, periodic, zero, 3 * kDx)) == 0)
        return fail("periodic on the right side only accepted");
    // Unusable flux-linkage coordinates give nan, not an out-of-range cast.
    {
        const std::string paths =
            "flux_linkage:\n"
            "  - { name: huge, start: [1.0e300, 0.0], end: [0.0, 0.0] }\n"
            "  - { name: nonfinite, start: [.nan, 0.0], end: [.inf, 0.0] }\n"
            "  - { name: good, start: [0.0, 0.01], end: [0.031, 0.01] }\n";
        if (runCase(dir / "flux", small,
                    yamlCase(air, zero, "{ type: dirichlet, value: 1.0 }", neumann, 3 * kDx, paths), &log) != 0)
            return fail("flux: run failed: " + log);
        const std::string csv = readFile(dir / "flux" / "out" / "FluxLinkage" / "flux_linkage.csv");
        std::istringstream lines(csv);
        std::string header, row;
        std::getline(lines, header);
        std::getline(lines, row);
        std::vector<std::string> cells;
        std::istringstream cellStream(row);
        for (std::string cell; std::getline(cellStream, cell, ',');) cells.push_back(cell);
        if (cells.size() < 4 || cells[1].find("nan") == std::string::npos || cells[2].find("nan") == std::string::npos
            || !(std::fabs(std::stod(cells[3]) - 1.0) < 1e-6))
            return fail("flux: unexpected values: " + csv);
    }
    // An unknown export.format writes both formats, as the FDM does.
    {
        if (runCase(dir / "format", small, yamlCase(air, zero, zero, zero, 3 * kDx, "", "cvs"), &log) != 0)
            return fail("format: run failed: " + log);
        if (!fs::exists(dir / "format" / "out" / "Az" / "step_0001.csv")
            || !fs::exists(dir / "format" / "out" / "Az" / "step_0001.tiff"))
            return fail("format: field files missing");
        if (log.find("unknown export.format") == std::string::npos) return fail("format: no warning");
    }
    return 0;
}

// Third review: periodic seam forces, 1 px features, currents without a return
// path and settings that were silently ignored.
static int testThirdReview(const fs::path& root) {
    const fs::path dir = root / "review3";
    const std::string zero = "{ type: dirichlet, value: 0.0 }", neumann = "{ type: neumann }",
                      periodic = "{ type: periodic }", anti = "{ type: periodic, value: -1 }";
    const cv::Vec3b coil(0, 0, 255), iron(255, 0, 0), back(0, 255, 0); // BGR
    auto blank = [](int n) { return cv::Mat(n, n, CV_8UC3, cv::Scalar(255, 255, 255)); };
    const std::string materials =
        "  coil: { rgb: [255,0,0], mu_r: 1.0, jz: 1.0e6 }\n"
        "  back: { rgb: [0,255,0], mu_r: 1.0, jz: -1.0e6 }\n"
        "  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n"
        "  air: { rgb: [255,255,255], mu_r: 1.0 }\n";
    std::string log;

    // The force on a body does not depend on where the periodic seam is.
    for (const std::string& side : {periodic, anti}) {
        const int n = 64;
        cv::Mat img = blank(n);
        fillRect(img, 10, 18, 24, 40, iron);
        fillRect(img, 26, 32, 24, 40, coil);
        double reference = 0.0;
        for (int s : {0, 50, 54}) { // 50: iron straddles the seam; 54: just past it
            if (runCase(dir / "seam", shifted(img, s, true), yamlCase(materials, side, side, zero, 3 * kDx), &log) != 0)
                return fail("seam: run failed: " + log);
            // The coil (columns 26..31) must not wrap, for the anti-periodic case.
            const double fx = readForces(dir / "seam" / "out" / "Forces" / "step_0001.csv").at("iron").fx;
            std::cout << "  seam " << side << " shift " << s << " fx " << fx << std::endl;
            if (s == 0) reference = fx;
            else if (!(std::fabs(fx / reference - 1.0) < 0.05))
                return fail("seam: force " + std::to_string(fx) + " vs " + std::to_string(reference));
        }
    }

    // 1 px conductors keep their current: on the domain edge with default
    // settings, and inside with a tolerance above the pixel size.
    for (const bool onEdge : {true, false}) {
        const int n = 48, column = onEdge ? 0 : 20, pixels = 24;
        cv::Mat img = blank(n);
        fillRect(img, column, column + 1, 12, 12 + pixels, coil);
        std::string yaml = yamlCase(materials, zero, zero, zero, 3 * kDx);
        if (!onEdge) yaml.replace(yaml.find("min_angle_deg: 10"), 17, "min_angle_deg: 10, boundary_tolerance: 2.5e-3");
        if (runCase(dir / "thin", img, yaml, &log) != 0) return fail("thin: run failed: " + log);
        double total = 0.0;
        for (const auto& r : readGrid(dir / "thin" / "out" / "Jz" / "step_0001.csv")) for (double v : r) total += v;
        const double ratio = total / (1.0e6 * pixels);
        if (!(std::fabs(ratio - 1.0) < 0.05))
            return fail(std::string("thin: current lost ") + (onEdge ? "on the edge " : "inside ") + std::to_string(ratio));
    }
    // A region that a coarse tolerance would erase is an error, not a silent loss.
    {
        cv::Mat img = blank(48);
        fillRect(img, 20, 22, 20, 22, coil);
        std::string yaml = yamlCase(materials, zero, zero, zero, 3 * kDx);
        yaml.replace(yaml.find("min_angle_deg: 10"), 17, "min_angle_deg: 10, boundary_tolerance: 5.0e-3");
        if (runCase(dir / "lost", img, yaml, &log) == 0 || log.find("has no area in the mesh") == std::string::npos)
            return fail("lost region accepted: " + log);
    }
    // Pixel noise: every 4-connected region survives the default settings.
    {
        cv::Mat img = blank(48);
        cv::RNG rng(7);
        const cv::Vec3b colours[4] = {coil, back, iron, {255, 255, 255}};
        for (int r = 4; r < 44; ++r)
            for (int c = 4; c < 44; ++c) img.at<cv::Vec3b>(r, c) = colours[rng.uniform(0, 4)];
        std::string yaml = yamlCase(materials, zero, zero, zero, 3 * kDx);
        yaml.replace(yaml.find("calc_force: true"), 16, "calc_force: false");
        if (runCase(dir / "noise", img, yaml, &log) != 0) return fail("noise image rejected: " + log);
    }

    // A net current needs a boundary that fixes the level of A.
    {
        cv::Mat single = blank(48), balanced = blank(48);
        fillRect(single, 10, 16, 20, 30, coil);
        fillRect(balanced, 10, 16, 20, 30, coil);
        fillRect(balanced, 30, 36, 20, 30, back);
        for (const std::string& sides : {neumann, periodic}) {
            if (runCase(dir / "net", single, yamlCase(materials, sides, sides, sides, 3 * kDx), &log) == 0
                || log.find("no return path") == std::string::npos)
                return fail("net current without return accepted: " + sides + " " + log);
            if (runCase(dir / "net", balanced, yamlCase(materials, sides, sides, sides, 3 * kDx), &log) != 0)
                return fail("balanced currents rejected: " + sides + " " + log);
        }
        if (runCase(dir / "net", single, yamlCase(materials, anti, anti, neumann, 3 * kDx), &log) != 0)
            return fail("anti-periodic net current rejected: " + log);
    }

    // Settings the FEM ignores are reported; a wrong type is an error, not a throw.
    {
        const std::string smooth = "  air: { rgb: [255,255,255], mu_r: 1.0, anti_aliasing: true }\n";
        std::string yaml = yamlCase(smooth, zero, zero, zero, 3 * kDx);
        yaml.replace(yaml.find("min_angle_deg: 10"), 17, "min_angle_deg: 10, boundary_attraction: 0.6");
        if (runCase(dir / "ignored", blank(32), yaml, &log) != 0) return fail("ignored settings rejected: " + log);
        // anti_aliasing is applied as in the FDM (fem_model_test), not ignored.
        if (log.find("anti_aliasing") != std::string::npos || log.find("boundary_attraction has no effect") == std::string::npos)
            return fail("ignored settings not reported: " + log);
        yaml.replace(yaml.find("boundary_attraction: 0.6"), 24, "max_nodes: many");
        if (runCase(dir / "type", blank(32), yaml, &log) != 1 || log.find("invalid configuration value") == std::string::npos)
            return fail("wrong type not reported: " + log);
    }
    return 0;
}

// ---------------------------------------------------------------- review 4
// Numeric boundary settings accept expressions (as the FDM model reads them),
// Robin parameters take the FDM defaults, and an error thrown inside a step
// ends the run with a report.
static int testFourthReview(const fs::path& root) {
    const fs::path dir = root / "review4";
    const int n = 32;
    cv::Mat img(n, n, CV_8UC3, cv::Scalar(255, 255, 255));
    fillRect(img, 10, 16, 10, 22, cv::Vec3b(0, 0, 255));   // coil
    fillRect(img, 18, 24, 8, 24, cv::Vec3b(255, 0, 0));    // iron
    auto az = [&](const BoundaryCase& bc, std::vector<std::vector<double>>& grid) {
        if (runBoundaryCase(dir, img, bc) != 0) return false;
        grid = readGrid(dir / "out" / "Az" / "step_0001.csv");
        return !grid.empty();
    };
    auto same = [](const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
        if (a.size() != b.size()) return false;
        double d = 0.0, m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].size() != b[i].size()) return false;
            for (size_t j = 0; j < a[i].size(); ++j) {
                if (std::isfinite(a[i][j]) != std::isfinite(b[i][j])) return false;
                if (!std::isfinite(a[i][j])) continue;
                d = std::max(d, std::fabs(a[i][j] - b[i][j])); m = std::max(m, std::fabs(a[i][j]));
            }
        }
        return d <= 1e-12 * std::max(m, 1e-30);
    };
    std::vector<std::vector<double>> plain, expr;
    BoundaryCase bc;
    bc.left = "{ type: dirichlet, value: 0.002 }";
    bc.right = "{ type: robin, alpha: 0, beta: 0.5, gamma: 1.0e-3 }";
    if (!az(bc, plain)) return fail("review4: numeric boundary run failed");
    bc.left = "{ type: dirichlet, value: 1e-3*2 }";
    bc.right = "{ type: robin, alpha: 0, beta: 1/2, gamma: 2*0.5e-3 }";
    if (!az(bc, expr)) return fail("review4: expression boundary run failed");
    if (!same(plain, expr)) return fail("review4: boundary expressions differ from their values");
    // Robin defaults: a missing gamma is 0 (as in the FDM), not an error.
    bc.left = "{ type: dirichlet, value: 0 }";
    bc.right = "{ type: robin, alpha: 0, beta: 1, gamma: 0 }";
    if (!az(bc, plain)) return fail("review4: full robin run failed");
    bc.right = "{ type: robin, alpha: 0, beta: 1 }";
    if (!az(bc, expr)) return fail("review4: robin without gamma rejected");
    if (!same(plain, expr)) return fail("review4: robin default gamma is not 0");
    // A jz array shorter than the sweep: the step that runs past it fails with
    // a report, also with parallel chunks.
    for (int chunks : {1, 2}) {
        const fs::path tdir = dir / ("steps" + std::to_string(chunks));
        fs::remove_all(tdir);
        fs::create_directories(tdir);
        cv::imwrite((tdir / "model.png").string(), img);
        std::ofstream c(tdir / "c.yaml");
        c << "coordinate_system: cartesian\nmesh: { dx: " << kDx << ", dy: " << kDx << " }\n"
          << "materials:\n  coil: { rgb: [255,0,0], mu_r: 1.0, jz: [1.0e6, 2.0e6] }\n"
          << "  iron: { rgb: [0,0,255], mu_r: 1000 }\n  air: { rgb: [255,255,255], mu_r: 1.0 }\n"
          << "boundary_conditions:\n  left: { type: dirichlet }\n  right: { type: dirichlet }\n"
          << "  bottom: { type: dirichlet }\n  top: { type: dirichlet }\n"
          << "transient: { enabled: true, enable_sliding: false, total_steps: 4, parallel_chunks: " << chunks << " }\n"
          << "solver:\n  engine: fem\n  fem:\n    mesh: { min_spacing: " << kDx << ", max_spacing: " << 3 * kDx << " }\n"
          << "export: { format: csv, async: false }\n";
        c.close();
        FemEngine eng((tdir / "c.yaml").string(), (tdir / "model.png").string());
        FemEngineResult info;
        int rc = 0;
        try { rc = eng.run((tdir / "out").string(), &info); }
        catch (const std::exception& e) { return fail(std::string("review4: step error escaped run(): ") + e.what()); }
        const std::string report = readFile(tdir / "out" / "fem_report.json");
        if (rc == 0 || report.find("\"solve_failed\"") == std::string::npos ||
            report.find("out of range for the Jz array") == std::string::npos)
            return fail("review4: step failure not reported (chunks " + std::to_string(chunks) + "): " + report);
    }
    return 0;
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() / "omfdm_fem_review_fixes";
        fs::remove_all(root);
        fs::create_directories(root);
        if (int r = testCoverage()) return r;
        if (int r = testImplicitAirMesh()) return r;
        if (int r = testImplicitAirEngine(root)) return r;
        if (int r = testBHValidation(root)) return r;
        if (int r = testRefinementRollback(root)) return r;
        if (int r = testNonlinearOptions(root)) return r;
        if (int r = testMeshAngleDefaults(root)) return r;
        if (int r = testPixelEdgeGeometry()) return r;
        if (int r = testAdaptiveRefinement(root)) return r;
        if (int r = testForces(root)) return r;
        if (int r = testBoundaryReview(root)) return r;
        if (int r = testSecondReview(root)) return r;
        if (int r = testThirdReview(root)) return r;
        if (int r = testFourthReview(root)) return r;
        std::cout << "All fem_review_fixes checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}
