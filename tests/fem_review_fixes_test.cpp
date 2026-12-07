// Regression tests for the PR #9 prbot review findings (head 9277dfc):
//   #1 mesh coverage area (factor 2, deficit and excess detection)
//   #2 implicit air (unconfigured RGB must not alias material 0)
//   #3 B-H table origin / reluctivity validation
//   #4 adaptive remesh failure rolls back to the previous valid mesh
//   #6 solve() keeps the caller's initial guess (adaptive warm start)
//   #7 nonlinear options: jacobian validation, residual-decreasing Picard
//      fallback with `relaxation` after Newton line-search failure
#include "FemEngine.h"
#include "FemMesh.h"

#include <opencv2/opencv.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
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
    FemEngine bad((dir / "remanent.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (bad.run((dir / "out_bad").string(), &info) == 0) return fail("bh: remanent table accepted by run()");
    if (info.error.find("FEM_UNSUPPORTED") == std::string::npos)
        return fail("bh: remanent table error lacks FEM_UNSUPPORTED: " + info.error);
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
    // saturation). The fallback then takes a Picard step of length
    // `relaxation`, accepted only if it reduces the residual.
    const std::string milder =
        "  air: { rgb: [255,255,255], mu_r: 1.0, jz: 0.0 }\n"
        "  iron: { rgb: [0,0,255], jz: 1.0e6, B-H: [[0,100,300,1000,5000,20000],[0,0.6,1.1,1.4,1.7,1.9]] }\n";
    writeConfig(dir / "picard.yaml", dx, milder, "",
        "nonlinear_solver: { enabled: true, tolerance: 1.0e-6, max_iterations: 50, relaxation: 0.2,"
        " line_search_max_trials: 1 }\n");
    FemEngine pic((dir / "picard.yaml").string(), (dir / "model.png").string());
    pic.run((dir / "out_picard").string());
    if (pic.picardFallbacks() < 1) return fail("nonlinear: Picard fallback never used");
    if (!(pic.residual() < 1.0)) return fail("nonlinear: accepted Picard step did not reduce the residual");
    if (!pic.solution().allFinite()) return fail("nonlinear: non-finite state after Picard fallback");

    // A Picard step that would increase the residual is rejected: exit 2 and
    // the state is the last accepted one (here the zero initial guess).
    writeConfig(dir / "picard_reject.yaml", dx, mats, "",
        "nonlinear_solver: { enabled: true, max_iterations: 50, relaxation: 0.02, line_search_max_trials: 1 }\n");
    FemEngine rej((dir / "picard_reject.yaml").string(), (dir / "model.png").string());
    const int rrc = rej.run((dir / "out_picard_reject").string());
    if (rrc != 2 || rej.converged()) return fail("nonlinear: failed fallback should exit 2, got " + std::to_string(rrc));
    if (rej.picardFallbacks() != 0) return fail("nonlinear: residual-increasing Picard step was accepted");
    if (std::fabs(rej.residual() - 1.0) > 1e-12 || rej.solution().cwiseAbs().maxCoeff() > 0.0)
        return fail("nonlinear: rejected fallback did not restore the last accepted state");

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
              << " picardFallbacks=" << pic.picardFallbacks() << std::endl;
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
        std::cout << "All fem_review_fixes checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}
