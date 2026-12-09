// FEM engine on the FDM configuration model: user variables, jz formulas,
// permeability laws, magnets from a B-H curve with remanence and the
// magnetization patterns are read through the FDM model, so a configuration
// means the same in both engines. Each check compares two FEM runs that the
// model must make identical (or the FEM against an analytic value).
#include "FemEngine.h"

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

struct ForceRow { double fx = 0.0, fy = 0.0; };

static std::map<std::string, ForceRow> readForces(const fs::path& csv) {
    std::map<std::string, ForceRow> rows;
    std::ifstream f(csv);
    std::string line;
    std::getline(f, line);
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
    for (int y = y0; y < y1; ++y) for (int x = x0; x < x1; ++x) img.at<cv::Vec3b>(y, x) = bgr;
}

static const int kN = 64;
static const double kDx = 0.02 / (kN - 1);

// Runs the FEM on img with the given materials (and extra top-level YAML)
// and returns the force rows.
static int runCase(const fs::path& dir, const cv::Mat& img, const std::string& materials,
                   const std::string& extraTop, std::map<std::string, ForceRow>& rows) {
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), img);
    {
        std::ofstream c(dir / "config.yaml");
        c << "coordinate_system: cartesian\n";
        c << "mesh: { dx: " << kDx << ", dy: " << kDx << " }\n";
        c << extraTop;
        c << "materials:\n" << materials;
        c << "boundary_conditions:\n";
        c << "  left: { type: dirichlet, value: 0.0 }\n  right: { type: dirichlet, value: 0.0 }\n";
        c << "  bottom: { type: dirichlet, value: 0.0 }\n  top: { type: dirichlet, value: 0.0 }\n";
        c << "solver:\n  engine: fem\n";
        c << "nonlinear_solver: { enabled: true, max_iterations: 100 }\n";
        c << "export: { format: csv, async: false }\n";
    }
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (eng.run((dir / "out").string(), &info) != 0) return fail("run failed in " + dir.string() + ": " + info.error);
    rows = readForces(dir / "out" / "Forces" / "step_0001.csv");
    return 0;
}

static bool close(const ForceRow& a, const ForceRow& b, double rel) {
    const double scale = std::max(std::hypot(a.fx, a.fy), 1e-12);
    return std::hypot(a.fx - b.fx, a.fy - b.fy) <= rel * scale;
}

static std::string show(const ForceRow& r) {
    std::ostringstream os; os << "(" << r.fx << ", " << r.fy << ")"; return os.str();
}

// A coil pair with jz "$I/$A" (variables, area of the material) and the same
// current density written out.
static int testJzFormula(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 30, 38, 24, 40, cv::Vec3b(0,0,255));
    fillRect(img, 46, 54, 24, 40, cv::Vec3b(0,128,255));
    fillRect(img, 6, 16, 8, 56, cv::Vec3b(255,0,0));
    const std::string iron = "  iron: { rgb: [0,0,255], mu_r: 500, calc_force: true }\n";
    const int pixels = 8 * 16;
    const double I = 1500.0, J = I / (pixels * kDx * kDx);
    std::map<std::string, ForceRow> a, b;
    if (int rc = runCase(root / "jz_formula", img,
            "  c1: { rgb: [255,0,0], jz: \"$I/$A\", calc_force: true }\n"
            "  c2: { rgb: [255,128,0], jz: \"-$I/$A\", calc_force: true }\n" + iron,
            "variables:\n  I: 1500\n", a)) return rc;
    std::ostringstream m;
    m.precision(17);
    m << "  c1: { rgb: [255,0,0], jz: " << J << ", calc_force: true }\n"
      << "  c2: { rgb: [255,128,0], jz: " << -J << ", calc_force: true }\n" << iron;
    if (int rc = runCase(root / "jz_number", img, m.str(), "", b)) return rc;
    // 1e-5: the configuration holds dx to 6 digits, J above the exact one.
    for (const char* k : {"c1", "c2", "iron"})
        if (!close(a[k], b[k], 1e-5)) return fail(std::string("jz formula: ") + k + " " + show(a[k]) + " vs " + show(b[k]));
    if (!(std::fabs(a["c1"].fx) > 0.0)) return fail("jz formula: no force on the coil");
    std::cout << "jz formula ($I/$A): OK c1 " << show(a["c1"]) << std::endl;
    return 0;
}

// mu_r without $H is a constant; a demagnetization B-H curve is the magnet
// with that remanence and recoil permeability.
static int testPermeabilityAndMagnets(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 30, 38, 24, 40, cv::Vec3b(0,200,0));
    fillRect(img, 6, 16, 8, 56, cv::Vec3b(255,0,0));
    std::map<std::string, ForceRow> a, b, c, d;
    if (int rc = runCase(root / "demag", img,
            "  pm: { rgb: [0,200,0], B-H: [[-900000,0],[0,1.2]], calc_force: true }\n"
            "  iron: { rgb: [0,0,255], mu_r: \"10*50\", calc_force: true }\n", "", a)) return rc;
    std::ostringstream m;
    m.precision(17);
    m << "  pm: { rgb: [0,200,0], mu_r: " << 1.2 / (4e-7 * M_PI * 900000.0)
      << ", magnetization: { Br: 1.2, angle: 0 }, calc_force: true }\n"
      << "  iron: { rgb: [0,0,255], mu_r: 500, calc_force: true }\n";
    if (int rc = runCase(root / "parallel", img, m.str(), "", b)) return rc;
    for (const char* k : {"pm", "iron"})
        if (!close(a[k], b[k], 1e-6)) return fail(std::string("demag magnet: ") + k + " " + show(a[k]) + " vs " + show(b[k]));
    if (!(a["pm"].fx < 0.0 && a["iron"].fx > 0.0)) return fail("demag magnet: magnet and iron do not attract");
    // Saturating iron given as mu_r($H) and as the same law in a B-H formula.
    if (int rc = runCase(root / "mu_formula", img,
            "  pm: { rgb: [0,200,0], mu_r: 1.05, magnetization: { Br: 1.2, angle: 0 }, calc_force: true }\n"
            "  iron: { rgb: [0,0,255], mu_r: \"1 + 2000/(1 + $H/2000)\", calc_force: true }\n", "", c)) return rc;
    if (int rc = runCase(root / "bh_formula", img,
            "  pm: { rgb: [0,200,0], mu_r: 1.05, magnetization: { Br: 1.2, angle: 0 }, calc_force: true }\n"
            "  iron: { rgb: [0,0,255], B-H: \"mu0*$H*(1 + 2000/(1 + $H/2000))\", calc_force: true }\n", "", d)) return rc;
    for (const char* k : {"pm", "iron"})
        if (!close(c[k], d[k], 5e-3)) return fail(std::string("mu_r($H) vs B-H formula: ") + k + " " + show(c[k]) + " vs " + show(d[k]));
    std::cout << "permeability laws and B-H magnet: OK pm " << show(a["pm"]) << ", saturating " << show(c["pm"]) << std::endl;
    return 0;
}

// A radial magnet about the origin and the same magnetization as a custom
// pattern (theta of the custom pattern is about the origin).
static int testPatterns(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 24, 40, 20, 44, cv::Vec3b(0,200,0));
    fillRect(img, 46, 56, 8, 56, cv::Vec3b(255,0,0));
    const std::string iron = "  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n";
    std::map<std::string, ForceRow> a, b;
    if (int rc = runCase(root / "radial", img,
            "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { pattern: radial, Br: 1.2, cx: 0, cy: 0 } }\n" + iron,
            "", a)) return rc;
    if (int rc = runCase(root / "custom", img,
            "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { pattern: custom, Br: 1.2, "
            "Mx: \"Hc*cos(theta)\", My: \"Hc*sin(theta)\" } }\n" + iron, "", b)) return rc;
    for (const char* k : {"pm", "iron"})
        if (!close(a[k], b[k], 1e-6)) return fail(std::string("radial vs custom: ") + k + " " + show(a[k]) + " vs " + show(b[k]));
    if (!(std::hypot(a["pm"].fx, a["pm"].fy) > 1.0)) return fail("radial magnet: no force " + show(a["pm"]));
    std::cout << "magnetization patterns: OK radial " << show(a["pm"]) << std::endl;
    return 0;
}

static std::vector<std::vector<double>> readFlux(const fs::path& csv) {
    std::vector<std::vector<double>> rows;
    std::ifstream f(csv);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        std::vector<double> r;
        std::stringstream ss(line);
        std::string c;
        std::getline(ss, c, ','); // step
        while (std::getline(ss, c, ',')) r.push_back(std::stod(c));
        rows.push_back(r);
    }
    return rows;
}

// Runs a transient configuration body (materials, boundaries, transient and
// flux linkage) and returns the output directory.
static int runTransient(const fs::path& dir, const cv::Mat& img, const std::string& body, FemEngineResult& info,
                        const std::string& femOptions = "") {
    fs::create_directories(dir);
    cv::imwrite((dir / "model.png").string(), img);
    {
        std::ofstream c(dir / "config.yaml");
        c << "coordinate_system: cartesian\n";
        c << "mesh: { dx: " << kDx << ", dy: " << kDx << " }\n" << body;
        c << "solver:\n  engine: fem\n" << femOptions;
        c << "export: { format: csv, async: false }\n";
    }
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    return eng.run((dir / "out").string(), &info);
}

// Periodic band slide: every step is written, the band moves by
// pixels_per_step with wrap-around, a $step current follows the step, and
// step 1 equals the static run.
static int testTransientPeriodic(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 0, kN, 4, 12, cv::Vec3b(255,0,0));      // stator iron
    fillRect(img, 10, 22, 20, 28, cv::Vec3b(0,200,0));    // magnet in the band
    fillRect(img, 30, 40, 14, 18, cv::Vec3b(0,0,255));    // coil, fixed
    fillRect(img, 0, kN, 30, 36, cv::Vec3b(200,0,0));     // mover iron
    const std::string mats =
        "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
        "  iron: { rgb: [0,0,255], mu_r: 1000 }\n"
        "  mover: { rgb: [0,0,200], mu_r: 1000, calc_force: true }\n"
        "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { Br: 1.2, angle: 90 } }\n"
        "  coil: { rgb: [255,0,0], jz: \"2e6*(1 + $step)\", calc_force: true }\n"
        "boundary_conditions:\n  left: { type: periodic }\n  right: { type: periodic }\n"
        "  top: { type: dirichlet, value: 0 }\n  bottom: { type: dirichlet, value: 0 }\n"
        "flux_linkage:\n  - { name: coil, material_a: coil }\n";
    FemEngineResult info;
    if (runTransient(root / "tr_static", img, mats, info) != 0) return fail("transient: static run failed: " + info.error);
    const std::string tr = mats + "transient:\n  enabled: true\n  total_steps: 3\n  slides:\n"
                                  "    - { direction: horizontal, region_start: 18, region_end: 40, pixels_per_step: 5 }\n";
    if (runTransient(root / "tr_periodic", img, tr, info) != 0) return fail("transient: periodic run failed: " + info.error);
    const fs::path out = root / "tr_periodic" / "out";
    for (int k = 1; k <= 3; ++k) {
        char name[32]; std::snprintf(name, sizeof name, "step_%04d", k);
        for (const char* f : {"Forces", "Az", "InputImg"}) {
            const fs::path p = out / f / (std::string(name) + (std::string(f) == "InputImg" ? ".png" : ".csv"));
            if (!fs::exists(p)) return fail("transient: missing " + p.string());
        }
    }
    const cv::Mat s1 = cv::imread((out / "InputImg" / "step_0001.png").string());
    const cv::Mat s2 = cv::imread((out / "InputImg" / "step_0002.png").string());
    for (int y = 18; y < 40; ++y)
        for (int x = 0; x < kN; ++x)
            if (s2.at<cv::Vec3b>(y, (x + 5) % kN) != s1.at<cv::Vec3b>(y, x)) return fail("transient: band not shifted by 5 pixels");
    const auto st = readForces(root / "tr_static" / "out" / "Forces" / "step_0001.csv");
    const auto f1 = readForces(out / "Forces" / "step_0001.csv");
    for (const char* k : {"pm", "coil", "mover"})
        if (!close(st.at(k), f1.at(k), 1e-9)) return fail(std::string("transient: step 1 differs from the static run: ") + k);
    const auto flux = readFlux(out / "FluxLinkage" / "flux_linkage.csv");
    if (flux.size() != 3) return fail("transient: flux_linkage.csv does not hold 3 steps");
    const auto f3 = readForces(out / "Forces" / "step_0003.csv");
    if (close(f1.at("coil"), f3.at("coil"), 0.05)) return fail("transient: the $step current did not change the coil force");
    std::cout << "transient periodic: OK coil step1 " << show(f1.at("coil")) << " step3 " << show(f3.at("coil")) << std::endl;
    return 0;
}

// Anti-periodic band slide: after a shift of the full period every source
// in the band has crossed the seam once and is negated, so the flux through
// a fixed probe changes sign.
static int testTransientAntiperiodic(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 0, kN, 4, 12, cv::Vec3b(255,0,0));      // stator iron
    fillRect(img, 20, 26, 14, 18, cv::Vec3b(0,0,255));    // probe a (no source)
    fillRect(img, 44, 50, 14, 18, cv::Vec3b(0,0,128));    // probe b
    fillRect(img, 6, 30, 24, 30, cv::Vec3b(0,200,0));     // magnet in the band
    fillRect(img, 36, 44, 24, 30, cv::Vec3b(0,128,255));  // coil in the band
    fillRect(img, 0, kN, 34, 40, cv::Vec3b(200,0,0));     // mover iron
    const std::string body =
        "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
        "  iron: { rgb: [0,0,255], mu_r: 1000 }\n"
        "  probe_a: { rgb: [255,0,0], mu_r: 1 }\n  probe_b: { rgb: [128,0,0], mu_r: 1 }\n"
        "  mover: { rgb: [0,0,200], mu_r: 1000, calc_force: true }\n"
        "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { Br: 1.2, angle: 60 } }\n"
        "  coil: { rgb: [255,128,0], jz: 3e6, calc_force: true }\n"
        "boundary_conditions:\n  left: { type: periodic, value: -1 }\n  right: { type: periodic, value: -1 }\n"
        "  top: { type: dirichlet, value: 0 }\n  bottom: { type: dirichlet, value: 0 }\n"
        "flux_linkage:\n  - { name: probe, material_a: probe_a, material_b: probe_b }\n"
        "transient:\n  enabled: true\n  total_steps: 3\n  slides:\n"
        "    - { direction: horizontal, region_start: 20, region_end: 46, pixels_per_step: 32 }\n";
    FemEngineResult info;
    if (runTransient(root / "tr_anti", img, body, info) != 0) return fail("transient: anti-periodic run failed: " + info.error);
    const auto flux = readFlux(root / "tr_anti" / "out" / "FluxLinkage" / "flux_linkage.csv");
    if (flux.size() != 3 || flux[0].empty()) return fail("transient: anti-periodic flux rows missing");
    const double a = flux[0][0], b = flux[1][0], c = flux[2][0];
    if (!(std::fabs(a) > 0.0) || std::fabs(a + c) > 1e-6 * std::fabs(a))
        return fail("transient: flux after a full anti-periodic shift is not negated: " + std::to_string(a) + " vs " + std::to_string(c));
    if (std::fabs(b - a) < 1e-3 * std::fabs(a)) return fail("transient: half-period shift did not change the flux");
    std::cout << "transient anti-periodic: OK probe flux " << a << " -> " << c << std::endl;
    // With adaptive refinement each step refines its own mesh: step 3 has the
    // geometry of step 1, so it gets the same mesh and the negated flux (the
    // refinement points of step 2 must not carry over).
    if (runTransient(root / "tr_anti_ref", img, body, info,
                     "  fem:\n    refinement: { enabled: true, max_rounds: 2 }\n") != 0)
        return fail("transient: refined anti-periodic run failed: " + info.error);
    const auto fr = readFlux(root / "tr_anti_ref" / "out" / "FluxLinkage" / "flux_linkage.csv");
    if (fr.size() != 3 || fr[0].empty()) return fail("transient: refined anti-periodic flux rows missing");
    if (!(std::fabs(fr[0][0]) > 0.0) || std::fabs(fr[0][0] + fr[2][0]) > 1e-6 * std::fabs(fr[0][0]))
        return fail("transient: refined step 3 does not negate step 1: " + std::to_string(fr[0][0]) + " vs " + std::to_string(fr[2][0]));
    std::cout << "transient anti-periodic with refinement: OK probe flux " << fr[0][0] << " -> " << fr[2][0] << std::endl;
    return 0;
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() / "omfdm_fem_model";
        fs::remove_all(root);
        fs::create_directories(root);
        if (int r = testJzFormula(root)) return r;
        if (int r = testPermeabilityAndMagnets(root)) return r;
        if (int r = testPatterns(root)) return r;
        if (int r = testTransientPeriodic(root)) return r;
        if (int r = testTransientAntiperiodic(root)) return r;
        std::cout << "All fem_model checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}
