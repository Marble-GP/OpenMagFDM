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
#include <iterator>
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

// PCHIP (Fritsch-Carlson) value of y(x) through the points, as the FDM
// interpolates B(H) of a B-H table.
static double pchip(const std::vector<double>& x, const std::vector<double>& y, double xq) {
    const size_t n = x.size();
    std::vector<double> h(n - 1), del(n - 1), d(n);
    for (size_t i = 0; i + 1 < n; ++i) { h[i] = x[i+1] - x[i]; del[i] = (y[i+1] - y[i]) / h[i]; }
    d[0] = del[0]; d[n-1] = del[n-2];
    for (size_t i = 1; i + 1 < n; ++i) {
        if (del[i-1] * del[i] <= 0) { d[i] = 0; continue; }
        const double w1 = 2*h[i] + h[i-1], w2 = h[i] + 2*h[i-1];
        d[i] = (w1 + w2) / (w1 / del[i-1] + w2 / del[i]);
    }
    size_t k = 0;
    while (k + 2 < n && xq > x[k+1]) ++k;
    const double t = (xq - x[k]) / h[k];
    return (1 + 2*t)*(1 - t)*(1 - t)*y[k] + t*(1 - t)*(1 - t)*h[k]*d[k]
         + t*t*(3 - 2*t)*y[k+1] + t*t*(t - 1)*h[k]*d[k+1];
}

// A B-H table follows the FDM's PCHIP curve B(H), not straight segments.
static int testBHTableCurve(const fs::path& root) {
    const fs::path dir = root / "bh_curve";
    fs::create_directories(dir);
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 20, 44, 20, 44, cv::Vec3b(255,0,0));
    cv::imwrite((dir / "model.png").string(), img);
    {
        std::ofstream c(dir / "config.yaml");
        c << "coordinate_system: cartesian\nmesh: { dx: " << kDx << ", dy: " << kDx << " }\n"
          << "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
          << "  iron: { rgb: [0,0,255], jz: 1e6, B-H: [[0,100,300,1000,5000,20000],[0,0.6,1.1,1.4,1.7,1.9]] }\n"
          << "boundary_conditions:\n  left: { type: dirichlet, value: 0 }\n  right: { type: dirichlet, value: 0 }\n"
          << "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n"
          << "solver:\n  engine: fem\nnonlinear_solver: { enabled: true }\nexport: { format: csv, async: false }\n";
    }
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    FemEngineResult info;
    if (eng.run((dir / "out").string(), &info) != 0) return fail("B-H curve: run failed: " + info.error);
    const std::vector<double> H = {0, 100, 300, 1000, 5000, 20000}, B = {0, 0.6, 1.1, 1.4, 1.7, 1.9};
    double worst = 0.0;
    for (double h : {20.0, 50.0, 150.0, 600.0, 3000.0, 12000.0}) {
        const double b = pchip(H, B, h);
        const double hFem = eng.reluctivity(1, b) * b;
        worst = std::max(worst, std::fabs(hFem - h) / h);
    }
    // Straight segments would give H = 50 at B(50) / 0.006 ... ; the FDM's
    // dense H(B) table is within sampling error of the curve.
    const double b50 = pchip(H, B, 50.0);
    const double chordH = b50 / 0.006;
    if (std::fabs(chordH - 50.0) < 0.02 * 50.0) return fail("B-H curve: fixture does not separate PCHIP from straight segments");
    if (worst > 2e-3) return fail("B-H curve: FEM H(B) is not the FDM's PCHIP curve (rel err " + std::to_string(worst) + ")");
    std::cout << "B-H table follows PCHIP: OK max rel err " << worst << " (straight segment at H=50: " << chordH << ")" << std::endl;
    return 0;
}

// anti_aliasing: a pixel colour between two anti-aliased materials has the
// harmonic mean of their permeabilities (FDM), the same as an explicit
// material of that permeability.
static int testAntialias(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 30, 40, 16, 48, cv::Vec3b(255,0,0));   // iron (rgb 0,0,255)
    fillRect(img, 28, 30, 16, 48, cv::Vec3b(255,128,128)); // gradient pixels (rgb 128,128,255)
    fillRect(img, 6, 14, 20, 44, cv::Vec3b(0,0,255));     // coil
    const std::string coil = "  coil: { rgb: [255,0,0], jz: 5e6 }\n";
    std::map<std::string, ForceRow> a, b;
    if (int rc = runCase(root / "aa", img,
            "  air: { rgb: [255,255,255], mu_r: 1, anti_aliasing: true }\n"
            "  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true, anti_aliasing: true }\n" + coil, "", a)) return rc;
    const double r = 128.0 / 255.0;                      // projection of (128,128,255) from iron to air
    std::ostringstream m;
    m.precision(17);
    m << "  air: { rgb: [255,255,255], mu_r: 1 }\n"
      << "  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n"
      << "  edge: { rgb: [128,128,255], mu_r: " << 1.0 / ((1.0 - r) / 1000.0 + r / 1.0) << " }\n" << coil;
    if (int rc = runCase(root / "aa_explicit", img, m.str(), "", b)) return rc;
    // Anti-aliased pixels belong to the body they border (no colour of their
    // own in the Forces rows); the explicit edge material is a body of its
    // own, so the same body is the group of iron and edge there.
    if (!b.count("_GROUP:iron+edge")) return fail("anti_aliasing: explicit edge material does not group with iron");
    if (a.count("_GROUP:iron+edge") || a.size() + 1 != b.size())
        return fail("anti_aliasing: anti-aliased pixels got rows of their own");
    if (!close(a["iron"], b["_GROUP:iron+edge"], 1e-9))
        return fail("anti_aliasing: " + show(a["iron"]) + " vs explicit " + show(b["_GROUP:iron+edge"]));
    std::map<std::string, ForceRow> c;
    if (int rc = runCase(root / "aa_off", img,
            "  air: { rgb: [255,255,255], mu_r: 1 }\n  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n" + coil, "", c)) return rc;
    if (close(a["iron"], c["iron"], 1e-3)) return fail("anti_aliasing: the gradient pixels changed nothing");
    std::cout << "anti_aliasing: OK iron " << show(a["iron"]) << " (without: " << show(c["iron"]) << ")" << std::endl;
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

    // parallel_chunks: 2 chunks (steps 1 and 2-3) on concurrent engines give
    // the same steps and one merged flux linkage / status history.
    if (runTransient(root / "tr_chunks", img, tr + "  parallel_chunks: 2\n", info) != 0)
        return fail("transient: chunked run failed: " + info.error);
    const fs::path oc = root / "tr_chunks" / "out";
    const auto fc = readFlux(oc / "FluxLinkage" / "flux_linkage.csv");
    if (fc.size() != 3) return fail("transient: chunked flux_linkage.csv does not hold 3 steps");
    for (int k = 0; k < 3; ++k) {
        if (std::fabs(fc[k][0] - flux[k][0]) > 1e-8 * std::fabs(flux[k][0]))
            return fail("transient: chunked flux differs at step " + std::to_string(k + 1));
        char name[32]; std::snprintf(name, sizeof name, "step_%04d.csv", k + 1);
        const auto a = readForces(out / "Forces" / name), b = readForces(oc / "Forces" / name);
        for (const char* m : {"pm", "coil", "mover"})
            if (!close(a.at(m), b.at(m), 1e-8)) return fail(std::string("transient: chunked force differs: ") + m);
    }
    std::ifstream status(oc / "FluxLinkage" / "flux_linkage_status.csv");
    int lines = 0;
    for (std::string line; std::getline(status, line);) ++lines;
    if (lines != 4) return fail("transient: chunked status history has " + std::to_string(lines - 1) + " steps");
    if (!fs::exists(oc / "Energy.txt") || !fs::exists(oc / "fem_report.json"))
        return fail("transient: chunked run lacks Energy.txt or fem_report.json");
    // The report: the mesh block is the first step's (as Mesh/mesh.json),
    // the step history is in fem_steps.csv (one row per step, workers' too).
    for (const fs::path& o : {out, oc}) {
        std::ifstream rf(o / "fem_report.json");
        const std::string report((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        if (report.find("\"mesh\":{\"step\":1,") == std::string::npos || report.find("\"steps_solved\":3") == std::string::npos ||
            report.find("\"details\":\"fem_steps.csv\"") == std::string::npos || report.find("\"steps\":[") != std::string::npos)
            return fail("transient: fem_report.json summary " + report);
        std::ifstream mj(o / "Mesh" / "mesh.json");
        const std::string mesh((std::istreambuf_iterator<char>(mj)), std::istreambuf_iterator<char>());
        if (mesh.find("\"step\":1,\"remeshed_each_step\":true") == std::string::npos)
            return fail("transient: mesh.json does not name its step");
        std::ifstream sf(o / "fem_steps.csv");
        std::vector<std::string> rows;
        for (std::string line; std::getline(sf, line);) rows.push_back(line);
        if (rows.size() != 4 || rows[0].rfind("step,converged,", 0) != 0 || rows[3].rfind("3,1,", 0) != 0)
            return fail("transient: fem_steps.csv has " + std::to_string(rows.size()) + " lines");
    }
    std::cout << "transient parallel_chunks: OK (2 chunks equal the sequential sweep)" << std::endl;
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

// ---------- polar lattice (coordinate_system: polar) ----------

static Eigen::MatrixXd readCsvMatrix(const fs::path& csv) {
    std::vector<std::vector<double>> rows;
    std::ifstream f(csv);
    for (std::string line; std::getline(f, line);) {
        if (line.empty()) continue;
        std::vector<double> r;
        std::stringstream ss(line);
        for (std::string c; std::getline(ss, c, ',');) r.push_back(std::stod(c));
        rows.push_back(r);
    }
    Eigen::MatrixXd m(rows.size(), rows.empty() ? 0 : rows[0].size());
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < rows[i].size(); ++j) m(i, j) = rows[i][j];
    return m;
}

// Runs a polar configuration; img is in lattice layout (row j from the
// bottom), written top-down.
static int runPolar(const fs::path& dir, const cv::Mat& lattice, const std::string& body, Eigen::MatrixXd& az,
                    FemEngineResult& info, const std::string& solverExtra = "") {
    fs::create_directories(dir);
    cv::Mat img;
    cv::flip(lattice, img, 0);
    cv::imwrite((dir / "model.png").string(), img);
    {
        std::ofstream c(dir / "config.yaml");
        c << "coordinate_system: polar\n" << body;
        c << "solver:\n  engine: fem\n" << solverExtra;
        c << "export: { format: csv, async: false }\n";
    }
    FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
    if (eng.run((dir / "out").string(), &info) != 0) return fail("polar run failed in " + dir.string() + ": " + info.error);
    az = readCsvMatrix(dir / "out" / "Az" / "step_0001.csv");
    return 0;
}

// Coaxial ring conductor on a full turn (inner Neumann, outer A = 0): the
// exported Az at the pixel radii against the analytic potential, for r on
// the columns and on the rows (the transposed image gives the transposed
// result).
static int testPolarCoax(const fs::path& root) {
    const int nr = 41, nth = 64;
    const double r0 = 0.01, r1 = 0.05, dr = (r1 - r0) / (nr - 1), J = 1.0e6, mu0v = 4e-7 * M_PI;
    const double a = r0 + 9.5 * dr, b = r0 + 19.5 * dr; // pixel edges of columns 10..19
    auto analytic = [&](double r) {
        const double I = J * M_PI * (b * b - a * a);
        const double Ab = mu0v * I / (2.0 * M_PI) * std::log(r1 / b);
        if (r >= b) return mu0v * I / (2.0 * M_PI) * std::log(r1 / r);
        const double rr = std::max(r, a);
        return Ab + 0.5 * mu0v * J * (0.5 * (b * b - rr * rr) - a * a * std::log(b / rr));
    };
    Eigen::MatrixXd az[2];
    for (int vertical = 0; vertical < 2; ++vertical) {
        cv::Mat lat(vertical ? nr : nth, vertical ? nth : nr, CV_8UC3, cv::Scalar(255, 255, 255));
        for (int j = 0; j < lat.rows; ++j)
            for (int i = 0; i < lat.cols; ++i) {
                const int ir = vertical ? j : i;
                if (ir >= 10 && ir < 20) lat.at<cv::Vec3b>(j, i) = cv::Vec3b(0, 0, 255);
            }
        std::ostringstream body;
        body << "polar_domain: { r_start: " << r0 << ", r_end: " << r1 << ", r_orientation: "
             << (vertical ? "vertical" : "horizontal") << ", theta_range: 2*pi }\n"
             << "polar_boundary_conditions:\n  inner: { type: neumann }\n  outer: { type: dirichlet, value: 0 }\n"
             << "  theta_min: { type: periodic, value: 1 }\n  theta_max: { type: periodic, value: 1 }\n"
             << "materials:\n  conductor: { rgb: [255, 0, 0], mu_r: 1, jz: " << J << " }\n";
        FemEngineResult info;
        if (int r = runPolar(root / (vertical ? "polar_coax_v" : "polar_coax_h"), lat, body.str(), az[vertical], info)) return r;
    }
    if (az[0].rows() != nth || az[0].cols() != nr) return fail("polar coax: Az shape");
    double worst = 0.0, scale = analytic(r0);
    for (int j = 0; j < nth; ++j)
        for (int i = 0; i < nr; ++i) {
            const double v = az[0](j, i);
            if (!std::isfinite(v)) return fail("polar coax: unsampled pixel");
            worst = std::max(worst, std::fabs(v - analytic(r0 + i * dr)) / scale);
        }
    if (worst > 0.02) return fail("polar coax: Az differs from the analytic potential by " + std::to_string(worst));
    const double transposed = (az[0] - az[1].transpose()).cwiseAbs().maxCoeff() / scale;
    if (transposed > 1e-3) return fail("polar coax: r on the rows is not the transpose, " + std::to_string(transposed));
    std::cout << "polar coax: OK max error " << worst << ", orientations agree to " << transposed << std::endl;
    return 0;
}

// Anti-periodic quarter of a 4-pole rotor (radial_array magnets) in a
// slotted stator against the full turn: the same rows of Az.
static int testPolarSector(const fs::path& root) {
    const int nr = 32, nth = 128;
    auto lattice = [&](int rows) {
        cv::Mat lat(rows, nr, CV_8UC3, cv::Scalar(255, 255, 255));
        const char* slot = "+.-.-.+.";
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < nr; ++i) {
                cv::Vec3b c(255, 255, 255);
                if (i >= 2 && i < 10) c = cv::Vec3b(100, 100, 100);
                else if (i >= 10 && i < 13) { if (j % 32 >= 2 && j % 32 < 30) c = cv::Vec3b(0, 0, 255); }
                else if (i >= 15) {
                    const int k = j / 8, q = j % 8;
                    if (q >= 2 && q < 6 && i < 23) {
                        if (slot[k % 8] == '+') c = cv::Vec3b(0, 200, 0);
                        else if (slot[k % 8] == '-') c = cv::Vec3b(0, 100, 0);
                    } else c = cv::Vec3b(255, 0, 0);
                }
                lat.at<cv::Vec3b>(j, i) = c;
            }
        return lat;
    };
    auto body = [&](const char* range, const char* value) {
        std::ostringstream b;
        b << "polar_domain: { r_start: 0.01, r_end: 0.042, r_orientation: horizontal, theta_range: " << range << " }\n"
          << "polar_boundary_conditions:\n  inner: { type: dirichlet, value: 0 }\n  outer: { type: dirichlet, value: 0 }\n"
          << "  theta_min: { type: periodic, value: " << value << " }\n  theta_max: { type: periodic, value: " << value << " }\n"
          << "materials:\n"
          << "  rotor: { rgb: [100, 100, 100], mu_r: 1000 }\n"
          << "  magnet: { rgb: [255, 0, 0], mu_r: 1.05, magnetization: { Br: 1.2, pattern: radial_array, p: 4, cx: 0, cy: 0, direction: outward } }\n"
          << "  stator: { rgb: [0, 0, 255], mu_r: 1000 }\n"
          << "  coil_p: { rgb: [0, 200, 0], mu_r: 1, jz: 3.0e6 }\n"
          << "  coil_m: { rgb: [0, 100, 0], mu_r: 1, jz: -3.0e6 }\n";
        return b.str();
    };
    Eigen::MatrixXd full, quarter;
    FemEngineResult info;
    if (int r = runPolar(root / "polar_full", lattice(nth), body("2*pi", "1"), full, info)) return r;
    if (int r = runPolar(root / "polar_quarter", lattice(nth / 4), body("pi/2", "-1"), quarter, info)) return r;
    const double scale = full.cwiseAbs().maxCoeff();
    const Eigen::MatrixXd d = (quarter - full.topRows(nth / 4)).cwiseAbs() / scale;
    const Eigen::MatrixXd dAnti = (-quarter - full.middleRows(nth / 4, nth / 4)).cwiseAbs() / scale;
    if (d.maxCoeff() > 0.05 || d.mean() > 0.005 || dAnti.maxCoeff() > 0.05)
        return fail("polar sector: quarter differs from the full turn, max " + std::to_string(d.maxCoeff()) +
                    " mean " + std::to_string(d.mean()) + " anti " + std::to_string(dAnti.maxCoeff()));
    std::cout << "polar sector: OK max " << d.maxCoeff() << " mean " << d.mean() << std::endl;
    return 0;
}

// The same quarter while the rotor turns, its magnet given as one `parallel`
// one, against the full turn with a parallel_array: in the third step a part
// of the magnet has come round through the anti-periodic seam.
static int testPolarSectorTurning(const fs::path& root) {
    const int nr = 32, nth = 128;
    auto lattice = [&](int rows) {
        cv::Mat lat(rows, nr, CV_8UC3, cv::Scalar(255, 255, 255));
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < nr; ++i) {
                if (i >= 2 && i < 8) lat.at<cv::Vec3b>(j, i) = cv::Vec3b(100, 100, 100);
                else if (i >= 8 && i < 13 && j % 32 >= 4 && j % 32 < 28) lat.at<cv::Vec3b>(j, i) = cv::Vec3b(0, 0, 255);
                else if (i >= 16 && (i >= 23 || j % 8 < 2 || j % 8 >= 6)) lat.at<cv::Vec3b>(j, i) = cv::Vec3b(255, 0, 0);
            }
        return lat;
    };
    auto body = [&](const char* range, const char* value, const char* pattern) {
        std::ostringstream b;
        b << "polar_domain: { r_start: 0.01, r_end: 0.042, r_orientation: horizontal, theta_range: " << range << " }\n"
          << "polar_boundary_conditions:\n  inner: { type: dirichlet, value: 0 }\n  outer: { type: dirichlet, value: 0 }\n"
          << "  theta_min: { type: periodic, value: " << value << " }\n  theta_max: { type: periodic, value: " << value << " }\n"
          << "materials:\n"
          << "  rotor: { rgb: [100, 100, 100], mu_r: 1000 }\n"
          << "  magnet: { rgb: [255, 0, 0], mu_r: 1.05, magnetization: { Br: 1.2, " << pattern << " } }\n"
          << "  stator: { rgb: [0, 0, 255], mu_r: 1000 }\n"
          << "transient:\n  enabled: true\n  enable_sliding: true\n  total_steps: 3\n  slides:\n"
          << "    - { kind: band, direction: vertical, region_start: 0, region_end: 14, pixels_per_step: 7 }\n";
        return b.str();
    };
    const std::string fixed = "  fem:\n    refinement: { enabled: false }\n    mesh: { min_spacing: 0.000125, max_spacing: 0.0005 }\n";
    Eigen::MatrixXd first;
    FemEngineResult info;
    if (int r = runPolar(root / "polar_turning_full", lattice(nth), body("2*pi", "1", "pattern: parallel_array, p: 4"), first, info, fixed)) return r;
    if (int r = runPolar(root / "polar_turning_quarter", lattice(nth / 4), body("pi/2", "-1", "pattern: parallel, angle: 45"), first, info, fixed)) return r;
    for (const char* step : {"step_0001.csv", "step_0002.csv", "step_0003.csv"}) {
        const Eigen::MatrixXd full = readCsvMatrix(root / "polar_turning_full" / "out" / "Az" / step);
        const Eigen::MatrixXd quarter = readCsvMatrix(root / "polar_turning_quarter" / "out" / "Az" / step);
        const Eigen::MatrixXd d = (quarter - full.topRows(nth / 4)).cwiseAbs() / full.cwiseAbs().maxCoeff();
        if (d.maxCoeff() > 0.01 || d.mean() > 0.001)
            return fail(std::string("polar sector turning, ") + step + ": quarter differs from the full turn, max " +
                        std::to_string(d.maxCoeff()) + " mean " + std::to_string(d.mean()));
        std::cout << "polar sector turning, " << step << ": OK max " << d.maxCoeff() << " mean " << d.mean() << std::endl;
    }
    return 0;
}

static std::vector<std::vector<std::string>> readForceTable(const fs::path& csv);

// Forces of bodies on walls and across sector seams: the polar sector
// machine above with the rotor reaching the inner side and the stator the
// outer side, both cut by the seams of the quarter model (anti-periodic).
// Every calc_force material gets a row, and the torque of the rotor
// (rotor + magnet) and of the stator (stator + coils) in the quarter model is
// a quarter of the full turn's. Fixed meshes of the same size: the rows of
// single materials in contact converge more slowly than their sums, and a
// material's anti-periodic twins put other slots under its name in the full
// turn (the full turn's coil_p is the quarter's coil_p and coil_m).
static int testPolarSectorForces(const fs::path& root) {
    const int nr = 32, nth = 128;
    auto lattice = [&](int rows) {
        cv::Mat lat(rows, nr, CV_8UC3, cv::Scalar(255, 255, 255));
        const char* slot = "+.-.-.+.";
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < nr; ++i) {
                cv::Vec3b c(255, 255, 255);
                if (i < 10) c = cv::Vec3b(100, 100, 100);
                else if (i >= 10 && i < 13) { if (j % 32 >= 2 && j % 32 < 30) c = cv::Vec3b(0, 0, 255); }
                else if (i >= 15) {
                    const int k = j / 8, q = j % 8;
                    if (q >= 2 && q < 6 && i < 23) {
                        if (slot[k % 8] == '+') c = cv::Vec3b(0, 200, 0);
                        else if (slot[k % 8] == '-') c = cv::Vec3b(0, 100, 0);
                    } else c = cv::Vec3b(255, 0, 0);
                }
                lat.at<cv::Vec3b>(j, i) = c;
            }
        return lat;
    };
    auto body = [&](const char* range, const char* value) {
        std::ostringstream b;
        b << "polar_domain: { r_start: 0.01, r_end: 0.042, r_orientation: horizontal, theta_range: " << range << " }\n"
          << "polar_boundary_conditions:\n  inner: { type: dirichlet, value: 0 }\n  outer: { type: dirichlet, value: 0 }\n"
          << "  theta_min: { type: periodic, value: " << value << " }\n  theta_max: { type: periodic, value: " << value << " }\n"
          << "materials:\n"
          << "  rotor: { rgb: [100, 100, 100], mu_r: 1000, calc_force: true }\n"
          << "  magnet: { rgb: [255, 0, 0], mu_r: 1.05, calc_force: true, magnetization: { Br: 1.2, pattern: radial_array, p: 4, cx: 0, cy: 0, direction: outward } }\n"
          << "  stator: { rgb: [0, 0, 255], mu_r: 1000, calc_force: true }\n"
          << "  coil_p: { rgb: [0, 200, 0], mu_r: 1, jz: 3.0e6, calc_force: true }\n"
          << "  coil_m: { rgb: [0, 100, 0], mu_r: 1, jz: -3.0e6, calc_force: true }\n";
        return b.str();
    };
    const std::string fixed = "  fem:\n    refinement: { enabled: false }\n    mesh: { min_spacing: 0.000125, max_spacing: 0.00025 }\n";
    Eigen::MatrixXd az;
    FemEngineResult info;
    if (int r = runPolar(root / "polar_force_full", lattice(nth), body("2*pi", "1"), az, info, fixed)) return r;
    if (int r = runPolar(root / "polar_force_quarter", lattice(nth / 4), body("pi/2", "-1"), az, info, fixed)) return r;
    auto torques = [&](const char* dir) {
        std::map<std::string, double> t;
        for (const auto& row : readForceTable(root / dir / "out" / "Forces" / "step_0001.csv"))
            if (row.size() > 8) t[row[0]] = std::stod(row[8]);
        return t;
    };
    auto full = torques("polar_force_full"), quarter = torques("polar_force_quarter");
    for (const char* name : {"rotor", "magnet", "stator", "coil_p", "coil_m", "_GROUP:rotor+magnet", "_GROUP:stator+coil_p+coil_m"})
        if (!quarter.count(name) || !std::isfinite(quarter[name]) || !full.count(name))
            return fail(std::string("polar sector forces: no row ") + name);
    const double rotorFull = full["_GROUP:rotor+magnet"], rotorQuarter = 4.0 * quarter["_GROUP:rotor+magnet"];
    const double statorFull = full["_GROUP:stator+coil_p+coil_m"], statorQuarter = 4.0 * quarter["_GROUP:stator+coil_p+coil_m"];
    const double dRotor = std::fabs(rotorQuarter / rotorFull - 1.0), dStator = std::fabs(statorQuarter / statorFull - 1.0);
    const double sumRows = std::fabs(quarter["rotor"] + quarter["magnet"] - quarter["_GROUP:rotor+magnet"]) / std::fabs(quarter["_GROUP:rotor+magnet"]);
    if (!(std::fabs(rotorFull) > 0.0) || dRotor > 0.02 || dStator > 0.02 || sumRows > 1e-12)
        return fail("polar sector forces: rotor torque full " + std::to_string(rotorFull) + " vs 4 x quarter " + std::to_string(rotorQuarter) +
                    ", stator " + std::to_string(statorFull) + " vs " + std::to_string(statorQuarter) + ", rows vs group " + std::to_string(sumRows));
    std::cout << "polar sector forces: OK rotor torque full " << rotorFull << " vs 4 x quarter " << rotorQuarter << " (" << dRotor
              << "), stator " << statorFull << " vs " << statorQuarter << " (" << dStator << "), rotor + magnet rows = group" << std::endl;
    return 0;
}

// The Forces rows in file order (all columns).
static std::vector<std::vector<std::string>> readForceTable(const fs::path& csv) {
    std::vector<std::vector<std::string>> rows;
    std::ifstream f(csv);
    std::string line;
    std::getline(f, line);
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::vector<std::string> cols;
        std::stringstream ss(line);
        for (std::string c; std::getline(ss, c, ',');) cols.push_back(c);
        rows.push_back(cols);
    }
    return rows;
}

// An anti-periodic quarter that reaches the axis, two irons meeting on the
// seam and in the middle, and the same machine cut 45 degrees further: a
// material's torque is the same. The contact edge on the seam starts at the
// axis, a node of both sides, whose sign says nothing: the stress across that
// edge was wrong (b's torque 3.8 to 4.9 % apart, now 0.7 to 1.8 %, over 40
// radii within 0.1 %). The coil does not cross the seam, where its current
// would change sign. The forces themselves depend on the node at the axis and
// are not compared. A mesh that reaches the axis fails in about one of ten of
// these radii, by rounding and so by platform: the next radius is tried then.
static int testAxisSeamForces(const fs::path& root) {
    auto image = [](int shift) {
        cv::Mat lat(24, 20, CV_8UC3, cv::Scalar(255, 255, 255));
        for (int j = 0; j < 24; ++j)
            for (int i = 0; i < 20; ++i) {
                const int q = (j + 24 - shift) % 24;
                cv::Vec3b& pixel = lat.at<cv::Vec3b>(23 - j, i);
                if (i < 8 || (i < 11 && q >= 8 && q < 12)) pixel = q < 12 ? cv::Vec3b(100, 100, 100) : cv::Vec3b(0, 0, 255);
                else if (i >= 9 && i < 14 && q >= 2 && q < 6) pixel = cv::Vec3b(0, 200, 0);
            }
        return lat;
    };
    const std::string body =
        "polar_boundary_conditions:\n  outer: { type: dirichlet, value: 0 }\n"
        "  theta_min: { type: periodic, value: -1 }\n  theta_max: { type: periodic, value: -1 }\n"
        "materials:\n"
        "  a: { rgb: [100, 100, 100], mu_r: 1000, calc_force: true }\n"
        "  b: { rgb: [255, 0, 0], mu_r: 20, calc_force: true }\n"
        "  coil: { rgb: [0, 200, 0], mu_r: 1, jz: 3.0e6 }\n";
    const std::string fixed = "  fem:\n    refinement: { enabled: false }\n";
    Eigen::MatrixXd az;
    FemEngineResult info;
    std::map<std::string, double> torque[2];
    for (int k = 0; k < 2; ++k) {
        std::string name;
        for (int attempt = 0;; ++attempt) {
            name = "axis_seam_" + std::to_string(k) + "_" + std::to_string(attempt);
            const std::string domain = "polar_domain: { r_start: 0, r_end: " + std::to_string(30.0 + 0.001 * attempt) +
                                       "e-3, r_orientation: horizontal, theta_range: pi/2 }\n";
            const int r = runPolar(root / name, image(12 * k), domain + body, az, info, fixed);
            if (r == 0) break;
            if (attempt == 9 || info.error.rfind("FEM_MESH_FAILED", 0) != 0) return r;
            std::cout << "axis seam forces: no mesh at this radius, trying the next one" << std::endl;
        }
        for (const auto& row : readForceTable(root / name / "out" / "Forces" / "step_0001.csv"))
            if (row.size() > 8) torque[k][row[0]] = std::stod(row[8]);
    }
    for (const char* name : {"a", "b"}) {
        const double t0 = torque[0][name], t1 = torque[1][name];
        std::cout << "axis seam forces: " << name << " torque " << t0 << " | " << t1 << std::endl;
        if (!(std::fabs(t1) > 0.0) || std::fabs(t0 / t1 - 1.0) > 0.03)
            return fail(std::string("axis seam forces: the torque of ") + name + " depends on the cut");
    }
    return 0;
}

// Forces rows: calc_force materials in configuration order, then a _GROUP
// row per set of touching bodies, Force_Radial = |F|. In a doubly periodic
// domain (no walls) the virtual work of the bodies balances exactly (the
// weights are a partition of unity) and a lone magnet feels no force; the
// gauge node is off the bodies; export_fields gates Forces and Energy.txt.
static int testForceRows(const fs::path& root) {
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 10, 20, 24, 40, cv::Vec3b(0,200,0));   // pm
    fillRect(img, 20, 30, 24, 40, cv::Vec3b(255,0,0));   // core, touching pm
    fillRect(img, 40, 50, 24, 40, cv::Vec3b(200,0,0));   // yoke, apart
    const std::string periodic =
        "boundary_conditions:\n  left: { type: periodic }\n  right: { type: periodic }\n"
        "  bottom: { type: periodic }\n  top: { type: periodic }\n";
    const std::string pm = "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { Br: 1.2, angle: 30 } }\n";
    auto run = [&](const fs::path& dir, const cv::Mat& image, const std::string& body, int* gaugeOnAir) {
        fs::create_directories(dir);
        cv::imwrite((dir / "model.png").string(), image);
        {
            std::ofstream c(dir / "config.yaml");
            c << "coordinate_system: cartesian\nmesh: { dx: " << kDx << ", dy: " << kDx << " }\n" << body
              << "solver:\n  engine: fem\nexport: { format: csv, async: false }\n";
        }
        FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
        FemEngineResult info;
        const int rc = eng.run((dir / "out").string(), &info);
        if (gaugeOnAir) {
            *gaugeOnAir = 1;
            const auto& m = eng.mesh();
            for (const auto& t : m.triangles)
                for (int a = 0; a < 3; ++a)
                    if (t.v[a] == eng.gaugeNode() && t.material > 0) *gaugeOnAir = 0; // material 0: air
        }
        if (rc != 0) std::cerr << info.error << std::endl;
        return rc;
    };
    // Configuration order is not alphabetical: yoke, pm, core.
    const std::string mats = "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
                             "  yoke: { rgb: [0,0,200], mu_r: 1000, calc_force: true }\n" + pm +
                             "  core: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n";
    int gaugeOnAir = 0;
    if (run(root / "rows_periodic", img, mats + periodic, &gaugeOnAir) != 0) return fail("force rows: run failed");
    if (!gaugeOnAir) return fail("force rows: the gauge node is on a body");
    const auto rows = readForceTable(root / "rows_periodic" / "out" / "Forces" / "step_0001.csv");
    const char* order[] = {"yoke", "pm", "core", "_GROUP:pm+core", "_SYSTEM_TOTAL"};
    if (rows.size() != 5) return fail("force rows: " + std::to_string(rows.size()) + " rows");
    for (int k = 0; k < 5; ++k)
        if (rows[k][0] != order[k]) return fail(std::string("force rows: row ") + std::to_string(k) + " is " + rows[k][0] + ", expected " + order[k]);
    for (int k = 0; k < 4; ++k)
        if (std::stod(rows[k][7]) != std::stod(rows[k][6])) return fail("force rows: Force_Radial is not |F| for " + rows[k][0]);
    const double gx = std::stod(rows[3][4]), gy = std::stod(rows[3][5]), gt = std::stod(rows[3][8]);
    const double yx = std::stod(rows[0][4]), yy = std::stod(rows[0][5]), yt = std::stod(rows[0][8]);
    const double scale = std::hypot(gx, gy);
    if (!(scale > 0.0)) return fail("force rows: the group feels no force from the yoke");
    if (std::hypot(gx + yx, gy + yy) > 1e-9 * scale || std::fabs(gt + yt) > 1e-9 * (std::fabs(gt) + scale * kDx * kN))
        return fail("force rows: group and yoke do not balance");
    if (!(gx > 0.0)) return fail("force rows: the group is not pulled towards the yoke");
    std::cout << "force rows: OK group (" << gx << ", " << gy << ") yoke (" << yx << ", " << yy << "), gauge in air" << std::endl;

    // A lone magnet in a doubly periodic domain: no force at all.
    cv::Mat lone(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(lone, 10, 20, 24, 40, cv::Vec3b(0,200,0));
    if (run(root / "rows_lone", lone, "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n" + pm + periodic, nullptr) != 0)
        return fail("force rows: lone magnet run failed");
    const auto lr = readForceTable(root / "rows_lone" / "out" / "Forces" / "step_0001.csv");
    if (lr.size() != 2 || lr[0][0] != "pm" || std::stod(lr[0][4]) != 0.0 || std::stod(lr[0][5]) != 0.0 || std::stod(lr[0][8]) != 0.0)
        return fail("force rows: a lone periodic magnet feels a force");

    // Copper's own mu_r makes no iron of a coil: in a slot it keeps its
    // Lorentz row.
    cv::Mat slot(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(slot, 10, 30, 14, 50, cv::Vec3b(255,0,0));  // core
    fillRect(slot, 20, 30, 24, 40, cv::Vec3b(0,0,200));  // coil in its slot
    fillRect(slot, 40, 50, 30, 54, cv::Vec3b(0,200,0));  // pm, apart
    std::vector<double> coil[2];
    for (int k = 0; k < 2; ++k) {
        const fs::path dir = root / (k ? "rows_copper" : "rows_coil");
        if (run(dir, slot, "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n  core: { rgb: [0,0,255], mu_r: 1000 }\n" + pm +
                "  coil: { rgb: [200,0,0], mu_r: " + (k ? "0.999991" : "1") + ", jz: 3e6, calc_force: true }\n", nullptr) != 0)
            return fail("force rows: coil run failed");
        for (const auto& row : readForceTable(dir / "out" / "Forces" / "step_0001.csv"))
            if (row[0] == "coil") coil[k] = {std::stod(row[4]), std::stod(row[5])};
        if (coil[k].size() != 2) return fail("force rows: no coil row");
    }
    std::cout << "force rows: coil in a slot (" << coil[0][0] << ", " << coil[0][1] << "), with copper's mu_r (" << coil[1][0] << ", " << coil[1][1] << ")" << std::endl;
    if (!(std::hypot(coil[0][0], coil[0][1]) > 0.0) ||
        std::hypot(coil[1][0] - coil[0][0], coil[1][1] - coil[0][1]) > 1e-3 * std::hypot(coil[0][0], coil[0][1]))
        return fail("force rows: a coil of mu_r 0.999991 lost its Lorentz force");

    // export_fields without Forces: neither Forces/ rows nor Energy.txt.
    const std::string tr = "transient:\n  enabled: true\n  total_steps: 1\n  export_fields: [Az]\n";
    if (run(root / "rows_fields", img, mats + periodic + tr, nullptr) != 0) return fail("force rows: export_fields run failed");
    const fs::path fo = root / "rows_fields" / "out";
    if (fs::exists(fo / "Forces" / "step_0001.csv") || fs::exists(fo / "Energy.txt") || !fs::exists(fo / "Az" / "step_0001.csv"))
        return fail("force rows: export_fields [Az] still wrote Forces or Energy.txt");
    std::cout << "force rows: OK lone magnet F = 0, export_fields gates Forces/Energy.txt" << std::endl;
    return 0;
}

static std::string readText(const fs::path& p) {
    std::ifstream f(p);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// Force-goal refinement in the report: one measurement is not convergence,
// bodies on a wall are refined for like any other, a run that
// writes no Forces does not refine for them, and a failing chunk of a
// parallel sweep stops the sweep with its own status.
static int testForceRefinementReport(const fs::path& root) {
    const std::string dirichlet =
        "boundary_conditions:\n  left: { type: dirichlet, value: 0 }\n  right: { type: dirichlet, value: 0 }\n"
        "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n";
    FemEngineResult info;
    {
        cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 20, 30, 24, 40, cv::Vec3b(0,200,0));
        fillRect(img, 34, 44, 24, 40, cv::Vec3b(255,0,0));
        const std::string mats = "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
            "  pm: { rgb: [0,200,0], mu_r: 1.05, calc_force: true, magnetization: { Br: 1.2, angle: 0 } }\n"
            "  iron: { rgb: [0,0,255], mu_r: 1000, calc_force: true }\n";
        if (runTransient(root / "fr_once", img, mats + dirichlet, info, "  fem:\n    refinement:\n      max_rounds: 0\n") != 0)
            return fail("force refinement: max_rounds 0 run failed: " + info.error);
        const std::string r = readText(root / "fr_once" / "out" / "fem_report.json");
        if (r.find("\"refinement_goal\":\"force\"") == std::string::npos || r.find("\"force_not_converged_steps\":1") == std::string::npos)
            return fail("force refinement: one force measurement reported as converged: " + r);
    }
    {
        cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 0, 8, 24, 40, cv::Vec3b(255,0,0)); // a coil on the left side
        const std::string mats = "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
            "  coil: { rgb: [0,0,255], jz: 1e6, calc_force: true }\n";
        if (runTransient(root / "fr_wall", img, mats + dirichlet, info) != 0) return fail("force refinement: wall run failed: " + info.error);
        const std::string r = readText(root / "fr_wall" / "out" / "fem_report.json");
        if (r.find("\"refinement_goal\":\"force\"") == std::string::npos ||
            r.find("\"refinement_status\":\"force_converged\"") == std::string::npos)
            return fail("force refinement: a body on a wall is not refined for its force: " + r);
        // A current on the A = 0 side is pushed off it (its image is opposite).
        const auto rows = readForceTable(root / "fr_wall" / "out" / "Forces" / "step_0001.csv");
        if (rows.empty() || rows[0][0] != "coil" || !(std::stod(rows[0][4]) > 0.0))
            return fail("force refinement: the coil on the wall is not pushed off it");
        const std::string t = mats + dirichlet + "transient:\n  enabled: true\n  total_steps: 1\n  export_fields: [Az]\n";
        if (runTransient(root / "fr_noforces", img, t, info) != 0) return fail("force refinement: export_fields run failed: " + info.error);
        if (readText(root / "fr_noforces" / "out" / "fem_report.json").find("\"refinement\":null") == std::string::npos)
            return fail("force refinement: refined for forces that are not written");
    }
    {
        // Steps 5 and 6 (of the second chunk) cannot evaluate their current;
        // the result carries that chunk's failure, not "cancelled".
        cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
        fillRect(img, 20, 30, 24, 40, cv::Vec3b(255,0,0));
        const std::string body = "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n"
            "  coil: { rgb: [0,0,255], jz: \"1e6*sqrt(3.5-$step)\" }\n" + dirichlet +
            "transient:\n  enabled: true\n  total_steps: 6\n  parallel_chunks: 2\n";
        if (runTransient(root / "fr_chunks", img, body, info) == 0) return fail("parallel chunks: a failing chunk was not reported");
        if (info.status != "solve_failed" || info.error.find("Jz formula") == std::string::npos)
            return fail("parallel chunks: failure reported as '" + info.status + "': " + info.error);
        if (readText(root / "fr_chunks" / "out" / "fem_report.json").find("\"status\":\"solve_failed\"") == std::string::npos)
            return fail("parallel chunks: report does not carry the chunk's status");
    }
    std::cout << "force refinement report: OK (one measurement, wall bodies, no Forces, chunk failure)" << std::endl;
    return 0;
}

// Number after "key": in s from position `from` (NaN when missing).
static double jsonAfter(const std::string& s, size_t from, const std::string& key) {
    const size_t k = from == std::string::npos ? std::string::npos : s.find("\"" + key + "\":", from);
    if (k == std::string::npos) return std::nan("");
    return std::atof(s.c_str() + k + key.size() + 3);
}

// solver.fem.mesh.max_growth_ratio and materials.<name>.fem_max_spacing
// through the engine (cartesian and polar, mesh only): the report shows the
// sizes, the material gets them, and wrong values are refused.
static int testMeshSizeControl(const fs::path& root) {
    FemEngineResult info;
    cv::Mat img(kN, kN, CV_8UC3, cv::Scalar(255,255,255));
    fillRect(img, 22, 42, 22, 42, cv::Vec3b(255,0,0));
    const std::string dirichlet =
        "boundary_conditions:\n  left: { type: dirichlet, value: 0 }\n  right: { type: dirichlet, value: 0 }\n"
        "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n";
    auto mats = [](const std::string& extra) {
        return "materials:\n  air: { rgb: [255,255,255], mu_r: 1 }\n  iron: { rgb: [0,0,255], mu_r: 1000" + extra + " }\n";
    };
    const std::string meshOnly = "  fem:\n    mesh_only: true\n";
    if (runTransient(root / "size_base", img, mats("") + dirichlet, info, meshOnly) != 0) return fail("sizes: base run: " + info.error);
    const std::string base = readText(root / "size_base" / "out" / "Mesh" / "mesh.json");
    std::ostringstream fine;
    fine << ", fem_max_spacing: " << 2.0 * kDx;
    if (runTransient(root / "size_fine", img, mats(fine.str()) + dirichlet, info,
                     meshOnly + "    mesh: { max_growth_ratio: 1.3 }\n") != 0) return fail("sizes: sized run: " + info.error);
    const std::string sized = readText(root / "size_fine" / "out" / "Mesh" / "mesh.json");
    const double edgeBase = jsonAfter(base, base.find("{\"name\":\"iron\""), "mean_edge_m");
    const double edgeFine = jsonAfter(sized, sized.find("{\"name\":\"iron\""), "mean_edge_m");
    if (!(edgeFine < 0.6 * edgeBase) || !(edgeFine <= 2.0 * kDx))
        return fail("sizes: fem_max_spacing not applied: mean edge " + std::to_string(edgeFine / kDx) + " px");
    if (std::fabs(jsonAfter(sized, sized.find("\"size_control\""), "max_growth_ratio") - 1.3) > 1e-12 ||
        base.find("\"max_growth_ratio\":null") == std::string::npos ||
        std::fabs(jsonAfter(sized, sized.find("{\"name\":\"iron\""), "fem_max_spacing_m") / (2.0 * kDx) - 1.0) > 1e-6)
        return fail("sizes: mesh.json does not report the size control");
    // Polar: a ring conductor with a finer size than the default.
    double edge[2] = {0.0, 0.0};
    {
        const int nr = 24, nth = 64;
        cv::Mat lat(nth, nr, CV_8UC3, cv::Scalar(255, 255, 255));
        for (int j = 0; j < nth; ++j)
            for (int i = 8; i < 14; ++i) lat.at<cv::Vec3b>(j, i) = cv::Vec3b(0, 0, 255);
        cv::Mat flipped;
        cv::flip(lat, flipped, 0);
        for (int sizedRun = 0; sizedRun < 2; ++sizedRun) {
            const fs::path dir = root / (sizedRun ? "size_polar_fine" : "size_polar");
            fs::create_directories(dir);
            cv::imwrite((dir / "model.png").string(), flipped);
            {
                std::ofstream c(dir / "config.yaml");
                c << "coordinate_system: polar\npolar_domain: { r_start: 0.01, r_end: 0.05, r_orientation: horizontal, theta_range: 2*pi }\n"
                  << "polar_boundary_conditions:\n  inner: { type: neumann }\n  outer: { type: dirichlet, value: 0 }\n"
                  << "  theta_min: { type: periodic, value: 1 }\n  theta_max: { type: periodic, value: 1 }\n"
                  << "materials:\n  conductor: { rgb: [255, 0, 0], mu_r: 1, jz: 1e6" << (sizedRun ? ", fem_max_spacing: 0.002" : "") << " }\n"
                  << "solver:\n  engine: fem\n  fem:\n    mesh_only: true\n" << (sizedRun ? "    mesh: { max_growth_ratio: 1.4 }\n" : "")
                  << "export: { format: csv, async: false }\n";
            }
            FemEngine eng((dir / "config.yaml").string(), (dir / "model.png").string());
            if (eng.run((dir / "out").string(), &info) != 0) return fail("sizes: polar run: " + info.error);
            const std::string mj = readText(dir / "out" / "Mesh" / "mesh.json");
            if (mj.find("\"quality\":{\"passed\":true") == std::string::npos) return fail("sizes: polar mesh quality failed");
            edge[sizedRun] = jsonAfter(mj, mj.find("{\"name\":\"conductor\""), "mean_edge_m");
        }
        if (!(edge[1] < 0.8 * edge[0]) || !(edge[1] <= 0.002))
            return fail("sizes: polar fem_max_spacing not applied: " + std::to_string(edge[1]) + " m against " + std::to_string(edge[0]));
    }
    // Wrong values are refused before meshing.
    const std::pair<std::string, std::string> wrong[] = {
        {mats(", fem_max_spacing: -1"), ""},
        {mats(", fem_max_spacing: 1e-6"), ""},                // below min_spacing (dx)
        {mats(""), "    mesh: { max_growth_ratio: 1.0 }\n"}};
    for (const auto& w : wrong)
        if (runTransient(root / "size_wrong", img, w.first + dirichlet, info, meshOnly + w.second) == 0 ||
            info.error.find("FEM_UNSUPPORTED") == std::string::npos)
            return fail("sizes: a wrong size was accepted: " + w.first + w.second);
    // More nodes than max_nodes: FEM_MESH_TOO_LARGE, before the angle refinement.
    std::ostringstream tiny;
    tiny << ", fem_max_spacing: " << kDx;
    if (runTransient(root / "size_budget", img, mats(tiny.str()) + dirichlet, info, meshOnly + "    mesh: { max_nodes: 300 }\n") == 0 ||
        info.error.rfind("FEM_MESH_TOO_LARGE", 0) != 0)
        return fail("sizes: the node budget was not reported as FEM_MESH_TOO_LARGE: " + info.error);
    std::cout << "mesh size control: OK iron mean edge " << edgeBase / kDx << " -> " << edgeFine / kDx
              << " px; polar conductor " << edge[0] << " -> " << edge[1] << " m" << std::endl;
    return 0;
}

int main() {
    try {
        const fs::path root = fs::temp_directory_path() / "omfdm_fem_model";
        fs::remove_all(root);
        fs::create_directories(root);
        if (int r = testJzFormula(root)) return r;
        if (int r = testPermeabilityAndMagnets(root)) return r;
        if (int r = testBHTableCurve(root)) return r;
        if (int r = testAntialias(root)) return r;
        if (int r = testPatterns(root)) return r;
        if (int r = testTransientPeriodic(root)) return r;
        if (int r = testTransientAntiperiodic(root)) return r;
        if (int r = testPolarCoax(root)) return r;
        if (int r = testPolarSector(root)) return r;
        if (int r = testPolarSectorTurning(root)) return r;
        if (int r = testPolarSectorForces(root)) return r;
        if (int r = testAxisSeamForces(root)) return r;
        if (int r = testForceRows(root)) return r;
        if (int r = testForceRefinementReport(root)) return r;
        if (int r = testMeshSizeControl(root)) return r;
        std::cout << "All fem_model checks passed." << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << std::endl;
        return 1;
    }
}
