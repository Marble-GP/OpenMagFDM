// Iron loss: the loss of known signals in closed form, and sweeps of the 2D
// FDM and FEM whose losses follow from those of another sweep: a current with
// harmonics, a cylinder that turns in a uniform field, the same relative
// motion with the other part moving, a sector and the full turn, chunks.
#include "FemEngine.h"
#include "IronLoss.h"
#include "MagneticFieldAnalyzer.h"

#include <opencv2/opencv.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using omfdm::IronLossRecord;
using omfdm::IronLossResult;

namespace {

int checks = 0;

// Drops what the solvers report. The chunks of a sweep write to std::cout from
// several threads at once: a string stream in its place would break the heap.
struct Silence : std::streambuf {
    int_type overflow(int_type c) override { return traits_type::not_eof(c); }
};

void near(double got, double want, double tolerance, const std::string& what) {
    if (!(std::abs(got - want) <= tolerance * std::max(std::abs(want), 1e-30))) {
        std::ostringstream s;
        s << what << ": " << got << ", not " << want << " (off by " << 100 * (got / want - 1) << " %)";
        throw std::runtime_error(s.str());
    }
    ++checks;
}
void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
    ++checks;
}
void fails(const std::function<void()>& run, const std::string& part) {
    try { run(); }
    catch (const std::exception& e) {
        expect(std::string(e.what()).find(part) != std::string::npos, "the error names another cause: " + std::string(e.what()));
        return;
    }
    throw std::runtime_error("no error with " + part);
}

// ---- signals -------------------------------------------------------------

const double kC1 = 120, kC2 = 0.7, kK = 1.8, kT = 0.02;
double loss(double n, double major, double minor = 0) {
    const double f = n / kT;
    return kC1 * f * (std::pow(major, kK) + std::pow(minor, kK)) + kC2 * f * f * (major * major + minor * minor);
}
IronLossResult ofSignal(int steps, int components, const std::function<void(double phase, double* b)>& signal, int maxHarmonic = 0, int skip = 0) {
    omfdm::IronLossSettings s;
    s.period = kT;
    s.steps = steps;
    s.totalSteps = steps + skip;
    s.maxHarmonic = maxHarmonic;
    IronLossRecord record(s, {{"iron", kC1, kC2, kK}}, {0, 0}, {2.0, 3.0}, components);
    for (int m = 0; m < steps; ++m) {
        double b[3] = {0, 0, 0};
        signal(2 * M_PI * m / steps, b);
        for (size_t p = 0; p < 2; ++p) record.set(m + skip, p, b);
    }
    return omfdm::ironLoss(record);
}

void signals() {
    for (const int steps : {12, 31, 36, 90, 97, 360}) {
        const std::string at = " with " + std::to_string(steps) + " steps";
        // along one line, with a mean value; 5 m^2 of iron
        auto r = ofSignal(steps, 2, [](double w, double* b) { b[0] = 0.9 + 0.8 * std::cos(w + 0.3); b[1] = -0.2 + 0.6 * std::cos(w + 0.3); });
        near(r.rows[0].total(), 5 * loss(1, 1.0), 1e-5, "alternating" + at);
        near(r.rows[0].hysteresis, 5 * kC1 / kT, 1e-5, "alternating, hysteresis" + at);
        near(r.rows[0].eddy, 5 * kC2 / kT / kT, 1e-5, "alternating, eddy currents" + at);
        near(r.rows[0].maxDensity, loss(1, 1.0), 1e-5, "alternating, largest density" + at);
        expect(r.warnings.empty(), "a warning for a periodic signal" + at);
        // turning
        r = ofSignal(steps, 2, [](double w, double* b) { b[0] = 1.3 * std::cos(w); b[1] = 1.3 * std::sin(w); });
        near(r.rows[0].total(), 5 * loss(1, 1.3, 1.3), 1e-5, "turning" + at);
        // two harmonics, each on an ellipse of its own, in a tilted plane of space
        r = ofSignal(steps, 3, [](double w, double* b) {
            const double u = 1.1 * std::cos(w) + 0.05 * std::cos(5 * w + 1), v = -0.4 * std::sin(w) + 0.2 * std::sin(5 * w + 1);
            b[0] = 0.6 * u; b[1] = v; b[2] = 0.8 * u;
        });
        near(r.rows[0].total(), 5 * (loss(1, 1.1, 0.4) + loss(5, 0.2, 0.05)), 1e-5, "two ellipses" + at);
        near(r.harmonics[0][4].eddy + r.harmonics[0][4].hysteresis, 5 * loss(5, 0.2, 0.05), 1e-4, "the fifth harmonic" + at);
        near(r.harmonics[0][0].amplitude, std::hypot(1.1, 0.4), 1e-5, "the amplitude of the first harmonic" + at);
        r = ofSignal(steps, 2, [](double w, double* b) { b[0] = std::cos(w) + 0.3 * std::cos(5 * w); }, 4);
        near(r.rows[0].total(), 5 * loss(1, 1.0), 1e-5, "max_harmonic" + at);
        expect(r.harmonics[0].size() == 4, "max_harmonic: the number of harmonics" + at);
    }
    // the highest harmonic of an even number of steps
    auto r = ofSignal(16, 1, [](double w, double* b) { b[0] = 0.5 * std::cos(8 * w); });
    near(r.rows[0].total(), 5 * loss(8, 0.5), 1e-5, "the highest harmonic");
    // only the last steps are the period
    r = ofSignal(24, 2, [](double w, double* b) { b[1] = std::sin(w); }, 0, 17);
    near(r.rows[0].total(), 5 * loss(1, 1.0), 1e-5, "steps before the period");
    // half a period
    r = ofSignal(36, 2, [](double w, double* b) { b[0] = std::cos(w / 2); });
    expect(r.closure > 2 && r.warnings.size() == 1 && r.warnings[0].find("does not repeat") != std::string::npos, "no warning for half a period");

    // a point without a value in one step is left out
    omfdm::IronLossSettings s;
    s.period = kT;
    s.steps = s.totalSteps = 12;
    IronLossRecord record(s, {{"iron", kC1, kC2, kK}, {"other", 1, 1, 2}}, {0, 0}, {2.0, 3.0}, 1);
    for (int m = 0; m < 12; ++m)
        for (size_t p = 0; p < 2; ++p) {
            const double b = std::cos(2 * M_PI * m / 12);
            if (p == 0 || m != 7) record.set(m, p, &b);
        }
    r = omfdm::ironLoss(record);
    near(r.rows[0].total(), 2 * loss(1, 1.0), 1e-5, "a point left out");
    near(r.rows[0].meanDensity(), loss(1, 1.0), 1e-5, "a point left out: the mean density");
    expect(r.rows[0].leftOut == 1 && r.warnings.size() == 2, "a point left out and a material without points: two warnings");
    r.multiply(4);
    near(r.sum().total(), 8 * loss(1, 1.0), 1e-5, "copies of a sector");

    near(omfdm::ironLossLaw("m", 2, 3, 1.6, "W/kg", 7650).c2, 3 * 7650, 1e-12, "W/kg");
    fails([] { omfdm::ironLossLaw("m", 2, 3, 1.6, "W/kg", 0); }, "materials.m.iron_loss.density");
    fails([] { omfdm::ironLossLaw("m", 2, 3, 1.6, "W/lb", 0); }, "materials.m.iron_loss.unit");
    fails([] { omfdm::ironLossLaw("m", -2, 3, 1.6, "W/m3", 0); }, "c1 and c2");
    fails([] { omfdm::ironLossLaw("m", 2, 3, 0, "W/m3", 0); }, "materials.m.iron_loss.k");
}

// ---- sweeps --------------------------------------------------------------

const cv::Vec3b kAir(255, 255, 255), kIron(0, 0, 255), kFixed(0, 128, 0), kRed(255, 0, 0), kPink(255, 0, 128);

cv::Mat lattice(int rows, int cols, const std::function<cv::Vec3b(int, int)>& colour) {
    cv::Mat out(rows, cols, CV_8UC3);
    for (int j = 0; j < rows; ++j) for (int i = 0; i < cols; ++i) out.at<cv::Vec3b>(j, i) = colour(j, i);
    return out;
}

struct Loss { double area = 0, hysteresis = 0, eddy = 0, total = 0, mean = 0, max = 0; };
using Losses = std::map<std::string, Loss>;

Losses read(const fs::path& file) {
    std::ifstream in(file);
    expect(in.good(), "no " + file.string());
    std::string line;
    std::getline(in, line);
    expect(line == "material,area_m2,hysteresis_W_per_m,eddy_W_per_m,total_W_per_m,mean_W_per_m3,max_W_per_m3", "the header of iron_loss.csv: " + line);
    Losses out;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string name, value;
        std::getline(s, name, ',');
        std::vector<double> v;
        while (std::getline(s, value, ',')) v.push_back(std::stod(value));
        expect(v.size() == 6, "a row of iron_loss.csv: " + line);
        out[name] = {v[0], v[1], v[2], v[3], v[4], v[5]};
    }
    return out;
}

// lattice: RGB, row j at y = j*dy or theta = j*dtheta
Losses run(const fs::path& root, const std::string& name, const std::string& config, const cv::Mat& grid, bool fem) {
    const fs::path dir = root / (name + (fem ? "_fem" : "_fdm"));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const auto yaml = dir / "model.yaml", png = dir / "model.png";
    std::ofstream(yaml) << "omp: { threads: 2 }\nexport: { async: false, format: csv }\n"
                        << (fem ? "solver: { engine: fem }\n" : "") << config;
    cv::Mat image;
    cv::flip(grid, image, 0);
    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
    expect(cv::imwrite(png.string(), image), "the image was not written");
    if (fem) {
        omfdm::fem::FemEngineResult info;
        omfdm::fem::FemEngine engine(yaml.string(), png.string());
        if (engine.run(dir.string(), &info) != 0) throw std::runtime_error(name + ": " + info.error);
    } else {
        MagneticFieldAnalyzer model(yaml.string(), png.string());
        model.performTransientAnalysis(dir.string());
    }
    expect(fs::exists(dir / "IronLoss" / "harmonics.csv") && fs::exists(dir / "IronLoss" / "iron_loss.json") && fs::exists(dir / "IronLoss" / "density.csv"),
           name + ": a result file is missing");
    return read(dir / "IronLoss" / "iron_loss.csv");
}

const char* const kLoss = "iron_loss: { c1: 100, c2: 0.5, k: 1.7 }";
const char* const kWalls = "boundary_conditions:\n  left: { type: dirichlet, value: 0 }\n  right: { type: dirichlet, value: 0 }\n"
                           "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n";

// A coil round an iron core whose current has harmonics: every harmonic adds its own loss.
void current(const fs::path& root, bool fem) {
    const cv::Mat grid = lattice(40, 48, [](int j, int i) {
        if (j >= 10 && j < 30 && i >= 18 && i < 30) return kIron;
        if (j >= 12 && j < 28 && i >= 12 && i < 18) return kRed;
        if (j >= 12 && j < 28 && i >= 30 && i < 36) return kPink;
        return kAir;
    });
    auto config = [&](const std::string& i, const std::string& block, const std::string& law) {
        return "coordinate_system: cartesian\nmesh: { dx: 0.001, dy: 0.001 }\n" + std::string(kWalls) +
               "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n  core: { rgb: [0, 0, 255], mu_r: 500, " + law + " }\n"
               "  plus: { rgb: [255, 0, 0], mu_r: 1, jz: \"5e6*(" + i + ")\" }\n  minus: { rgb: [255, 0, 128], mu_r: 1, jz: \"-5e6*(" + i + ")\" }\n"
               "transient: { enabled: true, enable_sliding: false, total_steps: 15 }\n" + block;
    };
    const std::string wave = "cos(2*pi*$step/12)", third = wave + "+0.4*cos(6*pi*$step/12+1)", block = "iron_loss: { period: \"1/50\", steps: 12 }\n";
    const auto one = run(root, "current", config(wave, block, kLoss), grid, fem), three = run(root, "third", config(third, block, kLoss), grid, fem);
    const double tolerance = 1e-4;
    near(one.at("core").area, 20 * 12 * 1e-6, 1e-9, "the area of the core");
    expect(one.at("core").total > 0 && one.at("core").max > one.at("core").mean, "no loss in the core");
    near(three.at("core").hysteresis, one.at("core").hysteresis * (1 + 3 * std::pow(0.4, 1.7)), tolerance, "hysteresis with a third harmonic");
    near(three.at("core").eddy, one.at("core").eddy * (1 + 9 * 0.16), tolerance, "eddy currents with a third harmonic");
    near(three.at("_TOTAL").total, three.at("core").total, 1e-9, "the total");
    const auto first = run(root, "first", config(third, "iron_loss: { period: 0.02, steps: 12, max_harmonic: 2 }\n", kLoss), grid, fem);
    near(first.at("core").total, one.at("core").total, tolerance, "max_harmonic: 2");
    const auto faster = run(root, "faster", config(wave, "iron_loss: { period: 0.01, steps: 12 }\n", "iron_loss: { c1: 0.02, c2: 1e-4, k: 1.7, unit: W/kg, density: 5000 }"), grid, fem);
    near(faster.at("core").hysteresis, 2 * one.at("core").hysteresis, tolerance, "hysteresis at twice the frequency");
    near(faster.at("core").eddy, 4 * one.at("core").eddy, tolerance, "eddy currents at twice the frequency");
    // coefficients from a preset, one of them changed by the material
    std::string preset = config(wave, block, "preset: steel, iron_loss: { c2: 1.5 }");
    preset = "material_presets:\n  steel: { mu_r: 500, " + std::string(kLoss) + " }\n" + preset;
    preset.replace(preset.find("mu_r: 500, preset"), 11, "");
    const auto steel = run(root, "preset", preset, grid, fem);
    near(steel.at("core").hysteresis, one.at("core").hysteresis, 1e-9, "hysteresis with the coefficients of a preset");
    near(steel.at("core").eddy, 3 * one.at("core").eddy, 1e-6, "eddy currents with a coefficient over that of the preset");

    // Iron on a side of the model, and one half of the model with the plane of symmetry through the middle of the iron:
    // the pixels on a side count by their halves. (The FEM meshes the half otherwise than the whole.)
    auto part = [](int first) {
        return [first](int j, int column) {
            const int i = std::abs(column + first - 24);
            if (j < 20 && i <= 10) return kIron;
            return j >= 2 && j < 18 && i > 10 && i <= 16 ? (column + first < 24 ? kRed : kPink) : kAir;
        };
    };
    const auto whole = run(root, "whole", config(wave, block, kLoss), lattice(40, 49, part(0)), fem), half = run(root, "mirror", config(wave, block, kLoss), lattice(40, 25, part(24)), fem);
    near(whole.at("core").area, 21 * 19.5 * 1e-6, 1e-9, "the area of iron on a side");
    near(2 * half.at("core").area, whole.at("core").area, 1e-9, "the area of iron on a plane of symmetry");
    near(2 * half.at("core").total, whole.at("core").total, fem ? 0.02 : 1e-3, "the loss of a half model");
}

std::string polar(const std::string& range, int seam, const std::string& materials, const std::string& transient, const std::string& block, double from = 0.01) {
    std::ostringstream s;
    s << "coordinate_system: polar\npolar_domain: { r_start: " << from << ", r_end: 0.05, r_orientation: horizontal, theta_range: " << range << " }\n"
      << "polar_boundary_conditions:\n  inner: { type: dirichlet, value: 0 }\n  outer: { type: dirichlet, value: 0 }\n"
      << "  theta_min: { type: periodic, value: " << seam << " }\n  theta_max: { type: periodic, value: " << seam << " }\n"
      << "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n" << materials << transient << block;
    return s.str();
}
std::string turning(int from, int to, int shift, int steps, const std::string& more = "") {
    std::ostringstream s;
    s << "transient:\n  enabled: true\n  enable_sliding: true\n  total_steps: " << steps << "\n" << more
      << "  slides:\n    - { kind: band, direction: vertical, region_start: " << from << ", region_end: " << to << ", pixels_per_step: " << shift << " }\n";
    return s.str();
}
const std::string kMagnet = "  magnet: { rgb: [255, 0, 0], mu_r: 1.05, magnetization: { Br: 1.2, pattern: halbach_continuous, p: 2 } }\n";

// A ring of a material with the permeability of air that turns in the uniform
// field inside a ring magnet with two poles: every point sees a field of a
// constant strength that turns, the resting ring a constant field.
void ring(const fs::path& root, bool fem) {
    const int nth = 72, nr = 48;
    const cv::Mat grid = lattice(nth, nr, [](int, int r) { return r >= 14 && r < 22 ? kIron : r >= 26 && r < 30 ? kFixed : r >= 34 && r < 42 ? kRed : kAir; });
    const std::string materials = "  rotor: { rgb: [0, 0, 255], mu_r: 1, " + std::string(kLoss) + " }\n  stator: { rgb: [0, 128, 0], mu_r: 1, " + kLoss + " }\n" + kMagnet;
    const auto got = run(root, "ring", polar("2*pi", 1, materials, turning(0, 24, 3, 24), "iron_loss: { period: 0.02 }\n", 0.002), grid, fem);
    // |B| from the eddy current loss gives the hysteresis loss
    const double f = 50, squares = got.at("rotor").eddy / got.at("rotor").area / (2 * 0.5 * f * f);
    expect(squares > 0.01, "no field in the ring");
    near(got.at("rotor").hysteresis, got.at("rotor").area * 2 * 100 * f * std::pow(squares, 1.7 / 2), 0.01, "hysteresis of a turning ring");
    expect(got.at("stator").total < (fem ? 2e-3 : 1e-6) * got.at("rotor").total, "a loss in the resting ring: " + std::to_string(got.at("stator").total / got.at("rotor").total));

    // iron up to both ends of the model: the last pixel lies on r_end, the first on r_start, each with half its width
    const cv::Mat ends = lattice(nth, nr, [](int, int r) { return r < 14 ? kIron : r >= 42 ? kFixed : r >= 34 ? kRed : kAir; });
    const auto edge = run(root, "ends", polar("2*pi", 1, materials, turning(0, 24, 3, 24), "iron_loss: { period: 0.02 }\n", 0.002), ends, fem);
    const double dr = (0.05 - 0.002) / (nr - 1), inside = 0.002 + 13.5 * dr, outside = 0.002 + 41.5 * dr, pi = std::acos(-1.0);
    near(edge.at("rotor").area, pi * (inside * inside - 0.002 * 0.002), 1e-9, "the area of iron from r_start");
    near(edge.at("stator").area, pi * (0.05 * 0.05 - outside * outside), 1e-9, "the area of iron up to r_end");
}

// Teeth and a magnet that turn against each other: the same losses whichever turns, and in chunks. (The FEM meshes
// a moving part anew in every step; the harmonics this adds are about 1 % on this coarse mesh.)
void relative(const fs::path& root, bool fem) {
    const int nth = 72, nr = 32;
    const cv::Mat grid = lattice(nth, nr, [](int t, int r) {
        if (r >= 3 && r < 14) return t % 18 >= 4 && t % 18 < 13 ? kIron : kAir;
        return r >= 19 && r < 26 ? kRed : kAir;
    });
    const std::string materials = "  teeth: { rgb: [0, 0, 255], mu_r: 200, " + std::string(kLoss) + " }\n" + kMagnet, block = "iron_loss: { period: 0.02 }\n";
    const auto teeth = run(root, "teeth", polar("2*pi", 1, materials, turning(0, 16, 3, 24), block), grid, fem);
    const auto magnet = run(root, "magnet", polar("2*pi", 1, materials, turning(16, 32, -3, 24), block), grid, fem);
    expect(teeth.at("teeth").total > 0, "no loss in the teeth");
    near(magnet.at("teeth").hysteresis, teeth.at("teeth").hysteresis, fem ? 0.02 : 1e-4, "hysteresis with the magnet turning");
    near(magnet.at("teeth").eddy, teeth.at("teeth").eddy, fem ? 0.02 : 1e-4, "eddy currents with the magnet turning");
    const auto chunks = run(root, "chunks", polar("2*pi", 1, materials, turning(0, 16, 3, 24, "  parallel_chunks: 3\n"), block), grid, fem);
    near(chunks.at("teeth").total, teeth.at("teeth").total, 1e-4, "a sweep in chunks");

    // half of it, with anti-periodic sides
    const auto half = run(root, "half", polar("pi", -1, materials, turning(0, 16, 3, 24), block), grid.rowRange(0, nth / 2).clone(), fem);
    near(2 * half.at("teeth").area, teeth.at("teeth").area, 1e-9, "the area of the half model");
    near(2 * half.at("teeth").hysteresis, teeth.at("teeth").hysteresis, fem ? 0.02 : 1e-4, "hysteresis of the half model");
    near(2 * half.at("teeth").eddy, teeth.at("teeth").eddy, fem ? 0.02 : 1e-4, "eddy currents of the half model");
}

// The same along a line, with the sides of the band periodic, and a block that goes to and fro.
void line(const fs::path& root, bool fem) {
    const int nx = 48, ny = 36;
    auto config = [&](int seam, const std::string& slide, int steps) {
        std::ostringstream s;
        s << "coordinate_system: cartesian\nmesh: { dx: 0.001, dy: 0.001 }\nboundary_conditions:\n"
          << "  left: { type: periodic, value: " << seam << " }\n  right: { type: periodic, value: " << seam << " }\n"
          << "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n"
          << "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n  iron: { rgb: [0, 0, 255], mu_r: 300, " << kLoss << " }\n"
          << "  magnet: { rgb: [255, 0, 0], mu_r: 1.05, magnetization: { Br: 1.2, pattern: parallel, angle: 70 } }\n"
          << "transient:\n  enabled: true\n  enable_sliding: true\n  total_steps: " << steps << "\n  slides:\n    - { " << slide << " }\n"
          << "iron_loss: { period: 0.02 }\n";
        return s.str();
    };
    const cv::Mat grid = lattice(ny, nx, [](int j, int i) {
        if (j >= 8 && j < 16 && i >= 5 && i < 19) return kIron;
        return j >= 21 && j < 28 && i >= 14 && i < 30 ? kRed : kAir;
    });
    // Image rows count from the top: rows 21 to 27 of the magnet are image rows 8 to 14, the iron's image rows 20 to 27.
    for (const int seam : {1, -1}) {
        const int steps = seam > 0 ? 16 : 32; // once round, or twice with anti-periodic sides
        const std::string at = seam > 0 ? " (periodic)" : " (anti-periodic)";
        const auto iron = run(root, "iron" + std::to_string(steps), config(seam, "kind: band, direction: horizontal, region_start: 18, region_end: 36, pixels_per_step: 3", steps), grid, fem);
        const auto magnet = run(root, "mover" + std::to_string(steps), config(seam, "kind: band, direction: horizontal, region_start: 0, region_end: 18, pixels_per_step: -3", steps), grid, fem);
        expect(iron.at("iron").total > 0, "no loss in the moving iron");
        near(magnet.at("iron").hysteresis, iron.at("iron").hysteresis, fem ? 0.02 : 1e-3, "hysteresis with the magnet moving" + at);
        near(magnet.at("iron").eddy, iron.at("iron").eddy, fem ? 0.02 : 1e-3, "eddy currents with the magnet moving" + at);
    }
    // steps of +2 and -2 pixels in turns of four: back at the start after eight
    const std::string swing = "\"2*(1-2*floor(($step%8)/4))\"";
    const auto iron = run(root, "swing_iron", config(1, "kind: rectangle, rect: [3, 19, 21, 29], dx: " + swing + ", dy: 0", 8), grid, fem);
    const auto magnet = run(root, "swing_magnet", config(1, "kind: rectangle, rect: [12, 7, 32, 16], dx: \"-2*(1-2*floor(($step%8)/4))\", dy: 0", 8), grid, fem);
    near(magnet.at("iron").total, iron.at("iron").total, fem ? 0.03 : 1e-3, "a block that goes to and fro");
}

void errors(const fs::path& root) {
    const cv::Mat grid = lattice(12, 12, [](int j, int i) { return j > 3 && j < 8 && i > 3 && i < 8 ? kIron : kAir; });
    auto config = [&](const std::string& law, const std::string& block, const std::string& transient = "transient: { enabled: true, enable_sliding: false, total_steps: 6 }\n") {
        return "coordinate_system: cartesian\nmesh: { dx: 0.001, dy: 0.001 }\n" + std::string(kWalls) + "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n  core: { rgb: [0, 0, 255], mu_r: 500" +
               law + " }\n" + transient + block;
    };
    const std::string law = std::string(", ") + kLoss, block = "iron_loss: { period: 0.02 }\n";
    for (const bool fem : {false, true}) {
        auto go = [&](const std::string& c) { return [&root, &grid, c, fem] { run(root, "error", c, grid, fem); }; };
        fails(go(config(law, "iron_loss: { steps: 6 }\n")), "iron_loss.period");
        fails(go(config(law, "iron_loss: { period: 0.02, steps: 7 }\n")), "iron_loss.steps");
        fails(go(config(law, "iron_loss: { period: 0.02, periods: 7 }\n")), "unknown key periods");
        fails(go(config(law, "iron_loss: { period: T }\n")), "iron_loss.period: 'T'");
        fails(go(config("", block)), "no material has coefficients");
        fails(go(config(", iron_loss: { c1: 1, c2: 1 }", block)), "k is missing");
        fails(go(config(", iron_loss: { c1: 1, c2: 1, k: 2, kh: 3 }", block)), "unknown key kh");
        // coefficients alone, and a block without a transient analysis, calculate nothing
        fails(go(config(law, "")), "a result file is missing");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path root = fs::path(argc > 1 ? argv[1] : "iron_loss_fixture");
        const std::string part = argc > 2 ? argv[2] : "";
        fs::create_directories(root);
        Silence silence;  // the solvers report every step
        auto* const console = std::cout.rdbuf(&silence);
        try {
            if (part.empty() || part == "signals") signals();
            if (part.empty() || part == "errors") errors(root);
            for (const bool fem : {false, true}) {
                if (!part.empty() && part != (fem ? "fem" : "fdm")) continue;
                current(root, fem);
                ring(root, fem);
                relative(root, fem);
                line(root, fem);
            }
        } catch (...) { std::cout.rdbuf(console); throw; }
        std::cout.rdbuf(console);
        std::cout << "iron loss: " << checks << " checks passed" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
