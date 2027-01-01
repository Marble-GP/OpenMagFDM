// Magnets that the slides move: the magnetisation is fixed to the magnet. In
// every case the magnetisation grids after some slides are compared with those
// of the first step, moved and turned here as a rigid body, or with those of
// the full turn for a sector.
#include "MagneticFieldAnalyzer.h"

#include <opencv2/opencv.hpp>
#define _USE_MATH_DEFINES
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

const cv::Vec3b kAir(255, 255, 255), kRed(255, 0, 0), kBlue(0, 0, 255);
const char* const kHeader = "omp: { threads: 1 }\nexport: { async: false }\n";
int checks = 0;

struct Magnetisation { Eigen::MatrixXd x, y; };

// The grids of the first step and after each further one. lattice: RGB, row j at y = j*dy or theta = j*dtheta.
std::vector<Magnetisation> run(const fs::path& root, const std::string& config, const cv::Mat& lattice, int steps) {
    const auto yaml = root / "model.yaml", png = root / "model.png";
    std::ofstream(yaml) << kHeader << config;
    cv::Mat image;
    cv::flip(lattice, image, 0);
    cv::cvtColor(image, image, cv::COLOR_RGB2BGR);
    if (!cv::imwrite(png.string(), image)) throw std::runtime_error("the image was not written");
    MagneticFieldAnalyzer model(yaml.string(), png.string());
    std::vector<Magnetisation> out;
    for (int step = 0; step < steps; ++step) {
        if (step) model.modelAdvanceSlide();
        model.modelPrepareStep(step);
        out.push_back({model.modelMx(), model.modelMy()});
    }
    return out;
}

void same(const Magnetisation& got, const Magnetisation& want, const std::string& what) {
    if (got.x.rows() != want.x.rows() || got.x.cols() != want.x.cols()) throw std::runtime_error(what + ": shape");
    const double scale = std::max(want.x.cwiseAbs().maxCoeff(), want.y.cwiseAbs().maxCoeff());
    const double error = std::max((got.x - want.x).cwiseAbs().maxCoeff(), (got.y - want.y).cwiseAbs().maxCoeff()) / scale;
    if (!(scale > 0.0) || !(error < 1e-9)) throw std::runtime_error(what + ": the magnetisation differs by " + std::to_string(error));
    ++checks;
}

// The content of the rows (or columns) moved by `move` cells round the axis, and turned by `angle`.
Magnetisation moved(const Magnetisation& m, bool rows, int move, double angle) {
    Magnetisation out = m;
    const int H = (int)m.x.rows(), W = (int)m.x.cols(), n = rows ? H : W;
    const double c = std::cos(angle), s = std::sin(angle);
    for (int j = 0; j < H; ++j) for (int i = 0; i < W; ++i) {
        const int to = (((rows ? j : i) + move) % n + n) % n, jt = rows ? to : j, it = rows ? i : to;
        out.x(jt, it) = c * m.x(j, i) - s * m.y(j, i);
        out.y(jt, it) = s * m.x(j, i) + c * m.y(j, i);
    }
    return out;
}

cv::Mat lattice(int rows, int cols, const std::function<cv::Vec3b(int, int)>& colour) {
    cv::Mat out(rows, cols, CV_8UC3);
    for (int j = 0; j < rows; ++j) for (int i = 0; i < cols; ++i) out.at<cv::Vec3b>(j, i) = colour(j, i);
    return out;
}

std::string magnet(const std::string& name, const cv::Vec3b& rgb, const std::string& pattern) {
    std::ostringstream s;
    s << "  " << name << ": { rgb: [" << (int)rgb[0] << ", " << (int)rgb[1] << ", " << (int)rgb[2]
      << "], mu_r: 1.05, magnetization: { Br: 1.2, " << pattern << " } }\n";
    return s.str();
}

// theta on the image rows or columns; r has nr cells.
std::string polar(bool thetaOnRows, const std::string& range, int seam, const std::string& materials,
                  const std::string& transient, double offset = 0.0) {
    std::ostringstream s;
    s.precision(17);
    s << "coordinate_system: polar\npolar_domain: { r_start: 0.01, r_end: 0.05, r_orientation: "
      << (thetaOnRows ? "horizontal" : "vertical") << ", theta_range: " << range << ", theta_offset: " << offset << " }\n"
      << "polar_boundary_conditions:\n  inner: { type: dirichlet, value: 0 }\n  outer: { type: dirichlet, value: 0 }\n"
      << "  theta_min: { type: periodic, value: " << seam << " }\n  theta_max: { type: periodic, value: " << seam << " }\n"
      << "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n" << materials << transient;
    return s.str();
}

std::string slides(const std::string& list) {
    return "transient:\n  enabled: true\n  enable_sliding: true\n  total_steps: 9\n  slides:\n" + list;
}

std::string band(const std::string& direction, int from, int to, int shift, const std::string& wrap = "auto") {
    std::ostringstream s;
    s << "    - { kind: band, direction: " << direction << ", region_start: " << from << ", region_end: " << to
      << ", pixels_per_step: " << shift << ", wrap_mode: " << wrap << " }\n";
    return s.str();
}

struct Pattern { const char *name, *yaml; };
const std::vector<Pattern> kPatterns = {
    {"parallel", "pattern: parallel, angle: 20"},
    {"radial", "pattern: radial"},
    {"tangential", "pattern: tangential, direction: inward"},
    {"halbach_continuous", "pattern: halbach_continuous, p: 4, orientation_offset: 11"},
    {"halbach_continuous outside", "pattern: halbach_continuous, p: 6, field_side: outside, direction: inward"},
    {"radial_array", "pattern: radial_array, p: 6, orientation_offset: 7"},
    {"parallel_array", "pattern: parallel_array, p: 6, orientation_offset: 7, angle: 13"},
    {"parallel_array off the axis", "pattern: parallel_array, p: 4, cx: 0.02, cy: 0.005"},
    {"polar_anisotropy", "pattern: polar_anisotropy, p: 4, R_pc: 0.045"},
    {"custom", "pattern: custom, Mx: \"Hc*x/0.03\", My: \"Hc*theta/3+r*1e6\""},
};

// A full turn: magnets of every pattern turn with the band, forwards and
// backwards, for both orientations of the image; one outside the band stays.
void fullTurn(const fs::path& root) {
    const int nth = 90, nr = 24;
    for (const bool rows : {true, false}) for (const int shift : {17, -17}) for (const auto& p : kPatterns) {
        auto colour = [&](int t, int r) {
            if (r >= 5 && r < 11 && (t < 9 || t >= 80 || (t >= 30 && t < 41))) return kRed;
            return r >= 14 && r < 20 && t >= 20 && t < 33 ? kBlue : kAir;
        };
        const cv::Mat image = rows ? lattice(nth, nr, colour) : lattice(nr, nth, [&](int r, int t) { return colour(t, r); });
        // With r on the rows the image rows of the band count from the top: r cells 0 to 11 are rows 12 to 23.
        const std::string transient = slides(rows ? band("vertical", 0, 12, shift) : band("horizontal", nr - 12, nr, shift));
        // A slide moves the content by +shift theta cells in both orientations.
        const auto both = run(root, polar(rows, "2*pi", 1, magnet("inner", kRed, p.yaml) + magnet("outer", kBlue, p.yaml), transient), image, 7);
        const auto inner = run(root, polar(rows, "2*pi", 1, magnet("inner", kRed, p.yaml), ""), image, 1)[0];
        const auto outer = run(root, polar(rows, "2*pi", 1, magnet("outer", kBlue, p.yaml), ""), image, 1)[0];
        for (int step = 0; step < 7; ++step) {
            Magnetisation want = moved(inner, rows, step * shift, step * shift * 2.0 * M_PI / nth);
            want.x += outer.x; want.y += outer.y;
            same(both[step], want, std::string(p.name) + ", step " + std::to_string(step + 1));
        }
    }
}

// An anti-periodic quarter of a four-pole rotor against the full turn. The
// old slide_* keys wrap as `periodic` whatever the sides are.
void sector(const fs::path& root) {
    const int nth = 24, nr = 16, shift = 7;
    auto colour = [&](int t, int r) { return r >= 5 && r < 11 && t % nth >= 3 && t % nth < 21 ? kRed : kAir; };
    const cv::Mat quarter = lattice(nth, nr, colour), full = lattice(4 * nth, nr, colour);
    const std::string old = "transient: { enabled: true, enable_sliding: true, total_steps: 9, slide_direction: vertical, "
                            "slide_region_start: 0, slide_region_end: 12, slide_pixels_per_step: 7 }\n";
    const std::string alternating = "pattern: parallel_array, p: 4", outward = "pattern: radial_array, p: 4";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {alternating, alternating}, {outward, outward}, {"pattern: parallel, angle: 45", alternating}, {"pattern: radial", outward},
        {"pattern: halbach_continuous, p: 4, field_side: outside", "pattern: halbach_continuous, p: 4, field_side: outside"},
        {"pattern: custom, Mx: \"Hc*cos(atan(1))\", My: \"Hc*sin(atan(1))\"", alternating}};
    for (const auto& [one, all] : cases) {
        const auto want = run(root, polar(true, "2*pi", 1, magnet("m", kRed, all), slides(band("vertical", 0, 12, shift))), full, 9);
        for (const std::string& transient : {slides(band("vertical", 0, 12, shift)), slides(band("vertical", 0, 12, shift, "antiperiodic")), old}) {
            const auto got = run(root, polar(true, "pi/2", -1, magnet("m", kRed, one), transient), quarter, 9);
            for (int step = 0; step < 9; ++step)
                same(got[step], {want[step].x.topRows(nth), want[step].y.topRows(nth)}, "quarter, " + one + ", step " + std::to_string(step + 1));
        }
    }
}

// The first grid line of a polar model at theta_offset is the model turned by that angle.
void thetaOffset(const fs::path& root) {
    const int nth = 72, nr = 16;
    auto at = [&](int turn) {
        return lattice(nth, nr, [&](int t, int r) { const int q = (t - turn + nth) % nth; return r >= 5 && r < 11 && q >= 4 && q < 15 ? kRed : kAir; });
    };
    for (const auto& p : kPatterns) {
        if (std::string(p.name) == "custom") continue;  // its theta runs from 0 to 2*pi in one model and from pi/2 on in the other
        const auto got = run(root, polar(true, "2*pi", 1, magnet("m", kRed, p.yaml), "", M_PI / 2), at(0), 1)[0];
        const auto want = run(root, polar(true, "2*pi", 1, magnet("m", kRed, p.yaml), ""), at(18), 1)[0];
        same(moved(got, true, 18, 0.0), want, std::string("theta_offset, ") + p.name);
    }
}

// Cartesian movers: patterns that depend on the position move with the band or
// the rectangle; an anti-periodic side reverses the magnet that comes round.
void cartesian(const fs::path& root) {
    const int ny = 30, nx = 40;
    const cv::Mat image = lattice(ny, nx, [](int j, int i) { return j >= 8 && j < 16 && i >= 5 && i < 19 ? kRed : kAir; });
    auto config = [&](int seam, const std::string& pattern, const std::string& transient) {
        std::ostringstream s;
        s << "coordinate_system: cartesian\nmesh: { dx: 0.001, dy: 0.001 }\nboundary_conditions:\n"
          << "  left: { type: periodic, value: " << seam << " }\n  right: { type: periodic, value: " << seam << " }\n"
          << "  bottom: { type: dirichlet, value: 0 }\n  top: { type: dirichlet, value: 0 }\n"
          << "materials:\n  air: { rgb: [255, 255, 255], mu_r: 1 }\n" << magnet("m", kRed, pattern) << transient;
        return s.str();
    };
    for (const std::string pattern : {"pattern: parallel, angle: 20", "pattern: radial, cx: 0.012, cy: 0.011",
                                      "pattern: halbach_continuous, p: 4, cx: 0.012, cy: 0.011",
                                      "pattern: parallel_array, p: 4, cx: 0.012, cy: 0.011",
                                      "pattern: custom, Mx: \"Hc*cos(300*x)\", My: \"Hc*sin(200*y)+r*1e6\""}) {
        // Image rows count from the top: the magnet's rows 8 to 15 are image rows 14 to 21.
        for (const int seam : {1, -1}) {
            const auto got = run(root, config(seam, pattern, slides(band("horizontal", 14, 22, 9))), image, 6);
            for (int step = 0; step < 6; ++step) {
                Magnetisation want = moved(got[0], false, 9 * step, 0.0);
                if (seam < 0) for (int i = 0; i < nx; ++i) {
                    const int from = i - 9 * step, rounds = from >= 0 ? 0 : (nx - 1 - from) / nx;
                    if (rounds % 2) { want.x.col(i) *= -1.0; want.y.col(i) *= -1.0; }
                }
                same(got[step], want, "Cartesian band, " + pattern + ", step " + std::to_string(step + 1));
            }
        }
        const auto got = run(root, config(1, pattern, slides("    - { kind: rectangle, rect: [5, 14, 19, 22], dx: 1.5, dy: -2 }\n")), image, 5);
        for (int step = 0; step < 5; ++step)  // dy counts image rows, downwards
            same(got[step], moved(moved(got[0], false, (int)std::lround(1.5 * step), 0.0), true, 2 * step, 0.0),
                 "rectangle, " + pattern + ", step " + std::to_string(step + 1));
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path root = fs::path(argc > 1 ? argv[1] : "magnet_motion_fixture");
        fs::create_directories(root);
        std::ostringstream log;  // the model reports every material
        auto* const console = std::cout.rdbuf(log.rdbuf());
        try {
            fullTurn(root);
            sector(root);
            thetaOffset(root);
            cartesian(root);
        } catch (...) { std::cout.rdbuf(console); throw; }
        std::cout.rdbuf(console);
        std::cout << "magnet motion: " << checks << " grids agree" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << std::endl;
        return 1;
    }
}
