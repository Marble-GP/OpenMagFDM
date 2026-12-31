// The TEAM benchmark problems of benchmarks/team, solved from their YAML files and compared with published values:
//   13  a non-linear magnetostatic model: a plate between two channels in a square coil, 1000 ampere turns. Measured: the
//       average flux density in 25 sections of the steel, for gaps of 0.52 and 0.47 mm (the model's: 0.5 mm)
//   20  the force on the pole of a non-linear model, 5000 ampere turns
// Usage: solver3d_team_tests WORK_FOLDER 13|20 [CONFIG.yaml]   (a configuration of your own: a finer mesh, for example)
#include "machine_case.h"
#include "test_gmsh.h"
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace omfdm::d3;
namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value, double limit) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what << "  value=" << value << "  limit=" << limit << '\n';
    if (!ok) ++failures;
}

// The tetrahedra of a field file with their flux density and material.
struct Field {
    std::vector<double> points, B, material;
    std::vector<int64_t> nodes;
};
Field readField(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(f)), {});
    const size_t raw = data.find("<AppendedData encoding=\"raw\">\n_") + std::strlen("<AppendedData encoding=\"raw\">\n_");
    const auto read = [&](const std::string& name, auto& out) {
        const size_t tag = data.find("Name=\"" + name + "\""), at = data.find("offset=\"", tag);
        require(tag != std::string::npos && at != std::string::npos, "No " + name + " in " + path.u8string());
        const size_t begin = raw + std::stoull(data.substr(at + 8));
        uint64_t bytes = 0;
        std::memcpy(&bytes, data.data() + begin, 8);
        out.resize(bytes / sizeof(out[0]));
        std::memcpy(out.data(), data.data() + begin + 8, bytes);
    };
    Field out;
    read("Points", out.points);
    read("connectivity", out.nodes);
    read("B", out.B);
    read("material", out.material);
    return out;
}

// The mean flux density across the section of a material by the plane x[axis] = at: the flux through it over its area.
struct Section {
    double mean = 0, area = 0;
};
Section across(const Field& f, int material, size_t axis, double at) {
    Section out;
    for (size_t t = 0; t < f.material.size(); ++t) {
        if (int(std::lround(f.material[t])) != material) continue;
        std::array<Vec, 4> x;
        for (size_t k = 0; k < 4; ++k)
            for (size_t i = 0; i < 3; ++i) x[k][i] = f.points[3 * size_t(f.nodes[4 * t + k]) + i];
        std::vector<size_t> below, above;
        for (size_t k = 0; k < 4; ++k) (x[k][axis] < at ? below : above).push_back(k);
        if (below.empty() || above.empty()) continue;
        // the corners in order round the section: a triangle, or a quadrilateral a-c, a-d, b-d, b-c
        std::vector<std::array<size_t, 2>> edges;
        if (below.size() == 2) edges = {{below[0], above[0]}, {below[0], above[1]}, {below[1], above[1]}, {below[1], above[0]}};
        else
            for (size_t a : below)
                for (size_t b : above) edges.push_back({a, b});
        const size_t u = (axis + 1) % 3, v = (axis + 2) % 3;
        std::vector<std::array<double, 2>> corner;
        for (const auto& e : edges) {
            const double s = (at - x[e[0]][axis]) / (x[e[1]][axis] - x[e[0]][axis]);
            corner.push_back({x[e[0]][u] + s * (x[e[1]][u] - x[e[0]][u]), x[e[0]][v] + s * (x[e[1]][v] - x[e[0]][v])});
        }
        double area = 0;
        for (size_t k = 0; k < corner.size(); ++k) {
            const auto &a = corner[k], &b = corner[(k + 1) % corner.size()];
            area += .5 * (a[0] * b[1] - a[1] * b[0]);
        }
        out.area += std::abs(area);
        out.mean += std::abs(area) * f.B[3 * t + axis];
    }
    if (out.area > 0) out.mean /= out.area;
    return out;
}

Json solve(const fs::path& config, const fs::path& output) {
    fs::remove_all(output);
    std::ostringstream log;
    const int code = runMachineCase(config, output, {}, false, log);
    const Json report = readJson(output / "fem_report.json");
    if (code != 0) throw std::runtime_error(report["error"].is_string() ? report["error"].get<std::string>() : log.str());
    std::cout << "  " << report["mesh"]["tetrahedra"] << " tetrahedra, " << report["solver"]["max_newton_iterations"] << " Newton iterations, " << report["seconds"] << " s\n";
    return report;
}
int materialOf(const Json& report, const std::string& name) {
    const auto names = report["materials"].get<std::vector<std::string>>();
    for (size_t k = 0; k < names.size(); ++k)
        if (names[k] == name) return int(k);
    throw std::runtime_error("no material " + name);
}

void team13(const fs::path& config, const fs::path& output) {
    // the sections of the problem's definition: part, axis across the section, place [mm], measured [T] with a gap of 0.52
    // and of 0.47 mm. The places on a face of the steel lie 0.1 mm inside it here.
    struct Place {
        const char* part;
        size_t axis;
        double at, wide, narrow;
    };
    const std::vector<Place> places = {
        {"plate", 2, .1, 1.333, 1.354},   {"plate", 2, 10, 1.329, 1.339},   {"plate", 2, 20, 1.286, 1.304},   {"plate", 2, 30, 1.225, 1.245},  {"plate", 2, 40, 1.129, 1.138},
        {"plate", 2, 50, .985, .982},     {"plate", 2, 60, .655, .674},     {"right", 0, 2.2, .259, .263},    {"right", 0, 10, .453, .451},    {"right", 0, 20, .554, .563},
        {"right", 0, 30, .637, .641},     {"right", 0, 40, .698, .706},     {"right", 0, 50, .755, .763},     {"right", 0, 60, .809, .819},    {"right", 0, 80, .901, .907},
        {"right", 0, 100, .945, .958},    {"right", 0, 110, .954, .968},    {"right", 0, 122, .956, .968},    {"right", 2, 59.9, .960, .971},  {"right", 2, 50, .965, .973},
        {"right", 2, 40, .970, .982},     {"right", 2, 30, .974, .985},     {"right", 2, 20, .981, .991},     {"right", 2, 10, .984, .995},    {"right", 2, .1, .985, .995}};
    const Json report = solve(config, output);
    const Field field = readField(output / "Fields" / "step_0000.vtu");
    std::cout << "  no.  part   axis  place[mm]  computed[T]  measured[T], gap 0.52 / 0.47 mm\n" << std::fixed;
    double worst = 0, sum = 0;
    for (size_t k = 0; k < places.size(); ++k) {
        const Place& p = places[k];
        const Section s = across(field, materialOf(report, p.part), p.axis, p.at * 1e-3);
        const double b = std::abs(s.mean), middle = .5 * (p.wide + p.narrow), off = b / middle - 1;
        std::cout << "  " << std::setw(3) << k + 1 << "  " << p.part << "    " << "xyz"[p.axis] << "  " << std::setprecision(1) << std::setw(8) << p.at << std::setprecision(3) << std::setw(12) << b << std::setw(12) << p.wide
                  << " / " << p.narrow << "   " << std::showpos << std::setprecision(1) << 100 * off << " %" << std::noshowpos << '\n';
        check(std::abs(s.area / 160e-6 - 1) < .01, "the section's area over 3.2 x 50 mm", s.area / 160e-6 - 1, .01);
        worst = std::max(worst, std::abs(off));
        sum += off * off;
    }
    std::cout << std::defaultfloat << std::setprecision(4);
    check(std::sqrt(sum / double(places.size())) < .03, "TEAM 13: root mean square difference from the measurements", std::sqrt(sum / double(places.size())), .03);
    check(worst < .08, "TEAM 13: largest difference", worst, .08);
}

void team20(const fs::path& config, const fs::path& output) {
    const Json report = solve(config, output);
    const Field field = readField(output / "Fields" / "step_0000.vtu");
    // the force on the pole: four times that on the quarter's
    std::ifstream f(output / "Forces" / "forces.csv");
    double force = NAN;
    for (std::string line; std::getline(f, line);) {
        std::vector<std::string> cell;
        std::string c;
        for (std::stringstream s(line); std::getline(s, c, ',');) cell.push_back(c);
        if (cell.size() > 5 && cell[0] == "0" && cell[2] == "pole") force = -4 * std::stod(cell[5]);
    }
    const double pole = std::abs(across(field, materialOf(report, "pole"), 2, .075).mean), yoke = std::abs(across(field, materialOf(report, "yoke"), 2, .075).mean);
    std::cout << "  force on the pole " << force << " N (reference 80.1), flux density in the pole " << pole << " T (2.05), in the yoke's leg " << yoke << " T (0.46)\n";
    check(std::abs(force / 80.1 - 1) < .04, "TEAM 20: the force on the pole", force / 80.1 - 1, .04);
    check(std::abs(pole / 2.05 - 1) < .02, "TEAM 20: the pole's flux density", pole / 2.05 - 1, .02);
    check(std::abs(yoke / .46 - 1) < .02, "TEAM 20: the flux density in the yoke's leg", yoke / .46 - 1, .02);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string which = argc > 2 ? argv[2] : "";
        require(which == "13" || which == "20", "Usage: solver3d_team_tests WORK_FOLDER 13|20 [CONFIG.yaml]");
        const fs::path config = argc > 3 ? fs::path(argv[3]) : fs::path(OMFDM_TEAM_DIR) / ("team" + which + ".yaml"), output = fs::path(argv[1]) / ("team" + which);
        if (testGmsh().empty()) {
            std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): skipped\n";
            return 0;
        }
        fs::create_directories(argv[1]);
        (which == "13" ? team13 : team20)(config, output);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
