// Iron loss (iron_loss, case_loss.h) of the 3D runs against closed forms, from the YAML to IronLoss/*.
//   reader    the keys and their refusals
//   section   a prism model: a turning magnet inside a standing ring and a standing Halbach ring round a turning one, laminated,
//             and its anti-periodic half
//   rotor     the same machine as tetrahedra with a sliding surface, the turning ring wound of tape
//   still     tetrahedra that keep their mesh: a coil current with a third harmonic
//   moving    a block that goes to and fro past a magnet, meshed anew at every position, and the magnet past the block
#include "case_loss.h"
#include "test_gmsh.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
int failures = 0;
constexpr double pi = 3.14159265358979323846, mu0 = 4e-7 * pi;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
void near(double value, double want, double tolerance, const std::string& what) {
    std::ostringstream s;
    s << what << ": " << value << " against " << want;
    check(std::abs(value / want - 1) < tolerance, s.str(), value / want - 1, tolerance);
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}
void refuses(const std::string& what, const std::function<void()>& run, const std::string& expect) {
    try {
        run();
        check(false, what + " (accepted)");
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expect) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(": ") + e.what()));
    }
}
// an array of a .vtu file
template <class T> std::vector<T> vtuArrayOf(const fs::path& path, const std::string& name) {
    std::ifstream f(path, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(f)), {}), start = "<AppendedData encoding=\"raw\">\n_";
    const size_t raw = data.find(start), tag = data.find("Name=\"" + name + "\""), at = data.find("offset=\"", tag);
    require(raw != std::string::npos && tag < raw && at < raw, "No " + name + " in " + path.u8string());
    const size_t begin = raw + start.size() + std::stoull(data.substr(at + 8, 24));
    uint64_t bytes = 0;
    std::memcpy(&bytes, data.data() + begin, 8);
    std::vector<T> out(size_t(bytes) / sizeof(T));
    std::memcpy(out.data(), data.data() + begin + 8, size_t(bytes));
    return out;
}

struct Losses {
    Json report;
    std::string log;
    fs::path folder;
    std::map<std::string, std::map<std::string, double>> rows; // iron_loss.csv: material -> column -> value
    double of(const std::string& material, const char* column) const { return rows.at(material).at(column); }
};
Losses runCase(const fs::path& dir, const std::string& name, const std::string& yaml) {
    Losses out;
    out.folder = dir / ("out-" + name);
    fs::remove_all(out.folder);
    write(dir / (name + ".yaml"), yaml);
    std::ostringstream log;
    const int code = runMachineCase(dir / (name + ".yaml"), out.folder, {}, false, log);
    out.log = log.str();
    out.report = readJson(out.folder / "fem_report.json");
    if (code != 0) throw std::runtime_error(name + ": " + (out.report["error"].is_string() ? out.report["error"].get<std::string>() : out.log));
    std::ifstream f(out.folder / "IronLoss" / "iron_loss.csv");
    std::string line, cell;
    std::getline(f, line);
    std::vector<std::string> names;
    for (std::stringstream s(line); std::getline(s, cell, ',');) names.push_back(cell);
    while (std::getline(f, line)) {
        std::stringstream s(line);
        std::string material;
        std::getline(s, material, ',');
        for (size_t k = 1; std::getline(s, cell, ',') && k < names.size(); ++k) out.rows[material][names[k]] = std::stod(cell);
    }
    return out;
}

// 50 Hz, the coefficients of every test
constexpr double T = .02, c1 = 180, c2 = 1.5, kExponent = 1.6;
const std::string kLoss = "iron_loss: {c1: 180, c2: 1.5, k: 1.6}";
double hysteresis(double f, double B) { return c1 * f * std::pow(B, kExponent); }
double eddy(double f, double B) { return c2 * f * f * B * B; }

void reader(const fs::path& dir) {
    write(dir / "model.geo", "// solids");
    const auto yaml = [&](const std::string& law, const std::string& loss, const std::string& steps = "transient: {enabled: true, total_steps: 30}\n") {
        return "dimension: 3\nmesh_3d: {cad: model.geo, parts: {yoke: 1, coil: 2}}\nmaterials:\n  air: {mu_r: 1}\n  yoke: {mu_r: 900" + law +
               "}\n  coil: {jz: 1e6}\n" + steps + loss;
    };
    const auto read = [&](const std::string& text) {
        write(dir / "reader.yaml", text);
        return readMachineCase(dir / "reader.yaml");
    };
    const auto no = [&](const std::string& what, const std::string& text, const std::string& expect) { refuses(what, [&] { read(text); }, expect); };
    const std::string law = ", " + kLoss, block = "iron_loss: {period: 0.02, steps: 24}\n";
    {
        const MachineCase c = read(yaml(law, block));
        check(c.ironLoss && c.ironLoss->period == .02 && c.ironLoss->steps == 24 && c.ironLoss->firstStep() == 6 && c.ironLoss->harmonics() == 12, "the last steps are the period");
        check(c.materials[1].loss && c.materials[1].loss->c1 == 180 && c.materials[1].loss->k == 1.6 && !c.materials[2].loss, "a material's coefficients");
        const MachineCase kg = read(yaml(", iron_loss: {c1: 0.02, c2: 5.0e-5, k: 2, unit: W/kg, density: 7650}", "iron_loss: {period: 0.02, max_harmonic: 7}\n"));
        check(std::abs(kg.materials[1].loss->c1 - 153) < 1e-9 && kg.ironLoss->steps == 30 && kg.ironLoss->harmonics() == 7, "W/kg with a density; steps is the whole run by default");
        check(!read(yaml(law, "")).ironLoss, "coefficients without the block calculate nothing");
        const MachineCase one = read(yaml(law, block, ""));
        check(!one.ironLoss && std::any_of(one.warnings.begin(), one.warnings.end(), [](const std::string& w) { return w.find("iron_loss: not calculated") != std::string::npos; }),
              "a run of one step says that nothing is calculated");
    }
    no("no period", yaml(law, "iron_loss: {steps: 24}\n"), "iron_loss.period");
    no("a period of 0", yaml(law, "iron_loss: {period: 0}\n"), "iron_loss.period");
    no("more steps than the run has", yaml(law, "iron_loss: {period: 0.02, steps: 31}\n"), "total_steps is 30");
    no("two steps", yaml(law, "iron_loss: {period: 0.02, steps: 2}\n"), "at least 3 steps");
    no("an unknown key", yaml(law, "iron_loss: {period: 0.02, frequency: 50}\n"), "frequency");
    no("no material with coefficients", yaml("", block), "no material has coefficients");
    no("no c2", yaml(", iron_loss: {c1: 180, k: 1.6}", block), "c2 is missing");
    no("a negative coefficient", yaml(", iron_loss: {c1: -1, c2: 1, k: 1.6}", block), "0 or more");
    no("an exponent of 0", yaml(", iron_loss: {c1: 1, c2: 1, k: 0}", block), "above 0");
    no("W/kg without a density", yaml(", iron_loss: {c1: 1, c2: 1, k: 2, unit: W/kg}", block), "density");
    no("an unknown unit", yaml(", iron_loss: {c1: 1, c2: 1, k: 2, unit: W}", block), "W/m3 or W/kg");
    no("an unknown key of a material", yaml(", iron_loss: {c1: 1, c2: 1, k: 2, alpha: 2}", block), "alpha");
}

// The machine of `section` and `rotor`, all of mu_r = 1 and infinitely long, so that the fields add. From the axis: a magnet
// (radius 6 mm, parallel, Br 1.0) and a ring to 9 mm turn; a ring from 10.5 to 13 mm and a Halbach magnet of two poles from 14 to
// 18 mm (Br 1.2) stand. The turning ring sees the Halbach magnet's uniform field turn in it at the frequency of the rotor, the
// standing one the turning magnet's dipole; the other magnet's field is constant there.
constexpr double R = .006, r1 = .009, r2 = .0105, r3 = .013, r4 = .014, r5 = .018, length = .004, f1 = 1 / T;
struct Exact {
    double hysteresis = 0, eddy = 0;
};
Exact turningRing(double kf, bool radialSheets) { // B / kf along the sheets, in kf of the volume
    const double B = 1.2 * std::log(r5 / r4), V = pi * (r1 * r1 - R * R) * length * kf, along = B / kf, across = radialSheets ? B : B / kf;
    return {V * (hysteresis(f1, along) + hysteresis(f1, across)), V * (eddy(f1, along) + eddy(f1, across))};
}
Exact standingRing() {
    Exact e;
    const int n = 2000;
    for (int i = 0; i < n; ++i) {
        const double r = r2 + (i + .5) * (r3 - r2) / n, B = .5 * R * R / (r * r), dV = 2 * pi * r * (r3 - r2) / n * length;
        e.hysteresis += 2 * dV * hysteresis(f1, B);
        e.eddy += 2 * dV * eddy(f1, B);
    }
    return e;
}
std::string machineMaterials(const std::string& lamination, int steps, const std::string& slide) {
    return "materials:\n  air: {mu_r: 1}\n  core: {mu_r: 1, magnetization: {pattern: parallel, Br: 1.0, angle: 20}}\n"
           "  turning: {mu_r: 1.0000001, " + kLoss + ", lamination: {" + lamination + "}}\n  standing: {mu_r: 1.0000001, " + kLoss + "}\n"
           "  halbach: {mu_r: 1, magnetization: {pattern: halbach_continuous, Br: 1.2, p: 2, field_side: inside}}\n"
           "transient: {enabled: true, total_steps: " + std::to_string(steps + 2) + ", slides: [{" + slide + "}]}\n"
           "iron_loss: {period: 0.02, steps: " + std::to_string(steps) + "}\nsolver_3d: {linear: {tolerance: 1.0e-9}}\n";
}
void compare(const Losses& r, const Exact& turning, double tolerance, const std::string& what) {
    const Exact standing = standingRing();
    near(r.of("turning", "hysteresis_W"), turning.hysteresis, tolerance, what + ": hysteresis in the turning ring [W]");
    near(r.of("turning", "eddy_W"), turning.eddy, tolerance, what + ": eddy currents in the turning ring [W]");
    near(r.of("standing", "hysteresis_W"), standing.hysteresis, tolerance, what + ": hysteresis in the standing ring [W]");
    near(r.of("standing", "eddy_W"), standing.eddy, tolerance, what + ": eddy currents in the standing ring [W]");
    near(r.of("_TOTAL", "total_W"), turning.hysteresis + turning.eddy + standing.hysteresis + standing.eddy, tolerance, what + ": together [W]");
    check(std::abs(r.report["iron_loss"]["total_W"].get<double>() / r.of("_TOTAL", "total_W") - 1) < 1e-5 && r.report["iron_loss"]["details"] == "IronLoss/iron_loss.json" &&
              r.report["iron_loss"]["materials"].size() == 2, what + ": the total in fem_report.json");
    for (const auto& w : r.report["warnings"]) check(false, what + ": warning " + w.get<std::string>());
}

void section(const fs::path& dir) {
    const auto circle = [](double r) { return Json{{"center", {0, 0}}, {"radius", r * 1e3}}; };
    Json parts = Json::array();
    parts.push_back({{"name", "core"}, {"circles", {circle(R)}}});
    parts.push_back({{"name", "turning"}, {"circles", {circle(r1), circle(R)}}});
    parts.push_back({{"name", "standing"}, {"circles", {circle(r3), circle(r2)}}});
    parts.push_back({{"name", "halbach"}, {"circles", {circle(r5), circle(r4)}}});
    write(dir / "rings.json", Json{{"units", "mm"}, {"domain", {{"box", {-60, -60, 60, 60}}}}, {"parts", parts}}.dump());
    const auto yaml = [&](const std::string& sector) {
        std::string s = "dimension: 3\nsection:\n  polygons: rings.json\n" + sector + "  parts:\n";
        for (const char* name : {"core", "turning", "standing", "halbach"}) s += std::string("    - {match: {name: ") + name + "}, material: " + name + "}\n";
        return s + "gap_band: {r_inner: 0.0095, r_outer: 0.010, layers: 2, sectors: 180}\nsection_mesh: {max_size: 0.001}\n"
                   "stack: {z0: 0, z1: 0.004, layers: 2}\n" + machineMaterials("stacking_factor: 0.9", 20, "kind: band, angle_deg: 18");
    };
    const Losses full = runCase(dir, "section", yaml(""));
    compare(full, turningRing(.9, false), .01, "section");
    const Losses half = runCase(dir, "half", yaml("  sector: {count: 2, anti_periodic: true, start_deg: 0}\n"));
    compare(half, turningRing(.9, false), .01, "anti-periodic half");
    near(half.of("turning", "volume_m3"), .9 * pi * (r1 * r1 - R * R) * length, .01, "anti-periodic half: the sheets' volume of the whole ring [m^3]");
    {
        // the map: the losses per volume of the part, on the elements of the run
        const std::vector<double> density = vtuArrayOf<double>(full.folder / "IronLoss" / "density.vtu", "loss_density"), material = vtuArrayOf<double>(full.folder / "IronLoss" / "density.vtu", "material");
        const Exact e = turningRing(.9, false);
        double most = 0, elsewhere = 0;
        for (size_t p = 0; p < density.size(); ++p) {
            if (material[p] == 2) most = std::max(most, density[p]);
            else if (material[p] != 3) elsewhere = std::max(elsewhere, density[p]);
        }
        near(most, (e.hysteresis + e.eddy) / (pi * (r1 * r1 - R * R) * length), .05, "section: the largest loss density of the turning ring in density.vtu [W/m^3]");
        check(density.size() == material.size() && elsewhere == 0, "section: no loss in the other parts");
    }
    // a period that is not one: half a turn
    std::string wrong = yaml("");
    wrong.replace(wrong.find("steps: 20}"), 10, "steps: 10}");
    const Losses w = runCase(dir, "wrong-period", wrong);
    check(w.report["warnings"].dump().find("does not repeat") != std::string::npos, "section: half a turn is not a period of the field, and the run says so");
}

void rotor(const fs::path& dir) {
    write(dir / "rings.geo", "Cylinder(1) = {0, 0, 0, 0, 0, 0.004, 0.006};\n"
                             "Cylinder(12) = {0, 0, 0, 0, 0, 0.004, 0.009};\nCylinder(13) = {0, 0, 0, 0, 0, 0.004, 0.006};\n"
                             "Cylinder(14) = {0, 0, 0, 0, 0, 0.004, 0.013};\nCylinder(15) = {0, 0, 0, 0, 0, 0.004, 0.0105};\n"
                             "Cylinder(16) = {0, 0, 0, 0, 0, 0.004, 0.018};\nCylinder(17) = {0, 0, 0, 0, 0, 0.004, 0.014};\n"
                             "BooleanDifference(2) = { Volume{12}; Delete; }{ Volume{13}; Delete; };\n"
                             "BooleanDifference(3) = { Volume{14}; Delete; }{ Volume{15}; Delete; };\n"
                             "BooleanDifference(4) = { Volume{16}; Delete; }{ Volume{17}; Delete; };\n");
    const Losses r = runCase(dir, "rotor", "dimension: 3\nmesh_3d:\n  cad: rings.geo\n  parts: {core: 1, turning: 2, standing: 3, halbach: 4}\n  rotor: [core, turning]\n"
                                           "  sliding_surface: {radius: 0.00975, sectors: 120}\n  sizes: {max: 0.004, growth: 1.3, netgen: false}\n  air: {radius: 0.06, z0: 0, z1: 0.004}\n" +
                                               machineMaterials("stacking_factor: 0.9, normal: radial", 12, "kind: band, angle_deg: 30"));
    compare(r, turningRing(.9, true), .02, "rotor");
}

void still(const fs::path& dir) {
    write(dir / "core.geo", "Cylinder(1) = {0, 0, -0.01, 0, 0, 0.02, 0.005};\nCylinder(3) = {0, 0, -0.006, 0, 0, 0.012, 0.012};\nCylinder(4) = {0, 0, -0.006, 0, 0, 0.012, 0.007};\n"
                            "BooleanDifference(2) = { Volume{3}; Delete; }{ Volume{4}; Delete; };\n");
    // 1 + cos + 0.4 cos 3: at the first of the period's steps the field is 2.4 of each unit
    const Losses r = runCase(dir, "still", "dimension: 3\nmesh_3d: {cad: core.geo, parts: {core: 1, coil: 2}, sizes: {netgen: false}}\nmaterials:\n  air: {mu_r: 1}\n  core: {mu_r: 500, " + kLoss +
                                               "}\n  coil: {jz: '1.0e6*(1 + cos(2*pi*$step/16) + 0.4*cos(6*pi*$step/16))'}\ntransient: {enabled: true, total_steps: 16}\n"
                                               "iron_loss: {period: 0.02}\nsolver_3d: {linear: {tolerance: 1.0e-9}}\n");
    const fs::path first = r.folder / "Fields" / "step_0000.vtu";
    const std::vector<double> x = vtuArrayOf<double>(first, "Points"), B = vtuArrayOf<double>(first, "B"), material = vtuArrayOf<double>(first, "material");
    const std::vector<int64_t> nodes = vtuArrayOf<int64_t>(first, "connectivity");
    const double core = 1;
    Exact want;
    for (size_t t = 0; t < material.size(); ++t) {
        if (material[t] != core) continue;
        double e[3][3];
        for (size_t k = 0; k < 3; ++k)
            for (size_t i = 0; i < 3; ++i) e[k][i] = x[3 * size_t(nodes[4 * t + k + 1]) + i] - x[3 * size_t(nodes[4 * t]) + i];
        const double V = std::abs(e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0])) / 6;
        const double b = std::hypot(B[3 * t], B[3 * t + 1], B[3 * t + 2]) / 2.4;
        want.hysteresis += V * (hysteresis(f1, b) + hysteresis(3 * f1, .4 * b));
        want.eddy += V * (eddy(f1, b) + eddy(3 * f1, .4 * b));
    }
    near(r.of("core", "hysteresis_W"), want.hysteresis, 1e-4, "still: hysteresis from the field of the first step [W]");
    near(r.of("core", "eddy_W"), want.eddy, 1e-4, "still: eddy currents from the field of the first step [W]");
    check(r.report["warnings"].empty(), "still: no warnings");
}

// The flux density at x of a sheet |x'| < a, |y'| < a, z' = 0 that carries the magnetic charge M per area.
Vec sheetField(double M, double a, const Vec& x) {
    Vec b{0, 0, 0};
    for (int i : {-1, 1})
        for (int j : {-1, 1}) {
            const double u = x[0] - i * a, v = x[1] - j * a, d = std::sqrt(u * u + v * v + x[2] * x[2]), s = mu0 * M / (4 * pi) * i * j;
            b[0] -= s * std::log(v + d);
            b[1] -= s * std::log(u + d);
            b[2] += s * std::atan(u * v / (x[2] * d));
        }
    return b;
}
void moving(const fs::path& dir) {
    // a magnet of 10 x 10 x 5 mm; 1.5 mm above it a block of 6 x 6 x 3 mm and mu_r 1 that swings by 4 mm along x
    write(dir / "swing.geo", "Box(1) = {-0.005, -0.005, -0.005, 0.01, 0.01, 0.005};\nBox(2) = {-0.003, -0.003, 0.0015, 0.006, 0.006, 0.003};\n");
    const int steps = 12;
    const auto yaml = [&](const std::string& part, const std::string& displacement) {
        return "dimension: 3\nmesh_3d:\n  cad: swing.geo\n  parts: {magnet: {solids: 1, max_size: 0.0013}, block: {solids: 2, max_size: 0.0007}}\n  sizes: {max: 0.01, netgen: false}\n  air: {padding: 0.03}\n"
               "materials:\n  air: {mu_r: 1}\n  magnet: {mu_r: 1, magnetization: {pattern: axial, Br: 1.2}}\n  block: {mu_r: 1.0000001, " + kLoss +
               "}\ntransient: {enabled: true, total_steps: 12, slides: [{kind: linear, parts: " + part + ", displacement: ['" + displacement + "', 0, 0]}]}\n"
               "iron_loss: {period: 0.02}\nexport: {fields: [B]}\n";
    };
    // the closed form at the middles of 12 x 12 x 6 cells, through the same sum over the harmonics
    omfdm::IronLossSettings settings;
    settings.period = T;
    settings.steps = settings.totalSteps = steps;
    std::vector<Vec> points;
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            for (int k = 0; k < 6; ++k) points.push_back({-.003 + (i + .5) * .0005, -.003 + (j + .5) * .0005, .0015 + (k + .5) * .0005});
    omfdm::IronLossRecord record(settings, {{"block", c1, c2, kExponent}}, std::vector<int>(points.size(), 0), std::vector<double>(points.size(), .108e-6 / double(points.size())), 3);
    for (int m = 0; m < steps; ++m)
        for (size_t p = 0; p < points.size(); ++p) {
            Vec x = points[p];
            x[0] += .004 * std::sin(2 * pi * m / steps);
            const Vec top = sheetField(1.2 / mu0, .005, x), bottom = sheetField(1.2 / mu0, .005, {x[0], x[1], x[2] + .005});
            const double b[3] = {top[0] - bottom[0], top[1] - bottom[1], top[2] - bottom[2]};
            record.set(m, p, b);
        }
    const omfdm::IronLossResult exact = omfdm::ironLoss(record);
    const Losses block = runCase(dir, "block-moves", yaml("block", "0.004*sin(2*pi*$step/12)")), magnet = runCase(dir, "magnet-moves", yaml("magnet", "-0.004*sin(2*pi*$step/12)"));
    for (const auto& [r, what] : {std::pair<const Losses&, std::string>{block, "moving: the block"}, {magnet, "moving: the magnet"}}) {
        near(r.of("block", "volume_m3"), .108e-6, 1e-6, what + ", the volume [m^3]");
        near(r.of("block", "hysteresis_W"), exact.rows[0].hysteresis, .02, what + ", hysteresis [W]");
        near(r.of("block", "eddy_W"), exact.rows[0].eddy, .02, what + ", eddy currents [W]");
        check(r.report["warnings"].empty(), what + ", no warnings");
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string which = argc > 2 ? argv[2] : "all";
        const fs::path dir = fs::path(argc > 1 ? argv[1] : "test-artifacts") / ("iron_loss_" + which);
        fs::create_directories(dir);
        const auto part = [&](const char* name, void (*run)(const fs::path&), bool gmsh) {
            if (which != name && which != "all") return;
            if (gmsh && testGmsh().empty()) std::cout << "  gmsh not found (OMFDM_GMSH, PATH, FreeCAD): " << name << " skipped\n";
            else run(dir);
        };
        part("reader", reader, false);
        part("section", section, false);
        part("rotor", rotor, true);
        part("still", still, true);
        part("moving", moving, true);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED: " : "all passed: ") << failures << " failure(s)\n";
    return failures ? 1 : 0;
}
