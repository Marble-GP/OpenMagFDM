// The YAML front end (machine_case.h): the test machine (test_machine_model.h) as a polygon section and a YAML
// against the same model built by hand, the 2D material formats, the image route, the result folder and the
// errors. Leaves cli.yaml, bad.yaml and the CAD route (cad.yaml, machine.stl, machine_parts.json) in the fixture
// folder for the MagFEM3D command-line tests; `--compare` checks the CAD route's torque against the polygon case.
#include "machine_case.h"
#include "section_geometry.h"
#include "test_machine_model.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

using namespace omfdm::d3;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << " (" << value << (std::isnan(limit) ? "" : " vs " + std::to_string(limit)) << ")";
    std::cout << '\n';
    if (!ok) ++failures;
}
// an array of a raw appended .vtu file
template <class T> std::vector<T> vtuArrayOf(const std::string& vtu, const std::string& name) {
    const size_t tag = vtu.find("Name=\"" + name + "\""), offset = vtu.find("offset=\"", tag), data = vtu.find("<AppendedData encoding=\"raw\">");
    require(tag < data && offset < data && data != std::string::npos, "no array " + name);
    const char* block = vtu.data() + vtu.find('_', data) + 1 + std::stoull(vtu.substr(offset + 8, 24));
    uint64_t bytes = 0;
    std::memcpy(&bytes, block, 8);
    std::vector<T> v(size_t(bytes) / sizeof(T));
    std::memcpy(v.data(), block + 8, size_t(bytes));
    return v;
}
template <class F> void rejects(F f, const std::string& what, const std::string& expected) {
    try {
        f();
        check(false, what + ": no error");
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expected) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(": wrong message: ") + e.what()));
    }
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}
std::string read(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}
// rows of a CSV file without its header
std::vector<std::vector<double>> csv(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    std::vector<std::vector<double>> rows;
    while (std::getline(f, line)) {
        std::vector<double> row;
        std::stringstream s(line);
        std::string cell;
        while (std::getline(s, cell, ',')) row.push_back(std::stod(cell));
        rows.push_back(row);
    }
    return rows;
}
std::string header(const fs::path& path);
// The index of a named column of a CSV file.
size_t column(const fs::path& path, const std::string& name) {
    std::stringstream names(header(path));
    std::string cell;
    for (size_t i = 0; std::getline(names, cell, ','); ++i)
        if (cell == name) return i;
    throw std::runtime_error("no column " + name + " in " + path.string());
}
std::string header(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

constexpr double kPi = testmodel::pi;
// The test machine as a polygon section in mm: stator ring, six slots (winding A+ C- B+ A- C+ B-), rotor core,
// two magnets (testmodel::machineSection).
Json machineJson() {
    auto at = [](double r, double t) { return Json::array({r * std::cos(t), r * std::sin(t)}); };
    auto bulged = [](Json p, double b) { p.push_back(b); return p; };
    Json parts = Json::array();
    parts.push_back({{"role", "stator"}, {"circles", {{{"center", {0, 0}}, {"radius", 20}}, {{"center", {0, 0}}, {"radius", 10.5}}}}});
    const char* winding[testmodel::kSlots] = {"A+", "C-", "B+", "A-", "C+", "B-"};
    for (int k = 0; k < testmodel::kSlots; ++k) {
        const double c = (30 + 60 * k) * kPi / 180, a = c - testmodel::kSlotHalf, b = c + testmodel::kSlotHalf, q = std::tan((b - a) / 4);
        const double d = testmodel::kSlotDepth;
        parts.push_back({{"role", "slot"}, {"winding", winding[k]}, {"loops", {{at(10.5, a), bulged(at(d, a), q), at(d, b), bulged(at(10.5, b), -q)}}}});
    }
    parts.push_back({{"role", "rotor"}, {"circles", {{{"center", {0, 0}}, {"radius", 8}}}}});
    for (double c : {0.0, kPi}) {
        const double a = c - kPi / 3, b = c + kPi / 3, q = std::tan((b - a) / 4);
        parts.push_back({{"role", "magnet"}, {"loops", {{bulged(at(10, a), q), at(10, b), bulged(at(8, b), -q), at(8, a)}}}});
    }
    return {{"units", "mm"}, {"domain", {{"box", {-30, -30, 30, 30}}}}, {"parts", parts}};
}

// The case YAML; `magnet` and `extra` replace parts of it.
std::string machineYaml(const std::string& section, int steps, const std::string& magnet = "{Br: 1.0, pattern: parallel, angle: 0}",
                        const std::string& extra = "") {
    const std::string te = "$te0 + 2*pi/360*7*$step";
    std::ostringstream y;
    y << "dimension: 3\n"
      << "variables: {Je: 5.0e6, te0: 0.4, A_slot: \"10*pi/180*(0.014^2 - 0.0105^2)\"}\n"
      << section << "gap_band: {r_inner: 0.010, r_outer: 0.0105, layers: 4, sectors: 360}\n"
      << "section_mesh: {max_size: 0.002}\n"
      << "stack: {z0: 0, z1: 0.01, layers: 2}\n"
      << "materials:\n"
      << "  air: {rgb: [255, 255, 255], mu_r: 1, jz: 0}\n"
      << "  iron: {rgb: [128, 128, 128], mu_r: 1000}\n"
      << "  magnet: {rgb: [200, 0, 200], mu_r: 1.05, magnetization: " << magnet << "}\n"
      << "  coil_A_pos: {rgb: [255, 0, 0], jz: \"$Je*cos(" << te << ")\"}\n"
      << "  coil_A_neg: {rgb: [128, 0, 0], jz: \"-$Je*cos(" << te << ")\"}\n"
      << "  coil_B_pos: {rgb: [0, 255, 0], jz: \"$Je*cos(" << te << " - 2*pi/3)\"}\n"
      << "  coil_B_neg: {rgb: [0, 128, 0], jz: \"-$Je*cos(" << te << " - 2*pi/3)\"}\n"
      << "  coil_C_pos: {rgb: [0, 0, 255], jz: \"$Je*cos(" << te << " + 2*pi/3)*$A/$A_slot\"}\n"
      << "  coil_C_neg: {rgb: [0, 0, 128], jz: \"-$Je*cos(" << te << " + 2*pi/3)\"}\n"
      << "flux_linkage:\n"
      << "  - {name: Phi_A, material_a: coil_A_pos, material_b: coil_A_neg}\n"
      << "  - {name: Phi_B, material_a: coil_B_pos, material_b: coil_B_neg}\n"
      << "  - {name: Phi_C, material_a: coil_C_pos, material_b: coil_C_neg}\n"
      << "transient: {enabled: true, total_steps: " << steps << ", slides: [{kind: band, angle_deg: 7}]}\n"
      << "solver_3d: {linear: {tolerance: 1.0e-11}}\n"
      << extra;
    return y.str();
}
const std::string kPolygons = "section:\n"
                              "  polygons: machine.json\n"
                              "  parts:\n"
                              "    - {match: {role: stator}, material: iron}\n"
                              "    - {match: {role: rotor}, material: iron}\n"
                              "    - {match: {role: magnet}, material: magnet}\n"
                              "    - {match: {winding: A+}, material: coil_A_pos}\n"
                              "    - {match: {winding: A-}, material: coil_A_neg}\n"
                              "    - {match: {winding: B+}, material: coil_B_pos}\n"
                              "    - {match: {winding: B-}, material: coil_B_neg}\n"
                              "    - {match: {winding: C+}, material: coil_C_pos}\n"
                              "    - {match: {winding: C-}, material: coil_C_neg}\n";

// The test machine as an ASCII STL in mm: the section mesh of every part extruded over the stack (z 0..10 mm), one
// closed shell per part in the polygon section's order (touching parts share their walls); partData gets the parts'
// keys in that order (the part data of the CAD route).
std::string machineStl(Json& partData) {
    const SectionOutline o = polygonSection(machineJson());
    BandSpec band;
    band.rInner = .010;
    band.rOuter = .0105;
    band.sectors = 360;
    const Arrangement arr = buildArrangement(o, &band);
    SectionMeshOptions mo;
    mo.maxSize = .002;
    const TriMesh2D m = buildSectionMesh(arr, band, mo).mesh;
    std::vector<int> part(m.triangles.size(), -1);
    std::map<std::pair<int, int>, std::vector<size_t>> edges;
    for (size_t t = 0; t < m.triangles.size(); ++t) {
        const int f = m.region[t];
        if (f >= 0 && f < int(arr.faces.size())) part[t] = arr.faces[size_t(f)].part;
        for (int k = 0; k < 3; ++k) {
            const int a = m.triangles[t][size_t(k)], b = m.triangles[t][size_t((k + 1) % 3)];
            edges[{std::min(a, b), std::max(a, b)}].push_back(t);
        }
    }
    std::ostringstream s;
    s.precision(17);
    s << "solid machine\n";
    using P3 = std::array<double, 3>;
    auto facet = [&](const P3& a, const P3& b, const P3& c) {
        const P3 u{b[0] - a[0], b[1] - a[1], b[2] - a[2]}, v{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        P3 n{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        s << "facet normal " << n[0] / l << ' ' << n[1] / l << ' ' << n[2] / l << "\nouter loop\n";
        for (const P3* p : {&a, &b, &c}) s << "vertex " << (*p)[0] << ' ' << (*p)[1] << ' ' << (*p)[2] << '\n';
        s << "endloop\nendfacet\n";
    };
    auto at = [&](int node, double z) { return P3{m.nodes[size_t(node)][0] * 1e3, m.nodes[size_t(node)][1] * 1e3, z}; };
    partData = Json::array();
    for (size_t p = 0; p < arr.parts.size(); ++p) {
        partData.push_back(arr.parts[p]);
        for (size_t t = 0; t < m.triangles.size(); ++t) {
            if (part[t] != int(p)) continue;
            const auto& v = m.triangles[t]; // counter-clockwise
            facet(at(v[0], 10), at(v[1], 10), at(v[2], 10));
            facet(at(v[0], 0), at(v[2], 0), at(v[1], 0));
            for (int k = 0; k < 3; ++k) {
                const int a = v[size_t(k)], b = v[size_t((k + 1) % 3)];
                bool inner = false;
                for (size_t o2 : edges[{std::min(a, b), std::max(a, b)}]) inner = inner || (o2 != t && part[o2] == int(p));
                if (inner) continue;
                facet(at(a, 0), at(b, 0), at(b, 10)); // outward: to the right of a -> b
                facet(at(a, 0), at(b, 10), at(a, 10));
            }
        }
    }
    s << "endsolid machine\n";
    return s.str();
}

// An environment variable for the time of a test
struct Environment {
    std::string name;
    Environment(const std::string& n, const std::string& value) : name(n) { set(value); }
    ~Environment() { set(""); }
    void set(const std::string& value) {
#ifdef _WIN32
        _putenv_s(name.c_str(), value.c_str());
#else
        if (value.empty()) unsetenv(name.c_str());
        else setenv(name.c_str(), value.c_str(), 1);
#endif
    }
};
int quietRun(const fs::path& yaml, const fs::path& out, const CaseHooks& hooks = {}, bool meshOnly = false) {
    std::ostringstream log;
    const int code = runMachineCase(yaml, out, hooks, meshOnly, log);
    if (code != 0) std::cout << log.str();
    return code;
}
} // namespace

int main(int argc, char** argv) {
    // --compare a.csv b.csv rel: torque of the first step of two torque.csv files (the CAD route against the polygons)
    if (argc >= 2 && std::string(argv[1]) == "--compare") {
        if (argc != 5) {
            std::cerr << "--compare needs a.csv b.csv rel\n";
            return 2;
        }
        try {
            const double a = csv(argv[2]).at(0)[2], b = csv(argv[3]).at(0)[2], e = std::abs(a / b - 1);
            std::cout << "torque " << a << " N*m against " << b << " N*m: relative difference " << e << " (limit " << argv[4] << ")\n";
            return e < std::stod(argv[4]) ? 0 : 1;
        } catch (const std::exception& x) {
            std::cout << "FAIL " << x.what() << '\n';
            return 1;
        }
    }
    if (argc < 2) {
        std::cerr << "fixture folder argument required\n";
        return 2;
    }
    const fs::path dir = argv[1];
    try {
        fs::remove_all(dir);
        fs::create_directories(dir);
        writeJson(dir / "machine.json", machineJson());
        using namespace testmodel;

        std::cout << "expressions\n";
        {
            const Expressions ex(YAML::Load("{a: 2, b: \"$a*3\", c: \"$b + $step\", d: \"$e1\", e1: \"$d\"}"));
            check(ex.value("$b + 1") == 7, "variables use each other");
            check(ex.value("$c", {{"step", 4}}) == 10, "a variable may use $step (substituted as text, as in 2D)");
            rejects([&] { ex.value("$c"); }, "$step without a step", "Undefined variable $step");
            rejects([&] { ex.value("$d"); }, "cyclic variables", "depends on itself");
            rejects([&] { ex.value("$N"); }, "$N is 2D only", "2D only");
            rejects([&] { Expressions(YAML::Load("{step: 1}")); }, "reserved names", "reserved");
        }

        std::cout << "the band's sector estimate and the magnetic parts nearest to it\n";
        {
            BandSpec band;
            band.rInner = .010;
            band.rOuter = .0105;
            // the bound 0.85 (s / g)^2 sqrt(g / R): s 2 pi R / N at the middle radius R, falling like 1 / N^2
            const double R = .01025, s = 2 * kPi * R / 1440;
            check(std::abs(bandTorqueErrorBound(band, .0005, 1440) / (.85 * std::pow(s / .0005, 2) * std::sqrt(.0005 / R)) - 1) < 1e-14 &&
                      std::abs(bandTorqueErrorBound(band, .0005, 720) / bandTorqueErrorBound(band, .0005, 1440) - 4) < 1e-12,
                  "band torque error bound");
            const BandSectorEstimate e = estimateBandSectors(band, .0005, .002, 1e-6, 360);
            check(e.forError == 1248 && .0105 * (1 - std::cos(kPi / e.forDeflection)) <= 1e-6 && .0105 * (1 - std::cos(kPi / (e.forDeflection - 1))) > 1e-6 &&
                      e.sectors == 1440 && e.bound < .002 && e.snap == 0 &&
                      bandTorqueErrorBound(band, .0005, e.forError) <= .002 && bandTorqueErrorBound(band, .0005, e.forError - 1) > .002,
                  "the fewest sectors for the bound, as a multiple of 360");
            // a wide gap at a large radius: the band's polygon deflection decides (r (1 - cos(pi / N)) <= 1 um)
            BandSpec wide;
            wide.rInner = .05;
            wide.rOuter = .06;
            const BandSectorEstimate d = estimateBandSectors(wide, .01, .002, 1e-6, 1);
            check(d.forDeflection > d.forError && d.sectors == d.forDeflection && .06 * (1 - std::cos(kPi / d.sectors)) <= 1e-6 &&
                      .06 * (1 - std::cos(kPi / (d.sectors - 1))) > 1e-6,
                  "the deflection bound when it needs more sectors");
            rejects([&] { estimateBandSectors(band, 1e-9, .002, 1e-6, 1); }, "a gap that would need more than 10^7 sectors", "give gap_band.sectors");
            // IEEJ-D: 2634 sectors for the bound; its slot corners (24 slots, +-2.047 deg, on the outer circle: angles from
            // 2 pi) lie within a quarter step of the nodes first at 2640 (2634 to 2639: up to 0.5 steps, which failed the mesh)
            BandSpec ieej;
            ieej.rInner = .0275;
            ieej.rOuter = .028;
            std::vector<double> corners;
            for (int k = 0; k < 24; ++k)
                for (double s : {-1.0, 1.0}) corners.push_back((std::fmod(15 * k + s * 2.047 + 360, 360) + 360) * kPi / 180);
            const BandSectorEstimate ie = estimateBandSectors(ieej, .0005, .002, 1e-6, 1, corners);
            check(ie.forError == 2634 && ie.sectors == 2640 && ie.snap < .02 && bandSnap(corners, 2634) > .45,
                  "sectors near the bound with the vertices on the band circles next to nodes");
            // two vertices of one circle next to one node (also across angle 0) count as half a step; one on each circle
            // does not
            const double step = 2 * kPi / 360;
            check(bandSnap({.1 * step, .2 * step}, 360) == .5 && bandSnap({.1 * step, 2 * kPi - .1 * step}, 360) == .5 &&
                      std::abs(bandSnap({.1 * step, 2 * kPi + .1 * step}, 360) - .1) < 1e-9 && std::abs(bandSnap({.1 * step, 1.2 * step}, 360) - .2) < 1e-9 &&
                      bandSnap({.45 * step, .55 * step}, 360) == .5 && std::abs(bandSnap({.3 * step, .7 * step}, 360) - .3) < 1e-9,
                  "band vertex snap: two vertices next to one node, or next to neighbouring ones within 0.2 steps after the move");
            rejects([&] { estimateBandSectors(band, .0005, .002, 1e-6, 360, {0, 1e-9}); }, "vertices that no band count separates",
                    "give gap_band.sectors");
            // the test machine: magnets out to 10 mm (rotor iron to 8 mm), the stator from 10.5 mm
            const SectionOutline o = polygonSection(machineJson());
            const auto role = [&](int p) { return o.parts[size_t(p)].role; };
            const auto magnetic = nearestPartRadii(o, .010, .0105, [&](int p) { return role(p) != "slot"; });
            const auto iron = nearestPartRadii(o, .010, .0105, [&](int p) { return role(p) == "rotor" || role(p) == "stator"; });
            const auto none = nearestPartRadii(o, .010, .0105, [](int) { return false; });
            check(std::abs(magnetic[0] - .010) < 1e-7 && std::abs(magnetic[1] - .0105) < 1e-7 && std::abs(iron[0] - .008) < 1e-7 &&
                      std::abs(iron[1] - .0105) < 1e-7 && none[0] == .010 && none[1] == .0105,
                  "nearest parts: the magnets, the rotor iron behind them, none (the band's radii)");
            // thin rings (labels) near the band: 0.04 mm (a twelfth of the band's width) at 0.06 mm from it outside, 0.02 mm
            // at 0.1 mm inside, and one 0.3 mm thick ring 3 mm inside
            SectionOutline rings = o;
            rings.labelAt = [&](const std::array<double, 2>& x) {
                const double r = std::hypot(x[0], x[1]);
                return (r > .01056 && r < .0106) || (r > .00988 && r < .0099) || (r > .0067 && r < .007) ? 0 : -1;
            };
            const auto thin = nearestPartRadii(rings, .010, .0105, [](int p) { return p == 0; });
            check(std::abs(thin[0] - .0099) < 1e-7 && std::abs(thin[1] - .01056) < 1e-7, "nearest parts: thin rings next to the band");
        }

        std::cout << "the test machine from YAML against the model built by hand\n";
        write(dir / "case.yaml", machineYaml(kPolygons, 3));
        check(quietRun(dir / "case.yaml", dir / "out") == 0, "polygon case runs");
        const auto rows = csv(dir / "out" / "Torque" / "torque.csv");
        const auto flux = csv(dir / "out" / "FluxLinkage" / "flux_linkage.csv");
        check(rows.size() == 3 && flux.size() == 3, "three steps in torque.csv and flux_linkage.csv");
        {   // the rotor at 14 deg at step 0 (initial_angle_deg), the currents from $rotor_angle: step 2 of the case
            std::string t = machineYaml(kPolygons, 1);
            for (size_t at; (at = t.find("2*pi/360*7*$step")) != std::string::npos;) t.replace(at, 16, "$rotor_angle");
            t.replace(t.find("angle_deg: 7}"), 13, "angle_deg: 7, initial_angle_deg: 14}");
            write(dir / "initial.yaml", t);
            check(quietRun(dir / "initial.yaml", dir / "out-initial") == 0, "case with initial_angle_deg runs");
            const auto ri = csv(dir / "out-initial" / "Torque" / "torque.csv");
            check(ri.size() == 1 && std::abs(ri[0][1] - 14) < 1e-9 && std::abs(ri[0][2] / rows[2][2] - 1) < 1e-6,
                  "initial_angle_deg 14 and $rotor_angle: the torque of step 2 (rotor at 14 deg)", ri.empty() ? NAN : std::abs(ri[0][2] / rows[2][2] - 1), 1e-6);
        }
        {
            BandSpec band;
            band.rInner = 10e-3;
            band.rOuter = 10.5e-3;
            band.sectors = 360;
            const Arrangement a = buildArrangement(polygonSection(machineJson()), &band);
            SectionMeshOptions so;
            so.maxSize = 2e-3;
            const SectionMesh sm = buildSectionMesh(a, band, so);
            std::vector<MachineMaterial> mat(a.faces.size());
            const std::map<std::string, std::pair<int, double>> windings{{"A+", {0, 1}}, {"A-", {0, -1}}, {"B+", {1, 1}},
                                                                         {"B-", {1, -1}}, {"C+", {2, 1}}, {"C-", {2, -1}}};
            for (size_t f = 0; f < a.faces.size(); ++f) {
                if (a.faces[f].part < 0) continue;
                const Json& d = a.parts[size_t(a.faces[f].part)];
                const std::string role = d.at("role");
                if (role == "stator" || role == "rotor") mat[f].mur = 1000;
                if (role == "magnet") {
                    mat[f].mur = 1.05;
                    mat[f].br = 1;
                }
                if (role == "slot") std::tie(mat[f].phase, mat[f].phaseSign) = windings.at(d.at("winding"));
            }
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine m(MachineModel{&sm, mat, {0, .005, .01}}, opt);
            double worstT = 0, worstW = 0, worstPhi = 0, scaleT = 0, scalePhi = 0;
            const size_t coenergyColumn = column(dir / "out" / "Torque" / "torque.csv", "coenergy_J");
            // std::max would drop a NaN
            const auto grow = [](double& worst, double error) { worst = std::isfinite(error) ? std::max(worst, error) : INFINITY; };
            for (int i = 0; i < 3 && i < int(rows.size()); ++i) {
                const MachineSolution r = m.solve(state(7 * i, 360, 5e6, .4, 1));
                grow(worstT, std::abs(rows[size_t(i)][2] - r.torque.total));
                grow(worstW, std::abs(rows[size_t(i)].at(coenergyColumn) / r.coenergy - 1));
                scaleT = std::max(scaleT, std::abs(r.torque.total));
                for (size_t k = 0; k < 3; ++k) {
                    worstPhi = std::max(worstPhi, std::abs(flux[size_t(i)][k + 1] - r.fluxLinkage[k]));
                    scalePhi = std::max(scalePhi, std::abs(r.fluxLinkage[k]));
                }
                std::cout << "    step " << i << ": YAML " << rows[size_t(i)][2] << " N*m, by hand " << r.torque.total << " N*m\n";
            }
            check(worstT < 1e-9 * scaleT, "torque as the model built by hand (/ largest)", worstT / scaleT, 1e-9);
            check(worstW < 1e-9, "co-energy as the model built by hand", worstW, 1e-9);
            check(worstPhi < 1e-9 * scalePhi, "flux linkage (mean A of a minus b) as the phase flux linkage", worstPhi / scalePhi, 1e-9);
        }
        {
            const Json report = readJson(dir / "out" / "fem_report.json");
            check(report["status"] == "ok" && report["exit_code"] == 0 && report["dimension"] == 3, "fem_report: ok, dimension 3");
            check(report["steps"]["band_steps_per_step"] == 7 && report["steps"]["solved"] == 3, "fem_report: steps");
            check(report["mesh"]["max_relative_area_error"].get<double>() < 5e-4, "fem_report: mesh area check");
            const double slot = 10 * kPi / 180 * (0.014 * 0.014 - 0.0105 * 0.0105);
            check(std::abs(report["section"]["material_area_m2"]["coil_C_pos"].get<double>() / slot - 1) < 1e-12, "section area of a coil material ($A)");
            const Json inputs = readJson(dir / "out" / "run-inputs.json");
            check(inputs["files"].size() == 2 && fs::exists(dir / "out" / ".inputs" / "config.yaml") && fs::exists(dir / "out" / ".inputs" / "section.json"),
                  "input snapshot: the YAML and the section");
            {
                // a caller's own snapshot: OUTPUT/.inputs/config.yaml runs in place, with the same result; nothing else may be there
                const fs::path own = dir / "out-prepared";
                fs::create_directories(own / ".inputs");
                for (const char* f : {"config.yaml", "section.json"}) fs::copy_file(dir / "out" / ".inputs" / f, own / ".inputs" / f);
                write(own / "run-inputs.json", "{\"version\": 1}\n");
                std::ostringstream log;
                check(runMachineCase(own / ".inputs" / "config.yaml", own, {}, false, log) == 0 && read(own / "run-inputs.json") == "{\"version\": 1}\n" &&
                          csv(own / "Torque" / "torque.csv")[2][2] == rows[2][2] && !fs::exists(own / ".inputs" / "source-config.yaml"),
                      "a prepared folder runs in place, its inputs untouched");
                rejects([&] { runMachineCase(own / ".inputs" / "config.yaml", own, {}, false, log); }, "a prepared folder with results", "new or empty");
            }
            // the material number of every prism
            {
                check(report["materials"].size() == 9 && report["materials"][1] == "iron", "fem_report: the materials in the field files' order");
                const std::string vtu = read(dir / "out" / "Fields" / "step_0002.vtu");
                const std::vector<double> points = vtuArrayOf<double>(vtu, "Points"), material = vtuArrayOf<double>(vtu, "material");
                const std::vector<int64_t> corners = vtuArrayOf<int64_t>(vtu, "connectivity");
                std::vector<double> volume(9, 0);
                for (size_t p = 0; p < material.size(); ++p) {
                    if (material[p] < 0) continue;
                    const auto at = [&](size_t corner, size_t k) { return points[3 * size_t(corners[6 * p + corner]) + k]; };
                    const double area = .5 * std::abs((at(1, 0) - at(0, 0)) * (at(2, 1) - at(0, 1)) - (at(2, 0) - at(0, 0)) * (at(1, 1) - at(0, 1)));
                    volume[size_t(material[p])] += area * std::abs(at(3, 2) - at(0, 2));
                }
                double worst = 0;
                for (size_t m = 1; m < 9; ++m)
                    worst = std::max(worst, std::abs(volume[m] / (.01 * report["section"]["material_area_m2"][report["materials"][m].get<std::string>()].get<double>()) - 1));
                check(worst < 1e-3 && volume[0] == 0, "the field files' material array: every material's volume is its area times the stack", worst, 1e-3);
            }
            for (const char* f : {"Mesh/section.vtu", "Mesh/mesh_check.json", "Mesh/section_check.svg", "Fields/step_0000.vtu", "Fields/step_0002.vtu",
                                  "FluxLinkage/winding_linkage.csv"})
                check(fs::exists(dir / "out" / f), std::string("writes ") + f);
            check(header(dir / "out" / "FluxLinkage" / "flux_linkage.csv") == "step,Phi_A,Phi_B,Phi_C", "flux_linkage.csv columns (2D)");
            check(header(dir / "out" / "Torque" / "torque.csv").rfind("step,rotor_angle_deg,torque_Nm,torque_Nm_per_m", 0) == 0, "torque.csv columns");
            check(std::abs(rows[1][1] - 7) < 1e-9, "rotor angle of step 1", rows[1][1], 7);
            const auto wl = csv(dir / "out" / "FluxLinkage" / "winding_linkage.csv");
            check(std::abs(wl[0][1] / (5e6 * std::cos(.4)) - 1) < 1e-12, "winding current density of step 0");
            {
                const std::string vtu = read(dir / "out" / "Fields" / "step_0002.vtu");
                const std::string head = vtu.substr(0, vtu.find("<AppendedData"));
                bool all = true;
                for (const char* a : {"B", "B_magnitude", "H", "H_magnitude", "A", "J", "M", "mu_r", "energy_density"})
                    all = all && head.find(std::string("Name=\"") + a + "\"") != std::string::npos;
                check(all, "the step VTU holds B, H, A, J, M, mu_r and the energy density by default");
            }
            const std::string svg = read(dir / "out" / "Mesh" / "section_check.svg");
            check(svg.find("coil_A_pos") != std::string::npos && svg.find("</svg>") != std::string::npos, "section check figure with the material table");
        }
        std::cout << "forces on the materials with calc_force\n";
        {
            // rows of Forces/forces.csv: body name -> force and torque, per step
            auto forceRows = [](const fs::path& path) {
                std::vector<std::map<std::string, std::vector<double>>> steps;
                std::ifstream f(path);
                std::string line;
                std::getline(f, line);
                while (std::getline(f, line)) {
                    std::stringstream s(line);
                    std::string cell, name;
                    std::vector<double> values;
                    for (int k = 0; std::getline(s, cell, ','); ++k) {
                        if (k == 2) name = cell;
                        else if (k > 2) values.push_back(std::stod(cell));
                        else if (k == 0 && size_t(std::stoi(cell)) >= steps.size()) steps.resize(size_t(std::stoi(cell)) + 1);
                    }
                    steps.back()[name] = values;
                }
                return steps;
            };
            std::string all = machineYaml(kPolygons, 2), only = all;
            auto mark = [](std::string& y, const std::string& key) {
                const size_t at = y.find("  " + key + ": {");
                if (at == std::string::npos) throw std::runtime_error("forces test: no material " + key + " in the YAML");
                y.insert(y.rfind('}', y.find('\n', at)), ", calc_force: true");
            };
            for (const char* key : {"iron", "magnet", "coil_A_pos", "air"}) mark(all, key);
            mark(only, "magnet");
            write(dir / "forces.yaml", all);
            write(dir / "forces-magnet.yaml", only);
            check(quietRun(dir / "forces.yaml", dir / "out-forces") == 0 && quietRun(dir / "forces-magnet.yaml", dir / "out-forces-magnet") == 0,
                  "cases with calc_force run");
            check(header(dir / "out-forces" / "Forces" / "forces.csv") ==
                      "step,rotor_angle_deg,body,force_x_N,force_y_N,force_z_N,torque_x_Nm,torque_y_Nm,torque_z_Nm",
                  "forces.csv columns");
            const auto f = forceRows(dir / "out-forces" / "Forces" / "forces.csv");
            const auto g = forceRows(dir / "out-forces-magnet" / "Forces" / "forces.csv");
            const auto t = csv(dir / "out-forces" / "Torque" / "torque.csv");
            check(f.size() == 2 && f[0].size() == 5 && f[0].count("iron@rotor") && f[0].count("iron@stator") && f[0].count("magnet") &&
                      f[0].count("coil_A_pos") && f[0].count("_other"),
                  "rows: iron on both sides of the band (iron@rotor, iron@stator), magnet, coil_A_pos and _other (air has none)");
            check(g.size() == 2 && g[0].size() == 2 && g[0].count("magnet") && g[0].count("_other"), "only the magnet: magnet and _other");
            double balance = 0, rotorErr = 0, peak = 0, sameErr = 0;
            for (size_t i = 0; i < f.size() && i < t.size(); ++i) {
                std::vector<double> sum(6, 0.0);
                double size = 0;
                for (const auto& [name, v] : f[i])
                    for (size_t k = 0; k < 6; ++k) {
                        sum[k] += v[k];
                        size = std::max(size, std::abs(v[k]) * (k < 3 ? 0.02 : 1));
                    }
                for (size_t k = 0; k < 6; ++k) balance = std::max(balance, std::abs(sum[k]) * (k < 3 ? 0.02 : 1) / size);
                const double rotor = f[i].at("iron@rotor")[5] + f[i].at("magnet")[5];
                rotorErr = std::max(rotorErr, std::abs(rotor - t[i][2]));
                peak = std::max(peak, std::abs(t[i][2]));
                for (size_t k = 0; k < 6; ++k) sameErr = std::max(sameErr, std::abs(f[i].at("magnet")[k] - g[i].at("magnet")[k]) / (k < 3 ? 1 / 0.02 : 1) / size);
                std::cout << "    step " << i << ": Arkkio " << t[i][2] << " N*m, iron@rotor + magnet " << rotor << ", iron@stator "
                          << f[i].at("iron@stator")[5] << ", coil_A_pos " << f[i].at("coil_A_pos")[5] << "\n";
            }
            check(balance < 1e-9, "the rows and _other add up to zero", balance, 1e-9);
            check(rotorErr < 1e-2 * peak, "rotor rows against Arkkio (/ peak)", rotorErr / peak, 1e-2);
            check(sameErr < 1e-12, "the magnet row does not depend on which other materials report theirs", sameErr, 1e-12);
            const Json report = readJson(dir / "out-forces" / "fem_report.json");
            check(report["forces"]["bodies"].size() == 4 && report["forces"]["details"] == "Forces/forces.csv", "fem_report: forces");
            bool airWarning = false;
            for (const auto& w : report["warnings"]) airWarning = airWarning || w.get<std::string>().find("materials.air.calc_force") != std::string::npos;
            check(airWarning, "calc_force on air gives a warning");
        }

        std::cout << "2D magnetisation pattern (parallel_array) and mesh only\n";
        write(dir / "array.yaml", machineYaml(kPolygons, 2, "{Br: 1.0, pattern: parallel_array, p: 2, orientation_offset: -90}"));
        check(quietRun(dir / "array.yaml", dir / "out-array") == 0, "parallel_array case runs");
        {
            const auto r2 = csv(dir / "out-array" / "Torque" / "torque.csv");
            double worst = 0;
            for (size_t i = 0; i < r2.size(); ++i) {
                const double error = std::abs(r2[i][2] / rows[i][2] - 1);
                worst = std::isfinite(error) ? std::max(worst, error) : INFINITY;
            }
            check(worst < 1e-9, "parallel_array (2 poles, offset -90) is the parallel magnetisation", worst, 1e-9);
        }
        check(quietRun(dir / "case.yaml", dir / "out-mesh", {}, true) == 0 && readJson(dir / "out-mesh" / "fem_report.json")["status"] == "mesh_only" &&
                  !fs::exists(dir / "out-mesh" / "Torque") && fs::exists(dir / "out-mesh" / "Mesh" / "mesh.vtu"),
              "mesh only: report and mesh, no solve");

        std::cout << "image route (a label image of the test machine, 0.05 mm pixels)\n";
        {
            write(dir / "machine.png", "generated by the test hook");
            const SectionOutline o = polygonSection(machineJson());
            const std::vector<std::array<unsigned char, 3>> colour{{128, 128, 128}, {255, 0, 0}, {0, 0, 128}, {0, 255, 0}, {128, 0, 0},
                                                                   {0, 0, 255},     {0, 128, 0}, {128, 128, 128}, {200, 0, 200}, {200, 0, 200}};
            CaseHooks hooks;
            hooks.readImage = [&](const fs::path&, int& w, int& h) {
                const double pixel = 5e-5;
                w = h = 1200;
                std::vector<unsigned char> rgb(size_t(w) * size_t(h) * 3, 255);
                for (int j = 0; j < h; ++j)
                    for (int i = 0; i < w; ++i) {
                        const int p = partAt(o, {-.03 + (i + .5) * pixel, .03 - (j + .5) * pixel});
                        if (p < 0) continue;
                        for (int k = 0; k < 3; ++k) rgb[3 * (size_t(j) * size_t(w) + size_t(i)) + size_t(k)] = colour[size_t(p)][size_t(k)];
                    }
                return rgb;
            };
            write(dir / "image.yaml", machineYaml("section:\n  image: {file: machine.png, pixel_size: 5.0e-5}\n", 1));
            check(quietRun(dir / "image.yaml", dir / "out-image", hooks) == 0, "image case runs");
            const auto ri = csv(dir / "out-image" / "Torque" / "torque.csv");
            const double e = std::abs(ri.at(0)[2] / rows[0][2] - 1);
            check(e < 3e-3, "image torque against the polygon section", e, 3e-3);
            const Json rep = readJson(dir / "out-image" / "fem_report.json");
            check(rep["section"]["image"]["arcs"].get<int>() > 0 && rep["warnings"].size() == 1, "image fit report and the pixels-across-the-gap warning");
            {
                std::ostringstream log;
                const int code = runMachineCase(dir / "image.yaml", dir / "out-image2", {}, false, log);
                const Json bad = readJson(dir / "out-image2" / "fem_report.json");
                check(code == 1 && bad["error"].get<std::string>().find("reads no images") != std::string::npos,
                      "image without a reader: exit 1 and the error in the report");
            }
            {
                // a second air material in the colour of a coil would turn the coil into air
                std::string y = machineYaml("section:\n  image: {file: machine.png, pixel_size: 5.0e-5}\n", 1);
                const std::string air = "  air: {rgb: [255, 255, 255], mu_r: 1, jz: 0}\n";
                y.replace(y.find(air), air.size(), air + "  slot_air: {rgb: [0, 0, 255], mu_r: 1}\n");
                write(dir / "image-clash.yaml", y);
                std::ostringstream log;
                const int code = runMachineCase(dir / "image-clash.yaml", dir / "out-image-clash", hooks, false, log);
                const Json bad = readJson(dir / "out-image-clash" / "fem_report.json");
                check(code == 1 && bad["error"].get<std::string>().find("share the rgb") != std::string::npos,
                      "image: an air material in the colour of a part is an error");
            }

            // A boundary along the polar lattice (a radius or a circle about the axis) is known only to the pixel, as an
            // edge along the pixels of a square image. Every boundary of the test machine is one, so the lattice puts
            // them on pixel edges (radii r_start + (a + 1/2) dr, angles theta_offset + (b + 1/2) dtheta), where the
            // raster is exact. r along the columns (or the rows), rows counted from the bottom; `shift` rows of turn,
            // undone by theta_offset.
            std::cout << "polar image route (the 2D polar lattice: 600 radii from 0.025 mm by 0.05 mm, 1260 angles from -dtheta/2)\n";
            static constexpr int nr = 600, nt = 1260;
            static constexpr double r0 = 2.5e-5, dr = 5e-5;
            auto polarHooks = [&](bool rOnColumns, int shift) {
                CaseHooks hk;
                hk.readImage = [&o, &colour, rOnColumns, shift](const fs::path&, int& w, int& h) {
                    w = rOnColumns ? nr : nt;
                    h = rOnColumns ? nt : nr;
                    std::vector<unsigned char> rgb(size_t(w) * size_t(h) * 3, 255);
                    for (int a = 0; a < nr; ++a)
                        for (int b = 0; b < nt; ++b) {
                            const double r = r0 + a * dr, t = 2 * kPi * (b - .5) / nt;
                            const int p = partAt(o, {r * std::cos(t), r * std::sin(t)});
                            if (p < 0) continue;
                            const int bs = (b + shift) % nt, column = rOnColumns ? a : bs, row = h - 1 - (rOnColumns ? bs : a);
                            for (int k = 0; k < 3; ++k) rgb[3 * (size_t(row) * size_t(w) + size_t(column)) + size_t(k)] = colour[size_t(p)][size_t(k)];
                        }
                    return rgb;
                };
                return hk;
            };
            auto polarYaml = [&](const std::string& extra) {
                return machineYaml("section:\n  image: {file: machine.png, polar: {r_start: 2.5e-5, r_end: 0.029975" + extra + "}}\n", 1);
            };
            write(dir / "polar.yaml", polarYaml(", theta_offset: \"-pi/1260\""));
            write(dir / "polar-v.yaml", polarYaml(", theta_offset: \"-pi/1260\", r_orientation: vertical"));
            write(dir / "polar-s.yaml", polarYaml(", theta_offset: \"-pi/1260 - 5*2*pi/1260\""));
            check(quietRun(dir / "polar.yaml", dir / "out-polar", polarHooks(true, 0)) == 0 &&
                      quietRun(dir / "polar-v.yaml", dir / "out-polar-v", polarHooks(false, 0)) == 0 &&
                      quietRun(dir / "polar-s.yaml", dir / "out-polar-s", polarHooks(true, 5)) == 0,
                  "polar cases run (r along the columns, along the rows, turned by theta_offset)");
            const double tp = csv(dir / "out-polar" / "Torque" / "torque.csv").at(0)[2];
            const double ep = std::abs(tp / rows[0][2] - 1);
            check(ep < 1e-3, "polar image torque against the polygon section", ep, 1e-3);
            const double ev = std::abs(csv(dir / "out-polar-v" / "Torque" / "torque.csv").at(0)[2] / tp - 1);
            check(ev < 1e-12, "r_orientation vertical: the same section", ev, 1e-12);
            const double es = std::abs(csv(dir / "out-polar-s" / "Torque" / "torque.csv").at(0)[2] / tp - 1);
            check(es < 1e-9, "theta_offset undoes a turned image", es, 1e-9);
            const Json rp = readJson(dir / "out-polar" / "fem_report.json");
            check(rp["section"]["image"]["polar"]["nr"] == nr && rp["section"]["image"]["polar"]["ntheta"] == nt &&
                      std::abs(rp["section"]["image"]["pixel_size"].get<double>() / dr - 1) < 1e-9,
                  "polar report: lattice and the square pixel (dr)");
            rejects([&] { write(dir / "polar-bad1.yaml", polarYaml(", theta_range: pi")); readMachineCase(dir / "polar-bad1.yaml"); },
                    "a polar sector", "whole turn");
            rejects([&] {
                write(dir / "polar-bad2.yaml", machineYaml("section:\n  image: {file: machine.png, origin: [0, 0], polar: {r_start: 0, r_end: 0.03}}\n", 1));
                readMachineCase(dir / "polar-bad2.yaml");
            }, "a polar image with an origin", "centred on the rotation axis");
        }

        std::cout << "materials in the 2D format\n";
        {
            write(dir / "custom.yaml", machineYaml(kPolygons, 1, "{Hc: 1.0e5, pattern: custom, Mx: \"Hc*sqrt(x)\", My: \"0\"}"));
            std::ostringstream quiet;
            const int code = runMachineCase(dir / "custom.yaml", dir / "out-custom", {}, false, quiet);
            check(code == 1 && quiet.str().find("materials.magnet.magnetization: Mx is not a number at x = -") != std::string::npos,
                  "a custom magnetisation that is no number at a point of the magnet is told with the point");
            std::string y = machineYaml(kPolygons, 1, "{Br: 1.0}",
                                        "material_presets:\n  pure_iron_model:\n    B-H: \"($H/(40 + 0.52*$H) + 4*pi*1e-7*$H) * "
                                        "(1.0/(1.0 + exp(-0.1*($H - 40))))\"\n");
            const std::string iron = "  iron: {rgb: [128, 128, 128], mu_r: 1000}";
            y.replace(y.find(iron), iron.size(), "  iron: {rgb: [128, 128, 128], preset: pure_iron_model}");
            write(dir / "bh.yaml", y);
            const MachineCase c = readMachineCase(dir / "bh.yaml");
            const BHCurve ref = BHCurve::fromFunction(pureIronB);
            const auto& bh = c.materials[size_t(c.material("iron"))].bh;
            double worst = 0;
            for (double b : {.1, .8, 1.5, 1.9, 2.4}) worst = std::max(worst, std::abs(bh->h(b) / ref.h(b) - 1));
            check(bh && worst < 1e-12, "B-H formula ($H) through a preset is the pure-iron curve", worst, 1e-12);
            check(c.materials[size_t(c.material("coil_A_pos"))].winding && !c.materials[size_t(c.material("air"))].winding, "jz expressions make windings, jz: 0 does not");
            const auto m0 = c.materials[size_t(c.material("magnet"))].magnetization({.009, 0, 0});
            check(std::abs(m0[0] - 1 / (4e-7 * kPi * 1.05)) < 1e-6 && m0[1] == 0, "magnetisation M0 = Br / (mu0 mu_r), parallel by default");
            auto with = [&](const std::string& name, const std::string& from, const std::string& to) {
                std::string t = machineYaml(kPolygons, 1);
                const size_t at = t.find(from);
                if (at == std::string::npos) throw std::logic_error("test text not found: " + from);
                t.replace(at, from.size(), to);
                write(dir / name, t);
                return dir / name;
            };
            rejects([&] { readMachineCase(with("bad1.yaml", "dimension: 3\n", "dimension: 3\nfoo: 1\n")); }, "unknown key", "Unknown key foo");
            rejects([&] { readMachineCase(with("bad2.yaml", "  polygons: machine.json\n", "  polygons: machine.json\n  image: {file: x.png, pixel_size: 1}\n")); },
                    "two section sources", "exactly one");
            rejects([&] { readMachineCase(with("bad3.yaml", "angle_deg: 7", "angle_deg: 7.5")); }, "rotor turn between band steps", "whole number of band steps");
            rejects([&] { readMachineCase(with("bad3b.yaml", "angle_deg: 7}", "angle_deg: 7, initial_angle_deg: 0.5}")); }, "initial angle between band steps",
                    "the rotor angle at step 0 must be a whole number");
            rejects([&] { Expressions(YAML::Load("{rotor_angle: 1}")); }, "$rotor_angle is reserved", "reserved");
            check(readMachineCase(with("outer.yaml", "sectors: 360}", "sectors: 360, rotor: outer}")).band.outerRotor && !c.band.outerRotor,
                  "gap_band.rotor: outer (default inner)");
            rejects([&] { readMachineCase(with("bad3c.yaml", "sectors: 360}", "sectors: 360, rotor: middle}")); }, "gap_band.rotor", "inner or outer");
            {
                // demagnetisation curves, read as in 2D: Br and the recoil mu_r from the segment next to H = 0, Hcb where B = 0;
                // the magnet is the linear one with that Br and mu_r (here Br 1, mu_r 1.05)
                const std::string given = "  magnet: {rgb: [200, 0, 200], mu_r: 1.05, magnetization: {Br: 1.0, pattern: parallel, angle: 0}}";
                const double mu = 4e-7 * kPi * 1.05, hcb = 1 / mu;
                const auto ref = c.materials[size_t(c.material("magnet"))].magnetization({.009, .002, 0});
                const auto same = [&](const CaseMaterial& m) {
                    const auto v = m.magnetization ? m.magnetization({.009, .002, 0}) : Vec{0, 0, 0};
                    return std::abs(m.mur / 1.05 - 1) < 1e-9 && std::abs(m.curveBr - 1) < 1e-12 && std::abs(m.curveHcb / hcb - 1) < 1e-9 &&
                           std::abs(v[0] / ref[0] - 1) < 1e-9 && std::abs(v[1]) < 1e-9 * ref[0] && m.demagnetisation && !m.bh;
                };
                const MachineCase t = readMachineCase(with("demag1.yaml", given,
                    "  magnet: {rgb: [200, 0, 200], B-H: [[-8.0e5, 0], [\"1 - 4e-7*pi*1.05*8.0e5\", 1.0]], magnetization: {pattern: parallel, angle: 0}}"));
                check(same(t.materials[size_t(t.material("magnet"))]), "demagnetisation table: Br, recoil mu_r and Hcb, the magnetisation of Br and mu_r");
                const MachineCase f = readMachineCase(with("demag2.yaml", given, "  magnet: {rgb: [200, 0, 200], B-H: \"1 + 4e-7*pi*1.05*$H\"}"));
                check(same(f.materials[size_t(f.material("magnet"))]) &&
                          std::any_of(f.warnings.begin(), f.warnings.end(), [](const std::string& w) { return w.find("parallel along x") != std::string::npos; }),
                      "demagnetisation formula (B(0) != 0) without magnetization: parallel along x with a warning");
                const MachineCase s = readMachineCase(with("soft1.yaml", "iron: {rgb: [128, 128, 128], mu_r: 1000}",
                                                           "iron: {rgb: [128, 128, 128], B-H: \"0.01 + 4e-7*pi*1000*$H\", bh_type: soft}"));
                const CaseMaterial& si = s.materials[size_t(s.material("iron"))];
                check(si.bh && !si.demagnetisation && !si.magnetization, "bh_type: soft keeps a biased formula a soft B-H curve");
                {
                    // a soft formula not defined at H = 0 (a Langevin curve) stays soft iron
                    const MachineCase lv = readMachineCase(with("soft3.yaml", "iron: {rgb: [128, 128, 128], mu_r: 1000}",
                        "iron: {rgb: [128, 128, 128], B-H: \"1.5*(1/tanh($H/100) - 100/$H) + 4e-7*pi*$H\"}"));
                    const CaseMaterial& li = lv.materials[size_t(lv.material("iron"))];
                    check(li.bh && !li.demagnetisation, "a soft B-H formula not finite at H = 0");
                }
                for (const char* table : {"B-H: [[-1000, -100, 0, 100, 1000], [-1.5, -0.6, 0, 0.6, 1.5]]}",
                                          "B-H: [[-1000, -100, 100, 1000], [-1.5, -0.6, 0.6, 1.5]], bh_type: soft}"}) {
                    const MachineCase st = readMachineCase(with("soft2.yaml", "iron: {rgb: [128, 128, 128], mu_r: 1000}",
                                                                std::string("iron: {rgb: [128, 128, 128], ") + table));
                    const CaseMaterial& sm = st.materials[size_t(st.material("iron"))];
                    check(sm.bh && !sm.demagnetisation && !sm.magnetization, "a symmetric soft B-H table (or bh_type: soft) stays soft iron");
                }
                {
                    // a demagnetisation table into the first quadrant: Br and the recoil from the segment across H = 0
                    const MachineCase dq = readMachineCase(with("demag3.yaml", given,
                        "  magnet: {rgb: [200, 0, 200], B-H: [[-8.0e5, 0, 1.0e5], [\"1 - 4e-7*pi*1.05*8.0e5\", 1.0, 1.05]], "
                        "magnetization: {pattern: parallel, angle: 0}}"));
                    check(same(dq.materials[size_t(dq.material("magnet"))]), "a demagnetisation table into the first quadrant");
                }
                rejects([&] { readMachineCase(with("bad4.yaml", "mu_r: 1000}", "B-H: [[0, 100], [0.5, 1.0]]}")); }, "a remanent soft B-H table",
                        "a remanent curve");
                check(quietRun(dir / "demag1.yaml", dir / "out-demag", {}, true) == 0 &&
                          std::abs(readJson(dir / "out-demag" / "fem_report.json")["demagnetisation_curves"]["magnet"]["recoil_mu_r"].get<double>() / 1.05 - 1) < 1e-9,
                      "fem_report: the demagnetisation curve's Br, recoil mu_r and Hcb");
            }
            {
                // the field arrays: export.fields as a list, else the 2D transient.export_fields (2D names), B always
                const MachineCase a = readMachineCase(with("fields1.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}",
                                                           "solver_3d: {linear: {tolerance: 1.0e-11}}\nexport: {fields: [B, H, Az]}"));
                const MachineCase b = readMachineCase(with("fields2.yaml", "angle_deg: 7}]}", "angle_deg: 7}], export_fields: [Mu, Forces, EnergyDensity, Jz]}"));
                check(a.fields && a.fieldArrays == std::set<std::string>{"H", "A"} && b.fieldArrays == std::set<std::string>{"mu_r", "energy_density", "J"} &&
                          c.fieldArrays.size() == 6,
                      "export.fields list and transient.export_fields (2D names); all by default");
                const MachineCase u = readMachineCase(with("fields3.yaml", "angle_deg: 7}]}", "angle_deg: 7}], export_fields: [Bx, H]}"));
                check(u.fieldArrays == std::set<std::string>{"H"} &&
                          std::any_of(u.warnings.begin(), u.warnings.end(), [](const std::string& s) { return s.find("unknown field Bx") != std::string::npos; }),
                      "transient.export_fields: an unknown name is ignored with a warning (as in 2D)");
                const MachineCase ef = readMachineCase(with("fields4.yaml", "angle_deg: 7}]}", "angle_deg: 7}], export_fields: []}"));
                check(ef.fieldArrays.size() == 6, "transient.export_fields: an empty list exports every field (as in 2D)");
                rejects([&] { readMachineCase(with("bad16.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}",
                                                   "solver_3d: {linear: {tolerance: 1.0e-11}}\nexport: {fields: [Bx]}")); },
                        "an unknown export.fields name", "unknown field Bx");
                check(quietRun(dir / "fields1.yaml", dir / "out-fields") == 0, "a run writing B and H only");
                const std::string vtu = read(dir / "out-fields" / "Fields" / "step_0000.vtu");
                const std::string head = vtu.substr(0, vtu.find("<AppendedData"));
                check(head.find("Name=\"B\"") != std::string::npos && head.find("Name=\"H\"") != std::string::npos &&
                          head.find("Name=\"H_magnitude\"") != std::string::npos && head.find("Name=\"B_magnitude\"") != std::string::npos &&
                          head.find("Name=\"A\"") != std::string::npos && head.find("Name=\"mu_r\"") == std::string::npos &&
                          head.find("Name=\"J\"") == std::string::npos,
                      "the step VTU holds the chosen arrays");
            }
            {
                // mu_r(H) is the secant permeability B / (mu0 H), as in 2D: a formula and a table become B-H curves
                auto worstRatio = [](const BHCurve& a, const BHCurve& b) {
                    double w = 0;
                    for (double t : {.05, .3, .9, 1.4, 1.8, 2.2, 3.0}) w = std::max(w, std::abs(a.h(t) / b.h(t) - 1));
                    return w;
                };
                const MachineCase cf = readMachineCase(with("mur-formula.yaml", "mu_r: 1000}", "mu_r: \"1 + 2000/(1 + $H*$H/90000)\"}"));
                const auto& bf = cf.materials[size_t(cf.material("iron"))].bh;
                const BHCurve rf = BHCurve::fromFunction([](double h) { return 4e-7 * kPi * (1 + 2000 / (1 + h * h / 90000)) * h; });
                const double wf = bf ? worstRatio(*bf, rf) : 1;
                check(wf < 1e-12, "mu_r formula of $H = the B-H curve mu0 mu_r(H) H", wf, 1e-12);
                const MachineCase ct = readMachineCase(with("mur-table.yaml", "mu_r: 1000}", "mu_r: [[0, 100, 1000, 10000], [3000, 4000, 1500, 200]]}"));
                const auto& bt = ct.materials[size_t(ct.material("iron"))].bh;
                const BHCurve rt({100, 1000, 10000}, {4e-7 * kPi * 4000 * 100, 4e-7 * kPi * 1500 * 1000, 4e-7 * kPi * 200 * 10000});
                const double wt = bt ? worstRatio(*bt, rt) : 1;
                check(wt < 1e-12, "mu_r table [[H], [mu_r]] = the B-H table of mu0 mu_r H", wt, 1e-12);
                const MachineCase c1 = readMachineCase(with("mur-one.yaml", "mu_r: 1000}", "mu_r: [[0, 1000], [2000, 2000]]}"));
                const auto& b1 = c1.materials[size_t(c1.material("iron"))].bh;
                const double b1end = 4e-7 * kPi * 2000 * 1000;
                check(b1 && std::abs(b1->h(b1end + 1) - (1000 + 1 / (4e-7 * kPi))) < 1e-6, "a one-point mu_r table saturates above its point");
                rejects([&] { readMachineCase(with("bad-mur3.yaml", "mu_r: 1000}", "mu_r: \"1 + 2000*sqrt(1 - $H/5000)\"}")); }, "a mu_r formula that is not finite",
                        "materials.iron.mu_r");
                rejects([&] { readMachineCase(with("bad-mur.yaml", "mu_r: 1000}", "mu_r: [[100, 1000], [4000, 100]]}")); }, "a mu_r table with B falling",
                        "must increase");
                rejects([&] { readMachineCase(with("bad-mur2.yaml", "mu_r: 1.05, magnetization", "mu_r: \"1.05 + 0*$H\", magnetization")); },
                        "an H-dependent mu_r on a magnet", "linear mu_r");
            }
            {
                const MachineCase lc = readMachineCase(with("lam.yaml", "mu_r: 1000}", "mu_r: 1000, lamination: {stacking_factor: 0.95, in_plane: false}}"));
                const CaseMaterial& li = lc.materials[size_t(lc.material("iron"))];
                check(li.stackingFactor == .95 && !li.laminateInPlane, "lamination: stacking factor and in-plane flag");
                const MachineCase rc = readMachineCase(
                    with("ring.yaml", "layers: 2}", "layers: 2, coil_ends: {type: ring, overhang: 0.002, ring_length: 0.004}}"));
                check(rc.coilEnds == MachineModel::CoilEnds::Ring && rc.coilOverhang == .002 && rc.ringLength == .004, "stack.coil_ends: ring");
            }
            {
                const MachineCase mc = readMachineCase(
                    with("sizes.yaml", "section_mesh: {max_size: 0.002}", "section_mesh: {max_size: 0.002, parts: {magnet: {edge_size: 0.0003}, air: {max_size: 0.001}}}"));
                check(mc.meshParts.size() == 2 && mc.meshParts[0].first == "magnet" && mc.meshParts[0].second[1] == .0003 && mc.meshParts[1].first == "air" &&
                          mc.meshParts[1].second[0] == .001,
                      "section_mesh.parts: per-material sizes");
            }
            rejects([&] { readMachineCase(with("bad9.yaml", "section_mesh: {max_size: 0.002}", "section_mesh: {parts: {magnets: {max_size: 0.001}}}")); },
                    "mesh size for no material", "unknown material magnets");
            rejects([&] { readMachineCase(with("bad10.yaml", "section_mesh: {max_size: 0.002}", "section_mesh: {parts: {magnet: {}}}")); }, "mesh rule without a size",
                    "max_size or edge_size");
            rejects([&] { readMachineCase(with("bad5.yaml", "mu_r: 1000}", "mu_r: 1000, lamination: {stacking_factor: 1.2}}")); }, "stacking factor above 1",
                    "(0, 1]");
            rejects([&] { readMachineCase(with("bad6.yaml", "layers: 2}", "layers: 2, coil_ends: {type: rings}}")); }, "coil ends type",
                    "extended, confined or ring");
            rejects([&] { readMachineCase(with("bad5.yaml", "-$Je*cos", "$N*cos")); }, "$N in jz", "2D only");
            rejects([&] { readMachineCase(with("bad6.yaml", "pattern: parallel,", "pattern: spiral,")); }, "unknown pattern", "unknown pattern spiral");
            rejects([&] { readMachineCase(with("bad7.yaml", "material: magnet}", "material: magnets}")); }, "rule naming no material", "unknown material magnets");
            const MachineCase w2 = readMachineCase(with("warn.yaml", "dimension: 3\n", "dimension: 3\ncoordinate_system: polar\n"));
            check(w2.warnings.size() == 1 && w2.warnings[0].find("coordinate_system") != std::string::npos, "2D-only keys give a warning");
            const MachineCase w3 = readMachineCase(with("warn2.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}",
                                                        "solver_3d: {linear: {tolerance: 1.0e-12}, newton: {step_splits: 2}}"));
            check(w3.warnings.size() == 1 && w3.warnings[0].find("below 1e-11") != std::string::npos && w3.stepSplits == 2 && c.stepSplits == 3,
                  "linear tolerance below 1e-11: a warning; newton.step_splits (default 3)");
            rejects([&] { readMachineCase(with("bad11.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}", "solver_3d: {newton: {step_splits: 11}}")); },
                    "step_splits above 10", "0 to 10");
            // a part no rule matches: the folder gets an error report
            const fs::path unmatched = with("bad8.yaml", "    - {match: {role: rotor}, material: iron}\n", "");
            std::ostringstream log;
            check(runMachineCase(unmatched, dir / "out-bad", {}, false, log) == 1 && readJson(dir / "out-bad" / "fem_report.json")["status"] == "error" &&
                      log.str().find("No material for section part") != std::string::npos,
                  "a part without a material: exit 1 and an error report");
            rejects([&] { runMachineCase(dir / "case.yaml", dir / "out", {}, false, log); }, "existing results are not overwritten", "new or empty");
            // two extra levels nearest to the same mesh level (levels 0, 5, 10 mm)
            const fs::path levels = with("bad9.yaml", "stack: {z0: 0, z1: 0.01, layers: 2}", "stack: {z0: 0, z1: 0.01, layers: 2, extra_levels: [0.004, 0.006]}");
            check(runMachineCase(levels, dir / "out-levels", {}, false, log) == 1 &&
                      readJson(dir / "out-levels" / "fem_report.json")["error"].get<std::string>().find("same mesh level") != std::string::npos,
                  "two extra levels that would move the same mesh level: exit 1");

            // the band: the gap between the magnetic parts (magnets r 10 mm, stator 10.5 mm), the sectors from it (auto),
            // the size estimate and the memory limit
            const Json done = readJson(dir / "out" / "fem_report.json");
            const double gap = done["band"]["magnetic_gap_m"].get<double>();
            BandSpec band;
            band.rInner = .010;
            band.rOuter = .0105;
            check(std::abs(gap - .0005) < 1e-7 && done["band"]["sectors"] == 360 && !done["band"].contains("auto") &&
                      done["band"]["torque_error_bound"].get<double>() == bandTorqueErrorBound(band, gap, 360),
                  "band report: the magnetic gap and the error bound of the given sectors", gap - .0005, 1e-7);
            const double unknowns = done["estimate"]["unknowns"].get<double>(), edges = done["mesh"]["edges"].get<double>();
            const double memory = done["estimate"]["memory_gb"].get<double>();
            check(unknowns >= edges && unknowns < 1.05 * edges && memory > 0 && std::abs(done["estimate"]["memory_low_gb"].get<double>() * 1.6 - memory) < 1e-12 * memory &&
                      done["estimate"]["memory_limit_gb"].is_null() && done["peak_memory_gb"].get<double>() > 0,
                  "size estimate: the unknowns within 5 % above the prism edges, the memory and the measured peak", unknowns / edges - 1, .05);
            const fs::path autoYaml = with("auto.yaml", "sectors: 360}", "sectors: auto}");
            const MachineCase ca = readMachineCase(autoYaml);
            check(ca.autoSectors && ca.band.sectors == 0 && bandSectorMultiple(ca) == 360 && !c.autoSectors,
                  "gap_band.sectors: auto (7 deg steps: a multiple of 360)");
            check(quietRun(autoYaml, dir / "out-auto", {}, true) == 0, "sectors: auto, mesh only");
            const Json ra = readJson(dir / "out-auto" / "fem_report.json");
            // 0.85 (s / g)^2 sqrt(g / R) <= 0.002: 1248 sectors, a multiple of 360: 1440
            check(ra["band"]["sectors"] == 1440 && ra["band"]["auto"]["sectors_for_error"] == 1248 && ra["band"]["auto"]["multiple_of"] == 360 &&
                      ra["band"]["torque_error_bound"].get<double>() < .002 && ra["mesh"]["band_triangles"] == 2 * 4 * 1440,
                  "sectors: auto picks 1440 for the test machine (0.2 %)");
            const MachineCase ct = readMachineCase(with("auto2.yaml", "sectors: 360}", "torque_tolerance: 0.001}"));
            check(ct.autoSectors && ct.sectorTolerance == .001 && ct.warnings.empty(), "gap_band without sectors: auto, with its torque_tolerance");
            check(quietRun(dir / "auto2.yaml", dir / "out-auto2", {}, true) == 0 && readJson(dir / "out-auto2" / "fem_report.json")["band"]["sectors"] == 1800,
                  "torque_tolerance 0.1 %: 1765 sectors for the bound, 1800");
            const MachineCase cw = readMachineCase(with("warn3.yaml", "sectors: 360}", "sectors: 360, torque_tolerance: 0.001}"));
            check(cw.warnings.size() == 1 && cw.warnings[0].find("sectors: auto only") != std::string::npos, "torque_tolerance with given sectors: a warning");
            rejects([&] { readMachineCase(with("bad12.yaml", "angle_deg: 7}", "angle_rad: 0.1}")); }, "a turn per step that no band can step (given sectors)",
                    "whole number of band steps");
            std::string text = machineYaml(kPolygons, 1);
            for (const auto& [from, to] : {std::pair<std::string, std::string>{"sectors: 360", "sectors: auto"}, {"angle_deg: 7", "angle_rad: 0.1"}})
                text.replace(text.find(from), from.size(), to);
            write(dir / "bad13.yaml", text);
            rejects([&] { readMachineCase(dir / "bad13.yaml"); }, "sectors: auto with a turn per step of no whole fraction of the turn", "whole fraction of the turn");
            rejects([&] { readMachineCase(with("bad14.yaml", "sectors: 360}", "sectors: auto, torque_tolerance: 0}")); }, "torque_tolerance 0", "(0, 1)");
            const fs::path limit = with("limit.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}", "solver_3d: {linear: {tolerance: 1.0e-11}, memory_limit_gb: 0.001}");
            check(runMachineCase(limit, dir / "out-limit", {}, false, log) == 1 &&
                      readJson(dir / "out-limit" / "fem_report.json")["error"].get<std::string>().rfind("FEM3D_TOO_LARGE", 0) == 0,
                  "an estimate above solver_3d.memory_limit_gb: exit 1 before the solve");
            check(quietRun(limit, dir / "out-limit-mesh", {}, true) == 0 &&
                      readJson(dir / "out-limit-mesh" / "fem_report.json")["warnings"].dump().find("FEM3D_TOO_LARGE") != std::string::npos,
                  "the same with --mesh-only: a warning");
            // the limits of a server hold whatever the case says
            const auto refused = [&](const char* name, const fs::path& yaml, const std::string& text) {
                const Json r = (runMachineCase(yaml, dir / name, {}, false, log), readJson(dir / name / "fem_report.json"));
                check(r["status"] == "error" && r["error"].get<std::string>().rfind("FEM3D_TOO_LARGE", 0) == 0 && r["error"].get<std::string>().find(text) != std::string::npos,
                      std::string("a server's limit stops the run: ") + name);
                return r["estimate"];
            };
            {
                const fs::path loose = with("loose.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}", "solver_3d: {linear: {tolerance: 1.0e-11}, memory_limit_gb: 0}");
                Environment most("OMFDM_MAX_MEMORY_GB", "0.002");
                check(refused("out-server", loose, "this server allows")["memory_limit_gb"] == .002, "memory_limit_gb: 0 does not lift the server's limit");
                check(refused("out-server-own", limit, "solver_3d.memory_limit_gb")["memory_limit_gb"] == .001, "a lower limit of the case stays");
                most.set("1000");
                check(quietRun(loose, dir / "out-server-wide", {}, true) == 0 && readJson(dir / "out-server-wide" / "fem_report.json")["estimate"]["memory_limit_gb"] == 1000,
                      "a server's limit above the estimate");
                most.set("much");
                check(quietRun(loose, dir / "out-server-bad") == 1 &&
                          readJson(dir / "out-server-bad" / "fem_report.json")["error"].get<std::string>().find("OMFDM_MAX_MEMORY_GB: a number above 0") != std::string::npos,
                      "a limit that is no number stops the run");
            }
            {
                Environment most("OMFDM_MAX_ELEMENTS", "1000");
                check(refused("out-elements", dir / "case.yaml", "above the 1000 elements this server allows")["element_limit"] == 1000, "the element limit is in the report");
                check(quietRun(dir / "case.yaml", dir / "out-elements-mesh", {}, true) == 0 &&
                          readJson(dir / "out-elements-mesh" / "fem_report.json")["warnings"].dump().find("this server allows") != std::string::npos,
                      "the same with --mesh-only: a warning");
            }
            rejects([&] { readMachineCase(with("bad15.yaml", "solver_3d: {linear: {tolerance: 1.0e-11}}", "solver_3d: {memory_limit_gb: -1}")); },
                    "a negative memory limit", ">= 0");
        }

        std::cout << "a sector: the anti-periodic half of the test machine against the full section\n";
        {
            // 30 steps of 7 degrees: past the half turn (the rotor's sources change sign there)
            std::string full = machineYaml(kPolygons, 30);
            for (const char* key : {"iron: {rgb: [128, 128, 128], mu_r: 1000", "magnet: {rgb: [200, 0, 200], mu_r: 1.05", "coil_A_pos: {rgb: [255, 0, 0]",
                                    "coil_A_neg: {rgb: [128, 0, 0]"}) {
                const size_t at = full.find(key);
                full.insert(at + std::string(key).size(), ", calc_force: true");
            }
            const std::string poly = "  polygons: machine.json\n";
            auto sector = [&](const std::string& spec) {
                std::string y = full;
                y.replace(y.find(poly), poly.size(), poly + "  sector: " + spec + "\n");
                return y;
            };
            write(dir / "sector-full.yaml", full);
            write(dir / "sector-half.yaml", sector("{count: 2, anti_periodic: true, start_deg: 0}"));
            write(dir / "sector-wrong.yaml", sector("{count: 2}"));
            check(quietRun(dir / "sector-full.yaml", dir / "out-sector-full") == 0 && quietRun(dir / "sector-half.yaml", dir / "out-sector-half") == 0 &&
                      quietRun(dir / "sector-wrong.yaml", dir / "out-sector-wrong") == 0,
                  "full, sector and wrongly periodic cases run");
            // copies of a face with other iron, and the warnings of a mesh-only run
            {
                std::string y = sector("{count: 2, anti_periodic: true, start_deg: 0}");
                for (const auto& [key, law] : {std::pair<const char*, const char*>{"coil_A_pos: {rgb: [255, 0, 0]", ", B-H: \"$H*4*pi*1e-7*2000\""},
                                               {"coil_A_neg: {rgb: [128, 0, 0]", ", B-H: \"$H*4*pi*1e-7*20\""}})
                    y.insert(y.find(key) + std::string(key).size(), law);
                write(dir / "sector-curves.yaml", y);
                std::string same = y;
                same.replace(same.find("1e-7*20\""), 8, "1e-7*2000\"");
                write(dir / "sector-curves-same.yaml", same);
                std::ostringstream quiet;
                const auto warnings = [&](const char* yaml, const char* out) {
                    return runMachineCase(dir / yaml, dir / out, {}, true, quiet) == 0 ? readJson(dir / out / "fem_report.json")["warnings"].dump() : std::string("failed");
                };
                check(warnings("sector-curves.yaml", "out-sector-curves").find("coil_A_neg in sector 1 (a different material law") != std::string::npos ||
                          readJson(dir / "out-sector-curves" / "fem_report.json")["warnings"].dump().find("coil_A_pos in sector 1 (a different material law") != std::string::npos,
                      "--mesh-only: a sector copy with another B-H curve is told");
                check(warnings("sector-curves-same.yaml", "out-sector-curves-same") == "[]", "equal curves of two materials are not");
                check(warnings("sector-wrong.yaml", "out-sector-wrong-mesh").find("not periodic") != std::string::npos, "--mesh-only: a wrongly periodic section is told");
            }
            const auto tf = csv(dir / "out-sector-full" / "Torque" / "torque.csv"), th = csv(dir / "out-sector-half" / "Torque" / "torque.csv");
            const auto ff = csv(dir / "out-sector-full" / "FluxLinkage" / "flux_linkage.csv"), fh = csv(dir / "out-sector-half" / "FluxLinkage" / "flux_linkage.csv");
            const auto wf = csv(dir / "out-sector-full" / "FluxLinkage" / "winding_linkage.csv"),
                       wh = csv(dir / "out-sector-half" / "FluxLinkage" / "winding_linkage.csv");
            double peak = 0, dT = 0, dW = 0, phiPeak = 0, dPhi = 0, psiPeak = 0, dPsi = 0;
            for (size_t i = 0; i < tf.size() && i < th.size(); ++i) {
                peak = std::max(peak, std::abs(tf[i][2]));
                dT = std::max(dT, std::abs(th[i][2] - tf[i][2]));
                dW = std::max(dW, std::abs(th[i][th[i].size() - 8] / tf[i][tf[i].size() - 8] - 1));
                for (size_t k = 1; k < 4; ++k) {
                    phiPeak = std::max(phiPeak, std::abs(ff[i][k]));
                    dPhi = std::max(dPhi, std::abs(fh[i][k] - ff[i][k]));
                }
                for (size_t k = 7; k < 13; ++k) {
                    psiPeak = std::max(psiPeak, std::abs(wf[i][k]));
                    dPsi = std::max(dPsi, std::abs(wh[i][k] - wf[i][k]));
                }
                if (i % 5 == 0 || i == 25 || i == 26)
                    std::cout << "    step " << i << " (" << tf[i][1] << " deg): torque " << th[i][2] << " (full " << tf[i][2] << "), Phi_A " << fh[i][1] << " ("
                              << ff[i][1] << ")\n";
            }
            check(tf.size() == 30 && th.size() == 30, "30 steps each");
            check(dT < 1e-2 * peak, "torque: the half against the full section (/ peak, the meshes differ)", dT / peak, 1e-2);
            check(dW < 1e-3, "co-energy", dW, 1e-3);
            check(dPhi < 1e-3 * phiPeak, "flux linkage of every phase, A- on the other half (/ peak)", dPhi / phiPeak, 1e-3);
            check(dPsi < 1e-3 * psiPeak, "winding linkage of every material (/ peak)", dPsi / psiPeak, 1e-3);
            const Json rf = readJson(dir / "out-sector-full" / "fem_report.json"), rh = readJson(dir / "out-sector-half" / "fem_report.json");
            double area = 0;
            for (const auto& [name, v] : rf["section"]["material_area_m2"].items())
                area = std::max(area, std::abs(rh["section"]["material_area_m2"][name].get<double>() / v.get<double>() - 1));
            check(area < 1e-12 && rh["section"]["sector"]["count"] == 2 && rh["section"]["sector"]["anti_periodic"] == true,
                  "fem_report: the full machine's material areas, the sector", area, 1e-12);
            check(rh["warnings"].empty(), "no warnings for the anti-periodic half");
            // forces: the magnets (both) and the rotor iron about the axis, the in-plane parts zero
            std::ifstream fcsv(dir / "out-sector-half" / "Forces" / "forces.csv"), gcsv(dir / "out-sector-full" / "Forces" / "forces.csv");
            std::map<std::pair<int, std::string>, std::vector<double>> fr, gr;
            auto readRows = [](std::ifstream& in, std::map<std::pair<int, std::string>, std::vector<double>>& out) {
                std::string line;
                std::getline(in, line);
                while (std::getline(in, line)) {
                    std::stringstream ss(line);
                    std::string cell, name;
                    int step = 0;
                    std::vector<double> v;
                    for (int k = 0; std::getline(ss, cell, ','); ++k) {
                        if (k == 0) step = std::stoi(cell);
                        else if (k == 2) name = cell;
                        else if (k > 2) v.push_back(std::stod(cell));
                    }
                    out[{step, name}] = v;
                }
            };
            readRows(fcsv, fr);
            readRows(gcsv, gr);
            double dF = 0, fPeak = 0, plane = 0;
            for (const auto& [key, v] : gr) {
                if (key.second == "_other" || !fr.count(key)) continue;
                fPeak = std::max(fPeak, std::abs(v[5]));
                dF = std::max(dF, std::abs(fr.at(key)[5] - v[5]));
                plane = std::max({plane, std::abs(fr.at(key)[0]), std::abs(fr.at(key)[1])});
            }
            check(fr.count({0, "magnet"}) && fr.count({0, "iron@rotor"}) && fr.count({0, "iron@stator"}), "force rows: magnet, iron@rotor, iron@stator");
            check(dF < 5e-3 * fPeak, "body torques against the full section (/ peak)", dF / fPeak, 5e-3);
            check(plane == 0, "in-plane force of a body with its copy: zero");
            // A+ in the half, its copy A-: one body of both materials, the sum of the full section's two rows
            double dA = 0, aPeak = 0;
            bool oneRow = true;
            for (int i = 0; i < 30; ++i) {
                const auto it = fr.find({i, "coil_A_neg+coil_A_pos"});
                oneRow = oneRow && it != fr.end() && !fr.count({i, "coil_A_pos"}) && !fr.count({i, "coil_A_neg"});
                if (it == fr.end()) continue;
                const double full = gr.at({i, "coil_A_pos"})[5] + gr.at({i, "coil_A_neg"})[5];
                aPeak = std::max(aPeak, std::abs(full));
                dA = std::max(dA, std::abs(it->second[5] - full));
            }
            check(oneRow, "a coil and its copy: one row, coil_A_neg+coil_A_pos");
            // the coils' rows are their Lorentz torques (2e-4; 5 % when the coil rows were taken from the contacts)
            check(dA < 2e-3 * aPeak, "its torque: the full section's A+ and A- rows (/ peak, the meshes differ)", dA / aPeak, 2e-3);
            const Json rw = readJson(dir / "out-sector-wrong" / "fem_report.json");
            size_t issues = 0;
            for (const auto& w : rw["warnings"]) issues += w.get<std::string>().find("not periodic") != std::string::npos ? 1 : 0;
            check(issues >= 2, "a periodic half of an anti-periodic machine: warnings (coils, magnets)", double(issues));
            // the two magnets as two materials of one magnetisation, the rotor at -20, 170, 360 and 550 degrees: a magnet of
            // the field files has the material and the magnetisation of the one that stands there
            {
                Json two = machineJson();
                two["parts"][8]["role"] = "magnet_n";
                two["parts"][9]["role"] = "magnet_s";
                writeJson(dir / "machine-two.json", two);
                std::string y = sector("{count: 2, anti_periodic: true, start_deg: 0}");
                const auto swap = [&](const std::string& from, const std::string& to) { y.replace(y.find(from), from.size(), to); };
                swap("machine.json", "machine-two.json");
                swap("    - {match: {role: magnet}, material: magnet}\n",
                     "    - {match: {role: magnet_n}, material: magnet_n}\n    - {match: {role: magnet_s}, material: magnet_s}\n");
                const size_t at = y.find("  magnet: {"), end = y.find('\n', at) + 1;
                const std::string law = y.substr(at + 9, end - at - 9);
                y.replace(at, end - at, "  magnet_n:" + law + "  magnet_s:" + law);
                swap("total_steps: 30", "total_steps: 4");
                swap("angle_deg: 7}", "angle_deg: 190, initial_angle_deg: -20}");
                write(dir / "sector-two.yaml", y);
                check(quietRun(dir / "sector-two.yaml", dir / "out-sector-two") == 0 && quietRun(dir / "sector-two.yaml", dir / "out-sector-two-mesh", {}, true) == 0,
                      "two materials of magnets: the case and its mesh");
                const Json report = readJson(dir / "out-sector-two" / "fem_report.json");
                check(report["warnings"].empty(), "no warnings: the magnets are alike but for their names");
                const auto wrongMagnets = [&](const fs::path& file, double degrees, size_t& magnets) {
                    const std::string vtu = read(file);
                    const auto points = vtuArrayOf<double>(vtu, "Points"), material = vtuArrayOf<double>(vtu, "material");
                    const auto nodes = vtuArrayOf<int64_t>(vtu, "connectivity");
                    const bool fields = vtu.find("Name=\"M\"") != std::string::npos;
                    const auto M = fields ? vtuArrayOf<double>(vtu, "M") : std::vector<double>{};
                    const double cs = std::cos(degrees * kPi / 180), sn = std::sin(degrees * kPi / 180), size = 1 / (4e-7 * kPi * 1.05);
                    size_t wrong = 0;
                    magnets = 0;
                    for (size_t p = 0; p < material.size(); ++p) {
                        const std::string name = material[p] < 0 ? "" : report["materials"][size_t(material[p])].get<std::string>();
                        if (name.rfind("magnet_", 0) != 0) continue;
                        ++magnets;
                        double x = 0, yy = 0;
                        for (size_t k = 0; k < 6; ++k) x += points[3 * size_t(nodes[6 * p + k])] / 6, yy += points[3 * size_t(nodes[6 * p + k]) + 1] / 6;
                        const bool named = name == (x * cs + yy * sn > 0 ? "magnet_n" : "magnet_s");
                        const bool magnetised = !fields || std::hypot(M[3 * p] - size * cs, M[3 * p + 1] - size * sn) < 1e-6 * size;
                        wrong += named && magnetised ? 0 : 1;
                    }
                    return wrong;
                };
                for (int step = 0; step < 4; ++step) {
                    size_t magnets = 0;
                    const size_t wrong = wrongMagnets(dir / "out-sector-two" / "Fields" / ("step_000" + std::to_string(step) + ".vtu"), -20 + 190 * step, magnets);
                    check(magnets > 0 && wrong == 0, "rotor at " + std::to_string(-20 + 190 * step) + " degrees: magnets of a wrong name or magnetisation", double(wrong), 0);
                }
                size_t magnets = 0;
                const size_t wrong = wrongMagnets(dir / "out-sector-two-mesh" / "Mesh" / "mesh.vtu", -20, magnets);
                check(magnets > 0 && wrong == 0, "--mesh-only, rotor at -20 degrees: magnets of a wrong name", double(wrong), 0);
            }
            rejects([&] { write(dir / "sector-bad1.yaml", sector("{count: 7}")); readMachineCase(dir / "sector-bad1.yaml"); }, "sector count and band sectors",
                    "multiple of section.sector.count");
            rejects([&] { write(dir / "sector-bad2.yaml", sector("{count: 3, anti_periodic: true}")); readMachineCase(dir / "sector-bad2.yaml"); },
                    "odd anti-periodic count", "even count");
            rejects([&] { write(dir / "sector-bad3.yaml", sector("{count: 2, start_deg: 0.5}")); readMachineCase(dir / "sector-bad3.yaml"); },
                    "start between band steps", "whole number of band steps");
            std::ostringstream log;
            write(dir / "sector-bad4.yaml", sector("{count: 2, anti_periodic: true, start_deg: 30}"));
            check(runMachineCase(dir / "sector-bad4.yaml", dir / "out-sector-bad4", {}, false, log) == 1 &&
                      readJson(dir / "out-sector-bad4" / "fem_report.json")["error"].get<std::string>().find("start the sector between coils") != std::string::npos,
                  "a sector side through a coil: exit 1");
        }

        // fixtures of the MagFEM3D command-line tests; the CAD route (an STL of the machine) runs where MagFEM3D reads
        // CAD files and is compared with the polygon case (`out`)
        write(dir / "cli.yaml", machineYaml(kPolygons, 2));
        write(dir / "bad.yaml", machineYaml(kPolygons, 2) + "unknown_key: 1\n");
        {
            Json partData;
            write(dir / "machine.stl", machineStl(partData));
            writeJson(dir / "machine_parts.json", partData);
            std::string cad = kPolygons;
            const std::string poly = "  polygons: machine.json\n";
            cad.replace(cad.find(poly), poly.size(),
                        "  cad: {file: machine.stl, z: 0.005, box: [-0.03, -0.03, 0.03, 0.03], part_data: machine_parts.json, fit_tolerance: 5.0e-7}\n");
            write(dir / "cad.yaml", machineYaml(cad, 1));
            check(partData.size() == 10 && partData[1]["winding"] == "A+", "fixture: the STL's part data");
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
