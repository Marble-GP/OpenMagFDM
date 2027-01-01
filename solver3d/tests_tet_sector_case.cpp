// Sector models of whole 3D machines (mesh_3d.sector): the CAD file cut to one sector and meshed by Gmsh with the same mesh on
// both sides (gmsh_machine.h), and its run from a YAML against that of the whole machine.
//   mesh     the sector's volume, sides and sliding surface
//   run      a run against the same run of the whole machine made of the sector's mesh and its copies: every result equal
//   ends     the same of a distributed winding whose end windings go through the sides
//   whole    against the whole machine meshed on its own; a CAD file that holds the sector alone
//   still    a model without a rotor, a part moving along the axis
//   reader   the keys, what is refused, and the warnings of a machine that does not repeat as stated
#include "machine_case.h"
#include "tet_machine.h"
#include "test_gmsh.h"
#include "test_sector.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
void below(double value, double limit, const std::string& what) { check(value <= limit, what, value, limit); }
template <class F>
void refuses(const std::string& what, const std::string& expect, F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        const bool ok = std::string(e.what()).find(expect) != std::string::npos;
        check(ok, what + (ok ? "" : std::string(" (message: ") + e.what() + ")"));
        return;
    }
    check(false, what + " (accepted)");
}

// A machine with p pole pairs, 2 p magnets on a solid rotor (r 8 and 10 mm, 120 electrical degrees) and 6 p slots (r 10.5 to
// 14 mm) with a coil side in each, 6 mm long. Solids: the rotor 1, the stator 2, the magnets 11 .., the coil sides 101 ..
std::string machine(int p) {
    std::ostringstream g;
    g << "mm = 1e-3;\nL = 6 * mm;\np = " << p << ";\n" << R"(
Cylinder(1) = {0, 0, 0, 0, 0, L, 8 * mm};
For k In {0:2*p-1}
  Cylinder(1000) = {0, 0, 0, 0, 0, L, 10 * mm, 2 * Pi / 3 / p};
  Cylinder(1001) = {0, 0, 0, 0, 0, L, 8 * mm, 2 * Pi / 3 / p};
  BooleanDifference(11 + k) = { Volume{1000}; Delete; }{ Volume{1001}; Delete; };
  Rotate {{0, 0, 1}, {0, 0, 0}, -Pi / 3 / p + k * Pi / p} { Volume{11 + k}; }
EndFor
For k In {0:6*p-1}
  Cylinder(1000) = {0, 0, 0, 0, 0, L, 14 * mm, Pi / 9 / p};
  Cylinder(1001) = {0, 0, 0, 0, 0, L, 10.5 * mm, Pi / 9 / p};
  BooleanDifference(101 + k) = { Volume{1000}; Delete; }{ Volume{1001}; Delete; };
  Rotate {{0, 0, 1}, {0, 0, 0}, (20 + 60 * k) * Pi / 180 / p} { Volume{101 + k}; }
EndFor
Cylinder(1000) = {0, 0, 0, 0, 0, L, 20 * mm};
Cylinder(1001) = {0, 0, 0, 0, 0, L, 10.5 * mm};
BooleanDifference(1002) = { Volume{1000}; Delete; }{ Volume{1001}; Delete; };
BooleanDifference(2) = { Volume{1002}; Delete; }{ Volume{101:100+6*p}; };
)";
    return g.str();
}
// The same machine with coils of a pole pitch, 201 .. in the order of their slots, in place of the coil sides: coil k goes up
// in the one half of slot k and down in the other half of slot k + 3. Its end windings lie outside the slots' radii, those
// of the three phases over each other.
std::string lapMachine(int p) {
    std::ostringstream g;
    g << machine(p) << "Recursive Delete { Volume{101:100+6*p}; }\n" << R"(
Macro Piece
  v = newv;
  Cylinder(v) = {0, 0, z, 0, 0, h, r1, span * Pi / 180 / p};
  Cylinder(v + 1) = {0, 0, z, 0, 0, h, r0, span * Pi / 180 / p};
  BooleanDifference(v + 2) = { Volume{v}; Delete; }{ Volume{v + 1}; Delete; };
  Rotate {{0, 0, 1}, {0, 0, 0}, from * Pi / 180 / p} { Volume{v + 2}; }
  pieces() += v + 2;
Return
For k In {0:6*p-1}
  pieces() = {};
  level = (1 + 2.4 * (k % 3)) * mm;
  up = 30 + 60 * k + 2;
  down = 30 + 60 * (k + 3) - 9;
  span = 7;
  For side In {0:1}
    from = side ? down : up;
    r0 = 10.5 * mm; r1 = 14 * mm; z = -level - 1.8 * mm; h = L - 2 * z;
    Call Piece;
    r1 = 16.5 * mm; h = 1.8 * mm;
    Call Piece;
    z = L + level;
    Call Piece;
  EndFor
  from = up; span = down + 7 - up; r0 = 14.5 * mm;
  Call Piece;
  z = -level - 1.8 * mm;
  Call Piece;
  BooleanUnion(201 + k) = { Volume{pieces(0)}; Delete; }{ Volume{pieces({1:#pieces()-1})}; Delete; };
EndFor
)";
    return g.str();
}
std::vector<int> range(int from, int count, int step = 1) {
    std::vector<int> v;
    for (int k = 0; k < count; ++k) v.push_back(from + k * step);
    return v;
}

// the mesh of one sector: volumes, sides, sliding surface
void meshes(const fs::path& gmsh, const fs::path& root) {
    struct Case {
        std::string name;
        int p, count;
        bool anti;
        double start; // [deg]
        int sectors;
        bool plane; // a disc above the machine as the rotor, the sliding surface a plane, which meets the axis
    };
    for (const Case& c : std::vector<Case>{{"half of 2 poles, sides through the teeth and magnets", 1, 2, true, 0, 120, false},
                                           {"half of 2 poles, sides through the coils", 1, 2, true, 90, 120, false},
                                           {"a quarter of 4 poles", 2, 4, true, 15, 120, false},
                                           {"a third of 6 poles", 3, 3, false, 10, 144, false},
                                           {"a sixth of 6 poles", 3, 6, true, -10, 144, false},
                                           {"a plane surface, a quarter", 2, 4, true, 0, 120, true}}) {
        std::cout << c.name << '\n';
        const fs::path dir = root / ("mesh" + std::to_string(c.count) + "_" + std::to_string(int(c.start) + 100) + (c.plane ? "p" : ""));
        fs::remove_all(dir);
        const GmshGeometry geometry{{}, machine(c.p) + (c.plane ? "Cylinder(3) = {0, 0, 10 * mm, 0, 0, 2 * mm, 15 * mm};\n" : "")};
        const double start = c.start * pi / 180;
        const SectorGeometry cut = cutSector(gmsh, geometry, c.count, start, dir);
        double all = 0, inside = 0;
        for (const GmshSolid& s : cut.whole) all += s.volume;
        for (const GmshSolid& s : cut.solids) inside += s.volume;
        below(std::abs(inside * c.count / all - 1), 1e-9, "the pieces' volume");
        GmshMachineSpec spec;
        spec.parts = {{"rotor", {1}}, {"stator", {2}}, {"magnet", range(11, 2 * c.p)}, {"coil", range(101, 6 * c.p)}};
        if (c.plane) spec.parts.push_back({"disc", {3}});
        if (c.plane) spec.slidingZ = .008;
        else spec.slidingRadius = .01025;
        spec.sectors = c.sectors;
        spec.ringSize = .001;
        spec.sector = c.count;
        spec.sectorStart = start;
        spec.optimizeNetgen = false;
        spec = sectorSpec(spec, cut);
        meshMachine(gmsh, spec, cut.solids, dir, dir / "machine.msh");
        TetMesh mesh = readGmsh(dir / "machine.msh");
        mesh.setSector(c.count, c.anti, start);
        const double expected = expectedTetrahedra(spec, cut.solids) / double(mesh.tetrahedra());
        check(expected > .5 && expected < 3, "expected tetrahedra against the mesh's " + std::to_string(mesh.tetrahedra()), expected);
        double volume = 0;
        for (size_t t = 0; t < mesh.tetrahedra(); ++t) volume += mesh.volume(t);
        const double R = .03, height = (c.plane ? .012 : .006) + 2 * .01; // the air: half the radius round the solids
        below(std::abs(volume * c.count / (pi * R * R * height) - 1), .02, "the air's volume");
        const MachineMesh mm = machineMesh(mesh, mesh.surfaceGroup("sliding"), {mesh.volumeGroup(c.plane ? "disc" : "rotor")});
        check(mm.sliding.sectors == c.sectors && mm.sliding.window == c.sectors / c.count, "the sliding surface", mm.sliding.sectors);
        if (!c.plane) check((mm.sliding.cylinderRadius() > 0), "a cylinder", mm.sliding.cylinderRadius());
        double least = 1;
        for (int k : {1, c.sectors / c.count + 3}) {
            const TetMesh turned = rotatedMesh(mm, k);
            for (size_t t = 0; t < turned.tetrahedra(); ++t) least = std::min(least, turned.volume(t));
        }
        check(least > 0, "turned", least);
    }
}

// ---- runs from a YAML ----

// the materials of machine(p) by their solids; coil sides of phase belts A+ C- B+ A- C+ B-
const char* kBelt[6] = {"A_pos", "C_neg", "B_pos", "A_neg", "C_pos", "B_neg"};
std::string partsOf(int p, int firstCoil = 101) {
    std::ostringstream y;
    const auto part = [&](const std::string& name, int from, int step) {
        y << ", " << name << ": [";
        for (int i = 0; i < p; ++i) y << (i ? ", " : "") << from + i * step;
        y << ']';
    };
    y << "rotor: 1, stator: 2";
    part("north", 11, 2);
    part("south", 12, 2);
    for (int k = 0; k < 6; ++k) part(kBelt[k], firstCoil + k, 6);
    return y.str();
}
// the material at a point of the machine: `name` is that of its copy in the sector
std::string partAt(const std::string& name, const Vec& x, int p) {
    if (name == "rotor" || name == "stator" || name == "air") return name;
    const double angle = std::atan2(x[1], x[0]) * 180 / pi * p; // electrical
    if (name == "north" || name == "south") return int(std::lround(angle / 180) + 4 * p) % 2 ? "south" : "north";
    return kBelt[(int(std::lround((angle - 30) / 60)) + 6 * p) % 6];
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
}
using Rows = std::vector<std::map<std::string, std::string>>;
Rows table(const fs::path& path) {
    std::ifstream f(path);
    std::string line, cell;
    std::getline(f, line);
    std::vector<std::string> names;
    for (std::stringstream s(line); std::getline(s, cell, ',');) names.push_back(cell);
    Rows rows;
    while (std::getline(f, line)) {
        std::map<std::string, std::string> row;
        size_t k = 0;
        for (std::stringstream s(line); std::getline(s, cell, ',') && k < names.size();) row[names[k++]] = cell;
        rows.push_back(row);
    }
    return rows;
}
struct Outcome {
    int code = 1;
    Json report;
    fs::path folder;
    std::string log;
    Rows steps, forces, flux, windings, losses;
    bool warned(const std::string& text) const { return report["warnings"].dump().find(text) != std::string::npos; }
};
Outcome runCase(const fs::path& dir, const std::string& name, const std::string& yaml, bool meshOnly = false, bool mayFail = false) {
    Outcome out;
    out.folder = dir / ("out-" + name);
    fs::remove_all(out.folder);
    write(dir / (name + ".yaml"), yaml);
    std::ostringstream log;
    out.code = runMachineCase(dir / (name + ".yaml"), out.folder, {}, meshOnly, log);
    out.log = log.str();
    if (fs::exists(out.folder / "fem_report.json")) out.report = readJson(out.folder / "fem_report.json");
    if (out.code != 0 && !mayFail) throw std::runtime_error(name + ": " + out.log);
    const auto read = [&](const char* file) { return fs::exists(out.folder / file) ? table(out.folder / file) : Rows(); };
    out.steps = read(fs::exists(out.folder / "Torque") ? "Torque/torque.csv" : "Steps/steps.csv");
    out.forces = read("Forces/forces.csv");
    out.flux = read("FluxLinkage/flux_linkage.csv");
    out.windings = read("FluxLinkage/winding_linkage.csv");
    out.losses = read("IronLoss/iron_loss.csv");
    return out;
}
// the largest difference of a column's values, over the largest of them
double apart(const Rows& a, const Rows& b, const std::string& column) {
    if (a.size() != b.size() || a.empty()) return INFINITY;
    double d = 0, most = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = std::stod(a[i].at(column)), y = std::stod(b[i].at(column));
        d = std::max(d, std::abs(x - y));
        most = std::max(most, std::abs(y));
    }
    return most > 0 ? d / most : d;
}

// a machine's YAML after its mesh_3d; te the electrical angle of the currents
std::string machineRest(int p, int steps, double initial, double angle, bool nonlinear, const std::string& extra = "") {
    std::ostringstream y;
    const std::string te = std::to_string(p) + "*$rotor_angle + 0.6";
    y << "variables: {J: 6.0e6}\nmaterials:\n  air: {mu_r: 1}\n"
      << "  rotor: {mu_r: 800, iron_loss: {c1: 180, c2: 1.5, k: 1.6}}\n"
      << "  stator: {" << (nonlinear ? "B-H: [[0, 500, 2000, 10000, 100000], [0, 1.0, 1.5, 1.8, 2.2]]" : "mu_r: 1000")
      << ", calc_force: true, iron_loss: {c1: 180, c2: 1.5, k: 1.6}}\n"
      << "  north: {mu_r: 1.05, magnetization: {Br: 1.1, pattern: radial, direction: outward}, calc_force: true, iron_loss: {c1: 90, c2: 3, k: 2}}\n"
      << "  south: {mu_r: 1.05, magnetization: {Br: 1.1, pattern: radial, direction: inward}, calc_force: true, iron_loss: {c1: 90, c2: 3, k: 2}}\n";
    const char* shift[3] = {"", " - 2*pi/3", " + 2*pi/3"};
    for (const char* belt : kBelt)
        y << "  " << belt << ": {jz: \"" << (std::string(belt).find("neg") != std::string::npos ? "-" : "") << "$J*cos(" << te << shift[belt[0] - 'A'] << ")\", calc_force: true}\n";
    y << "flux_linkage:\n";
    for (const char* phase : {"A", "B", "C"}) y << "  - {name: Phi_" << phase << ", material_a: " << phase << "_pos, material_b: " << phase << "_neg}\n";
    y << "transient: {enabled: true, total_steps: " << steps << ", slides: [{initial_angle_deg: " << initial << ", angle_deg: " << angle << "}]}\n"
      << "solver_3d: {linear: {tolerance: 1.0e-9}, newton: {tolerance: 1.0e-8}}\n" << extra;
    return y.str();
}
std::string sectorKey(int count, bool anti, double start) {
    std::ostringstream y;
    y << "  sector: {count: " << count << ", anti_periodic: " << (anti ? "true" : "false") << ", start_deg: " << start << "}\n";
    return y.str();
}

template <class T> std::vector<T> vtuArrayOf(const std::string& data, const std::string& name) {
    const std::string start = "<AppendedData encoding=\"raw\">\n_";
    const size_t raw = data.find(start), tag = data.find("Name=\"" + name + "\""), at = data.find("offset=\"", tag);
    require(raw != std::string::npos && tag < raw && at < raw, "No " + name + " in the field file");
    const size_t begin = raw + start.size() + std::stoull(data.substr(at + 8, 24));
    uint64_t bytes = 0;
    std::memcpy(&bytes, data.data() + begin, 8);
    std::vector<T> out(size_t(bytes) / sizeof(T));
    std::memcpy(out.data(), data.data() + begin + 8, size_t(bytes));
    return out;
}
struct FieldFile {
    std::vector<Vec> centroid, B;
    std::vector<double> material;
    explicit FieldFile(const fs::path& path) {
        std::ifstream f(path, std::ios::binary);
        const std::string data((std::istreambuf_iterator<char>(f)), {});
        const auto x = vtuArrayOf<double>(data, "Points"), b = vtuArrayOf<double>(data, "B");
        const auto nodes = vtuArrayOf<int64_t>(data, "connectivity");
        material = vtuArrayOf<double>(data, "material");
        for (size_t t = 0; 4 * t < nodes.size(); ++t) {
            Vec c{0, 0, 0};
            for (size_t k = 0; k < 4; ++k)
                for (size_t i = 0; i < 3; ++i) c[i] += x[3 * size_t(nodes[4 * t + k]) + i] / 4;
            centroid.push_back(c);
            B.push_back({b[3 * t], b[3 * t + 1], b[3 * t + 2]});
        }
    }
};
// A sector's field file against the whole machine's: its tetrahedra are there, with the same flux density and material.
void sameField(const Outcome& sector, const Outcome& whole, const std::string& name, double limit) {
    const FieldFile s(sector.folder / "Fields" / name), w(whole.folder / "Fields" / name);
    const double cell = 1e-6;
    std::map<std::array<long, 3>, std::vector<size_t>> at;
    const auto index = [&](const Vec& x) { return std::array<long, 3>{std::lround(x[0] / cell), std::lround(x[1] / cell), std::lround(x[2] / cell)}; };
    for (size_t t = 0; t < w.centroid.size(); ++t) at[index(w.centroid[t])].push_back(t);
    size_t missing = 0;
    size_t other = 0;
    double worst = 0, most = 0;
    for (size_t t = 0; t < s.centroid.size(); ++t) {
        const auto c = index(s.centroid[t]);
        double nearest = 1e-9;
        int found = -1;
        for (long i = -1; i <= 1; ++i)
            for (long j = -1; j <= 1; ++j)
                for (long k = -1; k <= 1; ++k) {
                    const auto it = at.find({c[0] + i, c[1] + j, c[2] + k});
                    if (it == at.end()) continue;
                    for (size_t u : it->second)
                        if (const double d = std::hypot(w.centroid[u][0] - s.centroid[t][0], w.centroid[u][1] - s.centroid[t][1], w.centroid[u][2] - s.centroid[t][2]); d < nearest) {
                            nearest = d;
                            found = int(u);
                        }
                }
        if (found < 0) {
            ++missing;
            continue;
        }
        other += s.material[t] != w.material[size_t(found)] ? 1 : 0;
        const Vec& a = s.B[t];
        const Vec& b = w.B[size_t(found)];
        worst = std::max(worst, std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]));
        most = std::max(most, std::hypot(b[0], b[1], b[2]));
    }
    check(missing == 0 && worst < limit * most, name + ": the field of the whole machine there (" + std::to_string(missing) + " tetrahedra elsewhere)", worst / most, limit);
    check(other == 0, name + ": the materials of the whole machine there", double(other));
}

// The whole machine as copies of the mesh a sector's run made, every volume with its material there.
void writeWhole(const fs::path& from, const fs::path& to, int count, bool anti, double start, const std::function<std::string(const std::string&, const Vec&)>& partOf) {
    TetMesh s = readGmsh(from);
    s.setSector(count, anti, start * pi / 180);
    WholeOfSector w = replicate(s);
    TetMesh& m = w.mesh;
    m.surfaceNames = s.surfaceNames;
    m.surfaceGroups = s.surfaceGroups;
    std::map<std::string, int> tag;
    std::map<std::pair<int, std::string>, int> entity;
    const size_t T = s.tetrahedra();
    for (size_t t = 0; t < m.tets.size(); ++t) {
        Vec x{0, 0, 0};
        for (int n : m.tets[t])
            for (size_t i = 0; i < 3; ++i) x[i] += m.nodes[size_t(n)][i] / 4;
        const std::string name = partOf(s.volumeNames.at(s.groupsOfTet(t % T).front()), x);
        const int group = tag.emplace(name, int(tag.size()) + 1).first->second;
        const int e = entity.emplace(std::make_pair(m.tetEntity[t], name), int(entity.size()) + 1).first->second;
        m.tetEntity[t] = e;
        m.volumeGroups[e] = {group};
        m.volumeNames[group] = name;
    }
    m.finish();
    writeGmsh(to, m);
}

// a sector's results against the whole machine's on the copies of its mesh
void sameResults(const Outcome& s, const Outcome& w, double limit, double bodyLimit) {
    for (const char* column : {"torque_Nm", "coenergy_J", "energy_J"})
        if (s.steps.at(0).count(column)) below(apart(s.steps, w.steps, column), limit, column);
    if (s.steps.at(0).count("gap_rotor_side_Nm"))
        for (const char* column : {"gap_rotor_side_Nm", "gap_stator_side_Nm"}) below(apart(s.steps, w.steps, column), limit, column);
    double flux = 0, linkage = 0, density = 0;
    if (!s.flux.empty())
        for (const auto& [column, value] : s.flux.at(0))
            if (column != "step") flux = std::max(flux, apart(s.flux, w.flux, column));
    for (const auto& [column, value] : s.windings.at(0)) {
        if (column.rfind("psi_", 0) == 0) linkage = std::max(linkage, apart(s.windings, w.windings, column));
        if (column.rfind("J_", 0) == 0) density = std::max(density, apart(s.windings, w.windings, column));
    }
    check(s.windings.at(0).size() == w.windings.at(0).size(), "winding_linkage.csv: the whole machine's windings", double(s.windings[0].size()));
    below(flux, limit, "the flux linkages");
    below(linkage, limit, "every winding's linkage");
    below(density, 1e-12, "every winding's current density");
    // the forces: a row of the sector is the sum of the whole machine's rows of the materials it names
    std::map<std::string, std::string> of; // material -> the sector's row
    for (const auto& r : s.forces) {
        std::stringstream names(r.at("body"));
        for (std::string name; std::getline(names, name, '+');) of[name] = r.at("body");
    }
    const auto sums = [&](const Rows& rows, bool whole) {
        std::map<std::pair<std::string, std::string>, std::array<double, 4>> sum;
        for (const auto& r : rows) {
            const std::string& body = r.at("body");
            if (whole && !of.count(body)) throw std::runtime_error("no row for " + body);
            auto& v = sum[{r.at("step"), whole ? of.at(body) : body}];
            const char* columns[4] = {"force_x_N", "force_y_N", "force_z_N", "torque_z_Nm"};
            for (size_t i = 0; i < 4; ++i) v[i] += std::stod(r.at(columns[i]));
        }
        return sum;
    };
    const auto a = sums(s.forces, false), b = sums(w.forces, true);
    double most[4] = {0, 0, 0, 0}, worst[4] = {0, 0, 0, 0}, across = 0;
    for (const auto& [key, v] : b) {
        const auto it = a.find(key);
        for (size_t i = 0; i < 4; ++i) {
            most[i] = std::max(most[i], std::abs(v[i]));
            worst[i] = std::max(worst[i], it == a.end() ? INFINITY : std::abs(v[i] - it->second[i]));
        }
        if (it != a.end()) across = std::max({across, std::abs(it->second[0]), std::abs(it->second[1])});
    }
    const double arm = .0105, forceScale = std::max(most[2], most[3] / arm), torqueScale = arm * forceScale; // the air gap's radius
    check(a.size() == b.size() && a.size() > 0, "forces.csv: the same rows", double(a.size()));
    check(across == 0, "forces.csv: no force across the axis", across);
    below(std::max({worst[0], worst[1], worst[2]}) / forceScale, bodyLimit, "the bodies' forces (of the largest at the air gap)");
    below(worst[3] / torqueScale, bodyLimit, "the bodies' torques");
    if (!s.losses.empty() || !w.losses.empty())
        for (const char* column : {"hysteresis_W", "eddy_W", "total_W", "volume_m3"}) below(apart(s.losses, w.losses, column), limit, std::string("iron loss, ") + column);
}

struct RunCase {
    std::string part, name;
    int p, count;
    bool anti;
    double start; // [deg]
    int sectors;
    double initial, angle; // [deg]
    bool nonlinear;
};
const std::string kLoss = "iron_loss: {period: 0.01, steps: 4}\n";

// part empty: all of them
void runs(const fs::path& root, const std::string& part) {
    for (const RunCase& c : std::vector<RunCase>{{"run_quarter", "a quarter of 4 poles, half a magnet of either sign", 2, 4, true, 0, 120, 6, 51, true},
                                                 {"run_pole", "a pole of 4: one magnet, its opposite and half the windings in the other sectors only", 2, 4, true, 45, 120, 3, 99, false},
                                                 {"run_third", "a third of 6 poles", 3, 3, false, 10, 144, 5, -77.5, false}}) {
        if (!part.empty() && part != c.part) continue;
        std::cout << c.name << '\n';
        const fs::path dir = root / c.part;
        fs::create_directories(dir);
        write(dir / "machine.geo", machine(c.p));
        const std::string rest = machineRest(c.p, 4, c.initial, c.angle, c.nonlinear, kLoss);
        const std::string rotor = "  rotor: [rotor, north, south]\n";
        const Outcome s = runCase(dir, "sector", "dimension: 3\nmesh_3d:\n  cad: machine.geo\n  parts: {" + partsOf(c.p) + "}\n" + rotor + sectorKey(c.count, c.anti, c.start) +
                                                     "  sliding_surface: {radius: 0.01025, sectors: " + std::to_string(c.sectors) + ", ring_size: 0.001}\n  sizes: {netgen: false}\n" + rest);
        for (const auto& w : s.report["warnings"]) std::cout << "    warning: " << w.get<std::string>().substr(0, 200) << '\n';
        check(!s.warned("mesh_3d.sector"), "no warning about the sector");
        check(!s.warned("iron loss: the model has no part"), "no lossy material is missing");
        writeWhole(s.folder / "Mesh" / "machine.msh", dir / "whole.msh", c.count, c.anti, c.start, [&](const std::string& name, const Vec& x) { return partAt(name, x, c.p); });
        const Outcome w = runCase(dir, "whole", "dimension: 3\nmesh_3d:\n  msh: whole.msh\n" + rotor + rest);
        std::cout << "    torque " << s.steps[1].at("torque_Nm") << " and " << w.steps[1].at("torque_Nm") << " N*m, CG " << s.steps[1].at("cg_iterations") << " and "
                  << w.steps[1].at("cg_iterations") << '\n';
        check(s.report["mesh"]["sector"]["count"] == c.count && s.report["mesh"]["sector"]["copies"] == "from the CAD file", "fem_report: the sector");
        sameResults(s, w, 1e-5, 2e-4);
        for (int step : {0, 1, 3}) sameField(s, w, "step_000" + std::to_string(step) + ".vtu", 1e-4);
    }
}

// the values of two runs on meshes of their own
void ends(const fs::path& root) {
    std::cout << "a quarter of 4 poles with a distributed winding, its end windings through the sides\n";
    const fs::path dir = root / "ends";
    fs::create_directories(dir);
    write(dir / "machine.geo", lapMachine(2));
    const std::string rest = machineRest(2, 2, 6, 99, false), rotor = "  rotor: [rotor, north, south]\n", coils = "  coils: {stranded: false}\n";
    const Outcome s = runCase(dir, "sector", "dimension: 3\nmesh_3d:\n  cad: machine.geo\n  parts: {" + partsOf(2, 201) + "}\n" + rotor + coils + sectorKey(4, true, 0) +
                                                 "  sliding_surface: {radius: 0.01025, sectors: 120, ring_size: 0.001}\n  sizes: {netgen: false}\n" + rest);
    for (const auto& w : s.report["warnings"]) std::cout << "    warning: " << w.get<std::string>().substr(0, 200) << '\n';
    check(!s.warned("mesh_3d.sector"), "no warning about the sector");
    // the sector's own coils are at home in it, the other belts' pieces are of theirs
    for (const char* belt : kBelt) {
        const bool own = std::string(belt) == "A_pos" || std::string(belt) == "B_pos" || std::string(belt) == "C_neg";
        const Json& list = s.report["coils"][belt]["conductors"];
        check(list.size() == (own ? 1u : 0u) && (!own || (list[0]["kind"] == "loop" && list[0]["through_sides"] == true)), std::string(belt) + ": its coil in the sector",
              double(list.size()));
    }
    writeWhole(s.folder / "Mesh" / "machine.msh", dir / "whole.msh", 4, true, 0, [&](const std::string& name, const Vec& x) {
        const int quarter = int(std::floor(std::atan2(x[1], x[0]) / (pi / 2))) + 4;
        if (quarter % 2 == 0 || name == "rotor" || name == "stator" || name == "air") return name;
        if (name == "north" || name == "south") return std::string(name == "north" ? "south" : "north");
        return name.substr(0, 2) + (name.substr(2) == "pos" ? "neg" : "pos");
    });
    const Outcome w = runCase(dir, "whole", "dimension: 3\nmesh_3d:\n  msh: whole.msh\n" + rotor + coils + rest);
    std::cout << "    " << s.report["mesh"]["tetrahedra"] << " tetrahedra; torque " << s.steps[1].at("torque_Nm") << " and " << w.steps[1].at("torque_Nm") << " N*m, CG "
              << s.steps[1].at("cg_iterations") << " and " << w.steps[1].at("cg_iterations") << '\n';
    for (const char* belt : kBelt) below(std::abs(s.report["coils"][belt]["section_m2"].get<double>() / w.report["coils"][belt]["section_m2"].get<double>() - 1), 1e-9, std::string(belt) + ": its section");
    // A+ and A- share the slots: one body in the sector, two in the whole machine, so the air between the bodies is divided otherwise
    sameResults(s, w, 1e-5, .01);
    for (int step : {0, 1}) sameField(s, w, "step_000" + std::to_string(step) + ".vtu", 1e-4);
}

void near(const Outcome& s, const Outcome& w, const std::string& column, double limit, const std::string& what) {
    below(apart(s.steps, w.steps, column), limit, what + ": " + column);
}
void wholes(const fs::path& gmsh, const fs::path& root) {
    const fs::path dir = root / "whole";
    fs::create_directories(dir);
    write(dir / "machine.geo", machine(2));
    const auto head = [](const std::string& cad, const std::string& parts, const std::string& sector) {
        return "dimension: 3\nmesh_3d:\n  cad: " + cad + "\n  parts: {" + parts + "}\n  rotor: [rotor, north, south]\n" + sector +
               "  sliding_surface: {radius: 0.01025, sectors: 160, ring_size: 0.001}\n  sizes: {netgen: false}\n";
    };
    const std::string rest = machineRest(2, 2, 9, 45, false, "export: {fields: [B]}\n");
    const Outcome s = runCase(dir, "sector", head("machine.geo", partsOf(2), sectorKey(4, true, 0)) + rest);
    const Outcome w = runCase(dir, "whole", head("machine.geo", partsOf(2), "") + rest);
    const auto count = [](const Outcome& o) { return o.report["mesh"]["tetrahedra"].get<double>(); };
    std::cout << "    " << count(s) << " and " << count(w) << " tetrahedra; torque " << s.steps[0].at("torque_Nm") << " and " << w.steps[0].at("torque_Nm") << " N*m\n";
    check(count(w) > 3 * count(s) && count(w) < 5 * count(s), "the whole machine's tetrahedra are the sector's times 4", count(w) / count(s));
    near(s, w, "torque_Nm", .05, "a quarter against the whole machine");
    near(s, w, "coenergy_J", .005, "a quarter against the whole machine");
    for (const char* phi : {"Phi_A", "Phi_B", "Phi_C"}) below(apart(s.flux, w.flux, phi), .01, std::string("a quarter against the whole machine: ") + phi);

    // a CAD file with the sector alone: the same solids, their numbers by their places
    fs::copy_file(s.folder / "Mesh" / "sector.brep", dir / "alone.brep", fs::copy_options::overwrite_existing);
    std::map<std::string, std::string> numbers;
    for (const GmshSolid& solid : probeGmsh(gmsh, {dir / "alone.brep", ""}, dir, true)) {
        const double r = std::hypot(solid.centroid[0], solid.centroid[1]), size = solid.hi[0] - solid.lo[0];
        const std::string kind = size > .018 ? "stator" : solid.volume > 1e-7 && r < .006 ? "rotor" : r < .0102 ? "north" : "A_pos";
        std::string& list = numbers[partAt(kind, solid.centroid, 2)];
        list += (list.empty() ? "" : ", ") + std::to_string(solid.tag);
    }
    std::string parts;
    for (const auto& [name, list] : numbers) parts += (parts.empty() ? "" : ", ") + name + ": [" + list + "]";
    // the windings: A+ C- B+ in this sector, so the opposite ones are nowhere
    std::string own = rest;
    for (const char* belt : {"A_neg", "B_neg", "C_pos"}) {
        const size_t at = own.find(std::string("  ") + belt + ": {jz");
        own.erase(at, own.find('\n', at) + 1 - at);
    }
    own.erase(own.find("flux_linkage:"), own.find("transient:") - own.find("flux_linkage:"));
    own.insert(own.find("transient:"), "flux_linkage: [{name: A, material_a: A_pos}, {name: B, material_a: B_pos}, {name: C, material_a: C_neg}]\n");
    const Outcome a = runCase(dir, "alone", head("alone.brep", parts, sectorKey(4, true, 0)) + own);
    check(a.report["mesh"]["sector"]["copies"] == "taken to be alike" && !a.warned("mesh_3d.sector"), "the sector alone: its copies are taken to be alike");
    near(a, s, "torque_Nm", .02, "the sector alone");
    near(a, s, "coenergy_J", .002, "the sector alone");
    // a winding's linkage is all four sectors', the materials' in the whole file those of two each
    double off = 0, most = 0;
    for (size_t i = 0; i < a.windings.size(); ++i)
        for (const char* belt : {"A_pos", "B_pos", "C_neg"}) {
            const std::string column = std::string("psi_") + belt + "_Wb_m2";
            off = std::max(off, std::abs(std::stod(a.windings[i].at(column)) - 2 * std::stod(s.windings[i].at(column))));
            most = std::max(most, std::abs(2 * std::stod(s.windings[i].at(column))));
        }
    below(off / most, .005, "the sector alone: the linkages of its windings, those of the reversed sectors with them");
    // its mesh
    fs::copy_file(a.folder / "Mesh" / "machine.msh", dir / "alone.msh", fs::copy_options::overwrite_existing);
    const Outcome m = runCase(dir, "mesh", "dimension: 3\nmesh_3d:\n  msh: alone.msh\n  rotor: [rotor, north, south]\n" + sectorKey(4, true, 0) + own);
    near(m, a, "torque_Nm", 1e-9, "a mesh of the sector");
    below(apart(m.flux, a.flux, "A"), 1e-9, "a mesh of the sector: a flux linkage");
}

// A pot of iron with a ring coil and a plunger over it: a plate, a core and six posts about the axis.
void still(const fs::path& root) {
    const fs::path dir = root / "still";
    fs::create_directories(dir);
    write(dir / "pot.geo", R"(mm = 1e-3;
Cylinder(1) = {0, 0, -8 * mm, 0, 0, 16 * mm, 5 * mm};
Cylinder(1000) = {0, 0, -6 * mm, 0, 0, 12 * mm, 12 * mm};
Cylinder(1001) = {0, 0, -6 * mm, 0, 0, 12 * mm, 7 * mm};
BooleanDifference(2) = { Volume{1000}; Delete; }{ Volume{1001}; Delete; };
Cylinder(3) = {0, 0, -12 * mm, 0, 0, 4 * mm, 20 * mm};
Cylinder(4) = {0, 0, 10 * mm, 0, 0, 4 * mm, 20 * mm};
For k In {0:5}
  Cylinder(11 + k) = {16 * mm * Cos(k * Pi / 3), 16 * mm * Sin(k * Pi / 3), -8 * mm, 0, 0, 16 * mm, 3 * mm};
EndFor
)");
    const auto yaml = [](const std::string& mesh, const std::string& transient, int steps = 2) {
        return "dimension: 3\nmesh_3d:\n" + mesh + "materials:\n  air: {mu_r: 1}\n  pot: {B-H: [[0, 500, 2000, 10000, 100000], [0, 1.0, 1.5, 1.8, 2.2]], calc_force: true, iron_loss: {c1: 180, c2: 1.5, k: 1.6}}\n"
               "  plunger: {mu_r: 1000, calc_force: true}\n  coil: {jz: '(3 + $step)*3e6', calc_force: true}\nflux_linkage: [{name: coil, material_a: coil}]\ntransient: {enabled: true, total_steps: " +
               std::to_string(steps) + transient + "}\nsolver_3d: {linear: {tolerance: 1.0e-9}, newton: {tolerance: 1.0e-8}}\nexport: {fields: [B, J]}\n" +
               (steps > 2 ? "iron_loss: {period: 0.01}\n" : "");
    };
    const std::string cad = "  cad: pot.geo\n  parts: {pot: [1, 3, 11-16], plunger: 4, coil: 2}\n  sizes: {max: 0.008, netgen: false, refine: [{box: [-0.021, -0.021, 0.008, 0.021, 0.021, 0.01], size: 0.001}]}\n";
    const std::string sector = sectorKey(3, false, 0); // two of its sides go through posts
    const Outcome s = runCase(dir, "sector", yaml(cad + sector, ""));
    check(s.report["coils"]["coil"]["conductors"][0]["kind"] == "loop" && s.report["warnings"].empty(), "the coil closes round the axis");
    const Json ring = s.report["coils"]["coil"];
    below(std::abs(ring["section_m2"].get<double>() / (.005 * .012) - 1), .02, "the ring is one conductor, not one in every sector: its section");
    below(std::abs(ring["conductors"][0]["length_m"].get<double>() / (pi * .019) - 1), .02, "and its length round the axis");
    writeWhole(s.folder / "Mesh" / "machine.msh", dir / "whole.msh", 3, false, 0, [](const std::string& name, const Vec&) { return name; });
    const Outcome w = runCase(dir, "whole", yaml("  msh: whole.msh\n", ""));
    sameResults(s, w, 1e-5, 2e-4);
    sameField(s, w, "step_0001.vtu", 1e-4);

    const std::string slide = ", slides: [{name: plunger, kind: linear, parts: [plunger], displacement: [0, 0, '-0.0008*$step']}]";
    const Outcome m = runCase(dir, "moving", yaml(cad + sector, slide, 3)), own = runCase(dir, "moving-whole", yaml(cad, slide, 3));
    const auto pull = [](const Outcome& o, int step) {
        for (const auto& r : o.forces)
            if (r.at("step") == std::to_string(step) && r.at("body") == "plunger") return std::stod(r.at("force_z_N"));
        throw std::runtime_error("no force on the plunger");
    };
    for (int step : {0, 1}) {
        std::cout << "    pull " << pull(m, step) << " and " << pull(own, step) << " N\n";
        below(std::abs(pull(m, step) / pull(own, step) - 1), .03, "a third against the whole pot, the plunger's pull at step " + std::to_string(step));
    }
    near(m, own, "coenergy_J", .01, "a third against the whole pot");
    below(apart(m.flux, own.flux, "coil"), .01, "a third against the whole pot: the coil's linkage");
    below(apart(m.losses, own.losses, "total_W"), .02, "a third against the whole pot: the iron loss");
    const Outcome aside = runCase(dir, "aside", yaml(cad + sector, ", slides: [{name: plunger, kind: linear, parts: [plunger], displacement: ['0.001*$step', 0, 0]}]"), true, true);
    check(aside.code != 0 && aside.log.find("parts move along z only (step 1)") != std::string::npos, "a part that moves aside is refused");
}

void reader(const fs::path& gmsh, const fs::path& root) {
    const fs::path dir = root / "reader";
    fs::create_directories(dir);
    write(dir / "machine.geo", machine(2));
    const auto yaml = [&](const std::string& sector, const std::string& more = "", const std::string& surface = "{radius: 0.01025, sectors: 120}") {
        return "dimension: 3\nmesh_3d:\n  cad: machine.geo\n  parts: {" + partsOf(2) + "}\n  rotor: [rotor, north, south]\n  sliding_surface: " + surface + "\n" + more +
               (sector.empty() ? "" : "  sector: " + sector + "\n") + machineRest(2, 1, 0, 7.5, false);
    };
    const auto read = [&](const std::string& text) {
        write(dir / "reader.yaml", text);
        return readMachineCase(dir / "reader.yaml");
    };
    {
        const MachineCase c = read(yaml("{count: 4, anti_periodic: true, start_deg: 15}"));
        check(c.sector.count == 4 && c.sector.anti && std::abs(c.sector.start - pi / 12) < 1e-15 && c.tet.mesher.sector == 4 && c.tet.mesher.sectorStart == c.sector.start,
              "count, anti_periodic and start_deg");
        check(read(yaml("")).sector.count == 0 && read(yaml("")).tet.mesher.sector == 0, "without the key: the whole machine");
    }
    const auto no = [&](const std::string& what, const std::string& text, const std::string& expect) { refuses(what, expect, [&] { read(text); }); };
    no("one sector", yaml("{count: 1}"), "2 or more");
    no("no count", yaml("{anti_periodic: true}"), "2 or more");
    no("an anti-periodic third", yaml("{count: 3, anti_periodic: true}"), "even count");
    no("a number for the map", yaml("4"), "a map of count");
    no("an unknown key", yaml("{count: 4, start: 15}"), "start");
    no("a sliding surface that does not divide", yaml("{count: 7}"), "a multiple of 7 with this mesh_3d.sector");
    no("another axis for the coils", yaml("{count: 4}", "  coils: {axis: [1, 0, 0]}\n"), "along z in a sector model");
    no("an air box", yaml("{count: 4}", "  air: {x0: 0}\n"), "a cylinder about the z axis");
    if (gmsh.empty()) return;

    // machines that do not repeat as stated
    const std::string coarse = "{radius: 0.01025, sectors: 48}", sizes = "  sizes: {netgen: false}\n";
    const Outcome same = runCase(dir, "periodic", yaml("{count: 4}", sizes, coarse));
    check(same.warned("the machine is not periodic as stated") && same.warned("its magnetisation is not the part's turned"), "a pole pitch as a period: the magnets");
    check(same.warned("the currents are not periodic at step 0"), "a pole pitch as a period: the currents");
    const Outcome half = runCase(dir, "half", yaml("{count: 2, anti_periodic: true}", sizes, coarse));
    check(half.warned("the machine is not anti-periodic as stated") && half.warned("the currents are not anti-periodic"), "a pole pair as half a period");
    std::string losses = yaml("{count: 4, anti_periodic: true}", sizes, coarse);
    losses.replace(losses.find("north: {mu_r: 1.05,"), 19, "north: {mu_r: 1.05, iron_loss: {c1: 1, c2: 1, k: 2},");
    losses.replace(losses.find("total_steps: 1"), 14, "total_steps: 3");
    const Outcome lossy = runCase(dir, "losses", losses + "iron_loss: {period: 0.01}\n", true);
    check(lossy.warned("other iron_loss coefficients"), "a magnet whose copy has other iron_loss coefficients");
    const Outcome right = runCase(dir, "right", yaml("{count: 2}", sizes, coarse), true);
    check(!right.warned("mesh_3d.sector"), "a pole pair as a period: no warning");
    const Outcome third = runCase(dir, "third", yaml("{count: 3, start_deg: 10}", sizes, coarse), true, true);
    check(third.code != 0 && third.log.find("do not repeat every 120 degrees") != std::string::npos, "a third of 4 poles is refused: a magnet at one side only");
    // from 0 degrees both sides go through teeth and along magnets
    const Outcome alike = runCase(dir, "alike", yaml("{count: 3}", sizes, coarse), true);
    check(alike.warned("the CAD file does not repeat every 120 degrees") && alike.warned("has no equal one 120 degrees on"), "a third of 4 poles whose sides happen to look alike: a warning");
}
} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path root = fs::path(argc > 1 ? argv[1] : "test-artifacts") / "tet-sector";
        const std::string part = argc > 2 ? argv[2] : "";
        fs::create_directories(root);
        const fs::path gmsh = testGmsh();
        if (part.empty() || part == "reader") reader(gmsh, root);
        if (gmsh.empty() && part != "reader") {
            std::cout << "no gmsh: skipped\n";
            return 0;
        }
        if (part.empty() || part == "mesh") meshes(gmsh, root);
        if (part.empty() || part.rfind("run", 0) == 0) runs(root, part);
        if (part.empty() || part == "ends") ends(root);
        if (part.empty() || part == "whole") wholes(gmsh, root);
        if (part.empty() || part == "still") still(root);
    } catch (const std::exception& e) {
        std::cout << "ERROR: " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures ? std::to_string(failures) + " FAILED\n" : std::string("all passed\n"));
    return failures ? 1 : 0;
}
