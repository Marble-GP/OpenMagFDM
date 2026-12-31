#include "tet_parts.h"
#include "case_loss.h"
#include "sysinfo.h"
#include "tet_force.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <iterator>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;
// the memory estimate [bytes]: a base and a size per edge; measured peaks (0.16 to 2.4 million edges, with and without
// coils) were 1.15 to 1.65 times below it
constexpr double kMemoryBase = 60e6, kMemoryPerEdge = 1350, kMemoryPerEdgeNonlinear = 1600, kMemoryOverestimate = 1.7;
// before meshing the elements are only known from the sizes asked for (0.8 to 2.3 times the test machine's meshes): only
// sizes whose mesh is too large even at a third of that count stop the run
constexpr double kExpectedOverestimate = 3, kEdgesPerTetrahedron = 1.2;
// a warning of badly shaped tetrahedra, from the test machine and IEEJ-D against prisms: under 1 % of them (5 % torque error
// at 1.8 % of them, 20 % at 5 to 7 %)
constexpr double kPoorShape = .1, kPoorFraction = .01;

double radius(const Vec& x) { return std::hypot(x[0], x[1]); }
double length(const Vec& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
const char* kindName(Conductor::Kind k) {
    return k == Conductor::Kind::Loop ? "loop" : k == Conductor::Kind::Ends ? "open" : "terminals";
}
} // namespace

std::ofstream csvFile(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.u8string());
    f.precision(12);
    return f;
}
Vec turnedAboutZ(const Vec& v, double c, double s) { return {c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]}; }

// checkMemory comes after the mesher, when the memory and the time are spent. The caller's limits (a server's) also stop a
// mesh-only run.
void checkBeforeMeshing(const MachineCase& c, double expected, const std::string& coarsen, bool meshOnly) {
    const double fewest = expected / kExpectedOverestimate, GB = 1073741824.0;
    const double memory = (kMemoryBase + kMemoryPerEdge * kEdgesPerTetrahedron * fewest) / GB;
    const double most = limitOfEnvironment("OMFDM_MAX_MEMORY_GB"), mostElements = limitOfEnvironment("OMFDM_MAX_ELEMENTS");
    const double physical = double(physicalMemoryBytes()) / GB;
    std::ostringstream what;
    what << std::setprecision(3) << "FEM3D_TOO_LARGE: the element sizes ask for about " << expected << " tetrahedra, ";
    if (mostElements > 0 && fewest > mostElements) what << "far above the " << std::setprecision(12) << mostElements << " elements this server allows";
    else if (most > 0 && memory > most) what << "which need more than the " << most << " GB this server allows";
    else if (!meshOnly && c.memoryLimitGB > 0 && memory > c.memoryLimitGB) what << "which need more than solver_3d.memory_limit_gb " << c.memoryLimitGB << " GB";
    else if (!meshOnly && c.memoryLimitGB < 0 && physical > 0 && memory / kMemoryOverestimate > physical)
        what << "which need more than the physical memory " << physical << " GB (solver_3d.memory_limit_gb: 0 runs it anyway)";
    else return;
    throw std::runtime_error(what.str() + ": " + coarsen);
}

void checkTetMemory(const MachineCase& c, const TetParts& p, const std::string& coarsen, bool meshOnly, Json& report, std::ostream& log) {
    const TetMesh& m = p.mesh();
    std::vector<char> used(c.materials.size(), 0);
    for (int mi : p.material)
        if (mi >= 0) used[size_t(mi)] = 1;
    bool curves = false;
    for (size_t i = 0; i < c.materials.size(); ++i) curves = curves || (used[i] && c.materials[i].bh);
    const double high = (kMemoryBase + (curves ? kMemoryPerEdgeNonlinear : kMemoryPerEdge) * double(m.edges.size())) / 1073741824.0;
    const double loss = CaseIronLoss::memoryGB(c, p.material);
    checkMemory(c, {{"unknowns", m.edges.size()}, {"nodes", m.nodes.size()}, {"tetrahedra", m.tetrahedra()}}, high + loss, high / kMemoryOverestimate + loss,
                coarsen, meshOnly, report, log);
}

void writeTetLosses(const std::vector<int>& material, const TetMesh& mesh, const fs::path& file,
                    std::vector<std::pair<std::string, const std::vector<double>*>> densities) {
    const std::vector<double> numbers(material.begin(), material.end());
    densities.push_back({"material", &numbers});
    writeTetVtu(file, mesh, {}, densities);
}

fs::path tetGmsh(const TetCaseSpec& ts) {
    const fs::path gmsh = findGmsh(ts.gmsh);
    require(!gmsh.empty(), "gmsh was not found: give mesh_3d.gmsh, set OMFDM_GMSH, or put gmsh on the PATH");
    return gmsh;
}

GmshGeometry tetGeometry(const TetCaseSpec& ts) {
    GmshGeometry g;
    std::string extension = ts.cad.extension().u8string();
    for (char& ch : extension)
        if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
    if (extension == ".geo") { // .geo commands (OpenCASCADE factory, metres) that make the solids
        std::ifstream in(ts.cad, std::ios::binary);
        require(bool(in), "Cannot read " + ts.cad.u8string());
        g.script.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    } else {
        g.step = ts.cad;
    }
    return g;
}

MagnetoOptions tetLinearOptions(const MachineCase& c) {
    // every step's solution gauged (as the prisms' steps): no arbitrary gradient part in the edge values (the A field,
    // the next step's start; a large one raises CG's rounding floor)
    MagnetoOptions linear = c.linear;
    linear.gaugeSolution = true;
    return linear;
}

NewtonOptions tetNewtonOptions(const MachineCase& c) {
    NewtonOptions newton = c.newton;
    // a cold start of a whole machine in tetrahedra takes more Newton iterations than the prisms' (IEEJ-D 37)
    if (!c.newtonIterationsGiven) newton.maxIterations = std::max(newton.maxIterations, 60);
    return newton;
}

TetParts tetParts(const MachineCase& c, MachineMesh machine, const CaseGroups& groups) {
    TetParts p;
    p.machine = std::move(machine);
    p.model.naturalSurfaces = groups.natural;
    const TetMesh& m = p.mesh();
    const size_t T = m.tetrahedra();
    p.material.assign(T, -1);
    for (size_t t = 0; t < T; ++t) {
        bool named = false;
        for (int g : m.groupsOfTet(t)) {
            const auto it = groups.material.find(g);
            named = named || it != groups.material.end();
            if (it == groups.material.end() || it->second < 0) continue;
            if (p.material[t] >= 0 && p.material[t] != it->second)
                throw std::runtime_error("mesh_3d: a volume belongs to two materials (" + c.materials[size_t(p.material[t])].name + ", " +
                                         c.materials[size_t(it->second)].name + ")");
            p.material[t] = it->second;
        }
        if (!named) ++p.unnamed;
    }
    return p;
}

Json tetMeshReport(const MachineCase& c, const TetParts& p, const std::string& advice, const std::function<void(const std::string&)>& warn) {
    const TetMesh& m = p.mesh();
    const size_t T = m.tetrahedra();
    if (p.unnamed > 0) warn("mesh_3d: " + std::to_string(p.unnamed) + " tetrahedra are in no named physical volume (taken as vacuum)");
    std::vector<double> q(T);
    for (size_t t = 0; t < T; ++t) q[t] = m.shape(t);
    std::sort(q.begin(), q.end());
    const size_t below = size_t(std::lower_bound(q.begin(), q.end(), kPoorShape) - q.begin());
    if (double(below) > kPoorFraction * double(T)) {
        std::ostringstream percent;
        percent << std::setprecision(2) << 100 * double(below) / double(T) << " %";
        warn("mesh_3d: " + percent.str() + " of the tetrahedra are badly shaped (quality below 0.1); torque errors of 5 to 20 % were "
             "measured with such meshes" + (advice.empty() ? "" : ": " + advice));
    }
    Json out;
    out["nodes"] = m.nodes.size();
    out["tetrahedra"] = T;
    out["edges"] = m.edges.size();
    out["shape_quality"] = {{"min", q.front()}, {"median", q[T / 2]}, {"below_0.1", below}};
    Json volumes = Json::object();
    std::vector<double> V(c.materials.size(), 0.0);
    std::vector<size_t> count(c.materials.size(), 0);
    for (size_t t = 0; t < T; ++t)
        if (p.material[t] >= 0) {
            V[size_t(p.material[t])] += m.volume(t);
            ++count[size_t(p.material[t])];
        }
    for (size_t i = 0; i < c.materials.size(); ++i)
        if (count[i] > 0) volumes[c.materials[i].name] = {{"tetrahedra", count[i]}, {"volume_m3", V[i]}};
    out["materials"] = volumes;
    out["details"] = "Mesh/mesh_check.json";
    return out;
}

Json findTetCoils(const MachineCase& c, TetParts& p, std::ostream& log) {
    const auto t0 = std::chrono::steady_clock::now();
    const TetMesh& m = p.mesh();
    const size_t T = m.tetrahedra();
    p.coils.assign(c.materials.size(), {});
    p.area.assign(c.materials.size(), 0.0);
    Json out = Json::object();
    for (size_t mi = 0; mi < c.materials.size(); ++mi) {
        const CaseMaterial& cm = c.materials[mi];
        if (!cm.winding) continue;
        std::vector<uint8_t> inside(T, 0);
        bool any = false;
        for (size_t t = 0; t < T; ++t) {
            inside[t] = p.material[t] == int(mi);
            any = any || inside[t];
        }
        require(any, "materials." + cm.name + ": a winding (jz or flux_linkage) with no volume in the mesh");
        Json list = Json::array();
        for (Conductor& cd : findConductors(m, inside, p.model.naturalSurfaces, c.tet.coils)) {
            const bool rotor = p.machine.rotorTet[cd.tets.front()] != 0;
            for (size_t t : cd.tets)
                if ((p.machine.rotorTet[t] != 0) != rotor) throw std::runtime_error("materials." + cm.name + ": a conductor on both sides of the sliding surface");
            p.area[mi] += cd.area;
            if (cd.kind == Conductor::Kind::Ends) {
                p.divergent = true;
            } else {
                if (p.conductor.empty()) p.conductor.assign(T, 0);
                for (size_t t : cd.tets) p.conductor[t] = 1;
            }
            list.push_back({{"kind", kindName(cd.kind)}, {"tetrahedra", cd.tets.size()}, {"section_m2", cd.area}, {"length_m", cd.length}, {"rotor", rotor}});
            log << "materials." << cm.name << ": " << kindName(cd.kind) << " conductor, " << cd.tets.size() << " tetrahedra, section " << cd.area * 1e6 << " mm^2, length "
                << cd.length * 1e3 << " mm" << (rotor ? " (rotor)" : "") << '\n';
            p.coils[mi].push_back({std::move(cd), rotor});
        }
        out[cm.name] = {{"conductors", list}, {"section_m2", p.area[mi]}};
        p.windings.push_back(int(mi));
    }
    if (p.windings.empty()) return nullptr;
    out["stranded"] = c.tet.coils.stranded;
    out["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

void setTetLaws(const MachineCase& c, TetParts& p, const std::vector<Vec>& offset) {
    const TetMesh& m = p.mesh();
    const size_t T = m.tetrahedra();
    TetModel& base = p.model;
    base.nu.assign(T, 1 / kMu0);
    p.laws.assign(c.materials.size(), std::nullopt);
    for (size_t t = 0; t < T; ++t) {
        if (p.material[t] < 0) continue;
        const size_t mi = size_t(p.material[t]);
        const CaseMaterial& cm = c.materials[mi];
        Vec at = m.centroid(t); // in the part as it was drawn
        if (!offset.empty())
            for (size_t i = 0; i < 3; ++i) at[i] -= offset[mi][i];
        base.nu[t] = 1 / (kMu0 * cm.mur);
        if (cm.bh) {
            if (base.curve.empty()) base.curve.assign(T, nullptr);
            base.curve[t] = cm.bh.get();
        }
        if (cm.magnetization) {
            if (p.magnetization.empty()) p.magnetization.assign(T, Vec{0, 0, 0});
            p.magnetization[t] = cm.magnetization(at);
        }
        if (cm.stackingFactor < 1) {
            if (!p.laws[mi]) {
                MachineMaterial mat;
                mat.mur = cm.mur;
                mat.bh = cm.bh;
                mat.stackingFactor = cm.stackingFactor;
                mat.laminateInPlane = cm.laminateInPlane;
                p.laws[mi] = laminatedLaw(mat);
            }
            if (base.laminationNormal.empty()) {
                base.laminationNormal.assign(T, Vec{0, 0, 0});
                base.nuNormal.assign(T, 0.0);
                base.curveNormal.assign(T, nullptr);
            }
            if (cm.sheets == CaseMaterial::Sheets::Radial) {
                const double r = radius(at);
                base.laminationNormal[t] = r > 0 ? Vec{at[0] / r, at[1] / r, 0} : Vec{1, 0, 0};
                p.sheetsTurn = p.sheetsTurn || p.machine.rotorTet[t];
            } else {
                base.laminationNormal[t] = cm.sheetNormal;
                p.sheetsTurn = p.sheetsTurn || (p.machine.rotorTet[t] && std::hypot(cm.sheetNormal[0], cm.sheetNormal[1]) > 0);
            }
            if (cm.bh) {
                base.curve[t] = p.laws[mi]->inPlane.get();
                base.curveNormal[t] = p.laws[mi]->normal.get();
            } else {
                base.nu[t] = p.laws[mi]->nuInPlane;
                base.nuNormal[t] = p.laws[mi]->nuNormal;
            }
        }
    }
    // as solveTet decides: a curve on some tetrahedron (a laminated linear material leaves curveNormal all null)
    const auto some = [](const std::vector<const BHCurve*>& v) { return std::any_of(v.begin(), v.end(), [](const BHCurve* b) { return b != nullptr; }); };
    p.nonlinear = some(base.curve) || some(base.curveNormal);
}

void setTetBodies(const MachineCase& c, TetParts& p, ForceTable& table, const std::function<void(const std::string&)>& warn) {
    if (std::none_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& cm) { return cm.calcForce && !cm.air(); })) return;
    const size_t T = p.mesh().tetrahedra();
    const bool named = !table.names.empty();
    std::vector<std::array<uint8_t, 2>> has(c.materials.size(), {0, 0});
    std::vector<std::array<int, 2>> bodyOf(c.materials.size(), {-1, -1});
    for (size_t t = 0; t < T; ++t)
        if (p.material[t] >= 0) has[size_t(p.material[t])][p.machine.rotorTet[t]] = 1;
    int bodies = 0;
    for (size_t mi = 0; mi < c.materials.size(); ++mi) {
        const CaseMaterial& cm = c.materials[mi];
        if (cm.air()) continue;
        if (!named && cm.calcForce && !has[mi][0] && !has[mi][1])
            warn("materials." + cm.name + ".calc_force: the material has no volume in the mesh (no force reported)");
        for (int side : {1, 0})
            if (has[mi][size_t(side)]) {
                bodyOf[mi][size_t(side)] = bodies++;
                if (!named) table.add(cm, side == 1, has[mi][0] && has[mi][1]);
            }
    }
    require(size_t(bodies) == table.names.size(), "mesh_3d: the parts of two steps are not the same");
    if (!table.any()) return;
    p.body.assign(T, -1);
    p.kind.assign(T, kNonMagnetic);
    for (size_t t = 0; t < T; ++t) {
        if (p.material[t] < 0) continue;
        const CaseMaterial& cm = c.materials[size_t(p.material[t])];
        p.body[t] = bodyOf[size_t(p.material[t])][p.machine.rotorTet[t]];
        // a conductor's own weak susceptibility (copper: mu_r 0.999991) makes no iron of a coil
        const bool conductor = cm.winding && !cm.bh && !cm.magnetization && std::abs(cm.mur - 1) <= 1e-3;
        p.kind[t] = cm.magnetization ? kMagnet : conductor || cm.air() ? kNonMagnetic : kSoft;
    }
}

void setTetCurrents(const TetParts& p, const std::vector<double>& jz, double angle, TetModel& model) {
    if (p.windings.empty()) return;
    const double ca = std::cos(angle), sa = std::sin(angle);
    model.current.assign(p.mesh().tetrahedra(), Vec{0, 0, 0});
    model.windings.assign(p.windings.size(), {});
    for (size_t k = 0; k < p.windings.size(); ++k)
        for (const TetCoil& coil : p.coils[size_t(p.windings[k])]) {
            const Conductor& cd = coil.conductor;
            for (size_t i = 0; i < cd.tets.size(); ++i) {
                const size_t t = cd.tets[i];
                const Vec d = coil.rotor ? turnedAboutZ(cd.density[i], ca, sa) : cd.density[i];
                for (size_t x = 0; x < 3; ++x) model.current[t][x] += jz[k] * cd.area * d[x];
                model.windings[k].tets.push_back(t);
                model.windings[k].current.push_back({cd.area * d[0], cd.area * d[1], cd.area * d[2]});
            }
        }
    model.divergentWindings = p.divergent;
    model.conductor = p.conductor;
}

std::vector<double> tetCurrents(const MachineCase& c, const TetParts& p, int step, double rotorAngle) {
    std::vector<double> jz(p.windings.size(), 0.0);
    for (size_t k = 0; k < jz.size(); ++k) {
        const CaseMaterial& cm = c.materials[size_t(p.windings[k])];
        jz[k] = c.expressions.value(cm.jz.empty() ? "0" : cm.jz, {{"step", step}, {"rotor_angle", rotorAngle}, {"A", p.area[size_t(p.windings[k])]}},
                                    "materials." + cm.name + ".jz");
    }
    return jz;
}

void TetLinkages::open(const MachineCase& c, const TetParts& p, const fs::path& output) {
    if (c.flux.empty() && p.windings.empty()) return;
    fs::create_directories(output / "FluxLinkage");
    if (!c.flux.empty()) {
        flux_ = csvFile(output / "FluxLinkage" / "flux_linkage.csv");
        flux_ << "step";
        for (const auto& e : c.flux) flux_ << ',' << e.name;
        flux_ << '\n';
    }
    if (!p.windings.empty()) {
        windings_ = csvFile(output / "FluxLinkage" / "winding_linkage.csv");
        windings_ << "step";
        for (int mi : p.windings) windings_ << ",J_" << c.materials[size_t(mi)].name << "_A_per_m2";
        for (int mi : p.windings) windings_ << ",psi_" << c.materials[size_t(mi)].name << "_Wb_m2";
        windings_ << '\n';
    }
}

void TetLinkages::write(const MachineCase& c, const TetParts& p, int step, const std::vector<double>& jz, const std::vector<double>& linkage) {
    if (!flux_.is_open() && !windings_.is_open()) return;
    std::vector<double> psiSum(c.materials.size(), 0.0);
    for (size_t k = 0; k < p.windings.size(); ++k) psiSum[size_t(p.windings[k])] = linkage[k];
    // the mean of int A . J dV per unit current density over a material's section (as the prisms' mean int A_z dz)
    const auto mean = [&](const std::string& name) {
        if (name.empty()) return 0.0;
        const size_t mi = size_t(c.material(name));
        return p.area[mi] > 0 ? psiSum[mi] / p.area[mi] : 0.0;
    };
    if (flux_.is_open()) {
        flux_ << step;
        for (const auto& e : c.flux) flux_ << ',' << mean(e.a) - mean(e.b);
        flux_ << '\n' << std::flush;
    }
    if (windings_.is_open()) {
        windings_ << step;
        for (double j : jz) windings_ << ',' << j;
        for (int mi : p.windings) windings_ << ',' << psiSum[size_t(mi)];
        windings_ << '\n' << std::flush;
    }
}

void writeTetFields(const MachineCase& c, const TetParts& p, const fs::path& output, int step, const TetMesh& mesh, const TetModel& mk, const TetResult& r) {
    const size_t T = mesh.tetrahedra();
    const auto wants = [&](const char* a) { return c.fieldArrays.count(a) != 0; };
    std::vector<double> bmag(T), hmag, mur, energy, material(T);
    std::vector<Vec> H, A;
    for (size_t t = 0; t < T; ++t) {
        bmag[t] = length(r.B[t]);
        material[t] = p.material[t];
    }
    if (wants("H") || wants("mu_r")) {
        H.resize(T);
        hmag.resize(T);
        for (size_t t = 0; t < T; ++t) {
            H[t] = tetH(mk, t, r.B[t]);
            hmag[t] = length(H[t]);
        }
    }
    if (wants("mu_r")) {
        mur.resize(T);
        for (size_t t = 0; t < T; ++t) {
            // B / (mu0 |h(B)|) with the law's h (H + M0); the material's mu_r where h vanishes
            Vec h = H[t];
            if (!mk.magnetization.empty())
                for (size_t i = 0; i < 3; ++i) h[i] += mk.magnetization[t][i];
            const double hl = length(h);
            mur[t] = hl > 0 && bmag[t] > 0 ? bmag[t] / (kMu0 * hl) : p.material[t] >= 0 ? c.materials[size_t(p.material[t])].mur : 1.0;
        }
    }
    if (wants("A")) {
        A.resize(T);
        for (size_t t = 0; t < T; ++t) A[t] = tetA(mesh, r.a, t, {.25, .25, .25, .25});
    }
    if (wants("energy_density")) {
        energy.resize(T);
        for (size_t t = 0; t < T; ++t) energy[t] = tetEnergyDensity(mk, t, r.B[t]);
    }
    const std::vector<Vec> none(T, Vec{0, 0, 0});
    std::vector<std::pair<std::string, const std::vector<Vec>*>> vectors{{"B", &r.B}};
    std::vector<std::pair<std::string, const std::vector<double>*>> scalars{{"B_magnitude", &bmag}, {"material", &material}};
    if (wants("H")) {
        vectors.push_back({"H", &H});
        scalars.push_back({"H_magnitude", &hmag});
    }
    if (wants("A")) vectors.push_back({"A", &A});
    if (wants("J")) vectors.push_back({"J", mk.current.empty() ? &none : &mk.current});
    if (wants("M")) vectors.push_back({"M", mk.magnetization.empty() ? &none : &mk.magnetization});
    if (wants("mu_r")) scalars.push_back({"mu_r", &mur});
    if (wants("energy_density")) scalars.push_back({"energy_density", &energy});
    char name[32];
    std::snprintf(name, sizeof name, "step_%04d.vtu", step);
    writeTetVtu(output / "Fields" / name, mesh, vectors, scalars);
}
} // namespace omfdm::d3
