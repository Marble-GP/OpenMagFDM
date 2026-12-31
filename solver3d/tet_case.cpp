#include "tet_case.h"
#include "sysinfo.h"
#include "tet_force.h"
#include "tet_machine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;
using Clock = std::chrono::steady_clock;
// the memory estimate [bytes]: a base and a size per edge; measured peaks (0.16 to 2.4 million edges, with and without
// coils) were 1.15 to 1.65 times below it
constexpr double kMemoryBase = 60e6, kMemoryPerEdge = 1350, kMemoryPerEdgeNonlinear = 1600, kMemoryOverestimate = 1.7;
// before meshing the elements are only known from the sizes asked for (0.8 to 2.3 times the test machine's meshes): only
// sizes whose mesh is too large even at a third of that count stop the run
constexpr double kExpectedOverestimate = 3, kEdgesPerTetrahedron = 1.2;
// the torque scale of steps without torque, as a part of the gap's pressure torque (a loaded machine's shear is a few %)
constexpr double kIdleTorque = .01;
// two values of the torque's weight (0 to 1) taken for the same
constexpr double kSameWeight = 1e-9;
// warnings of a coarse mesh, from the test machine and IEEJ-D against prisms: elements round the sliding surface up to
// the air gap's width (errors 0.4 % at 0.36, 3 % at 0.7, 12 % at 1.8 widths), under 1 % of badly shaped tetrahedra
// (5 % at 1.8 % of them, 20 % at 5 to 7 %), and the torques on the sliding surface's two sides within 5 % (33 %
// where the error is 20 %)
constexpr double kGapElement = 1, kPoorShape = .1, kPoorFraction = .01, kGapSpread = .05;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
std::ofstream csvFile(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    require(bool(f), "Cannot write " + path.u8string());
    f.precision(12);
    return f;
}
Vec turn(const Vec& v, double c, double s) { return {c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]}; }
double radius(const Vec& x) { return std::hypot(x[0], x[1]); }
double length(const Vec& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
const char* kindName(Conductor::Kind k) {
    return k == Conductor::Kind::Loop ? "loop" : k == Conductor::Kind::Ends ? "open" : "terminals";
}

// A coil: a conductor of a winding material, on the rotor side or not.
struct CaseCoil {
    Conductor conductor;
    bool rotor = false;
};

// Stops before Gmsh makes a mesh that is clearly too large: checkMemory comes after it, when the memory and the time are
// spent. The caller's limits (a server's) also stop a mesh-only run.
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
} // namespace

CaseGroups caseGroups(const MachineCase& c, const TetMesh& mesh) {
    const TetCaseSpec& ts = c.tet;
    CaseGroups groups;
    groups.sliding = mesh.surfaceGroup(ts.sliding);
    require(groups.sliding >= 0, "mesh_3d: the mesh has no physical surface " + ts.sliding + " (the sliding surface)");
    for (const auto& name : ts.rotor) {
        const int g = mesh.volumeGroup(name);
        require(g >= 0, "mesh_3d.rotor: the mesh has no physical volume " + name);
        groups.rotor.push_back(g);
    }
    for (const auto& name : ts.natural) {
        const int g = mesh.surfaceGroup(name);
        require(g >= 0, "mesh_3d.natural: the mesh has no physical surface " + name);
        groups.natural.insert(g);
    }
    // physical volumes -> materials: a material's name, the remaining air, or a group of the rotor list only
    for (const auto& [g, name] : mesh.volumeNames) {
        const int mi = c.material(name);
        require(mi >= 0 || name == ts.mesher.airName || std::find(ts.rotor.begin(), ts.rotor.end(), name) != ts.rotor.end(),
                "mesh_3d: the physical volume " + name + " has no material (materials." + name + ")");
        groups.material[g] = mi;
    }
    return groups;
}

int runTetCase(const MachineCase& c, const fs::path& output, bool meshOnly, Json& report, std::ostream& log) {
    const TetCaseSpec& ts = c.tet;
    const fs::path meshDir = output / "Mesh";
    fs::create_directories(meshDir);
    Json meshReport;

    // the mesh: Gmsh's from the CAD file, or the given one
    TetMesh mesh;
    const std::string coarsen = ts.cad.empty() ? "coarsen the mesh" : "coarsen the mesh (mesh_3d.sizes, mesh_3d.sliding_surface, the parts' max_size)";
    bool netgenMissing = false;
    auto t0 = Clock::now();
    if (!ts.cad.empty()) {
        const fs::path gmsh = findGmsh(ts.gmsh);
        require(!gmsh.empty(), "gmsh was not found: give mesh_3d.gmsh, set OMFDM_GMSH, or put gmsh on the PATH");
        GmshMachineSpec spec = ts.mesher;
        std::string extension = ts.cad.extension().u8string();
        for (char& ch : extension)
            if (ch >= 'A' && ch <= 'Z') ch = char(ch - 'A' + 'a');
        if (extension == ".geo") { // .geo commands (OpenCASCADE factory, metres) that make the solids
            std::ifstream in(ts.cad, std::ios::binary);
            require(bool(in), "Cannot read " + ts.cad.u8string());
            spec.geometry.script.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        } else {
            spec.geometry.step = ts.cad;
        }
        const bool sized = std::any_of(spec.parts.begin(), spec.parts.end(), [](const GmshPart& p) { return p.size > 0; });
        // with details for sized parts (their volumes) and for rings along r (the vertices' radii)
        const std::vector<GmshSolid> solids = probeGmsh(gmsh, spec.geometry, meshDir, sized || spec.slidingRadius == 0);
        const double expected = expectedTetrahedra(spec, solids);
        log << "the element sizes ask for about " << std::setprecision(3) << expected << std::setprecision(6) << " tetrahedra\n";
        checkBeforeMeshing(c, expected, coarsen, meshOnly);
        const std::vector<ProfilePoint> rings = slidingRings(spec, solids);
        log << "gmsh " << gmsh.u8string() << ": " << solids.size() << " solids; sliding surface " << spec.sectors << " sectors, " << rings.size() << " rings, (r, z)";
        for (const ProfilePoint& p : slidingLine(spec, solids)) log << " (" << p[0] << ", " << p[1] << ")";
        log << " m\n";
        const bool netgen = meshMachine(gmsh, spec, solids, meshDir, meshDir / "machine.msh");
        netgenMissing = spec.optimizeNetgen && !netgen;
        meshReport["gmsh"] = gmsh.u8string();
        meshReport["netgen"] = netgen;
        meshReport["solids"] = solids.size();
        meshReport["gmsh_seconds"] = since(t0);
        meshReport["file"] = "Mesh/machine.msh";
        log << "meshed in " << since(t0) << " s\n";
        mesh = readGmsh(meshDir / "machine.msh");
    } else {
        mesh = readGmsh(ts.msh);
        meshReport["file"] = ".inputs/" + ts.msh.filename().u8string(); // the snapshot's copy
    }

    const CaseGroups groupsOf = caseGroups(c, mesh);
    const std::set<int>& natural = groupsOf.natural;
    const std::map<int, int>& groupMaterial = groupsOf.material;
    t0 = Clock::now();
    const MachineMesh machine = machineMesh(std::move(mesh), groupsOf.sliding, groupsOf.rotor);
    const TetMesh& m = machine.mesh;
    const size_t T = m.tetrahedra(), N = m.nodes.size();
    std::vector<int> tetMaterial(T, -1);
    size_t unnamed = 0;
    for (size_t t = 0; t < T; ++t) {
        bool named = false;
        for (int g : m.groupsOfTet(t)) {
            const auto it = groupMaterial.find(g);
            named = named || it != groupMaterial.end();
            if (it == groupMaterial.end() || it->second < 0) continue;
            if (tetMaterial[t] >= 0 && tetMaterial[t] != it->second)
                throw std::runtime_error("mesh_3d: a volume belongs to two materials (" + c.materials[size_t(tetMaterial[t])].name + ", " +
                                         c.materials[size_t(it->second)].name + ")");
            tetMaterial[t] = it->second;
        }
        if (!named) ++unnamed;
    }
    const auto warn = [&](const std::string& text) {
        log << "warning: " << text << '\n';
        report["warnings"].push_back(text);
    };
    const auto rounded = [](double v) { std::ostringstream s; s << std::setprecision(2) << v; return s.str(); };
    const auto percent = [&](double v) { return rounded(100 * v) + " %"; };
    if (netgenMissing)
        warn("mesh_3d.sizes.netgen: this gmsh was built without the Netgen optimiser (as the packages of Debian and Ubuntu are); the mesh was "
             "not optimised, so its worst elements are poorer. The builds from gmsh.info have it");
    if (unnamed > 0) warn("mesh_3d: " + std::to_string(unnamed) + " tetrahedra are in no named physical volume (taken as vacuum)");
    size_t rotorTets = 0;
    for (auto x : machine.rotorTet) rotorTets += x;
    const int S = machine.sliding.sectors;
    const double dphi = 2 * kPi / S;
    log << "mesh: " << N << " nodes, " << T << " tetrahedra, " << m.edges.size() << " edges; sliding surface " << S << " sectors, " << machine.sliding.rings
        << " rings, rotor side " << rotorTets << " tetrahedra (" << since(t0) << " s)\n";
    {
        std::vector<double> q(T);
        for (size_t t = 0; t < T; ++t) q[t] = m.shape(t);
        std::sort(q.begin(), q.end());
        const size_t below = size_t(std::lower_bound(q.begin(), q.end(), kPoorShape) - q.begin());
        if (double(below) > kPoorFraction * double(T))
            warn("mesh_3d: " + percent(double(below) / double(T)) + " of the tetrahedra are badly shaped (quality below 0.1); torque errors of 5 to 20 % were "
                 "measured with such meshes" + (ts.cad.empty() ? "" : ": lower mesh_3d.sliding_surface.ring_size (its rings) or raise its sectors"));
        meshReport["nodes"] = N;
        meshReport["tetrahedra"] = T;
        meshReport["edges"] = m.edges.size();
        meshReport["shape_quality"] = {{"min", q.front()}, {"median", q[T / 2]}, {"below_0.1", below}};
        meshReport["sliding_surface"] = {{"sectors", S}, {"rings", machine.sliding.rings}, {"triangles", machine.sliding.faces.size()}, {"step_deg", 360.0 / S}};
        meshReport["rotor_tetrahedra"] = rotorTets;
        Json volumes = Json::object();
        std::vector<double> V(c.materials.size(), 0.0);
        std::vector<size_t> count(c.materials.size(), 0);
        for (size_t t = 0; t < T; ++t)
            if (tetMaterial[t] >= 0) {
                V[size_t(tetMaterial[t])] += m.volume(t);
                ++count[size_t(tetMaterial[t])];
            }
        for (size_t i = 0; i < c.materials.size(); ++i)
            if (count[i] > 0) volumes[c.materials[i].name] = {{"tetrahedra", count[i]}, {"volume_m3", V[i]}};
        meshReport["materials"] = volumes;
        meshReport["details"] = "Mesh/mesh_check.json";
        std::vector<double> material(T), side(T);
        for (size_t t = 0; t < T; ++t) {
            material[t] = tetMaterial[t];
            side[t] = machine.rotorTet[t];
        }
        writeTetVtu(meshDir / "mesh.vtu", m, {}, {{"material", &material}, {"rotor", &side}});
    }
    // the air gap round the sliding surface, whatever its shape: how far the rotor's and the stator's nearest parts are
    // from it, over the whole surface (for the torque's weight) and ring by ring (for the size of the elements in the gap:
    // the part nearest to the surface may be a shaft, far from where the gap is widest round the axis)
    std::vector<double> foot;
    const std::vector<double> distance = slidingDistance(machine, &foot); // positive on the rotor's side
    const double cylinder = machine.sliding.cylinderRadius();             // 0: another shape
    const bool outerRotor = cylinder > 0 && [&] {
        const size_t far = size_t(std::max_element(distance.begin(), distance.end()) - distance.begin());
        return radius(m.nodes[far]) > cylinder;
    }();
    struct Clearance {
        std::array<double, 2> d{INFINITY, INFINITY}, reach{0, 0}; // stator, rotor: the distance, and the largest radius of the parts that near
        double gap() const { return d[0] + d[1]; }
        double radius() const { return std::min(reach[0], reach[1]); }
        bool found() const { return std::isfinite(gap()) && gap() > 0; }
    };
    Clearance overall;
    std::vector<Clearance> local(size_t(machine.sliding.rings));
    std::vector<int> ringOf(N, -1); // the solids' nodes: the ring next to them
    for (const bool nearest : {true, false})
        for (size_t t = 0; t < T; ++t) {
            if (tetMaterial[t] < 0 || c.materials[size_t(tetMaterial[t])].air()) continue;
            const size_t side = machine.rotorTet[t] ? 1 : 0;
            for (int v : m.tets[t]) {
                const size_t n = size_t(v);
                if (ringOf[n] < 0) {
                    const double r = radius(m.nodes[n]);
                    double best = INFINITY;
                    for (int j = 0; j < machine.sliding.rings; ++j) {
                        const Vec& x = m.nodes[size_t(machine.sliding.node[size_t(j) * size_t(S)])];
                        const double d = std::hypot(radius(x) - r, x[2] - m.nodes[n][2]);
                        if (d < best) {
                            best = d;
                            ringOf[n] = j;
                        }
                    }
                }
                const double d = std::abs(distance[n]);
                for (Clearance* at : {&overall, &local[size_t(ringOf[n])]}) {
                    if (nearest) at->d[side] = std::min(at->d[side], d);
                    else if (d <= 1.1 * at->d[side]) at->reach[side] = std::max(at->reach[side], foot[n]);
                }
            }
        }
    const std::array<double, 2> clearance = overall.d;
    const bool gapFound = overall.found();
    if (gapFound) {
        // where the step is largest against the gap; parts that face each other at no ring: the nearest ones
        const Clearance* worst = nullptr;
        for (const Clearance& at : local)
            if (at.found() && (!worst || at.radius() * worst->gap() > worst->radius() * at.gap())) worst = &at;
        if (!worst) worst = &overall;
        const double gap = worst->gap(), gapRadius = worst->radius(), element = gapRadius * dphi / gap;
        meshReport["air_gap"] = {{"gap_m", gap}, {"rotor_clearance_m", worst->d[1]}, {"stator_clearance_m", worst->d[0]}, {"radius_m", gapRadius}, {"element_per_gap", element}};
        if (element > kGapElement)
            warn("mesh_3d: the sliding surface's step is " + rounded(element) + " times the air gap; the torque may be off by 5 % or more: use at least " +
                 std::to_string(int(std::ceil(2 * kPi * gapRadius / (kGapElement * gap) / 4)) * 4) + " sectors");
    }
    writeJson(meshDir / "mesh_check.json", meshReport);
    report["mesh"] = meshReport;
    {
        std::vector<char> used(c.materials.size(), 0);
        for (int mi : tetMaterial)
            if (mi >= 0) used[size_t(mi)] = 1;
        bool curves = false;
        for (size_t i = 0; i < c.materials.size(); ++i) curves = curves || (used[i] && c.materials[i].bh);
        const double high = (kMemoryBase + (curves ? kMemoryPerEdgeNonlinear : kMemoryPerEdge) * double(m.edges.size())) / 1073741824.0;
        checkMemory(c, {{"unknowns", m.edges.size()}, {"nodes", N}, {"tetrahedra", T}}, high, high / kMemoryOverestimate,
                    coarsen, meshOnly, report, log);
    }
    if (meshOnly) return 0;

    // the rotor's steps: whole steps of the sliding surface
    const auto whole = [&](double angle, const std::string& what) {
        const double k = angle / dphi;
        require(std::abs(k - std::round(k)) < 1e-6, what + ": " + std::to_string(angle * 180 / kPi) + " deg is not a whole number of the sliding surface's steps (" +
                                                         std::to_string(360.0 / S) + " deg)");
        return int(std::lround(k));
    };
    const int perStep = c.slides ? whole(c.slideAngle, "transient.slides[0].angle_deg") : 0;
    const int first = c.slides ? whole(c.initialAngle, "transient.slides[0].initial_angle_deg") : 0;

    // coils: the conductors of every winding material
    std::vector<std::vector<CaseCoil>> coils(c.materials.size());
    std::vector<double> materialArea(c.materials.size(), 0.0);
    std::vector<int> groups;
    bool divergent = false;
    std::vector<uint8_t> conductorMask;
    Json coilReport = Json::object();
    t0 = Clock::now();
    for (size_t mi = 0; mi < c.materials.size(); ++mi) {
        const CaseMaterial& cm = c.materials[mi];
        if (!cm.winding) continue;
        std::vector<uint8_t> inside(T, 0);
        bool any = false;
        for (size_t t = 0; t < T; ++t) {
            inside[t] = tetMaterial[t] == int(mi);
            any = any || inside[t];
        }
        require(any, "materials." + cm.name + ": a winding (jz or flux_linkage) with no volume in the mesh");
        Json list = Json::array();
        for (Conductor& cd : findConductors(m, inside, natural, ts.coils)) {
            const bool rotor = machine.rotorTet[cd.tets.front()] != 0;
            for (size_t t : cd.tets)
                if ((machine.rotorTet[t] != 0) != rotor) throw std::runtime_error("materials." + cm.name + ": a conductor on both sides of the sliding surface");
            materialArea[mi] += cd.area;
            if (cd.kind == Conductor::Kind::Ends) {
                divergent = true;
            } else {
                if (conductorMask.empty()) conductorMask.assign(T, 0);
                for (size_t t : cd.tets) conductorMask[t] = 1;
            }
            list.push_back({{"kind", kindName(cd.kind)}, {"tetrahedra", cd.tets.size()}, {"section_m2", cd.area}, {"length_m", cd.length}, {"rotor", rotor}});
            log << "materials." << cm.name << ": " << kindName(cd.kind) << " conductor, " << cd.tets.size() << " tetrahedra, section " << cd.area * 1e6 << " mm^2, length "
                << cd.length * 1e3 << " mm" << (rotor ? " (rotor)" : "") << '\n';
            coils[mi].push_back({std::move(cd), rotor});
        }
        coilReport[cm.name] = {{"conductors", list}, {"section_m2", materialArea[mi]}};
        groups.push_back(int(mi));
    }
    if (!groups.empty()) {
        coilReport["stranded"] = ts.coils.stranded;
        coilReport["seconds"] = since(t0);
        report["coils"] = coilReport;
    }

    // the materials' laws and magnetisation at rotor angle 0
    TetModel base;
    base.nu.assign(T, 1 / kMu0);
    base.naturalSurfaces = natural;
    std::vector<Vec> M0(T, Vec{0, 0, 0});
    bool anyM = false, sheetsTurn = false; // sheetsTurn: normals off the axis on the rotor
    std::vector<std::optional<LaminatedLaw>> laws(c.materials.size());
    for (size_t t = 0; t < T; ++t) {
        if (tetMaterial[t] < 0) continue;
        const size_t mi = size_t(tetMaterial[t]);
        const CaseMaterial& cm = c.materials[mi];
        base.nu[t] = 1 / (kMu0 * cm.mur);
        if (cm.bh) {
            if (base.curve.empty()) base.curve.assign(T, nullptr);
            base.curve[t] = cm.bh.get();
        }
        if (cm.magnetization) {
            M0[t] = cm.magnetization(m.centroid(t));
            anyM = true;
        }
        if (cm.stackingFactor < 1) {
            if (!laws[mi]) {
                MachineMaterial mat;
                mat.mur = cm.mur;
                mat.bh = cm.bh;
                mat.stackingFactor = cm.stackingFactor;
                mat.laminateInPlane = cm.laminateInPlane;
                laws[mi] = laminatedLaw(mat);
            }
            if (base.laminationNormal.empty()) {
                base.laminationNormal.assign(T, Vec{0, 0, 0});
                base.nuNormal.assign(T, 0.0);
                base.curveNormal.assign(T, nullptr);
            }
            if (cm.sheets == CaseMaterial::Sheets::Radial) {
                const Vec x = m.centroid(t);
                const double r = radius(x);
                base.laminationNormal[t] = r > 0 ? Vec{x[0] / r, x[1] / r, 0} : Vec{1, 0, 0};
                sheetsTurn = sheetsTurn || machine.rotorTet[t];
            } else {
                base.laminationNormal[t] = cm.sheetNormal;
                sheetsTurn = sheetsTurn || (machine.rotorTet[t] && std::hypot(cm.sheetNormal[0], cm.sheetNormal[1]) > 0);
            }
            if (cm.bh) {
                base.curve[t] = laws[mi]->inPlane.get();
                base.curveNormal[t] = laws[mi]->normal.get();
            } else {
                base.nu[t] = laws[mi]->nuInPlane;
                base.nuNormal[t] = laws[mi]->nuNormal;
            }
        }
    }
    // as solveTet decides: a curve on some tetrahedron (a laminated linear material leaves curveNormal all null)
    const auto some = [](const std::vector<const BHCurve*>& v) { return std::any_of(v.begin(), v.end(), [](const BHCurve* p) { return p != nullptr; }); };
    const bool nonlinear = some(base.curve) || some(base.curveNormal);
    // every step's solution gauged (as the prisms' steps): no arbitrary gradient part in the edge values (the A field,
    // the next step's start; a large one raises CG's rounding floor)
    MagnetoOptions linear = c.linear;
    linear.gaugeSolution = true;
    NewtonOptions newton = c.newton;
    // a cold start of a whole machine in tetrahedra takes more Newton iterations than the prisms' (IEEJ-D 37)
    if (!c.newtonIterationsGiven) newton.maxIterations = std::max(newton.maxIterations, 60);

    // the torque's weight: 1 on the rotor, 0 on the stator, falling linearly across the air gap with the distance from the
    // sliding surface, between the parts nearest to it or (a cylinder) between the radii asked for
    double from = -clearance[0], to = clearance[1];
    if (ts.torqueR1 > 0) {
        require(cylinder > 0, "mesh_3d.torque_radii: for a cylindrical sliding surface only (across another gap the weight falls between the parts nearest to it)");
        from = outerRotor ? ts.torqueR1 - cylinder : cylinder - ts.torqueR2;
        to = outerRotor ? ts.torqueR2 - cylinder : cylinder - ts.torqueR1;
    } else {
        require(gapFound, "mesh_3d: no air gap around the sliding surface: it needs a part of the rotor on one side and one of the stator on the other" +
                              std::string(cylinder > 0 ? "; or give mesh_3d.torque_radii" : ""));
    }
    const std::vector<double> psi = gapWeight(distance, from, to);
    for (size_t t = 0; t < T; ++t) {
        if (tetMaterial[t] < 0 || c.materials[size_t(tetMaterial[t])].air()) continue;
        const double want = machine.rotorTet[t] ? 1 : 0;
        for (int v : m.tets[t])
            if (std::abs(psi[size_t(v)] - want) > kSameWeight) // radii given as those of the parts: rounding
                throw std::runtime_error("mesh_3d.torque_radii: the torque weight must be 1 on the rotor's parts and 0 on the stator's (" +
                                         c.materials[size_t(tetMaterial[t])].name + " lies between " + std::to_string(ts.torqueR1) + " and " +
                                         std::to_string(ts.torqueR2) + " m)");
    }
    // the same torque from the gap on the rotor's and on the stator's side of the sliding surface alone: equal but for the
    // mesh's error
    std::vector<double> psiRotor, psiStator;
    if (from < 0 && to > 0) {
        psiRotor = gapWeight(distance, 0, to);
        psiStator = gapWeight(distance, from, 0);
    }
    std::vector<double> gapArm(T, 0.0); // the radius of the tetrahedra across which the weight falls
    for (size_t t = 0; t < T; ++t) {
        const auto& v = m.tets[t];
        if (std::any_of(v.begin(), v.end(), [&](int n) { return std::abs(psi[size_t(n)] - psi[size_t(v[0])]) > kSameWeight; })) gapArm[t] = radius(m.centroid(t));
    }
    report["torque"] = {{"method", "virtual work, weight falling linearly across the air gap (Arkkio's formula in a radial gap)"},
                        {"weight_from_m", from}, // distances from the sliding surface, positive on the rotor's side
                        {"weight_to_m", to},
                        {"details", "Torque/torque.csv"}};
    if (cylinder > 0) {
        report["torque"]["r1_m"] = outerRotor ? cylinder + from : cylinder - to;
        report["torque"]["r2_m"] = outerRotor ? cylinder + to : cylinder - from;
        report["torque"]["outer_rotor"] = outerRotor;
    }

    // forces: a body per solid material and side of the sliding surface, as in the prism route
    ForceTable forces;
    std::vector<int> tetBody;
    std::vector<uint8_t> tetKind;
    if (std::any_of(c.materials.begin(), c.materials.end(), [](const CaseMaterial& cm) { return cm.calcForce && !cm.air(); })) {
        std::vector<std::array<uint8_t, 2>> has(c.materials.size(), {0, 0});
        std::vector<std::array<int, 2>> bodyOf(c.materials.size(), {-1, -1});
        for (size_t t = 0; t < T; ++t)
            if (tetMaterial[t] >= 0) has[size_t(tetMaterial[t])][machine.rotorTet[t]] = 1;
        for (size_t mi = 0; mi < c.materials.size(); ++mi) {
            const CaseMaterial& cm = c.materials[mi];
            if (cm.air()) continue;
            if (cm.calcForce && !has[mi][0] && !has[mi][1])
                warn("materials." + cm.name + ".calc_force: the material has no volume in the mesh (no force reported)");
            for (int side : {1, 0})
                if (has[mi][size_t(side)]) bodyOf[mi][size_t(side)] = forces.add(cm, side == 1, has[mi][0] && has[mi][1]);
        }
        if (forces.any()) {
            tetBody.assign(T, -1);
            tetKind.assign(T, kNonMagnetic);
            for (size_t t = 0; t < T; ++t) {
                if (tetMaterial[t] < 0) continue;
                const CaseMaterial& cm = c.materials[size_t(tetMaterial[t])];
                tetBody[t] = bodyOf[size_t(tetMaterial[t])][machine.rotorTet[t]];
                // a conductor's own weak susceptibility (copper: mu_r 0.999991) makes no iron of a coil
                const bool conductor = cm.winding && !cm.bh && !cm.magnetization && std::abs(cm.mur - 1) <= 1e-3;
                tetKind[t] = cm.magnetization ? kMagnet : conductor || cm.air() ? kNonMagnetic : kSoft;
            }
        }
    }

    // results
    if (forces.any()) forces.open(output);
    fs::create_directories(output / "Torque");
    std::ofstream torque = csvFile(output / "Torque" / "torque.csv");
    torque << "step,rotor_angle_deg,torque_Nm,coenergy_J,energy_J,converged,newton_iterations,cg_iterations,residual,preconditioner_builds,seconds,"
              "gap_rotor_side_Nm,gap_stator_side_Nm,step_splits\n";
    std::ofstream flux, windings;
    if (!c.flux.empty() || !groups.empty()) {
        fs::create_directories(output / "FluxLinkage");
        if (!c.flux.empty()) {
            flux = csvFile(output / "FluxLinkage" / "flux_linkage.csv");
            flux << "step";
            for (const auto& e : c.flux) flux << ',' << e.name;
            flux << '\n';
        }
        if (!groups.empty()) {
            windings = csvFile(output / "FluxLinkage" / "winding_linkage.csv");
            windings << "step";
            for (int mi : groups) windings << ",J_" << c.materials[size_t(mi)].name << "_A_per_m2";
            for (int mi : groups) windings << ",psi_" << c.materials[size_t(mi)].name << "_Wb_m2";
            windings << '\n';
        }
    }
    if (c.fields) fs::create_directories(output / "Fields");

    bool allConverged = true;
    int solved = 0, convergedSteps = 0, splitSteps = 0, maxNewton = 0, maxCg = 0;
    double maxResidual = 0, maxTorque = 0, maxSpread = 0, maxPressure = 0;
    std::vector<double> previous; // the last converged solution, on previousEdges and at previousState
    std::vector<std::array<int, 2>> previousEdges;
    MachineState previousState;
    // the mesh and the model of a state (phaseCurrentDensity: of the winding groups) and its solution
    TetMesh turned;
    TetModel mk;
    TetResult r;
    const auto solveState = [&](const MachineState& state) {
        const int s = state.steps;
        const std::vector<double>& jz = state.phaseCurrentDensity;
        const double angle = s * dphi, ca = std::cos(angle), sa = std::sin(angle);
        turned = rotatedMesh(machine, s);
        mk = base;
        mk.mesh = &turned;
        if (anyM) {
            mk.magnetization = M0;
            for (size_t t = 0; t < T; ++t)
                if (machine.rotorTet[t]) mk.magnetization[t] = turn(M0[t], ca, sa);
        }
        if (sheetsTurn)
            for (size_t t = 0; t < T; ++t)
                if (machine.rotorTet[t]) mk.laminationNormal[t] = turn(base.laminationNormal[t], ca, sa);
        if (!groups.empty()) {
            mk.current.assign(T, Vec{0, 0, 0});
            mk.windings.assign(groups.size(), {});
            for (size_t k = 0; k < groups.size(); ++k) {
                for (const CaseCoil& coil : coils[size_t(groups[k])]) {
                    const Conductor& cd = coil.conductor;
                    for (size_t i = 0; i < cd.tets.size(); ++i) {
                        const size_t t = cd.tets[i];
                        const Vec d = coil.rotor ? turn(cd.density[i], ca, sa) : cd.density[i];
                        for (size_t x = 0; x < 3; ++x) mk.current[t][x] += jz[k] * cd.area * d[x];
                        mk.windings[k].tets.push_back(t);
                        mk.windings[k].current.push_back({cd.area * d[0], cd.area * d[1], cd.area * d[2]});
                    }
                }
            }
            mk.divergentWindings = divergent;
            mk.conductor = conductorMask;
        }
        // warm start from the last step. The rotor side's mesh is the last one turned rigidly by ds sliding steps: its
        // edges keep their values (the field turns with the rotor; the rotor's nodes keep their numbers), and an edge from
        // a rotor node r to the surface node j, new after the turn, starts from the path r -> j' (the old edge to the
        // node ds steps back) -> j along the old ring edges, as the prisms' band edges (bandPathStart). Gradient parts
        // carry over exactly, so the start does not depend on the gauge; what is left is the flux through the strip of
        // the surface the turn swept. The stator side's and the surface's own edges keep their values. (Edges r -> j'
        // alone leave the gauge's part on the surface unmatched: hundreds of tesla in the rotor's gap tetrahedra.)
        std::vector<double> initial;
        if (c.warmStart && !previous.empty()) {
            const int ds = s - previousState.steps;
            std::unordered_map<uint64_t, double> old;
            old.reserve(previousEdges.size());
            for (size_t e = 0; e < previousEdges.size(); ++e) old.emplace(uint64_t(previousEdges[e][0]) * N + uint64_t(previousEdges[e][1]), previous[e]);
            // the old value from a to b (0 for an edge the last mesh did not have)
            const auto value = [&](int a, int b) {
                const auto it = old.find(uint64_t(std::min(a, b)) * N + uint64_t(std::max(a, b)));
                return it == old.end() ? 0.0 : a < b ? it->second : -it->second;
            };
            const auto surface = [&](int ring, int sector) { return machine.sliding.node[size_t(ring * S + ((sector % S) + S) % S)]; };
            initial.assign(turned.edges.size(), 0.0);
            for (size_t e = 0; e < turned.edges.size(); ++e) {
                const int a = turned.edges[e][0], b = turned.edges[e][1];
                const bool ra = machine.rotorNode[size_t(a)] != 0;
                if (ra == (machine.rotorNode[size_t(b)] != 0) || ds == 0) {
                    initial[e] = value(a, b);
                    continue;
                }
                const int r = ra ? a : b, j = ra ? b : a, k = machine.slidingIndex[size_t(j)];
                if (k < 0) continue;
                const int ring = k / S, sector = k % S, dir = ds > 0 ? 1 : -1;
                double v = value(r, surface(ring, sector - ds)); // r -> j'
                for (int i = sector - ds; i != sector; i += dir) v += value(surface(ring, i), surface(ring, i + dir));
                initial[e] = ra ? v : -v;
            }
            mk.initial = &initial;
        }
        r = solveTet(mk, linear, newton);
        mk.initial = nullptr;
        if (r.converged) { // the next solve starts from it
            previous = r.a;
            previousEdges = turned.edges;
            previousState = state;
        }
    };
    for (int step = 0; step < c.totalSteps; ++step) {
        const auto stepStart = Clock::now();
        MachineState state{first + step * perStep, std::vector<double>(groups.size(), 0.0)};
        const double angle = state.steps * dphi;
        for (size_t k = 0; k < groups.size(); ++k) {
            const CaseMaterial& cm = c.materials[size_t(groups[k])];
            state.phaseCurrentDensity[k] =
                c.expressions.value(cm.jz.empty() ? "0" : cm.jz, {{"step", step}, {"rotor_angle", angle}, {"A", materialArea[size_t(groups[k])]}},
                                    "materials." + cm.name + ".jz");
        }
        solveState(state);
        int splits = 0;
        if (!r.converged && c.warmStart && nonlinear && !previous.empty()) {
            int newtonIterations = r.newtonIterations, iterations = r.iterations, builds = r.preconditionerBuilds;
            splits = solveInSubsteps(state, c.stepSplits, [&] { return previousState; }, [&](const MachineState& x) {
                solveState(x);
                newtonIterations += r.newtonIterations;
                iterations += r.iterations;
                builds += r.preconditionerBuilds;
                return r.converged;
            });
            r.newtonIterations = newtonIterations;
            r.iterations = iterations;
            r.preconditionerBuilds = builds;
            splitSteps += splits > 0 ? 1 : 0;
        }
        const double tq = virtualWorkTorque(mk, r.B, psi);
        const bool spread = !psiRotor.empty();
        const double rotorSide = spread ? virtualWorkTorque(mk, r.B, psiRotor) : tq, statorSide = spread ? virtualWorkTorque(mk, r.B, psiStator) : tq;
        maxTorque = std::max(maxTorque, std::abs(tq));
        maxSpread = std::max(maxSpread, std::abs(rotorSide - statorSide));
        {
            // the torque of the gap's magnetic pressure B^2 / (2 mu0) taken as a shear stress
            double w = 0;
            for (size_t t = 0; t < T; ++t)
                if (gapArm[t] > 0)
                    w += gapArm[t] * m.volume(t) * (r.B[t][0] * r.B[t][0] + r.B[t][1] * r.B[t][1] + r.B[t][2] * r.B[t][2]);
            maxPressure = std::max(maxPressure, w / (2 * kMu0) / (to - from));
        }
        ++solved;
        convergedSteps += r.converged ? 1 : 0;
        allConverged = allConverged && r.converged;
        maxNewton = std::max(maxNewton, r.newtonIterations);
        maxCg = std::max(maxCg, r.iterations);
        const double residual = nonlinear ? r.nonlinearResidual : r.relativeResidual;
        maxResidual = std::max(maxResidual, residual);
        const double stepSeconds = since(stepStart);
        torque << step << ',' << angle * 180 / kPi << ',' << tq << ',' << r.coenergy << ',' << r.energy << ',' << (r.converged ? 1 : 0) << ','
               << r.newtonIterations << ',' << r.iterations << ',' << residual << ',' << r.preconditionerBuilds << ',' << stepSeconds << ',' << rotorSide << ',' << statorSide << ',' << splits << '\n'
               << std::flush;
        if (!tetBody.empty()) forces.write(step, angle, tetBodyForces(mk, r.B, tetBody, tetKind, int(forces.names.size())));
        if (flux.is_open() || windings.is_open()) {
            std::vector<double> psiSum(c.materials.size(), 0.0);
            for (size_t k = 0; k < groups.size(); ++k) psiSum[size_t(groups[k])] = r.linkage[k];
            // the mean of int A . J dV per unit current density over a material's section (as the prisms' mean int A_z dz)
            const auto mean = [&](const std::string& name) {
                if (name.empty()) return 0.0;
                const size_t mi = size_t(c.material(name));
                return materialArea[mi] > 0 ? psiSum[mi] / materialArea[mi] : 0.0;
            };
            if (flux.is_open()) {
                flux << step;
                for (const auto& e : c.flux) flux << ',' << mean(e.a) - mean(e.b);
                flux << '\n' << std::flush;
            }
            if (windings.is_open()) {
                windings << step;
                for (double j : state.phaseCurrentDensity) windings << ',' << j;
                for (int mi : groups) windings << ',' << psiSum[size_t(mi)];
                windings << '\n' << std::flush;
            }
        }
        if (c.fields && step % c.fieldEvery == 0) {
            const auto wants = [&](const char* a) { return c.fieldArrays.count(a) != 0; };
            std::vector<double> bmag(T), hmag, mur, energy, material(T);
            std::vector<Vec> H, A;
            for (size_t t = 0; t < T; ++t) {
                bmag[t] = length(r.B[t]);
                material[t] = tetMaterial[t];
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
                    mur[t] = hl > 0 && bmag[t] > 0 ? bmag[t] / (kMu0 * hl) : tetMaterial[t] >= 0 ? c.materials[size_t(tetMaterial[t])].mur : 1.0;
                }
            }
            if (wants("A")) {
                A.resize(T);
                for (size_t t = 0; t < T; ++t) A[t] = tetA(turned, r.a, t, {.25, .25, .25, .25});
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
            writeTetVtu(output / "Fields" / name, turned, vectors, scalars);
        }
        log << "step " << step + 1 << "/" << c.totalSteps << ": rotor " << angle * 180 / kPi << " deg, torque " << tq << " N*m"
            << (r.converged ? "" : " NOT converged") << (splits ? ", step halved " + std::to_string(splits) + "x" : "") << ", " << (nonlinear ? "Newton " + std::to_string(r.newtonIterations) + ", " : "") << "CG " << r.iterations
            << ", " << stepSeconds << " s\n";
    }
    // the spread against the largest torque, or 1 % of the pressure's when the steps hold no torque to speak of
    const double scale = std::max(maxTorque, kIdleTorque * maxPressure);
    report["torque"]["largest_gap_spread_Nm"] = maxSpread;
    report["torque"]["relative_gap_spread"] = scale > 0 ? maxSpread / scale : 0;
    if (maxSpread > kGapSpread * scale)
        warn("the torques from the gap on the rotor's and the stator's side of the sliding surface differ by " + percent(maxSpread / scale) +
             " of the largest torque (Torque/torque.csv, gap_rotor_side_Nm and gap_stator_side_Nm): the mesh is too coarse there for the torque");
    if (!tetBody.empty()) report["forces"] = forces.report();
    report["solver"] = {{"nonlinear", nonlinear},      {"converged", allConverged}, {"max_newton_iterations", maxNewton},
                        {"max_cg_iterations", maxCg}, {"max_residual", maxResidual}};
    report["steps"] = {{"total", c.totalSteps},
                       {"solved", solved},
                       {"converged", convergedSteps},
                       {"split", splitSteps},
                       {"sliding_steps_per_step", perStep},
                       {"initial_angle_deg", first * 360.0 / S},
                       {"step_angle_deg", perStep * 360.0 / S},
                       {"details", "Torque/torque.csv"}};
    return allConverged ? 0 : 2;
}
} // namespace omfdm::d3
