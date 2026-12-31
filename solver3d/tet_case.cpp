#include "tet_parts.h"
#include "case_loss.h"
#include "tet_force.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;
using Clock = std::chrono::steady_clock;
// the torque scale of steps without torque, as a part of the gap's pressure torque (a loaded machine's shear is a few %)
constexpr double kIdleTorque = .01;
// two values of the torque's weight (0 to 1) taken for the same
constexpr double kSameWeight = 1e-9;
// warnings of a coarse mesh, from the test machine and IEEJ-D against prisms: elements round the sliding surface up to
// the air gap's width (errors 0.4 % at 0.36, 3 % at 0.7, 12 % at 1.8 widths), and the torques on the sliding surface's two
// sides within 5 % (33 % where the error is 20 %)
constexpr double kGapElement = 1, kGapSpread = .05;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double radius(const Vec& x) { return std::hypot(x[0], x[1]); }
} // namespace

CaseGroups caseGroups(const MachineCase& c, const TetMesh& mesh) {
    const TetCaseSpec& ts = c.tet;
    CaseGroups groups;
    if (!ts.rotor.empty()) {
        groups.sliding = mesh.surfaceGroup(ts.sliding);
        require(groups.sliding >= 0, "mesh_3d: the mesh has no physical surface " + ts.sliding + " (the sliding surface)");
    }
    // a sector cut out of a CAD file may lack some of the rotor's parts
    const auto drawn = [&](const std::string& name) {
        return c.sector.count > 0 && std::any_of(ts.mesher.parts.begin(), ts.mesher.parts.end(), [&](const GmshPart& p) { return p.name == name; });
    };
    for (const auto& name : ts.rotor) {
        const int g = mesh.volumeGroup(name);
        require(g >= 0 || drawn(name), "mesh_3d.rotor: the mesh has no physical volume " + name);
        if (g >= 0) groups.rotor.push_back(g);
    }
    require(ts.rotor.empty() || !groups.rotor.empty(), "mesh_3d.rotor: none of these parts lies in the sector");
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
    if (ts.rotor.empty()) return runTetSolids(c, output, meshOnly, report, log);
    const fs::path meshDir = output / "Mesh";
    fs::create_directories(meshDir);
    Json meshReport;
    const auto warn = [&](const std::string& text) {
        log << "warning: " << text << '\n';
        report["warnings"].push_back(text);
    };

    // the mesh: Gmsh's from the CAD file, or the given one
    TetMesh mesh;
    SectorCopies copies;
    const std::string coarsen = ts.cad.empty() ? "coarsen the mesh" : "coarsen the mesh (mesh_3d.sizes, mesh_3d.sliding_surface, the parts' max_size)";
    bool netgenMissing = false;
    auto t0 = Clock::now();
    if (!ts.cad.empty()) {
        const fs::path gmsh = tetGmsh(ts);
        GmshMachineSpec spec = ts.mesher;
        spec.geometry = tetGeometry(ts);
        for (size_t k = 0; k < ts.refine.size(); ++k) spec.refine.push_back(refineBox(c, k, 0));
        const bool sized = std::any_of(spec.parts.begin(), spec.parts.end(), [](const GmshPart& p) { return p.size > 0; });
        // with details for sized parts (their volumes) and for rings along r (the vertices' radii)
        const std::vector<GmshSolid> solids = tetCaseSolids(c, gmsh, spec, meshDir, sized || spec.slidingRadius == 0, copies, log, warn);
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

    setCaseSector(c, mesh);
    const CaseGroups groupsOf = caseGroups(c, mesh);
    t0 = Clock::now();
    TetParts parts = tetParts(c, machineMesh(std::move(mesh), groupsOf.sliding, groupsOf.rotor), groupsOf);
    parts.copies = std::move(copies);
    const MachineMesh& machine = parts.machine;
    const TetMesh& m = machine.mesh;
    const std::vector<int>& tetMaterial = parts.material;
    const size_t T = m.tetrahedra(), N = m.nodes.size();
    const auto rounded = [](double v) { std::ostringstream s; s << std::setprecision(2) << v; return s.str(); };
    const auto percent = [&](double v) { return rounded(100 * v) + " %"; };
    if (netgenMissing)
        warn("mesh_3d.sizes.netgen: this gmsh was built without the Netgen optimiser (as the packages of Debian and Ubuntu are); the mesh was "
             "not optimised, so its worst elements are poorer. The builds from gmsh.info have it");
    size_t rotorTets = 0;
    for (auto x : machine.rotorTet) rotorTets += x;
    const int S = machine.sliding.sectors;
    const double dphi = 2 * kPi / S;
    // a sector model: its results are the whole machine's, `count` times its own; its rotor is the same piece of the machine
    // wherever it has turned (drawn turned back by `back` whole sectors: the copy that is next to the stator then)
    const int count = parts.count(), window = machine.sliding.window;
    const auto back = [&](int steps) { return count == 1 ? 0 : int(std::floor(double(steps) / window)); };
    log << "mesh: " << N << " nodes, " << T << " tetrahedra, " << m.edges.size() << " edges; sliding surface " << S << " sectors, " << machine.sliding.rings
        << " rings, rotor side " << rotorTets << " tetrahedra (" << since(t0) << " s)\n";
    {
        meshReport.update(tetMeshReport(c, parts, ts.cad.empty() ? "" : "lower mesh_3d.sliding_surface.ring_size (its rings) or raise its sectors", warn));
        meshReport["sliding_surface"] = {{"sectors", S}, {"rings", machine.sliding.rings}, {"triangles", machine.sliding.faces.size()}, {"step_deg", 360.0 / S}};
        meshReport["rotor_tetrahedra"] = rotorTets;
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
                        const Vec& x = m.nodes[size_t(machine.sliding.node[size_t(j) * size_t(machine.sliding.stride())])];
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
        const int multiple = sectorMultiple(ts.mesher);
        if (element > kGapElement)
            warn("mesh_3d: the sliding surface's step is " + rounded(element) + " times the air gap; the torque may be off by 5 % or more: use at least " +
                 std::to_string(int(std::ceil(2 * kPi * gapRadius / (kGapElement * gap) / multiple)) * multiple) + " sectors");
    }
    writeJson(meshDir / "mesh_check.json", meshReport);
    report["mesh"] = meshReport;
    checkTetMemory(c, parts, coarsen, meshOnly, report, log);
    checkCopies(c, parts, warn);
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

    if (Json coils = findTetCoils(c, parts, log); !coils.is_null()) report["coils"] = coils;
    setTetLaws(c, parts);
    const std::vector<int>& groups = parts.windings;
    const std::vector<Vec>& M0 = parts.magnetization;
    const bool nonlinear = parts.nonlinear;
    const MagnetoOptions linear = tetLinearOptions(c);
    const NewtonOptions newton = tetNewtonOptions(c);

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

    ForceTable forces;
    setTetBodies(c, parts, forces, warn);

    // results
    if (forces.any()) forces.open(output);
    fs::create_directories(output / "Torque");
    std::ofstream torque = csvFile(output / "Torque" / "torque.csv");
    torque << "step,rotor_angle_deg,torque_Nm,coenergy_J,energy_J,converged,newton_iterations,cg_iterations,residual,preconditioner_builds,seconds,"
              "gap_rotor_side_Nm,gap_stator_side_Nm,step_splits\n";
    TetLinkages linkages;
    linkages.open(c, parts, output);
    if (c.fields) fs::create_directories(output / "Fields");
    CaseIronLoss ironLoss;
    ironLoss.open(c, tetMaterial, [&](size_t t) { return m.volume(t); }, log, count, [&](size_t t) {
        const auto it = parts.copies.find(parts.mesh().tetEntity[t]);
        return it == parts.copies.end() ? nullptr : &it->second;
    });

    bool allConverged = true;
    int solved = 0, convergedSteps = 0, splitSteps = 0, maxNewton = 0, maxCg = 0;
    double maxResidual = 0, maxTorque = 0, maxSpread = 0, maxPressure = 0;
    std::vector<double> previous; // the last converged solution, on previousEdges and at previousState
    std::vector<std::array<int, 2>> previousEdges;
    MachineState previousState;
    std::set<std::string> copyCurrents; // the materials checkCopyCurrents has named
    // the mesh and the model of a state (phaseCurrentDensity: of the winding groups) and its solution
    TetMesh turned;
    TetModel mk;
    TetResult r;
    const auto solveState = [&](const MachineState& state) {
        const int s = state.steps;
        const double angle = s * dphi, ca = std::cos(angle), sa = std::sin(angle);
        turned = rotatedMesh(machine, s);
        mk = parts.model;
        mk.mesh = &turned;
        mk.magnetization = M0;
        if (!M0.empty())
            for (size_t t = 0; t < T; ++t)
                if (machine.rotorTet[t]) mk.magnetization[t] = turnedAboutZ(M0[t], ca, sa);
        if (parts.sheetsTurn)
            for (size_t t = 0; t < T; ++t)
                if (machine.rotorTet[t]) mk.laminationNormal[t] = turnedAboutZ(parts.model.laminationNormal[t], ca, sa);
        setTetCurrents(parts, state.phaseCurrentDensity, angle, mk);
        // warm start from the last step. The rotor side's mesh is the last one turned rigidly by ds sliding steps: its
        // edges keep their values (the field turns with the rotor; the rotor's nodes keep their numbers), and an edge from
        // a rotor node r to the surface node j, new after the turn, starts from the path r -> j' (the old edge to the
        // node ds steps back) -> j along the old ring edges, as the prisms' band edges (bandPathStart). Gradient parts
        // carry over exactly, so the start does not depend on the gauge; what is left is the flux through the strip of
        // the surface the turn swept. The stator side's and the surface's own edges keep their values. (Edges r -> j'
        // alone leave the gauge's part on the surface unmatched: hundreds of tesla in the rotor's gap tetrahedra.)
        std::vector<double> initial;
        if (c.warmStart && !previous.empty() && count > 1) {
            initial = turnedStart(machine, previous, s - previousState.steps, s); // the same of a sector
            mk.initial = &initial;
        } else if (c.warmStart && !previous.empty()) {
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
        MachineState state{first + step * perStep, {}};
        const double angle = state.steps * dphi;
        state.phaseCurrentDensity = tetCurrents(c, parts, step, angle);
        checkCopyCurrents(c, parts, step, state.phaseCurrentDensity, copyCurrents, warn);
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
        const double tq = count * virtualWorkTorque(mk, r.B, psi);
        const bool spread = !psiRotor.empty();
        const double rotorSide = spread ? count * virtualWorkTorque(mk, r.B, psiRotor) : tq, statorSide = spread ? count * virtualWorkTorque(mk, r.B, psiStator) : tq;
        maxTorque = std::max(maxTorque, std::abs(tq));
        maxSpread = std::max(maxSpread, std::abs(rotorSide - statorSide));
        {
            // the torque of the gap's magnetic pressure B^2 / (2 mu0) taken as a shear stress
            double w = 0;
            for (size_t t = 0; t < T; ++t)
                if (gapArm[t] > 0)
                    w += gapArm[t] * m.volume(t) * (r.B[t][0] * r.B[t][0] + r.B[t][1] * r.B[t][1] + r.B[t][2] * r.B[t][2]);
            maxPressure = std::max(maxPressure, count * w / (2 * kMu0) / (to - from));
        }
        ++solved;
        convergedSteps += r.converged ? 1 : 0;
        allConverged = allConverged && r.converged;
        maxNewton = std::max(maxNewton, r.newtonIterations);
        maxCg = std::max(maxCg, r.iterations);
        const double residual = nonlinear ? r.nonlinearResidual : r.relativeResidual;
        maxResidual = std::max(maxResidual, residual);
        const double stepSeconds = since(stepStart);
        torque << step << ',' << angle * 180 / kPi << ',' << tq << ',' << count * r.coenergy << ',' << count * r.energy << ',' << (r.converged ? 1 : 0) << ','
               << r.newtonIterations << ',' << r.iterations << ',' << residual << ',' << r.preconditionerBuilds << ',' << stepSeconds << ',' << rotorSide << ',' << statorSide << ',' << splits << '\n'
               << std::flush;
        if (!parts.body.empty()) forces.write(step, angle, machineForces(parts, tetBodyForces(mk, r.B, parts.body, parts.kind, int(forces.names.size()))));
        linkages.write(c, parts, step, state.phaseCurrentDensity, r.linkage);
        if (ironLoss.records(step)) {
            // the tetrahedra keep their numbers; the rotor's flux density and sheets turned back with it
            const double ca = std::cos(angle), sa = -std::sin(angle);
            ironLoss.record(step, [&](size_t t, Vec& b, Vec& normal) {
                b = r.B[t];
                if (!parts.model.laminationNormal.empty()) normal = parts.model.laminationNormal[t]; // with the rotor at angle 0
                if (machine.rotorTet[t]) b = turnedAboutZ(b, ca, sa);
                return true;
            });
        }
        if (c.fields && step % c.fieldEvery == 0) {
            const int sectors = back(state.steps);
            const TetMesh drawn = sectors != 0 ? rotatedMesh(machine, state.steps - sectors * window) : TetMesh();
            writeTetFields(c, parts, output, step, turned, mk, r, sectors != 0 ? &drawn : nullptr, sectors);
        }
        log << "step " << step + 1 << "/" << c.totalSteps << ": rotor " << angle * 180 / kPi << " deg, torque " << tq << " N*m"
            << (r.converged ? "" : " NOT converged") << (splits ? ", step halved " + std::to_string(splits) + "x" : "") << ", " << (nonlinear ? "Newton " + std::to_string(r.newtonIterations) + ", " : "") << "CG " << r.iterations
            << ", " << stepSeconds << " s\n";
    }
    ironLoss.finish(output, report, log, [&](const fs::path& file, const CaseIronLoss::Densities& densities) {
        writeTetLosses(drawnMaterials(parts, back(first)), rotatedMesh(machine, first - back(first) * window), file, densities);
    });
    // the spread against the largest torque, or 1 % of the pressure's when the steps hold no torque to speak of
    const double scale = std::max(maxTorque, kIdleTorque * maxPressure);
    report["torque"]["largest_gap_spread_Nm"] = maxSpread;
    report["torque"]["relative_gap_spread"] = scale > 0 ? maxSpread / scale : 0;
    if (maxSpread > kGapSpread * scale)
        warn("the torques from the gap on the rotor's and the stator's side of the sliding surface differ by " + percent(maxSpread / scale) +
             " of the largest torque (Torque/torque.csv, gap_rotor_side_Nm and gap_stator_side_Nm): the mesh is too coarse there for the torque");
    if (!parts.body.empty()) report["forces"] = forces.report();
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
