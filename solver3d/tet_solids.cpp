#include "tet_parts.h"
#include "case_loss.h"
#include "tet_force.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>

// Models without a rotor: the parts stand still while the currents change with the step, or some of them move along lines
// (transient.slides, kind linear). A moved part means a new mesh: Gmsh puts the model together with the parts where the step
// has them, so any path, any number of moving parts and parts that touch at some step need nothing special. The force on a
// part is that of calc_force (tet_force.h).
namespace omfdm::d3 {
namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// The mesh as a machine's with nothing on the rotor's side
MachineMesh still(TetMesh mesh) {
    MachineMesh out;
    out.rotorTet.assign(mesh.tetrahedra(), 0);
    out.rotorNode.assign(mesh.nodes.size(), 0);
    out.rotorFace.assign(mesh.faces.size(), 0);
    out.slidingIndex.assign(mesh.nodes.size(), -1);
    out.mesh = std::move(mesh);
    return out;
}

// The positions of one step: per part of the CAD file its displacement [m]
struct Placement {
    std::vector<Vec> slides;             // per TetCaseSpec::slides
    std::vector<GmshRefinement> refine;
};
bool same(const Placement& a, const Placement& b) {
    return a.slides == b.slides && std::equal(a.refine.begin(), a.refine.end(), b.refine.begin(), b.refine.end(), [](const GmshRefinement& x, const GmshRefinement& y) {
        return x.lo == y.lo && x.hi == y.hi;
    });
}
Placement placementOf(const MachineCase& c, int step) {
    Placement p;
    for (const LinearSlide& s : c.tet.slides) p.slides.push_back(linearOffset(c, s, step));
    for (size_t k = 0; k < c.tet.refine.size(); ++k) p.refine.push_back(refineBox(c, k, step));
    return p;
}
GmshMachineSpec specOf(const MachineCase& c, const GmshMachineSpec& common, const Placement& p) {
    GmshMachineSpec spec = common;
    spec.refine = p.refine;
    for (size_t k = 0; k < p.slides.size(); ++k)
        for (GmshPart& part : spec.parts)
            if (std::find(c.tet.slides[k].parts.begin(), c.tet.slides[k].parts.end(), part.name) != c.tet.slides[k].parts.end()) part.offset = p.slides[k];
    return spec;
}

// The air of every step: round the solids wherever they go.
void fixAir(GmshMachineSpec& spec, const std::vector<std::vector<GmshSolid>>& steps) {
    Vec lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    double extent = 0, radius = 0;
    for (const auto& solids : steps)
        for (const GmshSolid& s : solids) {
            for (size_t i = 0; i < 3; ++i) {
                lo[i] = std::min(lo[i], s.lo[i]);
                hi[i] = std::max(hi[i], s.hi[i]);
            }
            radius = std::max({radius, s.vertexR1, std::abs(s.lo[0]), std::abs(s.hi[0]), std::abs(s.lo[1]), std::abs(s.hi[1])});
        }
    for (size_t i = 0; i < 3; ++i) extent = std::max(extent, hi[i] - lo[i]);
    if (spec.sector > 0) extent = std::max(extent, 2 * radius); // the whole machine's
    const auto side = [](double& at, double otherwise) {
        if (std::isnan(at)) at = otherwise;
    };
    const double pad = spec.padding > 0 ? spec.padding : extent;
    if (spec.airBox) {
        side(spec.airX0, lo[0] - pad);
        side(spec.airX1, hi[0] + pad);
        side(spec.airY0, lo[1] - pad);
        side(spec.airY1, hi[1] + pad);
    }
    if (spec.sector > 0 && !(spec.airRadius > 0)) spec.airRadius = radius + pad;
    side(spec.airZ0, lo[2] - pad);
    side(spec.airZ1, hi[2] + pad);
}

// The coils' positive senses, as the first step has them. The automatic sense depends on where a coil lies (its outward
// radius) and, for one centred on the z axis, on the mesh: found anew on a later step's mesh it could turn round, and the
// current with it.
class CoilSenses {
public:
    void keep(TetParts& p, const std::vector<Vec>& offset) {
        const bool first = coils_.empty();
        if (first) coils_.resize(p.coils.size());
        for (size_t mi = 0; mi < p.coils.size(); ++mi)
            for (TetCoil& coil : p.coils[mi]) {
                Conductor& cd = coil.conductor;
                Vec at = cd.centroid; // in the part as it was drawn
                for (size_t i = 0; i < 3; ++i) at[i] -= offset[mi][i];
                if (first) {
                    coils_[mi].push_back({at, cd.sense});
                    continue;
                }
                // the same conductor: the nearest one of the material (their order follows the mesh)
                const Coil* same = nullptr;
                double nearest = INFINITY;
                for (const Coil& c : coils_[mi]) {
                    const double d = std::hypot(at[0] - c.centroid[0], at[1] - c.centroid[1], at[2] - c.centroid[2]);
                    if (d < nearest) {
                        nearest = d;
                        same = &c;
                    }
                }
                if (!same || same->sense[0] * cd.sense[0] + same->sense[1] * cd.sense[1] + same->sense[2] * cd.sense[2] >= 0) continue;
                for (Vec& d : cd.density) d = {-d[0], -d[1], -d[2]};
                cd.sense = {-cd.sense[0], -cd.sense[1], -cd.sense[2]};
            }
    }

private:
    struct Coil {
        Vec centroid, sense;
    };
    std::vector<std::vector<Coil>> coils_; // per material
};

std::string millimetres(const Vec& v) {
    std::ostringstream s;
    s << '(' << v[0] * 1e3 << ", " << v[1] * 1e3 << ", " << v[2] * 1e3 << ") mm";
    return s.str();
}
} // namespace

int runTetSolids(const MachineCase& c, const fs::path& output, bool meshOnly, Json& report, std::ostream& log) {
    const TetCaseSpec& ts = c.tet;
    const fs::path meshDir = output / "Mesh", stepDir = meshDir / "step"; // the first step's mesh; the later ones', one after the other
    fs::create_directories(meshDir);
    const bool cad = !ts.cad.empty();
    const std::string coarsen = cad ? "coarsen the mesh (the parts' max_size, mesh_3d.sizes)" : "coarsen the mesh";
    const auto warn = [&](const std::string& text) {
        log << "warning: " << text << '\n';
        report["warnings"].push_back(text);
    };

    // where the parts are at every step, and the geometry they come from
    std::vector<Placement> placements;
    for (int step = 0; step < c.totalSteps; ++step) placements.push_back(placementOf(c, step));
    if (c.sector.count > 0)
        for (size_t step = 0; step < placements.size(); ++step)
            for (size_t k = 0; k < ts.slides.size(); ++k)
                require(placements[step].slides[k][0] == 0 && placements[step].slides[k][1] == 0,
                        "transient.slides (" + ts.slides[k].name + "): in a sector model parts move along z only (step " + std::to_string(step) + ")");
    fs::path gmsh;
    GmshMachineSpec common = ts.mesher;
    std::vector<GmshSolid> solids;
    SectorCopies copies;
    if (cad) {
        gmsh = tetGmsh(ts);
        common.geometry = tetGeometry(ts);
        solids = tetCaseSolids(c, gmsh, common, meshDir, true, copies, log, warn);
        // without positions of its own the air is the same at every step; so is the size of parts that give none
        std::vector<std::vector<GmshSolid>> places;
        for (const Placement& p : placements) places.push_back(movedSolids(specOf(c, common, p), solids));
        fixAir(common, places);
        if (!(common.maxSize > 0)) common.maxSize = 5 * partSize(common, solids);
        for (GmshPart& p : common.parts)
            if (!(p.size > 0)) p.size = partSize(common, solids);
        const double expected = expectedTetrahedra(specOf(c, common, placements[0]), places[0]);
        log << "gmsh " << gmsh.u8string() << ": " << solids.size() << " solids; the element sizes ask for about " << std::setprecision(3) << expected
            << std::setprecision(6) << " tetrahedra\n";
        checkBeforeMeshing(c, expected, coarsen, meshOnly);
        // the later positions too: a refinement box may grow with the step
        for (size_t step = 1; step < placements.size(); ++step) {
            if (same(placements[step], placements[step - 1])) continue;
            try {
                checkBeforeMeshing(c, expectedTetrahedra(specOf(c, common, placements[step]), places[step]), coarsen, meshOnly);
            } catch (const std::exception& e) {
                throw std::runtime_error("step " + std::to_string(step) + ": " + e.what());
            }
        }
    }
    // per material where its part has gone
    const auto offsets = [&](const Placement& p) {
        std::vector<Vec> out(c.materials.size(), Vec{0, 0, 0});
        for (size_t k = 0; k < p.slides.size(); ++k)
            for (const std::string& name : ts.slides[k].parts) out[size_t(c.material(name))] = p.slides[k];
        return out;
    };

    TetParts parts;
    ForceTable forces;
    int meshes = 0;
    double meshSeconds = 0;
    size_t mostTetrahedra = 0;
    // the mesh of a step's placement with its materials
    const auto prepare = [&](int step) {
        const Placement& p = placements[size_t(step)];
        const fs::path dir = meshes == 0 ? meshDir : stepDir;
        const auto t0 = Clock::now();
        TetMesh mesh;
        bool netgen = false;
        if (cad) {
            try {
                netgen = meshMachine(gmsh, specOf(c, common, p), solids, dir, dir / "machine.msh");
            } catch (const std::exception& e) {
                throw std::runtime_error("step " + std::to_string(step) + ": " + e.what());
            }
            mesh = readGmsh(dir / "machine.msh");
        } else {
            mesh = readGmsh(ts.msh);
        }
        setCaseSector(c, mesh);
        const CaseGroups groups = caseGroups(c, mesh);
        parts = tetParts(c, still(std::move(mesh)), groups);
        parts.copies = copies;
        const TetMesh& m = parts.mesh();
        const double seconds = since(t0);
        meshSeconds += seconds;
        mostTetrahedra = std::max(mostTetrahedra, m.tetrahedra());
        log << "mesh: " << m.nodes.size() << " nodes, " << m.tetrahedra() << " tetrahedra, " << m.edges.size() << " edges (" << seconds << " s)\n";
        if (meshes++ > 0) return;
        // the first mesh stands for all of them in the report
        if (cad && ts.mesher.optimizeNetgen && !netgen)
            warn("mesh_3d.sizes.netgen: this gmsh was built without the Netgen optimiser (as the packages of Debian and Ubuntu are); the mesh was "
                 "not optimised, so its worst elements are poorer. The builds from gmsh.info have it");
        Json r = tetMeshReport(c, parts, cad ? "give thin parts and gaps smaller elements (max_size, mesh_3d.sizes.refine)" : "", warn);
        if (cad) {
            r["gmsh"] = gmsh.u8string();
            r["netgen"] = netgen;
            r["solids"] = solids.size();
            r["gmsh_seconds"] = seconds;
            r["file"] = "Mesh/machine.msh";
        } else {
            r["file"] = ".inputs/" + ts.msh.filename().u8string(); // the snapshot's copy
        }
        std::vector<double> material(parts.material.begin(), parts.material.end());
        writeTetVtu(meshDir / "mesh.vtu", m, {}, {{"material", &material}});
        writeJson(meshDir / "mesh_check.json", r);
        report["mesh"] = r;
    };
    prepare(0);
    const size_t warnings = report["warnings"].size();
    checkTetMemory(c, parts, coarsen, meshOnly, report, log);
    bool memoryWarned = report["warnings"].size() > warnings;
    checkCopies(c, parts, warn, offsets(placements[0]));
    size_t mostEdges = parts.mesh().edges.size();
    // a later mesh larger than those before it: the report keeps the largest one's estimate and the first warning
    const auto checkLarger = [&](int step) {
        if (parts.mesh().edges.size() <= mostEdges) return;
        mostEdges = parts.mesh().edges.size();
        Json larger;
        try {
            checkTetMemory(c, parts, coarsen, false, larger, log);
        } catch (const std::exception& e) {
            throw std::runtime_error("step " + std::to_string(step) + ": " + e.what());
        }
        report["estimate"] = larger["estimate"];
        if (larger.contains("warnings") && !memoryWarned) {
            memoryWarned = true;
            report["warnings"].push_back("step " + std::to_string(step) + ": " + larger["warnings"][0].get<std::string>());
        }
    };
    Json moving = Json::array();
    for (size_t k = 0; k < ts.slides.size(); ++k)
        moving.push_back({{"name", ts.slides[k].name}, {"parts", ts.slides[k].parts}, {"first_m", placements.front().slides[k]}, {"last_m", placements.back().slides[k]}});
    report["motion"] = {{"kind", ts.slides.empty() ? "none" : "linear"}, {"slides", moving}};
    if (meshOnly) {
        // the other steps' positions: whether the parts overlap or leave the air anywhere
        int checked = 1;
        for (int step = 1; cad && step < c.totalSteps; ++step) {
            if (same(placements[size_t(step)], placements[size_t(step) - 1])) continue;
            try {
                checkMachineGeometry(gmsh, specOf(c, common, placements[size_t(step)]), solids, stepDir);
            } catch (const std::exception& e) {
                throw std::runtime_error("step " + std::to_string(step) + ": " + e.what());
            }
            ++checked;
        }
        if (checked > 1) {
            log << checked << " positions: the parts lie in the air and do not overlap\n";
            fs::remove_all(stepDir);
        }
        report["motion"]["positions_checked"] = checked;
        return 0;
    }

    // coils, laws and bodies of the mesh
    CoilSenses senses;
    const auto complete = [&](int step, std::ostream& out) {
        const Json coils = findTetCoils(c, parts, out);
        if (step == 0 && !coils.is_null()) report["coils"] = coils;
        const std::vector<Vec> moved = offsets(placements[size_t(step)]);
        senses.keep(parts, moved);
        setTetLaws(c, parts, moved);
        setTetBodies(c, parts, forces, warn);
    };
    complete(0, log);
    if (forces.any()) forces.open(output);
    fs::create_directories(output / "Steps");
    std::ofstream steps = csvFile(output / "Steps" / "steps.csv");
    steps << "step,coenergy_J,energy_J,converged,newton_iterations,cg_iterations,residual,preconditioner_builds,seconds,step_splits";
    for (const LinearSlide& s : ts.slides) steps << ',' << s.name << "_x_m," << s.name << "_y_m," << s.name << "_z_m";
    steps << '\n';
    TetLinkages linkages;
    linkages.open(c, parts, output);
    if (c.fields) fs::create_directories(output / "Fields");
    // the iron loss of the first mesh's tetrahedra. On the meshes of other positions they are points that moved with their
    // parts (TetFluxSampler); then also on the first mesh, or the way of taking the flux density would change with the step
    CaseIronLoss ironLoss;
    TetMesh firstMesh;
    std::vector<int> firstMaterial;
    std::vector<Vec> sheets; // the normal of laminated iron
    const std::vector<Vec> firstOffset = offsets(placements[0]);
    bool remeshed = false;
    for (const Placement& p : placements) remeshed = remeshed || !same(p, placements[0]);
    if (c.ironLoss) {
        ironLoss.open(c, parts.material, [&](size_t t) { return parts.mesh().volume(t); }, log, parts.count(), [&](size_t t) {
            const auto it = parts.copies.find(parts.mesh().tetEntity[t]);
            return it == parts.copies.end() ? nullptr : &it->second;
        });
        firstMesh = parts.mesh();
        firstMaterial = parts.material;
        sheets = parts.model.laminationNormal;
    }

    const MagnetoOptions linear = tetLinearOptions(c);
    const NewtonOptions newton = tetNewtonOptions(c);
    const int count = parts.count(); // a sector model's results are the whole machine's
    std::set<std::string> copyCurrents; // the materials checkCopyCurrents has named
    int converged = 0, splitSteps = 0, maxNewton = 0, maxCg = 0;
    double maxResidual = 0;
    std::vector<double> previous; // the last converged solution on this mesh, and its currents
    MachineState previousState;
    TetModel mk;
    TetResult r;
    const auto solveState = [&](const MachineState& state) {
        mk = parts.model;
        mk.mesh = &parts.mesh();
        mk.magnetization = parts.magnetization;
        setTetCurrents(parts, state.phaseCurrentDensity, 0, mk);
        if (c.warmStart && !previous.empty()) mk.initial = &previous;
        r = solveTet(mk, linear, newton);
        mk.initial = nullptr;
        if (r.converged) {
            previous = r.a;
            previousState = state;
        }
    };
    for (int step = 0; step < c.totalSteps; ++step) {
        const auto stepStart = Clock::now();
        if (step > 0 && !same(placements[size_t(step)], placements[size_t(step) - 1])) {
            previous.clear();
            prepare(step);
            checkLarger(step);
            std::ostringstream quiet; // the same conductors as at the first step
            complete(step, quiet);
        }
        const MachineState state{0, tetCurrents(c, parts, step, 0)};
        checkCopyCurrents(c, parts, step, state.phaseCurrentDensity, copyCurrents, warn);
        solveState(state);
        int splits = 0;
        if (!r.converged && c.warmStart && parts.nonlinear && !previous.empty()) {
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
        converged += r.converged ? 1 : 0;
        maxNewton = std::max(maxNewton, r.newtonIterations);
        maxCg = std::max(maxCg, r.iterations);
        const double residual = parts.nonlinear ? r.nonlinearResidual : r.relativeResidual;
        maxResidual = std::max(maxResidual, residual);
        const double seconds = since(stepStart);
        steps << step << ',' << count * r.coenergy << ',' << count * r.energy << ',' << (r.converged ? 1 : 0) << ',' << r.newtonIterations << ',' << r.iterations << ',' << residual << ','
              << r.preconditionerBuilds << ',' << seconds << ',' << splits;
        for (const Vec& d : placements[size_t(step)].slides) steps << ',' << d[0] << ',' << d[1] << ',' << d[2];
        steps << '\n' << std::flush;
        if (!parts.body.empty()) forces.write(step, 0, machineForces(parts, tetBodyForces(mk, r.B, parts.body, parts.kind, int(forces.names.size()))));
        linkages.write(c, parts, step, state.phaseCurrentDensity, r.linkage);
        if (ironLoss.records(step)) {
            if (!remeshed) {
                ironLoss.record(step, [&](size_t t, Vec& b, Vec& normal) {
                    b = r.B[t];
                    if (!sheets.empty()) normal = sheets[t];
                    return true;
                });
            } else {
                std::vector<uint8_t> wanted(c.materials.size());
                for (size_t mi = 0; mi < wanted.size(); ++mi) wanted[mi] = c.materials[mi].loss.has_value();
                const TetFluxSampler sampler(parts.mesh(), parts.material, wanted, r.B);
                const std::vector<Vec> offset = offsets(placements[size_t(step)]);
                ironLoss.record(step, [&](size_t t, Vec& b, Vec& normal) {
                    const size_t mi = size_t(firstMaterial[t]);
                    if (!sheets.empty()) normal = sheets[t];
                    Vec at = firstMesh.centroid(t);
                    for (size_t i = 0; i < 3; ++i) at[i] += offset[mi][i] - firstOffset[mi][i];
                    return sampler.at(at, int(mi), b);
                });
            }
        }
        if (c.fields && step % c.fieldEvery == 0) writeTetFields(c, parts, output, step, parts.mesh(), mk, r);
        log << "step " << step + 1 << "/" << c.totalSteps << ": ";
        for (size_t k = 0; k < ts.slides.size(); ++k) log << ts.slides[k].name << " at " << millimetres(placements[size_t(step)].slides[k]) << ", ";
        log << "co-energy " << count * r.coenergy << " J" << (r.converged ? "" : " NOT converged") << (splits ? ", step halved " + std::to_string(splits) + "x" : "") << ", "
            << (parts.nonlinear ? "Newton " + std::to_string(r.newtonIterations) + ", " : "") << "CG " << r.iterations << ", " << seconds << " s\n";
    }
    ironLoss.finish(output, report, log, [&](const fs::path& file, const CaseIronLoss::Densities& densities) {
        writeTetLosses(firstMaterial, firstMesh, file, densities);
    });
    std::error_code ec;
    fs::remove_all(stepDir, ec); // the last step's mesh: every step's field file has its own
    if (meshes > 1) report["motion"].update({{"meshes", meshes}, {"mesh_seconds", meshSeconds}, {"most_tetrahedra", mostTetrahedra}});
    if (!parts.body.empty()) report["forces"] = forces.report();
    const bool all = converged == c.totalSteps;
    report["solver"] = {{"nonlinear", parts.nonlinear}, {"converged", all}, {"max_newton_iterations", maxNewton}, {"max_cg_iterations", maxCg}, {"max_residual", maxResidual}};
    report["steps"] = {{"total", c.totalSteps}, {"solved", c.totalSteps}, {"converged", converged}, {"split", splitSteps}, {"details", "Steps/steps.csv"}};
    return all ? 0 : 2;
}
} // namespace omfdm::d3
