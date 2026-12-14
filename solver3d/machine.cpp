#include "machine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;
} // namespace

BandTorque arkkioTorque(const PrismMesh& mesh, const std::vector<double>& a, const SectionMesh& sm) {
    const BandSpec& band = sm.band;
    const double width = band.rOuter - band.rInner;
    const size_t T = mesh.sectionTriangles(), L = mesh.layers();
    BandTorque out;
    out.perBandLayer.assign(size_t(band.layers), 0.0);
    out.perZLayer.assign(L, 0.0);
    out.gapBrSquared.assign(L, 0.0);
    std::vector<double> volume(L, 0.0);
    forEachQuadraturePoint(mesh, a, [&](size_t p) { return mesh.section.region[p % T] == sm.bandFace; },
                           [&](size_t p, const Vec& x, double w, const Vec& B) {
                               const double r = std::hypot(x[0], x[1]), c = x[0] / r, s = x[1] / r;
                               const double Br = c * B[0] + s * B[1], Bt = -s * B[0] + c * B[1];
                               const double dT = w * r * Br * Bt / (kMu0 * width);
                               out.total += dT;
                               out.perZLayer[p / T] += dT;
                               // band layer from the triangle centroid: quadrature points on a chord of a
                               // band circle lie just inside it and would fall into the layer below
                               const Vec cp = mesh.centroid(p);
                               const double rc = std::hypot(cp[0], cp[1]);
                               const int layer = std::clamp(int((rc - band.rInner) / width * band.layers), 0, band.layers - 1);
                               out.perBandLayer[size_t(layer)] += dT * band.layers;
                               out.gapBrSquared[p / T] += w * Br * Br;
                               volume[p / T] += w;
                           });
    for (size_t l = 0; l < L; ++l)
        if (volume[l] > 0) out.gapBrSquared[l] /= volume[l];
    return out;
}

QuasiStaticMachine::QuasiStaticMachine(MachineModel model, MagnetoOptions options, NewtonOptions newton)
    : model_(std::move(model)), options_(options), newton_(newton) {
    // Warm starts carry the ungauged solution from step to step: without the gauge its null-space part
    // grows over a sweep and the iterations climb (22 -> 97 over one electrical period of IEEJ-D).
    options_.gaugeSolution = true;
    require(model_.section != nullptr, "Machine model without a section");
    const SectionMesh& sm = *model_.section;
    require(model_.levels.size() >= 2, "Machine model needs at least one z layer");
    for (size_t i = 1; i < model_.levels.size(); ++i) require(model_.levels[i] > model_.levels[i - 1], "z levels must increase");
    int faces = 0;
    for (int r : sm.mesh.region) faces = std::max(faces, r + 1);
    require(model_.materials.size() >= size_t(faces), "Machine model: a material for every face of the section");
    for (const auto& m : model_.materials) {
        require(m.mur > 0 && std::isfinite(m.mur), "Relative permeability must be positive");
        require(m.turns > 0 && std::isfinite(m.turns), "Coil turns must be positive");
    }
    rotorTriangle_.assign(sm.mesh.triangles.size(), 0);
    faceArea_.assign(model_.materials.size(), 0.0);
    for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
        const auto& v = sm.mesh.triangles[t];
        const auto &p0 = sm.mesh.nodes[size_t(v[0])], &p1 = sm.mesh.nodes[size_t(v[1])], &p2 = sm.mesh.nodes[size_t(v[2])];
        faceArea_[size_t(sm.mesh.region[t])] += .5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]));
        if (sm.mesh.region[t] == sm.bandFace) continue;
        rotorTriangle_[t] = sm.rotorSide[size_t(v[0])] && sm.rotorSide[size_t(v[1])] && sm.rotorSide[size_t(v[2])];
    }
    // magnetisation per section triangle with the rotor at angle 0 (the section's own coordinates)
    magnet0_.assign(sm.mesh.triangles.size(), {0.0, 0.0});
    for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
        const int f = sm.mesh.region[t];
        if (f == sm.bandFace) continue;
        const MachineMaterial& m = model_.materials[size_t(f)];
        if (m.magnetization) {
            const auto& v = sm.mesh.triangles[t];
            std::array<double, 2> c{0, 0};
            for (int k = 0; k < 3; ++k)
                for (int a = 0; a < 2; ++a) c[size_t(a)] += sm.mesh.nodes[size_t(v[size_t(k)])][size_t(a)] / 3;
            magnet0_[t] = m.magnetization(c);
            require(std::isfinite(magnet0_[t][0]) && std::isfinite(magnet0_[t][1]), "Magnetisation is not finite");
        } else if (m.br != 0) {
            const double m0 = m.br / (kMu0 * m.mur);
            magnet0_[t] = {m0 * std::cos(m.magnetAngle), m0 * std::sin(m.magnetAngle)};
        }
    }
    for (int f = 0; f < faces; ++f) {
        if (f == sm.bandFace || model_.materials[size_t(f)].phase < 0) continue;
        coilFaces_.push_back(f);
        phases_ = std::max(phases_, model_.materials[size_t(f)].phase + 1);
    }
}

MachineSolution QuasiStaticMachine::solve(const MachineState& state, bool warmStart) {
    const auto start = std::chrono::steady_clock::now();
    const SectionMesh& sm = *model_.section;
    const double phi = 2 * kPi / sm.band.sectors * state.steps, c = std::cos(phi), s = std::sin(phi);
    PrismMesh mesh(rotatedSection(sm, state.steps), model_.levels);

    // Warm start: node numbering is the same at every rotor position, so the previous unknowns carry over
    // per node pair (horizontal edges) and per node (vertical edges). Only the band edges that cross the
    // sliding circle change and start from zero.
    std::vector<double> initial;
    if (warmStart && solved_) {
        const auto& prev = mesh_.topology.edges;
        const size_t Ep = prev.size(), E = mesh.topology.edges.size(), N = mesh.sectionNodes(), levels = mesh.z.size();
        require(mesh_.sectionNodes() == N && mesh_.z.size() == levels, "Machine mesh changed between steps");
        std::unordered_map<uint64_t, size_t> index;
        index.reserve(Ep * 2);
        for (size_t e = 0; e < Ep; ++e) index[(uint64_t(prev[e][0]) << 32) | uint32_t(prev[e][1])] = e;
        initial.assign(mesh.edges(), 0.0);
        for (size_t e = 0; e < E; ++e) {
            const auto& ab = mesh.topology.edges[e];
            const auto it = index.find((uint64_t(ab[0]) << 32) | uint32_t(ab[1]));
            if (it == index.end()) continue;
            for (size_t l = 0; l < levels; ++l) initial[l * E + e] = field_.a[l * Ep + it->second];
        }
        const size_t H = mesh.horizontalEdges(), Hp = mesh_.horizontalEdges();
        for (size_t k = 0; k < N * mesh.layers(); ++k) initial[H + k] = field_.a[Hp + k];
    }

    PrismModel pm;
    pm.mesh = &mesh;
    const size_t T = mesh.sectionTriangles(), P = mesh.prisms();
    pm.nu.assign(P, 1 / kMu0);
    pm.magnetization.assign(P, Vec{0, 0, 0});
    pm.current.assign(P, Vec{0, 0, 0});
    if (std::any_of(model_.materials.begin(), model_.materials.end(), [](const MachineMaterial& m) { return m.bh != nullptr; }))
        pm.curve.assign(P, nullptr);
    // One winding per coil side (unit current density along +z in its prisms that carry current), and for the
    // virtual work the class of every prism: 2 the rotor, everything on the rotor side of the band (it turns
    // rigidly, so its air pockets need no weight gradient: IEEJ-D 0.38 % from Arkkio, 0.59 % with the pockets as
    // air), 1 the rest (stator-side parts and coils), 0 the band and the stator-side air.
    std::vector<int> windingOf(model_.materials.size(), -1);
    for (size_t k = 0; k < coilFaces_.size(); ++k) windingOf[size_t(coilFaces_[k])] = int(k);
    pm.windings.resize(coilFaces_.size());
    std::vector<int> forceClass(model_.virtualWork ? P : 0, 0);
    for (size_t p = 0; p < P; ++p) {
        const size_t t = p % T;
        const int f = mesh.section.region[t];
        if (f == sm.bandFace) continue;
        const MachineMaterial& m = model_.materials[size_t(f)];
        const double zc = .5 * (mesh.z[p / T] + mesh.z[p / T + 1]);
        const bool inside = zc > m.z0 && zc < m.z1;
        const bool carries = m.phase >= 0 && (inside || model_.extendCoils);
        if (carries) {
            require(size_t(m.phase) < state.phaseCurrentDensity.size(), "Phase current missing for a coil");
            pm.current[p] = {0, 0, m.phaseSign * state.phaseCurrentDensity[size_t(m.phase)]};
            Winding& w = pm.windings[size_t(windingOf[size_t(f)])];
            w.prisms.push_back(p);
            w.current.push_back({0, 0, 1});
        }
        const std::array<double, 2>& m0 = magnet0_[t];
        const bool magnet = m0[0] != 0 || m0[1] != 0;
        if (model_.virtualWork && (rotorTriangle_[t] || carries || (inside && (m.mur != 1 || m.bh || magnet))))
            forceClass[p] = rotorTriangle_[t] ? 2 : 1;
        if (!inside) continue;
        pm.nu[p] = 1 / (kMu0 * m.mur);
        if (m.bh) pm.curve[p] = m.bh.get();
        if (magnet)
            pm.magnetization[p] = rotorTriangle_[t] ? Vec{c * m0[0] - s * m0[1], s * m0[0] + c * m0[1], 0} : Vec{m0[0], m0[1], 0};
    }
    if (!initial.empty()) pm.initial = &initial;
    // as solvePrism decides: Newton only when some prism carries a curve (a B-H part may miss every layer)
    const bool nonlinear = std::any_of(pm.curve.begin(), pm.curve.end(), [](const BHCurve* c) { return c != nullptr; });
    PrismResult r = solvePrism(pm, options_, newton_);

    MachineSolution out;
    out.steps = state.steps;
    out.angle = phi;
    out.torque = arkkioTorque(mesh, r.a, sm);
    out.coenergy = r.coenergy;
    out.energy = r.energy;
    out.converged = r.converged;
    out.iterations = r.iterations;
    out.newtonIterations = r.newtonIterations;
    out.relativeResidual = nonlinear ? r.nonlinearResidual : r.relativeResidual;
    out.phaseLinkage.assign(size_t(phases_), 0.0);
    out.fluxLinkage.assign(size_t(phases_), 0.0);
    out.sideLinkage.assign(coilFaces_.size(), 0.0);
    for (size_t k = 0; k < coilFaces_.size(); ++k) {
        const MachineMaterial& m = model_.materials[size_t(coilFaces_[k])];
        const double psi = r.linkage[k], area = faceArea_[size_t(coilFaces_[k])];
        out.sideLinkage[k] = psi;
        out.phaseLinkage[size_t(m.phase)] += m.phaseSign * psi;
        if (m.phaseSign != 0 && area > 0) out.fluxLinkage[size_t(m.phase)] += (m.phaseSign > 0 ? 1 : -1) * m.turns * psi / area;
    }
    if (model_.virtualWork) out.virtualWork = partitionVirtualWork(mesh, r.a, forceClass, 1);
    mesh_ = std::move(mesh);
    field_ = std::move(r);
    solved_ = true;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
} // namespace omfdm::d3
