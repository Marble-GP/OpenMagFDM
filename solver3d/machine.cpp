#include "machine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMu0 = 4e-7 * kPi;

// rho with next - last = rho (last - before) when the three states lie on a line: equal rotor step increments in the
// same direction (rho = the ratio of the step increments, at most 1), or the same position and current changes in
// proportion (least squares, accepted when the misfit is small); else 0 (no extrapolation).
double extrapolationRatio(const MachineState& before, const MachineState& last, const MachineState& next) {
    if (before.phaseCurrentDensity.size() != last.phaseCurrentDensity.size() || last.phaseCurrentDensity.size() != next.phaseCurrentDensity.size())
        return 0;
    const int d0 = last.steps - before.steps, d1 = next.steps - last.steps;
    if (d0 != 0 || d1 != 0) {
        if (d0 == 0 || d1 == 0 || (d0 > 0) != (d1 > 0)) return 0;
        const double rho = double(d1) / d0;
        return rho <= 1 ? rho : 0;
    }
    double dd = 0, dn = 0, nn = 0;
    for (size_t k = 0; k < last.phaseCurrentDensity.size(); ++k) {
        const double a = last.phaseCurrentDensity[k] - before.phaseCurrentDensity[k], b = next.phaseCurrentDensity[k] - last.phaseCurrentDensity[k];
        dd += a * a;
        dn += a * b;
        nn += b * b;
    }
    if (!(dd > 0) || !(nn > 0)) return 0;
    const double rho = dn / dd, misfit = nn - rho * dn; // |b - rho a|^2
    return rho > 0 && rho <= 1 && misfit <= 1e-2 * nn ? rho : 0;
}
} // namespace

LaminatedLaw laminatedLaw(const MachineMaterial& m) {
    LaminatedLaw law;
    if (m.stackingFactor == 1) return law;
    require(m.stackingFactor > 0 && m.stackingFactor < 1, "Stacking factor must be in (0, 1]");
    require(m.br == 0 && !m.magnetization && m.phase < 0, "Only soft iron can be laminated (not magnets or coils)");
    const double kf = m.stackingFactor;
    if (m.bh) {
        // the laws at the table points: in-plane B -> kf B + (1 - kf) mu0 H, axial H -> kf H + (1 - kf) B / mu0;
        // both keep the slope 1/mu0 above the table
        std::vector<double> H = m.bh->tableH(), B = m.bh->tableB(), Hx(H.size()), Bp(B.size());
        for (size_t i = 0; i < H.size(); ++i) {
            Bp[i] = m.laminateInPlane ? kf * B[i] + (1 - kf) * kMu0 * H[i] : B[i];
            Hx[i] = kf * H[i] + (1 - kf) * B[i] / kMu0;
        }
        law.inPlane = m.laminateInPlane ? std::make_shared<const BHCurve>(H, Bp, m.bh->interpolation()) : m.bh;
        law.normal = std::make_shared<const BHCurve>(Hx, B, m.bh->interpolation());
    } else {
        law.nuInPlane = m.laminateInPlane ? 1 / (kMu0 * (kf * m.mur + 1 - kf)) : 1 / (kMu0 * m.mur);
        law.nuNormal = (kf / m.mur + 1 - kf) / kMu0;
    }
    return law;
}

BandTorque arkkioTorque(const PrismMesh& mesh, const std::vector<double>& a, const SectionMesh& sm) {
    const BandSpec& band = sm.band;
    // the torque on everything inside the band; an outer rotor takes the reaction
    const double width = band.rOuter - band.rInner, sign = band.outerRotor ? -1 : 1;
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
                               const double dT = sign * w * r * Br * Bt / (kMu0 * width);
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
    require(model_.stepSplits >= 0 && model_.stepSplits <= 10, "Machine model: stepSplits in [0, 10]");
    {
        auto none = std::make_shared<Solved>();
        none->mesh = std::make_shared<const PrismMesh>();
        none->field = std::make_shared<const PrismResult>();
        last_ = std::move(none);
    }
    const SectionMesh& sm = *model_.section;
    if (sm.sector.count > 0) {
        require(model_.coilEnds != MachineModel::CoilEnds::Ring, "End rings are not available for sector models");
        require(!model_.extrapolate && !model_.spreadBandTurn, "Sector models: the warm start neither extrapolates nor spreads the turn");
    }
    require(!(sm.band.outerRotor && model_.spreadBandTurn), "An outer rotor: the warm start does not spread the turn");
    require(model_.levels.size() >= 2, "Machine model needs at least one z layer");
    for (size_t i = 1; i < model_.levels.size(); ++i) require(model_.levels[i] > model_.levels[i - 1], "z levels must increase");
    int faces = 0;
    for (int r : sm.mesh.region) faces = std::max(faces, r + 1);
    require(model_.materials.size() >= size_t(faces), "Machine model: a material for every face of the section");
    const size_t M = model_.materials.size();
    require(model_.bodies >= 0, "Machine model: negative body count");
    if (model_.bodies > 0) {
        require(model_.faceBody.size() == M, "Machine model: a body (or -1) for every face");
        for (int b : model_.faceBody) require(b >= -1 && b < model_.bodies, "Machine model: face body out of range");
    }
    inPlane_.assign(M, nullptr);
    axial_.assign(M, nullptr);
    nuInPlane_.assign(M, 0.0);
    nuAxial_.assign(M, 0.0);
    for (size_t k = 0; k < M; ++k) {
        const MachineMaterial& m = model_.materials[k];
        require(m.mur > 0 && std::isfinite(m.mur), "Relative permeability must be positive");
        require(m.turns > 0 && std::isfinite(m.turns), "Coil turns must be positive");
        require(m.z0 < m.z1, "Material z range needs z0 < z1"); // NaN too; otherwise the part would silently be air
        require(m.stackingFactor > 0 && m.stackingFactor <= 1, "Stacking factor must be in (0, 1]");
        if (m.stackingFactor == 1) continue;
        const LaminatedLaw law = laminatedLaw(m);
        inPlane_[k] = law.inPlane;
        axial_[k] = law.normal;
        nuInPlane_[k] = law.nuInPlane;
        nuAxial_[k] = law.nuNormal;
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
    // a coil side cut by a sector's sides would be two sides (each with its own mean A_z for the flux linkage)
    if (sm.sector.count > 0 && !coilFaces_.empty()) {
        std::vector<uint8_t> onSide(sm.mesh.nodes.size(), 0);
        for (const auto& pr : sm.mesh.periodic.pairs) onSide[size_t(pr[0])] = onSide[size_t(pr[1])] = 1;
        for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
            const int f = sm.mesh.region[t];
            if (f == sm.bandFace || model_.materials[size_t(f)].phase < 0) continue;
            for (int v : sm.mesh.triangles[t])
                require(!onSide[size_t(v)], "A coil side touches the sector's sides: start the sector between coils");
        }
    }
    require(model_.coilOverhang >= 0 && std::isfinite(model_.coilOverhang), "Coil overhang must be >= 0");
    if (model_.coilEnds == MachineModel::CoilEnds::Ring && !coilFaces_.empty()) setupRings();
}

void QuasiStaticMachine::setupRings() {
    const SectionMesh& sm = *model_.section;
    const auto& nodes = sm.mesh.nodes;
    const auto& tris = sm.mesh.triangles;
    require(model_.ringLength > 0 && std::isfinite(model_.ringLength), "End ring length must be positive");
    // the coil sides' common z range (part ends agree only to rounding)
    const double z0 = model_.materials[size_t(coilFaces_[0])].z0, z1 = model_.materials[size_t(coilFaces_[0])].z1;
    require(std::isfinite(z0) && std::isfinite(z1), "End rings need coil sides with a finite z range");
    const double tol = 1e-9 * (z1 - z0);
    for (int f : coilFaces_)
        require(std::abs(model_.materials[size_t(f)].z0 - z0) <= tol && std::abs(model_.materials[size_t(f)].z1 - z1) <= tol,
                "End rings need every coil side with the same z range");
    // ring layers: centroid in [z1 + overhang, z1 + overhang + length] (top) and the mirror range below z0
    const double ov = model_.coilOverhang, len = model_.ringLength;
    const size_t L = model_.levels.size() - 1;
    ringScale_.assign(L, 0.0);
    double top = 0, bottom = 0;
    for (size_t l = 0; l < L; ++l) {
        const double zc = .5 * (model_.levels[l] + model_.levels[l + 1]), h = model_.levels[l + 1] - model_.levels[l];
        // >= / <=: a layer whose middle is exactly at the coil end belongs to the ring (the coil sides carry only
        // zc < z1 + ov), else neither would take it and the sides would end a layer short of their ring
        if (zc >= z1 + ov && zc < z1 + ov + len) { ringScale_[l] = 1; top += h; }
        if (zc <= z0 - ov && zc > z0 - ov - len) { ringScale_[l] = -1; bottom += h; }
    }
    require(top > 0 && bottom > 0, "End rings: no z layer inside a ring (add levels or air layers past the coil ends)");
    for (double& v : ringScale_) v = v > 0 ? v / top : v < 0 ? v / bottom : 0;

    // the annulus: the radii the coil sections span
    double rIn = std::numeric_limits<double>::infinity(), rOut = 0;
    std::vector<int> sideOf(model_.materials.size(), -1);
    for (size_t k = 0; k < coilFaces_.size(); ++k) sideOf[size_t(coilFaces_[k])] = int(k);
    const auto centroid = [&](size_t t) {
        std::array<double, 2> c{0, 0};
        for (int i = 0; i < 3; ++i)
            for (int a = 0; a < 2; ++a) c[size_t(a)] += nodes[size_t(tris[t][size_t(i)])][size_t(a)] / 3;
        return c;
    };
    const auto area = [&](size_t t) {
        const auto &p0 = nodes[size_t(tris[t][0])], &p1 = nodes[size_t(tris[t][1])], &p2 = nodes[size_t(tris[t][2])];
        return .5 * std::abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]));
    };
    const auto angle = [](const std::array<double, 2>& c) {
        const double a = std::atan2(c[1], c[0]);
        return a < 0 ? a + 2 * kPi : a;
    };
    // per side: its triangles' angles (sorted) with the cumulative area fraction
    std::vector<std::vector<std::pair<double, double>>> side(coilFaces_.size());
    for (size_t t = 0; t < tris.size(); ++t) {
        const int f = sm.mesh.region[t];
        if (f == sm.bandFace || sideOf[size_t(f)] < 0) continue;
        // the ring is fixed on the stator side with the sides' angles at step 0: rotor coils would turn away from it
        require(!rotorTriangle_[t], "End rings need every coil side on the stator side of the band");
        for (int i = 0; i < 3; ++i) {
            const auto& p = nodes[size_t(tris[t][size_t(i)])];
            const double r = std::hypot(p[0], p[1]);
            rIn = std::min(rIn, r);
            rOut = std::max(rOut, r);
        }
        side[size_t(sideOf[size_t(f)])].push_back({angle(centroid(t)), area(t)});
    }
    std::vector<double> sideArea(side.size(), 0.0);
    for (size_t k = 0; k < side.size(); ++k) {
        auto& s = side[k];
        std::sort(s.begin(), s.end());
        for (auto& [a, w] : s) { sideArea[k] += w; w = sideArea[k]; } // cumulative area up to and including
    }
    std::vector<double> theta, weight;
    double ringArea = 0;
    for (size_t t = 0; t < tris.size(); ++t) {
        if (sm.mesh.region[t] == sm.bandFace || rotorTriangle_[t]) continue;
        const auto c = centroid(t);
        const double r = std::hypot(c[0], c[1]);
        if (r < rIn || r > rOut) continue;
        ringTriangles_.push_back(t);
        theta.push_back(angle(c));
        weight.push_back(area(t));
        ringArea += weight.back();
    }
    // current per unit ring length across a half plane theta = const for a uniform density over the annulus
    const double width = ringArea / (kPi * (rIn + rOut));
    const size_t R = ringTriangles_.size();
    ringCurrent_.assign(coilFaces_.size(), std::vector<double>(R, 0.0));
    for (size_t k = 0; k < side.size(); ++k) {
        const auto& s = side[k];
        if (!(sideArea[k] > 0)) continue; // a side with no section area carries no current into the ring
        std::vector<double> g(R);
        double mean = 0;
        for (size_t i = 0; i < R; ++i) {
            // area fraction of the side at angles below theta_i (a side triangle at theta_i itself counts half)
            const auto lo = std::lower_bound(s.begin(), s.end(), std::make_pair(theta[i], -1.0));
            const auto hi = std::upper_bound(s.begin(), s.end(), std::make_pair(theta[i], std::numeric_limits<double>::infinity()));
            const double below = lo == s.begin() ? 0 : std::prev(lo)->second;
            const double upto = hi == s.begin() ? 0 : std::prev(hi)->second;
            g[i] = .5 * (below + upto) / sideArea[k] - theta[i] / (2 * kPi);
            mean += weight[i] * g[i];
        }
        mean /= ringArea;
        // per unit current density the side carries sideArea [A]
        for (size_t i = 0; i < R; ++i) ringCurrent_[k][i] = sideArea[k] * (g[i] - mean) / width;
    }
}

// A step that does not converge is solved again from the last converged solution in 2, 4, ... substeps
// (MachineModel::stepSplits), each converged substep the next start; the requested state is solved last, so mesh() and
// field() are its.
MachineSolution QuasiStaticMachine::solve(const MachineState& state, bool warmStart) {
    const auto begin = std::chrono::steady_clock::now();
    MachineSolution out = solveStep(state, warmStart);
    int iterations = out.iterations, newton = out.newtonIterations, builds = out.preconditionerBuilds, splits = 0;
    const auto add = [&](const MachineSolution& r) {
        iterations += r.iterations;
        newton += r.newtonIterations;
        builds += r.preconditionerBuilds;
    };
    const auto same = [](const MachineState& x, const MachineState& y) {
        return x.steps == y.steps && x.phaseCurrentDensity == y.phaseCurrentDensity;
    };
    bool requested = true; // the last solve was the requested state
    while (!out.converged && warmStart && last_->nonlinear && start_ && splits < model_.stepSplits) {
        // the substeps from the start to the requested state, each distinct from the one before
        const MachineState from = start_->state;
        const int n = 1 << (splits + 1);
        std::vector<MachineState> sub;
        for (int i = 1; i <= n; ++i) {
            const double f = double(i) / n;
            MachineState x = state;
            if (i < n) {
                x.steps = from.steps + int(std::lround(f * (state.steps - from.steps)));
                for (size_t k = 0; k < x.phaseCurrentDensity.size(); ++k) {
                    const double j0 = k < from.phaseCurrentDensity.size() ? from.phaseCurrentDensity[k] : 0;
                    x.phaseCurrentDensity[k] = j0 + f * (state.phaseCurrentDensity[k] - j0);
                }
            }
            if (!same(x, from) && (sub.empty() || !same(x, sub.back()))) sub.push_back(std::move(x));
        }
        if (sub.size() < 2) break; // no state between the start and the requested one
        ++splits;                  // a halving counts only when its substeps are solved
        for (const MachineState& x : sub) {
            out = solveStep(x, true);
            add(out);
            requested = &x == &sub.back();
            if (!out.converged) break;
        }
    }
    if (!requested) { // a substep failed at the last halving: the requested state from the last converged one
        out = solveStep(state, true);
        add(out);
    }
    out.iterations = iterations;
    out.newtonIterations = newton;
    out.preconditionerBuilds = builds;
    out.splits = splits;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    return out;
}

QuasiStaticMachine::Fields QuasiStaticMachine::fields() const {
    Fields f;
    if (!last_->laws) return f;
    const PrismModel& pm = *last_->laws;
    const PrismMesh& m = *last_->mesh;
    const PrismResult& r = *last_->field;
    const size_t P = m.prisms();
    f.A.resize(P);
    f.H.resize(P);
    f.energyDensity.resize(P);
    f.J = pm.current;
    f.M = pm.magnetization;
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(P); ++i) {
        const size_t p = size_t(i);
        f.A[p] = prismA(m, r.a, p, 1. / 3, 1. / 3, .5);
        f.H[p] = prismH(pm, p, r.B[p]);
        f.energyDensity[p] = prismEnergyDensity(pm, p, r.B[p]);
    }
    return f;
}

MachineSolution QuasiStaticMachine::solveStep(const MachineState& state, bool warmStart) {
    const auto start = std::chrono::steady_clock::now();
    const SectionMesh& sm = *model_.section;
    // A sector turns its rotor by the steps past its last whole sector; a whole sector further is the same mesh, the
    // rotor's sources of the other sign when anti-periodic (the window sees the rotor's next pole).
    const bool sector = sm.sector.count > 0;
    const int period = sector ? sm.steps : sm.band.sectors;
    const int wholeSectors = sector ? int(std::floor(double(state.steps) / period)) : 0;
    const double phi = 2 * kPi / sm.band.sectors * state.steps;
    const double turn = sector ? 2 * kPi / sm.band.sectors * (state.steps - wholeSectors * period) : phi, c = std::cos(turn), s = std::sin(turn);
    const double rotorSign = sector && sm.sector.anti && wholeSectors % 2 != 0 ? -1 : 1;
    const double copies = sector ? sm.sector.count : 1;
    std::vector<int> base;
    PrismMesh mesh(rotatedSection(sm, state.steps, &base), model_.levels);
    MachineSolution::Times times;
    times.mesh = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    auto mark = std::chrono::steady_clock::now();
    const auto lap = [&](double& into) {
        const auto now = std::chrono::steady_clock::now();
        into += std::chrono::duration<double>(now - mark).count();
        mark = now;
    };

    // Warm start: node numbering is the same at every rotor position, so the previous unknowns carry over
    // per node pair (horizontal edges) and per node (vertical edges). Only the band edges that reach the
    // sliding circle from the rotor side change: each takes the line integral of the last solution along the shortest
    // path of old edges from one end to the other through sliding-circle nodes (bandPathStart; exact but for the flux
    // through the band cells between the path and the edge). Where the field is not z-invariant these edges carry the
    // in-plane A, and from zero Newton starts far off (IEEJ-D end model 24.8 Newton iterations per step against 7.5).
    // Optional (MachineModel, off): with two earlier solutions on a line through the new state (equal rotor step
    // increments, or a fixed position and proportional current changes) the start extrapolates,
    // a_k + rho (a_k - a_{k-1}), a_{k-1} as it was carried to the last mesh; the band spreads the turn (below).
    std::vector<double> initial;
    std::vector<uint8_t> known;
    if (warmStart && start_) {
        const Solved& st = *start_;
        const PrismMesh& prevMesh = *st.mesh;
        const std::vector<double>& prevA = st.field->a;
        std::vector<double> from = prevA;
        const double rho = model_.extrapolate && hasBefore_ ? extrapolationRatio(beforeState_, st.state, state) : 0;
        if (rho != 0)
            for (size_t e = 0; e < from.size(); ++e)
                if (beforeKnown_[e]) from[e] += rho * (from[e] - before_[e]);
        const auto& prev = prevMesh.topology.edges;
        const size_t Ep = prev.size(), E = mesh.topology.edges.size(), N = mesh.sectionNodes(), Np = prevMesh.sectionNodes(), levels = mesh.z.size();
        require(prevMesh.z.size() == levels && st.base.size() == Np, "Machine mesh changed between steps");
        // the last mesh's node for every node: the same node of the section mesh (a full model numbers its nodes alike at
        // every position; a sector keeps the rotor's sliding nodes that passed its copy side, as many as it has turned)
        std::vector<int> prevNode(N, -1);
        {
            std::vector<int> at(sm.mesh.nodes.size(), -1);
            for (size_t n = 0; n < Np; ++n) at[size_t(st.base[n])] = int(n);
            for (size_t n = 0; n < N; ++n) prevNode[n] = at[size_t(base[n])];
        }
        // an odd number of whole sectors turned (anti-periodic): the rotor side's values change sign
        if (sector && sm.sector.anti && (wholeSectors - st.wholeSectors) % 2 != 0) {
            const auto rotorNode = [&](int n) { return sm.rotorSide[size_t(st.base[size_t(n)])] != 0; };
            for (size_t e = 0; e < Ep; ++e)
                if (rotorNode(prev[e][0]) && rotorNode(prev[e][1]))
                    for (size_t l = 0; l < levels; ++l) from[l * Ep + e] = -from[l * Ep + e];
            const size_t Hp = prevMesh.horizontalEdges();
            for (size_t l = 0; l < prevMesh.layers(); ++l)
                for (size_t n = 0; n < Np; ++n)
                    if (rotorNode(int(n))) from[Hp + l * Np + n] = -from[Hp + l * Np + n];
        }
        std::unordered_map<uint64_t, size_t> index;
        index.reserve(Ep * 2);
        for (size_t e = 0; e < Ep; ++e) index[(uint64_t(prev[e][0]) << 32) | uint32_t(prev[e][1])] = e;
        initial.assign(mesh.edges(), 0.0);
        known.assign(mesh.edges(), 0);
        // the last solution itself carried over, for the next extrapolation
        std::vector<double> carried(mesh.edges(), 0.0);
        for (size_t e = 0; e < E; ++e) {
            const auto& ab = mesh.topology.edges[e];
            const int pa = prevNode[size_t(ab[0])], pb = prevNode[size_t(ab[1])];
            if (pa < 0 || pb < 0) continue;
            double sign = 1; // the old edge may run the other way (a sector's renumbered nodes)
            auto it = index.find((uint64_t(pa) << 32) | uint32_t(pb));
            if (it == index.end()) {
                it = index.find((uint64_t(pb) << 32) | uint32_t(pa));
                sign = -1;
            }
            if (it == index.end()) continue;
            for (size_t l = 0; l < levels; ++l) {
                initial[l * E + e] = sign * from[l * Ep + it->second];
                carried[l * E + e] = sign * prevA[l * Ep + it->second];
                known[l * E + e] = 1;
            }
        }
        // new band edges: path through old edges, intermediate nodes on the sliding circle
        const auto& slide = sm.mesh.nodes[size_t(sm.slideStator[0])];
        const double rSlide = std::hypot(slide[0], slide[1]);
        std::vector<uint8_t> onCircle(Np, 0);
        for (size_t n = 0; n < Np; ++n)
            onCircle[n] = !sm.rotorSide.empty() && std::abs(std::hypot(prevMesh.section.nodes[n][0], prevMesh.section.nodes[n][1]) - rSlide) < 1e-9 * rSlide;
        std::vector<std::vector<std::pair<int, size_t>>> adjacent(model_.bandPathStart ? Np : 0);
        for (size_t e = 0; e < (model_.bandPathStart ? Ep : 0); ++e) {
            adjacent[size_t(prev[e][0])].push_back({prev[e][1], e});
            adjacent[size_t(prev[e][1])].push_back({prev[e][0], e});
        }
        std::vector<int> parent(Np, -1);
        std::vector<size_t> parentEdge(Np, 0), visited;
        for (size_t e = 0; e < E; ++e) {
            if (known[e] || !model_.bandPathStart) continue;
            const int a = prevNode[size_t(mesh.topology.edges[e][0])], b = prevNode[size_t(mesh.topology.edges[e][1])];
            if (a < 0 || b < 0) continue; // a node new to the mesh (a sector's rotor sliding node)
            std::deque<int> queue{a};
            parent[size_t(a)] = a;
            visited.assign(1, size_t(a));
            bool found = false;
            while (!queue.empty() && !found && visited.size() < 4096) {
                const int x = queue.front();
                queue.pop_front();
                for (const auto& [y, pe] : adjacent[size_t(x)]) {
                    if (parent[size_t(y)] >= 0) continue;
                    parent[size_t(y)] = x;
                    parentEdge[size_t(y)] = pe;
                    visited.push_back(size_t(y));
                    if (y == b) { found = true; break; }
                    if (onCircle[size_t(y)]) queue.push_back(y);
                }
            }
            if (found)
                for (int y = b; y != a; y = parent[size_t(y)]) {
                    const size_t pe = parentEdge[size_t(y)];
                    const double sign = prev[pe][1] == y ? 1 : -1; // old edge points to y: it runs along the path a -> b
                    for (size_t l = 0; l < levels; ++l) {
                        initial[l * E + e] += sign * from[l * Ep + pe];
                        carried[l * E + e] += sign * prevA[l * Ep + pe];
                    }
                }
            for (size_t v : visited) parent[v] = -1;
            if (found)
                for (size_t l = 0; l < levels; ++l) known[l * E + e] = 1;
        }
        const size_t H = mesh.horizontalEdges(), Hp = prevMesh.horizontalEdges();
        for (size_t l = 0; l < mesh.layers(); ++l)
            for (size_t n = 0; n < N; ++n) {
                if (prevNode[n] < 0) continue;
                const size_t k = l * N + n, kp = l * Np + size_t(prevNode[n]);
                initial[H + k] = from[Hp + kp];
                carried[H + k] = prevA[Hp + kp];
                known[H + k] = 1;
            }
        // Band nodes: carried per node, the rotor side has turned by dphi against the stator side and the whole turn
        // sits in the one cell layer next to the sliding circle, a tangential shift of r dphi across it (most of the
        // first residual). Spread it linearly over the band: A_z of a band node at radius r is the last solution on
        // its circle at the angle turned back by dphi (rOuter - r) / (rOuter - rInner), interpolated linearly.
        const double dphi = 2 * kPi / sm.band.sectors * (state.steps - st.state.steps);
        if (model_.spreadBandTurn && dphi != 0 && sm.band.rOuter > sm.band.rInner) {
            const double r0 = sm.band.rInner, r1 = sm.band.rOuter, tol = 1e-9 * r1;
            std::vector<uint8_t> inBand(N, 0);
            for (size_t t = 0; t < mesh.sectionTriangles(); ++t)
                if (mesh.section.region[t] == sm.bandFace)
                    for (int v : mesh.section.triangles[t]) inBand[size_t(v)] = 1;
            std::vector<std::pair<double, size_t>> byRadius;
            for (size_t n = 0; n < N; ++n)
                if (inBand[n]) byRadius.push_back({std::hypot(mesh.section.nodes[n][0], mesh.section.nodes[n][1]), n});
            std::sort(byRadius.begin(), byRadius.end());
            for (size_t i = 0; i < byRadius.size();) {
                size_t j = i;
                while (j < byRadius.size() && byRadius[j].first - byRadius[i].first < tol) ++j;
                // one circle: old angles, sorted
                std::vector<std::pair<double, size_t>> old;
                for (size_t k = i; k < j; ++k) {
                    const auto& q = prevMesh.section.nodes[byRadius[k].second];
                    old.push_back({std::atan2(q[1], q[0]), byRadius[k].second});
                }
                std::sort(old.begin(), old.end());
                const double r = byRadius[i].first, turn = dphi * std::clamp((r1 - r) / (r1 - r0), 0.0, 1.0);
                for (size_t k = i; k < j && old.size() > 1; ++k) {
                    const size_t n = byRadius[k].second;
                    double at = std::atan2(mesh.section.nodes[n][1], mesh.section.nodes[n][0]) - turn;
                    at -= 2 * kPi * std::floor((at - old.front().first) / (2 * kPi)); // in [first, first + 2 pi)
                    at = std::max(at, old.front().first); // rounding near first + 2 pi may land just below first
                    size_t hi = size_t(std::upper_bound(old.begin(), old.end(), std::make_pair(at, SIZE_MAX)) - old.begin());
                    const size_t lo = hi - 1;
                    const double aHi = hi < old.size() ? old[hi].first : old.front().first + 2 * kPi;
                    if (hi == old.size()) hi = 0;
                    const double w = (at - old[lo].first) / (aHi - old[lo].first);
                    for (size_t l = 0; l < mesh.layers(); ++l) {
                        const size_t a = Hp + l * N + old[lo].second, b = Hp + l * N + old[hi].second;
                        initial[H + l * N + n] = (1 - w) * from[a] + w * from[b];
                        carried[H + l * N + n] = (1 - w) * prevA[a] + w * prevA[b];
                    }
                }
                i = j;
            }
        }
        if (model_.extrapolate) {
            before_ = std::move(carried);
            beforeKnown_ = std::move(known);
            beforeState_ = st.state;
            hasBefore_ = true;
        } else {
            before_.clear();
            beforeKnown_.clear();
            hasBefore_ = false;
        }
    } else {
        hasBefore_ = false;
    }

    lap(times.warmStart);
    PrismModel pm;
    pm.mesh = &mesh;
    const size_t T = mesh.sectionTriangles(), P = mesh.prisms();
    pm.nu.assign(P, 1 / kMu0);
    pm.magnetization.assign(P, Vec{0, 0, 0});
    pm.current.assign(P, Vec{0, 0, 0});
    if (std::any_of(model_.materials.begin(), model_.materials.end(), [](const MachineMaterial& m) { return m.bh != nullptr; }))
        pm.curve.assign(P, nullptr);
    if (std::any_of(axial_.begin(), axial_.end(), [](const auto& c) { return c != nullptr; })) pm.curveZ.assign(P, nullptr);
    if (std::any_of(nuAxial_.begin(), nuAxial_.end(), [](double v) { return v > 0; })) pm.nuZ.assign(P, 0.0);
    // One winding per coil side (unit current density along +z in its prisms that carry current), and for the
    // virtual work the class of every prism: 2 the rotor, everything on the rotor side of the band (it turns
    // rigidly, so its air pockets need no weight gradient: IEEJ-D 0.38 % from Arkkio, 0.59 % with the pockets as
    // air), 1 the rest (stator-side parts and coils), 0 the band and the stator-side air.
    std::vector<int> windingOf(model_.materials.size(), -1);
    for (size_t k = 0; k < coilFaces_.size(); ++k) windingOf[size_t(coilFaces_[k])] = int(k);
    pm.windings.resize(coilFaces_.size());
    std::vector<int> forceClass(model_.virtualWork ? P : 0, 0);
    // body forces: every solid prism in a body (the faces' bodies, the others in body `bodies`), with its ContactKind
    const bool bodies = model_.bodies > 0;
    std::vector<int> prismBody(bodies ? P : 0, -1);
    std::vector<uint8_t> prismKind(bodies ? P : 0, kNonMagnetic);
    for (size_t p = 0; p < P; ++p) {
        const size_t t = p % T;
        const int f = mesh.section.region[t];
        if (f == sm.bandFace) continue;
        const MachineMaterial& m = model_.materials[size_t(f)];
        const double zc = .5 * (mesh.z[p / T] + mesh.z[p / T + 1]);
        const bool inside = zc > m.z0 && zc < m.z1;
        const bool carries = m.phase >= 0 && (model_.coilEnds == MachineModel::CoilEnds::Extended ||
                                              (zc > m.z0 - model_.coilOverhang && zc < m.z1 + model_.coilOverhang));
        if (carries) {
            require(size_t(m.phase) < state.phaseCurrentDensity.size(), "Phase current missing for a coil");
            const double side = rotorTriangle_[t] ? rotorSign : 1; // a sector's rotor coil a whole sector on
            pm.current[p] = {0, 0, side * m.phaseSign * state.phaseCurrentDensity[size_t(m.phase)]};
            Winding& w = pm.windings[size_t(windingOf[size_t(f)])];
            w.prisms.push_back(p);
            w.current.push_back({0, 0, side});
        }
        const std::array<double, 2>& m0 = magnet0_[t];
        const bool magnet = m0[0] != 0 || m0[1] != 0;
        const bool magnetised = inside && (m.mur != 1 || m.bh || magnet);
        if (model_.virtualWork && (rotorTriangle_[t] || carries || magnetised))
            forceClass[p] = rotorTriangle_[t] ? 2 : 1;
        if (bodies && (carries || magnetised)) {
            prismBody[p] = model_.faceBody[size_t(f)] >= 0 ? model_.faceBody[size_t(f)] : model_.bodies;
            // a conductor's own weak susceptibility (copper: mu_r 0.999991) makes no iron of a coil
            const bool conductor = carries && !m.bh && !magnet && std::abs(m.mur - 1) <= 1e-3;
            prismKind[p] = !magnetised || conductor ? kNonMagnetic : magnet ? kMagnet : kSoft;
        }
        if (!inside) continue;
        pm.nu[p] = 1 / (kMu0 * m.mur);
        if (m.bh) pm.curve[p] = m.bh.get();
        if (axial_[size_t(f)]) {
            pm.curve[p] = inPlane_[size_t(f)].get();
            pm.curveZ[p] = axial_[size_t(f)].get();
        } else if (nuAxial_[size_t(f)] > 0) {
            pm.nu[p] = nuInPlane_[size_t(f)];
            pm.nuZ[p] = nuAxial_[size_t(f)];
        }
        if (magnet)
            pm.magnetization[p] = rotorTriangle_[t] ? Vec{rotorSign * (c * m0[0] - s * m0[1]), rotorSign * (s * m0[0] + c * m0[1]), 0} : Vec{m0[0], m0[1], 0};
    }
    // end rings: circumferential current in the ring layers (air, stator side), from every coil side
    std::vector<size_t> ringPrisms; // per ring layer and ring triangle, layer-major
    std::vector<Vec> ringDirection;
    if (!ringTriangles_.empty())
        for (int f : coilFaces_)
            require(size_t(model_.materials[size_t(f)].phase) < state.phaseCurrentDensity.size(), "Phase current missing for a coil");
    for (size_t l = 0; l < ringScale_.size(); ++l) {
        if (ringScale_[l] == 0) continue;
        for (size_t i = 0; i < ringTriangles_.size(); ++i) {
            const size_t p = l * T + ringTriangles_[i];
            const MachineMaterial& m = model_.materials[size_t(mesh.section.region[ringTriangles_[i]])];
            const double zc = .5 * (mesh.z[l] + mesh.z[l + 1]);
            const bool magnet = magnet0_[ringTriangles_[i]][0] != 0 || magnet0_[ringTriangles_[i]][1] != 0;
            require(!(zc > m.z0 && zc < m.z1 && (m.mur != 1 || m.bh || magnet)), "End ring inside an iron or magnet part");
            const Vec x = mesh.centroid(p);
            const double r = std::hypot(x[0], x[1]);
            const Vec dir{-x[1] / r * ringScale_[l], x[0] / r * ringScale_[l], 0};
            double j = 0;
            for (size_t k = 0; k < coilFaces_.size(); ++k) {
                const MachineMaterial& mk = model_.materials[size_t(coilFaces_[k])];
                j += mk.phaseSign * state.phaseCurrentDensity[size_t(mk.phase)] * ringCurrent_[k][i];
            }
            for (int a = 0; a < 3; ++a) pm.current[p][size_t(a)] += j * dir[size_t(a)];
            ringPrisms.push_back(p);
            ringDirection.push_back(dir);
            if (model_.virtualWork) forceClass[p] = 1;
            if (bodies) prismBody[p] = model_.bodies;
        }
    }
    pm.divergentWindings = model_.coilEnds != MachineModel::CoilEnds::Extended;
    // rings: the rings are the conductors of the source projection. The ring current has no axial part where a coil
    // side ends under it, so the junction leaves a divergence (a z dipole the length of the ring); closed inside the
    // rings the coil sides keep their exact current. Closed through the whole volume it leaked deep into the stack
    // (test machine, 60 mm stack: mid-stack gap B^2 -2 %, -19 % with unit weights); closed in the sides and rings
    // it ran down the sides from ring to ring (-5 %, falling only like 1 / length). Rings alone: 0.06 %.
    if (model_.coilEnds == MachineModel::CoilEnds::Ring && model_.closeRingsInside) {
        pm.conductor.assign(P, 0);
        for (size_t p : ringPrisms) pm.conductor[p] = 1;
    }
    if (!initial.empty()) pm.initial = &initial;
    // as solvePrism decides: Newton only when some prism carries a curve (a B-H part may miss every layer)
    const auto some = [](const std::vector<const BHCurve*>& v) { return std::any_of(v.begin(), v.end(), [](const BHCurve* c) { return c != nullptr; }); };
    const bool nonlinear = some(pm.curve) || some(pm.curveZ);
    lap(times.model);
    PrismResult r = solvePrism(pm, options_, newton_);
    lap(times.solve);
    times.prism = r.times;

    MachineSolution out;
    out.steps = state.steps;
    out.angle = phi;
    // a sector's share times the sectors: the full machine
    out.torque = arkkioTorque(mesh, r.a, sm);
    if (sector) {
        out.torque.total *= copies;
        for (double& v : out.torque.perBandLayer) v *= copies;
        for (double& v : out.torque.perZLayer) v *= copies;
    }
    out.coenergy = copies * r.coenergy;
    out.energy = copies * r.energy;
    out.converged = r.converged;
    out.iterations = r.iterations;
    out.newtonIterations = r.newtonIterations;
    out.preconditionerBuilds = r.preconditionerBuilds;
    out.relativeResidual = nonlinear ? r.nonlinearResidual : r.relativeResidual;
    out.sourceDivergence = r.sourceDivergence;
    out.phaseLinkage.assign(size_t(phases_), 0.0);
    out.fluxLinkage.assign(size_t(phases_), 0.0);
    out.sideLinkage.assign(coilFaces_.size(), 0.0);
    // the rings' share of every side's linkage: int A . e_theta over each ring prism, weighted per side
    // (the solution is gauged, see the constructor, so the plain integral is the projected source's linkage)
    std::vector<double> ringPsi(coilFaces_.size(), 0.0);
    if (!ringPrisms.empty()) {
        const size_t R = ringTriangles_.size();
        std::vector<double> q(ringPrisms.size());
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(q.size()); ++i)
            q[size_t(i)] = windingLinkage(mesh, r.a, Winding{{ringPrisms[size_t(i)]}, {ringDirection[size_t(i)]}});
        for (size_t k = 0; k < coilFaces_.size(); ++k)
            for (size_t i = 0; i < q.size(); ++i) ringPsi[k] += ringCurrent_[k][i % R] * q[i];
    }
    for (size_t k = 0; k < coilFaces_.size(); ++k) {
        const MachineMaterial& m = model_.materials[size_t(coilFaces_[k])];
        const double psi = r.linkage[k] + ringPsi[k], area = faceArea_[size_t(coilFaces_[k])];
        out.sideLinkage[k] = psi;
        out.phaseLinkage[size_t(m.phase)] += m.phaseSign * psi;
        if (m.phaseSign != 0 && area > 0) out.fluxLinkage[size_t(m.phase)] += (m.phaseSign > 0 ? 1 : -1) * m.turns * psi / area;
    }
    if (sector) {
        for (double& v : out.phaseLinkage) v *= copies;
        for (double& v : out.fluxLinkage) v *= copies;
    }
    if (model_.virtualWork) out.virtualWork = partitionVirtualWork(mesh, r.a, forceClass, 1);
    if (bodies) {
        // the end planes are boundary when no iron or magnet reaches them (air layers; coil sides may run through them,
        // as Extended coils do, and keep their own end faces); an extruded model, its iron through the ends, leaves them free
        ContactVirtualWorkOptions vo;
        const size_t L = mesh.layers();
        vo.wallEnds = true;
        for (size_t t = 0; t < T && vo.wallEnds; ++t)
            vo.wallEnds = prismKind[t] == kNonMagnetic && prismKind[(L - 1) * T + t] == kNonMagnetic;
        vo.stress = [&pm](size_t p, const Vec& B, double S[3][3]) { prismStress(pm, p, B, S); };
        vo.intensity = [&pm](size_t p, const Vec& B, double nu[2]) { return prismH(pm, p, B, nu); };
        vo.current = [&pm](size_t p, const Vec&) { return pm.current[p]; };
        out.bodyForces = contactVirtualWork(mesh, r.a, prismBody, prismKind, model_.bodies + 1, vo);
    }
    if (sector) // a body and its copies in every sector: the axial parts add up, the in-plane parts cancel
        for (auto* rows : {&out.virtualWork, &out.bodyForces})
            for (BodyForce& b : *rows) {
                b.force = {0, 0, copies * b.force[2]};
                b.torque = {0, 0, copies * b.torque[2]};
                b.scale *= copies;
            }
    auto done = std::make_shared<Solved>();
    done->mesh = std::make_shared<const PrismMesh>(std::move(mesh));
    done->field = std::make_shared<const PrismResult>(std::move(r));
    {
        // the laws for fields(), on the kept mesh (the windings, the projection's conductors and the start are not needed)
        pm.mesh = done->mesh.get();
        pm.initial = nullptr;
        pm.windings = {};
        pm.conductor = {};
        done->laws = std::make_shared<const PrismModel>(std::move(pm));
    }
    done->state = state;
    done->base = std::move(base);
    done->wholeSectors = wholeSectors;
    done->nonlinear = nonlinear;
    last_ = done;
    // the next warm start: this solve when it converged or was linear (its solution does not depend on the start, and
    // the CG iterate is the best start there is), else still the last converged one (the extrapolation's earlier
    // solution is then on the wrong mesh)
    if (out.converged || !nonlinear)
        start_ = std::move(done);
    else
        hasBefore_ = false;
    lap(times.post);
    out.times = times;
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}
} // namespace omfdm::d3
