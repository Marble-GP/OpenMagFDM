// Air gaps of other shapes than the radial one on tetrahedra (tet_machine.h, tet_force.h). One small salient machine
// (4 poles, 4 teeth, laminated iron) is turned in the (r, z) plane about its gap: radial, conical at 45 deg and axial gap.
// Each one's torque by virtual work against the derivative of its co-energy, the two halves of the gap, the rows of the
// parts; and the three against each other: the gap lies at the same mean radius, so they differ by the curvature only
// (the difference halves in a machine of twice the radius and poles). The errors of these coarse meshes, 3 to 5 %, fall to
// 2 % with cells about half as large.
// Then a disc machine whose sliding plane runs through the axis.
#include "tet_force.h"
#include "tet_machine.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>

using namespace omfdm::d3;
namespace {
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
constexpr double pi = 3.14159265358979323846, mu0 = 4e-7 * pi, mm = 1e-3;
constexpr int kSliding = 900;
enum { kRotorIron = 1, kMagnet3 = 2, kStatorIron = 3, kAir = 4 }; // volume entities and groups

struct Model {
    MachineMesh machine;
    std::vector<Vec> magnetization, normal; // at rotor angle 0
};
struct Solved {
    double torque = 0, rotorHalf = 0, statorHalf = 0, coenergy = 0;
    std::vector<BodyForce> rows; // rotor iron, magnets, stator iron, boundary
};
Vec turn(const Vec& v, double a) { return {std::cos(a) * v[0] - std::sin(a) * v[1], std::sin(a) * v[0] + std::cos(a) * v[1], v[2]}; }

Solved solveAt(const Model& md, int steps, double rotorGap, double statorGap, bool rows) {
    const TetMesh mesh = rotatedMesh(md.machine, steps);
    const double angle = steps * md.machine.sliding.step();
    const size_t T = mesh.tetrahedra();
    TetModel model;
    model.mesh = &mesh;
    model.nu.assign(T, 1 / mu0);
    model.magnetization.assign(T, Vec{0, 0, 0});
    model.laminationNormal.assign(T, Vec{0, 0, 0});
    model.nuNormal.assign(T, 0);
    std::vector<int> body(T, -1);
    std::vector<uint8_t> kind(T, kNonMagnetic);
    for (size_t t = 0; t < T; ++t) {
        const int e = mesh.tetEntity[t];
        const double a = md.machine.rotorTet[t] ? angle : 0;
        if (e == kMagnet3) {
            model.nu[t] = 1 / (1.05 * mu0);
            model.magnetization[t] = turn(md.magnetization[t], a);
            body[t] = 1;
            kind[t] = kMagnet;
        } else if (e != kAir) {
            model.nu[t] = 1 / (900 * mu0);
            model.nuNormal[t] = 1 / (20 * mu0);
            model.laminationNormal[t] = turn(md.normal[t], a);
            body[t] = e == kRotorIron ? 0 : 2;
            kind[t] = kSoft;
        }
    }
    MagnetoOptions opt;
    opt.tolerance = 1e-9;
    const TetResult r = solveTet(model, opt);
    require(r.converged, "test: not converged");
    const std::vector<double> d = slidingDistance(md.machine);
    Solved out;
    out.torque = virtualWorkTorque(model, r.B, gapWeight(d, -statorGap, rotorGap));
    out.rotorHalf = virtualWorkTorque(model, r.B, gapWeight(d, 0, rotorGap));
    out.statorHalf = virtualWorkTorque(model, r.B, gapWeight(d, -statorGap, 0));
    out.coenergy = r.coenergy;
    if (rows) out.rows = tetBodyForces(model, r.B, body, kind, 3);
    return out;
}

// The ring machine: a grid of n (across the gap, > 0 on the stator), s (along it) and the angle, each cell split into six
// tetrahedra round its diagonal, so that every surface n = const repeats with every step. The (n, s) plane is turned by
// alpha in the (r, z) plane about the gap's middle at r = R0: r = R0 + n cos(alpha) - s sin(alpha), z = s cos(alpha) + n
// sin(alpha).
Model ringMachine(double alpha, double R0, int poles, int S) {
    const std::vector<double> ns{-7, -5.5, -4, -2.5, -1.5, -.8, -.5, -.25, 0, .25, .5, .8, 1.5, 2.5, 3.5, 5, 6.5, 8},
        ss{-7, -5, -3.8, -3.2, -3, -2.6, -1.3, 0, 1.3, 2.6, 3, 3.2, 3.8, 5, 7};
    const int nn = int(ns.size()), nl = int(ss.size());
    const double c = std::cos(alpha), si = std::sin(alpha);
    TetMesh m;
    for (int k = 0; k < S; ++k)
        for (int j = 0; j < nl; ++j)
            for (int i = 0; i < nn; ++i) {
                const double r = R0 + ns[size_t(i)] * c - ss[size_t(j)] * si, z = ss[size_t(j)] * c + ns[size_t(i)] * si, t = 2 * pi * k / S;
                m.nodes.push_back({r * std::cos(t) * mm, r * std::sin(t) * mm, z * mm});
            }
    const auto id = [&](int i, int j, int k) { return ((k % S) * nl + j) * nn + i; };
    const auto pole = [&](double t) { return int(std::floor(t * poles / (2 * pi))); }; // t in [0, 2 pi)
    const auto inPole = [&](double t) { return t * poles / (2 * pi) - pole(t); };
    for (int k = 0; k < S; ++k)
        for (int j = 0; j + 1 < nl; ++j)
            for (int i = 0; i + 1 < nn; ++i) {
                const double n = .5 * (ns[size_t(i)] + ns[size_t(i + 1)]), s = .5 * (ss[size_t(j)] + ss[size_t(j + 1)]), t = 2 * pi * (k + .5) / S;
                int e = kAir;
                if (std::abs(s) < 3) {
                    const double x = inPole(t);
                    if (n > -5.5 && n < -2.5) e = kRotorIron;
                    if (n > -2.5 && n < -.5 && x > .1 && x < .9) e = kMagnet3;
                    if (n > .5 && n < 3.5 && x > .3 && x < .7) e = kStatorIron;
                    if (n > 3.5 && n < 6.5) e = kStatorIron;
                }
                int p[3] = {0, 1, 2};
                do {
                    int at[3] = {i, j, k};
                    std::array<int, 4> tet{};
                    tet[0] = id(at[0], at[1], at[2]);
                    for (size_t q = 0; q < 3; ++q) {
                        ++at[p[q]];
                        tet[q + 1] = id(at[0], at[1], at[2]);
                    }
                    m.tets.push_back(tet);
                    m.tetEntity.push_back(e);
                } while (std::next_permutation(p, p + 3));
            }
    const int gap = int(std::find(ns.begin(), ns.end(), 0.0) - ns.begin());
    for (int k = 0; k < S; ++k)
        for (int j = 0; j + 1 < nl; ++j) {
            m.faces.push_back({id(gap, j, k), id(gap, j + 1, k), id(gap, j + 1, k + 1)});
            m.faces.push_back({id(gap, j, k), id(gap, j, k + 1), id(gap, j + 1, k + 1)});
            m.faceEntity.insert(m.faceEntity.end(), 2, kSliding);
        }
    m.surfaceGroups[kSliding] = {kSliding};
    for (int e : {kRotorIron, kMagnet3, kStatorIron, kAir}) m.volumeGroups[e] = {e};
    m.finish();
    Model out;
    out.machine = machineMesh(std::move(m), kSliding, {kRotorIron, kMagnet3});
    const TetMesh& mesh = out.machine.mesh;
    out.magnetization.resize(mesh.tetrahedra());
    out.normal.resize(mesh.tetrahedra());
    for (size_t t = 0; t < mesh.tetrahedra(); ++t) {
        const Vec x = mesh.centroid(t);
        double a = std::atan2(x[1], x[0]);
        if (a < 0) a += 2 * pi;
        const double m0 = (pole(a) % 2 ? -1 : 1) * 1.1 / (1.05 * mu0);
        out.magnetization[t] = {m0 * c * std::cos(a), m0 * c * std::sin(a), m0 * si}; // across the gap
        out.normal[t] = {-si * std::cos(a), -si * std::sin(a), c};                    // sheets across the direction s
    }
    return out;
}

void ringMachines() {
    const int S = 160, at = 11; // 24.75 deg of the 90 deg period
    const double R0 = 20;
    std::vector<double> torque, pull;
    for (double deg : {0.0, 45.0, 90.0}) {
        const std::string name = deg == 0 ? "radial gap" : deg == 90 ? "axial gap" : "conical gap";
        const double alpha = deg * pi / 180;
        const Model md = ringMachine(alpha, R0, 4, S);
        const SlidingSurface& sl = md.machine.sliding;
        if (deg == 0) std::cout << md.machine.mesh.tetrahedra() << " tetrahedra each\n";
        std::cout << name << '\n';
        check(sl.sectors == S && sl.rings == 15 && sl.profile.size() == 14, name + ": 15 rings of 160 nodes, joined by 14 lines", double(sl.profile.size()));
        check(deg == 0 ? std::abs(sl.cylinderRadius() - R0 * mm) < 1e-12 : sl.cylinderRadius() == 0, name + ": the surface is a cylinder only for the radial gap",
              sl.cylinderRadius());
        const std::vector<double> d = slidingDistance(md.machine);
        double worst = 0; // the grid's n: the distance, but for the points beyond the surface's ends
        for (size_t i = 0; i < d.size(); ++i) {
            const Vec& x = md.machine.mesh.nodes[i];
            const double n = (std::hypot(x[0], x[1]) - R0 * mm) * std::cos(alpha) + x[2] * std::sin(alpha);
            worst = std::max(worst, std::abs(d[i] + n));
        }
        check(worst < 1e-12, name + ": signed distances from the surface [m]", worst, 1e-12);
        if (deg == 0) {
            const std::vector<double> psi = gapWeight(d, -.5 * mm, .5 * mm), radial = radialWeight(md.machine.mesh, (R0 - .5) * mm, (R0 + .5) * mm);
            double diff = 0;
            for (size_t i = 0; i < psi.size(); ++i) diff = std::max(diff, std::abs(psi[i] - radial[i]));
            check(diff < 1e-9, "radial gap: the weight of radialWeight", diff, 1e-9);
        }
        const Solved r = solveAt(md, at, .5 * mm, .5 * mm, true), plus = solveAt(md, at + 1, .5 * mm, .5 * mm, false),
                     minus = solveAt(md, at - 1, .5 * mm, .5 * mm, false);
        const double derivative = (plus.coenergy - minus.coenergy) / (2 * sl.step());
        std::cout << "    torque " << r.torque << " N*m (rotor half " << r.rotorHalf << ", stator half " << r.statorHalf << "), co-energy's derivative " << derivative
                  << "; rows: rotor iron " << r.rows[0].torque[2] << ", magnets " << r.rows[1].torque[2] << ", stator " << r.rows[2].torque[2]
                  << "; rotor F_z " << r.rows[0].force[2] + r.rows[1].force[2] << " N\n";
        check(std::abs(derivative / r.torque - 1) < 6e-2, name + ": torque against the co-energy's derivative", derivative / r.torque - 1, 6e-2);
        check(std::abs(r.rotorHalf - r.statorHalf) < 6e-2 * std::abs(r.torque), name + ": the gap's halves give the same torque",
              std::abs((r.rotorHalf - r.statorHalf) / r.torque), 6e-2);
        const double rotor = r.rows[0].torque[2] + r.rows[1].torque[2];
        check(std::abs(rotor / r.torque - 1) < 6e-2, name + ": the rotor's rows add up to the torque", rotor / r.torque - 1, 6e-2);
        check(std::abs(r.rows[2].torque[2] / r.torque + 1) < 6e-2, name + ": the stator's row is the reaction", r.rows[2].torque[2] / r.torque + 1, 6e-2);
        torque.push_back(r.torque);
        pull.push_back(r.rows[0].force[2] + r.rows[1].force[2]);
    }
    // twice the radius and the poles: the same poles and gap, half the curvature
    const double wide[2] = {solveAt(ringMachine(0, 2 * R0, 8, 2 * S), at, .5 * mm, .5 * mm, false).torque,
                            solveAt(ringMachine(pi / 2, 2 * R0, 8, 2 * S), at, .5 * mm, .5 * mm, false).torque};
    const double near = torque[2] / torque[0] - 1, far = wide[1] / wide[0] - 1;
    std::cout << "axial against radial gap: " << 100 * near << " % more torque, " << 100 * far << " % at twice the radius\n";
    check(near > .05 && near < .25, "axial against radial gap: more torque by the curvature", near, .25);
    check(std::abs(far / near - .5) < .1, "at twice the radius: half as much", far / near, .5);
    check(torque[1] / torque[0] > 1 && torque[2] / torque[1] > 1, "conical gap: between them", torque[1] / torque[0] - 1);
    check(std::abs(pull[0]) < 2e-2 * pull[2], "radial gap: no axial pull (/ the axial gap's)", pull[0] / pull[2], 2e-2);
    check(pull[2] > 0 && std::abs(pull[1] / pull[2] / std::sin(pi / 4) - 1) < .1, "conical gap: the axial part of the axial gap's pull",
          pull[1] / pull[2] / std::sin(pi / 4) - 1, .1);
}

// A disc machine without a shaft: rotor disc and magnets below, stator teeth and disc above, the sliding plane from the
// axis to the air's side.
void discMachine() {
    std::cout << "axial gap with the sliding plane through the axis\n";
    const int S = 120, at = 8, poles = 4; // 24 deg of the 90 deg period
    const std::vector<double> rs{0, 1.5, 3, 4.7, 5, 5.4, 6.5, 8, 9.5, 10.6, 11, 11.3, 13, 16},
        zs{-8, -5.5, -4, -2.5, -1.5, -.8, -.5, -.25, 0, .25, .5, .8, 1.5, 2.5, 3.5, 5, 6.5, 9};
    TriMesh2D sec;
    sec.nodes.push_back({0, 0});
    for (size_t j = 1; j < rs.size(); ++j)
        for (int k = 0; k < S; ++k) sec.nodes.push_back({rs[j] * mm * std::cos(2 * pi * k / S), rs[j] * mm * std::sin(2 * pi * k / S)});
    const auto id = [&](size_t j, int k) { return j == 0 ? 0 : 1 + int(j - 1) * S + k % S; };
    for (int k = 0; k < S; ++k)
        for (size_t j = 0; j + 1 < rs.size(); ++j) {
            if (j > 0) sec.triangles.push_back({id(j, k), id(j + 1, k), id(j + 1, k + 1)});
            sec.triangles.push_back({id(j, k), id(j + 1, k + 1 - (j == 0 ? 1 : 0)), id(j == 0 ? 1 : j, k + 1)});
        }
    sec.region.assign(sec.triangles.size(), 0);
    std::vector<double> levels;
    for (double z : zs) levels.push_back(z * mm);
    TetMesh m = tetsFromPrisms(PrismMesh(sec, levels), {}, 0, 0);
    std::vector<double> sign(m.tetrahedra(), 0);
    for (size_t t = 0; t < m.tetrahedra(); ++t) {
        const Vec x = m.centroid(t);
        const double r = std::hypot(x[0], x[1]) / mm, z = x[2] / mm;
        double a = std::atan2(x[1], x[0]);
        if (a < 0) a += 2 * pi;
        const double u = a * poles / (2 * pi), in = u - std::floor(u);
        const bool active = r > 5 && r < 11;
        int e = kAir;
        if (r < 11 && z > -5.5 && z < -2.5) e = kRotorIron;
        if (active && z > -2.5 && z < -.5 && in > .1 && in < .9) e = kMagnet3;
        if (active && z > .5 && z < 3.5 && in > .3 && in < .7) e = kStatorIron;
        if (r < 11 && z > 3.5 && z < 6.5) e = kStatorIron;
        m.tetEntity[t] = e;
        sign[t] = int(std::floor(u)) % 2 ? -1 : 1;
    }
    m.volumeGroups.clear();
    for (int e : {kRotorIron, kMagnet3, kStatorIron, kAir}) m.volumeGroups[e] = {e};
    const int level = int(std::find(zs.begin(), zs.end(), 0.0) - zs.begin()), N = int(sec.nodes.size());
    for (const auto& t : sec.triangles) {
        m.faces.push_back({level * N + t[0], level * N + t[1], level * N + t[2]});
        m.faceEntity.push_back(kSliding);
    }
    m.surfaceGroups[kSliding] = {kSliding};
    Model md;
    md.machine = machineMesh(std::move(m), kSliding, {kRotorIron, kMagnet3});
    for (double s : sign) {
        md.magnetization.push_back({0, 0, s * 1.1 / (1.05 * mu0)});
        md.normal.push_back({0, 0, 1});
    }
    const SlidingSurface& sl = md.machine.sliding;
    check(sl.sectors == S && sl.rings == int(rs.size()) && sl.profile.size() == rs.size() - 1, "14 rings, one of them the node on the axis", sl.rings);
    const TetMesh full = rotatedMesh(md.machine, S), part = rotatedMesh(md.machine, at);
    double v0 = 0, v1 = 0;
    for (size_t t = 0; t < full.tetrahedra(); ++t) {
        v0 += md.machine.mesh.volume(t);
        v1 += part.volume(t);
    }
    check(full.tets == md.machine.mesh.tets, "a full turn is the start");
    check(std::abs(v1 / v0 - 1) < 1e-12, "a turn keeps the volume", v1 / v0 - 1, 1e-12);
    const Solved r = solveAt(md, at, .5 * mm, .5 * mm, true), plus = solveAt(md, at + 1, .5 * mm, .5 * mm, false),
                 minus = solveAt(md, at - 1, .5 * mm, .5 * mm, false);
    const double derivative = (plus.coenergy - minus.coenergy) / (2 * sl.step()), rotor = r.rows[0].torque[2] + r.rows[1].torque[2];
    std::cout << "    torque " << r.torque << " N*m, co-energy's derivative " << derivative << "; the rotor's rows " << rotor << '\n';
    check(std::abs(derivative / r.torque - 1) < 6e-2, "torque against the co-energy's derivative", derivative / r.torque - 1, 6e-2);
    check(std::abs(rotor / r.torque - 1) < 6e-2, "the rotor's rows add up to the torque", rotor / r.torque - 1, 6e-2);
}
} // namespace

int main() {
    try {
        ringMachines();
        discMachine();
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
