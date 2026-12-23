#pragma once
// Test model shared by the machine gates (tests_machine.cpp, tests_nonlinear.cpp): a 2-pole surface-magnet
// rotor (iron core, two 120 deg magnet arcs) in a 6-slot stator with a three-phase winding.
#include "machine.h"
#include <algorithm>
#include <cmath>

namespace omfdm::d3::testmodel {
constexpr double pi = 3.14159265358979323846;


// Faces: 0 rotor iron r < 8 mm | 1 band 10..10.5 | 2 stator iron 10.5..20 | 3..8 slots (r 10.5..14,
// +-10 deg around 30 + 60 k deg) | 9 air in a 60 mm box | 10, 11 magnet arcs (r 8..10, +-60 deg around
// 0 and 180 deg, both magnetised along +x: north pole at 0) | 12, 13 air between the magnets.
// Without the box (box = false) the stator's outer circle is the boundary and the faces after 8 move down by one
// (magnets 9, 10, air 11, 12).
constexpr int kSlots = 6;
constexpr double kSlotHalf = 10 * pi / 180, kSlotDepth = 14;
inline Arrangement machineSection(bool box = true) {
    const double mm = 1e-3;
    Arrangement a;
    auto vertex = [&](double r, double t) { a.vertices.push_back({r * std::cos(t) * mm, r * std::sin(t) * mm}); return int(a.vertices.size() - 1); };
    auto line = [&](int va, int vb) { a.edges.push_back({va, vb, {a.vertices[size_t(va)], a.vertices[size_t(vb)]}}); };
    auto arc = [&](int va, int vb, double r, double t0, double t1) {
        Arrangement::Edge e;
        e.a = va;
        e.b = vb;
        const int n = std::max(8, int(std::ceil((t1 - t0) * r / 0.005)));
        for (int k = 0; k <= n; ++k) {
            const double t = t0 + (t1 - t0) * k / n;
            e.points.push_back({r * std::cos(t) * mm, r * std::sin(t) * mm});
        }
        e.points.front() = a.vertices[size_t(va)];
        e.points.back() = a.vertices[size_t(vb)];
        a.edges.push_back(e);
    };
    if (box) {
        a.vertices = {{-.03, -.03}, {.03, -.03}, {.03, .03}, {-.03, .03}};
        for (int k = 0; k < 4; ++k) line(k, (k + 1) % 4);
    }
    const int vOuter = vertex(20, 0);
    arc(vOuter, vOuter, 20, 0, 2 * pi);
    const double pole[4] = {-60 * pi / 180, 60 * pi / 180, 120 * pi / 180, 240 * pi / 180};
    int vCore[4], vSurface[4];
    for (int k = 0; k < 4; ++k) {
        vCore[k] = vertex(8, pole[k]);
        vSurface[k] = vertex(10, pole[k]);
        line(vCore[k], vSurface[k]);
    }
    for (int k = 0; k < 4; ++k) {
        const double t1 = k < 3 ? pole[k + 1] : pole[0] + 2 * pi;
        arc(vCore[k], vCore[(k + 1) % 4], 8, pole[k], t1);
        arc(vSurface[k], vSurface[(k + 1) % 4], 10, pole[k], t1);
    }
    std::vector<double> corner;
    std::vector<int> vIn, vBottom;
    for (int k = 0; k < kSlots; ++k) {
        const double c = (30 + 60 * k) * pi / 180;
        for (double t : {c - kSlotHalf, c + kSlotHalf}) {
            corner.push_back(t);
            vIn.push_back(vertex(10.5, t));
            vBottom.push_back(vertex(kSlotDepth, t));
        }
    }
    const size_t nc = corner.size();
    for (size_t k = 0; k < nc; ++k) {
        const double t0 = corner[k], t1 = k + 1 < nc ? corner[k + 1] : corner[0] + 2 * pi;
        arc(vIn[k], vIn[(k + 1) % nc], 10.5, t0, t1);
        line(vIn[k], vBottom[k]);
    }
    for (int k = 0; k < kSlots; ++k) arc(vBottom[size_t(2 * k)], vBottom[size_t(2 * k + 1)], kSlotDepth, corner[size_t(2 * k)], corner[size_t(2 * k + 1)]);
    const double slotArea = kSlotHalf * (kSlotDepth * kSlotDepth - 10.5 * 10.5);
    auto face = [&](const std::string& role, double r, double t, double area) {
        a.faces.push_back({role, -1, {r * std::cos(t) * mm, r * std::sin(t) * mm}, area * mm * mm});
    };
    face("rotor", 4, .1, pi * 64);
    face("band", 10.25, .1, pi * (10.5 * 10.5 - 100));
    face("stator", 17, 0, pi * (400 - 10.5 * 10.5) - kSlots * slotArea);
    for (int k = 0; k < kSlots; ++k) face("slot", 12.25, (30 + 60 * k) * pi / 180, slotArea);
    if (box) face("air", 25 * std::sqrt(2.), pi / 4, 3600 - pi * 400);
    const double arcArea = pi / 3 * (100 - 64); // a 120 deg sector of the ring 8..10 mm
    face("magnet", 9, 0, arcArea);
    face("magnet", 9, pi, arcArea);
    face("air", 9, pi / 2, arcArea / 2);
    face("air", 9, -pi / 2, arcArea / 2);
    return a;
}

// Single-layer winding, 2 poles: A+ 30, C- 90, B+ 150, A- 210, C+ 270, B- 330 deg (field turns
// counter-clockwise for J_k = je cos(theta_e - 2 pi k / 3)).
inline std::vector<MachineMaterial> materials(double stackEnd) {
    std::vector<MachineMaterial> m(14);
    m[0].mur = 1000;
    m[2].mur = 1000;
    for (size_t k : {10, 11}) {
        m[k].mur = 1.05;
        m[k].br = 1.0;
    }
    const int phase[kSlots] = {0, 2, 1, 0, 2, 1};
    const double sign[kSlots] = {1, -1, 1, -1, 1, -1};
    for (int k = 0; k < kSlots; ++k) {
        m[size_t(3 + k)].phase = phase[k];
        m[size_t(3 + k)].phaseSign = sign[k];
    }
    for (auto& x : m) { x.z0 = -stackEnd; x.z1 = stackEnd; }
    return m;
}

inline MachineState state(int steps, int sectors, double je, double thetaE0, double sync) {
    const double te = thetaE0 + sync * 2 * pi / sectors * steps;
    return {steps, {je * std::cos(te), je * std::cos(te - 2 * pi / 3), je * std::cos(te + 2 * pi / 3)}};
}

// Virtual work: central difference of the co-energy over +-1 band step at the currents of `s`.
inline double virtualWork(QuasiStaticMachine& m, const MachineState& s, int sectors) {
    MachineState plus = s, minus = s;
    plus.steps = s.steps + 1;
    minus.steps = s.steps - 1;
    const double wp = m.solve(plus).coenergy, wm = m.solve(minus).coenergy;
    return (wp - wm) / (2 * 2 * pi / sectors);
}
} // namespace omfdm::d3::testmodel
