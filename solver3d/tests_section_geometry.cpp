// Gates for the section geometry kernel (section_geometry.h): parts painted over each other, holes, shared
// and T-joined boundaries, arcs of one circle given by different parts, polygon JSON with bulges, the band,
// and the test machine built from part outlines against the hand-made arrangement.
#include "section_geometry.h"
#include "test_machine_model.h"
#include <cmath>
#include <iostream>
#include <map>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846, mm = 1e-3;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}
using P2 = std::array<double, 2>;
P2 at(double x, double y) { return {x * mm, y * mm}; }
std::vector<Curve> rectangle(double x0, double y0, double x1, double y1) {
    return {Curve::line(at(x0, y0), at(x1, y0)), Curve::line(at(x1, y0), at(x1, y1)), Curve::line(at(x1, y1), at(x0, y1)),
            Curve::line(at(x0, y1), at(x0, y0))};
}
SectionPart part(const std::string& role, std::vector<std::vector<Curve>> loops) {
    SectionPart p;
    p.role = role;
    p.loops = std::move(loops);
    return p;
}
// total area per role [mm^2] and face count per role
std::map<std::string, std::pair<double, int>> byRole(const Arrangement& a) {
    std::map<std::string, std::pair<double, int>> m;
    for (const auto& f : a.faces) {
        m[f.role].first += f.area / (mm * mm);
        m[f.role].second += 1;
    }
    return m;
}
double relErr(double a, double b) { return std::abs(a / b - 1); }

// Section area per region of a section mesh.
std::vector<double> meshAreas(const SectionMesh& sm, size_t faces) {
    std::vector<double> area(faces, 0.0);
    for (size_t t = 0; t < sm.mesh.triangles.size(); ++t) {
        const auto &a = sm.mesh.nodes[size_t(sm.mesh.triangles[t][0])], &b = sm.mesh.nodes[size_t(sm.mesh.triangles[t][1])],
                   &c = sm.mesh.nodes[size_t(sm.mesh.triangles[t][2])];
        area[size_t(sm.mesh.region[t])] += .5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]));
    }
    return area;
}

// The test machine (test_machine_model.h) from part outlines: stator ring, six slots on it, rotor core, two magnets.
SectionOutline machineOutline() {
    using namespace omfdm::d3::testmodel;
    SectionOutline o;
    o.domain = rectangle(-30, -30, 30, 30);
    o.parts.push_back(part("stator", {{Curve::circle({0, 0}, 20 * mm)}, {Curve::circle({0, 0}, 10.5 * mm)}}));
    const int phase[kSlots] = {0, 2, 1, 0, 2, 1};
    const double sign[kSlots] = {1, -1, 1, -1, 1, -1};
    for (int k = 0; k < kSlots; ++k) {
        const double c = (30 + 60 * k) * pi / 180, a = c - kSlotHalf, b = c + kSlotHalf;
        const P2 p0{10.5 * mm * std::cos(a), 10.5 * mm * std::sin(a)}, p1{kSlotDepth * mm * std::cos(a), kSlotDepth * mm * std::sin(a)};
        const P2 p2{kSlotDepth * mm * std::cos(b), kSlotDepth * mm * std::sin(b)}, p3{10.5 * mm * std::cos(b), 10.5 * mm * std::sin(b)};
        SectionPart s = part("slot", {{Curve::line(p0, p1), Curve::arcAbout({0, 0}, kSlotDepth * mm, a, b - a), Curve::line(p2, p3),
                                       Curve::arcAbout({0, 0}, 10.5 * mm, b, a - b)}});
        s.data = {{"phase", phase[k]}, {"sign", sign[k]}};
        o.parts.push_back(s);
    }
    o.parts.push_back(part("rotor", {{Curve::circle({0, 0}, 8 * mm)}}));
    for (double c : {0.0, pi}) {
        const double a = c - pi / 3, b = c + pi / 3;
        const P2 p0{10 * mm * std::cos(a), 10 * mm * std::sin(a)}, p1{10 * mm * std::cos(b), 10 * mm * std::sin(b)};
        const P2 q1{8 * mm * std::cos(b), 8 * mm * std::sin(b)}, q0{8 * mm * std::cos(a), 8 * mm * std::sin(a)};
        o.parts.push_back(part("magnet", {{Curve::arcAbout({0, 0}, 10 * mm, a, b - a), Curve::line(p1, q1), Curve::arcAbout({0, 0}, 8 * mm, b, a - b),
                                           Curve::line(q0, p0)}}));
    }
    return o;
}
} // namespace

int main() {
    try {
        {
            std::cout << "plate with a hole, a disc in the hole, a patch over the plate's edge\n";
            SectionOutline o;
            o.domain = rectangle(-10, -10, 10, 10);
            o.parts.push_back(part("plate", {rectangle(-5, -5, 5, 5), rectangle(-2, -2, 2, 2)}));
            o.parts.push_back(part("disc", {{Curve::circle({0, 0}, 1 * mm)}}));
            o.parts.push_back(part("patch", {rectangle(3, -1, 7, 1)}));
            const Arrangement a = buildArrangement(o, nullptr);
            auto m = byRole(a);
            check(a.faces.size() == 5, "five faces (outer air, plate, hole air, disc, patch)", double(a.faces.size()), 5);
            check(m["air"].second == 2 && relErr(m["air"].first, 296 + 16 - pi) < 1e-12, "air: outside and in the hole", m["air"].first, 312 - pi);
            check(relErr(m["plate"].first, 80) < 1e-12, "plate minus hole minus patch", m["plate"].first, 80);
            check(relErr(m["disc"].first, pi) < 1e-12, "disc area exact (pi r^2)", m["disc"].first, pi);
            check(relErr(m["patch"].first, 8) < 1e-12, "patch covers the plate", m["patch"].first, 8);
            bool covered = true; // no edge inside the patch (the plate's edge under it is gone)
            // by the middle of every segment as well: the plate's side under the patch has both ends outside it
            const auto outside = [&](double x, double y) { return !(x > 3.01 * mm && x < 6.99 * mm && std::abs(y) < .99 * mm); };
            for (const auto& e : a.edges)
                for (size_t i = 0; i < e.points.size(); ++i) {
                    const auto& p = e.points[i];
                    covered = covered && outside(p[0], p[1]);
                    if (i) covered = covered && outside(.5 * (p[0] + e.points[i - 1][0]), .5 * (p[1] + e.points[i - 1][1]));
                }
            check(covered, "the plate's boundary under the patch is no edge");
        }
        {
            std::cout << "shared edges split differently, a T-junction\n";
            SectionOutline o;
            o.domain = rectangle(0, 0, 3, 1);
            o.parts.push_back(part("A", {rectangle(0, 0, 1, 1)}));
            o.parts.push_back(part("B", {{Curve::line(at(1, 0), at(2, 0)), Curve::line(at(2, 0), at(2, 1)), Curve::line(at(2, 1), at(1, 1)),
                                          Curve::line(at(1, 1), at(1, .5)), Curve::line(at(1, .5), at(1, 0))}}));
            o.parts.push_back(part("C", {rectangle(2, 0, 3, .5)}));
            const Arrangement a = buildArrangement(o, nullptr);
            auto m = byRole(a);
            check(a.faces.size() == 4, "four faces", double(a.faces.size()), 4);
            check(a.edges.size() == 14, "fourteen edges (shared ones once, split at the T-junctions)", double(a.edges.size()), 14);
            check(relErr(m["A"].first, 1) < 1e-12 && relErr(m["B"].first, 1) < 1e-12 && relErr(m["C"].first, .5) < 1e-12 && relErr(m["air"].first, .5) < 1e-12,
                  "areas 1, 1, 0.5, 0.5");
        }
        {
            std::cout << "polygon JSON: a ring of two bulged half circles around a core given as a circle\n";
            const double b45 = std::tan(pi / 8);
            const Json j = {{"units", "mm"},
                            {"domain", {{"circle", {{"center", {0, 0}}, {"radius", 10}}}}},
                            {"parts",
                             {{{"role", "core"}, {"circles", {{{"center", {0, 0}}, {"radius", 3}}}}, {"material", "iron"}},
                              {{"role", "ring"},
                               {"loops", {{{5, 0, 1}, {-5, 0, 1}}, {{3, 0, b45}, {0, 3, b45}, {-3, 0, b45}, {0, -3, b45}}}}}}}};
            const SectionOutline o = polygonSection(j);
            const Arrangement a = buildArrangement(o, nullptr);
            auto m = byRole(a);
            check(a.faces.size() == 3, "three faces", double(a.faces.size()), 3);
            check(a.edges.size() == 7, "seven edges (the core circle shared with the ring's four arcs)", double(a.edges.size()), 7);
            check(relErr(m["core"].first, 9 * pi) < 1e-12, "core area", m["core"].first, 9 * pi);
            check(relErr(m["ring"].first, 16 * pi) < 1e-12, "ring area", m["ring"].first, 16 * pi);
            check(relErr(m["air"].first, 75 * pi) < 1e-12, "air area", m["air"].first, 75 * pi);
            check(a.parts.size() == 2 && a.parts[0].value("material", "") == "iron" && a.parts[0].value("role", "") == "core", "part data carried");
            const fs::path tmp = fs::temp_directory_path() / "omfdm_arrangement_roundtrip.json";
            writeJson(tmp, arrangementJson(a, mm));
            const Arrangement b = readArrangement(tmp, mm);
            fs::remove(tmp);
            double worst = 0;
            for (size_t f = 0; f < a.faces.size(); ++f) worst = std::max(worst, relErr(b.faces[f].area, a.faces[f].area));
            check(b.edges.size() == a.edges.size() && b.faces.size() == a.faces.size() && worst < 1e-12, "JSON round trip", worst, 1e-12);
        }
        {
            // A slot symmetric about the x axis (the opening's sample point lies on the axis, where the ray of the
            // even-odd test passes through the arc-line vertices' y): the opening must stay air.
            std::cout << "slot opening symmetric about the x axis\n";
            const double R = 10.5, a0 = std::asin(1 / R), x0 = std::sqrt(R * R - 1);
            SectionOutline o;
            o.domain = rectangle(-30, -30, 30, 30);
            o.parts.push_back(part("stator", {{Curve::circle({0, 0}, 20 * mm)},
                                              {Curve::bulge(at(x0, 1), at(x0, -1), std::tan((2 * pi - 2 * a0) / 4)), Curve::line(at(x0, -1), at(13, -1)),
                                               Curve::line(at(13, -1), at(13, 1)), Curve::line(at(13, 1), at(x0, 1))}}));
            o.parts.push_back(part("coil", {rectangle(12, -1, 13, 1)}));
            BandSpec band;
            band.rInner = 10e-3;
            band.rOuter = 10.5e-3;
            const Arrangement a = buildArrangement(o, &band);
            auto m = byRole(a);
            const double segment = R * R / 2 * (2 * a0 - std::sin(2 * a0)), opening = 2 * (12 - x0) - segment;
            const double stator = pi * (400 - R * R) - (2 * (13 - x0) - segment);
            check(relErr(m["stator"].first, stator) < 1e-12, "stator area (the slot is a notch)", m["stator"].first, stator);
            check(relErr(m["coil"].first, 2) < 1e-12, "coil area", m["coil"].first, 2);
            check(m["air"].second == 3 && relErr(m["air"].first, 3600 - 400 * pi + opening + 100 * pi) < 1e-12,
                  "air: outside, the slot opening and the inside", m["air"].first, 3600 - 300 * pi + opening);
        }
        {
            std::cout << "errors\n";
            bool threw = false;
            try {
                SectionOutline o;
                o.domain = rectangle(-30, -30, 30, 30);
                o.parts.push_back(part("rotor", {{Curve::circle({0, 0}, 10.2 * mm)}}));
                BandSpec band;
                band.rInner = 10e-3;
                band.rOuter = 10.5e-3;
                buildArrangement(o, &band);
            } catch (const std::exception& e) {
                threw = std::string(e.what()).find("band") != std::string::npos;
            }
            check(threw, "a part reaching into the band is refused");
            threw = false;
            try {
                SectionOutline o;
                o.domain = rectangle(-30, -30, 30, 30);
                o.parts.push_back(part("open", {{Curve::line(at(0, 0), at(1, 0)), Curve::line(at(1, 0), at(1, 1))}}));
                buildArrangement(o, nullptr);
            } catch (const std::exception& e) {
                threw = std::string(e.what()).find("close") != std::string::npos;
            }
            check(threw, "an open loop is refused");
        }
        {
            using namespace omfdm::d3::testmodel;
            std::cout << "test machine from part outlines against the hand-made arrangement\n";
            BandSpec band;
            band.rInner = 10e-3;
            band.rOuter = 10.5e-3;
            band.layers = 4;
            band.sectors = 360;
            const Arrangement a = buildArrangement(machineOutline(), &band);
            const Arrangement h = machineSection();
            auto m = byRole(a);
            check(a.faces.size() == h.faces.size(), "same number of faces as the hand-made one", double(a.faces.size()), double(h.faces.size()));
            std::map<std::string, double> ref;
            for (const auto& f : h.faces) ref[f.role] += f.area / (mm * mm);
            double worst = 0;
            for (const auto& [role, area] : ref) worst = std::max(worst, relErr(m[role].first, area));
            check(worst < 1e-12, "areas per role match the analytic ones", worst, 1e-12);
            SectionMeshOptions so;
            so.maxSize = 2e-3;
            const SectionMesh sm = buildSectionMesh(a, band, so);
            const auto area = meshAreas(sm, a.faces.size());
            double meshErr = 0;
            for (size_t f = 0; f < a.faces.size(); ++f) meshErr = std::max(meshErr, relErr(area[f], a.faces[f].area));
            // the mesher keeps curved boundaries within 1 um of their chords: up to ~3e-4 on the 15 mm^2 slots
            check(meshErr < 5e-4, "section mesh areas against the exact ones", meshErr, 5e-4);
            // materials by part role
            std::vector<MachineMaterial> mat(a.faces.size());
            for (size_t f = 0; f < a.faces.size(); ++f) {
                auto& x = mat[f];
                x.z0 = -1;
                x.z1 = 1;
                if (a.faces[f].part < 0) continue;
                const Json& d = a.parts[size_t(a.faces[f].part)];
                const std::string role = d.at("role");
                if (role == "stator" || role == "rotor") x.mur = 1000;
                if (role == "magnet") {
                    x.mur = 1.05;
                    x.br = 1.0;
                }
                if (role == "slot") {
                    x.phase = d.at("phase").get<int>();
                    x.phaseSign = d.at("sign").get<double>();
                }
            }
            const SectionMesh hm = buildSectionMesh(h, band, so);
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine mk(MachineModel{&sm, mat, {0, .005, .01}}, opt);
            QuasiStaticMachine mh(MachineModel{&hm, materials(1), {0, .005, .01}}, opt);
            double worstT = 0, scale = 0;
            for (int st : {0, 7, 20}) {
                const MachineState s = state(st, band.sectors, 5e6, .4, 1);
                const double tk = mk.solve(s, false).torque.total, th = mh.solve(s, false).torque.total;
                std::cout << "    step " << st << ": outlines " << tk << " N*m, hand-made " << th << " N*m\n";
                worstT = std::max(worstT, std::abs(tk - th));
                scale = std::max(scale, std::abs(th));
            }
            check(worstT < 2e-4 * scale, "torque matches the hand-made arrangement (/ largest)", worstT / scale, 2e-4);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
