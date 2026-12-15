// Gates for sections from label images (section_image.h): shapes rasterised at pixel centres come back as
// their lines, arcs and corners; without fitting the faces are the pixel staircase; the test machine from an
// image gives the torque of its exact outlines.
#include "section_image.h"
#include "test_machine_model.h"
#include <algorithm>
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
P2 rotated(P2 p, P2 c, double t) {
    const double dx = p[0] - c[0], dy = p[1] - c[1];
    return {c[0] + dx * std::cos(t) - dy * std::sin(t), c[1] + dx * std::sin(t) + dy * std::cos(t)};
}
std::vector<Curve> polygon(const std::vector<P2>& v) {
    std::vector<Curve> loop;
    for (size_t k = 0; k < v.size(); ++k) loop.push_back(Curve::line(v[k], v[(k + 1) % v.size()]));
    return loop;
}
std::vector<Curve> rectangle(double x0, double y0, double x1, double y1) { return polygon({at(x0, y0), at(x1, y0), at(x1, y1), at(x0, y1)}); }
SectionPart part(const std::string& role, std::vector<std::vector<Curve>> loops) {
    SectionPart p;
    p.role = role;
    p.loops = std::move(loops);
    return p;
}
// Label per pixel centre (the part painted there); beyond `rAir` from the origin (if > 0) air.
LabelImage rasterize(const SectionOutline& o, int W, int H, double pixel, P2 origin, double rAir = 0) {
    LabelImage im;
    im.width = W;
    im.height = H;
    im.pixel = pixel;
    im.origin = origin;
    im.label.resize(size_t(W) * size_t(H));
    for (int j = 0; j < H; ++j)
        for (int i = 0; i < W; ++i) {
            const P2 x{origin[0] + (i + .5) * pixel, origin[1] + (H - j - .5) * pixel};
            const int l = rAir > 0 && std::hypot(x[0], x[1]) > rAir ? -1 : partAt(o, x);
            if (l < -1) throw std::runtime_error("pixel outside the domain");
            im.label[size_t(j) * size_t(W) + size_t(i)] = l;
        }
    return im;
}
std::vector<SectionPart> roles(const SectionOutline& o) {
    std::vector<SectionPart> p = o.parts;
    for (auto& x : p) x.loops.clear();
    return p;
}
// area per part index [mm^2] (index -1: air)
std::map<int, double> byPart(const Arrangement& a) {
    std::map<int, double> m;
    for (const auto& f : a.faces) m[f.part] += f.area / (mm * mm);
    return m;
}
double relErr(double a, double b) { return std::abs(a / b - 1); }
// distance from x to the nearest arrangement vertex [mm]
double nearestVertex(const Arrangement& a, const P2& x) {
    double best = 1e300;
    for (const auto& v : a.vertices) best = std::min(best, std::hypot(v[0] - x[0], v[1] - x[1]));
    return best / mm;
}

// The test machine (test_machine_model.h) from part outlines, as in the geometry kernel's tests.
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
std::vector<MachineMaterial> machineMaterials(const Arrangement& a) {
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
    return mat;
}
} // namespace

int main() {
    try {
        {
            std::cout << "colours to labels\n";
            const unsigned char rgb[] = {255, 255, 255, 10, 20, 30, 1, 2, 3, 10, 20, 30};
            const LabelImage im = labelImage(2, 2, rgb, {{10, 20, 30}, {1, 2, 3}}, {255, 255, 255}, 1e-3, {0, 0});
            check(im.label == std::vector<int>{-1, 0, 1, 0}, "air, part 0, part 1, part 0");
            bool threw = false;
            try {
                const unsigned char bad[] = {255, 255, 255, 9, 9, 9};
                labelImage(2, 1, bad, {{10, 20, 30}}, {255, 255, 255}, 1e-3, {0, 0});
            } catch (const std::exception& e) {
                threw = std::string(e.what()).find("(9, 9, 9) at column 1") != std::string::npos;
            }
            check(threw, "a colour of no part is an error that names it");
        }
        // a plate (rotated square with a round hole) and a disc, 0.1 mm pixels
        // circles off the pixel lattice: centred on a pixel corner with a whole radius in pixels, a 15 px circle's
        // pixels fit radii 0.1 px apart (the raster's own ambiguity, not the fit's)
        const double side = 8, tilt = 20 * pi / 180, rHole = 1.537, rDisc = 3.0123;
        const P2 pc = at(-3.0137, -2.9718);
        std::vector<P2> sq;
        for (const P2& v : {at(-7, -7), at(1, -7), at(1, 1), at(-7, 1)}) sq.push_back(rotated(v, pc, tilt));
        SectionOutline shapes;
        shapes.domain = rectangle(-10, -10, 10, 10);
        shapes.parts.push_back(part("plate", {polygon(sq), {Curve::circle(pc, rHole * mm)}}));
        shapes.parts.push_back(part("disc", {{Curve::circle(at(5.0311, 4.9822), rDisc * mm)}}));
        const LabelImage shapesImage = rasterize(shapes, 200, 200, .1 * mm, at(-10, -10));
        const double plateArea = side * side - pi * rHole * rHole, discArea = pi * rDisc * rDisc;
        {
            std::cout << "plate with a hole and a disc from an image: four lines, two circles, corners and areas\n";
            ImageFitReport rep;
            const Arrangement a = buildArrangement(imageSection(shapesImage, roles(shapes), {}, &rep), nullptr);
            std::cout << "    chains " << rep.chains << " (cycles " << rep.cycles << "), lines " << rep.lines << ", arcs " << rep.arcs << ", circles "
                      << rep.circles << ", short " << rep.short_ << ", worst deviation " << rep.worstDeviation << " px\n";
            check(rep.lines == 4 && rep.circles == 2 && rep.arcs == 0 && rep.short_ == 0, "four lines and two circles");
            auto m = byPart(a);
            const double rasterPlate = rep.rasterArea[0] / (mm * mm), rasterDisc = rep.rasterArea[1] / (mm * mm);
            std::cout << "    area error: plate " << relErr(m[0], plateArea) << " (raster " << relErr(rasterPlate, plateArea) << "), disc "
                      << relErr(m[1], discArea) << " (raster " << relErr(rasterDisc, discArea) << ")\n";
            // ~0.01 px on the outlines: as close as the raster itself pins them down at this size
            check(relErr(m[0], plateArea) < 1.5e-3, "plate area", relErr(m[0], plateArea), 1.5e-3);
            check(relErr(m[1], discArea) < 1.5e-3, "disc area", relErr(m[1], discArea), 1.5e-3);
            double worst = 0;
            for (const P2& v : sq) worst = std::max(worst, nearestVertex(a, v));
            check(worst < .02, "square corners within 0.2 px [mm]", worst, .02);
        }
        {
            std::cout << "without fitting: the faces are the pixels\n";
            ImageFitOptions o;
            o.fit = false;
            ImageFitReport rep;
            const Arrangement a = buildArrangement(imageSection(shapesImage, roles(shapes), o, &rep), nullptr);
            auto m = byPart(a);
            const double e = std::max(relErr(m[0] * mm * mm, rep.rasterArea[0]), relErr(m[1] * mm * mm, rep.rasterArea[1]));
            check(e < 1e-12, "areas equal the pixel counts", e, 1e-12);
        }
        {
            std::cout << "two tilted blocks side by side: junctions where three labels meet\n";
            SectionOutline o;
            o.domain = rectangle(-10, -10, 10, 10);
            const double t = 10 * pi / 180;
            const P2 c{0, 0};
            auto block = [&](double x0, double x1) {
                return polygon({rotated(at(x0, -4), c, t), rotated(at(x1, -4), c, t), rotated(at(x1, 4), c, t), rotated(at(x0, 4), c, t)});
            };
            o.parts.push_back(part("A", {block(-6, 0)}));
            o.parts.push_back(part("B", {block(0, 6)}));
            ImageFitReport rep;
            const Arrangement a = buildArrangement(imageSection(rasterize(o, 200, 200, .1 * mm, at(-10, -10)), roles(o), {}, &rep), nullptr);
            std::cout << "    junctions " << rep.junctions << ", lines " << rep.lines << ", short " << rep.short_ << "\n";
            check(rep.junctions == 2 && rep.lines == 7 && rep.short_ == 0, "two junctions, seven lines");
            const double tj = std::max(nearestVertex(a, rotated(at(0, -4), c, t)), nearestVertex(a, rotated(at(0, 4), c, t)));
            check(tj < .02, "junctions within 0.2 px [mm]", tj, .02);
            auto m = byPart(a);
            const double e = std::max(relErr(m[0], 48), relErr(m[1], 48));
            check(e < 5e-4, "block areas", e, 5e-4);
        }
        {
            // where a side meets the round end it touches it: the fitted line and circle may miss each other by a
            // fraction of a pixel, and the corner goes where they come closest, not along the tangent
            std::cout << "round-ended slots: straight sides that touch the round end\n";
            const double rs = 2.7, t = 25 * pi / 180;
            SectionOutline o;
            o.domain = rectangle(-10, -10, 10, 10);
            o.parts.push_back(part("plate", {rectangle(-9, -9, 9, 9)}));
            struct Slot { P2 c; double tilt; std::array<P2, 4> v; };
            std::vector<Slot> slots;
            for (const P2 c : {at(-4.5123, 2.0371), at(4.5417, -0.9668)}) {
                const double tilt = t + 0.7 * double(slots.size());
                auto T = [&](double x, double y) { return rotated(P2{c[0] + x * mm, c[1] + y * mm}, c, tilt); };
                Slot s{c, tilt, {T(-rs, -3), T(rs, -3), T(rs, 0), T(-rs, 0)}};
                o.parts.push_back(part("slot", {{Curve::line(s.v[0], s.v[1]), Curve::line(s.v[1], s.v[2]),
                                                 Curve::arcAbout(c, rs * mm, tilt, pi), Curve::line(s.v[3], s.v[0])}}));
                slots.push_back(s);
            }
            ImageFitReport rep;
            const Arrangement a = buildArrangement(imageSection(rasterize(o, 200, 200, .1 * mm, at(-10, -10)), roles(o), {}, &rep), nullptr);
            std::cout << "    lines " << rep.lines << ", arcs " << rep.arcs << ", short " << rep.short_ << "\n";
            check(rep.arcs == 2 && rep.lines == 10 && rep.short_ == 0, "three lines and an arc per slot");
            // distance of every output point to the nearest slot outline [mm]
            auto segment = [](const P2& x, const P2& p, const P2& q) {
                const double dx = q[0] - p[0], dy = q[1] - p[1];
                const double u = std::clamp(((x[0] - p[0]) * dx + (x[1] - p[1]) * dy) / (dx * dx + dy * dy), 0.0, 1.0);
                return std::hypot(p[0] + u * dx - x[0], p[1] + u * dy - x[1]);
            };
            double worst = 0;
            for (const auto& e : a.edges)
                for (const P2& x : e.points) {
                    if (std::max(std::abs(x[0]), std::abs(x[1])) > 8.5 * mm) continue; // the plate's own edges
                    double d = 1e300;
                    for (const Slot& s : slots) {
                        d = std::min({d, segment(x, s.v[0], s.v[1]), segment(x, s.v[1], s.v[2]), segment(x, s.v[3], s.v[0])});
                        const double u = std::atan2(x[1] - s.c[1], x[0] - s.c[0]) - s.tilt;
                        if (std::sin(u) >= 0) d = std::min(d, std::abs(std::hypot(x[0] - s.c[0], x[1] - s.c[1]) - rs * mm));
                    }
                    worst = std::max(worst, d / mm);
                }
            check(worst < .05, "outline within half a pixel of the slots [mm]", worst, .05);
            auto m = byPart(a);
            const double area = 2 * rs * 3 + pi * rs * rs / 2;
            double e = 0;
            for (int p = 1; p <= 2; ++p) {
                std::cout << "    slot " << p << " area error " << relErr(m[p], area) << " (raster " << relErr(rep.rasterArea[size_t(p)] / (mm * mm), area) << ")\n";
                e = std::max(e, relErr(m[p], area));
            }
            check(e < 1.5e-3, "slot areas", e, 1.5e-3);

            // the same slots on the polar lattice of the 2D solver, 0.1 mm along r and 256 angles (steps of up to two
            // square pixels across the slots), resampled onto 0.1 mm square pixels
            std::cout << "polar image of the slots: no piece shorter than a quarter pixel\n";
            PolarGrid g;
            g.rStart = 0;
            g.rEnd = 9.9 * mm;
            const int nr = 100, nt = 256;
            LabelImage polar;
            polar.width = nr;
            polar.height = nt;
            polar.pixel = 1;
            polar.label.assign(size_t(nr) * nt, -1);
            for (int b = 0; b < nt; ++b)
                for (int i = 0; i < nr; ++i) {
                    const double r = g.rStart + i * .1 * mm, th = 2 * pi * b / nt;
                    polar.label[size_t(nt - 1 - b) * nr + size_t(i)] = std::max(partAt(o, {r * std::cos(th), r * std::sin(th)}), -1);
                }
            const LabelImage square = squareFromPolar(polar, g, .1 * mm);
            ImageFitReport prep;
            const SectionOutline po = imageSection(square, roles(o), {}, &prep);
            double shortest = 1e300;
            for (const auto& chain : po.boundaries)
                for (const Curve& c : chain)
                    if (!(c.arc && std::abs(c.sweep) >= 2 * pi - 1e-9)) shortest = std::min(shortest, std::hypot(c.q[0] - c.p[0], c.q[1] - c.p[1]) / (.1 * mm));
            std::cout << "    lines " << prep.lines << ", arcs " << prep.arcs << ", short " << prep.short_ << ", shortest piece " << shortest << " px\n";
            check(shortest >= .25, "shortest piece [px]", shortest, .25);
            auto pm = byPart(buildArrangement(po, nullptr));
            double pe = 0;
            for (int p = 1; p <= 2; ++p) pe = std::max(pe, relErr(pm[p], area));
            check(pe < 6e-3, "slot areas from the polar image", pe, 6e-3);
        }
        {
            using namespace omfdm::d3::testmodel;
            std::cout << "test machine from a 0.05 mm image against its outlines\n";
            BandSpec band;
            band.rInner = 10e-3;
            band.rOuter = 10.5e-3;
            band.layers = 4;
            band.sectors = 360;
            const SectionOutline exact = machineOutline();
            const LabelImage image = rasterize(exact, 1200, 1200, .05 * mm, at(-30, -30), 20.5 * mm);
            ImageFitOptions fo;
            fo.band = {band.rInner, band.rOuter};
            ImageFitReport rep;
            const Arrangement a = buildArrangement(imageSection(image, roles(exact), fo, &rep), &band);
            const Arrangement e = buildArrangement(exact, &band);
            std::cout << "    chains " << rep.chains << ", junctions " << rep.junctions << ", lines " << rep.lines << ", arcs " << rep.arcs << ", circles "
                      << rep.circles << ", concentric " << rep.concentric << ", short " << rep.short_ << ", worst deviation " << rep.worstDeviation
                      << " px; faces " << a.faces.size() << " (outlines " << e.faces.size() << ")\n";
            check(a.faces.size() == e.faces.size(), "as many faces as from the outlines", double(a.faces.size()), double(e.faces.size()));
            check(rep.short_ == 0 && rep.concentric == 25, "every arc about the centre concentric, no short runs", double(rep.concentric), 25);
            auto ma = byPart(a), me = byPart(e);
            double worst = 0, worstRaster = 0;
            for (const auto& [p, area] : me) {
                if (p < 0) continue;
                worst = std::max(worst, relErr(ma[p], area));
                worstRaster = std::max(worstRaster, relErr(rep.rasterArea[size_t(p)] / (mm * mm), area));
            }
            std::cout << "    worst part area error " << worst << " (raster " << worstRaster << ")\n";
            check(worst < 1e-3, "part areas", worst, 1e-3);
            SectionMeshOptions so;
            so.maxSize = 2e-3;
            const SectionMesh sa = buildSectionMesh(a, band, so), se = buildSectionMesh(e, band, so);
            MagnetoOptions opt;
            opt.tolerance = 1e-11;
            QuasiStaticMachine mi(MachineModel{&sa, machineMaterials(a), {0, .005, .01}, true}, opt);
            QuasiStaticMachine mo(MachineModel{&se, machineMaterials(e), {0, .005, .01}, true}, opt);
            double worstT = 0, scale = 0;
            for (int st : {0, 7, 20}) {
                const MachineState s = state(st, band.sectors, 5e6, .4, 1);
                const double ti = mi.solve(s, false).torque.total, to = mo.solve(s, false).torque.total;
                std::cout << "    step " << st << ": image " << ti << " N*m, outlines " << to << " N*m\n";
                worstT = std::max(worstT, std::abs(ti - to));
                scale = std::max(scale, std::abs(to));
            }
            check(worstT < 1e-3 * scale, "torque matches the outlines (/ largest)", worstT / scale, 1e-3);
        }
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
