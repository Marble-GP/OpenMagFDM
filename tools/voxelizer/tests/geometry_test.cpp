#include "section.h"
#include "stl.h"
#include "voxelizer.h"
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <BRepPrimAPI_MakeBox.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <BRepPrimAPI_MakePrism.hxx>
#include <BRep_Builder.hxx>
#include <IFSelect_ReturnStatus.hxx>
#include <Interface_Static.hxx>
#include <STEPControl_Writer.hxx>
#include <StepData_StepModel.hxx>
#include <TopLoc_Location.hxx>
#include <TopoDS_Compound.hxx>
#include <gp_Ax1.hxx>
#include <gp_Ax2.hxx>
#include <gp_Elips.hxx>
#include <gp_Pln.hxx>
#include <cmath>
#include <cstring>
#include <numeric>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace omfdm::voxel;
namespace fs = std::filesystem;
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
template<class F> void rejects(F operation, const char* message) {
    try { operation(); } catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}
TopoDS_Shape group(const std::vector<TopoDS_Shape>& shapes) {
    BRep_Builder builder;
    TopoDS_Compound c;
    builder.MakeCompound(c);
    for (const auto& shape : shapes) builder.Add(c, shape);
    return c;
}
void step(const fs::path& path, const TopoDS_Shape& shape, double unit = 1.0) {
    STEPControl_Writer writer;
    require(Interface_Static::SetCVal("write.step.unit",
        unit == 25.4 ? "INCH" : unit == 1000 ? "M" : "MM"), "STEP output unit parameter");
    writer.Model()->SetWriteLengthUnit(unit);
    require(writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone, "STEP transfer failed");
    require(writer.Write(path.string().c_str()) == IFSelect_RetDone, "STEP write failed");
}
// Signed area of a section loop: shoelace plus the circular segment of every bulged edge.
double loopArea(const nlohmann::json& loop) {
    double a = 0;
    for (std::size_t i = 0; i < loop.size(); ++i) {
        const auto &v = loop[i], &w = loop[(i + 1) % loop.size()];
        const double x0 = v[0], y0 = v[1], x1 = w[0], y1 = w[1];
        a += .5 * (x0 * y1 - x1 * y0);
        if (v.size() > 2) {
            const double sweep = 4 * std::atan(double(v[2])), r = std::hypot(x1 - x0, y1 - y0) / (2 * std::sin(sweep / 2));
            a += .5 * r * r * (sweep - std::sin(sweep));
        }
    }
    return a;
}
bool approx(double a, double b, double tolerance = 1e-9) { return std::abs(a - b) <= tolerance; }

// Triangle meshes for the STL route (counter-clockwise seen from outside).
using Tri = std::array<Vec3, 3>;
void quad(std::vector<Tri>& m, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, bool flip = false) {
    if (flip) {
        m.push_back({a, b, d});
        m.push_back({b, c, d});
    } else {
        m.push_back({a, b, c});
        m.push_back({a, c, d});
    }
}
std::vector<Tri> boxMesh(const Vec3& lo, const Vec3& hi, bool flip = false) {
    auto v = [&](int i, int j, int k) { return Vec3{i ? hi[0] : lo[0], j ? hi[1] : lo[1], k ? hi[2] : lo[2]}; };
    std::vector<Tri> m;
    quad(m, v(0, 0, 0), v(0, 0, 1), v(0, 1, 1), v(0, 1, 0), flip);
    quad(m, v(1, 0, 0), v(1, 1, 0), v(1, 1, 1), v(1, 0, 1), flip);
    quad(m, v(0, 0, 0), v(1, 0, 0), v(1, 0, 1), v(0, 0, 1), flip);
    quad(m, v(0, 1, 0), v(0, 1, 1), v(1, 1, 1), v(1, 1, 0), flip);
    quad(m, v(0, 0, 0), v(0, 1, 0), v(1, 1, 0), v(1, 0, 0), flip);
    quad(m, v(0, 0, 1), v(1, 0, 1), v(1, 1, 1), v(0, 1, 1), flip);
    return m;
}
std::vector<Tri> reversed(std::vector<Tri> m) {
    for (Tri& t : m) std::swap(t[1], t[2]);
    return m;
}
// A point at angle 2 pi num / den on a circle: equal fractions give equal coordinates.
std::array<double, 2> onCircle(double r, int num, int den) {
    num = ((num % den) + den) % den;
    const int g = std::gcd(num, den);
    const double t = 2 * std::acos(-1.0) * (num / g) / (den / g);
    return {r * std::cos(t), r * std::sin(t)};
}
// A convex prism over a counter-clockwise profile, caps fanned from the centroid of the profile points.
std::vector<Tri> prismMesh(const std::vector<std::array<double, 2>>& p, double z0, double z1) {
    std::vector<Tri> m;
    std::array<double, 2> c{0, 0};
    for (const auto& q : p) c = {c[0] + q[0] / p.size(), c[1] + q[1] / p.size()};
    for (std::size_t i = 0; i < p.size(); ++i) {
        const auto &a = p[i], &b = p[(i + 1) % p.size()];
        quad(m, {a[0], a[1], z0}, {b[0], b[1], z0}, {b[0], b[1], z1}, {a[0], a[1], z1}, i % 2);
        m.push_back({Vec3{c[0], c[1], z0}, Vec3{b[0], b[1], z0}, Vec3{a[0], a[1], z0}});
        m.push_back({Vec3{c[0], c[1], z1}, Vec3{a[0], a[1], z1}, Vec3{b[0], b[1], z1}});
    }
    return m;
}
// A ring between circles of radius ri and ro (n points each) from z0 to z1.
std::vector<Tri> ringMesh(double ri, double ro, int n, double z0, double z1) {
    std::vector<Tri> m;
    for (int i = 0; i < n; ++i) {
        const auto a = onCircle(ro, i, n), b = onCircle(ro, i + 1, n), c = onCircle(ri, i, n), d = onCircle(ri, i + 1, n);
        quad(m, {a[0], a[1], z0}, {b[0], b[1], z0}, {b[0], b[1], z1}, {a[0], a[1], z1});
        quad(m, {d[0], d[1], z0}, {c[0], c[1], z0}, {c[0], c[1], z1}, {d[0], d[1], z1});
        quad(m, {c[0], c[1], z1}, {a[0], a[1], z1}, {b[0], b[1], z1}, {d[0], d[1], z1});
        quad(m, {c[0], c[1], z0}, {d[0], d[1], z0}, {b[0], b[1], z0}, {a[0], a[1], z0});
    }
    return m;
}
void writeStl(const fs::path& path, const std::vector<Tri>& m, bool ascii = false) {
    std::ofstream out(path, std::ios::binary);
    if (ascii) {
        out.precision(9);
        out << "solid test\n";
        for (const Tri& t : m) {
            out << " facet normal 0 0 0\n  outer loop\n";
            for (const Vec3& v : t) out << "   vertex " << v[0] << " " << v[1] << " " << v[2] << "\n";
            out << "  endloop\n endfacet\n";
        }
        out << "endsolid test\n";
        return;
    }
    char header[80] = {};
    out.write(header, 80);
    const std::uint32_t n = std::uint32_t(m.size());
    out.write(reinterpret_cast<const char*>(&n), 4);
    for (const Tri& t : m) {
        float f[12] = {};
        for (int k = 0; k < 3; ++k)
            for (int a = 0; a < 3; ++a) f[3 + 3 * k + a] = float(t[size_t(k)][size_t(a)]);
        out.write(reinterpret_cast<const char*>(f), sizeof f);
        const std::uint16_t attribute = 0;
        out.write(reinterpret_cast<const char*>(&attribute), 2);
    }
}
std::vector<Tri> join(std::vector<Tri> a, const std::vector<Tri>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
std::uint64_t occupied(const Grid& g) {
    std::uint64_t result = 0;
    for (auto n : g.solidCellCounts) result += n;
    return result;
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "fixture directory argument required");
        const fs::path dir(argv[1]);
        fs::create_directories(dir);
        const TopoDS_Shape box = BRepPrimAPI_MakeBox(2, 3, 4).Shape();
        step(dir / "box.step", box);
        step(dir / "box_inch.step", box, 25.4);
        step(dir / "box_meter.step", box, 1000);
        const auto m = readStep(dir / "box.step");
        require(m.solids.size() == 1, "box solid count");
        Options o;
        auto g = voxelize(m, o);
        require(g.size == std::array<std::uint64_t,3>{4,5,6}, "box grid dimensions");
        require(occupied(g) == 24, "box occupancy");
        require(surfaceFaceCount(g) == 52, "box exposed faces");
        for (const char* name : {"box_inch.step", "box_meter.step"}) {
            const auto units = readStep(dir / name);
            require(std::abs(units.bounds.max[0] - 2) < 1e-8, "STEP unit conversion");
            require(voxelize(units, o).material == g.material, "unit-independent occupancy");
        }
        o.spacingMm = {1, .5, 2};
        o.padding = 0;
        auto anisotropic = voxelize(m, o);
        require(anisotropic.size == std::array<std::uint64_t,3>{2,6,2}, "anisotropic dimensions");
        require(occupied(anisotropic) == 24, "anisotropic occupancy");

        const TopoDS_Shape hollow = BRepAlgoAPI_Cut(
            BRepPrimAPI_MakeBox(4,4,4).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(1,1,1),2,2,2).Shape()).Shape();
        step(dir / "hollow.step", hollow);
        o.spacingMm = {1,1,1};
        const auto hg = voxelize(readStep(dir / "hollow.step"), o);
        require(occupied(hg) == 56, "hollow interior must remain air");
        require(hg.material[hg.index(1,1,1)] == 0, "cavity cell");
        require(surfaceFaceCount(hg) == 120, "cavity surface faces");

        const TopoDS_Shape cylinder = BRepPrimAPI_MakeCylinder(5,4).Shape();
        step(dir / "cylinder.step", cylinder);
        const auto cm = readStep(dir / "cylinder.step");
        const double exact = 100 * std::acos(-1.0);
        o.spacingMm = {2,2,2};
        const double coarse = double(occupied(voxelize(cm,o))) * 8;
        o.spacingMm = {.5,.5,.5};
        const double fine = double(occupied(voxelize(cm,o))) * .125;
        require(std::abs(fine-exact) < std::abs(coarse-exact), "cylinder volume refinement");
        require(std::abs(fine-exact) / exact < .02, "fine cylinder volume error");
        std::cout << "Cylinder relative volume errors: "
                  << (coarse-exact)/exact << ", " << (fine-exact)/exact << "\n";

        const auto part = BRepPrimAPI_MakeBox(1,2,1).Shape();
        gp_Trsf move;
        move.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)), std::acos(-1.0)/2);
        move.SetTranslationPart(gp_Vec(4,0,0));
        const auto assembly = group({part, part.Moved(TopLoc_Location(move))});
        step(dir / "assembly.step", assembly);
        const auto am = readStep(dir / "assembly.step");
        require(am.solids.size() == 2, "placed instances must stay separate");
        require(std::abs(am.bounds.max[0] - 4) < 1e-8, "instance transform");
        o.spacingMm = {1,1,1};
        auto ag = voxelize(am, o);
        require(ag.solidCellCounts == std::vector<std::uint64_t>{2,2}, "instance cell counts");
        require(ag.solid[ag.index(0,1,0)] == 1 && ag.solid[ag.index(3,0,0)] == 2,
                "instance placement and x-fast order");

        const auto overlap = group({BRepPrimAPI_MakeBox(2,2,2).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(1,0,0),2,2,2).Shape()});
        step(dir / "overlap.step", overlap);
        rejects([&] { voxelize(readStep(dir / "overlap.step"),o); }, "overlap must reject");
        const auto face = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0,0,0),gp_Dir(0,0,1)),0,2,0,2).Shape();
        step(dir / "sheet.step", face);
        rejects([&] { readStep(dir / "sheet.step"); }, "sheet must reject");
        step(dir / "mixed.step", group({box, face}));
        rejects([&] { readStep(dir / "mixed.step"); }, "loose geometry must not disappear");

        // Adjacent solids share a center on their common face: deterministic first-ID tie.
        const auto touching = modelFromShape(group({
            BRepPrimAPI_MakeBox(1,2,2).Shape(),
            BRepPrimAPI_MakeBox(gp_Pnt(1,0,0),1,2,2).Shape()}));
        o.spacingMm = {2,2,2};
        const auto tg = voxelize(touching,o);
        require(tg.material.size() == 1 && tg.solid[0] == 1, "shared ON boundary policy");
        require(tg.boundarySamples == 2, "ON diagnostics");

        // Small, intentionally simplified multi-body model for the first 3D workflow.
        const auto stator = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(12,6).Shape(),
                                          BRepPrimAPI_MakeCylinder(10,6).Shape()).Shape();
        const auto rotor = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(6,6).Shape(),
                                         BRepPrimAPI_MakeCylinder(3,6).Shape()).Shape();
        const auto shaft = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0,0,-2),gp_Dir(0,0,1)),2.5,10).Shape();
        std::vector<TopoDS_Shape> demo{stator, rotor, shaft};
        const auto magnet = BRepPrimAPI_MakeBox(gp_Pnt(6.5,-1,0),2,2,6).Shape();
        for (int i = 0; i < 4; ++i) {
            gp_Trsf rotation;
            rotation.SetRotation(gp_Ax1(gp_Pnt(0,0,0),gp_Dir(0,0,1)),
                                 i * std::acos(-1.0) / 2);
            demo.push_back(magnet.Moved(TopLoc_Location(rotation)));
        }
        step(dir / "rotor_demo.step", group(demo));
        const auto dm = readStep(dir / "rotor_demo.step");
        o = Options{};
        o.spacingMm = {.5,.5,.5};
        require(dm.solids.size() == 7, "demo solids");
        const auto dg = voxelize(dm, o);
        for (auto count : dg.solidCellCounts) require(count > 0, "demo body must be represented");

        // Sections: lines and circles exact, arcs as bulges (over half a turn in two), other curves as polylines.
        {
            const double pi = std::acos(-1.0);
            SectionOptions so;
            SectionSummary sum;
            const auto plate = BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(10, 8, 4).Shape(),
                BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 4, -1), gp_Dir(0, 0, 1)), 2, 6).Shape()).Shape();
            so.zMm = 2;
            auto j = sectionJson(modelFromShape(plate), so, nullptr, &sum);
            require(j["parts"].size() == 1 && j["parts"][0]["loops"].size() == 1 && j["parts"][0]["circles"].size() == 1,
                    "plate section: one loop and one circle");
            const auto& rect = j["parts"][0]["loops"][0];
            require(rect.size() == 4 && approx(std::abs(loopArea(rect)), 80), "plate section: rectangle");
            for (const auto& v : rect) require(v.size() == 2, "plate section: straight edges");
            const auto& hole = j["parts"][0]["circles"][0];
            require(approx(hole["radius"], 2) && approx(hole["center"][0], 5) && approx(hole["center"][1], 4), "plate section: hole");
            require(sum.lines == 4 && sum.circles == 1 && sum.arcs == 0 && sum.polylines == 0, "plate section summary");
            const auto& dbox = j["domain"]["box"];
            require(approx(dbox[0], -.5, 1e-6) && approx(dbox[1], -.5, 1e-6) && approx(dbox[2], 10.5, 1e-6) && approx(dbox[3], 8.5, 1e-6),
                    "default section box");
            require(j["units"] == "mm" && j["z_mm"] == 2.0 && j["parts"][0]["solid_id"] == 1, "section header");

            const auto disk = BRepPrimAPI_MakeCylinder(3, 2).Shape();
            const auto half = BRepAlgoAPI_Cut(disk, BRepPrimAPI_MakeBox(gp_Pnt(-5, -5, -1), 5, 10, 4).Shape()).Shape();
            so.zMm = 1;
            j = sectionJson(modelFromShape(half), so, nullptr, &sum);
            const auto& d = j["parts"][0]["loops"][0];
            require(d.size() == 2 && approx(std::abs(loopArea(d)), 4.5 * pi), "half disk section");
            require(sum.lines == 1 && sum.arcs == 1 && (d[0].size() == 3 ? approx(std::abs(double(d[0][2])), 1)
                                                                          : approx(std::abs(double(d[1][2])), 1)), "half disk arc");
            const auto quarters = BRepAlgoAPI_Cut(disk, BRepPrimAPI_MakeBox(gp_Pnt(-5, -5, -1), 5, 5, 4).Shape()).Shape();
            j = sectionJson(modelFromShape(quarters), so, nullptr, &sum);
            const auto& q = j["parts"][0]["loops"][0];
            require(q.size() == 4 && sum.arcs == 1 && sum.lines == 2 && approx(std::abs(loopArea(q)), 6.75 * pi),
                    "three-quarter disk: the arc in two halves");
            for (const auto& v : q)
                if (v.size() == 3) require(approx(std::abs(double(v[2])), std::tan(3 * pi / 16)), "three-quarter disk bulges");

            const TopoDS_Wire ring = BRepBuilderAPI_MakeWire(
                BRepBuilderAPI_MakeEdge(gp_Elips(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 3, 2)).Edge()).Wire();
            const auto ellipse = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(ring).Face(), gp_Vec(0, 0, 2)).Shape();
            j = sectionJson(modelFromShape(ellipse), so, nullptr, &sum);
            const double ea = std::abs(loopArea(j["parts"][0]["loops"][0])), loss = 6 * pi - ea;
            require(sum.polylines == 1 && sum.lines == 0 && sum.arcs == 0 && loss > 0 && loss < 1e-4 * 6 * pi,
                    "elliptic section as a polyline within the deflection");
            so.deflectionMm = 2e-6;
            j = sectionJson(modelFromShape(ellipse), so, nullptr, &sum);
            require(6 * pi - std::abs(loopArea(j["parts"][0]["loops"][0])) < .02 * loss, "finer deflection");
            so = SectionOptions{};

            // The demo machine: rings and shaft as circles, magnets as rectangles; part data copied in.
            so.zMm = 3;
            nlohmann::json data = nlohmann::json::array();
            for (int i = 0; i < 7; ++i) data.push_back({{"role", i < 3 ? "iron" : "magnet"}, {"index", i}});
            j = sectionJson(dm, so, data, &sum);
            require(j["parts"].size() == 7 && sum.circles == 5 && sum.lines == 16 && sum.loops == 4, "demo section");
            for (int i = 3; i < 7; ++i) {
                const auto& p = j["parts"][std::size_t(i)];
                require(p["role"] == "magnet" && p["index"] == i && approx(std::abs(loopArea(p["loops"][0])), 4), "demo magnet part");
            }
            so.zMm = -1;
            j = sectionJson(dm, so, nullptr, &sum);
            require(j["parts"].size() == 1 && j["parts"][0]["solid_id"] == 3 && j["skipped_solids"].size() == 6, "shaft only");
            so.zMm = 6;
            rejects([&] { sectionJson(dm, so, nullptr); }, "plane on the top faces must reject");
            so.zMm = 20;
            rejects([&] { sectionJson(dm, so, nullptr); }, "plane above the model must reject");
            so.zMm = 3;
            rejects([&] { sectionJson(dm, so, nlohmann::json::array({nlohmann::json::object()})); }, "part data count");
            data[0]["loops"] = 1;
            rejects([&] { sectionJson(dm, so, data); }, "part data may not set loops");
            so.deflectionMm = 0;
            rejects([&] { sectionJson(dm, so, nullptr); }, "zero deflection");
            so = SectionOptions{};
            so.zMm = 3;
            so.hasBox = true;
            so.boxMm = {1, 1, 1, 2};
            rejects([&] { sectionJson(dm, so, nullptr); }, "empty section box");
            so.boxMm = {0, 0, 1, 1};
            rejects([&] { sectionJson(dm, so, nullptr); }, "parts outside the section box");
        }

        // STL: closed shells as solids, sections fitted with lines and arcs.
        {
            const double pi = std::acos(-1.0);
            SectionOptions so;
            SectionSummary sum;
            writeStl(dir / "box_mesh.stl", boxMesh({0, 0, 0}, {2, 3, 4}));
            writeStl(dir / "box_ascii.stl", boxMesh({0, 0, 0}, {2, 3, 4}), true);
            for (const char* name : {"box_mesh.stl", "box_ascii.stl"}) {
                const auto b = readStl(dir / name);
                require(b.sourceFormat == "stl" && b.solids.size() == 1 && approx(b.solids[0].volumeMm3, 24, 1e-9) &&
                        approx(b.solids[0].centroidMm[0], 1) && approx(b.solids[0].centroidMm[1], 1.5) &&
                        approx(b.solids[0].centroidMm[2], 2) && approx(b.bounds.max[2], 4), "STL box solid");
            }
            const auto sb = readStl(dir / "box_mesh.stl");
            so.zMm = 2;
            auto j = sectionJson(sb, so, nullptr, &sum);
            require(j["parts"].size() == 1 && j["parts"][0]["loops"][0].size() == 4 && sum.lines == 4 && sum.arcs == 0 &&
                    approx(std::abs(loopArea(j["parts"][0]["loops"][0])), 6), "STL box section");
            rejects([&] { voxelize(sb, Options{}); }, "STL models are not voxelized");
            so.zMm = 4;
            rejects([&] { sectionJson(sb, so, nullptr); }, "STL plane on the top face");
            so.zMm = 2;
            writeStl(dir / "box_inverted.stl", reversed(boxMesh({0, 0, 0}, {2, 3, 4})));
            require(approx(readStl(dir / "box_inverted.stl").solids[0].volumeMm3, 24, 1e-9), "inside-out STL turned outwards");
            auto open = boxMesh({0, 0, 0}, {2, 3, 4});
            open.pop_back();
            writeStl(dir / "box_open.stl", open);
            rejects([&] { readStl(dir / "box_open.stl"); }, "open STL must reject");
            writeStl(dir / "box_cavity.stl", join(boxMesh({0, 0, 0}, {4, 4, 4}), reversed(boxMesh({1, 1, 1}, {3, 3, 3}))));
            const auto cavity = readStl(dir / "box_cavity.stl");
            require(cavity.solids.size() == 1 && approx(cavity.solids[0].volumeMm3, 56, 1e-9), "STL cavity belongs to its solid");
            j = sectionJson(cavity, so, nullptr, &sum);
            require(j["parts"][0]["loops"].size() == 2 && approx(std::abs(loopArea(j["parts"][0]["loops"][0])) +
                    std::abs(loopArea(j["parts"][0]["loops"][1])), 20), "STL cavity section: outline and hole");
            // touching solids: the shared face is triangulated the other way in each (non-manifold edges)
            writeStl(dir / "two_boxes.stl", join(boxMesh({0, 0, 0}, {1, 1, 1}), boxMesh({1, 0, 0}, {2, 1, 1}, true)));
            const auto two = readStl(dir / "two_boxes.stl");
            require(two.solids.size() == 2 && approx(two.solids[0].volumeMm3, 1, 1e-9) && approx(two.solids[1].volumeMm3, 1, 1e-9),
                    "touching STL boxes stay two solids");
            so.zMm = .5;
            j = sectionJson(two, so, nullptr, &sum);
            for (const auto& part : j["parts"])
                require(part["loops"].size() == 1 && part["loops"][0].size() == 4 && approx(std::abs(loopArea(part["loops"][0])), 1, 1e-6),
                        "touching STL boxes: two squares (diagonal points dropped)");
            // two solids all around an edge whose tessellations overlap by 0.01 rad there (as chords of touching curves do);
            // the profile starts so that this edge is the first non-manifold edge met
            writeStl(dir / "overlap.stl", join(prismMesh({{-1, -.01}, {0, 0}, {1, 0}, {1, 1}, {-1, 1}}, 0, 1),
                                               prismMesh({{-1, -1}, {1, -1}, {1, 0}, {0, 0}, {-1, 0}}, 0, 1)));
            const auto lap = readStl(dir / "overlap.stl");
            require(lap.solids.size() == 2 && approx(lap.solids[0].volumeMm3 + lap.solids[1].volumeMm3, 4.005, 1e-9) &&
                    approx(std::abs(lap.solids[0].volumeMm3 - lap.solids[1].volumeMm3), .005, 1e-9),
                    "STL solids overlapping slightly around an edge stay two solids");
            // a D: half of a 24-chord circle and its diameter
            std::vector<std::array<double, 2>> d;
            for (int i = -12; i <= 12; ++i) d.push_back(onCircle(3, i, 48));
            writeStl(dir / "d_shape.stl", prismMesh(d, 0, 2));
            so.zMm = 1;
            j = sectionJson(readStl(dir / "d_shape.stl"), so, nullptr, &sum);
            const auto& dl = j["parts"][0]["loops"][0];
            require(dl.size() == 2 && sum.lines == 1 && sum.arcs == 1, "STL D: one line and one arc");
            const double dArea = std::abs(loopArea(dl));
            require(approx(dArea, 4.5 * pi, 1e-5 * dArea), "STL D: area of the exact half disk");
            for (const auto& v : dl)
                if (v.size() == 3) require(approx(std::abs(double(v[2])), 1, 1e-6), "STL D: half-circle bulge");
            // a disk inside a ring; the circle they share has 32 and 48 chords, which cross each other
            std::vector<std::array<double, 2>> disk;
            for (int i = 0; i < 32; ++i) disk.push_back(onCircle(2, i, 32));
            writeStl(dir / "disk_ring.stl", join(prismMesh(disk, 0, 2), ringMesh(2, 5, 48, 0, 2)));
            const auto dr = readStl(dir / "disk_ring.stl");
            require(dr.solids.size() == 2, "STL disk and ring: two solids");
            j = sectionJson(dr, so, nullptr, &sum);
            require(sum.circles == 3 && sum.loops == 0, "STL disk and ring: three circles");
            const auto& inner = j["parts"][0]["circles"][0];
            bool shared = false;
            for (const auto& c : j["parts"][1]["circles"])
                shared = shared || (c["radius"] == inner["radius"] && c["center"] == inner["center"]);
            require(shared && approx(double(inner["radius"]), 2, 1e-5), "STL disk and ring share one exact circle");
            writeStl(dir / "box_mesh_m.stl", boxMesh({0, 0, 0}, {.002, .003, .004}));
            require(approx(readStl(dir / "box_mesh_m.stl", 1000).solids[0].volumeMm3, 24, 1e-5), "STL unit");
        }

        o = Options{};
        o.maxCells = 1;
        rejects([&] { voxelize(m,o); }, "allocation guard");
        o = Options{};
        o.spacingMm[0] = std::numeric_limits<double>::infinity();
        rejects([&] { voxelize(m,o); }, "nonfinite spacing");
        o = Options{};
        o.padding = std::numeric_limits<std::uint64_t>::max();
        rejects([&] { voxelize(m,o); }, "padding overflow");
        std::cout << "Geometry, units, cavity, transforms, refinement, section, STL, rejection tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
