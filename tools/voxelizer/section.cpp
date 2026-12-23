#include "section.h"
#include "stl.h"

#include <BRepAdaptor_Curve.hxx>
#include <BRepBndLib.hxx>
#include <BRep_Tool.hxx>
#include <Bnd_Box.hxx>
#include <BRepAdaptor_Surface.hxx>
#include <BRepAlgoAPI_Section.hxx>
#include <BRepTools_WireExplorer.hxx>
#include <GCPnts_QuasiUniformDeflection.hxx>
#include <ShapeAnalysis_FreeBounds.hxx>
#include <TopExp_Explorer.hxx>
#include <TopTools_HSequenceOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Vertex.hxx>
#include <TopoDS_Wire.hxx>
#include <gp_Circ.hxx>
#include <gp_Pln.hxx>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace omfdm::voxel {
namespace {
constexpr double kPi = 3.14159265358979323846;

// A plane face of the solid in the section plane would put its whole outline into the section.
bool faceInPlane(const TopoDS_Shape& solid, double z, double tolerance) {
    for (TopExp_Explorer ex(solid, TopAbs_FACE); ex.More(); ex.Next()) {
        const TopoDS_Face& face = TopoDS::Face(ex.Current());
        const BRepAdaptor_Surface s(face);
        if (s.GetType() != GeomAbs_Plane) continue;
        const gp_Pln p = s.Plane();
        // Within the face's own tolerance the Boolean section treats the plane as coincident with the face.
        const double t = std::max(tolerance, BRep_Tool::Tolerance(face));
        if (std::abs(std::abs(p.Axis().Direction().Z()) - 1) < 1e-12 && std::abs(p.Location().Z() - z) <= t) return true;
    }
    return false;
}

// One edge of a section loop, from `start` to the start of the next piece.
struct Piece {
    enum Kind { Line, Arc, Polyline } kind = Line;
    gp_Pnt start, centre;
    double radius = 0, sweep = 0;   // arcs: signed sweep, counter-clockwise positive
    std::vector<gp_Pnt> points;     // polylines: the points after the start
};

// The section loops of one solid. Arcs of one circle split by seams or face edges are joined again.
SectionLoops sectionOf(const TopoDS_Shape& solid, const SectionOptions& o, double tolerance, SectionSummary& sum, int id) {
    const std::string which = "solid " + std::to_string(id);
    BRepAlgoAPI_Section section(solid, gp_Pln(gp_Pnt(0, 0, o.zMm), gp_Dir(0, 0, 1)), Standard_False);
    section.Approximation(Standard_True); // curves other than lines and circles as smooth B-splines, not the walking polyline
    section.ComputePCurveOn1(Standard_False);
    section.ComputePCurveOn2(Standard_False);
    section.Build();
    if (!section.IsDone()) throw std::runtime_error("The section of " + which + " failed");
    Handle(TopTools_HSequenceOfShape) edges = new TopTools_HSequenceOfShape, wires;
    for (TopExp_Explorer ex(section.Shape(), TopAbs_EDGE); ex.More(); ex.Next()) edges->Append(ex.Current());
    SectionLoops out;
    if (edges->IsEmpty()) return out;
    {
        Bnd_Box b;
        BRepBndLib::AddOptimal(section.Shape(), b, false, false);
        double zlo, zhi;
        b.Get(out.xy[0], out.xy[1], zlo, out.xy[2], out.xy[3], zhi);
    }
    // Curve ends may sit off their shared vertex by up to the vertex tolerance (imported STEP, approximated curves).
    double gap = tolerance;
    for (TopExp_Explorer ex(section.Shape(), TopAbs_VERTEX); ex.More(); ex.Next())
        gap = std::max(gap, BRep_Tool::Tolerance(TopoDS::Vertex(ex.Current())));
    ShapeAnalysis_FreeBounds::ConnectEdgesToWires(edges, gap, Standard_False, wires);
    const auto sameCircle = [&](const Piece& a, const Piece& b) {
        return a.kind == Piece::Arc && b.kind == Piece::Arc && a.centre.Distance(b.centre) <= 10 * tolerance &&
               std::abs(a.radius - b.radius) <= 10 * tolerance && a.sweep * b.sweep > 0;
    };
    for (int i = 1; i <= wires->Length(); ++i) {
        const TopoDS_Wire wire = TopoDS::Wire(wires->Value(i));
        std::vector<Piece> pieces;
        gp_Pnt first, last;
        for (BRepTools_WireExplorer we(wire); we.More(); we.Next()) {
            const bool reversed = we.Orientation() == TopAbs_REVERSED;
            const BRepAdaptor_Curve c(we.Current());
            const double f = c.FirstParameter(), l = c.LastParameter();
            Piece p;
            p.start = c.Value(reversed ? l : f);
            if (pieces.empty()) first = p.start;
            last = c.Value(reversed ? f : l);
            if (c.GetType() == GeomAbs_Line) {
                p.kind = Piece::Line;
            } else if (c.GetType() == GeomAbs_Circle) {
                const gp_Circ k = c.Circle();
                if (std::abs(std::abs(k.Axis().Direction().Z()) - 1) > 1e-9)
                    throw std::runtime_error("A circle in the section of " + which + " does not lie in the plane");
                p.kind = Piece::Arc;
                p.centre = k.Location();
                p.radius = k.Radius();
                p.sweep = (l - f) * (k.Axis().Direction().Z() > 0 ? 1 : -1) * (reversed ? -1 : 1);
                if (sameCircle(pieces.empty() ? Piece{} : pieces.back(), p)) {
                    pieces.back().sweep += p.sweep;
                    continue;
                }
            } else {
                GCPnts_QuasiUniformDeflection d(c, o.deflectionMm);
                if (!d.IsDone() || d.NbPoints() < 2) throw std::runtime_error("Cannot divide a curve in the section of " + which);
                const int n = d.NbPoints();
                p.kind = Piece::Polyline;
                for (int k = 1; k + 1 < n; ++k) p.points.push_back(d.Value(reversed ? n - k : k + 1));
            }
            pieces.push_back(p);
        }
        if (pieces.empty() || first.Distance(last) > 10 * tolerance + 2 * gap)
            throw std::runtime_error("The section of " + which + " has an open loop (the plane touches the solid?)");
        if (pieces.size() > 1 && sameCircle(pieces.back(), pieces.front())) {
            pieces.back().sweep += pieces.front().sweep;
            pieces.erase(pieces.begin());
        }
        const Piece& p0 = pieces.front();
        if (pieces.size() == 1 && p0.kind == Piece::Arc && std::abs(std::abs(p0.sweep) - 2 * kPi) < 1e-6) {
            out.circles.push_back({{"center", {p0.centre.X(), p0.centre.Y()}}, {"radius", p0.radius}});
            ++sum.circles;
            continue;
        }
        nlohmann::json loop = nlohmann::json::array();
        for (const Piece& p : pieces) {
            switch (p.kind) {
            case Piece::Line:
                loop.push_back({p.start.X(), p.start.Y()});
                ++sum.lines;
                break;
            case Piece::Arc:
                if (std::abs(p.sweep) > kPi * (1 + 1e-9)) { // two halves keep the bulges moderate
                    const double h = .5 * p.sweep, dx = p.start.X() - p.centre.X(), dy = p.start.Y() - p.centre.Y();
                    loop.push_back({p.start.X(), p.start.Y(), std::tan(p.sweep / 8)});
                    loop.push_back({p.centre.X() + dx * std::cos(h) - dy * std::sin(h), p.centre.Y() + dx * std::sin(h) + dy * std::cos(h),
                                    std::tan(p.sweep / 8)});
                } else {
                    loop.push_back({p.start.X(), p.start.Y(), std::tan(p.sweep / 4)});
                }
                ++sum.arcs;
                break;
            case Piece::Polyline:
                loop.push_back({p.start.X(), p.start.Y()});
                for (const gp_Pnt& q : p.points) loop.push_back({q.X(), q.Y()});
                ++sum.polylines;
                break;
            }
        }
        out.loops.push_back(loop);
        ++sum.loops;
    }
    return out;
}
} // namespace

nlohmann::json sectionJson(const Model& model, const SectionOptions& o, const nlohmann::json& partData, SectionSummary* summary) {
    if (!std::isfinite(o.zMm)) throw std::runtime_error("The section height is not finite");
    if (!(o.deflectionMm > 0)) throw std::runtime_error("The section deflection must be positive");
    if (!partData.is_null() && (!partData.is_array() || partData.size() != model.solids.size()))
        throw std::runtime_error("Part data must be an array with one object per solid (" + std::to_string(model.solids.size()) + ")");
    const Vec3 &lo = model.bounds.min, &hi = model.bounds.max;
    const double extent = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
    const double tolerance = std::max(1e-7, 1e-9 * extent);
    std::array<double, 4> box = o.boxMm;
    if (!o.hasBox) {
        const double pad = .05 * std::max(hi[0] - lo[0], hi[1] - lo[1]);
        box = {lo[0] - pad, lo[1] - pad, hi[0] + pad, hi[1] + pad};
    }
    if (!(box[2] > box[0] && box[3] > box[1])) throw std::runtime_error("The section box is empty");
    SectionSummary sum;
    const bool mesh = model.sourceFormat == "stl";
    const std::vector<SectionLoops> meshLoops = mesh ? meshSections(model, o, tolerance, sum) : std::vector<SectionLoops>{};
    nlohmann::json parts = nlohmann::json::array(), skipped = nlohmann::json::array();
    for (std::size_t i = 0; i < model.solids.size(); ++i) {
        const Solid& s = model.solids[i];
        const int id = int(i) + 1;
        if (o.zMm < s.bounds.min[2] - tolerance || o.zMm > s.bounds.max[2] + tolerance) {
            skipped.push_back(id);
            continue;
        }
        if (!mesh && faceInPlane(s.shape, o.zMm, tolerance))
            throw std::runtime_error("The section plane lies on a face of solid " + std::to_string(id) + ": choose another z");
        const SectionLoops l = mesh ? meshLoops[i] : sectionOf(s.shape, o, tolerance, sum, id);
        if (l.loops.empty() && l.circles.empty()) {
            skipped.push_back(id);
            continue;
        }
        // A part outside the domain box would be cut off by the section mesher without a word.
        if (l.xy[0] < box[0] - tolerance || l.xy[1] < box[1] - tolerance || l.xy[2] > box[2] + tolerance || l.xy[3] > box[3] + tolerance)
            throw std::runtime_error("The section of solid " + std::to_string(id) + " reaches outside the section box");
        nlohmann::json p = {{"solid_id", id}, {"material_id", s.materialId}, {"volume_mm3", s.volumeMm3},
                            {"centroid_mm", s.centroidMm}, {"z_range_mm", {s.bounds.min[2], s.bounds.max[2]}}};
        if (!partData.is_null()) {
            const auto& d = partData[i];
            if (!d.is_object()) throw std::runtime_error("Part data of solid " + std::to_string(id) + " is not an object");
            for (const auto& [key, value] : d.items()) {
                if (key == "loops" || key == "circles") throw std::runtime_error("Part data may not set \"" + key + "\"");
                p[key] = value;
            }
        }
        if (!l.loops.empty()) p["loops"] = l.loops;
        if (!l.circles.empty()) p["circles"] = l.circles;
        parts.push_back(p);
        ++sum.parts;
    }
    if (parts.empty()) throw std::runtime_error("The plane z = " + std::to_string(o.zMm) + " mm cuts no solid");
    if (summary) *summary = sum;
    return {{"schema", "openmagfdm.section/1"}, {"units", "mm"}, {"z_mm", o.zMm}, {"domain", {{"box", box}}},
            {"parts", parts}, {"skipped_solids", skipped}};
}
} // namespace omfdm::voxel
