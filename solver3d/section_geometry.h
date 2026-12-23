#pragma once
#include <functional>
#include "section_mesh.h"

// Planar arrangement of a machine section from the outlines of its parts (straight segments and circular
// arcs), the input of the section mesher. Every route into the prism solver (polygons, images, CAD sections)
// ends here: the parts are cut against each other, a boundary shared by two faces becomes one edge, and the
// faces get their part, a point inside and their exact area.
namespace omfdm::d3 {
// A straight segment from p to q, or a circular arc about c of radius r from angle t0 through the signed angle
// sweep (counter-clockwise for sweep > 0) with end points p and q; a full circle has |sweep| = 2 pi and p == q.
struct Curve {
    bool arc = false;
    std::array<double, 2> p{}, q{};
    std::array<double, 2> c{};
    double r = 0, t0 = 0, sweep = 0;

    static Curve line(const std::array<double, 2>& p, const std::array<double, 2>& q);
    static Curve circle(const std::array<double, 2>& c, double r);
    static Curve arcAbout(const std::array<double, 2>& c, double r, double t0, double sweep);
    // From p to q with the DXF bulge b = tan(sweep / 4) (0: a straight segment, > 0: counter-clockwise).
    static Curve bulge(const std::array<double, 2>& p, const std::array<double, 2>& q, double b);
    std::array<double, 2> at(double s) const; // s in [0, 1]
};

// One part: closed loops (each a chain of curves, the end of one the start of the next) filled by the even-odd
// rule, so a loop inside another is a hole. Parts are painted in order: a later part covers an earlier one.
struct SectionPart {
    std::vector<std::vector<Curve>> loops;
    std::string role = "part"; // Arrangement::Face::role of its faces
    Json data;                 // carried into Arrangement::parts (an object; "role" is added)
};

struct SectionOutline {
    std::vector<Curve> domain;      // the outer boundary (one closed loop); area no part covers is air
    std::vector<SectionPart> parts;
    // Further boundaries that need not close (chains ending on other curves or on the domain), and instead of
    // painting the parts' loops, a label per point (part index, -1 for air): each face then takes the label
    // that covers most of its area. Parts may have no loops when labelAt is set.
    std::vector<std::vector<Curve>> boundaries;
    std::function<int(const std::array<double, 2>&)> labelAt;
};

// The outline of one sector (SectorSpec in section_mesh.h): the domain becomes its part between the two rays from the
// origin at sector.start and sector.start + 2 pi / count (the domain must hold the origin and meet each ray once); the
// parts are cut by the arrangement. The full model is the sector repeated (its outer boundary too).
SectionOutline sectorOutline(const SectionOutline& outline, const SectorSpec& sector);

// The part painted at x (the last part whose loops contain it), -1 for air, -2 outside the domain.
int partAt(const SectionOutline& outline, const std::array<double, 2>& x);

// The parts nearest to an annulus about the origin (the air-gap band, rInner < r < rOuter) on either side: along
// `rays` rays from the origin, the largest radius <= rInner and the smallest >= rOuter where a part with
// counts(part) lies (labelAt where the outline has it, else partAt), to 1e-4 of the band's width. The rays are sampled
// from 1/64 of the width next to the band, each step 10 % longer than the last: a part thinner than about a tenth of
// its distance from the band may be missed. A side with no such part (within the domain, or down to the origin) gives
// the band's own radius.
std::array<double, 2> nearestPartRadii(const SectionOutline& outline, double rInner, double rOuter, const std::function<bool(int)>& counts,
                                       int rays = 1440);

struct ArrangementOptions {
    double tolerance = 0;        // points closer than this are one point [m]; 0: 1e-8 of the outline's extent
    double deflection = 0.25e-6; // largest distance of an output polyline from its arc [m]
};

// The arrangement of the parts inside the domain; with a band, its annulus about the origin is painted over
// everything as the face of role "band" and may cover only air. Faces outside every part are air (part -1).
// Face part indices refer to outline.parts and Arrangement::parts. Throws when boundaries cross between
// their polyline points (nearly tangent curves) or the band covers a part.
Arrangement buildArrangement(const SectionOutline& outline, const BandSpec* band, const ArrangementOptions& options = {});

// Polygon section (JSON), lengths in "units" ("mm" or "m", default "mm"), returned in metres:
//   {"units": "mm",
//    "domain": {"box": [x0, y0, x1, y1]} | {"circle": {"center": [x, y], "radius": r}} | {"loop": [[x, y, bulge], ...]},
//    "parts": [{"loops": [[[x, y], [x, y, bulge], ...], ...], "circles": [{"center": [x, y], "radius": r}], "role": ..., ...}]}
// A loop lists its vertices once (it closes by itself); the optional bulge of a vertex shapes the curve to the
// next vertex. The other keys of a part are kept in SectionPart::data.
SectionOutline polygonSection(const Json& json);
SectionOutline readPolygonSection(const fs::path& path);
bool isPolygonSection(const Json& json); // a polygon section rather than an arrangement (readArrangement)

// The arrangement as JSON in the form readArrangement reads, lengths divided by `scale` (0.001: millimetres).
Json arrangementJson(const Arrangement& arrangement, double scale);
} // namespace omfdm::d3
