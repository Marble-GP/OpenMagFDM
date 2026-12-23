#pragma once
#include <string>
#include "prism.h"

// Cross-section mesh for the prism solver: a constrained Delaunay triangulation (CDT with Ruppert
// refinement) of a planar arrangement, except in the air gap, where a structured cylindrical band
// (r, theta) replaces it. The band's two circles are edges of the arrangement; its nodes on them are
// fixed (the refinement never splits them), and arrangement vertices on the circles (slot corners)
// take the nearest band node. The rotor side turns by whole angular steps of the band (rotatedSection).
namespace omfdm::d3 {
// Planar arrangement of a section (all parts split against each other, so a shared boundary is one
// edge), as written by tools/bench_ieej/export_arrangement.py.
struct Arrangement {
    struct Edge {
        int a = -1, b = -1;                            // end vertices (a == b: closed curve)
        std::vector<std::array<double, 2>> points;     // polyline from a to b, ends included
    };
    struct Face {
        std::string role;                              // free text; "band" marks the air-gap annulus
        int part = -1;                                 // index into `parts`, -1 for air and band
        std::array<double, 2> sample{};                // a point inside the face
        double area = 0;
    };
    std::vector<std::array<double, 2>> vertices;
    std::vector<Edge> edges;
    std::vector<Face> faces;
    Json parts;                                        // per-part data carried through (role, phase, angle)
};
// Reads the JSON arrangement; lengths are multiplied by `scale` (0.001 for millimetres).
Arrangement readArrangement(const fs::path& path, double scale);

struct BandSpec {
    double rInner = 0, rOuter = 0; // radii of the band circles [m]
    int layers = 4;                // radial cells (>= 2; the sliding circle is level layers / 2)
    int sectors = 1440;            // angular steps over the full turn
    bool outerRotor = false;       // the rotor is outside the band (r >= rOuter), the stator inside
};

// One of `count` equal sectors of the full turn: from `start` [rad], a whole number of band steps, counter-clockwise
// through 2 pi / count, the field periodic or anti-periodic (`anti`) from sector to sector (TriMesh2D::periodic).
// count 0: the full turn.
struct SectorSpec {
    int count = 0;
    bool anti = false;
    double start = 0;
};

struct SectionMeshOptions {
    double gapSize = 0;      // element size next to the band [m]; 0: the band's angular step at rOuter
    double maxSize = 0;      // largest element size [m]; 0: 16 gapSize
    double growth = 1.25;    // element size grows by (growth - 1) per unit distance from the band
    double minAngleDeg = 25; // Ruppert target outside the band
    double deflection = 1e-6; // largest distance of a curved boundary from its chords [m]
    int maxNodes = 2000000;
    // Per arrangement face (by index; missing or 0: no rule) [m]: the longest triangle edge inside the face, and the
    // element size on the face's boundary, growing by (growth - 1) per unit distance from it on both sides. The element
    // size is the smallest of these and the band's; next to the band circles it stays at least the band step (the
    // refinement must not split them), the bound shrinking by max(growth - 1, 0.25) per unit distance.
    std::vector<double> faceMaxSize, faceEdgeSize;
    // A sector model: the arrangement is the sector's (sectorOutline in section_geometry.h), the band spans the sector's
    // band steps, and the copy side is meshed as the master side turned (a refinement that splits either side is redone
    // with both sampled at every radius split).
    SectorSpec sector;
};

struct SectionMesh {
    TriMesh2D mesh;                       // region = arrangement face index (the band face for band triangles)
    BandSpec band;
    SectorSpec sector;                    // a sector model (mesh.periodic holds its side pairs)
    int firstStep = 0, steps = 0;         // the band nodes on a circle are at (firstStep + j) 2 pi / band.sectors, j < steps
                                          // around the full turn, j <= steps in a sector (steps = band.sectors / count)
    int bandFace = -1;
    int slideLevel = 0;
    // band node indices per band step on the sliding circle (from firstStep): rotor copy and stator copy
    std::vector<int> slideRotor, slideStator;
    std::vector<uint8_t> rotorSide;       // per node: turns with the rotor
    double minAngleDeg = 0;               // smallest triangle angle outside the band
    size_t cdtTriangles = 0, bandTriangles = 0;
};
// The arrangement triangulated on its own points alone, for pictures (region = face index).
TriMesh2D plainSection(const Arrangement& arrangement);

SectionMesh buildSectionMesh(const Arrangement& arrangement, const BandSpec& band, const SectionMeshOptions& options);

// The band's sector count from the air gap (gap_band.sectors: auto). The relative error of the Arkkio torque from the
// band's angular step s at its middle radius R, with g the gap between the magnetic parts on either side, stayed below
// 0.85 (s / g)^2 sqrt(g / R) on surface-magnet machines (gaps 0.25 to 2 mm, radii 10 to 30 mm, open and narrow slots,
// 4 band layers, the default grading) and on IEEJ-D (bound 0.66 / 0.17 % at 1440 / 2880 sectors, error 0.55 / 0.06 %).
// The estimate needs the fewest sectors that keep the bound within `tolerance` and the band's polygons within
// `deflection` of their circles, a multiple of `multiple`. Up to twice that it takes the fewest whose nodes lie
// within a quarter step of the arrangement's vertices on the band circles (`vertexAngles`, as bandVertexAngles: the
// mesher moves the nearest node onto each; half a step distorts the band's cells and may fail the mesh), else the
// nearest; it throws when that is more than 0.4 steps away or two vertices of a circle are next to one node.
struct BandSectorEstimate {
    int sectors = 0;
    int forError = 0, forDeflection = 0; // the fewest for the error bound and for the deflection
    double bound = 0;                    // the error bound at `sectors`
    double snap = 0;                     // bandSnap at `sectors`
};
double bandTorqueErrorBound(const BandSpec& band, double gap, int sectors);
BandSectorEstimate estimateBandSectors(const BandSpec& band, double gap, double tolerance, double deflection, int multiple,
                                       const std::vector<double>& vertexAngles = {});
// The angles of the arrangement's vertices on the band circles (those the mesher moves onto band nodes): one turn per
// circle, [0, 2 pi) on the inner circle and [2 pi, 4 pi) on the outer [rad]. bandSnap: their largest distance from the
// nodes of `sectors` steps [band steps, 0 to 0.5]; 0.5 when two vertices of a circle are next to one node, or next to
// neighbouring nodes and within 0.2 steps of each other after the move (the mesher's order check).
std::vector<double> bandVertexAngles(const Arrangement& arrangement, const BandSpec& band);
double bandSnap(const std::vector<double>& vertexAngles, int sectors);

// The section with the rotor side turned by `steps` band steps (counter-clockwise): rotor-side nodes
// rotate, the rotor copy of the sliding circle merges with the stator copy `steps` further on. In a sector the
// rotor turns by steps mod the sector's steps (a whole sector is the same section, with the rotor's sources of the
// other sign when anti-periodic): the rotor nodes that pass the stator's copy side become copies of the stator's
// sliding nodes that far from its master side. With baseNode: per node of the result, its node in section.mesh (the
// stator's sliding node for a rotor sliding node merged with it).
TriMesh2D rotatedSection(const SectionMesh& section, int steps, std::vector<int>* baseNode = nullptr);

// VTK XML unstructured grid (.vtu, raw appended binary) of the section (triangles, region) or of a
// prism mesh (wedges, region of the section triangle and optional per-prism vectors and scalars).
void writeSectionVtu(const fs::path& path, const TriMesh2D& mesh);
void writePrismVtu(const fs::path& path, const PrismMesh& mesh,
                   const std::vector<std::pair<std::string, const std::vector<Vec>*>>& vectors = {},
                   const std::vector<std::pair<std::string, const std::vector<double>*>>& scalars = {});
} // namespace omfdm::d3
