#pragma once
#include <vector>
#include "prism.h"
#include "profile.h"
#include "tet.h"

// Rotating machines meshed in 3D as a whole (tet_mesh.h, tet.h): the rotor turns about the z axis by whole steps of a
// structured sliding surface in the air gap, as the band of the prism path does in 2D sections.
namespace omfdm::d3 {
// The sliding surface: a surface of revolution about the z axis (a cylinder for a radial gap, a plane annulus for an
// axial gap, a cone, or several of them joined) whose triangulation is a structured grid: every ring (circle about z)
// carries `sectors` equally spaced nodes and the triangulation repeats with every angular step. Where the surface meets
// the axis its ring is the one node there. The rotor side's tetrahedra take the surface's nodes `steps` sectors ahead
// after a turn by `steps` steps; nothing else of the mesh changes.
//
// In a machine's sector (TetMesh::sector) the surface is the part of it between the sides. The rotor's tetrahedra have
// nodes of their own on it (MachineMesh::rotorSurface), which turn with the rotor and stand for the surface's nodes where
// they come to lie, some sectors on. So the sector's rotor is always the same piece of the machine, wherever it has turned.
struct SlidingSurface {
    int sectors = 0, rings = 0; // the angular steps of the full turn
    int window = 0;             // the steps between the sides of a sector (a whole machine: all of them)
    int stride() const { return window < sectors ? window + 1 : sectors; } // the nodes of a ring
    std::vector<int> node;  // ring * stride + sector -> mesh node (sector index counter-clockwise; a ring on the axis repeats its node)
    std::vector<int> faces; // its triangles, indices into TetMesh::faces
    std::vector<ProfileSegment> profile; // its section: the lines between neighbouring rings
    // The radius of a cylinder about the axis; 0 when the surface is none.
    double cylinderRadius() const;
    double step() const { return 2 * 3.14159265358979323846 / sectors; }
};

struct MachineMesh {
    TetMesh mesh;                   // rotor at its initial position
    SlidingSurface sliding;
    std::vector<int> rotorSurface;  // of a sector: the rotor's own nodes on the surface, as sliding.node
    std::vector<int> slidingIndex;  // per node: ring * stride + sector on the sliding surface (axis: sector 0), or -1
    std::vector<uint8_t> rotorTet;  // per tetrahedron: on the rotor side
    std::vector<uint8_t> rotorNode; // per node: turns with the rotor (the sliding surface's nodes do not, but rotorSurface's)
    std::vector<uint8_t> rotorFace; // per file face: a face of rotor tetrahedra off the sliding surface
};

// From a finished mesh whose sliding surface triangles are the file faces of the surface group `slidingGroup` (inner
// faces between the two sides): the rotor side is every tetrahedron connected (through faces off the sliding surface) to
// a tetrahedron of the volume groups `rotorGroups`. Checks the structure: rings of equally spaced nodes, the same count
// on every ring, a triangulation that repeats with every step, one rotor and one stator tetrahedron at every sliding
// triangle, and no node shared by the two sides off the surface. A sector (TetMesh::setSector) may be one sector of such a
// surface: its rings run from side to side.
MachineMesh machineMesh(TetMesh mesh, int slidingGroup, const std::vector<int>& rotorGroups);

// The mesh with the rotor turned counter-clockwise about +z by `steps` sectors (any integer). Node numbering is kept
// (rotor nodes move, the sliding surface's nodes stay); tetrahedra keep their order. In a sector the edges keep their
// numbers too.
TetMesh rotatedMesh(const MachineMesh& machine, int steps);

// Of a sector: how the edge values of a solution start the next one when the rotor turns `steps` steps further, to the
// position `to`. The rotor's edges keep theirs, but for those that end on the sliding surface: these meet other edges of
// it, whose values are the stator's, and take the difference of the potential along the surface between the two places.
std::vector<double> turnedStart(const MachineMesh& machine, const std::vector<double>& a, int steps, int to);

// Stress of tetrahedron t at flux density B for the virtual work of a deformation (prismStress's formula): with its law's
// H = dw/dB (B-H curve, lamination) T_ij = H_i B_j - M0_i B_j - B_i M0_j - (H . B - w - M0 . B) delta_ij (M0 = 0 without
// a magnet): the Maxwell stress nu0 (B B - |B|^2 I / 2) in air.
void tetStress(const TetModel& model, size_t t, const Vec& B, double T[3][3]);

// Torque about the z axis on everything where the weight psi (per node) is 1, by virtual work: the rotor side moves by
// psi(x) (e_z x x) dtheta, T = -sum_t int sigma_ij d_j (psi v_i) dV. psi must be 1 on the rotor, 0 on the stator and vary
// only in air or in tetrahedra the stress of tetStress describes. In a radial gap with psi falling linearly in r from 1 at
// r1 to 0 at r2 (radialWeight) this is Arkkio's formula 1/(mu0 (r2 - r1)) int r Br Btheta dV.
double virtualWorkTorque(const TetModel& model, const std::vector<Vec>& B, const std::vector<double>& psi);
// psi per node: 1 for r <= r1, 0 for r >= r2, linear in r between (r = distance from the z axis).
std::vector<double> radialWeight(const TetMesh& mesh, double r1, double r2);
// The nodes' distances from the sliding surface [m], negative on the stator side (a turn does not change them), and
// where asked the radius of the surface's nearest point.
std::vector<double> slidingDistance(const MachineMesh& machine, std::vector<double>* footRadius = nullptr);
// psi per node from those distances: 0 up to `from`, 1 from `to` on, linear between. For a gap of any shape, from the
// stator's distance (negative) to the rotor's.
std::vector<double> gapWeight(const std::vector<double>& distance, double from, double to);

// The prisms of a prism mesh split into three tetrahedra each, conforming. With slideAngle (per section node its angular
// index on a sliding circle of `sectors` steps, -1 elsewhere) the split repeats with every step round that circle, so
// the extruded circle is a sliding surface: its triangles are added as file faces of entity and group `slidingGroup`.
// The entity (and volume group) of a tetrahedron is its section triangle's region + 1. A periodic section gives a sector.
TetMesh tetsFromPrisms(const PrismMesh& prisms, const std::vector<int>& slideAngle, int sectors, int slidingGroup);
} // namespace omfdm::d3
