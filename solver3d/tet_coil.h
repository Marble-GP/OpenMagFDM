#pragma once
#include <set>
#include <stdexcept>
#include "tet.h"

// Coils from the conductor volumes of a tetrahedral mesh (the solids of a CAD model). In each connected conductor the
// direction of the current comes from a conduction problem in it (unit conductivity, insulated walls), so the current
// follows the coil's own shape (bends, end windings, skewed sides) without a drawn path.
//
// A conductor is one of:
//   Terminals: it reaches the Dirichlet part of the exterior boundary (tangential A given, flux parallel to it) in
//     exactly two patches, as a coil cut by a flux-parallel symmetry plane or a bar through the whole model: the current
//     enters through one and leaves through the other (potential 1 and 0 on them).
//   Ends: it lies inside the model and has no hole: a bar with two flat end faces across its axis, as a coil side
//     whose end windings are not drawn (a stack-only CAD model). The axis is CoilOptions::reference when given, else the
//     bar's largest principal direction (give the reference for bars about as long as they are wide). The current runs
//     from end to end; where it leaves the conductor the source projection closes it (TetModel::divergentWindings), as
//     the prisms' confined coil sides. Such conductors must not be TetModel::conductor (that would close it inside).
//     A hairpin (a U whose two legs end in one plane across the axis, the other end bent, flat or not) is open too: the
//     current enters through one leg's end and leaves through the other's (a conductor forking into two prongs is taken
//     the same way). An end plane with more separate faces, or two in each end plane, is refused.
//   Loop: one hole and no terminals, a coil with its end windings: the current circulates. Its field is the harmonic
//     field of the conductor: a closed edge cochain that is not a gradient (one unit around the hole), made
//     divergence-free in the conductor.
// In a sector of a machine (TetMesh::sector) a conductor from side to side that meets itself there is a Loop round the axis
// (its area and densities those of the whole ring, its length the sector's part). Another one may touch the sides, or go on
// through them (ConductorParts::next): the sector then holds pieces of it and of its copies. Put together, the copies'
// pieces turned to where the conductor has them, they are one conductor, and it is that one whose kind, sense, area and
// length are found; a piece's density is turned back (and reversed for every anti-periodic side between). One whose current
// would go through a side to nowhere is refused.
// More holes, terminals together with a hole, other terminal counts, ends on a natural boundary and open conductors
// without two flat ends are refused.
//
// Each tetrahedron gets a constant current density per ampere of net current: the conduction field E itself (solid
// conductors), or its direction with a uniform magnitude (stranded, a wound coil). area = int |E| dV for a unit
// potential difference (or period), the net current per unit current density: a stranded coil of section S carries
// I / S exactly in its straight parts. length = volume / area is the mean path length.
//
// Sense: CoilOptions::reference, else automatic. The net current int J dV (Terminals, Ends) or the magnetic moment
// 1/2 int x x J dV (Loop) is made positive along whichever of +z, the outward radius and the counter-clockwise tangent
// at the conductor's centroid it is most aligned with: a coil side along z carries +z current, a tooth coil of a radial
// machine has its moment outward, an axial machine's coil or a ring about the axis has it along +z. A hairpin's net
// current lies across its axis: its sense is always automatic (the reference only gives the axis), so in a radial
// machine its leg ahead counter-clockwise (or the outer one) carries +z current when its legs point to +z.
namespace omfdm::d3 {
struct CoilOptions {
    bool stranded = true; // wound coil: uniform |J|; false: solid conductor (the conduction field)
    Vec reference{0, 0, 0}; // positive sense of the current (Terminals, Ends) or of the moment (Loop); zero: automatic.
                            // Ends: also the axis (a hairpin's sense stays automatic)
};

struct Conductor {
    enum class Kind { Terminals, Ends, Loop };
    Kind kind = Kind::Ends;
    int material = 0;          // ConductorParts::material where it is at home (`turn` 0)
    bool around = false;       // of a sector mesh: it goes round the axis from side to side, one conductor with its copies
    std::vector<size_t> tets;  // ascending
    std::vector<int> turn;     // of one that goes on through a sector's sides, per tetrahedron: the sectors from home to where
                               // the conductor has it (empty: 0)
    std::vector<Vec> density;  // J per tetrahedron for a net current of 1 A [A/m^2 per A]
    double volume = 0;         // [m^3]
    double area = 0;           // net current per unit current density [m^2]
    double length = 0;         // volume / area [m]
    Vec centroid{0, 0, 0};
    Vec sense{0, 0, 0};        // int J dV [m] (Terminals, Ends) or the moment 1/2 int x x J dV [m^2] (Loop) per ampere
};

// Which tetrahedra are conductors, and of which material: two that share a face are of one conductor when they are of one
// material.
struct ConductorParts {
    std::vector<int> material; // per tetrahedron; -1: no conductor
    // Of a sector, per tetrahedron: the material of its copy one sector on, -1 when that is not known. A conductor goes on
    // through a side into the piece whose neighbour there is a copy of the conductor's material. Empty: none goes on.
    std::vector<int> next;
};
struct ConductorError : std::runtime_error {
    ConductorError(int of, const std::string& what) : std::runtime_error(what), material(of) {}
    int material;
};

// The connected conductors (tetrahedra joined through faces) among the marked tetrahedra, in the order of their first
// tetrahedron. naturalSurfaces: the model's natural surface groups (TetModel::naturalSurfaces); exterior faces outside
// them are Dirichlet.
std::vector<Conductor> findConductors(const TetMesh& mesh, const std::vector<uint8_t>& inside, const std::set<int>& naturalSurfaces = {},
                                      const CoilOptions& options = {});
// The same of several materials. One that goes on through a sector's sides is at home where its first material is. Throws
// ConductorError.
std::vector<Conductor> findConductors(const TetMesh& mesh, const ConductorParts& parts, const std::set<int>& naturalSurfaces = {},
                                      const CoilOptions& options = {});

// The conductor as a winding (TetModel::windings) carrying `scale` times its density per ampere (turns, sign).
TetWinding conductorWinding(const Conductor& conductor, double scale = 1);
} // namespace omfdm::d3
