#pragma once
#include <cmath>
#include <string>
#include <vector>
#include "core.h"
#include "profile.h"

// Meshing a whole 3D rotating machine with Gmsh for the tetrahedral path (tet_machine.h). Gmsh is never linked: this
// writes a .geo script (OpenCASCADE kernel) and runs the user's gmsh executable on it as a separate program, then the
// .msh file is read (tet_mesh.h).
//
// The script imports the solids (a STEP file, or .geo commands that make them), puts them in an air cylinder about the
// z axis, and adds the sliding surface: a surface of revolution through the air gap that divides the air in two, a
// cylinder for a radial gap, a plane for an axial one, or any line in the (r, z) half plane turned about z. It is made of
// quarter faces per segment of that line whose meshes are structured (transfinite): `sectors` equally spaced nodes on
// every ring, rings at the segment ends and evenly between them. All of it is fragmented into one conforming geometry;
// each part becomes a physical volume, the rest of the air one more, the sliding surface a physical surface.
//
// Without a sliding surface the model is one of solids that stand still, or that are moved between two meshes
// (GmshPart::offset): the air may then be a box, and its flat sides may be symmetry planes.
//
// A machine whose parts repeat round the axis may be meshed as one sector of it: cutSector cuts the solids, the air is the
// cylinder's wedge, the sliding surface runs from side to side, and the wedge's two flat sides get the same mesh.
namespace omfdm::d3 {
struct GmshGeometry {
    fs::path step;      // a STEP (or IGES, BREP) file: its solids are 1..n in file order, converted to metres
    std::string script; // or .geo commands (OpenCASCADE factory, metres) that create the solids
};

// A solid of the geometry as Gmsh imports it: its volume tag and bounding box [m] (OpenCASCADE pads it slightly).
struct GmshSolid {
    int tag = 0;
    Vec lo{0, 0, 0}, hi{0, 0, 0};
    // only with probeGmsh's `details`: the volume [m^3], the centroid [m] and the radii about the z axis between which
    // its vertices lie (a cylindrical face has vertices on it, a flat one may come nearer to the axis than they do)
    double volume = 0;
    Vec centroid{0, 0, 0};
    double vertexR0 = 0, vertexR1 = 0;
    int source = 0; // of a cut geometry (cutSector): the solid of the original it is a piece of
    int number() const { return source > 0 ? source : tag; }
};

struct GmshPart {
    std::string name;        // physical volume name (material lookup)
    std::vector<int> solids; // volume tags (STEP: 1-based file order)
    double size = 0;         // largest element size inside [m]; 0: no rule (without a sliding surface: partSize)
    Vec offset{0, 0, 0};     // the solids are moved by this [m] before the model is put together
};

// Elements no larger than `size` in a box, growing outside it by (growth - 1) per unit distance.
struct GmshRefinement {
    Vec lo{0, 0, 0}, hi{0, 0, 0};
    double size = 0;
};

struct GmshMachineSpec {
    GmshGeometry geometry;
    std::vector<GmshPart> parts; // every solid in exactly one part
    // the sliding surface in the air gap (it must cut no solid), one of: a cylinder of this radius, the plane at this z, or
    // a line in the (r, z) half plane [m]. The line's ends run on in their direction to the axis or the air's boundary.
    double slidingRadius = 0;
    double slidingZ = NAN;
    std::vector<ProfilePoint> slidingProfile;
    int sectors = 360;
    double ringSize = 0;         // ring spacing target along the line [m]; 0: twice the gap size
    // without one the model has no rotor
    bool hasSliding() const { return slidingRadius > 0 || !std::isnan(slidingZ) || !slidingProfile.empty(); }
    // the air: a cylinder about z; 0 / NaN: the solids' extent plus `padding`
    double airRadius = 0;
    double airZ0 = NAN, airZ1 = NAN;
    double padding = 0;          // [m]; 0: half the solids' largest radius, of a box their largest extent
    // or (without a sliding surface) a box, its sides at airX0 .. airZ1
    bool airBox = false;
    double airX0 = NAN, airX1 = NAN, airY0 = NAN, airY1 = NAN;
    // flat sides of the air that become physical surfaces of their names: x0, x1, y0, y1 (a box), z0, z1
    std::vector<std::string> sides;
    // element sizes: gapSize at the sliding surface (without one the parts' sizes at their faces), growing by (growth - 1) per
    // unit distance from it up to maxSize
    double gapSize = 0;          // 0: the sliding surface's angular step (at its largest radius within the solids' extent)
    double maxSize = 0;          // 0: 16 gapSize; without a sliding surface a quarter of the solids' largest extent
    double growth = 1.25;
    std::vector<GmshRefinement> refine;
    // one of `sector` equal sectors of the machine: between the half planes at the angles sectorStart [rad] and one 2 pi /
    // sector ahead (the geometry is cutSector's); 0: the whole machine
    int sector = 0;
    double sectorStart = 0;
    double sectorAngle() const { return 2 * 3.14159265358979323846 / (sector > 0 ? sector : 1); }
    int quarters() const { return sector == 0 ? 4 : sector < 4 ? 2 : 1; } // the sliding surface's faces from side to side
    int curvaturePoints = 12;    // elements per 2 pi on curved faces (Mesh.MeshSizeFromCurvature); 0: off
    // Gmsh's Netgen optimiser after meshing (Mesh.OptimizeNetgen). IEEJ-D (2 million tetrahedra): meshing 105 -> 230 s,
    // smallest shape quality 0.0005 -> 0.06, CG 191 -> 152 iterations per step; the mesh serves every step of a sweep.
    bool optimizeNetgen = true;
    std::string airName = "air", slidingName = "sliding";
};

// The sliding surface's sectors must be a multiple of this: every one of its faces and sectors has the same number of them.
inline int sectorMultiple(const GmshMachineSpec& spec) { return spec.quarters() * (spec.sector > 0 ? spec.sector : 1); }

// The solids where their parts' offsets put them.
std::vector<GmshSolid> movedSolids(const GmshMachineSpec& spec, std::vector<GmshSolid> solids);
// Without a sliding surface: the element size of the parts that give none, a twentieth of the solids' largest extent.
double partSize(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);

// The sliding surface's line from boundary to boundary of the air (the axis counts as one).
std::vector<ProfilePoint> slidingLine(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);
// Its rings (r, z) along that line: the line's points and, between them, the solids' axial ends (where the line runs along
// z) and the radii of their vertices (where it runs along r; probeGmsh's `details`), those less than a quarter of the ring
// spacing apart merged; each piece split evenly at about ringSize.
std::vector<ProfilePoint> slidingRings(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);

// About how many tetrahedra the element sizes ask for: the volume over that of a regular tetrahedron of the local size,
// for the sizes of the gap's field or of the parts (solids with their volumes: probeGmsh's `details`), or the tetrahedra at
// the sliding surface's sectors and rings, whichever is most.
// Gmsh's meshes had 0.4 to 1.3 times as many.
double expectedTetrahedra(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);

// The .geo script for the spec (solids from probeGmsh). Checks the parts against the solids and the sliding surface
// against the air; the script itself stops Gmsh with an error when a solid is cut (by the sliding surface or another
// solid) or lies outside the air, or the sliding surface is not found after the fragmentation.
std::string machineGeo(const GmshMachineSpec& spec, const std::vector<GmshSolid>& solids);

// The gmsh executable: `hint` if given, else the OMFDM_GMSH environment variable, gmsh on the PATH, or a FreeCAD
// installation's copy. Empty when none is found.
fs::path findGmsh(const std::string& hint = {});
// Runs gmsh inside `dir` with these arguments (plain ASCII, names relative to dir), its output into dir/logName; throws
// with the log's errors when it fails. OMFDM_MAX_MEMORY_GB limits its memory (runCommand of sysinfo.h).
void runGmsh(const fs::path& gmsh, const fs::path& dir, const std::vector<std::string>& args, const std::string& logName);
// The geometry's solids (writes probe.geo and probe.log into workDir); with `details` also their volumes, centroids and vertex radii.
std::vector<GmshSolid> probeGmsh(const fs::path& gmsh, const GmshGeometry& geometry, const fs::path& workDir, bool details = false);
// The part of a geometry in one sector (GmshMachineSpec::sector): a BREP file with its solids cut to it. Of a part drawn for the
// whole machine as well as of one drawn for the sector alone. Slivers (a millionth of the solid) are left out.
struct SectorGeometry {
    GmshGeometry geometry;         // workDir/sector.brep
    std::vector<GmshSolid> solids; // its solids with their details, each with its source
    std::vector<GmshSolid> whole;  // the solids before, with their details
};
SectorGeometry cutSector(const fs::path& gmsh, const GmshGeometry& geometry, int count, double start, const fs::path& workDir);
// The spec for the cut geometry: every part with the pieces of its solids, without the parts that have none in the sector.
// Checks the parts against the solids as they were.
GmshMachineSpec sectorSpec(GmshMachineSpec spec, const SectorGeometry& cut);
// The solids' surfaces as triangles, for pictures: workDir/surface.msh (format 2.2, ASCII, metres), where physical surface
// k + 1 holds the faces of solids[k].
void writeSurfaceMesh(const fs::path& gmsh, const GmshGeometry& geometry, const std::vector<GmshSolid>& solids, const fs::path& workDir);
// Whether this gmsh was built with the Netgen optimiser (Debian's and Ubuntu's packages are not: Mesh.OptimizeNetgen is
// an error there). Its answer is kept in workDir/gmsh_info.log.
bool gmshHasNetgen(const fs::path& gmsh, const fs::path& workDir);
// Writes machine.geo into workDir and meshes it into workDir/machine.msh (format 4.1 binary; log gmsh.log), copied to
// `msh` when that is elsewhere. Returns whether the Netgen optimiser ran: spec.optimizeNetgen, and gmsh has it.
// `solids`: as probeGmsh found them (before the offsets).
bool meshMachine(const fs::path& gmsh, GmshMachineSpec spec, const std::vector<GmshSolid>& solids, const fs::path& workDir,
                 const fs::path& msh);
// Puts the model together without meshing it (workDir/check.geo, check.log): throws where a solid is cut or lies outside
// the air.
void checkMachineGeometry(const fs::path& gmsh, GmshMachineSpec spec, const std::vector<GmshSolid>& solids, const fs::path& workDir);
} // namespace omfdm::d3
