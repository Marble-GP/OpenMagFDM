#pragma once
#include <iosfwd>
#include "machine_case.h"

// The whole-3D route of MagFEM3D (mesh_3d in the analysis YAML): the machine's tetrahedral mesh (Gmsh's from the CAD
// file, or a given mesh) with its sliding surface, the materials of its physical volumes, coils from the winding
// materials' conductors (tet_coil.h), and the rotor steps; the torque by virtual work with a weight falling across the
// air gap, the flux linkages as in the prism route.
namespace omfdm::d3 {
// Runs the case (c.tetModel) into `output` (the input snapshot is there already): Mesh/ (Gmsh's files, the mesh check),
// Torque/, FluxLinkage/, Fields/, and report's mesh, coils, torque, solver and steps. Returns 0 when done (or the mesh
// only), 2 when a step did not converge; throws on an error.
int runTetCase(const MachineCase& c, const fs::path& output, bool meshOnly, Json& report, std::ostream& log);

// The mesh's named groups by their part in the case; throws when a name of one is missing in the other.
struct CaseGroups {
    int sliding = -1;            // the sliding surface's physical surface
    std::vector<int> rotor;      // the physical volumes that turn
    std::set<int> natural;       // the natural physical surfaces
    std::map<int, int> material; // physical volume -> index into MachineCase::materials (-1: air, or named by the rotor list only)
};
CaseGroups caseGroups(const MachineCase& c, const TetMesh& mesh);
} // namespace omfdm::d3
