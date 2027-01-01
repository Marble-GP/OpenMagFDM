#pragma once
#include <optional>
#include "tet_case.h"
#include "tet_machine.h"

// What the runs of whole 3D models have in common, with a rotor (tet_case.cpp) and without one (tet_solids.cpp): the
// materials, coils and force bodies of a mesh, the model of a step and the files of its results.
//
// A sector model (MachineCase::sector) holds one of the machine's equal parts. Its results are the whole machine's: `count`
// times the sector's torque, energies and forces along z, and the linkages of all the coils, whose copies in the other
// sectors have the sector's flux density turned and, when it is anti-periodic, of the other sign in every second one.
namespace omfdm::d3 {
using Warn = std::function<void(const std::string&)>;

// What the parts of a sector model are in the other sectors, from a CAD file of the whole machine: per volume of the mesh
// (elementary tag) the materials of its copies 0 (itself) .. count - 1 sectors on (index into MachineCase::materials, -1:
// none). Empty for a whole machine, and where the file has the sector alone: the copies are then the same materials.
using SectorCopies = std::map<int, std::vector<int>>;

struct TetCoil {
    Conductor conductor;
    bool rotor = false; // on the rotor's side
    int group = 0;      // index into TetParts::coilGroups
};
// Coils that are the same materials in every sector: a winding of the model each
struct CoilGroup {
    int material = -1;
    std::vector<int> copies; // as SectorCopies'; empty: the same material (a whole machine: no copies)
};

struct TetParts {
    MachineMesh machine;                    // without a rotor: no sliding surface, nothing on the rotor's side
    std::vector<int> material;              // per tetrahedron: index into MachineCase::materials, -1: none (vacuum)
    size_t unnamed = 0;                     // tetrahedra in no named physical volume
    SectorCopies copies;
    // the coils: the conductors of every winding material
    std::vector<std::vector<TetCoil>> coils; // per material
    std::vector<CoilGroup> coilGroups;       // TetModel::windings, in the order of their materials
    std::vector<double> area;                // per material: its conductors' net current per unit current density [m^2], all sectors'
    std::vector<int> windings;               // the materials with coils, in a sector model also those of the copies alone
    bool divergent = false;                  // some conductor has open ends
    std::vector<uint8_t> conductor;          // the closed ones' tetrahedra (TetModel::conductor)
    // the materials' laws, with the rotor at angle 0 and no currents; `model` names no mesh
    TetModel model;
    std::vector<Vec> magnetization; // empty: no magnets
    bool sheetsTurn = false;        // laminated iron on the rotor whose sheets are not stacked along the axis
    bool nonlinear = false;
    std::vector<std::optional<LaminatedLaw>> laws; // per material: they own the laminated curves
    // force bodies, a body per solid material and side of the sliding surface; empty when no material has calc_force
    std::vector<int> body;
    std::vector<uint8_t> kind; // ContactKind

    const TetMesh& mesh() const { return machine.mesh; }
    int count() const { return std::max(1, mesh().sector.count); } // the parts of the machine of which the mesh is one
};

// The solids of the case's CAD file; those of a sector model cut to it, then `spec` is the one for them. Fills the copies and
// warns where the file does not repeat from sector to sector.
std::vector<GmshSolid> tetCaseSolids(const MachineCase& c, const fs::path& gmsh, GmshMachineSpec& spec, const fs::path& dir, bool details, SectorCopies& copies,
                                     std::ostream& log, const Warn& warn);
// Makes the finished mesh of a sector model a sector.
void setCaseSector(const MachineCase& c, TetMesh& mesh);
// Warns where a part and its copies are not of the same law or magnetised alike. offset: as setTetLaws'.
void checkCopies(const MachineCase& c, const TetParts& p, const Warn& warn, const std::vector<Vec>& offset = {});
// The same of the coils' current densities at a step; `told` keeps a pair of materials from being named twice.
void checkCopyCurrents(const MachineCase& c, const TetParts& p, int step, const std::vector<double>& jz, std::set<std::string>& told, const Warn& warn);
// The whole machine's forces from the rows of the mesh (tetBodyForces).
std::vector<BodyForce> machineForces(const TetParts& p, std::vector<BodyForce> rows);

// The mesh's parts by the materials (without coils, laws and bodies).
TetParts tetParts(const MachineCase& c, MachineMesh machine, const CaseGroups& groups);
// Counts, shape quality and volumes of the mesh; warns of badly shaped tetrahedra (advice: how to get better ones).
Json tetMeshReport(const MachineCase& c, const TetParts& p, const std::string& advice, const Warn& warn);
// The coils; returns the report's `coils` (null without windings).
Json findTetCoils(const MachineCase& c, TetParts& p, std::ostream& log);
// The laws and magnets. offset: per material how far its parts have moved [m] (empty: they stand where they were drawn);
// their magnets have moved with them.
void setTetLaws(const MachineCase& c, TetParts& p, const std::vector<Vec>& offset = {});
// The force bodies, named in `table` (which stays as it is when it has its bodies already).
// In a sector model a body is a material's part with its copies, named by all their materials.
void setTetBodies(const MachineCase& c, TetParts& p, ForceTable& table, const Warn& warn);
// Adds the coils' currents to the model of a step: jz per winding [A/m^2], the rotor turned by `angle`.
void setTetCurrents(const TetParts& p, const std::vector<double>& jz, double angle, TetModel& model);
// The current densities of a step, per winding.
std::vector<double> tetCurrents(const MachineCase& c, const TetParts& p, int step, double rotorAngle);

// Stops before Gmsh makes a mesh that is clearly too large; checkTetMemory looks at the mesh itself.
void checkBeforeMeshing(const MachineCase& c, double expected, const std::string& coarsen, bool meshOnly);
void checkTetMemory(const MachineCase& c, const TetParts& p, const std::string& coarsen, bool meshOnly, Json& report, std::ostream& log);
// The Gmsh executable and the geometry of the case's CAD file (a .geo script or a file of solids).
fs::path tetGmsh(const TetCaseSpec& ts);
GmshGeometry tetGeometry(const TetCaseSpec& ts);

// The Newton and linear options of tetrahedral steps.
MagnetoOptions tetLinearOptions(const MachineCase& c);
NewtonOptions tetNewtonOptions(const MachineCase& c);

std::ofstream csvFile(const fs::path& path);
// FluxLinkage/flux_linkage.csv and winding_linkage.csv
class TetLinkages {
public:
    void open(const MachineCase& c, const TetParts& p, const fs::path& output);
    void write(const MachineCase& c, const TetParts& p, int step, const std::vector<double>& jz, const std::vector<double>& linkage);

private:
    std::ofstream flux_, windings_;
};
// The materials per tetrahedron as drawn: the rotor's are those of its copy `back` whole sectors behind (writeTetFields).
std::vector<int> drawnMaterials(const TetParts& p, int back);
// Fields/step_NNNN.vtu with the case's field arrays. A sector model whose rotor has turned past `back` whole sectors is drawn
// with the copy of it that is next to the stator then: on the mesh `drawn`, its fields turned back by them.
void writeTetFields(const MachineCase& c, const TetParts& p, const fs::path& output, int step, const TetMesh& mesh, const TetModel& model, const TetResult& r,
                    const TetMesh* drawn = nullptr, int back = 0);

// The losses per tetrahedron (CaseIronLoss::finish) on a mesh, with its materials
void writeTetLosses(const std::vector<int>& material, const TetMesh& mesh, const fs::path& file,
                    std::vector<std::pair<std::string, const std::vector<double>*>> densities);

// The run of a model without a rotor (tet_solids.cpp).
int runTetSolids(const MachineCase& c, const fs::path& output, bool meshOnly, Json& report, std::ostream& log);
} // namespace omfdm::d3
