#pragma once
#include <optional>
#include "tet_case.h"
#include "tet_machine.h"

// What the runs of whole 3D models have in common, with a rotor (tet_case.cpp) and without one (tet_solids.cpp): the
// materials, coils and force bodies of a mesh, the model of a step and the files of its results.
namespace omfdm::d3 {
struct TetCoil {
    Conductor conductor;
    bool rotor = false; // on the rotor's side
};

struct TetParts {
    MachineMesh machine;                    // without a rotor: no sliding surface, nothing on the rotor's side
    std::vector<int> material;              // per tetrahedron: index into MachineCase::materials, -1: none (vacuum)
    size_t unnamed = 0;                     // tetrahedra in no named physical volume
    // the coils: the conductors of every winding material
    std::vector<std::vector<TetCoil>> coils; // per material
    std::vector<double> area;                // per material: its conductors' net current per unit current density [m^2]
    std::vector<int> windings;               // the materials with coils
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
};

// The mesh's parts by the materials (without coils, laws and bodies).
TetParts tetParts(const MachineCase& c, MachineMesh machine, const CaseGroups& groups);
// Counts, shape quality and volumes of the mesh; warns of badly shaped tetrahedra (advice: how to get better ones).
Json tetMeshReport(const MachineCase& c, const TetParts& p, const std::string& advice, const std::function<void(const std::string&)>& warn);
// The coils; returns the report's `coils` (null without windings).
Json findTetCoils(const MachineCase& c, TetParts& p, std::ostream& log);
// The laws and magnets. offset: per material how far its parts have moved [m] (empty: they stand where they were drawn);
// their magnets have moved with them.
void setTetLaws(const MachineCase& c, TetParts& p, const std::vector<Vec>& offset = {});
// The force bodies, named in `table` (which stays as it is when it has its bodies already).
void setTetBodies(const MachineCase& c, TetParts& p, ForceTable& table, const std::function<void(const std::string&)>& warn);
// Adds the coils' currents to the model of a step: jz per winding [A/m^2], the rotor turned by `angle`.
void setTetCurrents(const TetParts& p, const std::vector<double>& jz, double angle, TetModel& model);
// The current densities of a step, per winding.
std::vector<double> tetCurrents(const MachineCase& c, const TetParts& p, int step, double rotorAngle);
Vec turnedAboutZ(const Vec& v, double cosine, double sine);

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
// Fields/step_NNNN.vtu with the case's field arrays
void writeTetFields(const MachineCase& c, const TetParts& p, const fs::path& output, int step, const TetMesh& mesh, const TetModel& model, const TetResult& r);

// The losses per tetrahedron (CaseIronLoss::finish) on a mesh, with its materials
void writeTetLosses(const std::vector<int>& material, const TetMesh& mesh, const fs::path& file,
                    std::vector<std::pair<std::string, const std::vector<double>*>> densities);

// The run of a model without a rotor (tet_solids.cpp).
int runTetSolids(const MachineCase& c, const fs::path& output, bool meshOnly, Json& report, std::ostream& log);
} // namespace omfdm::d3
