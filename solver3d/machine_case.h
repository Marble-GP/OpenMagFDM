#pragma once
#include <iosfwd>
#include <set>
#include "machine.h"
#include "section_image.h"

// A rotating machine on the prism mesh from an analysis YAML with `dimension: 3` (docs/CONFIGURATION_3D.md):
// the section (a polygon section, a label image or the section of a CAD file), the air-gap band, the section
// mesh, the stack, the materials in the 2D format and the rotor steps. MagFEM3D reads it and writes the
// result folder.
namespace omfdm::d3 {
// Numbers and expressions of the YAML: tinyexpr text in which $name stands for a user variable (from
// `variables`, which may use each other), a constant ($pi, $e, $mu0) or a runtime value (such as $step).
class Expressions {
public:
    Expressions() = default;
    explicit Expressions(const YAML::Node& variables);
    double value(const std::string& text, const std::map<std::string, double>& runtime = {}, const std::string& what = "") const;
    double value(const YAML::Node& node, const std::map<std::string, double>& runtime = {}, const std::string& what = "") const;
    // the text with every $name replaced by its value (for expressions with variables of their own, such as x and y)
    std::string substitute(const std::string& text, const std::map<std::string, double>& runtime = {}, const std::string& what = "") const;

private:
    std::map<std::string, std::string> text_;
    mutable std::set<std::string> resolving_;
};

struct CaseMaterial {
    std::string name;
    bool hasRgb = false;
    std::array<int, 3> rgb{};
    double mur = 1;
    std::shared_ptr<const BHCurve> bh;
    // M0 [A/m] at a point of the section with the rotor at angle 0 (null: no magnet)
    std::function<std::array<double, 2>(const std::array<double, 2>&)> magnetization;
    std::string jz;       // current density along +z [A/m^2]: an expression of $step and $A (the material's section area)
    bool winding = false; // a group of coil sides with its current (jz) and flux linkage
    double stackingFactor = 1;   // laminated iron (MachineMaterial::stackingFactor)
    bool laminateInPlane = true;
    bool calcForce = false;      // report the force on this material (Forces/forces.csv)
    bool air() const { return mur == 1 && !bh && !magnetization && !winding; }
};

struct PartRule {
    std::vector<std::pair<std::string, std::string>> match; // part key and value (all must agree)
    std::string material;
};
struct FluxEntry {
    std::string name, a, b; // flux linkage: mean over material a minus mean over material b (either may be empty)
};

struct MachineCase {
    fs::path source; // the YAML
    Expressions expressions;
    std::string sectionKind; // "polygons", "image" or "cad"
    fs::path sectionFile;
    // image route (polar: a polar label image, resampled onto square pixels of `pixel`; 0 = the polar pixel at the band)
    double pixel = 0;
    bool polar = false;
    PolarGrid polarGrid;
    bool hasOrigin = false;
    std::array<double, 2> origin{};
    std::array<int, 3> airRgb{255, 255, 255};
    ImageFitOptions fit;
    // CAD route (lengths in metres)
    double cadZ = 0;
    bool hasBox = false;
    std::array<double, 4> box{};
    fs::path partData;
    double deflection = 2e-7, fitTolerance = 1e-7, cornerDeg = 20, stlUnit = 1e-3;
    std::vector<PartRule> partRules;

    BandSpec band;
    // section.sector: one of `count` sectors (start in radians); count 0: the full section
    SectorSpec sector;
    SectionMeshOptions mesh;
    // section_mesh.parts: material name (or air: the faces of no material) -> max_size, edge_size [m] (0: none)
    std::vector<std::pair<std::string, std::array<double, 2>>> meshParts;
    // stack and the air above and below
    double z0 = 0, z1 = 0;
    int layers = 2;
    double gradeFirst = 0, gradeRatio = 1; // graded stack layers (gradeFirst > 0 replaces `layers`)
    int airLayers = 0;
    double airRatio = 1.5, airLength = 0;
    bool actualEnds = false;               // parts keep their own z range (part data); coils as coilEnds
    MachineModel::CoilEnds coilEnds = MachineModel::CoilEnds::Extended;
    double coilOverhang = 0, ringLength = 0.01;
    std::vector<double> extraLevels;

    std::vector<CaseMaterial> materials;
    MagnetoOptions linear;
    NewtonOptions newton;
    int stepSplits = 3; // MachineModel::stepSplits
    bool warmStart = true;
    int totalSteps = 1;
    int bandStepsPerStep = 0; // rotor turn per step in band steps
    int initialBandSteps = 0; // rotor angle at step 0 in band steps
    bool virtualWork = false;
    std::vector<FluxEntry> flux;
    bool fields = true;
    int fieldEvery = 1;
    int threads = 0;
    std::vector<std::string> warnings;

    int material(const std::string& name) const; // index into materials, -1 if none
};

// Reads and checks the case; file paths are resolved against the YAML's folder.
MachineCase readMachineCase(const fs::path& yaml);

struct CaseHooks {
    // 8-bit RGB pixels, row-major from the top row
    std::function<std::vector<unsigned char>(const fs::path& path, int& width, int& height)> readImage;
    // the polygon section (polygonSection JSON) of the case's CAD file
    std::function<Json(const MachineCase& c)> cadSection;
};

// Runs the case into `output` (a new or empty folder): the input snapshot (.inputs/, run-inputs.json), the
// section, the mesh and its check (Mesh/), the steps (Torque/, FluxLinkage/, Fields/) and fem_report.json.
// Returns 0 when done, 2 when a step did not converge, 1 on an error (reported in fem_report.json once the
// folder exists).
int runMachineCase(const fs::path& yaml, const fs::path& output, const CaseHooks& hooks, bool meshOnly, std::ostream& log);
} // namespace omfdm::d3
