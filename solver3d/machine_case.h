#pragma once
#include <algorithm>
#include <fstream>
#include <iosfwd>
#include <optional>
#include <set>
#include "IronLoss.h"
#include "gmsh_machine.h"
#include "machine.h"
#include "section_image.h"
#include "tet_coil.h"

// A rotating machine on the prism mesh from an analysis YAML with `dimension: 3` (docs/CONFIGURATION_3D.md):
// the section (a polygon section, a label image or the section of a CAD file), the air-gap band, the section
// mesh, the stack, the materials in the 2D format and the rotor steps. MagFEM3D reads it and writes the
// result folder. With `mesh_3d` instead of the section, band, section mesh and stack, the machine is a whole 3D
// model meshed in tetrahedra (tet_case.h).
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
    // A demagnetisation curve (a B-H table with H < 0, or a B-H formula with B(0) != 0 or bh_type magnet), read as the 2D
    // solvers do: the magnet's remanence curveBr [T] at H = 0, its recoil mu_r (in mur: the slope next to H = 0, at
    // least 1) and the coercivity curveHcb [A/m] where B = 0 (0 when the curve does not reach it). The magnet is linear.
    bool demagnetisation = false;
    double curveBr = 0, curveHcb = 0;
    // M0 [A/m] at a point with the rotor at angle 0 (null: no magnet); without a part along z but in a whole 3D model
    std::function<Vec(const Vec&)> magnetization;
    std::string jz;       // current density along +z [A/m^2]: an expression of $step and $A (the material's section area)
    bool winding = false; // a group of coil sides with its current (jz) and flux linkage
    double stackingFactor = 1;   // laminated iron (MachineMaterial::stackingFactor)
    bool laminateInPlane = true;
    // the sheets' normal: one direction (z but in a whole 3D model), or the radius (a wound core)
    enum class Sheets { Flat, Radial } sheets = Sheets::Flat;
    Vec sheetNormal{0, 0, 1};
    bool calcForce = false;      // report the force on this material (Forces/forces.csv)
    std::optional<IronLossLaw> loss; // iron_loss: its coefficients
    bool air() const { return mur == 1 && !bh && !magnetization && !winding; }
};

struct PartRule {
    std::vector<std::pair<std::string, std::string>> match; // part key and value (all must agree)
    std::string material;
};
// The forces on bodies of a run (calc_force): every solid is in one body, so a material's row does not depend on which
// others report theirs. Forces/forces.csv holds the reported ones, and the rest with the boundary summed in _other.
class ForceTable {
public:
    std::vector<std::string> names; // per body
    std::vector<uint8_t> reported;  // per body: its own row
    bool any() const { return std::any_of(reported.begin(), reported.end(), [](uint8_t r) { return r != 0; }); }
    // a material's body on one side of the sliding surface; its index
    int add(const CaseMaterial& material, bool rotorSide, bool bothSides) { return add(material.name, material.calcForce, rotorSide, bothSides); }
    int add(const std::string& name, bool report, bool rotorSide, bool bothSides) {
        names.push_back(name + (bothSides ? (rotorSide ? "@rotor" : "@stator") : ""));
        reported.push_back(report);
        return int(names.size()) - 1;
    }
    void open(const fs::path& output);
    // one step's rows: the bodies, then what else balances them (other solids, the boundary)
    void write(int step, double angle, const std::vector<BodyForce>& rows);
    Json report() const; // fem_report.json's forces

private:
    std::ofstream csv_;
};

struct FluxEntry {
    std::string name, a, b; // flux linkage: mean over material a minus mean over material b (either may be empty)
};

// Parts that move along a line in a model without a rotor (transient.slides, kind linear): the model is meshed anew
// wherever they have moved.
struct LinearSlide {
    std::string name;
    std::vector<std::string> parts;
    std::array<std::string, 3> displacement; // from where the CAD file has them [m]: expressions of $step
};
// mesh_3d.sizes.refine: a box, expressions of $step, and the largest element in it
struct RefineBox {
    std::array<std::string, 6> box; // x0, y0, z0, x1, y1, z1 [m]
    double size = 0;
};

// The whole 3D model (mesh_3d): a CAD file Gmsh meshes (gmsh_machine.h) or a Gmsh mesh; its physical volumes are named
// after the materials (Gmsh's remaining air: "air"). With a rotor it has a sliding surface in the air gap (tet_machine.h);
// without one its parts stand still, or move along lines.
struct TetCaseSpec {
    fs::path cad, msh;          // exactly one: a CAD file (STEP, IGES, BREP), or a mesh (.msh)
    std::string gmsh;           // the gmsh executable (cad); empty: findGmsh's search
    GmshMachineSpec mesher;     // cad: parts, sliding surface, sizes, air (geometry, offsets and boxes set at the run)
    std::vector<std::string> rotor;   // the parts (physical volumes) that turn; empty: no rotor
    std::vector<LinearSlide> slides;  // without a rotor
    std::vector<RefineBox> refine;
    std::string sliding = "sliding";  // the sliding surface's physical surface
    std::vector<std::string> natural; // natural (flux-normal) exterior surfaces: a mesh's, or sides of the air (cad)
    CoilOptions coils;
    double torqueR1 = 0, torqueR2 = 0; // cylinders: the torque weight falls from 1 to 0 between these radii; 0: the air gap's
};

struct MachineCase {
    fs::path source; // the YAML
    bool tetModel = false; // mesh_3d: a tetrahedral whole 3D model
    TetCaseSpec tet;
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
    // gap_band.sectors: auto (also when omitted): band.sectors is 0 until the run sets it from the section's air gap
    // (estimateBandSectors, gap_band.torque_tolerance)
    bool autoSectors = false;
    double sectorTolerance = 0.002;
    // section.sector or mesh_3d.sector: one of `count` sectors (start in radians); count 0: the whole machine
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
    bool newtonIterationsGiven = false; // solver_3d.newton.max_iterations given (the tetrahedral route's default is higher)
    int stepSplits = 3; // MachineModel::stepSplits
    bool warmStart = true;
    int totalSteps = 1;
    bool slides = false;                     // the rotor turns (transient.slides[0])
    double slideAngle = 0, initialAngle = 0; // its turn per step and angle at step 0 [rad]
    int bandStepsPerStep = 0;                // the same in band steps (setBandSectors)
    int initialBandSteps = 0;
    bool virtualWork = false;
    std::vector<FluxEntry> flux;
    std::optional<IronLossSettings> ironLoss; // iron_loss: the period of a run with more than one step (case_loss.h)
    bool fields = true;
    // the arrays of Fields/step_NNNN.vtu besides B and B_magnitude (export.fields as a list, else the 2D
    // transient.export_fields); H also writes H_magnitude
    std::set<std::string> fieldArrays = {"H", "A", "J", "M", "mu_r", "energy_density"};
    int fieldEvery = 1;
    int threads = 0;
    // solver_3d.memory_limit_gb: the run stops before the solve when the memory estimate is above it; 0: no limit; < 0
    // (not given): it stops when even the estimate's low end is above the physical memory, and warns above 80 % of it
    double memoryLimitGB = -1;
    std::vector<std::string> warnings;

    int material(const std::string& name) const; // index into materials, -1 if none
};

// What keeps material b from being a's copy m sectors on in a sector model, for the part (`what`) of a at the point x:
// nothing when it is.
std::vector<std::string> copyIssues(const SectorSpec& sector, const CaseMaterial& a, const CaseMaterial& b, int m, const Vec& x, const std::string& what, bool losses);

// Where a slide has moved its parts at a step [m], and a refinement box then.
Vec linearOffset(const MachineCase& c, const LinearSlide& slide, int step);
GmshRefinement refineBox(const MachineCase& c, size_t k, int step);

// Reads and checks the case; file paths are resolved against the YAML's folder.
MachineCase readMachineCase(const fs::path& yaml);

// Sets the band's sector count and checks the sector model and the rotor's angles against it (whole band steps).
void setBandSectors(MachineCase& c, int sectors);
// The number the band's sector count must be a multiple of: the sector count, and the fewest sectors that make the
// sector's start and the rotor's angles whole band steps.
int bandSectorMultiple(const MachineCase& c);

// The size check before a solve: writes report's estimate (`size`, which holds "unknowns", with the memory between low
// and high [GB], the limit and the physical memory) and throws FEM3D_TOO_LARGE when it does not fit
// (solver_3d.memory_limit_gb, else the physical memory); with meshOnly, or when it only may swap, it warns. The
// environment variables OMFDM_MAX_MEMORY_GB and OMFDM_MAX_ELEMENTS (prisms or tetrahedra) limit every case, whatever
// its YAML says. `size` also holds "prisms" or "tetrahedra".
void checkMemory(const MachineCase& c, Json size, double high, double low, const std::string& coarsen, bool meshOnly, Json& report, std::ostream& log);

struct CaseHooks {
    // 8-bit RGB pixels, row-major from the top row
    std::function<std::vector<unsigned char>(const fs::path& path, int& width, int& height)> readImage;
    // the polygon section (polygonSection JSON) of the case's CAD file
    std::function<Json(const MachineCase& c)> cadSection;
};

// The case as read, without running it (MagFEM3D --check): {"model": "section" | "mesh_3d", "source": "polygons" |
// "image" | "cad" | "msh", "steps", "nonlinear", "files": [{"key", "file", "exists"}], "materials": [{"name", "kind":
// "air" | "iron" | "magnet" | "winding", "mu_r", "nonlinear", "parts"}], "warnings", "problems"}. Problems stop the run:
// missing files, a polygon section's part or a mesh's volume without a material, what this build cannot read, no Gmsh.
// The geometry itself is checked by a run with meshOnly. Throws when the YAML is rejected.
Json checkMachineCase(const fs::path& yaml, const CaseHooks& hooks);

// Runs the case into `output` (a new or empty folder): the input snapshot (.inputs/, run-inputs.json), the
// section, the mesh and its check (Mesh/), the steps (Torque/, FluxLinkage/, Fields/) and fem_report.json.
// A `yaml` that is output/.inputs/config.yaml is the snapshot itself, made by the caller: it runs as it is, and the
// folder holds nothing but .inputs/ and run-inputs.json.
// Returns 0 when done, 2 when a step did not converge, 1 on an error (reported in fem_report.json once the
// folder exists).
int runMachineCase(const fs::path& yaml, const fs::path& output, const CaseHooks& hooks, bool meshOnly, std::ostream& log);
} // namespace omfdm::d3
