#pragma once
#include <limits>
#include <memory>
#include "section_mesh.h"

// Quasi-static stepping of a rotating machine on the prism mesh (section_mesh.h + prism.h): every step
// is a magnetostatic solve with the rotor turned by whole band steps and the phase currents given for
// that step (current-driven, no eddy currents). The previous solution warm-starts the next one.
namespace omfdm::d3 {
// Material of one face of the section (arrangement face index), independent of how the section was made.
struct MachineMaterial {
    double mur = 1;           // relative permeability (linear materials)
    std::shared_ptr<const BHCurve> bh; // nonlinear soft-magnetic material (replaces mur inside [z0, z1])
    double br = 0;            // remanence of a magnet [T]; magnetisation M0 = br / (mu0 mur)
    double magnetAngle = 0;   // direction of the magnetisation at rotor angle 0 [rad]; turns with the rotor
    int phase = -1;           // coil: phase index, -1 for no current
    double phaseSign = 1;     // coil: current density along +z per unit phase current density
    double z0 = -std::numeric_limits<double>::infinity(); // axial extent [m]; outside it the prism is air
    double z1 = std::numeric_limits<double>::infinity();
};

struct MachineModel {
    const SectionMesh* section = nullptr;
    std::vector<MachineMaterial> materials; // per arrangement face (section region)
    std::vector<double> levels;             // z levels [m]
    // Coils carry their current through every layer (a straight extension to the end planes, the
    // stand-in for end windings); false confines them to [z0, z1] like the other parts.
    bool extendCoils = true;
};

struct MachineState {
    int steps = 0;                          // rotor position in band steps (counter-clockwise)
    std::vector<double> phaseCurrentDensity; // per phase [A/m^2]
};

// Arkkio torque on the rotor from the band: T = 1/(mu0 (r2 - r1)) int r Br Btheta dV, over all z layers.
struct BandTorque {
    double total = 0;                     // [N m]
    std::vector<double> perBandLayer;     // the same estimate from each radial band layer alone [N m]
    std::vector<double> perZLayer;        // contribution of each z layer [N m]
    std::vector<double> gapBrSquared;     // per z layer: mean Br^2 over the band [T^2]
};
BandTorque arkkioTorque(const PrismMesh& mesh, const std::vector<double>& a, const SectionMesh& section);

struct MachineSolution {
    int steps = 0;
    double angle = 0;     // rotor angle [rad]
    BandTorque torque;
    double coenergy = 0;  // [J], see PrismResult::coenergy
    double energy = 0;    // [J]
    bool converged = false;
    int iterations = 0;           // CG iterations (all Newton steps)
    int newtonIterations = 0;     // 0 for linear materials
    double relativeResidual = 0;  // CG residual (linear) or Newton residual |R| / |f| (nonlinear)
    double seconds = 0;
};

// The solution of every step is gauged (MagnetoOptions::gaugeSolution) so that warm starts stay clean.
// With a B-H curve on any material every step is a Newton iteration (NewtonOptions) started from the
// previous step.
class QuasiStaticMachine {
public:
    QuasiStaticMachine(MachineModel model, MagnetoOptions options = {}, NewtonOptions newton = {});
    // Solves one rotor position; warm-started from the previous call when `warmStart` is set.
    MachineSolution solve(const MachineState& state, bool warmStart = true);
    const PrismMesh& mesh() const { return mesh_; }
    const PrismResult& field() const { return field_; }
    const MachineModel& model() const { return model_; }

private:
    MachineModel model_;
    MagnetoOptions options_;
    NewtonOptions newton_;
    std::vector<uint8_t> rotorTriangle_; // per section triangle: turns with the rotor
    PrismMesh mesh_;
    PrismResult field_;
    bool solved_ = false;
};
} // namespace omfdm::d3
