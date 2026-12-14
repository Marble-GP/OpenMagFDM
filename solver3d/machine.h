#pragma once
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include "force.h"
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
    // Optional magnetisation M0 [A/m] at a point (x, y) [m] of the section with the rotor at angle 0, taken at
    // the centroid of each section triangle (a pattern such as radial or Halbach); replaces br and magnetAngle.
    std::function<std::array<double, 2>(const std::array<double, 2>& x)> magnetization;
    int phase = -1;           // coil: phase index, -1 for no current
    double phaseSign = 1;     // coil: current density along +z per unit phase current density
    double turns = 1;         // coil: series turns of this coil side (MachineSolution::fluxLinkage)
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
    // Also evaluate the rotor force and torque by partition-of-unity virtual work (force.h): everything on the
    // rotor side of the band is the body; the stator-side parts, the coils and the outer boundary are the rest; the
    // weight varies in the band and the stator-side air.
    bool virtualWork = false;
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
    // Per phase (index 0 .. largest coil phase), from int A . J dV over the coils (PrismResult::linkage), with
    // psi_f = int A_z dV over coil side f (its prisms that carry current), S_f its section area:
    //   phaseLinkage_k = sum_f phaseSign_f psi_f [Wb m^2]: the co-energy's derivative by the phase current
    //     density, dW' = sum_k phaseLinkage_k dJ_k + T dtheta. Mean torque over a period of the currents:
    //     <T> = <sum_k J_k dphaseLinkage_k/dtheta> (no stored energy change over a period).
    //   fluxLinkage_k = sum_f sign(phaseSign_f) turns_f psi_f / S_f [Wb]: the flux linkage of the phase with
    //     its coil sides in series (per turn with turns 1: the 2D mean A_z difference times the length).
    //     EMF e_k = -d fluxLinkage_k / dt.
    std::vector<double> phaseLinkage, fluxLinkage;
    // psi_f of every coil side (QuasiStaticMachine::coilFaces order) [Wb m^2]
    std::vector<double> sideLinkage;
    // With MachineModel::virtualWork: the rotor, then the rest (force.h); torque about the z axis.
    std::vector<BodyForce> virtualWork;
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
    // faces with a phase (coil sides), in face order; faceArea: section area per face [m^2]
    const std::vector<int>& coilFaces() const { return coilFaces_; }
    const std::vector<double>& faceArea() const { return faceArea_; }

private:
    MachineModel model_;
    MagnetoOptions options_;
    NewtonOptions newton_;
    std::vector<uint8_t> rotorTriangle_; // per section triangle: turns with the rotor
    std::vector<int> coilFaces_;         // faces with a phase, in face order
    std::vector<double> faceArea_;       // section area per face [m^2]
    std::vector<std::array<double, 2>> magnet0_; // per section triangle: M0 at rotor angle 0 [A/m]
    int phases_ = 0;
    PrismMesh mesh_;
    PrismResult field_;
    bool solved_ = false;
};
} // namespace omfdm::d3
