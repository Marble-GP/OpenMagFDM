#pragma once
#include <array>
#include <functional>
#include <limits>
#include <memory>
#include "force.h"
#include "section_mesh.h"

// Quasi-static stepping of a rotating machine on the prism mesh (section_mesh.h + prism.h): every step
// is a magnetostatic solve with the rotor turned by whole band steps and the phase currents given for
// that step (current-driven, no eddy currents). The last converged solution warm-starts the next one.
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
    // Laminated iron (sheets stacked along z) with this stacking factor (1: solid, isotropic). Along z the sheets and
    // the gaps between them are in series, H_z = kf h(B_z) + (1 - kf) B_z / mu0 (h: the B-H law, or mur); in-plane in
    // parallel, B = kf B(H) + (1 - kf) mu0 H, unless laminateInPlane is false: the law then already describes the
    // stack in-plane (as a 2D model without a stacking factor assumes) and only the axial law changes.
    double stackingFactor = 1;
    bool laminateInPlane = true;
    double z0 = -std::numeric_limits<double>::infinity(); // axial extent [m]; outside it the prism is air
    double z1 = std::numeric_limits<double>::infinity();
};

struct MachineModel {
    const SectionMesh* section = nullptr;
    std::vector<MachineMaterial> materials; // per arrangement face (section region)
    std::vector<double> levels;             // z levels [m]
    // How the coil sides close outside the stack:
    //   Extended: straight through every layer to the end planes (the 2D-like stand-in, no end-winding field);
    //   Confined: only in (z0 - coilOverhang, z1 + coilOverhang), open ends (the source projection closes them);
    //   Ring: as Confined, closed by an end ring above and below: an annulus over the radii of the coil sections
    //     (every stator-side triangle with its centroid there), ringLength long in z right after the coil sides,
    //     carrying a circumferential current. Every coil side's current enters the ring at its angle and leaves
    //     it spread evenly round the ring, with no net circulating current; with balanced phases (each phase's
    //     sides of equal area and opposite sign) the even parts cancel. Where a side ends under its ring the ring
    //     current has no axial part; that divergence is removed inside the rings (PrismModel::conductor), so the
    //     coil sides keep their exact current.
    //     All coil sides need the same z0 and z1; the ring is air (it must miss every iron or magnet range).
    // With Ring, each coil side's winding (flux linkage) includes its share of the rings.
    enum class CoilEnds { Extended, Confined, Ring };
    CoilEnds coilEnds = CoilEnds::Extended;
    double coilOverhang = 0;  // [m], Confined and Ring
    double ringLength = 0.01; // [m], Ring
    // Ring: remove the junction divergence inside the rings (true), or through the whole volume (false: the
    // source projection alone; it leaks deep into the stack, test machine mid-stack gap B^2 -2 %; kept for comparison)
    bool closeRingsInside = true;
    // Warm starts: the band edges that reach the sliding circle from the rotor side are new after a turn; they start
    // from the line integral of the last solution along a path of old edges through the sliding circle (true) or from
    // zero (false: IEEJ-D end model 24.8 Newton iterations per 1-degree step against 7.5).
    bool bandPathStart = true;
    // Tried for warm starts, off: extrapolation from the last two solutions (rotor steps, or the phase currents at a
    // fixed position; IEEJ-D 2 layers 6.9 -> 7.25 Newton iterations per step, end model 7.5 -> 8.3), and the rotor turn
    // spread linearly over the band (A_z of the band nodes from the last solution on their circle; first residual
    // 2.7 -> 2.1, Newton iterations unchanged).
    bool extrapolate = false;
    bool spreadBandTurn = false;
    // A nonlinear step that does not converge never warm-starts the next one: that starts from the last converged
    // solution (a linear step's CG iterate does). Warm-started, such a step is solved again from the last converged
    // solution in 2, 4, ... substeps (rotor steps rounded to whole band steps, phase currents linear), at most
    // stepSplits halvings; each substep that converges becomes the next start. A turn by one band step at fixed
    // currents cannot be split.
    int stepSplits = 3;
    // Also evaluate the rotor force and torque by partition-of-unity virtual work (force.h): everything on the
    // rotor side of the band is the body; the stator-side parts, the coils and the outer boundary are the rest; the
    // weight varies in the band and the stator-side air.
    bool virtualWork = false;
    // Forces on bodies (force.h, contactVirtualWork), with bodies > 0: per face (arrangement face index) its body in
    // [0, bodies), -1 for none. The solid prisms of a face (iron or magnet inside its axial extent, a coil side where it
    // carries current) belong to the face's body; solid prisms of faces without one and the end rings form one more body
    // (index `bodies`). Bodies may touch each other and the boundary (MachineSolution::bodyForces).
    std::vector<int> faceBody;
    int bodies = 0;
};

struct MachineState {
    int steps = 0;                          // rotor position in band steps (counter-clockwise)
    std::vector<double> phaseCurrentDensity; // per phase [A/m^2]
};
// The states on the way from one to another in n parts, the last being the end: rotor steps rounded, current densities
// linear; states equal to the one before are left out.
std::vector<MachineState> substeps(const MachineState& from, const MachineState& to, int n);
// A step that did not converge, again from the last converged state start() in 2, 4, ... substeps, at most maxSplits
// halvings. solve(state) says whether it converged; each converged substep is the next start(). The step itself is solved
// last, also when a substep of the last halving fails. The halvings made: 0 when no state lies on the way.
template <class Start, class Solve>
int solveInSubsteps(const MachineState& step, int maxSplits, const Start& start, const Solve& solve) {
    int splits = 0;
    bool converged = false, last = true; // last: the step itself was solved last
    while (!converged && splits < maxSplits) {
        const std::vector<MachineState> way = substeps(start(), step, 1 << (splits + 1));
        if (way.size() < 2) break;
        ++splits;
        for (const MachineState& state : way) {
            converged = solve(state);
            last = &state == &way.back();
            if (!converged) break;
        }
    }
    if (!last) solve(step);
    return splits;
}

// Arkkio torque on the rotor from the band: T = 1/(mu0 (r2 - r1)) int r Br Btheta dV over all z layers, the torque on
// everything inside the band; an outer rotor (BandSpec::outerRotor) takes -T (an outer boundary without torque).
struct BandTorque {
    double total = 0;                     // [N m]
    std::vector<double> perBandLayer;     // the same estimate from each radial band layer alone [N m]
    std::vector<double> perZLayer;        // contribution of each z layer [N m]
    std::vector<double> gapBrSquared;     // per z layer: mean Br^2 over the band [T^2]
};
BandTorque arkkioTorque(const PrismMesh& mesh, const std::vector<double>& a, const SectionMesh& section);

// The laws of laminated iron (MachineMaterial::stackingFactor < 1), in the sheet plane and along the stacking direction:
// curves with a B-H curve, else reluctivities [m/H]. A solid material (stacking factor 1) gives neither.
struct LaminatedLaw {
    std::shared_ptr<const BHCurve> inPlane, normal;
    double nuInPlane = 0, nuNormal = 0;
};
LaminatedLaw laminatedLaw(const MachineMaterial& material);

struct MachineSolution {
    int steps = 0;
    double angle = 0;     // rotor angle [rad]
    BandTorque torque;
    double coenergy = 0;  // [J], see PrismResult::coenergy
    double energy = 0;    // [J]
    bool converged = false;
    // Iterations, builds and seconds count every solve the step took: the first and, when it did not converge, the
    // substeps and the step again (MachineModel::stepSplits); `splits` the halvings tried (0: solved at once).
    int iterations = 0;           // CG iterations (all Newton steps)
    int newtonIterations = 0;     // 0 for linear materials
    int preconditionerBuilds = 0; // Newton: PrismResult::preconditionerBuilds
    int splits = 0;
    double relativeResidual = 0;  // CG residual (linear) or Newton residual |R| / |f| (nonlinear)
    double sourceDivergence = 0;  // PrismResult::sourceDivergence (removed by the source projection)
    double seconds = 0;
    // Where the last solve's time went: the rotated section and prism mesh, the warm start (mapping the previous
    // solution), the prism model (materials, currents, rings), the solve (PrismResult::times), and the evaluation
    // after it (Arkkio, linkages, virtual work).
    struct Times {
        double mesh = 0, warmStart = 0, model = 0, solve = 0, post = 0;
        PrismTimes prism;
    } times;
    // Per phase (index 0 .. largest coil phase), from int A . J dV over the coils (PrismResult::linkage), with
    // psi_f = int A_z dV over coil side f (its prisms that carry current; with end rings plus
    // int A . j_f dV over the rings, j_f its ring current per unit current density of the side), S_f its section area:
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
    // With MachineModel::bodies > 0: per body, then the other solids, then the boundary (force.h, contactVirtualWork);
    // torques about the origin. They add up to zero.
    std::vector<BodyForce> bodyForces;
};

// The solution of every step is gauged (MagnetoOptions::gaugeSolution) so that warm starts stay clean.
// With a B-H curve on any material every step is a Newton iteration (NewtonOptions) started from the
// last converged step (MachineModel::stepSplits).
// A sector section (SectionMesh::sector, its materials those of the sector's faces): the rotor turns by the steps past
// its last whole sector, its magnets and coils of the other sign after an odd number of whole sectors when
// anti-periodic. The solution reports the full machine: torque, energies and phase linkages are the sector's times the
// sectors (sideLinkage stays the sector's coil sides'); a force row is a body with its copies in every sector (torque
// and axial force times the sectors, the in-plane force zero). Coil sides must not touch the sector's sides; no end
// rings.
class QuasiStaticMachine {
public:
    QuasiStaticMachine(MachineModel model, MagnetoOptions options = {}, NewtonOptions newton = {});
    // Solves one rotor position; warm-started from the last converged solve when `warmStart` is set.
    MachineSolution solve(const MachineState& state, bool warmStart = true);
    // the last solve's mesh and field (the requested state's, also when it did not converge)
    const PrismMesh& mesh() const { return *last_->mesh; }
    const PrismResult& field() const { return *last_->field; }
    // Per prism of the last solve, at its centroid (where PrismResult::B is): the vector potential A [Wb/m] (gauged,
    // see above), H = H_law(B) - M0 [A/m] with the prism's law (laminated: in-plane and axial laws apart), the current
    // density J [A/m^2] (coil sides and end rings), the magnetisation M0 [A/m] and the energy density e_law(B)
    // [J/m^3] (prismEnergyDensity: its sum over the prisms is PrismResult::energy where B is uniform in each prism).
    // A sector model's fields are the sector's. Empty before the first solve.
    struct Fields {
        std::vector<Vec> A, H, J, M;
        std::vector<double> energyDensity;
    };
    Fields fields() const;
    const MachineModel& model() const { return model_; }
    // faces with a phase (coil sides), in face order; faceArea: section area per face [m^2]
    const std::vector<int>& coilFaces() const { return coilFaces_; }
    const std::vector<double>& faceArea() const { return faceArea_; }

private:
    void setupRings();
    MachineSolution solveStep(const MachineState& state, bool warmStart);

    MachineModel model_;
    MagnetoOptions options_;
    NewtonOptions newton_;
    std::vector<uint8_t> rotorTriangle_; // per section triangle: turns with the rotor
    std::vector<int> coilFaces_;         // faces with a phase, in face order
    std::vector<double> faceArea_;       // section area per face [m^2]
    std::vector<std::array<double, 2>> magnet0_; // per section triangle: M0 at rotor angle 0 [A/m]
    // per material, laminated ones only: in-plane and axial laws (curves when nonlinear, else reluctivities [m/H])
    std::vector<std::shared_ptr<const BHCurve>> inPlane_, axial_;
    std::vector<double> nuInPlane_, nuAxial_;
    // CoilEnds::Ring: the ring's section triangles; per z layer 1 / (ring length) for the top ring, minus that for
    // the bottom ring, else 0 [1/m]; per coil side the circumferential current per unit ring length in each ring
    // triangle per unit current density of the side [A/m^2 m] (times ringScale_: the current density)
    std::vector<size_t> ringTriangles_;
    std::vector<double> ringScale_;
    std::vector<std::vector<double>> ringCurrent_;
    int phases_ = 0;
    // A solve: its mesh, field and state, per mesh node its node of the section mesh, the whole sectors turned, and
    // whether it was nonlinear and converged. last_: the last solve (never null); start_: the last converged solve,
    // the next warm start (null before one).
    struct Solved {
        std::shared_ptr<const PrismMesh> mesh;
        std::shared_ptr<const PrismResult> field;
        std::shared_ptr<const PrismModel> laws; // the solve's per-prism laws, sources and magnetisation (fields())
        MachineState state;
        std::vector<int> base;
        int wholeSectors = 0;
        bool nonlinear = false;
    };
    std::shared_ptr<const Solved> last_, start_;
    // the solution before the start carried to the start's mesh (the start's warm start) with its known entries, for
    // the extrapolated warm start
    std::vector<double> before_;
    std::vector<uint8_t> beforeKnown_;
    MachineState beforeState_;
    bool hasBefore_ = false;
};
} // namespace omfdm::d3
