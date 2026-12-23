#pragma once
// Named constants of the image-based FEM (FemMesh, FemEngine).
//
// Numeric literals with a meaning beyond their value (physical constants,
// quadrature rules, shared tolerances, solver defaults and tuning
// parameters) are defined here once, with their unit and the reason for
// their value, so that a change is made in one place and a value can be
// explained. Purely local geometric guards stay next to their use.
// They are typed constexpr constants in the omfdm::fem namespace rather than
// preprocessor macros: they obey scope and type checking and are visible to
// the debugger, at no run-time cost.
#ifndef FEMCONSTANTS_H
#define FEMCONSTANTS_H

#define _USE_MATH_DEFINES
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace omfdm {
namespace fem {

// ---------------------------------------------------------------------------
// Physical constants
// ---------------------------------------------------------------------------

// Vacuum permeability [H/m] (the classical defined value, as the FDM uses).
constexpr double kMu0 = 4.0 * M_PI * 1e-7;
constexpr double kPi = M_PI;
constexpr double kTwoPi = 2.0 * M_PI;

// ---------------------------------------------------------------------------
// Quadrature rules
// ---------------------------------------------------------------------------

// 4-point Gauss-Legendre rule on [-1, 1] (exact for polynomials of degree 7).
constexpr int kGauss4Points = 4;
constexpr double kGauss4Nodes[kGauss4Points] = {
    -0.861136311594053, -0.339981043584856, 0.339981043584856, 0.861136311594053};
constexpr double kGauss4Weights[kGauss4Points] = {
    0.347854845137454, 0.652145154862546, 0.652145154862546, 0.347854845137454};

// Dunavant's 7-point rule on a triangle (exact for degree 5; D. A. Dunavant,
// Int. J. Numer. Meth. Eng. 21 (1985) 1129). Weights sum to 1 (multiply by
// the triangle area); points in barycentric coordinates.
constexpr int kDunavant5Points = 7;
constexpr double kDunavant5Weights[kDunavant5Points] = {
    0.225,
    0.132394152788506, 0.132394152788506, 0.132394152788506,
    0.125939180544827, 0.125939180544827, 0.125939180544827};
constexpr double kDunavant5Barycentric[kDunavant5Points][3] = {
    {1.0/3, 1.0/3, 1.0/3},
    {0.059715871789770, 0.470142064105115, 0.470142064105115},
    {0.470142064105115, 0.059715871789770, 0.470142064105115},
    {0.470142064105115, 0.470142064105115, 0.059715871789770},
    {0.797426985353087, 0.101286507323456, 0.101286507323456},
    {0.101286507323456, 0.797426985353087, 0.101286507323456},
    {0.101286507323456, 0.101286507323456, 0.797426985353087}};

// ---------------------------------------------------------------------------
// Numerical tolerances
// ---------------------------------------------------------------------------

// An area [m^2], length [m] or denominator at or below this is degenerate
// (zero for every physical model size).
constexpr double kDegenerate = 1e-30;
// Guard of a ratio's denominator: max(|x|, kTinyNorm) never divides by zero
// and never changes a nonzero norm.
constexpr double kTinyNorm = 1e-300;
// A point within this barycentric margin of a triangle is inside it.
constexpr double kBarycentricTolerance = 1e-12;
// A node lies on a domain side when within this fraction of a pixel of it.
// Mesh nodes on a side are placed exactly; this only absorbs rounding.
constexpr double kSideTolerance = 1e-9;
// Absolute side tolerance of the cartesian Robin-edge test [m] (mesh nodes
// on a side are exact; kept absolute as before for an unchanged result).
constexpr double kSideToleranceAbs = 1e-9;
// Opposite periodic sides must have their nodes within this fraction of a
// pixel of each other.
constexpr double kPeriodicMatchTolerance = 1e-6;
// A relative permeability with |mu_r - 1| above this is magnetic.
constexpr double kUnityMuTolerance = 1e-12;
// With a current the material is a conductor up to this |mu_r - 1| (copper:
// mu_r 0.999991): its force is its Lorentz force, as in the FDM.
constexpr double kConductorMuTolerance = 1e-3;
// A field magnitude [T] at or below this is zero (the B-H law's origin limit).
constexpr double kZeroField = 1e-12;
// Relative tolerance of "H-independent" for a sampled permeability law.
constexpr double kConstantLawTolerance = 1e-12;
// theta_range within this of 2 pi [rad] is a full turn.
constexpr double kFullTurnTolerance = 1e-6;
// A sector of 2 pi / N with N within this of an integer repeats by rotation.
constexpr double kSectorCountTolerance = 1e-6;
// Net current within this fraction of the gross current balances.
constexpr double kNetCurrentTolerance = 1e-6;
// A direct solve is accepted when |M x - b| <= this * |b|.
constexpr double kSolveResidualTolerance = 1e-9;
// The linear field solve converged when its reduced residual is below this.
constexpr double kLinearConvergenceTolerance = 1e-8;
// Refinement points closer than this fraction of a pixel are duplicates.
constexpr double kDuplicatePointTolerance = 1e-6;

// B-H table validation (normalizeBHTable): H [A/m] and B [T] treated as 0.
constexpr double kBHZeroH = 1e-12;
constexpr double kBHZeroB = 1e-9;
// Sampling of a permeability law into a B-H table: log-spaced H from
// kBHSampleMinH to max(kBHSampleMaxH, 10 * the law's last table H) [A/m].
constexpr int kBHSamples = 600;
constexpr double kBHSampleMinH = 1e-3;
constexpr double kBHSampleMaxH = 1e6;

// ---------------------------------------------------------------------------
// Solver defaults (configuration keys in parentheses)
// ---------------------------------------------------------------------------

constexpr int kDefaultNonlinearMaxIterations = 50;   // nonlinear_solver.max_iterations
constexpr double kDefaultNonlinearTolerance = 5e-4;  // nonlinear_solver.tolerance
constexpr double kDefaultRelaxation = 0.7;           // nonlinear_solver.relaxation (FDM only)
constexpr double kDefaultLineSearchC = 1e-4;         // nonlinear_solver.line_search_c (Armijo)
constexpr double kDefaultLineSearchRho = 0.65;       // nonlinear_solver.line_search_rho
constexpr int kDefaultLineSearchTrials = 50;         // nonlinear_solver.line_search_max_trials
// Fixed-point steps allowed per allowed Newton iteration.
constexpr int kFixedPointBudgetFactor = 20;

constexpr int kDefaultRefinementRounds = 8;          // solver.fem.refinement.max_rounds
constexpr double kDefaultRefinementTheta = 0.5;      // solver.fem.refinement.theta (Doerfler)
constexpr double kDefaultRefinementTarget = 1e-3;    // solver.fem.refinement.target_relative_error

// Default mesh spacings and interface tolerance, in pixels.
constexpr double kDefaultMinSpacingPx = 1.0;         // solver.fem.mesh.min_spacing
constexpr double kDefaultMaxSpacingPx = 10.0;        // solver.fem.mesh.max_spacing
constexpr double kDefaultBoundaryTolerancePx = 0.5;  // solver.fem.mesh.boundary_tolerance
// Element layers across a narrow air gap between two bodies
// (solver.fem.mesh.gap_layers; 0 disables). The force on a body is read from
// the field in the air around it (virtual work), which needs nodes inside
// the gap; at least two layers keep a node off both faces. More layers alone
// do not make the force accurate: that is the force-goal refinement's job.
constexpr int kDefaultGapLayers = 2;
constexpr int kMaxGapLayers = 16;
// Force-goal refinement: with a calc_force material and no
// solver.fem.refinement.enabled, the mesh is refined (ZZ marking) until the
// virtual-work forces of the bodies change by less than this fraction of
// the largest one between two rounds (solver.fem.refinement.force_tolerance),
// in at most this many rounds. The forces of an unrefined image mesh were off
// by up to an order of magnitude; on a motor section the torque settled to
// +-3 % after two rounds and the net forces after four or five (the change
// between rounds stays near 2-3 %, so a tolerance below that never stops).
constexpr int kDefaultForceRefinementRounds = 6;
constexpr double kDefaultForceTolerance = 0.05;
// The automatic one stops before a mesh of more nodes unless
// solver.fem.mesh.max_nodes is set: it runs in every step and in every
// parallel chunk (v1.8.0 stopped there by its max_nodes).
constexpr int kAutoRefinementNodes = 200000;
// Contact virtual work (FemEngine::contactForces): free nodes share the
// motion by w(d) = d^-p of the graph distance d to each body. p = 4 keeps the
// motion in the air between bodies; p = 1 (the former weight, kept for
// comparison) left the sector torque of a quarter model 1.5 % off the full
// model. Distances are floored at kContactMinDistance [m].
constexpr double kContactWeightPower = 4.0;
constexpr double kContactMinDistance = 1e-12;
// Contact nodes of touching bodies go to the part that moves under the
// virtual displacement: magnets, then non-magnetic parts (coils), then soft
// iron, whose stress (~1/mu_r) is the smallest, so the vanishing-gap term per
// contact edge (H_t weighted by permeability) carries the force across. A
// body of non-magnetic elements only takes its Lorentz force. true: the
// former rule (the magnetised parts in equal shares, a plain mean H_t, coil
// rows from the virtual work; kept for comparison). A magnet magnetised at
// 45 deg on an iron face: shear -44.8 / -28.9 / -16.3 N/m at 1x / 2x / 4x the
// pixels against about 2.2 (now 1.9 / 2.7 / 2.2); a coil on iron 5 % off its
// Lorentz force (now 0.3 %). Its normal force on a magnet with ends aligned
// with the iron's converges faster (168 at 1x, 174 at 8x; now 156 / 166).
constexpr bool kContactMagnetisedOwners = false;
// Contact nodes where the contact opens into air (a non-body element touches
// them too) shared equally by the touching pieces. Off: it gives the aligned
// magnet above 166 at 1x, but the 45 deg shear -4.4 at 1x (the wrong sign),
// and in 3D, where a contact face's whole rim is open, 7 % to the wrong sign.
constexpr bool kContactShareOpenEnds = false;

// mesh.json issue: a material's area-weighted mean edge above this factor
// times its fem_max_spacing (the grid spacing never exceeds the target; a
// triangle's diagonal is up to sqrt(2) times it).
constexpr double kSizeCheckFactor = 1.5;
// Next to a 1 px feature the interface stays below this many pixels from
// the pixel edges, so it cannot reach the pixel centres.
constexpr double kThinFeatureTolerancePx = 0.499;

// AMG + CG above this many unknowns: the linear problem, and the Newton steps
// (IEEJ-D motor, one step: 0.15 s direct, 0.19 s AMG at 106 thousand nodes;
// 1.1 s and 0.55 s at 334 thousand).
constexpr size_t kIterativeUnknowns = 30000;
constexpr size_t kNewtonIterativeUnknowns = 150000;
constexpr double kAmgTolerance = 1e-10;
// Relative residual of a Newton step.
constexpr double kAmgNewtonTolerance = 1e-8;
constexpr int kAmgMaxIterations = 5000;

// ---------------------------------------------------------------------------
// Amperian force kernel
// ---------------------------------------------------------------------------

// Sources are binned in kForceCells x kForceCells cells; a cell farther than
// kMultipoleRadiusRatio cell radii from a wall node acts through its
// multipole expansion of order kMultipoleOrder (error ~1e-7).
constexpr int kForceCells = 32;
constexpr int kMultipoleOrder = 16;
constexpr double kMultipoleRadiusRatio = 3.0;
// Triangle potential: one-point rule beyond kFarFieldDiameters triangle
// diameters, subdivision within kNearFieldDiameters (up to kMaxSubdivision
// levels), the 7-point rule between.
constexpr double kFarFieldDiameters = 6.0;
constexpr double kNearFieldDiameters = 2.5;
constexpr int kMaxSubdivision = 4;
// Polar: angular samples of the arcs for the domain's bounding box.
constexpr int kPolarBoxSamples = 4096;

// ---------------------------------------------------------------------------
// Mesh inspection artifacts (Mesh/mesh.png, mesh.json)
// ---------------------------------------------------------------------------

// mesh.png is at most about this many pixels across (scale 1 to kMeshImageMaxScale).
constexpr double kMeshImageTargetPx = 1600.0;
constexpr int kMeshImageMaxScale = 8;
// Sub-pixel precision of the drawn lines: 1/2^kMeshImageShift px.
constexpr int kMeshImageShift = 3;
// Background lightening of the input image: v' = alpha v + beta.
constexpr double kMeshImageAlpha = 0.45;
constexpr double kMeshImageBeta = 140.0;
// Minimum-angle histogram bins [deg] (the last edge is just above 60, so
// equilateral triangles fall into the last bin).
constexpr int kAngleHistogramBins = 9;
constexpr double kAngleHistogramEdges[kAngleHistogramBins + 1] = {0, 5, 10, 15, 20, 25, 30, 40, 50, 60.0001};

} // namespace fem
} // namespace omfdm

#endif // FEMCONSTANTS_H
