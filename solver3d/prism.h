#pragma once
#include <cstdint>
#include <functional>
#include "bh.h"
#include "magneto.h"

// Magnetostatics with lowest-order edge (Nedelec) elements on right triangular prisms: a body-fitted
// 2D triangulation of the cross-section extruded through z levels. Interfaces follow the geometry (no
// staircase), the layers can be thin in-plane and long along z (laminated stacks), and a structured
// cylindrical band in the air gap (section_mesh.h) slides by whole angular steps for rotation.
//
//   curl(nu curl A) = J + curl(M0)  in weak form: sum_e a_e int nu curl N_e . curl N_f
//                                             = int J . N_f + int M0 . curl N_f
//
// Element basis on the prism (barycentric l_i of the triangle, zeta = (z - z0)/h):
//   horizontal edge i->j of the bottom (top) triangle: (l_i grad l_j - l_j grad l_i)(1 - zeta) (zeta)
//   vertical edge at vertex i:                         l_i grad zeta
// A z-invariant problem (current and magnetisation in the plane normal, Dirichlet ends) keeps only the
// vertical unknowns and reproduces the 2D P1 solution of the same triangulation exactly.
namespace omfdm::d3 {
// A section that is one of `count` equal sectors of the full turn about the z axis. Each pair (master, copy) puts
// node `copy` where node `master` lands when turned by 2 pi / count counter-clockwise: the two sides of the sector,
// meshed alike. The field repeats from sector to sector, A(R x) = R A(x) (R: the turn), or changes sign with every
// sector (anti: A(R x) = -R A(x), the sources likewise; count even), so a copy node, and an edge between copy nodes,
// carries the unknown of its master times the sign: the sides are no boundary. A node on the axis is its own pair
// (zero when anti-periodic). count 0: a whole section.
struct SectorPeriodicity {
    int count = 0;
    bool anti = false;
    std::vector<std::array<int, 2>> pairs; // (master, copy)
};

struct TriMesh2D {
    std::vector<std::array<double, 2>> nodes;  // [m]
    std::vector<std::array<int, 3>> triangles; // counter-clockwise
    std::vector<int> region;                   // per triangle (free use by the caller)
    SectorPeriodicity periodic;
};

// Unique edges (node pairs a < b) of a triangulation; per triangle its edges 0: v0-v1, 1: v1-v2,
// 2: v2-v0. A boundary edge belongs to one triangle and is not on a periodic side; a boundary node lies on a
// boundary edge (or on the axis of an anti-periodic sector): the boundary carries Dirichlet values.
struct TriEdges {
    std::vector<std::array<int, 2>> edges;
    std::vector<std::array<int, 3>> triangleEdges;
    std::vector<uint8_t> boundaryEdge, boundaryNode;
    // With TriMesh2D::periodic: per node and per edge the one whose unknown it carries (itself unless it is a copy)
    // and the factor on it (-1 when anti-periodic, and for an edge whose master points the other way, else 1).
    // Empty without periodicity.
    std::vector<int> nodeMaster, edgeMaster;
    std::vector<int8_t> nodeSign, edgeSign;
};
TriEdges triangleEdges(const TriMesh2D& mesh);

// The section extruded through increasing z levels. Node (n, level l) is l*N + n, prism (t, layer l)
// is l*T + t. Edge unknowns: horizontal edge (e, level l) is l*E + e, vertical edge (n, layer l) is
// H + l*N + n with H = levels*E; edges point from the lower to the higher node index, and upwards.
struct PrismMesh {
    TriMesh2D section;
    TriEdges topology;
    std::vector<double> z;
    PrismMesh() = default;
    PrismMesh(TriMesh2D section, std::vector<double> levels);
    size_t layers() const { return z.size() - 1; }
    size_t sectionNodes() const { return section.nodes.size(); }
    size_t sectionTriangles() const { return section.triangles.size(); }
    size_t prisms() const { return sectionTriangles() * layers(); }
    size_t nodes() const { return sectionNodes() * z.size(); }
    size_t horizontalEdges() const { return topology.edges.size() * z.size(); }
    size_t edges() const { return horizontalEdges() + sectionNodes() * layers(); }
    Vec node(size_t i) const;
    std::array<size_t, 2> edgeNodes(size_t edge) const;
    Vec centroid(size_t prism) const;
    // Section triangles by colour (no two triangles of a colour share a node or a node's periodic copy; greedy in
    // triangle order): colour c
    // holds colourTriangles[colourStart[c] .. colourStart[c + 1]). Set by the constructor, for parallel assembly: a
    // section edited afterwards needs a new PrismMesh (or colourSection again), else the assembly races.
    std::vector<uint32_t> colourTriangles;
    std::vector<size_t> colourStart;
};
// The colouring of PrismMesh::colourTriangles.
void colourSection(const TriMesh2D& section, std::vector<uint32_t>& triangles, std::vector<size_t>& start);

// A current distribution for flux linkage, for instance one coil side with unit current density along its
// conductors: the current density of each listed prism.
struct Winding {
    std::vector<size_t> prisms;
    std::vector<Vec> current; // per entry [A/m^2] (per unit of the winding's current)
};

// int A . J dV of a winding for the edge values a (all edges, mesh numbering) with the element quadrature:
// f_w . a with the source vector f_w of the winding's current. It does not change when a gradient is added
// to a only if that current is discretely divergence-free (G^T f_w = 0 on the free nodes), as a coil
// extended to Dirichlet ends is; PrismResult::linkage is gauge invariant whenever the source is projected
// (MagnetoOptions::projectSource) or the solution is gauged (MagnetoOptions::gaugeSolution).
double windingLinkage(const PrismMesh& mesh, const std::vector<double>& a, const Winding& winding);

struct PrismModel {
    const PrismMesh* mesh = nullptr;
    std::vector<double> nu;          // per prism [m/H]
    std::vector<Vec> magnetization;  // optional M0 per prism [A/m] (H = nu B - M0)
    std::vector<Vec> current;        // optional J per prism [A/m^2]
    std::function<Vec(const Vec&)> currentField;      // optional J(x), integrated with the element quadrature
    std::function<Vec(const Vec&)> boundaryPotential; // optional A(x) on the Dirichlet edges (Simpson line integral)
    // Tangential A = 0 on the bottom and top level (flux parallel to them); false leaves them natural
    // (H x n = 0). The section's outer boundary is always Dirichlet.
    bool dirichletEnds = true;
    // Optional initial guess for the edge unknowns (all edges, mesh numbering): warm start of a sequence
    // of nearby problems. Dirichlet edges keep their boundary values.
    const std::vector<double>* initial = nullptr;
    // Optional nonlinear material per prism (nullptr: the linear nu above). Any curve makes the solve a
    // Newton iteration (NewtonOptions); the curves must outlive the call.
    std::vector<const BHCurve*> curve;
    // Optional laminated prisms (sheets stacked along z): their own law along z, the law above (nu or curve) then
    // acting on the in-plane part, H_xy = nu(|B_xy|) B_xy and H_z = nuZ B_z, or h(|B_z|) of curveZ when given.
    // The energy density is w_xy(|B_xy|) + w_z(|B_z|). Empty, 0 or nullptr: isotropic. A curveZ makes the solve
    // a Newton iteration like a curve.
    std::vector<double> nuZ;
    std::vector<const BHCurve*> curveZ;
    // Optional windings whose linkage int A . J dV the solve reports (PrismResult::linkage).
    std::vector<Winding> windings;
    // Some winding's own current has a divergence (coils with open or ring ends: only their sum closes). Its linkage
    // depends on the gauge, so with MagnetoOptions::massProjection the solution is gauged with the mass matrix even
    // when the total source has no divergence (no load), as in the steps whose source is projected.
    bool divergentWindings = false;
    // Optional, per prism: the conductors (coil sides and their end rings). A source divergence is then removed inside
    // them first, so the current that closes it stays in the copper (MagnetoOptions::projectSource).
    std::vector<uint8_t> conductor;
};

// Newton iteration of the nonlinear problem R(a) = int H(B) . curl N - f = 0 with the exact tangent
// dH/dB = nu I + (dnu/db / b) B B^T at the quadrature points (the same six-point rule as the residual,
// so the tangent is the derivative of the discrete residual and a z-invariant model is the 2D Newton
// of the same triangulation). Each linear solve is the HX-preconditioned CG of MagnetoOptions.
struct NewtonOptions {
    int maxIterations = 30;
    double tolerance = 1e-6;     // |R| <= tolerance |f| (f: projected source vector)
    double lineSearchC = 1e-4;   // Armijo constant of the energy decrease
    // accept when |phi'(alpha)| <= sigma |phi'(0)| (phi: energy along the step), extrapolating up to maxStep:
    // in the knee of a B-H curve the Newton step from the stiff side is too short (the exponential-like
    // h(b) gives a residual ratio near 0.5 per full step, in the 2D FEM as well). IEEJ-D at rated current:
    // 17 Newton iterations with sigma 0.5 and maxStep 2, 14 with 0.1 and 4 (and with 0.05 / 8).
    double lineSearchSigma = 0.1;
    double maxStep = 4;          // longest step along the Newton direction
    int lineSearchTrials = 20;   // evaluations per line search
    // Inexact Newton: CG tolerance eta_k = gamma (|R_k| / |R_k-1|)^alpha (Eisenstat-Walker choice 2), at
    // most etaMax and at least MagnetoOptions::tolerance. false: every solve to MagnetoOptions::tolerance.
    bool inexact = true;
    double etaMax = 0.1, gamma = 0.9, alpha = 2;
    // Tried for cold starts in strong saturation, no gain (3D C-core at 2.0-3.2 T: 16-30 Newton iterations
    // with or without, also with a smooth Frohlich curve): the secant (Picard) matrix for the first steps,
    // and a first step with the secant matrix at the peak permeability (the 2D FDM seed). Off by default.
    int secantSteps = 0;
    bool peakStart = false;
    // The preconditioner of an earlier tangent (Hiptmair-Xu: nodal AMG, block factors, point diagonal) is kept over
    // the Newton iterations, its smoother residuals taking the current tangent. It is refreshed for the next
    // iteration (krylov::EdgeSystem::refresh) when the last CG with it took more than rebuildIterations beyond what a
    // fresh one would have needed (its decades of residual per iteration right after the build), and at once when
    // CG with it fails, breaks down or runs past that. rebuildIterations: the cost of a refresh in CG iterations
    // (IEEJ-D: 3.5 on the 27-layer end model, 5 on 2 layers); counted, not timed, so results do not depend on timings.
    bool reusePreconditioner = true;
    int rebuildIterations = 4;
    // called with the iteration (0: the start) and |R| / |f|, for the run's log
    std::function<void(int, double)> progress;
};

// Wall seconds of the parts of one solve (PrismResult::times).
struct PrismTimes {
    double assemble = 0;       // numbering, source vector, G and Pi (and K when linear)
    double projection = 0;     // the source projection and the gauge (mass matrix, Laplacian solves)
    double tangent = 0;        // Newton: the law passes that assemble the tangent K
    double preconditioner = 0; // Hiptmair-Xu setup (nodal Laplacian and AMG, block factors)
    double krylov = 0;         // CG
    double residual = 0;       // Newton: residual and energy evaluations (first residual and line searches)
    double post = 0;           // linkages, reluctivities, centroid fields
};

struct PrismResult {
    std::vector<double> a;     // line integrals of A on all edges [Wb]
    std::vector<Vec> B;        // flux density at each prism centroid [T]
    bool converged = false;
    int iterations = 0;
    double relativeResidual = 0;
    double sourceDivergence = 0; // max |G^T f| / max |f| before the projection
    double energy = 0;           // 1/2 int nu |B|^2 [J]
    // 1/2 f.a with the (projected) source vector f: the magnetic co-energy up to a constant that does not
    // depend on the rotor position or the currents (for zero boundary data). Torque = dW'/dtheta at fixed
    // currents.
    double coenergy = 0;
    double setupSeconds = 0, solveSeconds = 0;
    PrismTimes times;
    // Nonlinear solves: `iterations` sums the CG iterations of all Newton steps, `relativeResidual` is the
    // last CG residual, `converged` refers to the Newton tolerance. coenergy = f.a - int w(B) and energy =
    // int w(B) with the energy density w of each material (1/2 nu |B|^2 when linear).
    int newtonIterations = 0;
    int lineSearchEvaluations = 0;       // residual evaluations in all line searches
    int preconditionerBuilds = 0;        // Newton: preconditioners built (NewtonOptions::reusePreconditioner)
    double nonlinearResidual = 0;        // |R| / |f| at the end
    std::vector<double> residualHistory; // |R| / |f| at every Newton iterate
    std::vector<double> stepHistory;     // accepted step length alpha of every Newton step
    std::vector<int> linearHistory;      // CG iterations of every Newton step
    std::vector<double> nu;              // per prism: mean secant reluctivity of its quadrature points [m/H]
    // Per winding of the model: int A . J dV (Wb m^2 for a winding of unit current density) = f_w . a with the
    // winding's source vector projected like the model's source (MagnetoOptions::projectSource), so that it
    // does not depend on the gauge of the solution. Evaluated on the gauged solution (G^T a = 0), where the
    // projection term vanishes (with neither projectSource nor gaugeSolution it is the plain f_w . a of the
    // returned, ungauged solution, which depends on the gauge unless the winding is divergence-free). With
    // the model's current J = sum_k J_k j_k (j_k the windings) the co-energy satisfies dW' = sum_k linkage_k dJ_k
    // at fixed magnets and geometry.
    std::vector<double> linkage;
    size_t unknowns = 0, nonzeros = 0;
};

PrismResult solvePrism(const PrismModel& model, const MagnetoOptions& options = {}, const NewtonOptions& newton = {});

// Flux density inside a prism at barycentric (l0, l1, 1 - l0 - l1) and zeta in [0, 1].
Vec prismB(const PrismMesh& mesh, const std::vector<double>& a, size_t prism, double l0, double l1, double zeta);
// The vector potential there [Wb/m] (the edge interpolation of a; its gauge is the solution's).
Vec prismA(const PrismMesh& mesh, const std::vector<double>& a, size_t prism, double l0, double l1, double zeta);

// Stress of prism p at flux density B for the virtual work of a deformation (force.h, contactVirtualWork): the
// derivative of its energy int e(B) dV with B carried like a flux (B -> F B / det F under x -> x + u, F = I + grad u),
//   T_ij = H_i B_j - w' delta_ij,   H = de/dB,   w' = H . B - e,
// for the prism's law e(B) (linear nu, B-H curve, laminated: in-plane and axial laws), and for a magnet
// (e = e_law - M0 . B with M0 carried like B: the moment moves with the material)
//   T_ij = H_law,i B_j - M0_i B_j - B_i M0_j - (w'_law - M0 . B) delta_ij.
// For air T is the Maxwell stress nu0 (B B - |B|^2 I / 2). A current density carried like B adds nothing.
void prismStress(const PrismModel& model, size_t prism, const Vec& B, double T[3][3]);
// The field strength of prism p at flux density B: H = H_law(B) - M0 (the law as above); with nu, also the law's
// secant reluctivity in the plane and along z (the same unless laminated).
Vec prismH(const PrismModel& model, size_t prism, const Vec& B, double* nu = nullptr);
// The energy density of prism p's law at B, e_law(B) = int H_law . dB [J/m^3] (1/2 nu |B|^2 when linear, magnets
// included; the density of PrismResult::energy).
double prismEnergyDensity(const PrismModel& model, size_t prism, const Vec& B);

// Six-point rule (triangle edge midpoints x two-point Gauss in z), exact for the products of two
// fields of the element: f(prism, point, weight, B at the point).
void forEachQuadraturePoint(const PrismMesh& mesh, const std::vector<double>& a,
                            const std::function<bool(size_t prism)>& select,
                            const std::function<void(size_t prism, const Vec& x, double weight, const Vec& B)>& f);
} // namespace omfdm::d3
