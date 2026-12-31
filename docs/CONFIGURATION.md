# OpenMagFDM v2.1.0 configuration reference

This document is the normative reference for analysis YAML in v2.1.0. The
WebUI autocomplete file `webui/public/yaml-schema.json` must describe the same
contract. Historical research knobs may remain parseable for reproducibility,
but only the keys documented here are supported for production use.

## Compatibility and units

- Existing integer `slide_region_start/end` values retain pixel-index meaning.
- Decimal or exponent-form slide bounds (`0.05`, `5e-2`) mean physical metres.
- `polar_domain.r_start/r_end`, Cartesian `mesh.dx/dy`, and physical point
  coordinates are metres.
- Pixel ranges use zero-based image coordinates. Band end values follow the
  existing sliding implementation; verify the resolved range printed at start.
  Metre band bounds select the grid nodes nearest to both bounds, both
  included. `y` and `r` count upwards from the bottom image row, so a metre
  band along the rows is mirrored to image rows.
- User variables in `variables:` may be referenced as `$name` throughout the
  configuration. Runtime tokens such as `$step` are evaluated at solve time.

## Top-level structure

```yaml
coordinate_system: cartesian  # cartesian | polar
variables: {}
omp: { threads: 0 }
solver: {}
mesh: {}
polar_domain: {}
boundary_conditions: {}
polar_boundary_conditions: {}
material_presets: {}
materials: {}
flux_linkage: []
nonlinear_solver: {}
domain_decomposition: {}
transient: {}
iron_loss: {}
export: {}
```

## Coordinates and boundaries

Cartesian analyses require `mesh.dx`, `mesh.dy`, and four boundaries. Polar
analyses require `polar_domain` and four polar boundaries.

```yaml
coordinate_system: cartesian
mesh: { dx: 0.1e-3, dy: 0.1e-3 }   # pixel size [m]
boundary_conditions:
  left: { type: dirichlet, value: 0.0 }
  right: { type: dirichlet, value: 0.0 }
  bottom: { type: dirichlet, value: 0.0 }
  top: { type: dirichlet, value: 0.0 }
```

```yaml
coordinate_system: polar
polar_domain:
  r_start: 0.0            # 0 <= r_start < r_end
  r_end: 0.10
  r_orientation: horizontal
  theta_range: 2*pi
polar_boundary_conditions:
  inner: { type: dirichlet, value: 0.0 }
  outer: { type: dirichlet, value: 0.0 }
  theta_min: { type: periodic, value: 1.0 }
  theta_max: { type: periodic, value: 1.0 }
```

`r_start: 0` includes the axis. It is supported only with a Dirichlet inner
boundary; Neumann and Robin conditions are singular at the axis and fail fast.
For a periodic pair use `value: 1.0`; use `value: -1.0` for anti-periodicity.

Boundary `type` is one of `dirichlet`, `neumann`, `robin` and `periodic`; any
other value is an error. `periodic` must be set on both opposite sides, and
the radial `inner`/`outer` sides cannot be periodic. `neumann` is the
zero-flux side (`dAz/dn = 0`) and ignores `value`; for a given flux use
`robin` with `alpha: 0, beta: 1, gamma: <dAz/dn>`. Numeric values (`value`,
`alpha`, `beta`, `gamma`, `mesh.dx/dy`, `polar_domain` radii, magnetisation
`Br`/`Hc`/angles) accept a number or an expression such as `1.2*0.98`; text
that does not evaluate to a number is an error.

## Materials, presets and magnetisation

Every image colour used by the model should map to one `materials` entry. Of
materials with the same `rgb` the last one holds the pixels.

```yaml
material_presets:
  NdFeB_N40:
    mu_r: 1.05
    magnetization: { Br: 1.26, pattern: parallel, angle: 0 }
materials:
  air: { rgb: [255, 255, 255], mu_r: 1.0, jz: 0.0 }
  magnet:
    rgb: [255, 200, 0]
    preset: NdFeB_N40
    calc_force: true
```

Material values in the analysis override preset values. Nonlinear iron may be
defined with a B-H table/formula or the supported `mu_r` forms. The WebUI
material-library manager merges the selected library before launching the
solver. Magnetisation patterns include `parallel`, `parallel_array`,
`halbach_continuous`, `polar_anisotropy`, and `custom`; consult autocomplete
for the pattern-specific parameters. `magnetization.angle` is in degrees, unlike
`theta_range`, which is in radians.

`halbach_continuous` is a ring whose field has `p` poles on one side and next to
none on the other. `field_side: outside` is for an inner rotor; `field_side:
inside`, the default, for an outer rotor or a field in the bore. The first pole
spans `360/p` degrees from `orientation_offset` [deg] on and points outward, or
inward with `direction: inward`, as in `radial_array`. Up to version 2.0.0 the
field had `p - 2` poles and was always inside.

Positions in a pattern are metres: the centre `cx`, `cy` (default 0) and the
variables `x`, `y`, `r` and `theta` in `Mx` and `My` of `custom`. In a Cartesian
model they are measured from the bottom left pixel of the image, so a ring of
magnets in the middle of the image needs `cx` and `cy`. In a polar model they
are measured from the centre of the circles. The 3D solver measures them from
the rotation axis (see Magnets in the
[3D reference](CONFIGURATION_3D.md#magnets)).

A magnet follows `B = mu0 * mu_r * (H + M0)` with its linear (recoil) `mu_r`.
`Br` is the remanence (`B = Br` at `H = 0`), so `M0 = Br / (mu0 * mu_r)`; `Hc`
is the coercivity (`B = 0` at `H = -Hc`), so `M0 = Hc`. A demagnetisation
B-H curve gives `Br` and the recoil `mu_r`. With a nonlinear `mu_r` law there
is no single recoil slope and `M0 = Br / mu0`. Before 1.8.0 `M0 = Br / mu0`
was used for every magnet, which made a magnet with `mu_r > 1` about `mu_r`
times too strong.

## Nonlinear solver

Recommended v1.7.0 settings:

```yaml
nonlinear_solver:
  enabled: true
  solver_type: newton-krylov
  max_iterations: 100
  tolerance: 1.0e-3
  eisenstat_walker:
    enabled: true
    gamma: 0.9
    alpha: 2.0
    eta_min: 1.0e-6
    eta_max: 0.1
  anderson:
    enabled: false
    depth: 5
    beta: 0.3
  verbose: false
  export_convergence: true
```

The stiff reference B-H model has a residual plateau around `5e-3`; requesting
`1e-5` commonly exhausts the iteration limit without improving engineering
accuracy. OpenMagFDM nevertheless treats only the authored `tolerance` as
convergence: reaching `max_iterations` retains diagnostic fields but exits with
code `2`, so an unconverged sweep cannot silently appear successful.

Eisenstat-Walker reduces the work of early inner AMGCL solves; it does not relax
the outer `tolerance`. With `eta_max: 0.1`, difficult B-H curves can need more
than 60 outer iterations. Increase `max_iterations`, choose a tolerance justified
by the model, or disable Eisenstat-Walker for a slower comparison run. Do not
compare fields from two runs unless both report convergence.

The Newton matrix defaults to the consistent tangent (`jacobian: tangent`),
which in turn defaults to the energy line-search merit
(`line_search_objective: energy`). On Cartesian test models (C-core, magnet
circuit, motor; 256-512 px) the default pairing converged in every case in
6-24 outer iterations, where the former default `jacobian: secant` (residual
merit) needed 23-75 or did not converge; the tangent with the residual merit
needed 4-13 but failed in deep saturation. The tangent needs about 1.6x the memory of the secant. Set
`jacobian: secant` (residual merit by default) to restore the former
behaviour; `line_search_objective` can be set explicitly for either.

The stable baseline is Newton-Krylov with `anderson.enabled: false`. Anderson
acceleration is an experimental opt-in: each candidate is rebuilt with its own
field and permeability, then accepted only when the true nonlinear residual
decreases without increasing magnetic energy. The solver retries with a smaller
beta, rolls back and restarts the history on rejection, and disables Anderson
for the current solve after three consecutive rejections. If the iteration
limit is reached, OpenMagFDM exports the best evaluated state rather than the
last unchecked update.

Transient warm starts use only states that pass a bounded residual-quality
gate; a divergent step cannot seed the next one. When flux linkage is enabled,
`FluxLinkage/flux_linkage_status.csv` records `strict_converged`,
`state_reusable`, iteration count and residual for each row while the established
`flux_linkage.csv` schema remains unchanged.

## Transient motion

The preferred syntax is `slides:`. The legacy single-slide keys remain
backward compatible.

```yaml
transient:
  enabled: true
  enable_sliding: true
  total_steps: 100
  parallel_chunks: 3
  slides:
    - name: rotor
      kind: band
      direction: vertical
      region_start: 0.05       # decimal -> metres
      region_end: 0.09
      angle_deg: 0.25          # polar rotation; overrides pixels_per_step
      pixels_per_step: 1
      wrap_mode: auto
```

- `direction: vertical` bounds columns and moves content vertically;
  `horizontal` bounds rows and moves content horizontally.
- Metre bounds are legal only when the bounded axis is Cartesian x/y or polar
  r. A polar theta-axis band must use integer pixels.
- `angle_rad` takes precedence over `angle_deg`; either takes precedence over
  `pixels_per_step` and is polar-only.
- Cartesian supports multiple independent band/rectangle slides. Polar
  currently applies only `slides[0]` and prints a warning for additional ones.
- A moving magnet keeps its magnetisation: the `magnetization` pattern describes
  the magnets where they are in the first step, and moves and turns with them.
  Magnets outside the slides stay as they are. A magnet that comes round through
  an anti-periodic side is reversed.
- `wrap_mode`: `auto`, `periodic`, `antiperiodic`, or `vacuum`.
- `parallel_chunks: 2..4` improves long-sweep throughput but creates one cold
  first step per chunk and multiplies memory use by the chunk count.
- `export_fields: [Az, Forces]` writes only these fields in each step, all when
  it is missing. The names are under
  [Result files and exported fields](#result-files-and-exported-fields).

Rectangle motion is Cartesian-only:

```yaml
slides:
  - name: mover
    kind: rectangle
    rect: [100, 50, 200, 150]
    dx: 0.5
    dy: "$speed*sin(2*pi*$step/$N_step)"
    vacuum_rgb: [255, 255, 255]
```

## Iron loss

A transient analysis over one period of the field gives the iron loss of every
material with the coefficients `c1`, `c2` and `k`, in the FDM, the FEM and the 3D
solver:

```yaml
transient:
  enabled: true
  total_steps: 60        # one period: 60 steps of 1.5 deg
  slides: [{ kind: band, region_start: 0.02, region_end: 0.05, angle_deg: 1.5 }]
iron_loss:
  period: 1/200          # T [s], here 200 Hz
  steps: 60              # steps in T: the last ones of the run; default: all of them
  max_harmonic: 20       # default: every harmonic the steps resolve (steps / 2)
materials:
  core:
    rgb: [128, 128, 128]
    preset: steel
    iron_loss: { c1: 180, c2: 1.2, k: 1.8 }   # for W/m3
    # the same in W/kg: { c1: 0.02353, c2: 1.569e-4, k: 1.8, unit: W/kg, density: 7650 }
```

At every point the flux density of the period is split into its harmonics
`n = 1, 2, ...` with the frequencies `f = n / T`, and the loss density is the sum of

```text
c1 f B^k + c2 (f B)^2        [W/m3], f in Hz, B in T (peak value)
```

over them: the first term is the hysteresis loss, the second one the eddy-current
loss. The mean of the field over the period gives no loss. Where a harmonic turns
instead of swinging along a line, `B^k` and `B^2` are summed over the two half axes
of its ellipse. The loss is calculated from the finished fields: it does not act back
on them, and minor hysteresis loops get no extra loss.

`c1`, `c2` and `k` stand in `iron_loss` of the material or of its preset. They come from
the loss curves of the sheet: `loss / f` at a constant B is a straight line over `f`
that starts at `c1 B^k` and rises by `c2 B^2` per Hz. Two curves at different
frequencies give all three. Without the block `iron_loss` at the top the coefficients
are read but no loss is calculated.

### Period and steps of the iron loss

The last `steps` steps of the run must be exactly one period, without the first
step of the next one: 60 steps of 1.5 deg for a period of 90 deg. The first steps of a
longer run are left out.

The field of every part must repeat after the period, as seen from the part itself.
A stator repeats after one electrical period. A rotor repeats when also the slots
lie as before: in a machine with `Q` slots and `p` pole pairs after a turn of
`360 / gcd(Q, p)` degrees. With 48 slots and 4 pole pairs that is 90 deg, one
electrical period; with 9 slots and 4 pole pairs a full turn, four electrical
periods. `period` is the time of that turn: its degrees divided by `6 n`, with `n` in
revolutions per minute.

A warning tells when the field changes more than twice as much from the last step back
to the first one as between two steps in a row: then the steps are not one period.

### Steps, mesh and harmonics of the iron loss

- At least 3 steps are needed; harmonic `n` needs more than `2 n` of them. Slot
  harmonics count: with 12 slots per electrical period, 60 steps resolve them up to
  the second order.
- A part that moves by whole pixels meets the pixel steps of its neighbours as
  harmonics that the real field does not have. The eddy-current term grows with
  `f^2` and overstates them. Look at `IronLoss/harmonics.csv` and cut them off with
  `max_harmonic`.
- The FEM meshes every step anew. Its flux density is averaged at the nodes within a
  material first. A finer mesh in the iron (`fem_max_spacing` of the material)
  makes the loss smoother and more accurate.
- The flux density of the period is kept in memory: 8 bytes per step and pixel of
  lossy material, 480 MB for a million pixels and 60 steps. With `parallel_chunks` it is
  held once.
- Pixels count when their colour is that of the material. Blended pixels on an
  edge belong to none, and a part that leaves the image or is covered by another
  one in some step is left out there, with a warning.

### Iron loss of a stack in 2D

2D losses are per metre of depth [W/m] and for the part of the machine in the model:
multiply them by the length of the stack, and those of a sector by the number of
sectors. The WebUI does the latter in the view of the full machine.

When the length includes the insulation between the sheets (stacking factor `kf`),
the flux density in the sheets is higher than that of the model by `1 / kf`. Then
give the coefficients `c1 kf^(1 - k)` and `c2 / kf`. The 3D solver does this itself
for materials with `lamination`.

### Result files of the iron loss

The folder `IronLoss` of the result holds:

| File | Content |
|---|---|
| `iron_loss.csv` | per material and `_TOTAL`: `area_m2`, `hysteresis_W_per_m`, `eddy_W_per_m`, `total_W_per_m`, `mean_W_per_m3`, `max_W_per_m3` |
| `harmonics.csv` | per material and harmonic: `frequency_Hz`, `amplitude_T` (the mean over the material, as a root of the mean square), `hysteresis_W_per_m`, `eddy_W_per_m` |
| `density.tiff` or `density.csv` | map of the loss density [W/m3], the parts where they are in the first step; `export_fields` does not leave it out |
| `iron_loss.json` | the same sums with the period, the steps used and the warnings |

The page Results of the WebUI shows them under "Over one period": "Iron loss", "Iron
loss by harmonic" and "Iron loss density".

## Windows CPU use

The packaged Windows solver uses the current MSVC OpenMP runtime. Sparse AMG
matrix-vector products are usually limited by memory bandwidth, so all logical
processors need not remain at 100%. In automatic mode OpenMagFDM uses physical
cores on Windows; `omp.threads` or `OMP_NUM_THREADS` can override this. On the
12-core/24-thread Ryzen reference machine, 12 threads completed the 1.34M-DOF
nonlinear step about 5% faster than 24 threads. For long independent sweeps,
`parallel_chunks: 2..4` is normally a larger throughput improvement than forcing
SMT, at the cost of multiplying solver memory use.

## Domain decomposition

DD is an optional polar accuracy mode, not a general speed switch.

```yaml
domain_decomposition:
  enabled: true
  bands:
    - [0, 52, 4, 4]
    - [52, 330, 1, 1]
    - [330, 450, 4, 4]
  robin_p: 12.0
  overlap: 4
  max_outer: 8
  max_inner: 3
  tol: 1.0e-3
  relax: 1.0
```

Bands are `[c0, c1, cf_r, cf_theta]`. They must tile the full radial range.
Keep air gaps, magnets, coils and saturated teeth at `1,1`, and place band
interfaces inside iron. Experimental theta patching/coarse-space/gap-link
knobs remain off by default and are not supported through the WebUI.

## Solver engine (FDM or FEM)

`solver.engine` selects the solver: `fdm` (default) or `fem`, the image-based
2D finite element engine. Any other value is an error. The FEM reads the same
configuration and image: Cartesian and polar coordinates, materials, presets,
magnetisation patterns, B-H curves and formulas, `variables`, transient runs
with slides and `parallel_chunks`, and anti-aliased permeability. It writes
the FDM result folders on the same pixel lattice, plus `Energy.txt` (total
co-energy), `Mesh/` and `fem_report.json` (`fem_steps.csv` for a transient
run).

### FEM mesh and element size

The mesh and its refinement are set under `solver.fem`. They need `engine: fem`:
without it the FDM runs and ignores them without a warning.

```yaml
solver:
  engine: fem
  fem:
    mesh:
      min_spacing: 0.0002      # [m] at material interfaces and walls
      max_spacing: 0.002       # [m] inside regions (default 10*dx)
      max_growth_ratio: 1.3    # optional size grading (> 1)
      gap_layers: 2            # element layers across a narrow air gap
    refinement:
      enabled: true            # adaptive ZZ refinement
      max_rounds: 3
      force_tolerance: 0.05    # force-goal stop (used with calc_force)
    mesh_only: false           # true: build and check the mesh only
materials:
  magnet: { rgb: [255, 0, 0], mu_r: 1.05, fem_max_spacing: 0.0005 }
```

`max_spacing` is the element size inside all regions; the default is `10*dx`.
`fem_max_spacing` [m] in a material replaces it inside that material: a smaller
one for thin magnets or for a small body whose force matters, a larger one
where the field hardly changes. It must not be below `min_spacing`.

Other mesh keys are `boundary_tolerance`, `min_angle_deg` and `max_nodes`;
refinement also takes `theta` and `target_relative_error`. With a
`calc_force` material the mesh is refined for the forces automatically.

`max_nodes` (default 2000000; 200000 up to v1.8.0) guards against element
sizes far finer than intended: a mesh above it stops with
`FEM_MESH_TOO_LARGE`, and the adaptive refinement keeps the last mesh below
it. It is no memory limit; a nonlinear motor model of 1.1 million nodes
peaked at 3.1 GB, while writing the results. Above about 150000 unknowns the
Newton steps are solved iteratively (AMG + CG), below directly.

### FEM forces

Every `calc_force` material gets the virtual work of a rigid motion of its
elements, whether it touches other bodies, the domain boundary or a periodic
seam or not.

- Between touching bodies the row is the force across a vanishing air gap
  (a magnet on iron is pulled onto it, as in the FDM). The contact moves
  with the magnet, else with the non-magnetic body, else with both bodies
  (iron on iron), so its shear on a magnet follows the magnetisation.
- A body of non-magnetic materials only (a coil) gets its Lorentz force
  (current density times B over its area); with a current, `mu_r` within
  0.001 of 1 counts as non-magnetic (copper's 0.999991). The rest of its
  virtual work goes to the magnetic bodies it touches (else to those of its
  group), so a `_GROUP` row with iron or a magnet in it is unchanged; touching
  coils alone sum their Lorentz forces.
- On a side the boundary under the body moves with it. On a periodic or
  anti-periodic seam the body continues on the other side, so a rotor of a
  sector model that reaches the inner radius and the seams gets its torque
  (times the number of sectors for the whole machine).
- All rows, the other bodies and the sides balance exactly. On a given mesh a
  row does not depend on which other materials have `calc_force` (the
  automatic force refinement follows the `calc_force` bodies only, so its
  mesh can differ).
- Touching bodies are also reported together as a `_GROUP:a+b` row, the sum
  of their rows. Rows starting with `_` are not bodies of their own.
- The row of a single material in contact converges with the mesh more
  slowly than the group row; check a machine's torque on the group row (rotor
  core + magnets). Under anti-periodic seams a material's sign twins count as
  that material.
- The automatic force refinement stops when the forces of the groups change
  less than `force_tolerance` between two rounds. On a very coarse image
  (a few pixels across the air gap) it can stop early; set
  `solver.fem.mesh.max_spacing` or the refinement rounds for such models. It
  also stops before a mesh of more than 200000 nodes (status `node_limit` in
  `fem_report.json`), because it runs in every step and every parallel chunk;
  setting `max_nodes` replaces that limit.
- The force on a small body far from the others is only as accurate as the mesh
  close to it: set a small `fem_max_spacing` in its material. On a coarse mesh
  without refinement such a row had an error of about 3 % where v1.8.0 had 1 %;
  with the automatic refinement most rows stay within about 2 %.

### Limits of the FEM

- `domain_decomposition` is an FDM mode; the FEM warns and solves the whole
  domain.
- A net current without a return path (no Dirichlet, Robin or anti-periodic
  side) is rejected.
- Anti-periodic theta over the full turn is not supported.
- FEM and FDM results differ by their discretisation error, mostly the field
  mesh; refine both for a comparison.
- A polar sector that reaches the axis (`r_start: 0`) often fails with
  `FEM_MESH_FAILED` (minimum angle, inverted triangles) when the image has
  narrow pixels at the axis; use a small positive `r_start`.

## Force, flux and output

`calc_force: true` selects materials for the force calculation in both static
and transient analyses. In both engines every `calc_force` material gets the
virtual work of a rigid motion of it (its pixels in the FDM, its elements in
the FEM, see [FEM forces](#fem-forces)), whether it touches other bodies, a
side of the domain or a periodic seam or not. Touching bodies are also reported
together as a `_GROUP:a+b` row, the force on them as one rigid body (the sum of
their rows when every member has `calc_force`).

### FDM forces

- Between touching bodies the row is the force across a vanishing air gap.
- A body of non-magnetic materials only (a coil) gets its Lorentz force; the
  magnetic bodies it touches get the rest of its virtual work, so their
  `_GROUP` row is unchanged.
- On a side the boundary under the body moves with it; on a periodic or
  anti-periodic seam the body continues on the other side (a sector rotor on
  the inner radius gets its torque).
- The air pixels touching a body move with it, and the weight of the motion
  changes in the air between bodies. Across an air gap of one pixel it
  changes on the body surfaces and across two pixels in one step, where the
  row is less accurate: give a gap three pixels or more.
- All rows, the other bodies and the sides balance exactly. A row does not
  depend on which other materials have `calc_force`, nor on the thread count.
- `solver.fdm.force_method: amperian` gives the Distributed Amperian rows of
  v1.8 instead (`virtual_work` is the default). There a magnetised
  `calc_force` body must not touch a non-periodic side, and the rows of
  touching materials are a decomposition of their `_GROUP` row. Any other
  value is an error; the FEM ignores the key.
- Of materials with the same `rgb` the last one holds the pixels, in the field
  and in the forces.
- A transient run without `Forces` in its exported fields does not evaluate
  the forces.

Legacy Maxwell-stress implementations remain research APIs but are not the
default export path.

### Flux linkage

`flux_linkage` supports a point/path form and an area-averaged material form in
both Cartesian and polar coordinates. In polar coordinates the average uses the
physical-area Jacobian (`r * dr * dtheta`), and a path point `[x, y]` is in
metres about the polar origin (`r = |(x, y)|`, angle `atan2(y, x)` minus
`theta_offset`), as the FEM engine reads it. A material entry may define both
sides or only the coil cross-section present in an antiperiodic half-period
domain:

```yaml
flux_linkage:
  - { name: phase_U, material_a: coil_U_pos, material_b: coil_U_neg }
  - { name: phase_V_half, material_a: coil_V_pos } # +mean(Az) over this section
  - { name: phase_W_half, material_b: coil_W_neg } # -mean(Az) over this section
```

### Result files and exported fields

```yaml
export:
  format: tiff
  precision: double
  async: true
  async_queue_depth: 2
  tiff: { compression: deflate, predictor: 3 }
```

By default the field files are TIFF with 64-bit numbers (`precision: double`),
written in the background (`async: true`). `format: csv` writes CSV files
instead (kept for compatibility); `format: both` writes both.
`transient.export_fields` may restrict output to `Az`, `Mu`, `H`, `Jz`,
`InputImg`, `BoundaryImg`, `Forces`, and `EnergyDensity`. `async_queue_depth` must be in `1..16`; a larger queue can
overlap more disk I/O but retains more full-field snapshots, so the default is
recommended unless storage profiling shows that writes are the bottleneck.

## Removed/deprecated configuration

The old material-level `coarsen`, `coarsen_ratio`, top-level `coarsening`, and
custom Galerkin/JFNK tuning keys are ignored with warnings. Remove them from
new configurations. AMGCL native multigrid is the production linear solver;
`domain_decomposition` is the supported variable-resolution accuracy mode.
