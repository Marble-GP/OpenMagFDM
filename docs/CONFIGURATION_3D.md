# OpenMagFDM 3D configuration reference (MagFEM3D)

MagFEM3D analyses rotating machines in 3D. The machine section (a polygon
section, a label image or the section of a CAD model) is meshed with
triangles, extruded along z into prisms, and joined to a structured air-gap
band that turns the rotor in whole band steps. The magnetic vector potential
is solved with edge elements, with linear or nonlinear (B-H) iron, permanent
magnets and current-driven windings; the torque comes from the Arkkio method
in the band.

The 3D solver is experimental (the `feature/v2-3d` branch). It is built only
with `-DOMFDM_BUILD_3D=ON` and is not part of the 2D release packages.

## Running

```text
MagFEM3D CONFIG.yaml --output FOLDER [--mesh-only]
```

- `CONFIG.yaml` is an analysis YAML with `dimension: 3`.
- `--output` names the result folder. It must be new or empty: MagFEM3D
  never overwrites results.
- `--mesh-only` builds and checks the section mesh (`Mesh/`,
  `fem_report.json`, with the size estimate) without solving.

Before the solve the run estimates the unknowns and the memory
(`fem_report.json`: `estimate`). The estimate `memory_gb` is an upper one:
measured peaks were 1 to 1.6 times below it, down to `memory_low_gb`. The run
stops with `FEM3D_TOO_LARGE` when `memory_gb` is above
`solver_3d.memory_limit_gb`. Without that key it stops only when even
`memory_low_gb` is above the physical memory, and warns when `memory_gb` is
above 80 % of it; `memory_limit_gb: 0` turns the check off. With `--mesh-only`
it warns instead of stopping. The measured peak is `peak_memory_gb`.

Exit codes: `0` done, `2` a step did not converge (the results are written),
`1` an error. Once the folder exists, an error is also written to
`fem_report.json` (`status: error`, `error`).

## Compatibility with the 2D YAML

The 3D file uses the 2D format wherever the meaning carries over, so a 2D
analysis can be turned into a 3D one by adding `dimension: 3`, the section and
the 3D-only blocks.

- Shared keys: `variables`, `omp`, `material_presets`, `materials`,
  `flux_linkage` (the material form) and `transient` (`total_steps`, the
  first slide and `export_fields`).
- 3D-only keys: `section`, `gap_band`, `section_mesh`, `stack`, `solver_3d`,
  `torque`, `export`.
- 2D-only keys (`coordinate_system`, `mesh`, `polar_domain`,
  `boundary_conditions`, `polar_boundary_conditions`, `nonlinear_solver`,
  `domain_decomposition`, `solver`) and 2D-only material keys
  (`fem_max_spacing`, `coarsen`, `coarsen_ratio`) give a warning and are
  ignored (the periodic seams of a 2D sector model are `section.sector` in
  3D). Any other unknown key is an error.
- Lengths are metres. Angles carry `_deg` in their name, except the 2D names
  that are radians (`theta_range`, `theta_offset`).
- Numbers may be expressions (tinyexpr, as in 2D). `$name` stands for a user
  variable from `variables` (variables may use each other), `$pi`, `$e`,
  `$mu0`, or a runtime value: `$step` (the step, from 0), `$rotor_angle` (in
  `jz`: the rotor angle of the step [rad]) and `$A` (in `jz`: the section area
  of the material [m^2]). `$N` and the pixel sizes of 2D are not defined in
  3D.

## Top-level structure

```yaml
dimension: 3
variables: {}
omp: { threads: 0 }          # 0: all cores
section: {}                  # polygons | image | cad, and parts rules
gap_band: {}
section_mesh: {}
stack: {}
material_presets: {}
materials: {}
flux_linkage: []
transient: {}
solver_3d: {}
torque: {}
export: {}
```

The rotation axis is the z axis: the section's origin is the centre of the
rotor. The section's outer boundary and the bottom and top of the mesh carry
tangential A = 0 (the flux runs parallel to them), as a Dirichlet A = 0
boundary does in 2D.

## Section

`section` takes exactly one of `polygons`, `image` and `cad`. File paths are
relative to the YAML's folder.

### Polygon section

```yaml
section:
  polygons: machine.json
  parts:
    - { match: { role: stator }, material: iron }
    - { match: { role: magnet }, material: magnet }
    - { match: { role: coil, phase: A+ }, material: coil_A_pos }
```

The polygon JSON gives lengths in `units` (`mm` or `m`, default `mm`), the
domain (`box`, `circle` or `loop`) and the parts in paint order: a later part
covers an earlier one. A part has closed `loops` of points `[x, y]` or
`[x, y, bulge]` (the DXF bulge of the segment to the next point, `tan(sweep/4)`,
so arcs are exact) and `circles` (`{center, radius}`); loops inside loops are
holes (even-odd). Any other key of a part (`role`, `phase`, ...) is data for
the `parts` rules.

```json
{"units": "mm", "domain": {"box": [-60, -60, 60, 60]},
 "parts": [{"role": "stator", "circles": [{"center": [0, 0], "radius": 56},
                                          {"center": [0, 0], "radius": 28}]},
           {"role": "magnet", "loops": [[[10, -5], [14, -5, 0], [14, 5], [10, 5]]]}]}
```

### Parts to materials

Each part of a polygon or CAD section takes the material named by its own
`material` key, else the first rule of `section.parts` whose `match` keys all
equal the part's values (strings, numbers or booleans). A part no rule matches
is an error. Image sections use the materials' `rgb` instead.

### Label image (square pixels)

```yaml
section:
  image:
    file: machine.png
    pixel_size: 3.125e-5       # [m]
    origin: [-0.06, -0.06]     # bottom-left corner [m]; default: the image centred on the axis
    air_rgb: [255, 255, 255]   # default white
    fit: true                  # fit lines and arcs (false: follow the pixel edges)
    fit_tolerance: 0.75        # [pixels]
```

Image sections need MagFEM3D built with OpenCV (it reads the PNG); a build
without OpenCV stops with an error. Every pixel holds the material whose `rgb` it has; air is `air_rgb` or the
colour of any air material (see Materials). Colours that belong to no material are an error. The boundaries
between colours are traced along the pixel edges, cut where three colours
meet, and fitted with straight lines and circular arcs (arcs about the axis
are made concentric and the band circles exact).

Accuracy: an edge that runs along the pixel grid is known only to a pixel, so
its position (and the torque that depends on it) moves with the raster's
phase; tilted edges fit to about 0.01 pixel. For torque within about 0.5 %,
use pixels of 1/16 of the air gap or finer (a 0.5 mm gap: 0.03125 mm). A
coarser image gives a warning.

### Polar label image

The polar lattice of the 2D solver, over the full turn:

```yaml
section:
  image:
    file: machine_polar.png
    polar:
      r_start: 0.0
      r_end: 0.06
      r_orientation: horizontal   # r along the columns (vertical: along the rows)
      theta_range: 2*pi           # the full turn (the default; a sector is an error)
      theta_offset: 0.0           # [rad]
    pixel_size: 3.0e-5            # optional, see below
```

Pixel (a, b), with a along r and b along theta and rows counted from the
bottom, is centred at radius `r_start + a dr` and angle
`theta_offset + b dtheta`, with `dr = (r_end - r_start) / (nr - 1)` and
`dtheta = 2 pi / ntheta`, as in 2D. Outside `r_start..r_end` is air. The
image is resampled onto square pixels (each takes the polar pixel nearest its
centre; by default the polar pixel size at the band, `pixel_size` sets it) and
then fitted as above.

Radial lines and circles about the axis run along the polar lattice, so they
are known only to a pixel (`dr`, or `dtheta` in angle). Sector images
(`theta_range` below 2 pi, periodic or anti-periodic) are not supported:
the 3D machine needs the full turn.

### CAD section (STEP or STL)

```yaml
section:
  cad:
    file: motor.step           # .step/.stp or .stl
    z: 0.030                   # the section plane [m]
    box: [-0.06, -0.06, 0.06, 0.06]   # the section domain [m]; default: the model's extent and 5 % more
    part_data: part_data.json  # one object per solid (role, phase, ...), in the model's order
    deflection: 2.0e-7         # STEP curves other than lines and circles, as polylines [m]
    fit_tolerance: 1.0e-7      # STL: arcs fitted to the slice [m]
    corner_deg: 20             # STL: corners between fitted pieces
    stl_unit: 1.0e-3           # STL: length unit of the file [m] (default mm)
  parts:
    - { match: { role: stator }, material: iron }
```

The section of every solid becomes a part (lines and circles of a STEP model
exactly; an STL slice is fitted with lines and arcs). Parts carry `solid_id`,
`material_id`, `volume_mm3`, `centroid_mm`, `z_range_mm` and the keys of their
`part_data` entry, for the rules. The section is written to
`Mesh/section_polygons.json`.

The CAD route needs MagFEM3D built together with MagVoxelizer (the root
CMake with `OMFDM_BUILD_3D=ON` and Open CASCADE). Elsewhere, write the section
with `MagVoxelizer model.step --section-z Z --part-data part_data.json` and
give the result as `section.polygons`.

### Sector models

```yaml
section:
  polygons: motor.json         # the whole machine's section
  sector: { count: 4, anti_periodic: true, start_deg: 7.5 }
```

A machine that repeats `count` times round the axis can be solved on one
sector: the section between the rays at `start_deg` and
`start_deg + 360 / count`. The section (polygons, image or CAD) stays the whole
machine's. The sector is cut from it, and the materials of the other sectors
are read from it. With `anti_periodic: true` the field is reversed from one
sector to the next: a pole pitch, `count` the number of poles. Without it the
field repeats: `count` the number of pole pairs or another divisor of the
machine's symmetry.

- `count` (2 or more) must divide `gap_band.sectors`, and an anti-periodic
  sector needs an even count. `start_deg` (default 0) must be a whole number
  of band steps (`sectors: auto` takes care of both).
- Put the sides between coils: a coil side touching them is an error. They
  may cut iron, magnets and air.
- The rotor turns as in the whole model. What leaves the sector at one side
  comes back at the other (reversed when anti-periodic).
- The results are the whole machine's: torque, co-energy, energy, flux
  linkage, winding linkage and the material areas (`fem_report.json`
  `section.material_area_m2`; the sector's own are under `section.sector`).
  `$A` in `jz` is the whole machine's area. A force body is a material with
  its copies in all sectors, named by their materials (for example
  `coil_A_neg+coil_A_pos`, in name order, with `@rotor` or `@stator` only for
  a material on both sides of the band): its torque is the whole machine's, its
  in-plane force zero. `gap_rms_Br_T` is the same as the whole machine's.
- `Mesh/` and `Fields/` hold the sector only.
- The run checks the statement. The copy of each face in every other sector
  must have the same material law, its magnetisation turned with it (and
  reversed when anti-periodic), and at every step the same current density
  (the opposite when anti-periodic). A mismatch is a warning in
  `fem_report.json`, and the results are then not the whole machine's.
- Not with `coil_ends: ring` or windings on the rotor.

On the IEEJ-D model (4 poles, 24 slots, nonlinear iron), a quarter
anti-periodic sector and a half periodic sector give the torque of the whole
section to 0.05 % and the flux linkage to 2e-4 (the meshes differ). Over a
sweep of 100 degrees the quarter sector stays within 0.13 % of the peak torque
and takes 40 % of the whole model's time.

## Air-gap band and section mesh

```yaml
gap_band:
  r_inner: 0.0275      # [m]; the band lies in the air gap, between rotor and stator
  r_outer: 0.0280
  layers: 4            # radial cells (>= 2); the rotor slides on the middle circle
  sectors: auto        # angular steps over the full turn (the rotor turns in these): auto or a number
  torque_tolerance: 0.002   # auto: the largest relative torque error from the band (estimate)
  rotor: inner         # inner: the parts inside the band turn; outer: those outside (outer rotor)
section_mesh:
  gap_size: 0          # element size next to the band [m]; 0: the band's angular step
  max_size: 0          # largest element [m]; 0: 16 gap_size
  growth: 1.25         # size growth away from the band
  min_angle_deg: 25    # triangle quality target (at most 33)
  deflection: 1.0e-6   # largest distance of a curved boundary from its chords [m]
  max_nodes: 2000000
  parts:               # optional sizes per material [m]
    magnet: { edge_size: 0.0002 }   # on the material's boundaries, growing like the band's
    core: { max_size: 0.001, edge_size: 0.0002 }
    air: { max_size: 0.002 }        # also the faces of no material
```

The band may cover only air. Curved edges need a small deflection: a chord
error of a few micrometres in the gap shifts the torque by a percent.

`sectors: auto` (also when `sectors` is left out) sets the count from the
section. The run finds the air gap g between the magnetic parts (iron,
magnets, B-H materials) nearest to the band on either side. The Arkkio
torque error from the band step s (at the band's middle radius R) stayed
below 0.85 (s/g)^2 sqrt(g/R) on test machines (gaps 0.25 to 2 mm, radii 10
to 30 mm, open and narrow slots, 4 band layers) and on IEEJ-D (0.55 % at
1440 sectors, bound 0.66 %; 0.06 % at 2880, bound 0.17 %). The count is the
smallest that:

- keeps this bound within `torque_tolerance`;
- keeps the band's polygons within `section_mesh.deflection` of their
  circles;
- is a multiple of what the steps need: `section.sector.count`, and whole
  band steps for `start_deg` and the rotor angles. For example, 7 degree
  steps need a multiple of 360.

Up to 1.25 times that count, it takes the first one whose nodes lie within
a quarter step of the part corners on the band circles (such as slot
openings). The mesher moves the nearest node onto each corner; half a step
distorts the band and can fail the mesh. On IEEJ-D the bound needs 2634
sectors, the slot corners give 2640, and the torque is within 0.1 % of a
much finer mesh.

The report's `band` entry holds:

- the gap found (`magnetic_gap_m`);
- `step_over_gap` and `torque_error_bound`, also for a given count;
- `vertex_snap_steps`: the largest corner move, in band steps;
- under `auto`, the counts each rule needs.

Leave `torque_tolerance` at 0.002 for sweeps that compare torques. Raise it
(for example to 0.005) for quick runs.

With `rotor: outer` everything outside the band turns, the outer air and
boundary included, and the torque is the outer side's: minus the torque on
everything inside the band (Arkkio). The outer boundary should then be a
circle about the axis (a box turned with the rotor would cut its corners).
Parts named `@rotor` / `@stator` in `Forces/forces.csv` follow the side.

Element sizes grow by `growth - 1` per unit distance from the band. `parts`
refines single materials: `max_size` is the longest triangle edge inside the
material's faces (met strictly there, together with the band's size), and
`edge_size` is the size on their boundaries, growing by `growth - 1` per unit
distance on both sides. The smallest size wins. Next to the band circles no
rule goes below the band step: the band's nodes stay as they are.

Torque in a thin air gap depends mostly on the band. On the IEEJ-D model
(0.5 mm gap), 1440 sectors give a torque 0.4 to 0.6 % low and 2880 sectors
agree with a much finer mesh to 0.1 %. Refining the part boundaries did not
make the torque converge faster than the default grading. Use `parts` for
local fields (flux density in bridges, magnet corners, iron loss regions).

## Stack

```yaml
stack:
  z0: 0.0
  z1: 0.06
  layers: 2                  # or grading: { first: 0.002, ratio: 1.25 } (from both ends)
  air: { layers: 0, ratio: 1.5, length: 0.02 }   # air layers above and below
  part_ends: extended        # extended: every part spans the stack (a 2D problem)
                             # actual: parts keep their own z range (z_range_mm, or z0/z1 in the polygons)
  coil_ends: { type: extended }  # extended | confined | ring (below)
  extra_levels: []           # z levels moved onto part ends [m]
```

Two extra levels that would move the same mesh level are an error (add stack
layers).

`coil_ends` says how the windings close outside their z range (the stack, or
their own range with `part_ends: actual`):

- `extended` (default): the coil sides run straight through every layer to the
  end planes. There is no end-winding field: the closest to a 2D model.
- `confined`: the coil sides stop `overhang` [m] past their z range, with open
  ends. Only the solver's source projection closes them (a gradient current
  through the whole volume), so this is a rough bound, not a model.
- `ring`: as `confined`, closed above and below by an end ring `ring_length`
  [m] long (default 0.01): an air annulus over the radii of the coil sections
  that carries a circumferential current. Each coil side's current enters the
  ring at its angle and spreads evenly round it, with no net circulating
  current. The current that turns from a coil side into the ring is closed
  inside the ring, so the coil sides keep their exact current. The closure is
  exact when the winding currents add up to zero at every step (balanced phases
  with coil sides of equal area); every coil side must be on the stator side
  and have the same z range, and the rings must not overlap iron or magnets.
  The flux linkage then includes the end rings.

```yaml
  coil_ends: { type: ring, overhang: 0.005, ring_length: 0.01 }
```

The ring layers are the z layers whose middle lies in the ring; put air layers
(and, if needed, `extra_levels`) there.

## Materials

Materials use the 2D format.

```yaml
material_presets:
  pure_iron:
    B-H: "($H/(40 + 0.52*$H) + 4*pi*1e-7*$H) * (1/(1 + exp(-0.1*($H - 40))))"
materials:
  air:    { rgb: [255, 255, 255], mu_r: 1 }
  stator: { rgb: [128, 128, 128], preset: pure_iron }
  magnet: { rgb: [255, 0, 0], mu_r: 1.05,
            magnetization: { Br: 1.27, pattern: parallel_array, p: 4,
                             orientation_offset: -45, direction: inward } }
  coil_A_pos: { rgb: [200, 40, 40], jz: "$Je*cos($te)" }
  core:   { rgb: [100, 100, 100], preset: pure_iron,
            lamination: { stacking_factor: 0.95, in_plane: true } }
```

- `mu_r`: a constant, a formula of `$H` or a table `[[H...], [mu_r...]]`
  (H >= 0, increasing). As in 2D, `mu_r` is B / (mu0 H): an H-dependent `mu_r`
  is the B-H curve B = mu0 mu_r(H) H, and values below 1 count as 1. Above the last table point B rises with slope mu0;
  `dmu_r_extrapolation` is 2D only (ignored with a warning). A magnet needs a
  constant `mu_r`.
- `B-H`: a formula of `$H` (B in T, H in A/m) or a table `[[H...], [B...]]`
  with H >= 0 for soft iron. A magnet may give its demagnetisation curve
  instead of `Br` and `mu_r`, read as in 2D: a table with H < 0, or a formula
  with B != 0 at H = 0 (`bh_type: auto`, the default) or with
  `bh_type: magnet`. A table through both quadrants with B = 0 at H = 0
  (a symmetric curve), or any table with `bh_type: soft`, is soft iron (its
  H >= 0 half). The remanence Br is B at H = 0 (the table's segment
  across or nearest to H = 0, extended to it), the recoil `mu_r` the slope there (at
  least 1), and the magnet is the linear one with these values: the curve's
  knee is not followed. `magnetization` then needs no `Br`; without it the
  magnet is parallel along x (a warning). `bh_type: soft` reads a formula
  with B != 0 at H = 0 as soft iron. A table with B != 0 at H = 0 and no
  H < 0 is an error, as in the 2D FEM. The run logs Br, the recoil `mu_r`
  and Hcb (where B = 0) and writes them to `fem_report.json`
  (`demagnetisation_curves`).
- `preset`: merges a `material_presets` entry under the material's own keys.
- `magnetization`: `Br` (M0 = Br / (mu0 mu_r)) or `Hc`, and the 2D patterns
  `parallel` (`angle` [deg]), `radial`, `tangential` (`direction`:
  outward | inward, centre `cx`, `cy`), `halbach_continuous`, `radial_array`,
  `parallel_array` (`p` poles, `orientation_offset` [deg], `angle`),
  `polar_anisotropy` (`p`, `R_pc`) and `custom` (`Mx`, `My` of `x`, `y`, `r`,
  `theta`). The pattern is evaluated at each triangle's centroid with the
  rotor at angle 0 and turns with the rotor. Coordinates are about the
  rotation axis: a 2D Cartesian image measures `cx`, `cy` and the custom `x`,
  `y` from the image corner, so shift them when reusing a 2D file.
- `jz`: the current density [A/m^2] along z, a constant or an expression of
  `$step`, `$rotor_angle` and `$A`. Each material with a `jz` expression, or used in
  `flux_linkage`, is a winding group (a constant `jz: 0` is not).
- `lamination`: iron of sheets stacked along z with `stacking_factor` kf in
  (0, 1]. Along z the sheets and the gaps between them are in series,
  H_z = kf h(B_z) + (1 - kf) B_z / mu0 (h the B-H law or mu_r); in-plane in
  parallel, B = kf B(H) + (1 - kf) mu0 H. With `in_plane: false` the in-plane
  law is used as given (it already describes the stack, as a 2D model without
  a stacking factor assumes) and only the axial law changes. Iron only.
- `calc_force: true`: report the force and torque on the material in
  `Forces/forces.csv` (see Forces below).

An air material has `mu_r: 1` and no B-H curve, magnetisation or winding. A material with a B-H curve is iron; a material with magnetisation is a
magnet and needs a linear `mu_r`.

## Flux linkage

```yaml
flux_linkage:
  - { name: Phi_A, material_a: coil_A_pos, material_b: coil_A_neg }
```

The value is the mean of the integral of A_z over z across the section of
`material_a`, minus the same over `material_b` [Wb], per turn: for a z-uniform
machine, the 2D value times the stack length. With `coil_ends: ring` each
material's share of the end rings is included. Only the material form is read
(point and path forms are 2D only). A winding or flux-linkage material with no
section area gives a warning.

## Forces

Every material with `calc_force: true` gets a row per step, whether it
touches other parts or the boundary:

```yaml
materials:
  magnet: { mu_r: 1.05, magnetization: { Br: 1.27, pattern: parallel }, calc_force: true }
  rotor_core: { preset: pure_iron, calc_force: true }
```

The force is the virtual work of moving the material's parts rigidly
(partition of unity): the weight of a body is 1 on its parts and 0 on the
other parts, and varies in between. All solids (iron, magnets, coils) are
bodies, one per material and side of the air-gap band; a material on both
sides gets two rows, `name@rotor` and `name@stator`. Rows are the whole
stack [N, N m], torques about the origin (the rotation axis is z).

- A body surrounded by air gets the force of the field around it.
- Where parts touch, each gets the force across a vanishing air gap between
  them: a magnet on iron gets the attraction that holds it there, and the iron
  the opposite. A tooth made a material of its own gets the force on its
  surfaces in air and the pull of the rest of the core across the cut.
- The boundary under a body is the body's outer surface, with no field
  beyond it: it moves with the body. A stator whose outer circle is the
  boundary gets its whole force.
- The bottom and top planes are boundary when the air layers keep the iron and
  magnets off them (coil sides may run through them, as `extended` coil ends
  do); iron that reaches them (an extruded model) leaves them free.
- A coil's row (any material with `mu_r` 1, no B-H curve and no magnet) is the
  Lorentz force on its current, ring ends excluded; the iron it lies on gets
  the rest of their joint force.
- `_other` is the sum of the materials without `calc_force`, the end rings
  and the boundary: all rows of a step add up to zero.

The sum of the rows of an assembly (for example the rotor core and its
magnets) is the assembly's force; the rotor's torque agrees with the Arkkio
torque of `Torque/torque.csv` to the mesh error. A single part's row converges
more slowly: the force across a contact is evaluated on the contact faces
(the attraction of a magnet on iron is about 1.5 % low with 50 elements
across the magnet, and the error halves with the element size). The row of a
part inside an assembly, such as a magnet buried in a rotor core, is a small
difference of large forces on its faces: give it a few elements across (the
section mesh `parts` sizes), and read the assembly's sum for the torque.

## Rotor steps

```yaml
transient:
  enabled: true
  total_steps: 25
  slides:
    - { kind: band, angle_deg: 1.0, initial_angle_deg: 0 }   # the rotor turn per step, the angle at step 0
```

The turn per step (`angle_deg`, or `angle_rad`) and the rotor angle at
step 0 (`initial_angle_deg`, or `initial_angle_rad`, default 0) must be
whole numbers of band steps (360 / `sectors` degrees). With `sectors: auto`
they must be whole fractions of the turn (360 / n degrees), and the count
is a multiple of every such n. Without `transient`,
one step is solved with the rotor at 0; one step at another angle is
`total_steps: 1` with `initial_angle_deg`. Use `$step` or `$rotor_angle`
(the rotor angle of the step in radians, the initial angle included) in
`jz` to advance the currents with the rotor, for example with 2 pole pairs:
`te: "$te0 + 2*$rotor_angle"`. Pixel-based slide keys of 2D give a warning
and are ignored.

## Solver

```yaml
solver_3d:
  linear:
    preconditioner: hx         # hx (Hiptmair-Xu) | jacobi
    tolerance: 1.0e-8          # relative residual; below 1e-11 warns (CG stalls near 1e-12)
    max_iterations: 3000
  newton:                      # used when a material has a B-H curve
    tolerance: 1.0e-6          # |R| <= tolerance |f|
    max_iterations: 30
    eta_max: 0.1               # largest inner (CG) tolerance
    line_search_sigma: 0.1
    max_step: 4
    step_splits: 3             # a step that does not converge: again in 2, 4, ... substeps
  warm_start: true             # start each step from the last converged solution
  memory_limit_gb: 16          # stop when the memory estimate is above this [GB]; 0: no limit; default: see Running
torque:
  partition_virtual_work: false   # also the rotor torque by partition-of-unity virtual work
```

## Results folder

| Path | Content |
|------|---------|
| `fem_report.json` | `dimension: 3`, `status` (`ok`, `not_converged`, `mesh_only`, `error`), `exit_code`, `warnings`, the section (source, faces, material areas, image fit), the band (`band`: sectors, air gap, error bound), the size estimate (`estimate`: `unknowns`, `nodes`, `prisms`, `memory_gb`, `memory_low_gb`, `memory_limit_gb`, `physical_memory_gb`) and the measured `peak_memory_gb`, the magnets read from demagnetisation curves (`demagnetisation_curves`: `Br_T`, `recoil_mu_r`, `Hcb_A_per_m`), the mesh check, the steps, the solver summary and the force bodies (`forces`) |
| `Torque/torque.csv` | per step: `rotor_angle_deg`, `torque_Nm` (Arkkio, whole stack), `torque_Nm_per_m`, the spread over band layers, `puvw_torque_Nm` (when enabled), `coenergy_J`, `energy_J`, `gap_rms_Br_T`, `converged`, `newton_iterations`, `cg_iterations`, `residual`, `seconds` (every solve of the step), `step_splits` |
| `Forces/forces.csv` | per step and `calc_force` body: `step`, `rotor_angle_deg`, `body`, `force_x_N`, `force_y_N`, `force_z_N`, `torque_x_Nm`, `torque_y_Nm`, `torque_z_Nm` (whole stack, about the origin), then `_other` |
| `FluxLinkage/flux_linkage.csv` | `step` and one column per `flux_linkage` entry [Wb] (the 2D columns) |
| `FluxLinkage/winding_linkage.csv` | per winding group: its current density and psi = integral of A . j over the group per unit current density [Wb m^2] |
| `Fields/step_NNNN.vtu` | prisms with B, H, A, J, M (vectors), `B_magnitude`, `H_magnitude`, `mu_r` and `energy_density` (see Field output) |
| `Mesh/section.vtu` | the section triangles with their region |
| `Mesh/mesh_check.json` | per face: the exact area, the mesh area and their difference; smallest angle; the band |
| `Mesh/section_check.svg` | the section painted by material, face numbers, and a table of areas and mesh errors |
| `Mesh/section_polygons.json` | CAD route: the section, in the polygon format |
| `run-inputs.json`, `.inputs/` | copies of the YAML and the section files with their SHA-256; the run reads `.inputs/config.yaml` |

Steps count from 0, as in 2D.

### Field output

```yaml
export:
  fields: [B, H, A]   # true (all, the default), false (none) or the arrays to write
  field_every: 1      # every n-th step
```

Every array holds one value per prism, at its centroid:

- `B` [T] and `B_magnitude`: always written with the fields.
- `H` [A/m] and `H_magnitude`: H = H(B) - M0 with the prism's law (a B-H
  curve, laminated: in-plane and axial laws apart). In a magnet this
  includes its magnetisation; the 2D `H` map is |B| / mu there.
- `A` [Wb/m]: the vector potential of the solution (gauged, so not unique
  in general; a z-invariant model gives A along z, the A_z of 2D).
- `J` [A/m^2]: the current density of the coil sides and the end rings.
- `M` [A/m]: the magnetisation M0 of the magnets (turned with the rotor).
- `mu_r`: B / (mu0 H) of the law without magnetisation (nonlinear: the
  secant value, the mean over the prism).
- `energy_density` [J/m^3]: e(B), the integral of H dB of the law (1/2
  B^2 / (mu0 mu_r) when linear, magnets included, as the 2D `EnergyDensity`);
  times the prism volumes it adds up to `energy_J` in `torque.csv` (times
  the sectors in a sector model) where B is uniform in each prism.

The 2D `transient.export_fields` is read when `export.fields` is no list:
`Az`, `Mu`, `H`, `Jz` and `EnergyDensity` select `A`, `mu_r`, `H`, `J` and
`energy_density`; `Forces`, `InputImg` and `BoundaryImg` write no field
(`Forces/forces.csv` follows `calc_force`). As in 2D, an empty list writes
every field and another name is ignored (a warning); in `export.fields`
another name is an error.

A step that does not converge is written with `converged` 0 and the run
ends with exit code 2. With B-H curves the next step starts from the last
converged solution, not from that one, and with `warm_start` the step is
first solved again from the last converged solution in 2, then 4, ...
substeps (`step_splits` halvings; the rotor angle rounded to whole band
steps, the currents in between linear); `step_splits` in `torque.csv` is
the halvings it took. A turn by one band step at fixed currents cannot be
split: raise `newton.max_iterations` instead.

## Not in 3D

The knee of a demagnetisation curve (irreversible demagnetisation; 2D does
not follow it either), `dmu_r_extrapolation`, point and path flux linkage,
domain decomposition, 2D boundary conditions, Amperian and Maxwell-stress
force estimators (3D forces are virtual work), eddy currents.
