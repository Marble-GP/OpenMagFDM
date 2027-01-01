# OpenMagFDM 3D configuration reference (MagFEM3D)

MagFEM3D analyses rotating machines in 3D. The machine section (a polygon
section, a label image or the section of a CAD model) is meshed with
triangles, extruded along z into prisms, and joined to a structured air-gap
band that turns the rotor in whole band steps. The magnetic vector potential
is solved with edge elements, with linear or nonlinear (B-H) iron, permanent
magnets and current-driven windings; the torque comes from the Arkkio method
in the band. A whole 3D model (a CAD model meshed by Gmsh with tetrahedra, or
a Gmsh mesh) takes the place of the section with `mesh_3d`. Such a model may
also have no rotor: actuators, solenoids and other devices whose parts stand
still or move along lines ([Models without a rotor](#models-without-a-rotor)).

MagFEM3D is a part of the solver packages for Windows, Linux and macOS. From the
source it is built with `-DOMFDM_BUILD_3D=ON`. Whole CAD models also need
[Gmsh](#gmsh), a separate program.

## Running

```text
MagFEM3D CONFIG.yaml --output FOLDER [--mesh-only]
```

- `CONFIG.yaml` is an analysis YAML with `dimension: 3`.
- `--output` names the result folder. It must be new or empty: MagFEM3D
  never overwrites results.
- `--mesh-only` builds and checks the section mesh (`Mesh/`,
  `fem_report.json`, with the size estimate) without solving; with
  `mesh_3d`, the tetrahedral mesh (Gmsh's run included).

Before the solve the run estimates the unknowns and the memory
(`fem_report.json`: `estimate`). The estimate `memory_gb` is an upper one:
measured peaks were 1 to 1.6 times below it, down to `memory_low_gb` (with
`mesh_3d` 1.1 to 1.7 times; Gmsh's own memory is not in it). The run
stops with `FEM3D_TOO_LARGE` when `memory_gb` is above
`solver_3d.memory_limit_gb`. Without that key it stops only when even
`memory_low_gb` is above the physical memory, and warns when `memory_gb` is
above 80 % of it; `memory_limit_gb: 0` turns the check off. A server can set
limits that hold whatever the YAML says: the environment variables
`OMFDM_MAX_MEMORY_GB` and `OMFDM_MAX_ELEMENTS` (prisms or tetrahedra), or
`solver set-max-memory-gb` / `set-max-elements` in its console. With `--mesh-only`
it warns instead of stopping. The measured peak is `peak_memory_gb`. With
`mesh_3d` the check comes after the mesh is made and before the first step. With
`cad` there is also one before meshing: the run stops when the element sizes ask
for a mesh several times above a limit (with `--mesh-only` only for a server's
limits). `OMFDM_MAX_MEMORY_GB` also limits Gmsh's own memory on Windows and Linux.

Four queries print one JSON object with `ok` (exit code 0 when it is true, else
1; an error is `{"ok": false, "error": ...}`) and write no results:

```text
MagFEM3D --check CONFIG.yaml
MagFEM3D --inspect MODEL
MagFEM3D --preview MODEL --output FILE.vtu
MagFEM3D --capabilities
```

- `--check` reads the configuration and its files as a run does: unknown keys and
  bad values are the `error`; missing files and parts without a material are
  `problems`; `materials` lists each material's kind and, for polygon sections and
  meshes, how many parts use it; `warnings` are those of the YAML. It builds no
  mesh.
- `--inspect` lists the parts of a polygon section (`.json`: extents, radii, areas,
  and `free_annuli_m`, the radii that no part reaches, where the air-gap band can
  lie), the numbered solids of a CAD file (`.step`,
  `.iges`, `.brep`, read by Gmsh: extents, volume, centroid, the radii of their
  corners) or the named volumes and surfaces of a `.msh`. Lengths are metres.
- `--preview` writes the same files as a picture: the parts of a section or the
  surfaces of the solids as triangles, a `.msh` as its tetrahedra. The cell array
  `part` numbers the `parts` of the answer.
- `--capabilities` gives the version, whether image and CAD sections can be read
  and where Gmsh is. `--version` prints the version alone, as text.

The WebUI server runs 3D analyses for MCP clients in this way; see
[MCP integration](MCP_INTEGRATION.md). It gives MagFEM3D a folder it has prepared:
when CONFIG is `FOLDER/.inputs/config.yaml` and `FOLDER` holds nothing but `.inputs`
and `run-inputs.json`, the run takes them as they are and makes no copies.

Exit codes: `0` done, `2` a step did not converge (the results are written),
`1` an error. Once the folder exists, an error is also written to
`fem_report.json` (`status: error`, `error`).

### In the WebUI

1. *Configuration*, menu "New", writes a starter: "Rotating machine from a
   section…" runs as it is, "Whole CAD model, to fill in…" needs your model.
2. *Model & Run* then shows the model files the YAML names (`models/NAME.step`,
   `images/NAME.png`), uploads them, and lists the parts of a file.
3. "Check" is `--check`, "Mesh only" is `--mesh-only`, and
   "Run" the analysis. All of them read the saved configuration; the last two
   are jobs of the queue.
4. "Show in 3D" on *Jobs*, *Model & Run* and *Files*, or the page *3D View*, draws
   a model file, the mesh of a mesh-only run or the fields of a run:
   - Parts can be hidden; air is hidden at first. A plane across x, y or z or
     through the z axis cuts the model, through the elements or along them.
   - Colours show the materials, the element quality or a field of the chosen
     step (magnitude or x, y, z, radial, tangential component; the automatic range
     leaves out half a percent of the elements at either end).
   - *Mesh* lists elements, quality, sizes and volumes by material and the worst
     elements; one click leads to such an element, and the filter shows only the
     elements worse than a limit. `shape` is 1 for a regular tetrahedron or an
     equilateral triangle and falls to 0 for a flat one (of a prism its triangle
     counts, as layers are thin on purpose).
   - Drag turns, Shift and drag moves, the wheel zooms, a click gives the values
     of an element. The address of the page can be bookmarked.

   It needs WebGL 2 and shows up to 8 million elements; larger files open in
   ParaView. CAD files need Gmsh.

### Gmsh

[Gmsh](https://gmsh.info) meshes whole CAD models (`mesh_3d` with `cad`) and draws CAD
files in the 3D View. It is a program of its own under the GNU GPL and is not in the
packages of OpenMagFDM. Everything else in 3D works without it.

| System | Installation |
|---|---|
| Windows | Download the Windows archive from gmsh.info, unpack it, and set the environment variable `OMFDM_GMSH` to the full path of `gmsh.exe` before you start the server. |
| Linux | The package `gmsh` of the distribution, for example `sudo apt install gmsh`, or the archive from gmsh.info. |
| macOS | `brew install gmsh` |

MagFEM3D takes the `gmsh` of the configuration, else `OMFDM_GMSH`, else the one on the
`PATH`, else that of a FreeCAD installation. `MagFEM3D --capabilities` tells which one it
found, and the page Model & Run of the WebUI says when there is none. The programs from
gmsh.info have the Netgen optimiser (`netgen`), which the packages of Debian and Ubuntu lack.

### Size and time

Guide values for the IEEJ-D benchmark motor as a whole CAD model, nonlinear, on a desktop
computer with 24 processor threads: about 4 minutes for a mesh of 2 million tetrahedra,
6 minutes for the first rotor step, and 2 to 2.5 minutes for each further step, which
starts from the one before. As [one pole of four](#sectors-of-whole-models) with the same
element sizes it has 0.5 million tetrahedra: about 1.5 minutes for the mesh, 2 minutes for
the first step and 40 seconds for each further one.

## Compatibility with the 2D YAML

The 3D file uses the 2D format wherever the meaning carries over, so a 2D
analysis can be turned into a 3D one by adding `dimension: 3`, the section and
the 3D-only blocks.

- Shared keys: `variables`, `omp`, `material_presets`, `materials`,
  `flux_linkage` (the material form), `transient` (`total_steps`, the
  first slide and `export_fields`) and `iron_loss`.
- 3D-only keys: `section`, `gap_band`, `section_mesh`, `stack` (or
  `mesh_3d` in their place), `solver_3d`, `torque`, `export`.
- 2D-only keys (`coordinate_system`, `mesh`, `polar_domain`,
  `boundary_conditions`, `polar_boundary_conditions`, `nonlinear_solver`,
  `domain_decomposition`, `solver`) and 2D-only material keys
  (`fem_max_spacing`, `coarsen`, `coarsen_ratio`) give a warning and are
  ignored (the periodic seams of a 2D sector model are `section.sector` or
  `mesh_3d.sector` in 3D). Any other unknown key is an error.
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
# mesh_3d: {}                # a whole 3D model instead of the four blocks above
material_presets: {}
materials: {}
flux_linkage: []
transient: {}
iron_loss: {}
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

The CAD route is in the release packages, and in a build of the root CMake with
`OMFDM_BUILD_3D=ON` and Open CASCADE. Elsewhere, write the section with `MagVoxelizer model.step --section-z Z --part-data part_data.json` and
give the result as `section.polygons`.

### Sector models

(Of a whole 3D model: [Sectors of whole models](#sectors-of-whole-models).)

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

## Whole 3D models (mesh_3d)

Instead of a section extruded along z, `mesh_3d` takes the whole machine in
3D: a CAD model that Gmsh meshes with tetrahedra, or a
[finished Gmsh mesh](#finished-gmsh-meshes-msh).
End windings, skewed rotors and other shapes that change along z are modelled
as drawn, and the air gap may have any shape round the axis: radial, axial,
conical, or several of them joined. The rotor turns about the z axis by whole
steps of a [sliding surface](#sliding-surface) in the air gap, whose
triangulation is structured. `mesh_3d` replaces `section`, `gap_band`,
`section_mesh` and `stack`; the other blocks are the same.

```yaml
mesh_3d:
  cad: motor.step          # STEP (or IGES, BREP), or a .geo script; or msh: (below)
  gmsh: C:/gmsh/gmsh.exe   # optional; else OMFDM_GMSH, the PATH, then a FreeCAD installation's gmsh
  parts:                   # name -> the CAD file's solids, numbered from 1 in file order
    stator_core: 1
    rotor_core: 2
    magnet: 3-6
    coil_A_pos: [18, 19, 20, 21, 42, 43, 44, 45]
    coil_B_pos: { solids: "26-29, 50-53", max_size: 0.002 }   # with a largest element size [m]
  rotor: [rotor_core, magnet]    # the parts that turn
  sliding_surface:
    radius: 0.04025        # [m], in a radial air gap; or z: (axial gap), or profile: (any other), see below
    sectors: 720           # steps per turn, a multiple of 4 (in a sector model see there)
    ring_size: 0           # spacing of its rings along the gap [m]; 0: twice sizes.gap
  sizes:
    gap: 0                 # element size at the sliding surface [m]; 0: its angular step
    max: 0                 # largest element [m]; 0: 16 times gap
    growth: 1.25           # size growth with the distance from the sliding surface
    curvature_points: 12   # elements per full circle on curved faces; 0: off
    netgen: true           # Gmsh's Netgen optimiser after meshing (left out with a warning when gmsh was built without it, as in
                           # the packages of Debian and Ubuntu)
  sector: { count: 4, anti_periodic: true, start_deg: 0 }   # optional: one sector of the machine, see below
  natural: [z0]            # optional: ends of the air that are symmetry planes with the flux normal to them (z0, z1)
  air:                     # the air cylinder about z round the model
    radius: 0              # [m]; 0: the solids' extent plus padding
    z0: -0.01              # bottom and top [m], both or neither; default: the solids' ends plus padding
    z1: 0.07
    padding: 0             # [m]; 0: half the solids' largest radius
  coils:
    stranded: true         # false: solid conductors (the conduction current)
    axis: [0, 0, 1]        # the positive sense of the coils' current; default: automatic
  torque_radii: [0.040, 0.0405]   # with radius: the torque weight's ramp [m]; default: the rotor's and the stator's radii at the gap
```

Gmsh is not part of MagFEM3D: the run writes a `.geo` script and runs the
`gmsh` executable on it as a separate program (`Mesh/machine.geo`,
`Mesh/gmsh.log`, the mesh `Mesh/machine.msh`). A STEP model is read in its
own unit and converted to metres. A `.geo` file instead of a CAD file holds
Gmsh commands of the OpenCASCADE factory, in metres, that make the solids.
Every solid must be in exactly one part. The air round the solids is meshed
too. Without `rotor` and `sliding_surface` the model has no rotor
([Models without a rotor](#models-without-a-rotor)).

### Sliding surface

The sliding surface divides the model in two: everything on the rotor's side
turns, the rest stands. It is a line in the (r, z) half plane turned about the
z axis, given by one of three keys, and it must lie in air, without cutting a
solid:

- `radius`: a cylinder, for a radial gap. An outer rotor is detected.
- `z`: a plane, for an axial gap between discs. It runs from the axis to the
  air's side, so a shaft through it needs a `profile`.
- `profile: [[r, z], [r, z], ...]`: a line through two or more points [m], for
  any other gap. Its first and last pieces run on in their direction to the axis
  or to the boundary of the air.

```yaml
# a conical gap: the line through the middle of the gap
sliding_surface: { profile: [[0.021, -0.001], [0.019, 0.001]], sectors: 360 }
# a disc rotor between two stators, on a shaft of 4 mm radius: up beside the shaft, round the disc and up again
sliding_surface: { profile: [[0.005, -0.004], [0.005, -0.00135], [0.018, -0.00135],
                             [0.018, 0.00135], [0.005, 0.00135], [0.005, 0.004]], sectors: 360 }
# an outer rotor with an end disc above the stator: up through the radial gap, then inwards to the axis
sliding_surface: { profile: [[0.0402, 0], [0.0402, 0.065], [0, 0.065]], sectors: 720 }
```

Put it in the middle of the gap. `sectors` is a multiple of 4; its step of
360 / `sectors` degrees should be no wider than the air gap at the largest radius of the gap, and `ring_size`
about one to four such steps.

For the magnets of such machines see `axial_array` and `elevation` under
[Magnets](#magnets), for the sheets `normal` under
[Laminated iron](#laminated-iron).

### Sectors of whole models

```yaml
mesh_3d:
  cad: motor.step              # the whole machine, or the sector alone
  parts: { ... }               # as for the whole machine
  sector: { count: 4, anti_periodic: true, start_deg: 7.5 }
```

A machine that repeats `count` times round the z axis can be solved on one
sector, with and without a rotor: the space between the half planes at `start_deg`
(default 0) and `start_deg + 360 / count`. With `anti_periodic: true` the field is
reversed from one sector to the next: a pole pitch, `count` the number of poles (an
even number). Without it the field repeats: `count` the number of pole pairs, or
another divisor of the machine's symmetry.

- Give the CAD file of the whole machine, with all its solids in `parts`. The run cuts
  the sector out of it with Gmsh, and gives its two sides the same mesh. From the
  other solids it reads what each part is in the other sectors: the opposite magnet,
  the winding's return side.
- The sides may cut anything: iron, magnets, air, coil sides and end windings. A current that
  leaves through one side comes back in through the other, reversed when anti-periodic. So a
  distributed winding whose end turns overlap all round the machine can be solved as one pole.
  A `start_deg` that leaves thin slices of a part at the sides costs elements.
- Coils are joined through the sides by their materials. In an anti-periodic machine the coils one
  sector on carry the opposite current: give them a material of their own, such as
  `coil_A_pos` and `coil_A_neg` with `jz` of the other sign. Coils of one material must not touch
  each other, as in a whole model.
- A ring coil about the axis closes through the sides too. It carries the same current all
  round, so it needs a periodic sector.
- `sliding_surface.sectors` is still counted over the full turn. It must be a multiple of
  `count`, and with 2 or 3 sectors of `2 * count`. The rotor may turn as far as you like.
- Without a rotor, parts can move along z only. The air is a cylinder about z, and
  `coils.axis` can only be along z.
- `sizes.refine` boxes count where they lie in the sector. They are not repeated.

The results are the whole machine's: torque, energies, linkages, iron loss, and in `jz` the area
`$A`. A force body is a part with its copies in all sectors, named by their materials
(for example `magnet_north+magnet_south`): its force along z and its torque about z are the whole
machine's, its forces across the axis zero. Where such parts lie side by side, as the coils of a
slot, the whole model has them as two bodies and divides the air around them otherwise, so the rows of
the iron and the magnets beside them can differ a little (0.4 % in a small test machine). `Mesh/` and `Fields/` show the sector. Once the
rotor has turned out of it, the field files show the copy of the rotor that has
turned in.

The run checks the statement, `--mesh-only` too: a warning tells when the solids do not
repeat, when a part's copy has another law (or `iron_loss`) or its magnetisation is not turned with it
(and reversed when anti-periodic), or when the currents of a step do not fit. The
results are then not the machine's. When the two sides do not have the same outlines, the
run stops.

A CAD file with the sector alone, drawn to its sides, and a [Gmsh mesh](#finished-gmsh-meshes-msh)
of one work too. The copies are then taken to be alike (with reversed magnets and
currents when anti-periodic) and nothing can be checked. End windings through the sides of an
anti-periodic sector need the file of the whole machine, which tells how the coils go on. `parts` has
the sector's coil sides only, and `$A` is their area times `count`. In `flux_linkage` name a coil side that is in
the sector as `material_a`. If the winding's return side is in the next pole, it is not there to be `material_b`:
double the value. A mesh needs the same triangles on both sides (in Gmsh
`Periodic Surface`).

A sector gives the same result as the whole machine on copies of its mesh, to the solver's tolerance
(torque, linkages, forces, iron loss, fields). On meshes of their own the meshes' errors
differ too: two quarters of the IEEJ-D motor (nonlinear iron), cut at different angles, gave
the whole motor's torque within 0.1 % at one rotor position, and 0.5 % above and 0.7 % below it at
another.

### Finished Gmsh meshes (msh)

A mesh that you have made in Gmsh yourself is given as `msh: machine.msh`
instead of `cad`. MagFEM3D reads the Gmsh mesh formats 4.1 (text or binary) and
2.2 (text only), with lengths in metres. The names of the physical volumes are
the part names.

The mesh needs a physical surface `sliding` (or the name in
`sliding_surface: { name: ... }`) whose triangles form the structured sliding
surface: rings about the z axis with the same number of equally spaced nodes,
and a triangulation that repeats with every step. The rotor side is
everything connected to the `rotor` volumes through faces off that surface.
With a [sector](#sectors-of-whole-models) the rings run from side to side. With `msh`, the Gmsh keys (`gmsh`, `parts`, `sizes`, `air`, and the sliding
surface's shape, sectors and ring size) are errors; `natural: [names]`
lists physical surfaces that are symmetry planes (flux normal to them), where
`cad` takes the names of the air's sides. Where
the surface meets the axis, its ring is the one node there.

### Models without a rotor

Leave out `rotor` and `sliding_surface`, and the parts stand still or move
along lines. The currents may change with `$step` in both cases.

```yaml
# a quarter of an actuator: a plunger drawn into a coil, 20 steps of 0.5 mm
mesh_3d:
  cad: actuator.step
  parts:
    yoke: { solids: 1, max_size: 0.002 }
    plunger: { solids: 2, max_size: 0.001 }
    coil: 3
  air: { x0: 0, y0: 0, padding: 0.05 }   # a box; the sides x0 and y0 are symmetry planes
  sizes:
    max: 0.01
    refine:                              # smaller elements in boxes [x0, y0, z0, x1, y1, z1] [m]
      - { box: [0, 0, "0.02 - 0.0005*$step", 0.006, 0.006, "0.021 - 0.0005*$step"], size: 0.0003 }
materials:
  yoke: { preset: pure_iron }
  plunger: { preset: pure_iron, calc_force: true }
  coil: { jz: "800/$A" }                 # 800 ampere turns
transient:
  enabled: true
  total_steps: 20
  slides:
    - { name: plunger, kind: linear, parts: [plunger], displacement: [0, 0, "-0.0005*$step"] }
```

- `slides`, `kind: linear`: `parts` are moved by `displacement`, `[x, y, z]`
  in metres from their places in the file, each a number or an expression of
  `$step` and the `variables`. Several slides move independently; a part is in
  one of them at most. The magnetisation moves with its part. The model is
  meshed again wherever the parts have moved, so any path will do and parts may
  touch at some step, but they must not overlap. `cad` only.
- `air` is a box with the sides `x0`, `x1`, `y0`, `y1`, `z0`, `z1` [m]. A side
  that is not given lies `padding` (default: the solids' largest extent) outside
  the solids, over all steps. With `radius` it is a cylinder about z as in models
  with a rotor.
- Symmetry planes: give a part of the model and put the sides of the air on
  the planes. On a side the flux is parallel to it (the default), as on a plane
  that the current crosses at a right angle; the sides listed in `natural` have the flux
  normal to them, as between the two poles of a pair or across the middle of a coil.
  The solids end at the planes. The results are those of the part that is
  modelled: multiply the energies, and the forces along the planes, by the
  number of parts.
- `sizes`: without a sliding surface there is no `gap`. A part without
  `max_size` gets a twentieth of the solids' largest extent, and `max` is five
  times that unless given. In the air the size grows with the distance from the
  parts by `growth - 1` per unit length. A force needs three or more elements across an
  air gap: use `refine`, whose boxes may move with `$step`.
- `msh` works as with a rotor, without a surface `sliding`; its parts cannot
  move.

The results are those of a model with a rotor, with `Steps/steps.csv` in place of
the torque (see [Results folder](#results-folder)). The force on the moving part
is its row in `Forces/forces.csv` (`calc_force`). `--mesh-only` meshes the first
step and checks for every other one that the parts lie in the air and do not
overlap. A run takes Gmsh's time for every position: the time per step is that
of the mesh and of a cold start.

Checked against the closed form for two block magnets of 10 x 10 x 5 mm, 3 and
5 mm apart and 4 mm aside: the force is within 2 % with elements of 0.7 mm in
the gap, and its error falls with the square of the element size. Two TEAM
benchmark problems with saturated steel are in
[benchmarks/team](https://github.com/Marble-GP/OpenMagFDM/tree/main/benchmarks/team),
with their configurations: the flux density of problem 13 is within 2 % (root mean
square over 25 sections) of the measurements, the force of problem 20 within 2 %
of its reference.

### Names, coils and torque

#### Names and materials

- Each part (or physical volume) takes the material of its name. The air
  that Gmsh adds is `air`: the `air` material when there is one, else
  vacuum. A name listed in `rotor` needs no material (vacuum that turns).
  Tetrahedra in no named physical volume are vacuum, with a warning.
- The materials are those of the section models: `mu_r`, `bh`,
  `magnetization` (evaluated at each tetrahedron's centroid, also with a part
  along z), `lamination` (sheets in any direction), `jz`. `calc_force` reports the force on
  the part, as for the section models (see [Forces](#forces)).
- The exterior surface is flux-parallel (tangential A = 0), apart from
  `natural` surfaces.

#### Coils and conductors

Every material with `jz` (or one named in `flux_linkage`) is a
winding. Each connected piece of it is a conductor; the current follows the
conductor's own shape from a conduction problem inside it, so bends, end
windings and skewed sides need no drawn path (`coil_ends` belongs to the
`stack` of the section models). A conductor can be:

- `terminals`: it reaches the flux-parallel boundary in exactly two patches,
  such as a bar through the whole model: the current enters through one and
  leaves through the other.
- `open`: a bar inside the model with two flat end faces across its axis (a
  coil side without its end windings), or a hairpin whose two legs end in
  one plane. Where the current leaves the conductor the source projection
  closes it, as with `coil_ends: confined` of the section models.
- `loop`: a coil with its end windings (one hole): the current circulates.

A conductor of the stator and the rotor at once is an error (it would cross
the sliding surface). Each conductor carries a net current of `jz` times its
section, and `$A` in `jz` is the material's section (summed over its
conductors). A stranded coil has a uniform |J| across each of its sections,
the net current over the local section. The section of a conductor whose
cross-section changes along it is the effective one, the length over the
integral of ds / S: end windings thinner than the slot make it smaller than
the slot's, so at the same `jz` the coil carries less current. For a current
density J in a slot of area S (one conductor in the material), write
`jz: "J*S/$A"`.
The positive sense is automatic: along +z for a coil side or a bar, the
outward radius for a tooth coil's moment, +z for a coil about the axis and for
the tooth coils of an axial gap.
In a [model without a rotor](#models-without-a-rotor) whose parts move, every
coil keeps the sense it has at the first step.
`coils.axis` sets it for bars and loops (a hairpin's sense stays automatic).
Give it for the tooth coils of a conical gap, whose moments lie between the
radius and the axis (`axis: [0, 0, 1]`).
`fem_report.json` lists each conductor (`coils`: kind, tetrahedra, section,
mean length, rotor side).

#### Steps and torque

The turn per step and the initial angle must be whole
steps of the sliding surface (360 / `sectors` degrees). The torque on the
rotor side is the virtual work of a turn whose weight falls linearly across
the air gap, with the distance from the sliding surface: from 1 at the
rotor's part nearest to it to 0 at the stator's (in a radial
gap Arkkio's formula). With a cylinder, `torque_radii` sets the
ramp; it must leave the weight 1 on every rotor part and 0 on every stator
part. Each step starts from the
last converged one: the rotor side's edge values turn with it, and its edges
to the sliding surface start from paths along the surface.

#### Warnings about coarse or badly shaped meshes

A mesh too coarse for the torque warns (`fem_report.json`: `warnings`), the
first two already with `--mesh-only`:

- the sliding surface's step (360 / `sectors` degrees) is wider than the air
  gap: the test machine's torque was 0.4 % off at 0.36 gap widths, 3 % at
  0.7 and 12 % at 1.8. The warning names the sectors needed.
- more than 1 % of the tetrahedra are badly shaped (quality below 0.1),
  mostly when the sliding surface's rings lie much farther apart than its
  steps: torque errors of 5 to 20 % were seen. Lower `ring_size`.
- the torques taken from the gap on the rotor's and on the stator's side of
  the sliding surface alone (`gap_rotor_side_Nm`, `gap_stator_side_Nm`) differ by more than 5 % of the largest
  torque. They are equal in an exact field; on good meshes they differed by
  0.1 to 3 %.

No warning is no proof: check a result that matters on a finer mesh.

#### Measured accuracy

Measured on a small two-pole test machine: the same model in tetrahedra (its
prisms split, through `msh`) gives the torque within 1 % of the peak and the
flux linkage within 0.03 % of the section model. Meshed by Gmsh from the
solids, the cogging torque is 3 % off at 180 sectors and 0.4 % at 360. A
rotor skewed in two steps (magnet halves at +-10 degrees) differs from the
two-slice average of the unskewed model by 6 to 7 % of the unskewed peak in
a 10 mm stack and by 1 to 2 % in a 40 mm one: the coupling across the step
is real and about the same in both. Coil loops with end windings give the
torque of the section model's `coil_ends: ring` within 0.1 %; their flux
linkage is that of `extended` within 0.5 % (the end windings' shape differs
from the rings'). On the IEEJ-D model from its STEP file (2 million
tetrahedra, nonlinear iron, open coil sides) the torque is 2 % below the
section model with `confined` coil ends; a step that starts from the
previous one takes 11 or 12 Newton iterations instead of 37, about 140 s
instead of 360 s. On small machines with an axial gap, a conical gap and a
rotor between two stators, meshed by Gmsh at 180 sectors, the torque agrees
with the derivative of the co-energy within 0.2 %. On CG's tolerance with
tetrahedra, see Solver.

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
  with H >= 0 for soft iron. A table through both quadrants with B = 0 at
  H = 0 (a symmetric curve), or any table with `bh_type: soft`, is soft iron
  (its H >= 0 half), and `bh_type: soft` reads a formula with B != 0 at H = 0
  as soft iron. A table with B != 0 at H = 0 and no H < 0 is an error, as in
  the 2D FEM. The demagnetisation curve of a magnet goes here too (see
  Magnets below).
- `preset`: merges a `material_presets` entry under the material's own keys.
- `magnetization`: the strength and direction of a magnet, see Magnets below.
- `jz`: the current density [A/m^2] along z, a constant or an expression of
  `$step`, `$rotor_angle` and `$A`. Each material with a `jz` expression, or used in
  `flux_linkage`, is a winding group (a constant `jz: 0` is not).
- `lamination`: iron built of sheets, see Laminated iron below.
- `calc_force: true`: report the force and torque on the material in
  `Forces/forces.csv` (see Forces below).
- `iron_loss`: the coefficients `c1`, `c2`, `k` of the material's loss (see Iron
  loss below).

An air material has `mu_r: 1` and no B-H curve, magnetisation or winding. A material with a B-H curve is iron; a material with magnetisation is a
magnet and needs a linear `mu_r`.

### Magnets

`magnetization` takes the strength, `Br` (M0 = Br / (mu0 mu_r)) or `Hc`, and a
`pattern`:

- As in 2D: `parallel` (`angle` [deg]), `radial`, `tangential` (`direction`:
  outward | inward, centre `cx`, `cy`), `halbach_continuous` (`p` poles,
  `field_side`: inside | outside, the side of the ring with the field; an
  inner rotor needs outside), `radial_array`,
  `parallel_array` (`p` poles, `orientation_offset` [deg], `angle`),
  `polar_anisotropy` (`p`, `R_pc`) and `custom` (`Mx`, `My` of `x`, `y`, `r`,
  `theta`).
- With `mesh_3d` magnets may also point along z: `axial` (`direction`:
  +z | -z), `axial_array` (`p` poles in turn, the first towards `direction`
  from `orientation_offset` on, for the magnets of an axial gap), `elevation`
  [deg], which lifts `parallel`, `radial`, `radial_array` and
  `parallel_array` out of the section towards +z (a reversed pole points the
  opposite way; `radial_array` with `elevation: 45` for a cone), and `Mz` in
  `custom`, where `z` is a variable too.

The pattern is evaluated at each triangle's (tetrahedron's) centroid with the
rotor at angle 0 and turns with the rotor.

Positions in a pattern differ from 2D. In 3D the centre `cx`, `cy` (default 0)
and the variables `x`, `y`, `r` and `theta` of `custom` are measured from the
rotation axis, also when the section is an image. A Cartesian 2D model measures
them from the bottom left pixel of its image. To reuse such a 2D file whose
axis is at (xa, ya), subtract xa from `cx` and ya from `cy`, and rewrite the
formulas of `custom` for positions about the axis: `(x + xa)` for `x`, `(y + ya)`
for `y`, `sqrt((x + xa)^2 + (y + ya)^2)` for `r` and `atan2(y + ya, x + xa)`
for `theta`.

Instead of `Br` and `mu_r` a magnet may give its demagnetisation curve as
`B-H`, read as in 2D: a table with H < 0, or a formula with B != 0 at H = 0
(`bh_type: auto`, the default) or with `bh_type: magnet`. The remanence Br is B
at H = 0 (the table's segment across or nearest to H = 0, extended to it), the
recoil `mu_r` the slope there (at least 1), and the magnet is the linear one
with these values: the curve's knee is not followed. `magnetization` then needs
no `Br`; without `magnetization` the magnet is parallel along x (a warning). The
run logs Br, the recoil `mu_r` and Hcb (where B = 0) and writes them to
`fem_report.json` (`demagnetisation_curves`).

### Laminated iron

`lamination` describes iron of sheets stacked along z with `stacking_factor` kf
in (0, 1]. Along z the sheets and the gaps between them are in series,
H_z = kf h(B_z) + (1 - kf) B_z / mu0 (h the B-H law or mu_r); in-plane in
parallel, B = kf B(H) + (1 - kf) mu0 H. With `in_plane: false` the in-plane
law is used as given (it already describes the stack, as a 2D model without
a stacking factor assumes) and only the axial law changes. Iron only. With
`mesh_3d`, `normal` gives the direction across the sheets: `z` (the
default), `radial` for a core wound of tape round the axis, as in many axial
machines, or `[nx, ny, nz]` with the rotor at angle 0.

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
bodies, one per material and side of the air gap; a material on both
sides gets two rows, `name@rotor` and `name@stator`. Rows are the whole
model's [N, N m], torques about the origin (the rotation axis is z).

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
- A coil's row (a material with a current, `mu_r` within 0.001 of 1, no B-H
  curve and no magnet) is the Lorentz force on its current, ring ends excluded;
  the iron it lies on gets the rest of their joint force.
- `_other` is the sum of the materials without `calc_force`, the end rings
  and the boundary: all rows of a step add up to zero. The page *3D View* of the
  WebUI, which shows the rows of a step and each value over the steps under
  "Forces on the parts", calls it "Everything else".
- In half a machine, cut by a symmetry plane across the axis (`mesh_3d`), the
  rows are the forces on the half. Twice `force_x_N`, `force_y_N` and
  `torque_z_Nm` is the whole part's; the other three hold the pull across the
  cut, and by symmetry the whole part has none of them. The same holds for the
  planes x = 0 and y = 0 of [models without a rotor](#models-without-a-rotor):
  the force along the plane counts, twice for each plane.

The sum of the rows of an assembly (for example the rotor core and its
magnets) is the assembly's force; the rotor's torque agrees with the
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
whole numbers of band steps (360 / `sectors` degrees; with `mesh_3d`, steps
of the sliding surface). With `sectors: auto`
they must be whole fractions of the turn (360 / n degrees), and the count
is a multiple of every such n. Without `transient`,
one step is solved with the rotor at 0; one step at another angle is
`total_steps: 1` with `initial_angle_deg`. Use `$step` or `$rotor_angle`
(the rotor angle of the step in radians, the initial angle included) in
`jz` to advance the currents with the rotor, for example with 2 pole pairs:
`te: "$te0 + 2*$rotor_angle"`. Pixel-based slide keys of 2D give a warning
and are ignored.

## Iron loss

```yaml
transient: { enabled: true, total_steps: 60, slides: [ { kind: band, angle_deg: 1.5 } ] }
iron_loss:
  period: 1/200          # T [s], the time of the 60 steps
  steps: 60              # steps in T: the last ones of the run; default: all of them
  max_harmonic: 20       # default: every harmonic the steps resolve (steps / 2)
materials:
  core: { rgb: [128, 128, 128], preset: steel, lamination: { stacking_factor: 0.96 },
          iron_loss: { c1: 180, c2: 1.2, k: 1.8 } }   # W/m3; or unit: W/kg with density
```

The loss density is the sum of `c1 f B^k + c2 (f B)^2` over the harmonics of the
flux density in every element, as in 2D. What the terms and coefficients mean, how
long the period of a stator and of a rotor is, and how many steps it takes is in the
[2D reference](CONFIGURATION.md#iron-loss). In 3D:

- The flux density is taken in the frame of the part: it turns with the rotor and
  moves with the parts of [models without a rotor](#models-without-a-rotor). Those are
  meshed anew at every position; the flux density is averaged at the nodes of a
  material there, and a finer mesh in the moving iron makes its loss smoother.
- In laminated iron the loss is that of the sheets: with the stacking factor `kf` the
  flux density along them is higher by `1 / kf`, and they fill `kf` of the volume. Give
  the coefficients of the sheet. Flux across the sheets counts with the same
  coefficients, although its eddy currents are wider in reality: there the loss is
  too low.
- Losses are watts of the whole machine: a sector model counts all its
  sectors. Of a half or a quarter between planes of symmetry (`mesh_3d`, `natural`
  and `air`) they are those of the model: multiply them.
- The flux density of the period takes 12 bytes per step and element of lossy
  material; the memory estimate has it.
- The loss is calculated from the finished fields and does not act back on them.

The results are in `IronLoss/` (see Results folder), in `fem_report.json`
(`iron_loss`) and in the page 3D View: the panel "Iron loss", and under "Colour" the
field "iron loss density". In closed-form tests (rings that turn against each other,
a coil with a third harmonic, a block that swings beside a magnet) the loss was within
0.1 % for section models and 2 % for tetrahedra.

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

With `mesh_3d`: the Newton iterations default to 60 unless given (a cold
start of a whole machine takes more than a section model's), and
`partition_virtual_work` is not used. Long thin
tetrahedra in the air gap raise CG's rounding floor: on the test machine the
true residual stops near 5e-10, and a step that starts from the last one
begins some 50 times above the source. A linear tolerance below 1e-9 warns
and may not converge; the default 1e-8 is safe.

## Results folder

| Path | Content |
|------|---------|
| `fem_report.json` | `dimension: 3`, `status` (`ok`, `not_converged`, `mesh_only`, `error`), `exit_code`, `warnings`, the section (source, faces, material areas, image fit), the band (`band`: sectors, air gap, error bound), the size estimate (`estimate`: `unknowns`, `nodes`, `prisms`, `memory_gb`, `memory_low_gb`, `memory_limit_gb`, `element_limit`, `physical_memory_gb`) and the measured `peak_memory_gb`, the magnets read from demagnetisation curves (`demagnetisation_curves`: `Br_T`, `recoil_mu_r`, `Hcb_A_per_m`), the mesh check, the steps, the solver summary, the force bodies (`forces`) and the materials' names (`materials`: the field files number them in this order from 0) |
| `Torque/torque.csv` | per step: `rotor_angle_deg`, `torque_Nm` (Arkkio, whole stack), `torque_Nm_per_m`, the spread over band layers, `puvw_torque_Nm` (when enabled), `coenergy_J`, `energy_J`, `gap_rms_Br_T`, `converged`, `newton_iterations`, `cg_iterations`, `residual`, `seconds` (every solve of the step), `step_splits` |
| `Forces/forces.csv` | per step and `calc_force` body: `step`, `rotor_angle_deg`, `body`, `force_x_N`, `force_y_N`, `force_z_N`, `torque_x_Nm`, `torque_y_Nm`, `torque_z_Nm` (whole stack, about the origin), then `_other` |
| `FluxLinkage/flux_linkage.csv` | `step` and one column per `flux_linkage` entry [Wb] (the 2D columns) |
| `FluxLinkage/winding_linkage.csv` | per winding group: its current density and psi = integral of A . j over the group per unit current density [Wb m^2] |
| `IronLoss/iron_loss.csv` | with `iron_loss`, per material and `_TOTAL`: `volume_m3`, `hysteresis_W`, `eddy_W`, `total_W`, `mean_W_per_m3`, `max_W_per_m3` |
| `IronLoss/harmonics.csv` | per material and harmonic: `frequency_Hz`, `amplitude_T` (root of the mean square over the material), `hysteresis_W`, `eddy_W` |
| `IronLoss/iron_loss.json`, `IronLoss/density.vtu` | the same sums with the period, the steps used and the warnings; the mesh of the first step with `loss_density`, `hysteresis_density` and `eddy_density` [W/m3] |
| `Fields/step_NNNN.vtu` | prisms with B, H, A, J, M (vectors), `B_magnitude`, `H_magnitude`, `mu_r`, `energy_density` and `material` (its number in the report's `materials`, -1 for faces of no material; see Field output) |
| `Mesh/section.vtu` | the section triangles with their region |
| `Mesh/mesh.vtu` | the whole prism mesh with its `material`, of runs without field files (`--mesh-only`, `export.fields: false`) |
| `Mesh/mesh_check.json` | per face: the exact area, the mesh area and their difference; smallest angle; the band |
| `Mesh/section_check.svg` | the section painted by material, face numbers, and a table of areas and mesh errors |
| `Mesh/section_polygons.json` | CAD route: the section, in the polygon format |
| `run-inputs.json`, `.inputs/` | copies of the YAML and the section files with their SHA-256; the run reads `.inputs/config.yaml` |

Steps count from 0, as in 2D.

With `mesh_3d` the folder differs as follows:

- `Torque/torque.csv`: `step`, `rotor_angle_deg`, `torque_Nm` (virtual
  work), `coenergy_J`, `energy_J`, `converged`, `newton_iterations`,
  `cg_iterations`, `residual`, `preconditioner_builds`, `seconds`,
  `gap_rotor_side_Nm`, `gap_stator_side_Nm` (the torque from the part of the ramp
  on either side of the sliding surface), `step_splits`.
- `Steps/steps.csv` replaces it in a model without a rotor: `step`,
  `coenergy_J`, `energy_J`, `converged`, `newton_iterations`, `cg_iterations`,
  `residual`, `preconditioner_builds`, `seconds` (Gmsh's time included),
  `step_splits`, then per slide its displacement `NAME_x_m`, `NAME_y_m`,
  `NAME_z_m`.
- `Mesh/`: `mesh_check.json` (nodes, tetrahedra, edges, the shape quality
  12 (3V)^(2/3) / the sum of squared edge lengths: smallest, median and the
  count below 0.1; the sliding surface; the air gap where the element size
  per gap width is largest: that ratio, the width, how far the rotor and the
  stator are from the sliding surface, the radius; per material its tetrahedra
  and volume) and `mesh.vtu` (each tetrahedron's material and side); with `cad`
  also Gmsh's `machine.msh`, `machine.geo` and `gmsh.log`. With moving parts it is
  the mesh of the first step; every field file holds the mesh of its own step.
  Of a sector cut from a CAD file also its solids, `sector.brep`.
- `Fields/step_NNNN.vtu`: tetrahedra in the step's position, the same arrays.
- `fem_report.json`: `mesh` (as `mesh_check.json`; of a sector also `sector`), `coils` (in a
  sector each conductor's `sectors`: its materials from sector to sector, and `through_sides` when
  it goes on through the sides; it is listed once, under its first material), `torque` (the
  weight's ramp as distances from the sliding surface, positive on the rotor's
  side; with a cylinder also its radii and `outer_rotor`; `largest_gap_spread_Nm`,
  `relative_gap_spread`), `steps` (`sliding_steps_per_step`,
  `initial_angle_deg`, `step_angle_deg`), `solver` and `estimate` (with
  `tetrahedra` for `prisms`); no section or band. Without a rotor no `torque`,
  but `motion`: `kind` (`none` or `linear`), the `slides` with their first and
  last displacements, `meshes`, `mesh_seconds`, `most_tetrahedra`, and of a
  mesh-only run `positions_checked`.
- `.inputs/`: the YAML and a copy of the CAD file (`model.*`) or the mesh
  (`mesh.*`).

### Field output

```yaml
export:
  fields: [B, H, A]   # true (all, the default), false (none) or the arrays to write
  field_every: 1      # every n-th step
```

Every array holds one value per prism (with `mesh_3d`, per tetrahedron), at
its centroid:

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
substeps (`step_splits` halvings; the rotor angle rounded to whole steps of
the band or the sliding surface, the currents in between linear);
`step_splits` in `torque.csv` is the halvings it took. A turn by one such
step at fixed currents cannot be split, nor can the first step of the run:
raise `newton.max_iterations` instead.

## Not in 3D

The knee of a demagnetisation curve (irreversible demagnetisation; 2D does
not follow it either), `dmu_r_extrapolation`, point and path flux linkage,
domain decomposition, 2D boundary conditions, Amperian and Maxwell-stress
force estimators (3D forces are virtual work), eddy currents in the field (the
[iron loss](#iron-loss) estimates those of the sheets afterwards).
