# OpenMagFDM v2.0.0

OpenMagFDM v2.0.0 adds a 3D solver for rotating machines, gives every material a
force in 2D, whatever it touches, and rebuilds the WebUI around running
analyses, 3D models and an optional assistant.

## Highlights

- **3D solver for rotating machines:** `MagFEM3D` is in the solver packages for
  Windows, Linux and macOS. It solves the magnetostatic field with edge elements
  and turns the rotor step by step, with nonlinear iron, permanent magnets,
  laminated cores and windings. The machine is given
  - as a section that is extruded along the axis: polygons, a label image, or the
    section of a STEP or STL model, as a full turn or a sector; or
  - as a whole CAD model or Gmsh mesh in tetrahedra, with end windings, skewed
    rotors and other shapes as drawn, and with a radial, axial, conical or combined
    air gap. CAD models need
    [Gmsh](https://github.com/Marble-GP/OpenMagFDM/blob/v2.0.0/docs/CONFIGURATION_3D.md#gmsh),
    a separate program that you install yourself.

  Magnets can follow their demagnetisation curve. Results are torque, energy, flux
  linkage, forces and field files that ParaView reads as well. See the
  [3D configuration](https://github.com/Marble-GP/OpenMagFDM/blob/v2.0.0/docs/CONFIGURATION_3D.md).
- **3D in the WebUI and through MCP:** start from a ready machine or a skeleton for
  a CAD model, check it, mesh it and run it. The page 3D View draws models, meshes
  and fields: hide parts, cut, colour by material, field or element quality, and
  step through a run.
- **Forces on every body in 2D:** each `calc_force` material gets the virtual work
  of its rigid motion, in the FDM and the FEM, whether it touches other bodies, the
  boundary or a periodic seam. v1.8.0 skipped such bodies, among them sector
  rotors.
- **WebUI:** each page has its own address, so reload, bookmarks and the browser's
  back button work. Jobs shows step, residual and remaining time of running
  analyses and the queue in its order. Results opens with the plots. All pages have
  one look, larger small text, and fit a window 390 px wide.
- **Assistant:** answers questions from the manuals, writes and changes
  configurations and works with files, analyses and results. It shows every change
  first and waits for approval. It is off until an administrator turns it on, with a
  language model on the server's computer or at a service with the
  OpenAI-compatible chat API.
- **Packages that need nothing else:** the Linux and macOS solver packages contain
  their libraries. The Linux package runs on Ubuntu 22.04, Debian 12 and newer, and
  no longer depends on the processor of the build machine beyond AVX2. The Windows
  package contains the Visual C++ runtime.

## Upgrade

Stop the server before replacing binaries and public assets. Preserve workspace
directories and OS-private account, job and MCP settings. Existing YAML and
result files need no conversion, but note these changes:

- **Replace the whole solver package.** Keep the folder `lib` (Linux, macOS) or
  the DLLs (Windows) with the programs. DLLs of v1.8.0 that the new package does
  not contain are no longer used.
- **Force values of the FDM change.** Its rows are virtual work by default.
  `solver.fdm.force_method: amperian` gives the Distributed Amperian rows of v1.8.0.
  FEM rows change slightly as well, because free bodies share the motion of the air
  differently.
- **More rows in Forces files.** Bodies that v1.8.0 skipped now have one.
- **A magnet no longer magnetises pixels of a later material** with the same `rgb`
  in the FDM.
- **FEM meshes can be larger:** `max_nodes` is 2000000 by default (was 200000).
- **Linux and Windows need a processor with AVX2**, macOS version 13.5 or later.

## Known limits

- 3D is for machines that turn about the z axis. Air gaps of other shapes than the
  radial one (axial, conical) need a whole 3D model (`mesh_3d`). It has no eddy
  currents.
- The macOS solvers use one processor thread.
- The macOS WebUI package targets Intel x64 and requires Rosetta 2 on Apple
  Silicon.

See the [changelog](https://github.com/Marble-GP/OpenMagFDM/blob/v2.0.0/CHANGELOG.md)
for all changes.

## Packages and licences

- `OpenMagFDM-Installer-Windows-x86_64.exe`: solvers and WebUI for Windows.
- `OpenMagFDM-{Windows,Linux,macOS}-*`: the solvers. Unpack the WebUI package into the
  same folder.
- `OpenMagFDM-WebUI-*`: the WebUI without the solvers.
- `OpenCASCADE-source.tar.gz`: the source of Open CASCADE Technology (LGPL 2.1), with
  which the solvers read CAD models. You need it only to build that library yourself.

The folder `licences` of a solver package holds the licences of all its libraries.

The tagged workflow builds the packages, runs the 2D and 3D regression tests on the
three systems, and then unpacks the packages on other machines and runs 2D and 3D
analyses through the packaged WebUI.
