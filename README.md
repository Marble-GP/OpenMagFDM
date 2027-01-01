# OpenMagFDM

OpenMagFDM is a magnetic field analysis tool for 2D models, and in 3D for rotating
machines, actuators and other devices. In 2D, RGB images define material regions, and a C++17 finite
difference solver (or, on request, an image-based finite element solver) performs
the calculation. In 3D, a finite element solver works on an extruded machine section
or on a whole CAD model. A WebUI
provides configuration editing, image preprocessing and result visualization.
It supports nonlinear B-H materials, permanent magnets, and transient analyses with
prescribed motion.

**Latest release: v2.1.0** · [Release notes](docs/releases/RELEASE_NOTES_v2.1.0.md) ·
[Changelog](CHANGELOG.md) · [Documentation](docs/README.md)

## v2.1.0

Permanent magnets in 2D models now keep their magnetisation as they move, in every
pattern, and `halbach_continuous` gives a field of `p` poles, inside or outside the
ring. **Some results of earlier versions are wrong and must be run again;** the release
notes list the cases.

New are the iron loss from Steinmetz coefficients in 2D and 3D, and in 3D models from CAD
files that stand still or move along lines, such as actuators, and that hold only one
pole or another equal sector of a machine. Two TEAM benchmark problems check the 3D
solver against measurements. The WebUI shows the forces on the parts of a 3D result, and
its plots of polar results are corrected.
See the [v2.1.0 release notes](docs/releases/RELEASE_NOTES_v2.1.0.md).

## v2.0.0

The solver packages contain a 3D solver, `MagFEM3D`, for rotating machines: torque
over the rotor's turn, forces, flux linkage and field output, with nonlinear iron,
permanent magnets and windings. The WebUI writes, checks and runs 3D analyses and
draws models, meshes and fields in the page 3D View. Every material with
`calc_force` now gets a force in 2D, also where it touches other bodies or the
boundary. Each page of the WebUI has its own address and one look, the Jobs page
shows progress and remaining time, and an optional assistant answers questions
and works with configurations and results. The Linux and macOS packages no longer
need OpenCV or other libraries to be installed.
See the [v2.0.0 release notes](docs/releases/RELEASE_NOTES_v2.0.0.md).

## v1.8.0

The image-based 2D finite element engine (`solver.engine: fem`) now runs the
same models as the FDM solver: Cartesian and polar coordinates, materials,
magnetization patterns and B-H curves read through the FDM model, transient
runs with slides and parallel chunks, and anti-aliased permeability. Body
forces balance by virtual work, with `_GROUP` rows for touching bodies and
force-goal mesh refinement. Permanent magnets now reproduce their remanence:
`Br` gives `B = Br` at `H = 0` for a recoil `mu_r > 1` (previously about
`mu_r` times too strong). Boundary types, periodic pairs and numeric settings
are validated strictly, and polar sector sides, metre slide bands and polar
path flux linkage are corrected.
See the [v1.8.0 release notes](docs/releases/RELEASE_NOTES_v1.8.0.md).

## v1.7.5

The electromagnetic force evaluator no longer produces ghost forces on
non-magnetic bodies: source ownership prevents double counting, induced face
currents match the magnetic-field operator, and polar signs, coordinates,
storage orientation and the force basis are corrected. Flux-linkage and
back-EMF plots gain optional residual-noise estimates (robust local fits and
repeating-state blends, display-only and off by default). MCP connections now
recover across server restarts: the listener retries after port conflicts,
the stdio bridge re-reads the saved port and waits for a late server, and
authorization refusals are reported separately from outages. Token and
settings persistence is durable against power loss.
See the [v1.7.5 release notes](docs/releases/RELEASE_NOTES_v1.7.5.md).

## v1.7.4

Files now has a unified Edit dialog for names and result descriptions. Results
shows saved/unsaved notes and preserves drafts during data reloads and result
switches. Finished job history can be cleared for a selected time range without
removing result files or active jobs. WebUI runs use an output_webui_ prefix.
Plot settings offer a shorter color-theme list with gradient previews, and MCP
dependencies include the latest reviewed security fixes.
See the [v1.7.4 release notes](docs/releases/RELEASE_NOTES_v1.7.4.md).

## v1.7.3

The current source adds whole-workspace storage configuration and verified
migration, clearer deletion failures, large-result deletion fixes, active-only
console job lists with optional history, and English public interfaces and manuals.
It also adds a paged Jobs screen, compact workspace activity, automatic result
discovery after job completion, guided storage migration in the console menu,
and per-workspace result-count/storage admission limits. Completed results stay
editable/deletable while another job runs; active result protection remains.
See the [v1.7.3 release notes](docs/releases/RELEASE_NOTES_v1.7.3.md) for upgrade and validation details.

## v1.7.2

Starting the server in a terminal opens a resident `OpenMagFDM>` console.
Use `help`, `menu` and `configure` to manage accounts, workspace ownership and
file limits while the server runs. Tab completion, session history, private
password prompts, job administration and stop/restart commands are included.
See the [CLI manual](docs/CLI.md) for all arguments.

Existing 2D YAML files and results remain compatible. Packaged WebUI binaries
embed **Node.js 24.22.1**. Experimental GPU rendering is excluded from the release
packages.

## Download and start

Download packages from [GitHub Releases](https://github.com/Marble-GP/OpenMagFDM/releases).

| Platform | Installation |
|---|---|
| Windows x86_64 | Use the installer, or extract the Windows solver and WebUI ZIPs into the same directory. Start `webui-server.exe`. |
| Linux x86_64 | Install the Linux solver and WebUI together; run `./webui-server`. |
| macOS | Install the arm64 solver and WebUI together. The current WebUI archive is Intel x64 and requires Rosetta 2 on Apple Silicon. |

The packaged WebUI does not require a separate Node.js installation. WebUI-only
archives do not include the C++ solvers. Keep the files of the solver package
together: on Linux and macOS the folder `lib` belongs to the programs, on Windows the
DLLs beside them. The solvers for Windows and Linux require an AVX2-capable CPU; the
Linux package runs on Ubuntu 22.04, Debian 12 and newer systems (glibc 2.35), the macOS
package on macOS 13.5 and later.

Whole CAD models in 3D also need [Gmsh](docs/CONFIGURATION_3D.md#gmsh), a separate
program that you install yourself. 2D analyses and 3D analyses of a machine section
work without it.

Open `http://localhost:3000`. Local mode requires no WebUI login.
The server terminal accepts commands after startup:

```text
OpenMagFDM> help
OpenMagFDM> menu
OpenMagFDM> configure
OpenMagFDM> status
OpenMagFDM> limits set-default configs 100
OpenMagFDM> jobs list
```

Use `exit` to shut down. Normal exit refuses active analyses; `exit --force`
explicitly terminates them. Use `--no-console` for service deployments.

## First analysis

1. Save a material image and YAML configuration in the WebUI.
2. If needed, quantize image colors, detect material RGB values, or convert to polar coordinates.
3. Review dimensions, materials, current sources, magnetization and boundary conditions; submit from Run.
4. Inspect progress and logs, then view fields, field lines and time series in Results.
5. Save a description and export the required inputs/results as a ZIP backup.

In current source, Jobs separates the active queue from paged finished history.
Completed WebUI/MCP jobs refresh the result picker automatically, preserving
the currently loaded plots. Results opens where you left it, else with the newest
result and the usual plots. Open a job's results explicitly from its row.

Jobs continue on the server after a browser reload, tab close or logout.
Reconnect to restore controls. Stopping the server also stops its solver processes.
After a server restart, queued jobs are held until `jobs resume <workspace>`.

The solver is detected from standard installation layouts. If necessary, save
its absolute path in **Help & Integrations**, section **This server**, and restart.

## Assistant

The WebUI has an assistant at the right edge of every page. Ask it about OpenMagFDM, let it write or change a YAML configuration,
or have it run an analysis and read the results. Questions can be in English or
Japanese.

It is off until an administrator turns it on and chooses where its language model runs:

- **On the computer of the server.** Questions and files are not sent to other
  services. The recommended model, Gemma 4 E4B, is a download of 5.2 GB and needs
  about 7 GB of free memory. Use a graphics processor with Vulkan; without one an
  answer takes minutes. On Linux and macOS install `llama-server` of llama.cpp first.
- **At a service** with the OpenAI-compatible chat API, with your own key. The service
  receives what the assistant reads for its answers.

The assistant shows every change to a configuration, file or analysis first and waits
for your approval. Its answers can be wrong: in our test Gemma 4 E4B was right in 88 %
of the questions, 83 % of the configurations and 85 % of the operations.
See [Operations](docs/OPERATIONS.md#assistant).

## Manuals

| Topic | Manual |
|---|---|
| YAML, materials, formulas, boundaries and output | [Configuration](docs/CONFIGURATION.md) |
| Rotating machines in 3D | [3D configuration](docs/CONFIGURATION_3D.md) |
| Resident console, administration, startup flags and standalone solver | [CLI](docs/CLI.md) |
| HTTP authentication, files, jobs, fields, images and backups | [REST API](docs/REST_API.md) |
| HTTPS sharing, storage, ownership, the assistant, upgrades and backups | [Operations](docs/OPERATIONS.md) |
| Local agent integration over HTTP or stdio | [MCP](docs/MCP_INTEGRATION.md) |

## Features

- RGB material images, shared material libraries, variables and expressions.
- Cartesian/polar domains, periodic/anti-periodic boundaries and prescribed magnetization.
- Nonlinear B-H materials, Newton-Krylov, AMGCL, OpenMP and optional domain decomposition.
- Transient prescribed rotation/motion, flux linkage, force and torque evaluation.
- Iron loss from Steinmetz coefficients over the harmonics of the flux density.
- Rotating machines in 3D from polygon sections, label images, CAD sections or whole CAD
  models, with radial, axial or conical air gaps, sector models, skew, end windings and
  laminated cores.
- Actuators, solenoids and other devices in 3D whose parts stand still or move along lines.
- TIFF/CSV field output, distribution/time-series plots and Az field lines without input images.
- Shared WebUI/REST/MCP job management, frozen inputs and revision-checked mutations.
- Per-workspace file limits, account ownership and explicit HTTPS sharing.
- An optional assistant with a language model on your own computer or at a service.

<a id="mcp-setup"></a>

## MCP setup

Local agents can access a fixed assigned workspace with selected permissions.
MCP is disabled initially.

1. Pair the browser in **Help & Integrations** using the code printed in the server terminal.
2. Check **Assigned workspace** and create a connection, initially with read permission.
3. Enable MCP, apply the setting, and run the connection's **Test**.
4. Register the displayed HTTP URL/Bearer token or stdio command/arguments in your client.

The default MCP URL is `http://127.0.0.1:3001/mcp`. Stdio bridges to the running
server; it must use the same OS account and installation. See the [MCP manual](docs/MCP_INTEGRATION.md)
for setup, sharing-mode limitations and troubleshooting.

## Build from source

Use the Node version in [.node-version](.node-version):

```powershell
cd webui
npm ci
npm start
```

The C++ solvers depend on Eigen3, OpenCV, yaml-cpp and libtiff. Use Visual Studio
and vcpkg on Windows, or native development packages on Linux/macOS.
AMGCL and tinyexpr are included in the source tree. `-DOMFDM_BUILD_3D=ON` adds the 3D
solver, which reads CAD models with Open CASCADE 7.6 or newer
(`-DOMFDM_BUILD_VOXELIZER=OFF` builds it without them).

```text
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOMFDM_BUILD_3D=ON
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The programs are built for the processor of the computer. For other computers, name a
processor that they have, for example `-DOMFDM_ARCH_FLAGS=-march=x86-64-v3`.

Standalone usage is `MagFDMsolver <config.yaml> <image.png> [output_folder]` in 2D and
`MagFEM3D <config.yaml> --output <folder>` in 3D.
See [CLI](docs/CLI.md#10-standalone-2d-solver), [Configuration](docs/CONFIGURATION.md)
and [3D configuration](docs/CONFIGURATION_3D.md).
Output defaults to double-precision TIFF with asynchronous writing; CSV remains available.

## Development and support

Run WebUI regressions with `npm --prefix webui test`. Release validation covers
native C++ tests, packaged Node HTTP/MCP checks and real terminal input on three OSes.
Public interfaces, current manuals and release notes are written in English;
archived historical records retain their original language.

Report problems through [GitHub Issues](https://github.com/Marble-GP/OpenMagFDM/issues)
with version, OS and reproduction steps. Remove credentials from shared logs/configurations.
Dependency licenses are included with their source and vendor files, and in the folder
`licences` of the packages. The solver packages contain Open CASCADE Technology (LGPL 2.1)
as separate shared libraries; its source is offered beside them on the release page.
