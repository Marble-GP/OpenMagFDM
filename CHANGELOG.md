# Changelog

All notable user-facing changes are summarized here.

## 2.1.0

- Iron loss, in the FDM, the FEM and the 3D solver: `iron_loss` with the period of the
  field, and `c1`, `c2`, `k` in the materials, give `c1 f B^k + c2 (f B)^2` over the harmonics
  of the flux density in every pixel or element, taken in the frame of the moving part. The
  folder `IronLoss` has the hysteresis and eddy-current loss by material and by harmonic and
  the map of the loss density. The WebUI draws them on Results ("Over one period") and in the
  3D View, the editor completes and checks the keys, and MCP gives them with
  `result_summary`.
- 3D without a rotor: actuators, solenoids and other devices from a whole CAD model
  (`mesh_3d` without `rotor`). Parts stand still or move along any path by
  `transient.slides` with `kind: linear`; Gmsh meshes every position. A model may end at
  planes of symmetry (`mesh_3d.natural`), and `mesh_3d.sizes.refine` makes elements smaller
  in boxes. `Steps/steps.csv` has the energies of the steps.
- 3D: a whole model (`mesh_3d`) can be solved as one of its equal sectors, with
  `mesh_3d.sector: { count, anti_periodic, start_deg }`. The run cuts the sector out of the CAD
  file of the whole machine and gives the whole machine's torque, energies, linkages,
  forces and iron loss. The sides may cut end windings: the current goes on at the other side.
  It warns when the machine does not repeat as stated. A pole of the
  IEEJ-D motor takes a quarter of the elements.
- 3D: the TEAM benchmark problems 13 (nonlinear steel plates round a coil) and 20 (force on
  a plunger) in `benchmarks/team`, with the comparison with the published values. The
  tests solve both.
- 2D models with moving magnets, FDM and FEM: the magnetisation now moves and turns with
  the magnet in every pattern. **Results of v2.0.0 and earlier are wrong from the second
  step on in these cases; run such models again:**
  - polar, a turning magnet with `parallel`, `halbach_continuous` or `custom` (also a
    demagnetisation curve without a `magnetization` block): its direction stayed as in the
    first step. A pattern about a centre `cx`, `cy` off the axis stayed there;
  - polar sector with anti-periodic sides and `slides:`, `radial_array`, `parallel_array`
    or `polar_anisotropy`: a pole that had come round through the seam had the wrong sign.
    With the old `slide_*` keys it was right, while `radial` and `tangential` were wrong;
  - polar, `radial_array`, `parallel_array` or `polar_anisotropy` on a part that does not
    turn: its poles turned with the slide;
  - Cartesian, a moving magnet whose pattern depends on the position (all but
    `parallel`): the pattern stayed in place while the magnet moved through it.

  Static analyses, full turns with `radial`, `radial_array` or `parallel_array` about the
  axis, and the 3D solver are not affected by this.
- `halbach_continuous`, 2D and 3D: the field now has `p` poles, as the manual says; before
  it had `p - 2` (none at all for `p: 2`). **Results of models with this pattern change;
  run them again.** The new key `field_side: inside | outside` chooses the side of the ring
  with the field, `outside` for an inner rotor. Without it the field is inside as before,
  and the log says so. The first pole now begins at `orientation_offset`, as in the array
  patterns, and `direction` sets its sign.
- WebUI: the preview of `polar_anisotropy` on the image drew its arrows for a pitch circle
  1.6 times too large.
- `polar_domain.theta_offset` also turns the positions of `radial`, `tangential`,
  `halbach_continuous` and `custom`. **Results with such a pattern and an offset other
  than 0 change, also static ones.** The bands of `domain_decomposition` and the
  magnetisation preview in the WebUI follow it too.
- WebUI: the page 3D View shows the forces and torques on the `calc_force` parts for the
  step shown, and each of them over the steps. The assistant and MCP get their mean and
  peak-to-peak values with `result_summary`. The magnet of the 3D starter has `calc_force`.
- WebUI, plots of polar results:
  - in the arc view the field lines and the material edges were mirrored: in the angle, or
    in the radius with `r_orientation: vertical`. They now lie on the field maps;
  - the full machine of an anti-periodic sector shows `Az` and `Jz` with the other sign in
    every second copy. Before, all copies had the sign of the first;
  - the input image and the coarsening mask have the right axes with
    `r_orientation: vertical`, and the input image follows the arc view.
- WebUI: "Line profile" and "Flux between two points" work again. They had stayed empty
  since v1.7.1. In polar results the profile is drawn over the length in the machine and
  gives the radial and the circumferential components.
- WebUI: field lines and the two plots above no longer need a saved input image.
- 3D, whole models (`mesh_3d`): a step that does not converge is solved again in substeps,
  as in the section models (`solver_3d.newton.step_splits`). `Torque/torque.csv` has the
  new last column `step_splits`.
- 3D, sector models of a section: once the rotor had turned past the sector, the field files
  still named the materials of the magnets that had turned out of it. They now name those
  of the magnets shown. `B`, `M` and the results were right.
- Manuals: where the positions in a magnetisation pattern are measured from in 2D and
  in 3D, and how to reuse a 2D file with such magnets in 3D; what `fem_max_spacing` is
  for, and that the mesh keys of the 2D FEM need `engine: fem`. Long sections are split
  under headings of their own.
- WebUI: `js-yaml` 4.3.3, on the server and in the browser. A YAML file of about 1 MB made
  for it could use up the server's memory and stop it (GHSA-2xrw-5p2q-h55j).
- WebUI packages: the folder `licences` holds the licences of Node.js and of the npm
  packages inside `webui-server`.
- Assistant: it reads up to five sections of the manuals for an answer, one more than
  before.

## 2.0.0 — 2026-12-25

- 3D: the solver `MagFEM3D` for rotating machines is a part of the solver packages
  for Windows, Linux and macOS: machine sections (polygons, label images, STEP or STL
  sections; full turn or sector) and whole CAD models or Gmsh meshes with an air gap
  of any shape round the axis (radial, axial, conical), nonlinear iron,
  permanent magnets, laminated cores, windings, rotor steps, torque, flux linkage and
  forces (`docs/CONFIGURATION_3D.md`), also through MCP. Whole CAD models need Gmsh, a
  separate program. From the source: `-DOMFDM_BUILD_3D=ON`.
- Packages: the Linux and macOS solver packages contain their libraries. Before, the
  Linux package needed the OpenCV of the system it was built on, and could end with an
  illegal instruction on a processor older than that of the build machine. It now
  needs AVX2, as on Windows, and glibc 2.35 (Ubuntu 22.04, Debian 12). The macOS
  package runs from macOS 13.5. The Windows package contains the Visual C++ runtime.
  All solver packages contain the licences of their libraries.
- Building from source: `OMFDM_ARCH_FLAGS` names the processor for GCC and Clang
  (default `-march=native`, as before).
- Forces on every `calc_force` material, in the FDM and the FEM: the virtual
  work of a rigid motion of it, whether it touches other bodies, a side of the
  domain or a periodic seam or not. v1.8.0 skipped such bodies, among them
  sector rotors. Between touching bodies the row is the force across a
  vanishing air gap; a coil (also one with copper's `mu_r`) gets its Lorentz
  force. `_GROUP` rows remain.
- The FDM's Forces rows are now virtual work by default, so their values
  differ from v1.8.0; `solver.fdm.force_method: amperian` gives the former
  Distributed Amperian rows. FEM rows also changed: free bodies share the
  motion of the air by the fourth power of the distance (was the first).
- FEM: `max_nodes` is 2000000 by default (was 200000) and large meshes solve
  their Newton steps iteratively. The automatic force refinement still stops at
  200000 nodes unless `max_nodes` is set.
- FDM: a magnet that shares its `rgb` with a later material no longer
  magnetises that material's pixels.
- WebUI: every page has its own URL (`/config`, `/run`, `/jobs`, `/results`,
  `/view3d`, `/files`, `/integrations`), so reload, bookmarks, the browser's back button
  and "open in new tab" work. A page loads its scripts and libraries on its
  first visit.
- WebUI: the Jobs page shows running analyses with step, iteration, residual
  and remaining time, the queue in its order (reorder, hold, cancel) with the
  reason why a job waits, and the log of any job. The Run page and the header
  show the same state.
- WebUI: 3D analyses (`dimension: 3`) can be written from a starter, checked,
  meshed and run from the Configuration and Model & Run pages.
- WebUI: the page 3D View draws 3D models (STEP, IGES, BREP, STL, Gmsh meshes,
  sections), meshes and fields: hide parts, cut, colour by material, field or
  element quality, find the worst elements, step through a run. While a model is
  read, the page shows the stage, the progress and the time, and can cancel it.
  The surfaces of CAD models are kept, so that a model opens without Gmsh the next time.
- WebUI: an assistant at the right edge of every page answers questions from the
  manuals, writes and changes YAML configurations, and works with the files,
  analyses and results of the workspace. It is off until an administrator turns it
  on. It shows every change first and waits for approval, and it cannot delete or
  replace files. Its language model (Gemma 4) runs on the computer of the server, or
  at a service with the OpenAI-compatible chat API. See
  [Operations](docs/OPERATIONS.md#assistant); console `helper ...`.
- WebUI: Results opens with the plots: the last result or the newest, with the
  plots of the last visit or else the usual ones. Results are named by
  configuration, time and steps instead of their folder. Files shows the same names.
- WebUI: Model & Run says before a run what will be calculated, whether every
  colour of the image has a material, and how the last run ended.
- WebUI: all pages have one look and larger small text, and nothing is cut in a
  window 390 px wide. The last configuration and image are opened again, and the
  manuals can be read under Help & Integrations.
- WebUI: the YAML editors use the colours of Visual Studio Code, dark or light
  (Configuration, More, Colours of the editor), and also colour numbers and text
  inside `{ }` and `[ ]`.
- `GET /api/results` and `GET /api/user-files` tell the configuration and the time of
  a result, and `GET /api/manuals` gives the manuals. Renaming a result keeps its
  job record, also through MCP, and a result cannot be moved into another one.
- The number of parallel solver processes, the limit per workspace and the
  threads of each solver are settings: Jobs page or console `solver ...`
  (`docs/OPERATIONS.md`). The environment variables still take precedence.
- The server console limits the memory estimate and the mesh elements of a 3D
  analysis (`solver set-max-memory-gb`, `solver set-max-elements`), the elements
  the 3D View shows and the room of its cache (`view3d ...`). The limits also
  hold for Gmsh: sizes that ask for a far larger mesh stop before meshing, and its
  memory is limited on Windows and Linux.
- Closing the terminal or SSH session of the server on Linux and macOS also ends
  its running analyses.

## 1.8.0 — 2026-12-10

- Make the image-based 2D FEM engine (`solver.engine: fem`) run the FDM's
  models: materials, magnetization patterns and B-H curves read through the
  FDM model, polar coordinates on the FDM's (r, theta) lattice, transient runs
  with slides and concurrent `parallel_chunks`, and the FDM's anti-aliased
  edge permeability. Results use the FDM result folders.
- FEM forces: a body of its own gets the virtual work of the field around it
  (all bodies and walls balance), touching bodies are reported as
  `_GROUP:a+b` rows, and the mesh is refined until the forces settle
  (`force_tolerance`, default 5 %). Element size by material
  (`fem_max_spacing`), size grading (`max_growth_ratio`) and gap layers.
- Magnets: `Br` is the remanence on the recoil line, `M0 = Br/(mu0*mu_r)`, so
  `B = Br` at `H = 0` (was `mu_r*Br`). Applies to `Br`, demagnetisation B-H
  curves and B-H remanence in the FDM and the FEM. `Hc` and nonlinear `mu_r`
  laws are unchanged.
- Validate boundary types and periodic pairs, read mesh spacing, polar radii,
  boundary values and magnetisation numbers as numbers or expressions (other
  text is an error), reject a polar Robin side with `beta = 0`, and reject
  domain decomposition with `r_orientation: vertical`.
- Fix polar Neumann sector sides (zero flux), metre slide bands (nearest nodes,
  mirrored rows) and band shifts beyond the axis length, path flux linkage in
  polar coordinates, a static `jz` array, anti-aliased permeability in
  transient steps, `conditions.json` for vertical polar images, and console
  and log output from parallel chunks.

## 1.7.5 — 2026-11-12

- Estimate flux-linkage and back-EMF display curves through residual-driven
  differentiation noise: robust local polynomial fits and repeating-state
  blends, off by default, display-only, with convergence-metadata exclusion
  and worker-based cancellation. Specifications and limits in `EMF_FILTER.md`.
- Correct the single-state Amperian force evaluation: source ownership before
  differentiation prevents overlapping material masks from double-counting,
  induced face currents match the magnetic-field operator, and polar signs,
  nodal coordinates, storage orientation and the force-vector basis are
  corrected. Ghost forces on non-magnetic bodies are eliminated.
- Recover MCP connections across server restarts without re-issuing tokens:
  retry the listener bind after a port conflict, reload the port in the stdio
  bridge on reconnect, and wait a bounded time for a server that starts later.
- Report MCP authorization refusals separately from transport outages in the
  bridge and the connection test, and show the automatic bind retry state in
  Help & Integrations.
- Persist MCP credentials and settings with synchronous disk acknowledgement,
  and fail loudly when private settings are corrupt or missing instead of
  silently resetting authorization state.

## 1.7.4 — 2026-10-31

- Add one Files Edit dialog for filenames and result descriptions, with revision
  checks, inline errors, save progress and explicit discard confirmation.
- Preserve unsaved result descriptions during data reloads and result switches;
  keep Files previews independent of the loaded Results editor.
- Keep renamed results, job paths and active material-library selections aligned.
  Preserve supported special-character and Unicode library filenames on save.
- Add workspace-scoped finished job history deletion by time range, preserving
  active/held jobs and analysis results.
- Name WebUI-created outputs with output_webui_ instead of output_mcp_.
- Curate the plot color themes, display gradient previews, and remove the
  Coarsening Mask palette item. Improve file-list and editor layout.
- Update MCP SDK dependencies to 2.4.0 and its Node adapter to 2.1.2, resolving
  reviewed Hono/qs advisories. Keep the packaged Node.js runtime at 24.22.1.

## 1.7.3 — 2026-10-24

- Fix metadata/deletion of result directories exceeding 10,000 entries without
  relaxing backup transfer limits; avoid repeated ancestor/tree inspections.
- Retain deletion errors after refresh, report per-target filesystem failure
  reasons, preserve failed selections and batch selections of more than 100 items.
- Keep deletion progress in memory; write its durable journal only at acceptance
  and completion, with explicit uncertainty after a server restart.
- Add `storage set-workspace-root` and verified `storage migrate-workspaces` for
  configurations, images, material libraries and results, preserving original data.
- Show unfinished jobs in console status/list by default; expose finished
  history explicitly with `jobs list --all`. Retain the server's durable JSON
  ledger for queue recovery, idempotency and recorded convergence.
- Use English for application-owned UI, README and current manuals. Add a
  regression check for Japanese text in first-party public UI source.
- Add a paged Jobs screen, compact workspace activity, and automatic result
  discovery after job completion.
- Add per-workspace result-count and storage admission limits; report upload,
  import and deletion progress in the file manager.
- Preserve input snapshots and enforce quota checks during job preparation;
  improve concurrent import and deletion recovery.

## 1.7.2 — 2026-10-23

- Open a resident `OpenMagFDM>` console on terminal startup, with completion,
  session history, Inquirer menus/settings forms and private password input.
- Apply account, workspace and file-limit changes to the running server; add
  job inspection/cancellation and stop/settings/start without closing the console.
- Guard active analyses during normal shutdown; close the child server on EOF
  or supervisor loss. Preserve headless startup and MCP stdio behavior.
- Add source/packaged PTY acceptance tests alongside HTTP, lifecycle and MCP checks.
- Refresh the README and add CLI, REST API and operations manuals. Archive
  historical plans, implementation records, numerical investigations and measurements.
- See `docs/CLI.md` and `docs/REST_API.md` for current usage.

## 1.7.1 — 2026-10-23

- Unify WebUI/MCP jobs with durable queues, reconnectable controls, idempotency and frozen inputs.
- Add result descriptions, aspect locking, image-independent field lines and tracked asynchronous deletion.
- Retain plots during step preparation and expose preload/cache diagnostics.
- Add CLI storage migration and account/workspace management with explicit HTTPS sharing.
- Add CLI help and configurable per-workspace config/image/material-library quotas without deleting existing files.
- Pin packaged Node to security release 24.22.1 via SEA; update vulnerable image/upload dependencies.
- Consolidate documentation under `docs/`, with release history and archived development plans.
- Keep existing 2D YAML semantics; exclude experimental GPU and 3D features from release packages.
- See `docs/releases/RELEASE_NOTES_v1.7.1.md` for API migration and remaining release acceptance checks.

## 1.7.0 — 2026-10-19

- Refresh the WebUI workspace, result loading guidance and YAML assistance.
- Add scoped local MCP access over HTTP and stdio, typed tools, revision checks,
  idempotent analyses, warning-aware results and connection management.
- Add optional 30-day browser trust and GUI-persisted solver location settings;
  preserve MCP startup settings and automatically detect standard solver layouts.
- Include solver optimization research and numerical regression coverage without
  silently enabling every experimental option.
- Validate native MCP packages on all three release platforms before publication.

See `docs/releases/RELEASE_NOTES_v1.7.0.md` for setup, verification and known limitations.

## 1.6.2 — 2026-08-07

- Fixed an infinite-growth feedback loop in the Run & Preview Input Image
  viewer. The ruler grid and zoom stage now have bounded tracks and reset
  min-content sizing, so loading a large image no longer expands its preview
  area indefinitely.
- Kept image zoom, pan, pixel rulers and bounded image fitting intact.
- Synchronized solver, WebUI package, CMake, vcpkg and release-contract
  version metadata to 1.6.2.

See `docs/releases/RELEASE_NOTES_v1.6.2.md` for the release details.

## 1.6.1 — release candidate

- Fixed the v1.6.0 default banded-DD OpenMP performance regression.
- Added polar full-disc domains (`r_start: 0`, inner Dirichlet required).
- Added metre-authored slide bounds while retaining integer-pixel compatibility.
- Unified static/transient default force export on Distributed Amperian.
- Added Cartesian/Linear templates, image properties, improved previews and
  zoom/pixel rulers.
- Added selective ZIP backup/import and lazy large-list rendering.
- Unified version metadata, export defaults, sample configuration and YAML
  specification; added release-contract CI smoke coverage.
- Polar slide templates now map the detected air-gap radius from source-image
  pixels to physical metres independently of output `nr`, default to the inner
  side, and emit concise step time/iteration summaries when `verbose: false`.
- `conditions.json` is prepared before solver initialization and full-disc
  polar metadata (`r_start: 0`) is accepted by the WebUI; new users receive
  `general_materials.yaml` automatically.
- Fixed the polar permanent-magnet curl so every theta neighbour is projected
  in its own local basis and periodic/anti-periodic seams use wrapped central
  differences. This removes mesh-independent fictitious magnet currents that
  appeared as non-physical high harmonics in transient flux-linkage and EMF
  waveforms.
- Safeguarded opt-in Newton-Krylov Anderson acceleration with true residual and
  energy checks, beta backtracking, rollback/restart, and automatic per-solve
  disable after repeated rejection. Nonconverged runs now restore the best
  evaluated state, prevent poor states from seeding the next transient step,
  and annotate flux-linkage rows in `flux_linkage_status.csv`.
- Clarified solver completion reporting: linear-system messages identify an
  inner solve rather than the whole analysis, while exit code `2` explicitly
  means the analysis completed with retained diagnostic results and a nonlinear
  convergence warning (not an execution failure or a converged result).
- Flux-linkage material definitions now accept either `material_a` or
  `material_b` alone for antiperiodic half-period models, and Dashboard
  flux/Back-EMF timelines reload growing CSV files instead of retaining an
  earlier point count.
- Bounded long-running memory use across the application: decoded Dashboard
  fields now use a 256 MiB byte-budgeted LRU cache, field decoding is
  serialized under an estimated 384 MiB field-data working budget, stale
  consumer leases and plots are released when views change, solver children
  and start preparations are bounded through shutdown, slow legacy responses
  retain bounded log payloads, and completed WebUI jobs/logs expire instead of
  accumulating indefinitely.
- Reduced transient output memory and Windows process churn by sharing one
  immutable field snapshot between asynchronous CSV/TIFF writes, validating
  `export.async_queue_depth` to `1..16`, resetting per-run histories, and
  creating output directories without spawning command shells.

See `docs/releases/RELEASE_NOTES_v1.6.1.md` for the full release candidate notes.

## 1.6.0 — 2026-07-06

- Added polar radial-band Domain Decomposition accuracy mode.
- Integrated nonlinear-solver speedups and chunk-parallel transient sweeps.
- Consolidated AMGCL native multigrid and documented negative research paths.

## 1.5.0 — 2026-06-10

- Added CAD screenshot uniform-colour and polar preprocessing workflows.
- Added polar warp/template insertion, material libraries and dashboard timeline.
- Added global variables, multi-slide/rectangle motion and flux-linkage variants.

## 1.4.0 — 2026-05-28

- Switched default field output to compressed float TIFF and asynchronous I/O.
- Added browser-side TIFF decoding and CSV compatibility paths.

## 1.3.0 and earlier

- Added OpenMP, permanent-magnet models, material libraries, force methods,
  nonlinear solvers, polar coordinates and the original WebUI/API foundation.
- Historical notes are retained in `docs/releases/` and GitHub Releases.
