# OpenMagFDM v1.8.0

OpenMagFDM v1.8.0 makes the image-based 2D finite element engine run the same
models as the FDM solver, balances body forces by virtual work, and corrects
the permanent-magnet remanence so that `Br` is the flux density at `H = 0`.

## Highlights

- **FEM engine for FDM models:** `solver.engine: fem` reads the same YAML and
  image as the FDM solver. Materials, presets, magnetisation patterns, B-H
  curves and formulas come from the FDM model. Polar coordinates use the FDM's
  (r, theta) image lattice. Transient runs support slides and concurrent
  `parallel_chunks`, and anti-aliased pixels take the FDM's interpolated
  permeability. Results are written to the FDM result folders, plus
  `Energy.txt`, `Mesh/` and `fem_report.json`. The FDM remains the default
  engine. See [Solver engine](https://github.com/Marble-GP/OpenMagFDM/blob/v1.8.0/docs/CONFIGURATION.md#solver-engine-fdm-or-fem).
- **Balanced FEM forces:** A `calc_force` body that touches no other body or
  wall gets the virtual work of the field around it, so all bodies and walls
  balance. Touching bodies are also reported together as `_GROUP:a+b` rows.
  With `calc_force` materials the mesh is refined until the forces and torques
  change by less than `force_tolerance` (default 5 %). Element size can be set
  per material (`fem_max_spacing`) and graded (`max_growth_ratio`), with
  element layers across narrow air gaps (`gap_layers`).
- **Magnet remanence:** A magnet follows `B = mu0 * mu_r * (H + M0)`. `Br` now
  gives `M0 = Br / (mu0 * mu_r)` with the linear (recoil) `mu_r`, so
  `B = Br` at `H = 0`, in both the FDM and the FEM. This applies to `Br`
  given in `magnetization`, demagnetisation B-H curves and the default
  magnetisation of a B-H remanence. `Hc` (`M0 = Hc`) and nonlinear `mu_r`
  laws (`M0 = Br / mu0`) are unchanged.
- **Stricter input and solver fixes:**
  - Boundary types must be `dirichlet`, `neumann`, `robin` or `periodic`, and
    `periodic` must be set on both opposite sides.
  - Mesh spacing, polar radii, boundary values and magnetisation numbers
    accept a number or an expression; other text is an error instead of a
    silent default.
  - Polar Neumann sector sides are zero-flux.
  - Metre slide bands take the nearest grid nodes and are mirrored to image
    rows, and band shifts beyond the axis length wrap correctly.
  - Path flux linkage works in polar coordinates.
  - A static run with a `jz` array uses its first value.
  - Transient steps keep the anti-aliased permeability.
  - Console and log output from parallel chunks is serialized.

## Upgrade

Stop the server before replacing binaries and public assets. Preserve workspace
directories and OS-private account, job and MCP settings. Existing YAML and
result files need no conversion, but note these behaviour changes:

- **Magnets with `mu_r > 1` change.** A magnet given by `Br` (or by a
  demagnetisation curve) with a recoil `mu_r > 1` was about `mu_r` times too
  strong before 1.8.0. For NdFeB with `mu_r = 1.05`, the magnet field drops by
  about 5 % and the energy by about 9 %. Recompute analyses that depend on
  such magnets. Magnets given by `Hc`, magnets with `mu_r = 1` and nonlinear
  `mu_r` laws give the same results as before.
- **Configurations that used to run may now stop with an error:**
  - an unknown boundary type, or a lone `periodic` side;
  - a numeric setting written as text that is not a number or an expression;
  - a polar Robin side with `beta = 0`;
  - `domain_decomposition` with `r_orientation: vertical`.

  A `neumann` side ignores its `value`, with a warning; use `robin` with
  `alpha: 0, beta: 1, gamma: <dAz/dn>` for a given flux.
- Other FDM results are unchanged. With magnets of `mu_r = 1`, the pre-release
  comparison gave bit-identical FDM and FEM outputs.

See the [configuration reference](https://github.com/Marble-GP/OpenMagFDM/blob/v1.8.0/docs/CONFIGURATION.md),
[CLI manual](https://github.com/Marble-GP/OpenMagFDM/blob/v1.8.0/docs/CLI.md)
and [operations manual](https://github.com/Marble-GP/OpenMagFDM/blob/v1.8.0/docs/OPERATIONS.md).

## Known limits

- A magnetised `calc_force` body that touches the domain boundary is rejected
  in the FEM, as in the FDM.
- `domain_decomposition` is an FDM mode; the FEM warns and solves the whole
  domain.
- The FEM rejects a net current without a return path, and anti-periodic theta
  over the full turn.
- A `_GROUP` row on a wall sums its Amperian rows; a warning appears when its
  materials also form other bodies.
- FEM and FDM results differ by their discretisation error, mostly the field
  mesh.

## Packages and validation

The tagged workflow builds Windows, Linux and macOS solver packages, standalone
WebUI packages and the Windows installer. WebUI-only packages require a separate
native solver. The macOS WebUI package targets Intel x64 and requires Rosetta 2
on Apple Silicon.

Pre-release validation:

- 191 Node regression tests and all 16 native CTest suites, including the FEM
  analytic, regression, adaptive, transient-model and review-fix suites.
- The packaged MCP validation in CI.
- A comparison against the previous build on 16 Cartesian, polar and
  transient models in both engines. All differences come from the magnet
  remanence correction, which changes FDM and FEM energies by the same factor.

Experimental GPU rendering and 3D solver features remain excluded from stable
packages.
