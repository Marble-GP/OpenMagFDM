# OpenMagFDM v2.1.0

OpenMagFDM v2.1.0 corrects permanent magnets in 2D models that move, and the
Halbach pattern in 2D and 3D. **Some results of v2.0.0 and earlier are wrong. The
next section says which models to run again.**

## Run these models again

| Model | What was wrong |
|---|---|
| 2D polar, a magnet that turns, with `parallel`, `halbach_continuous`, `custom`, or a demagnetisation curve without a `magnetization` block | The direction of the magnetisation stayed as in the first step |
| 2D polar sector with anti-periodic sides and `slides:`, with `radial_array`, `parallel_array` or `polar_anisotropy` | A pole that had come round through the side of the sector had the wrong sign |
| The same sector with the older `slide_*` keys, with `radial` or `tangential` | The same |
| 2D polar, `radial_array`, `parallel_array` or `polar_anisotropy` on a part that does not turn | Its poles turned with the rotor |
| 2D polar, a magnet that turns, with a pattern about a centre `cx`, `cy` off the axis | The centre did not turn with it |
| 2D Cartesian, a magnet that moves, with any pattern but `parallel` | The pattern stayed in place while the magnet moved |
| 2D and 3D, `halbach_continuous`, **also without motion** | The field had `p - 2` poles instead of `p` |
| 2D polar with a `polar_domain.theta_offset` other than 0, with `radial`, `tangential`, `halbach_continuous` or `custom`, **also without motion** | The magnetisation did not follow the offset |

In the other rows the first step of a run was right, and so were static analyses. Full
turns with `radial`, `radial_array` or `parallel_array` about the axis were right as well.

## Highlights

- **Moving magnets in 2D:** the magnetisation moves and turns with the magnet in every
  pattern, in the FDM and the FEM.
- **Halbach rings:** `halbach_continuous` gives a field of `p` poles. The new key
  `field_side: inside | outside` chooses the side of the ring with the field.
- **Forces in the 3D View:** the page shows the forces and torques on the parts of a 3D
  result for the step shown, and each of them over the steps. The assistant and MCP get
  their mean and peak-to-peak values.
- **Plots of polar results:** in the arc view the field lines lie on the field maps
  again, and the full machine of an anti-periodic sector shows the vector potential and
  the current density with the right signs. "Line profile" and "Flux between two
  points", which had stayed empty since v1.7.1, work again. In polar results the profile
  gives the radial and the circumferential components.
- **Whole 3D models:** a step that does not converge is solved again in smaller steps, as
  in models from a section.
- **Security:** `js-yaml` 4.3.3 and `tar` 8.2.3. A YAML file made for it could use up the
  server's memory and stop it (GHSA-2xrw-5p2q-h55j). Update servers that others can reach.

## Upgrade

Stop the server before replacing binaries and public assets. Preserve workspace
directories and OS-private account, job and MCP settings. Replace the whole solver
package and the whole WebUI package. Existing YAML and result files need no conversion,
but note these changes:

- **`halbach_continuous`:** set `field_side: outside` for an inner rotor. Without the key
  the field is inside the ring, as before, and the log says so. The first pole now begins at
  `orientation_offset`, and `direction` sets whether it points outward or inward.
- **`Torque/torque.csv` of whole 3D models** has the new last column `step_splits`.

## Known limits

- 3D is for machines that turn about the z axis. Air gaps of other shapes than the
  radial one (axial, conical) need a whole 3D model (`mesh_3d`). It has no eddy
  currents.
- The macOS solvers use one processor thread.
- The macOS WebUI package targets Intel x64 and requires Rosetta 2 on Apple
  Silicon.

See the [changelog](https://github.com/Marble-GP/OpenMagFDM/blob/v2.1.0/CHANGELOG.md)
for all changes.

## Packages and licences

- `OpenMagFDM-Installer-Windows-x86_64.exe`: solvers and WebUI for Windows.
- `OpenMagFDM-{Windows,Linux,macOS}-*`: the solvers. Unpack the WebUI package into the
  same folder.
- `OpenMagFDM-WebUI-*`: the WebUI without the solvers.
- `OpenCASCADE-source.tar.gz`: the source of Open CASCADE Technology (LGPL 2.1), with
  which the solvers read CAD models. You need it only to build that library yourself.

The folder `licences` of a package holds the licences of the libraries in it.

The tagged workflow builds the packages, runs the 2D and 3D regression tests on the
three systems, and then unpacks the packages on other machines and runs 2D and 3D
analyses through the packaged WebUI.
