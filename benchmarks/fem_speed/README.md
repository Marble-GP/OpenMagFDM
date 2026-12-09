# FEM speed benchmark

`run_fem_speed.py` times the FEM engine on a generated motor-like model
(iron stator and rotor, 12 coils, 4 magnets) at several image sizes, with a
linear iron and with a B-H table. Each run sets `OMFDM_PROFILE=1`, and the
script reports wall time with the mesh, solve and export phases.

```powershell
$env:PATH="<dependency-bin>;$env:PATH"
py benchmarks/fem_speed/run_fem_speed.py --sizes 256 512 1024 --repeats 3
```

To check that a speed change leaves the results unchanged, pass the baseline
build. The script then exits 1 unless every case has the same mesh hash and Az,
energy and forces within `--rtol` (default 1e-8):

```powershell
py benchmarks/fem_speed/run_fem_speed.py --exe <trial>/MagFDMsolver.exe --baseline <baseline>/MagFDMsolver.exe
```

Inputs, outputs and `fem_speed.json` go to a temporary directory unless
`--workdir` is given. Do not run it concurrently with compilation or other
solvers. With `OMFDM_PROFILE=1` the solver also prints the time of each
Newton phase (`newton_phases`: Jacobian, linear solve, line search) and of
each mesh-generation stage (`mesh_*`).
