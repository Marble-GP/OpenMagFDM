#!/bin/bash
# Run the 2D solver on a mid-plane slice of a voxel model and print torque, energy and the mean A_z of
# each coil group (compare with motor_bench).
#   MAGFDM2D=<path to MagFDMsolver>  ./run2d.sh <voxel dir> <tag> <J A/m2> <theta_e deg> <fdm|fem> [mu_iron]
vox=$1; tag=$2; je=$3; th=$4; eng=$5; mu=${6:-1000}
S2=${MAGFDM2D:?set MAGFDM2D to the 2D solver executable}
py make2d.py $vox/model.vti parts.json d2_$tag $je $th $eng $mu > /dev/null
rm -rf o2_$tag; $S2 d2_$tag.yaml d2_$tag.png o2_$tag > o2_$tag.log 2>&1 || { echo "2D run failed"; tail -5 o2_$tag.log; exit 1; }
py - <<PY
import csv
rows=[r for r in csv.reader(open('o2_$tag/Forces/step_0001.csv')) if r and not r[0].startswith('#')]
h=rows[0]; ti=h.index('Torque_Origin[N*m/m]')
t=sum(float(r[ti]) for r in rows[1:] if r[0]=='rotor_iron' or r[0].startswith('magnet'))
print('2D $eng $tag: torque(rotor+magnets, Torque_Origin) = %.5g N*m/m'%t)
for r in rows[1:]:
    if r[0].startswith('_SYS'): print('2D co-energy = %.5g J/m'%float(r[h.index('Magnetic_Energy[J/m]')]))
PY
py cmp_az.py d2_$tag o2_$tag/Az/step_0001.tiff
