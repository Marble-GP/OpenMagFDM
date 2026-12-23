#!/bin/bash
# 2D FEM/FDM reference from the exact section (make2d_section.py); prints the rotor + magnet torque.
#   MAGFDM2D=<path to MagFDMsolver>  ./run2d_section.sh <dx_mm> <tag> <je> <theta_e> <engine> [max_nodes]
dx=$1; tag=$2; je=$3; th=$4; eng=$5; mx=${6:-2000000}
S2=${MAGFDM2D:?set MAGFDM2D to the 2D solver executable}
py make2d_section.py $dx d2_$tag $je $th $eng 1000 $mx > /dev/null
rm -rf o2_$tag; $S2 d2_$tag.yaml d2_$tag.png o2_$tag > o2_$tag.log 2>&1 || { echo "2D run failed"; tail -5 o2_$tag.log; exit 1; }
py - <<PY
import csv
rows=[r for r in csv.reader(open('o2_$tag/Forces/step_0001.csv')) if r and not r[0].startswith('#')]
h=rows[0]; ti=h.index('Torque_Origin[N*m/m]')
t=sum(float(r[ti]) for r in rows[1:] if r[0]=='rotor_iron' or r[0].startswith('magnet'))
print('2D $eng $tag: torque(rotor+magnets) = %.5g N*m/m'%t)
for r in rows[1:]:
    if r[0].startswith('_'): print('  ', r[0], 'torque %.5g'%float(r[ti]), 'energy' , r[h.index('Magnetic_Energy[J/m]')] if 'Magnetic_Energy[J/m]' in h else '')
PY
