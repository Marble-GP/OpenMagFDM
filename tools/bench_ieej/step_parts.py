# The part data of the IEEJ-D motor STEP for the voxelizer's section mode, without FreeCAD: the role of every
# solid by its volume, the angle of its centroid (magnet direction, coil phase) and its z range (ends=real), by
# the rules of export_motor.py. Input: the JSON of MagVoxelizer --inspect (metres); output: a JSON array with one
# object per solid (millimetres, degrees), for --part-data.
#
#   MagVoxelizer --input motor.step --inspect > inspect.json
#   py step_parts.py inspect.json part_data.json
#   MagVoxelizer --input motor.step --section-z 30 --section-box -60 -60 60 60 --part-data part_data.json --output section.json
#   prism_motor_bench section.json je=5e6 theta_e=0 bh=pure_iron
import json, math, os, sys
from collections import Counter

if len(sys.argv) != 3:
    sys.exit('usage: step_parts.py INSPECT.json PART_DATA.json')
src, dst = sys.argv[1:]
if os.path.exists(dst):
    sys.exit('%s exists; choose a new file' % dst)
raw = open(src, 'rb').read()
# PowerShell's `>` writes UTF-16 (5.1) or UTF-8 with a BOM.
model = json.loads(raw.decode('utf-16') if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else raw.decode('utf-8-sig'))
SEQUENCE = ['A-', 'C+', 'B-', 'A+', 'C-', 'B+']  # every 30 degrees from -2.3 degrees (export_motor.py)
out = []
for s in model['solids']:
    v = s['cad_volume_m3'] * 1e9
    x, y, _ = (c * 1e3 for c in s['centroid_m'])
    role = ('stator' if v > 3e5 else 'rotor' if v > 1e5 else 'magnet' if 2500 < v < 3200
            else 'coil' if 1900 < v < 2300 else None)
    if role is None:
        sys.exit('solid %d (%.1f mm3) is not a part of the IEEJ-D motor' % (s['solid_id'], v))
    ang = math.degrees(math.atan2(y, x)) % 360.0
    p = {'role': role, 'ang': ang, 'r': math.hypot(x, y),
         'z0': round(s['bounds_m']['min'][2] * 1e3, 6), 'z1': round(s['bounds_m']['max'][2] * 1e3, 6)}
    if role == 'coil':
        p['phase'] = SEQUENCE[int(((ang + 2.3) % 360.0) // 30.0) % 6]
    out.append(p)
count = Counter(p['role'] for p in out)
expected = {'stator': 1, 'rotor': 1, 'magnet': 4, 'coil': 48}
if count != expected:
    sys.exit('unexpected parts %s (expected %s)' % (dict(count), expected))
json.dump(out, open(dst, 'x', encoding='utf-8'), indent=1)
print('PARTS', len(out), dict(count), 'phases', dict(Counter(p.get('phase') for p in out if 'phase' in p)))
