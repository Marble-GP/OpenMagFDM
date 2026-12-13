# Build the 2D reference deck (PNG + YAML) from a mid-plane slice of the same voxel model.
import sys, json, re, struct, math
import numpy as np
from PIL import Image

def read_vti(path):
    raw = open(path, 'rb').read()
    i = raw.index(b'<AppendedData'); j = raw.index(b'_', i) + 1
    head = raw[:j].decode('latin1'); data = raw[j:]
    ext = list(map(int, re.search(r'WholeExtent="([^"]*)"', head).group(1).split()))
    sp = list(map(float, re.search(r'Spacing="([^"]*)"', head).group(1).split()))
    org = list(map(float, re.search(r'Origin="([^"]*)"', head).group(1).split()))
    n = (ext[1], ext[3], ext[5]); arrs = {}
    for m in re.finditer(r'<DataArray[^>]*>', head[head.index('<CellData'):]):
        tag = m.group(0); name = re.search(r'Name="([^"]*)"', tag).group(1)
        off = int(re.search(r'offset="(\d+)"', tag).group(1))
        ln = struct.unpack_from('<Q', data, off)[0]
        arrs[name] = np.frombuffer(data, dtype='<u4', count=ln // 4, offset=off + 8).reshape(n[2], n[1], n[0])
    return n, sp, org, arrs

vti, parts_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
je = float(sys.argv[4]); theta_e = math.radians(float(sys.argv[5]))
engine = sys.argv[6] if len(sys.argv) > 6 else 'fdm'
mu_iron = float(sys.argv[7]) if len(sys.argv) > 7 else 1000.0
n, sp, org, arr = read_vti(vti)
parts = json.load(open(parts_path))
solid = arr['solid_id'][n[2] // 2]          # mid-plane slice, shape (ny, nx)
import os
iy_flip = solid if os.environ.get('NOFLIP') else solid[::-1, :]
rgb = {'air': (255, 255, 255), 'stator': (128, 128, 128), 'rotor': (160, 160, 160)}
cols = {}
def colour(i):
    p = parts[i]
    if p['role'] == 'magnet': return {0: (255, 0, 0), 90: (0, 0, 255), 180: (255, 128, 0), 270: (0, 255, 255)}[int(round(p['ang'])) % 360]
    if p['role'] == 'coil':
        return {'A+': (200, 40, 40), 'A-': (100, 20, 20), 'B+': (40, 200, 40), 'B-': (20, 100, 20), 'C+': (40, 40, 200), 'C-': (20, 20, 100)}[p['phase']]
    return rgb[p['role']]
img = np.zeros(solid.shape + (3,), np.uint8); img[:] = rgb['air']
for sid in np.unique(solid):
    if sid == 0: continue
    img[iy_flip == sid] = colour(int(sid) - 1)
Image.fromarray(img).save(out + '.png')
dx = sp[0]
jph = [je * math.cos(theta_e), je * math.cos(theta_e - 2 * math.pi / 3), je * math.cos(theta_e + 2 * math.pi / 3)]
L = []
L.append('coordinate_system: cartesian')
L.append('mesh: {dx: %.9g, dy: %.9g}' % (sp[0], sp[1]))
L.append('boundary_conditions:')
for s in ('left', 'right', 'bottom', 'top'): L.append('  %s: {type: dirichlet, value: 0.0}' % s)
L.append('solver:\n  engine: %s' % engine)
if engine == 'fem':
    L.append('  fem:\n    mesh: {min_spacing: %.9g, max_spacing: %.9g}\n    refinement: {enabled: false}' % (sp[0], 4 * sp[0]))
L.append('materials:')
def mat(name, c, body):
    L.append('  %s:\n    rgb: [%d, %d, %d]\n%s' % (name, c[0], c[1], c[2], body))
mat('air', rgb['air'], '    mu_r: 1\n    jz: 0')
mat('stator_iron', rgb['stator'], '    mu_r: %g\n    jz: 0' % mu_iron)
mat('rotor_iron', rgb['rotor'], '    mu_r: %g\n    jz: 0\n    calc_force: true' % mu_iron)
for p in parts:
    if p['role'] == 'magnet':
        a = int(round(p['ang'])) % 360
        s = 1.0 if abs(math.sin(math.radians(a))) > .5 else -1.0
        mang = math.degrees(math.atan2(s * math.sin(math.radians(a)), s * math.cos(math.radians(a))))
        mat('magnet_%d' % a, colour(parts.index(p)),
            '    mu_r: 1.05\n    jz: 0\n    calc_force: true\n    magnetization: {Br: 1.27, pattern: parallel, angle: %.6f}' % mang)
for k, name in enumerate(['A+', 'A-', 'B+', 'B-', 'C+', 'C-']):
    ph = 'ABC'.index(name[0]); sgn = 1 if name[1] == '+' else -1
    mat('coil_' + name.replace('+', 'pos').replace('-', 'neg'),
        {'A+': (200, 40, 40), 'A-': (100, 20, 20), 'B+': (40, 200, 40), 'B-': (20, 100, 20), 'C+': (40, 40, 200), 'C-': (20, 20, 100)}[name],
        '    mu_r: 1\n    jz: %.9g' % (sgn * jph[ph]))
open(out + '.yaml', 'w').write('\n'.join(L) + '\n')
print('wrote', out, solid.shape)
