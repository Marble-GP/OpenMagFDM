# 2D reference deck (PNG + YAML) rasterised from the exact section loops (section.json), any pixel size, and the
# image section for prism_motor_bench (<out>.json: the PNG's colours as parts).
#   py make2d_section.py <dx_mm> <out> <je> <theta_e_deg> [fdm|fem] [mu_iron] [max_nodes]
import sys, json, math, os
from PIL import Image
dx = float(sys.argv[1]); out = sys.argv[2]; je = float(sys.argv[3]); theta_e = math.radians(float(sys.argv[4]))
engine = sys.argv[5] if len(sys.argv) > 5 else 'fem'; mu_iron = float(sys.argv[6]) if len(sys.argv) > 6 else 1000.0
max_nodes = int(sys.argv[7]) if len(sys.argv) > 7 else 2000000
sec = json.load(open(os.path.join(os.environ.get('IEEJ_BENCH', '.'), 'section.json'))); parts = sec['parts']
box = 60.0; n = int(round(2 * box / dx))
WHITE = (255, 255, 255)
rgb = {'stator': (128, 128, 128), 'rotor': (160, 160, 160)}
coilc = {'A+': (200, 40, 40), 'A-': (100, 20, 20), 'B+': (40, 200, 40), 'B-': (20, 100, 20), 'C+': (40, 40, 200), 'C-': (20, 20, 100)}
def colour(p):
    if p['role'] == 'magnet': return {0: (255, 0, 0), 90: (0, 0, 255), 180: (255, 128, 0), 270: (0, 255, 255)}[int(round(p['ang'])) % 360]
    if p['role'] == 'coil': return coilc[p['phase']]
    return rgb[p['role']]
import numpy as np
# Scanline, even-odd over all loops of a part: pixel (i, j) takes the part when its centre
# (-box + (i + .5) dx, box - (j + .5) dx) (row 0 at the top) is inside; later parts paint over.
c = -box + (np.arange(n) + .5) * dx
arr = np.empty((n, n, 3), np.uint8); arr[:] = WHITE
order = {'stator': 0, 'rotor': 1, 'magnet': 2, 'coil': 3}
for p in sorted(parts, key=lambda p: order[p['role']]):
    segs = []
    for L in p['loops']:
        for k in range(len(L)):
            (x0, y0), (x1, y1) = L[k - 1], L[k]
            if y0 != y1: segs.append((x0, y0, x1, y1))
    S = np.array(segs)
    for j in range(n):
        y = box - (j + .5) * dx
        m = (np.minimum(S[:, 1], S[:, 3]) <= y) & (np.maximum(S[:, 1], S[:, 3]) > y)
        if not m.any(): continue
        s_ = S[m]
        xi = np.sort(s_[:, 0] + (y - s_[:, 1]) * (s_[:, 2] - s_[:, 0]) / (s_[:, 3] - s_[:, 1]))
        for a, b in zip(xi[0::2], xi[1::2]):
            i0 = int(np.ceil((a + box) / dx - .5)); i1 = int(np.floor((b + box) / dx - .5))
            if i1 >= i0: arr[j, max(i0, 0):min(i1, n - 1) + 1] = colour(p)
img = Image.fromarray(arr)
img.save(out + '.png')
jph = [je * math.cos(theta_e), je * math.cos(theta_e - 2 * math.pi / 3), je * math.cos(theta_e + 2 * math.pi / 3)]
L = ['coordinate_system: cartesian', 'mesh: {dx: %.9g, dy: %.9g}' % (dx * 1e-3, dx * 1e-3), 'boundary_conditions:']
for s in ('left', 'right', 'bottom', 'top'): L.append('  %s: {type: dirichlet, value: 0.0}' % s)
L.append('solver:\n  engine: %s' % engine)
if engine == 'fem':
    L.append('  fem:\n    mesh: {min_spacing: %.9g, max_spacing: %.9g, max_nodes: %d}\n    refinement: {enabled: false}' % (dx * 1e-3, 4 * dx * 1e-3, max_nodes))
L.append('materials:')
def mat(name, c, body): L.append('  %s:\n    rgb: [%d, %d, %d]\n%s' % (name, c[0], c[1], c[2], body))
mat('air', WHITE, '    mu_r: 1\n    jz: 0')
mat('stator_iron', rgb['stator'], '    mu_r: %g\n    jz: 0' % mu_iron)
mat('rotor_iron', rgb['rotor'], '    mu_r: %g\n    jz: 0\n    calc_force: true' % mu_iron)
for p in parts:
    if p['role'] == 'magnet':
        a = int(round(p['ang'])) % 360; s = 1.0 if abs(math.sin(math.radians(a))) > .5 else -1.0
        mang = math.degrees(math.atan2(s * math.sin(math.radians(a)), s * math.cos(math.radians(a))))
        mat('magnet_%d' % a, colour(p), '    mu_r: 1.05\n    jz: 0\n    calc_force: true\n    magnetization: {Br: 1.27, pattern: parallel, angle: %.6f}' % mang)
for name, c in coilc.items():
    ph = 'ABC'.index(name[0]); sgn = 1 if name[1] == '+' else -1
    mat('coil_' + name.replace('+', 'pos').replace('-', 'neg'), c, '    mu_r: 1\n    jz: %.9g' % (sgn * jph[ph]))
open(out + '.yaml', 'w').write('\n'.join(L) + '\n')
# image section for prism_motor_bench: one part per colour (the bottom-left image corner at (-box, box - n dx))
desc = [{'rgb': list(rgb['stator']), 'role': 'stator'}, {'rgb': list(rgb['rotor']), 'role': 'rotor'}]
for p in parts:  # one entry per magnet colour (magnets of one direction share it)
    if p['role'] == 'magnet' and all(d['rgb'] != list(colour(p)) for d in desc):
        desc.append({'rgb': list(colour(p)), 'role': 'magnet', 'ang': int(round(p['ang'])) % 360})
for name, c in coilc.items(): desc.append({'rgb': list(c), 'role': 'coil', 'phase': name})
json.dump({'image': os.path.basename(out) + '.png', 'pixel_mm': dx, 'origin_mm': [-box, box - n * dx], 'air': list(WHITE), 'parts': desc},
          open(out + '.json', 'w'), indent=1)
print('wrote', out, n)
