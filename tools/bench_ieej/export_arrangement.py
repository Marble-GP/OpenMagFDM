# freecadcmd: planar arrangement of the motor cross-section at z = IEEJ_Z (mm) for the prism mesher.
# Every part's section face, the air box and the air-gap annulus are split against each other
# (generalFuse), so a boundary shared by two parts is one edge. Output (mm):
#   vertices [[x, y]], edges [{v: [a, b], points: [[x, y], ...]}] (fine polyline incl. ends),
#   faces [{role, part, sample: [x, y], area}] with role stator|rotor|magnet|coil|air|band.
import FreeCAD, Part, json, math, os
bench = os.environ['IEEJ_BENCH']
z = float(os.environ.get('IEEJ_Z', '30'))
box = float(os.environ.get('IEEJ_BOX', '60'))
r1, r2 = (float(v) for v in os.environ.get('IEEJ_BAND', '27.5,28.0').split(','))
defl = float(os.environ.get('IEEJ_DEFLECTION', '0.001'))
shape = Part.Shape(); shape.read(os.path.join(bench, 'motor.step'))
parts = json.load(open(os.path.join(bench, 'parts.json')))
assert len(shape.Solids) == len(parts)
V = FreeCAD.Vector
args, owner = [], []
for k, s in enumerate(shape.Solids):
    wires = s.slice(V(0, 0, 1), z)
    f = Part.makeFace(wires, 'Part::FaceMakerBullseye')
    f.translate(V(0, 0, -z))
    args.append(f); owner.append(k)
sq = Part.makePolygon([V(-box, -box, 0), V(box, -box, 0), V(box, box, 0), V(-box, box, 0), V(-box, -box, 0)])
args.append(Part.Face(sq)); owner.append('air')
disc = lambda r: Part.Face(Part.Wire(Part.Circle(V(0, 0, 0), V(0, 0, 1), r).toShape()))
ann = disc(r2).cut(disc(r1))
args.append(ann.Faces[0]); owner.append('band')
pieces, mapping = args[0].generalFuse(args[1:], 1e-7)
faces = pieces.Faces
def key(sh): return sh.hashCode()
# result face -> owners
fown = {key(f): [] for f in faces}
for i, imgs in enumerate(mapping):
    for f in imgs:
        if f.ShapeType == 'Face' and key(f) in fown: fown[key(f)].append(owner[i])
verts = pieces.Vertexes
vid = {key(v): i for i, v in enumerate(verts)}
edges = []
for e in pieces.Edges:
    pts = e.discretize(Deflection=defl)
    a, b = vid[key(e.Vertexes[0])], vid[key(e.Vertexes[-1])]
    # discretize follows the curve parameter; orient the polyline from vertex a
    pa = verts[a].Point
    if (pts[0] - pa).Length > (pts[-1] - pa).Length: pts.reverse()
    edges.append({'v': [a, b], 'points': [[p.x, p.y] for p in pts]})
out_faces = []
for f in faces:
    own = fown[key(f)]
    parts_here = [o for o in own if isinstance(o, int)]
    if len(parts_here) > 1: raise SystemExit('overlapping parts %s' % parts_here)
    if parts_here:
        k = parts_here[0]; role = parts[k]['role']
    else:
        k = -1; role = 'band' if 'band' in own else 'air'
    mesh = f.tessellate(0.05)
    best, sample = -1, None
    for t in mesh[1]:
        p0, p1, p2 = (mesh[0][i] for i in t)
        a = abs((p1 - p0).cross(p2 - p0).z) / 2
        if a > best: best, sample = a, (p0 + p1 + p2) / 3
    out_faces.append({'role': role, 'part': k, 'sample': [sample.x, sample.y], 'area': f.Area})
json.dump({'z_mm': z, 'box_mm': box, 'band_mm': [r1, r2], 'vertices': [[v.X, v.Y] for v in verts],
           'edges': edges, 'faces': out_faces, 'parts': parts},
          open(os.path.join(bench, 'arrangement.json'), 'w'))
print('ARRANGEMENT', len(verts), 'vertices', len(edges), 'edges', len(out_faces), 'faces',
      {r: sum(1 for f in out_faces if f['role'] == r) for r in ('stator', 'rotor', 'magnet', 'coil', 'air', 'band')})
