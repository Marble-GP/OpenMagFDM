# freecadcmd: slice motor.step at z = Z (mm) and write each part's section loops as polylines (mm).
import FreeCAD, Part, json, math, os
bench = os.environ["IEEJ_BENCH"]
z = float(os.environ.get('IEEJ_Z', '30'))
defl = float(os.environ.get('IEEJ_DEFLECTION', '0.002'))
shape = Part.Shape(); shape.read(os.path.join(bench, 'motor.step'))
parts = json.load(open(os.path.join(bench, 'parts.json')))
solids = shape.Solids
assert len(solids) == len(parts), (len(solids), len(parts))
out = []
for k, (s, p) in enumerate(zip(solids, parts)):
    loops = []
    for w in s.slice(FreeCAD.Vector(0, 0, 1), z):
        pts = w.discretize(Deflection=defl)
        loops.append([[v.x, v.y] for v in pts])
    q = {kk: vv for kk, vv in p.items()}
    q['loops'] = loops
    out.append(q)
json.dump({'z_mm': z, 'deflection_mm': defl, 'parts': out}, open(os.path.join(bench, 'section.json'), 'w'))
print('SECTION', len(out), sum(len(q['loops']) for q in out))
