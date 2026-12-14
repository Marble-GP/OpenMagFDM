# freecadcmd: the motor cross-section at z = IEEJ_Z (mm) as a polygon section for the prism solver's geometry
# kernel (solver3d/section_geometry.h): every solid's section loops with straight edges and circular arcs kept
# exact (DXF bulge), other curves as fine polylines. Output polygons.json (mm): a box domain of half-width
# IEEJ_BOX and one part per solid in the order of parts.json, with its data (role, phase, ang, z0, z1).
import FreeCAD, Part, json, math, os
bench = os.environ['IEEJ_BENCH']
z = float(os.environ.get('IEEJ_Z', '30'))
box = float(os.environ.get('IEEJ_BOX', '60'))
defl = float(os.environ.get('IEEJ_DEFLECTION', '0.0002'))
shape = Part.Shape(); shape.read(os.path.join(bench, 'motor.step'))
parts = json.load(open(os.path.join(bench, 'parts.json')))
assert len(shape.Solids) == len(parts)
V = FreeCAD.Vector
near = lambda p, q: (p - q).Length < 1e-6

def loop_of(w):
    es = w.OrderedEdges
    if len(es) == 1 and es[0].isClosed() and isinstance(es[0].Curve, Part.Circle):
        c = es[0].Curve
        return 'circle', {'center': [c.Center.x, c.Center.y], 'radius': c.Radius}
    # walk the wire from the end of the first edge that is not shared with the second
    a, b = es[0].Vertexes[0].Point, es[0].Vertexes[-1].Point
    nxt = es[1 % len(es)]
    cur = a if (near(b, nxt.Vertexes[0].Point) or near(b, nxt.Vertexes[-1].Point)) else b
    loop = []
    for e in es:
        p0, p1 = e.Vertexes[0].Point, e.Vertexes[-1].Point
        fwd = near(cur, p0)
        start, end = (p0, p1) if fwd else (p1, p0)
        c = e.Curve
        if isinstance(c, (Part.Line, Part.LineSegment)):
            loop.append([start.x, start.y])
        elif isinstance(c, Part.Circle):
            m = e.valueAt(0.5 * (e.FirstParameter + e.LastParameter))
            o = c.Center
            a0 = math.atan2(start.y - o.y, start.x - o.x)
            ccw = (math.atan2(end.y - o.y, end.x - o.x) - a0) % (2 * math.pi)
            mid = (math.atan2(m.y - o.y, m.x - o.x) - a0) % (2 * math.pi)
            sweep = ccw if mid < ccw else ccw - 2 * math.pi
            loop.append([start.x, start.y, math.tan(sweep / 4)])
        else:
            ps = e.discretize(Deflection=defl)
            if not fwd: ps.reverse()
            loop.extend([p.x, p.y] for p in ps[:-1])
        cur = end
    return 'loop', loop

out = []
for k, s in enumerate(shape.Solids):
    q = dict(parts[k]); q['loops'] = []; q['circles'] = []
    for w in s.slice(V(0, 0, 1), z):
        kind, v = loop_of(w)
        q['loops' if kind == 'loop' else 'circles'].append(v)
    assert q['loops'] or q['circles'], 'solid %d (%s) has no section at z = %g mm' % (k, parts[k].get('role'), z)
    if not q['circles']: del q['circles']
    if not q['loops']: del q['loops']
    out.append(q)
json.dump({'units': 'mm', 'z_mm': z, 'domain': {'box': [-box, -box, box, box]}, 'parts': out},
          open(os.path.join(bench, 'polygons.json'), 'w'))
print('POLYGONS', len(out), 'parts', sum(len(q.get('loops', [])) + len(q.get('circles', [])) for q in out), 'loops')
