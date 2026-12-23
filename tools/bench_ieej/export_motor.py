# FreeCAD (freecadcmd) script: export the IEEJ-D motor assembly as one STEP with a fixed solid
# order, plus parts.json (role, angle, radius, z-range, coil phase) for motor_bench / make2d.py.
#
#   set IEEJ_SRC=<path to A03_IEEJ_Dmotor_assy.FCStd>   set IEEJ_OUT=<output directory>
#   freecadcmd -c "exec(open(r'export_motor.py').read())"
#
# Solids are told apart by volume (stator core, rotor core, 4 magnets, 48 coil halves). The coil
# phases follow the winding of the IEEJ-D section image: 24 slots, two coil halves per slot, groups
# of four halves (two slots) in the order A-, C+, B-, A+, C-, B+ every 30 degrees from -2.3 degrees.
import FreeCAD, Part, os, math, json
src, out = os.environ["IEEJ_SRC"], os.environ["IEEJ_OUT"]
doc = FreeCAD.openDocument(src)
asm = [o for o in doc.Objects if o.TypeId == "Assembly::AssemblyObject"][0]
parts = []
for s in asm.Shape.Solids:
    v = s.Volume; c = s.CenterOfMass; bb = s.BoundBox
    role = ("stator" if v > 3e5 else "rotor" if v > 1e5 else "magnet" if 2500 < v < 3200
            else "coil" if 1900 < v < 2300 else "other")
    parts.append(dict(role=role, vol=v, ang=math.degrees(math.atan2(c.y, c.x)) % 360.0,
                      r=math.hypot(c.x, c.y), z0=bb.ZMin, z1=bb.ZMax, shape=s))
order = {"stator": 0, "rotor": 1, "magnet": 2, "coil": 3, "other": 4}
parts.sort(key=lambda p: (order[p["role"]], round(p["ang"], 3)))
sequence = ["A-", "C+", "B-", "A+", "C-", "B+"]
for p in parts:
    if p["role"] == "coil":
        p["phase"] = sequence[int(((p["ang"] + 2.3) % 360.0) // 30.0) % 6]
comp = Part.makeCompound([Part.Shape(p["shape"].copy()) for p in parts])
comp.exportStep(os.path.join(out, "motor.step"))
json.dump([{k: v for k, v in p.items() if k != "shape"} for p in parts],
          open(os.path.join(out, "parts.json"), "w"), indent=1)
print("EXPORTED", len(parts), {r: sum(1 for p in parts if p["role"] == r) for r in order})
