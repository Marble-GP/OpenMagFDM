"""End-to-end CLI and independent VTK XML/binary format checks (standard library only)."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


exe, fixture_exe, root = sys.argv[1:]
root = Path(root)
root.mkdir(parents=True, exist_ok=True)
# Each run has fresh outputs. Never remove another run's files.
work = Path(tempfile.mkdtemp(prefix="run_", dir=root))


def run(*args, ok=True):
    p = subprocess.run([exe, *map(str, args)], capture_output=True, encoding="utf-8", errors="replace")
    if (p.returncode == 0) != ok:
        raise AssertionError(f"{args}: exit {p.returncode}\n{p.stdout}\n{p.stderr}")
    return p


def vtk(path):
    raw = path.read_bytes()
    marker = b'<AppendedData encoding="raw">\n_'
    head, data = raw.split(marker, 1)
    tree = ET.fromstring(head + b"</VTKFile>")
    assert tree.attrib["byte_order"] == "LittleEndian"
    assert tree.attrib["header_type"] == "UInt64"
    arrays = {}
    ranges = []
    for item in tree.iter("DataArray"):
        start = int(item.attrib["offset"])
        size = struct.unpack_from("<Q", data, start)[0]
        fmt = {"UInt32": "I", "Int64": "q", "Float64": "d", "Float32": "f"}[item.attrib["type"]]
        unit = struct.calcsize(fmt)
        assert size % unit == 0
        arrays[item.attrib["Name"]] = struct.unpack_from("<" + fmt * (size // unit), data, start + 8)
        ranges.append((start, start + 8 + size))
    ranges.sort()
    assert ranges[0][0] == 0
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))
    assert data[ranges[-1][1]:] == b"\n</AppendedData>\n</VTKFile>\n"
    return tree, arrays


subprocess.run([fixture_exe, str(work)], check=True, capture_output=True)
box = work / "box.step"
inspect = json.loads(run("--input", box, "--inspect").stdout)
assert inspect["bounds_m"]["max"] == [0.002, 0.003, 0.004]
assert inspect["solids"][0]["solid_id"] == 1
out = work / "box_output"
run("--input", box, "--output", out, "--pitch-mm", 1)
manifest = json.loads((out / "manifest.json").read_text())
assert manifest["dimensions_cells"] == [4, 5, 6]
assert manifest["occupied_cells"] == 24 and manifest["surface_faces"] == 52
assert abs(manifest["solids"][0]["relative_volume_error"]) < 1e-12
tree, arrays = vtk(out / "model.vti")
image = tree.find("ImageData")
assert image.attrib["WholeExtent"] == "0 4 0 5 0 6"
assert list(map(float, image.attrib["Origin"].split())) == [-.001] * 3
assert len(arrays["material_id"]) == 120
assert arrays["solid_id"] == arrays["material_id"]
for z in range(6):
    for y in range(5):
        for x in range(4):
            expected = int(1 <= x < 3 and 1 <= y < 4 and 1 <= z < 5)
            assert arrays["material_id"][x + 4 * (y + 5*z)] == expected

tree, mesh = vtk(out / "surface.vtp")
assert int(tree.find("PolyData/Piece").attrib["NumberOfPolys"]) == 52
assert mesh["offsets"] == tuple(range(4, 209, 4))
assert mesh["connectivity"] == tuple(range(208))
assert set(mesh["material_id"]) == {1}
# Normals must point away from the box center. No triangle approximation.
points = list(zip(*[iter(mesh["Points"])] * 3))
for i in range(0, len(points), 4):
    a, b, c, d = points[i:i+4]
    u = [b[j]-a[j] for j in range(3)]
    v = [c[j]-a[j] for j in range(3)]
    normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
    center = [(a[j]+b[j]+c[j]+d[j])/4 for j in range(3)]
    assert sum(normal[j] * (center[j] - [.001,.0015,.002][j]) for j in range(3)) > 0

# Explicit grid box: replaces model bounds + padding, solids are clipped to it.
boxed = work / "boxed"
run("--input", box, "--output", boxed, "--pitch-mm", 1, "--bounds-mm", -1, -1, -1, 3, 4, 5, "--no-surface")
bm = json.loads((boxed / "manifest.json").read_text())
assert bm["dimensions_cells"] == [4, 5, 6] and bm["occupied_cells"] == 24
assert bm["origin_m"] == [-0.001, -0.001, -0.001], bm["origin_m"]
clipped = work / "clipped"
run("--input", box, "--output", clipped, "--pitch-mm", 1, "--bounds-mm", 0, 0, 0, 2, 3, 2, "--no-surface")
cm = json.loads((clipped / "manifest.json").read_text())
assert cm["dimensions_cells"] == [2, 3, 2] and cm["occupied_cells"] == 12
for bad in (("--bounds-mm", 0, 0, 0, 2.5, 3, 2),             # not a whole number of cells
            ("--bounds-mm", 0, 0, 0, 2, 3),                 # missing value
            ("--bounds-mm", 2, 0, 0, 0, 3, 2),              # max <= min
            ("--bounds-mm", 0, 0, 0, 2, 3, 2, "--padding", 1)):
    run("--input", box, "--output", work / "bounds_bad", "--pitch-mm", 1, *bad, ok=False)
    assert not (work / "bounds_bad").exists()

# Partial volumes: the box (x 0..2 mm) on a grid shifted by half a cell in x cuts the two
# x-end cell layers in half; centres on the faces classify as the solid (ON).
mixed = work / "mixed"
run("--input", box, "--output", mixed, "--pitch-mm", 1, "--bounds-mm", -1.5, -1, -1, 3.5, 4, 5, "--no-surface",
    "--subsample", 4, 4, 4)
mm = json.loads((mixed / "manifest.json").read_text())
assert mm["dimensions_cells"] == [5, 5, 6], mm["dimensions_cells"]
assert mm["partial_volumes"]["mixed_cells"] == 24, mm["partial_volumes"]
_, ma = vtk(mixed / "model.vti")
nx, ny = 5, 5
def at(name, x, y, z, comps=1):
    i = x + nx * (y + ny * z)
    return ma[name][i * comps:(i + 1) * comps]
for x, sign in ((1, -1.0), (3, 1.0)):
    for y in range(1, 4):
        for z in range(1, 5):
            assert at("solid_id", x, y, z) == (1,)
            assert at("mix_solid_id", x, y, z) == (0,)
            assert abs(at("mix_fraction", x, y, z)[0] - 0.5) < 1e-6
            n = at("mix_normal", x, y, z, 3)
            assert abs(n[0] - sign) < 1e-6 and abs(n[1]) < 1e-6 and abs(n[2]) < 1e-6, n
assert at("mix_fraction", 2, 2, 2) == (0.0,)   # interior cell: no second material
run("--input", box, "--inspect", "--subsample", 2, 2, 2, ok=False)
run("--input", box, "--output", work / "sub_bad", "--pitch-mm", 1, "--subsample", 0, 2, 2, ok=False)
assert not (work / "sub_bad").exists()

# Existing outputs are immutable, including on failure.
before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
run("--input", box, "--output", out, "--pitch-mm", 1, ok=False)
after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
assert before == after

material_map = work / "materials.json"
material_map.write_text('{"solid_material_ids":[17,4294967295]}')
mapped = work / "mapped"
run("--input", work / "assembly.step", "--output", mapped,
    "--pitch-mm", 1, "--material-map", material_map, "--no-surface")
_, ids = vtk(mapped / "model.vti")
assert set(ids["material_id"]) == {0, 17, 4294967295}
assert set(ids["solid_id"]) == {0, 1, 2}
assert not (mapped / "surface.vtp").exists()

# Sections: polygon section JSON in millimetres for the 3D section mesher, written to a new file.
section = work / "box_section.json"
p = run("--input", box, "--section-z", 2, "--output", section)
sj = json.loads(section.read_text())
assert sj["schema"] == "openmagfdm.section/1" and sj["units"] == "mm" and sj["z_mm"] == 2
[part] = sj["parts"]
loop = part["loops"][0]
assert len(part["loops"]) == 1 and "circles" not in part and len(loop) == 4 and all(len(v) == 2 for v in loop)
assert abs(abs(0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(loop, loop[1:] + loop[:1]))) - 6) < 1e-9
assert part["solid_id"] == 1 and part["z_range_mm"][0] < 1e-6 and abs(part["z_range_mm"][1] - 4) < 1e-6
assert "1 parts, 1 loops" in p.stdout, p.stdout
before = section.read_bytes()
run("--input", box, "--section-z", 3, "--output", section, ok=False)
assert section.read_bytes() == before
part_data = work / "part_data.json"
part_data.write_text('[{"role": "stator", "phase": "A+"}, {"role": "coil"}]')
assembly_section = work / "assembly_section.json"
run("--input", work / "assembly.step", "--section-z", .5, "--section-box", -1, -1, 6, 3, "--part-data", part_data,
    "--material-map", material_map, "--output", assembly_section)
aj = json.loads(assembly_section.read_text())
assert aj["domain"]["box"] == [-1, -1, 6, 3]
assert [q["role"] for q in aj["parts"]] == ["stator", "coil"] and aj["parts"][0]["phase"] == "A+"
assert [q["material_id"] for q in aj["parts"]] == [17, 4294967295]
for i, args in enumerate([("--section-z", 9),                                # above the box
                          ("--section-z", 0),                                # on its bottom face
                          ("--section-z", "nan"),
                          ("--section-z", 2, "--pitch-mm", 1),
                          ("--section-z", 2, "--inspect"),
                          ("--section-box", 0, 0, 1, 1),                     # without --section-z
                          ("--section-z", 2, "--section-box", 1, 1, 1, 2),   # empty box
                          ("--section-z", 2, "--section-deflection", 0),
                          ("--section-z", 2, "--part-data", part_data),      # two objects, one solid
                          ("--section-z", 2, "--part-data", work / "missing.json")]):
    target = work / f"section_bad_{i}.json"
    run("--input", box, "--output", target, *args, ok=False)
    assert not target.exists()
run("--input", box, "--section-z", 2, ok=False)  # --output is required

# STL: closed shells as solids (--inspect, --section-z only), section chords fitted with lines and arcs.
mesh_box = work / "box_mesh.stl"
mi = json.loads(run("--input", mesh_box, "--inspect").stdout)
assert mi["source_format"] == "stl" and len(mi["solids"]) == 1
assert abs(mi["solids"][0]["cad_volume_m3"] - 24e-9) < 1e-18 and mi["bounds_m"]["max"] == [0.002, 0.003, 0.004]
scaled = json.loads(run("--input", work / "box_mesh_m.stl", "--inspect", "--stl-unit-mm", 1000).stdout)
assert all(abs(a - b) < 1e-9 for a, b in zip(scaled["bounds_m"]["max"], [0.002, 0.003, 0.004]))
two_section = work / "two_boxes_section.json"
p = run("--input", work / "two_boxes.stl", "--section-z", .5, "--part-data", part_data, "--section-fit-tol", 1e-4,
        "--section-corner-deg", 30, "--output", two_section)
tj = json.loads(two_section.read_text())
assert [q["role"] for q in tj["parts"]] == ["stator", "coil"] and all(len(q["loops"][0]) == 4 for q in tj["parts"])
assert "2 parts, 2 loops" in p.stdout, p.stdout
for i, args in enumerate([(mesh_box, "--output", work / "stl_grid", "--pitch-mm", 1),       # no voxels from STL
                          (mesh_box, "--section-z", 2, "--section-deflection", 1e-3),        # STEP option
                          (box, "--section-z", 2, "--section-fit-tol", 1e-4),                # STL options
                          (box, "--section-z", 2, "--stl-unit-mm", 1),
                          (mesh_box, "--section-z", 2, "--section-corner-deg", 0),
                          (mesh_box, "--section-z", 4),                                      # on the top face
                          (work / "box_open.stl", "--section-z", 2)]):                       # not closed
    target = work / f"stl_bad_{i}.json"
    run("--input", *args[:1], *(["--output", target] if "--output" not in args else []), *args[1:], ok=False)
    assert not target.exists() and not (work / "stl_grid").exists()

# Non-ASCII and space-containing Windows paths.
unicode_input = work / "\u65e5\u672c\u8a9e model.step"
shutil.copyfile(box, unicode_input)
run("--input", unicode_input, "--output", work / "\u683c\u5b50 output", "--pitch-mm", 1)

invalid_args = [
    ("--pitch-mm", "0"), ("--pitch-mm", "-1"), ("--pitch-mm", "nan"),
    ("--pitch-mm", "inf"), ("--pitch-mm", "1x"), ("--pitch-mm", "1e-300"),
    ("--pitch-mm", "1", "--padding", "-1"),
    ("--pitch-mm", "1", "--padding", "18446744073709551615"),
    ("--pitch-mm", "1", "--max-cells", "10"),
    ("--pitch-mm", "1", "--max-cells", "0"),
    ("--pitch-mm", "1", "--max-surface-faces", "1"),
    ("--pitch-mm", "1", "--spacing-mm", "1", "1", "1"),
    ("--pitch-mm", "1", "--unknown"),
    ("--pitch-mm", "1", "--padding", "1", "--padding", "2"),
    ("--pitch-mm",),
]
for i, args in enumerate(invalid_args):
    target = work / f"bad_{i}"
    run("--input", box, "--output", target, *args, ok=False)
    assert not target.exists()
for name in ["sheet.step", "mixed.step", "overlap.step", "missing.step"]:
    run("--input", work / name, "--output", work / (name + "_bad"), "--pitch-mm", 1, ok=False)
for i, content in enumerate([
    '{"solid_material_ids":[0]}', '{"solid_material_ids":[1.0]}',
    '{"solid_material_ids":[4294967296]}', '{"solid_material_ids":[-1]}',
    '{"solid_material_ids":[true]}', '{"solid_material_ids":["1"]}',
    '{"solid_material_ids":[1,2]}', '{"wrong":[1]}', 'invalid json',
]):
    material_map.write_text(content)
    run("--input", box, "--inspect", "--material-map", material_map, ok=False)
bad = work / "broken.step"
bad.write_text("this is not STEP")
run("--input", bad, "--inspect", ok=False)
stl = work / "box.stl"
stl.write_text("solid box\nendsolid box\n")
run("--input", stl, "--inspect", ok=False)
print(f"CLI, binary formats, surface normals, IDs, sections, STL, Unicode, and rejection checks passed: {work}")
