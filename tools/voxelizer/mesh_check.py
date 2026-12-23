"""Sanity check and section scan of a MagVoxelizer output directory.

    py mesh_check.py <voxel dir> [--axis x|y|z|all] [--count 12] [--out DIR] [--max-volume-error 0.15]

Writes one contact sheet per axis (evenly spaced sections coloured by solid, air white, with the
section position in mm) and prints a report:

  * per-solid voxel volume against the CAD volume (manifest.json), flagged above --max-volume-error
  * solids without any cell, and solids that are split into several disconnected pieces
  * isolated single cells (a cell none of whose six neighbours shares its solid id)
  * thin features: solids whose thickest run along every axis is below 3 cells
  * air pockets completely enclosed by solids (not connected to the grid boundary)

Exit status is 1 when a check fails, so the script can gate a pipeline. Needs numpy and Pillow;
scipy is used for the connectivity checks when it is installed.
"""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def read_vti(path):
    raw = Path(path).read_bytes()
    start = raw.index(b"<AppendedData")
    marker = raw.index(b"_", start) + 1
    head = raw[:marker].decode("latin1")
    data = raw[marker:]
    extent = list(map(int, re.search(r'WholeExtent="([^"]*)"', head).group(1).split()))
    spacing = list(map(float, re.search(r'Spacing="([^"]*)"', head).group(1).split()))
    origin = list(map(float, re.search(r'Origin="([^"]*)"', head).group(1).split()))
    n = (extent[1], extent[3], extent[5])
    arrays = {}
    for tag in re.finditer(r"<DataArray[^>]*>", head[head.index("<CellData"):]):
        text = tag.group(0)
        name = re.search(r'Name="([^"]*)"', text).group(1)
        if 'type="UInt32"' not in text:
            continue  # the mix_fraction and mix_normal arrays of --subsample are Float32
        offset = int(re.search(r'offset="(\d+)"', text).group(1))
        length = struct.unpack_from("<Q", data, offset)[0]
        arrays[name] = np.frombuffer(data, dtype="<u4", count=length // 4, offset=offset + 8).reshape(n[2], n[1], n[0])
    return n, spacing, origin, arrays


def palette(count):
    rng = np.random.default_rng(7)
    colours = np.zeros((count + 1, 3), np.uint8)
    colours[0] = (255, 255, 255)
    for i in range(1, count + 1):
        hue = (i * 0.61803398875) % 1.0
        h = hue * 6
        c = 0.75
        x = c * (1 - abs(h % 2 - 1))
        r, g, b = [(c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)][int(h) % 6]
        m = 0.2 + 0.1 * rng.random()
        colours[i] = [min(255, int(255 * (v + m))) for v in (r, g, b)]
    return colours


def sections(solid, axis, count):
    size = solid.shape[2 - axis]
    picks = sorted(set(int(round(v)) for v in np.linspace(0, size - 1, count)))
    for k in picks:
        yield k, (solid[k, :, :] if axis == 2 else solid[:, k, :] if axis == 1 else solid[:, :, k])


def contact_sheet(solid, spacing, origin, axis, count, colours, path, cell_px=None):
    picks = list(sections(solid, axis, count))
    h, w = picks[0][1].shape
    scale = max(1, min(4, 360 // max(h, w))) if cell_px is None else cell_px
    columns = min(4, len(picks))
    rows = (len(picks) + columns - 1) // columns
    label = 14
    sheet = Image.new("RGB", (columns * (w * scale + 4), rows * (h * scale + label + 4)), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for index, (k, plane) in enumerate(picks):
        image = Image.fromarray(colours[plane[::-1]]).resize((w * scale, h * scale), Image.NEAREST)  # y up
        x0 = (index % columns) * (w * scale + 4) + 2
        y0 = (index // columns) * (h * scale + label + 4) + 2
        sheet.paste(image, (x0, y0 + label))
        position = (origin[axis] + (k + 0.5) * spacing[axis]) * 1e3
        draw.text((x0 + 2, y0), "%s = %.2f mm (index %d)" % ("xyz"[axis], position, k), fill=(255, 255, 255))
    sheet.save(path)
    return len(picks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory")
    parser.add_argument("--axis", default="all", choices=["x", "y", "z", "all"])
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--out", default=None)
    parser.add_argument("--max-volume-error", type=float, default=0.15)
    args = parser.parse_args()
    root = Path(args.directory)
    out = Path(args.out) if args.out else root / "mesh_check"
    out.mkdir(parents=True, exist_ok=True)
    n, spacing, origin, arrays = read_vti(root / "model.vti")
    solid = arrays["solid_id"]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    ids = int(solid.max())
    colours = palette(ids)
    failures = []
    print("grid %d x %d x %d, spacing %.4g x %.4g x %.4g mm, %d solids" % (
        n[0], n[1], n[2], spacing[0] * 1e3, spacing[1] * 1e3, spacing[2] * 1e3, len(manifest["solids"])))

    axes = "xyz" if args.axis == "all" else args.axis
    for a in axes:
        axis = "xyz".index(a)
        path = out / ("sections_%s.png" % a)
        pages = contact_sheet(solid, spacing, origin, axis, args.count, colours, path)
        print("wrote %s (%d sections)" % (path, pages))

    cell_volume = spacing[0] * spacing[1] * spacing[2]
    print("\nper-solid volume (voxel vs CAD), flagged solids only:")
    errors = []
    for entry in manifest["solids"]:
        sid = entry["solid_id"]
        cells = int((solid == sid).sum())
        cad = entry["cad_volume_m3"]
        error = (cells * cell_volume - cad) / cad if cad else float("nan")
        flag = ""
        if cells == 0:
            flag = "NO CELLS"
            failures.append("solid %d has no cells" % sid)
        else:
            errors.append(error)
            if abs(error) > args.max_volume_error:
                lo, hi = np.array(entry["bounds_m"]["min"]), np.array(entry["bounds_m"]["max"])
                lo_box = np.array(origin)
                hi_box = lo_box + np.array(n) * np.array(spacing)
                if (lo < lo_box - 1e-9).any() or (hi > hi_box + 1e-9).any():
                    flag = "clipped by the grid box"      # a solid cut by --bounds-mm loses volume legitimately
                else:
                    flag = "volume error above %.0f%%" % (100 * args.max_volume_error)
                    failures.append("solid %d volume error %.1f%%" % (sid, 100 * error))
        if flag:
            print("  solid %3d: %9d cells, error %+6.1f%%  %s" % (sid, cells, 100 * error, flag))
    if errors:
        print("  all solids: error median %+.2f%%, min %+.1f%%, max %+.1f%% (%d solids)" % (
            100 * np.median(errors), 100 * min(errors), 100 * max(errors), len(errors)))

    # Isolated cells: no face neighbour with the same solid id.
    same = np.zeros(solid.shape, bool)
    for axis in range(3):
        a = np.moveaxis(solid, axis, 0)
        eq = a[1:] == a[:-1]
        s = np.moveaxis(same, axis, 0)
        s[1:] |= eq
        s[:-1] |= eq
    isolated = (~same) & (solid > 0)
    print("\nisolated single cells (solid, no same-id face neighbour): %d" % isolated.sum())
    if isolated.sum():
        failures.append("%d isolated cells" % isolated.sum())

    # Thin features: thickest run of cells along each axis (any solid cell).
    print("thin features (a solid whose thickest run is below 3 cells along every axis):")
    thin = []
    for sid in range(1, ids + 1):
        mask = solid == sid
        if not mask.any():
            continue
        best = 0
        for axis in range(3):
            a = np.moveaxis(mask, axis, 0)
            run = np.zeros(a.shape[1:], int)
            top = np.zeros(a.shape[1:], int)
            for plane in a:
                run = np.where(plane, run + 1, 0)
                top = np.maximum(top, run)
            best = max(best, int(top.max()))
        if best < 3:
            thin.append((sid, best))
    for sid, best in thin:
        print("  solid %d: thickest run %d cell(s)" % (sid, best))
    if not thin:
        print("  none")

    try:
        from scipy import ndimage
        print("connectivity:")
        for sid in range(1, ids + 1):
            mask = solid == sid
            if not mask.any():
                continue
            _, pieces = ndimage.label(mask)
            if pieces > 1:
                print("  solid %d is split into %d disconnected pieces" % (sid, pieces))
                failures.append("solid %d split into %d pieces" % (sid, pieces))
        air, pieces = ndimage.label(solid == 0)
        boundary = set(np.unique(np.concatenate([
            air[0].ravel(), air[-1].ravel(), air[:, 0].ravel(), air[:, -1].ravel(),
            air[:, :, 0].ravel(), air[:, :, -1].ravel()])))
        enclosed = [i for i in range(1, pieces + 1) if i not in boundary]
        print("  enclosed air pockets: %d%s" % (len(enclosed), "" if not enclosed else
              " (cells: %s)" % ", ".join(str(int((air == i).sum())) for i in enclosed[:8])))
    except ImportError:
        print("connectivity checks skipped (scipy not installed)")

    print("\n" + ("FAIL: " + "; ".join(failures) if failures else "OK"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
