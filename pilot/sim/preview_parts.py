# Draws every part the generator builds as a 3D picture, so you can check the shapes by eye WITHOUT starting Isaac Sim.
#   needs:  pip install usd-core matplotlib numpy
#   python preview_parts.py        -> preview/named_shapes.png  and  preview/fallback_parts.png
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import brick_geo as geo

OUT = Path(__file__).resolve().parent / "preview"
OUT.mkdir(exist_ok=True)
COLOUR = {"brick": (0.80, 0.10, 0.08), "plate": (0.10, 0.40, 0.80), "other_brick": (0.95, 0.55, 0.10), "other_plate": (0.10, 0.65, 0.55)}


def prim_polys(prim, xf):
    """Triangles/quads of one prim in part coordinates, as lists of 3D points."""
    t = prim.GetTypeName()
    M = np.array(xf.GetLocalToWorldTransform(prim)).T
    P = lambda a: (M[:3, :3] @ np.array(a, float).T).T + M[:3, 3]
    if t == "Cube":
        v = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
        v = P(v)
        faces = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        return [v[list(f)] for f in faces]
    if t == "Cylinder":
        c = UsdGeom.Cylinder(prim)
        r, h, ax = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get(), c.GetAxisAttr().Get()
        a = np.linspace(0, 2 * math.pi, 25)
        def pt(u, v, w):  # u,v in the circle plane, w along the axis
            return {"X": (w, u, v), "Y": (u, w, v), "Z": (u, v, w)}[ax]
        polys = []
        for i in range(24):
            q = [pt(r * math.cos(a[i]), r * math.sin(a[i]), -h / 2), pt(r * math.cos(a[i + 1]), r * math.sin(a[i + 1]), -h / 2),
                 pt(r * math.cos(a[i + 1]), r * math.sin(a[i + 1]), h / 2), pt(r * math.cos(a[i]), r * math.sin(a[i]), h / 2)]
            polys.append(P(q))
        for w in (-h / 2, h / 2):
            polys.append(P([pt(r * math.cos(x), r * math.sin(x), w) for x in a[:-1]]))
        return polys
    if t == "Sphere":
        r = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        polys = []
        for i in range(12):
            for j in range(12):
                u0, u1, v0, v1 = math.pi * i / 12, math.pi * (i + 1) / 12, 2 * math.pi * j / 12, 2 * math.pi * (j + 1) / 12
                q = [(r * math.sin(u) * math.cos(v), r * math.cos(u), r * math.sin(u) * math.sin(v)) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
                polys.append(P(q))
        return polys
    if t == "Mesh":
        m = UsdGeom.Mesh(prim)
        pts, cnt, idx = np.array(m.GetPointsAttr().Get()), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        pts, out, k = P(pts), [], 0
        for c in cnt:
            out.append(pts[list(idx[k:k + c])]); k += c
        return out
    return []


SS = 2  # supersampling for smooth edges
CELL = 360


def render(part, azim=-50, elev=30):
    """Software renderer with a depth buffer (nearest face wins), so studs and holes are always drawn correctly."""
    st = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(st, "Y")
    if "builder" in part:
        part["builder"](st, "/p")
    else:
        geo.build_part(st, "/p", part)
    xf = UsdGeom.XformCache()
    tris, dark = [], []
    for pr in Usd.PrimRange(st.GetPrimAtPath("/p")):
        d = "Hole" in pr.GetName() or "Floor" in pr.GetName() or "Tread" in pr.GetName()
        for poly in prim_polys(pr, xf):
            for k in range(1, len(poly) - 1):  # fan triangulation
                tris.append((poly[0], poly[k], poly[k + 1])); dark.append(d)
    T = np.array(tris)  # (n, 3, 3) points (x, y, z), y up
    az, el = math.radians(azim), math.radians(elev)
    cam = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])  # direction towards the camera
    right = np.cross(-cam, [0, 1, 0]); right /= np.linalg.norm(right)
    up = np.cross(right, -cam)
    sx, sy, dp = T @ right, T @ up, T @ cam
    lo_x, hi_x, lo_y, hi_y = sx.min(), sx.max(), sy.min(), sy.max()
    scale = (CELL * SS * 0.86) / max(hi_x - lo_x, hi_y - lo_y)
    px = (sx - (lo_x + hi_x) / 2) * scale + CELL * SS / 2
    py = CELL * SS / 2 - (sy - (lo_y + hi_y) / 2) * scale
    N = CELL * SS
    img = np.ones((N, N, 3)); zbuf = np.full((N, N), -1e9)
    base = np.array(part["colour"]) if "colour" in part else np.array(COLOUR[part["cls"] if part["cls"].startswith("other") else part["kind"]])
    light = cam + 0.6 * up - 0.5 * right; light /= np.linalg.norm(light)
    for i in range(len(T)):
        a, b, c = T[i]
        n = np.cross(b - a, c - a); ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n /= ln
        if n @ cam < 0:
            n = -n  # double-sided: light the side that faces us
        shade = 0.40 + 0.60 * max(0.0, float(n @ light))
        col = np.array([0.03, 0.03, 0.03]) if dark[i] else np.clip(base * shade, 0, 1)
        X, Y, Z = px[i], py[i], dp[i]
        x0, x1 = int(max(0, np.floor(X.min()))), int(min(N - 1, np.ceil(X.max())))
        y0, y1 = int(max(0, np.floor(Y.min()))), int(min(N - 1, np.ceil(Y.max())))
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        den = (Y[1] - Y[2]) * (X[0] - X[2]) + (X[2] - X[1]) * (Y[0] - Y[2])
        if abs(den) < 1e-9:
            continue
        w0 = ((Y[1] - Y[2]) * (gx - X[2]) + (X[2] - X[1]) * (gy - Y[2])) / den
        w1 = ((Y[2] - Y[0]) * (gx - X[2]) + (X[0] - X[2]) * (gy - Y[2])) / den
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        z = w0 * Z[0] + w1 * Z[1] + w2 * Z[2]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (z > sub + 1e-6)
        sub[win] = z[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = col
    img = img.reshape(CELL, SS, CELL, SS, 3).mean(axis=(1, 3))  # downsample
    return img


def sheet(plist, name, cols, title, azim=-50, elev=30):
    rows = math.ceil(len(plist) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.7, rows * 2.9 + 0.5), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, p in zip(axes.ravel(), plist):
        ax.imshow(render(p, azim, elev))
        fx, fz, h, stud = geo.dims(p)
        label = p["cls"] if p["named"] else f"{p['cls']}\n{p['shape']} {p['w']}x{p['l']}"
        ax.set_title(f"{label}\n{fx * 10:.1f} x {fz * 10:.1f} x {(h + stud) * 10:.1f} mm", fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=100); plt.close(fig)
    print("wrote", OUT / name)


P = geo.parts()
if "--variety" in sys.argv:
    import decoy_geo as dec
    ft = dec.make_floor_textures(OUT / "floor_tex")
    ims = [Image.open(p).resize((180, 180)) for p, _ in ft.values()]
    W = Image.new("RGB", (8 * 185, 2 * 185), "white")
    for k, im in enumerate(ims):
        W.paste(im, ((k % 8) * 185, (k // 8) * 185))
    W.save(OUT / "floor_textures.png")
    items = []
    for kind, cfg in dec.OBJECTS.items():
        items.append({"builder": (lambda st, p, b=cfg[0]: b(st, p)), "colour": (0.75, 0.45, 0.2), "name": kind})
    fig, axes = plt.subplots(3, 5, figsize=(15, 9.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, it in zip(axes.ravel(), items):
        ax.imshow(render(it, -50, 35)); ax.set_title(it["name"], fontsize=10)
    fig.suptitle("Extra decoy objects (no label)", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "objects.png", dpi=80)
    print("wrote floor_textures.png and objects.png")
    sys.exit()
if "--decoys" in sys.argv:
    import decoy_geo as dec
    tex = dec.make_textures(OUT / "decoy_tex")
    items = []
    for group, name, builder in dec.specs(tex):
        col = {"tyre": (0.12, 0.12, 0.12), "sticker": (0.9, 0.9, 0.9), "sheet": (0.9, 0.55, 0.65), "bag": (0.85, 0.85, 0.85),
               "cable": (0.15, 0.15, 0.15), "beam": (0.55, 0.55, 0.6), "axle": (0.25, 0.25, 0.25), "pin": (0.3, 0.3, 0.35)}[group]
        items.append({"builder": builder, "colour": col, "name": name})
    fig, axes = plt.subplots(5, 6, figsize=(16, 14.5))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, it in zip(axes.ravel(), items):
        ax.imshow(render(it, -50, 35)); ax.set_title(it["name"], fontsize=9)
    fig.suptitle("Decoys (no label). Textured stickers and the bag are drawn plain here: see decoy_textures.png", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "decoys.png", dpi=80)
    ims = [Image.open(p).resize((200, 200 if "bag" not in p else 310)) for p in sorted(tex.values())]
    sheet_img = Image.new("RGB", (len(ims) * 210, 320), "white")
    for k, im in enumerate(ims):
        sheet_img.paste(im, (k * 210, 0))
    sheet_img.save(OUT / "decoy_textures.png")
    print("wrote decoys.png and decoy_textures.png")
    sys.exit()
if "--behind" in sys.argv:  # seen from straight behind, slightly above, so the rear face and studs are visible
    sheet([p for p in P if p["named"]], "named_shapes_behind.png", 6, "Named shapes seen from behind", 180, 20)
elif "--back" in sys.argv:  # seen from behind and BELOW: the underside of every part
    sheet([p for p in P if p["named"]], "named_shapes_back.png", 6, "Named shapes seen from below / behind (underside)", 130, -35)
    sheet([p for p in P if not p["named"]], "fallback_parts_back.png", 6, "Fallback parts seen from below / behind (underside)", 130, -35)
else:
    sheet([p for p in P if p["named"]], "named_shapes.png", 6, "Named shapes (red = brick, blue = plate). Each panel is scaled to fit, sizes in mm are in the titles")
    sheet([p for p in P if not p["named"]], "fallback_parts.png", 6, "Fallback parts (orange = other_brick, teal = other_plate; black = holes)")
