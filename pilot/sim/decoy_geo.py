# Builds the DECOY objects for the generator: things that are NOT bricks or plates and must get NO label, so the model learns to
# ignore them: tyres and wheels, stickers / barcodes, sheets of paper, a shopping bag with straps, cables, Technic beams, axles, pins.
# Pure USD (pxr) + numpy + PIL, so it can be previewed without Isaac Sim.  Units: 1 USD unit = 1 cm.
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

import brick_geo as geo


# ------------------------------------------------------------------ small helpers
def _mesh(stage, path, pts, counts, idx, st=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts]))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx))
    m.GetDoubleSidedAttr().Set(True)
    if st is not None:  # texture coordinates, one (u, v) per point
        pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        pv.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in st]))
    return m


def _bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _rbox(stage, path, size, at, ry=0.0):
    """A box turned about the vertical axis (used for tread blocks and spokes)."""
    c = UsdGeom.Cube.Define(stage, path)
    c.GetSizeAttr().Set(1.0)
    x = UsdGeom.Xformable(c.GetPrim())
    x.AddTranslateOp().Set(Gf.Vec3d(*at))
    x.AddRotateYOp().Set(float(ry))
    x.AddScaleOp().Set(Gf.Vec3f(*size))
    return c


def _torus(stage, path, R, r, yscale, seg=28, ring=12):
    """A ring (tyre): main radius R, tube radius r, squashed in height by yscale. Axis = Y."""
    pts = []
    for i in range(seg):
        u = 2 * math.pi * i / seg
        for j in range(ring):
            v = 2 * math.pi * j / ring
            rad = R + r * math.cos(v)
            pts.append((rad * math.cos(u), r * yscale * math.sin(v), rad * math.sin(u)))
    counts, idx = [], []
    for i in range(seg):
        i2 = (i + 1) % seg
        for j in range(ring):
            j2 = (j + 1) % ring
            counts.append(4)
            idx += [i * ring + j, i2 * ring + j, i2 * ring + j2, i * ring + j2]
    return _mesh(stage, path, pts, counts, idx)


def _sweep(stage, path, pts, rad, ref, sides=8):
    """A round tube following the polyline `pts` (cables, straps). `ref` is any direction not parallel to the path."""
    pts = [np.array(p, float) for p in pts]
    ref = np.array(ref, float)
    n = len(pts)
    ring_pts = []
    for k, p in enumerate(pts):
        t = pts[min(n - 1, k + 1)] - pts[max(0, k - 1)]
        t /= np.linalg.norm(t)
        nrm = np.cross(t, ref)
        nrm /= np.linalg.norm(nrm)
        bn = np.cross(t, nrm)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            ring_pts.append(p + rad * (math.cos(a) * nrm + math.sin(a) * bn))
    counts, idx = [], []
    for k in range(n - 1):
        for s in range(sides):
            s2 = (s + 1) % sides
            counts.append(4)
            idx += [k * sides + s, k * sides + s2, (k + 1) * sides + s2, (k + 1) * sides + s]
    return _mesh(stage, path, ring_pts, counts, idx)


def textured_material(stage, path, tex_file, rough=0.6, uv_scale=None):
    """A material whose colour comes from a picture file. uv_scale = how many times the picture repeats over the (0..1) surface."""
    mat = UsdShade.Material.Define(stage, path)
    pbr = UsdShade.Shader.Define(stage, path + "/Shader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    st = UsdShade.Shader.Define(stage, path + "/St")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    st.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    src = st
    if uv_scale:
        tr = UsdShade.Shader.Define(stage, path + "/Scale")
        tr.CreateIdAttr("UsdTransform2d")
        tr.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        tr.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(float(uv_scale), float(uv_scale)))
        tr.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        src = tr
    wrap = "repeat" if uv_scale else "clamp"
    tex = UsdShade.Shader.Define(stage, path + "/Tex")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_file)))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(src.ConnectableAPI(), "result")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set(wrap)
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


# ------------------------------------------------------------------ textures drawn with PIL (no outside images needed)
def _text_rows(d, rng, x0, y0, x1, rows, row_h=9, gap=7, ink=(35, 35, 35)):
    y = y0
    for _ in range(rows):
        x = x0
        while x < x1 - 10:
            w = rng.randint(6, 28)
            d.rectangle([x, y, min(x1, x + w), y + row_h], fill=ink)
            x += w + rng.randint(4, 10)
        y += row_h + gap


def _barcode(d, rng, x0, y0, x1, y1):
    x, on = x0, True
    while x < x1:
        w = rng.choice([2, 3, 4, 6])
        if on:
            d.rectangle([x, y0, x + w, y1], fill=(15, 15, 15))
        x += w
        on = not on


def make_textures(outdir):
    """Writes the PNG files once and returns {name: path}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = {}

    def save(name, im):
        p = outdir / f"{name}.png"
        im.save(p)
        out[name] = str(p)

    for i, bg in enumerate([(245, 245, 245), (205, 225, 245), (250, 245, 200)]):  # barcode labels
        rng = random.Random(10 + i)
        im = Image.new("RGB", (256, 256), bg)
        d = ImageDraw.Draw(im)
        _text_rows(d, rng, 14, 14, 242, 4)
        _barcode(d, rng, 24, 120, 232, 230)
        save(f"barcode_{i}", im)
    for i, bg in enumerate([(240, 240, 240), (215, 215, 215)]):  # printed text labels
        rng = random.Random(20 + i)
        im = Image.new("RGB", (256, 256), bg)
        _text_rows(ImageDraw.Draw(im), rng, 12, 12, 244, 10, row_h=10, gap=8)
        save(f"text_{i}", im)
    for i, bg in enumerate([(200, 40, 40), (30, 90, 190)]):  # coloured logo stickers
        rng = random.Random(30 + i)
        im = Image.new("RGB", (256, 256), bg)
        d = ImageDraw.Draw(im)
        d.ellipse([60, 30, 196, 166], fill=(245, 245, 245))
        _text_rows(d, rng, 30, 190, 226, 3, ink=(245, 245, 245))
        save(f"logo_{i}", im)
    rng = random.Random(40)  # a plain pale label with a thin border
    im = Image.new("RGB", (256, 256), (200, 235, 210))
    ImageDraw.Draw(im).rectangle([6, 6, 249, 249], outline=(60, 120, 80), width=4)
    save("plain_0", im)
    rng = random.Random(50)  # shopping bag: white woven look, dark print block in the lower half, coloured band
    a = np.full((400, 256, 3), 238, np.uint8)
    a[::3] = 228
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    _text_rows(d, rng, 30, 200, 226, 3, row_h=34, gap=14, ink=(25, 25, 25))
    d.rectangle([0, 360, 256, 400], fill=(30, 30, 30))
    save("bag", im)
    return out


# ------------------------------------------------------------------ the builders: each returns {"prim", "shaders", "dims"}
def build_tyre(stage, path, hub):
    """A tyre (outer diameter 1 unit; the generator scales it to 2-3.5 cm). hub=True: wide tyre with a grey wheel hub, else a thin tyre ring."""
    root = UsdGeom.Xform.Define(stage, path)
    R, r, ys = (0.30, 0.20, 1.2) if hub else (0.34, 0.16, 0.8)
    _torus(stage, f"{path}/Tyre", R, r, ys)
    tmat, tsh = geo.make_material(stage, f"{path}/TyreMat", (0.05, 0.05, 0.05), 0.85)
    _bind(root.GetPrim(), tmat)
    n, hgt = 18, r * ys * 1.5
    for k in range(n):  # tread blocks around the outside
        a = 2 * math.pi * k / n
        _rbox(stage, f"{path}/Tread_{k}", (0.05, hgt, 0.10), (0.49 * math.cos(a), 0, 0.49 * math.sin(a)), -math.degrees(a))
    shaders = {"tyre": tsh}
    if hub:
        hubx = UsdGeom.Xform.Define(stage, f"{path}/Hub")
        hmat, hsh = geo.make_material(stage, f"{path}/HubMat", (0.5, 0.5, 0.5), 0.4)
        _bind(hubx.GetPrim(), hmat)
        geo._tube_mesh(stage, f"{path}/Hub/Wall", 0.30, 0.25, -0.12, 0.12)  # the rim
        geo._cyl(stage, f"{path}/Hub/Floor", 0.25, 0.03, (0, -0.05, 0))  # recessed centre
        geo._cyl(stage, f"{path}/Hub/Boss", 0.07, 0.12, (0, -0.02, 0))
        for k in range(5):  # spokes
            a = 2 * math.pi * k / 5
            _rbox(stage, f"{path}/Hub/Spoke_{k}", (0.2, 0.05, 0.05), (0.16 * math.cos(a), -0.02, 0.16 * math.sin(a)), -math.degrees(a))
        shaders["hub"] = hsh
    return {"prim": root.GetPrim(), "shaders": shaders, "dims": {"hw": r * ys}}


def build_sticker(stage, path, tex):
    """A flat 1 x 1 label with a picture on it (the generator scales it)."""
    root = UsdGeom.Xform.Define(stage, path)
    q = _mesh(stage, f"{path}/Quad", [(-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5)], [4], [0, 3, 2, 1],
              st=[(0, 0), (1, 0), (1, 1), (0, 1)])
    _bind(q.GetPrim(), textured_material(stage, f"{path}/Mat", tex))
    return {"prim": root.GetPrim(), "shaders": {}, "dims": {}}


def build_sheet(stage, path, w, d, seed, n=16):
    """A sheet of paper with curled edges and one fold."""
    rng = random.Random(seed)
    cl = [rng.uniform(0, 0.5) for _ in range(4)]
    fold_u, fold_h = rng.uniform(0.3, 0.7), rng.uniform(0.05, 0.2)
    pts = []
    for i in range(n + 1):
        for j in range(n + 1):
            u, v = i / n, j / n
            y = (cl[0] * max(0, 1 - u / 0.12) ** 2 + cl[1] * max(0, 1 - (1 - u) / 0.12) ** 2
                 + cl[2] * max(0, 1 - v / 0.12) ** 2 + cl[3] * max(0, 1 - (1 - v) / 0.12) ** 2
                 + fold_h * max(0, 1 - abs(u - fold_u) / 0.05))
            pts.append(((u - .5) * w, y, (v - .5) * d))
    counts, idx = [], []
    for i in range(n):
        for j in range(n):
            a = i * (n + 1) + j
            counts.append(4)
            idx += [a, a + 1, a + n + 2, a + n + 1]
    root = UsdGeom.Xform.Define(stage, path)
    _mesh(stage, f"{path}/Paper", pts, counts, idx)
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.9, 0.5, 0.6), 0.7)
    _bind(root.GetPrim(), mat)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {}}


def build_bag(stage, path, tex, w=14.0, h=22.0, thick=3.0):
    """A shopping bag standing on the table: a slab with a printed front and two handles. Origin = bottom centre."""
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/Body", w, h, thick, at=(0, h / 2, 0))
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.9, 0.9, 0.9), 0.8)
    _bind(root.GetPrim(), mat)
    z = thick / 2 + 0.02
    q = _mesh(stage, f"{path}/Print", [(-w / 2, 0, z), (w / 2, 0, z), (w / 2, h, z), (-w / 2, h, z)], [4], [0, 1, 2, 3],
              st=[(0, 0), (1, 0), (1, 1), (0, 1)])
    _bind(q.GetPrim(), textured_material(stage, f"{path}/PrintMat", tex, 0.8))
    handles = UsdGeom.Xform.Define(stage, f"{path}/Handles")
    hm, hsh = geo.make_material(stage, f"{path}/HandleMat", (0.05, 0.05, 0.05), 0.7)
    _bind(handles.GetPrim(), hm)
    for k, cx in enumerate((-w / 4, w / 4)):  # a loop standing up from the top edge
        arc = [(cx + 2.4 * math.cos(t), h + 5.0 * math.sin(t), 0.0) for t in np.linspace(math.pi, 0, 14)]
        _sweep(stage, f"{path}/Handles/H{k}", arc, 0.3, (0, 0, 1))
    return {"prim": root.GetPrim(), "shaders": {"body": sh, "strap": hsh}, "dims": {}}


def build_cable(stage, path, seed, length=30.0, rad=0.17):
    """A thin tube lying in a curve on the table (origin at its centre, y = 0 is the cable axis)."""
    rng = random.Random(seed)
    p0, p3 = np.array([-length / 2, 0, 0.0]), np.array([length / 2, 0, 0.0])
    p1, p2 = np.array([-length / 6, 0, rng.uniform(-9, 9)]), np.array([length / 6, 0, rng.uniform(-9, 9)])
    pts = [(1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3 for t in np.linspace(0, 1, 40)]
    root = UsdGeom.Xform.Define(stage, path)
    _sweep(stage, f"{path}/Wire", pts, rad, (0, 1, 0))
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.05, 0.05, 0.05), 0.5)
    _bind(root.GetPrim(), mat)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {"rad": rad}}


def build_beam(stage, path, n, thin):
    """A Technic beam: NO studs, a round hole at EVERY position (a plate has studs; its holes alternate with studs)."""
    root = UsdGeom.Xform.Define(stage, path)
    L, W = n * geo.PITCH - geo.CLEAR, 0.78
    h = 0.4 if thin else 0.78
    geo._box(stage, f"{path}/Body", W, h, L)
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.5, 0.5, 0.5), 0.35)
    _bind(root.GetPrim(), mat)
    dark, _ = geo.make_material(stage, f"{path}/HoleMat", (0.01, 0.01, 0.01), 0.6)
    for j in range(n):
        z = (j - (n - 1) / 2) * geo.PITCH
        c = geo._cyl(stage, f"{path}/Hole_{j}", geo.STUD_R, 0.02, (0, h / 2 + 0.005, z))
        _bind(c.GetPrim(), dark)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {"len": L, "h": h}}


def build_axle(stage, path, length):
    """A cross-shaped Technic axle lying along x."""
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/A", length, 0.17, 0.48)
    geo._box(stage, f"{path}/B", length, 0.48, 0.17)
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.1, 0.1, 0.1), 0.4)
    _bind(root.GetPrim(), mat)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {"len": length}}


def build_pin(stage, path, length):
    """A Technic pin lying along x: a round shaft with a wider head at one end."""
    root = UsdGeom.Xform.Define(stage, path)
    geo._cyl(stage, f"{path}/Shaft", 0.24, length, (0, 0, 0), axis="X")
    geo._cyl(stage, f"{path}/Head", 0.30, 0.2, (length / 2, 0, 0), axis="X")
    mat, sh = geo.make_material(stage, f"{path}/Mat", (0.1, 0.1, 0.1), 0.4)
    _bind(root.GetPrim(), mat)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {"len": length}}


# ------------------------------------------------------------------ the full list the generator creates once
def specs(tex):
    """[(group, name, builder(stage, path))]"""
    s = []
    for i, hub in enumerate((True, True, False, False)):
        s.append(("tyre", f"tyre{i}", lambda st, p, hub=hub: build_tyre(st, p, hub)))
    for i, name in enumerate(["barcode_0", "barcode_1", "barcode_2", "text_0", "text_1", "logo_0", "logo_1", "plain_0"]):
        s.append(("sticker", f"sticker{i}", lambda st, p, name=name: build_sticker(st, p, tex[name])))
    for i, (w, d) in enumerate([(30, 24), (40, 30), (24, 24)]):
        s.append(("sheet", f"sheet{i}", lambda st, p, w=w, d=d, i=i: build_sheet(st, p, w, d, 100 + i)))
    s.append(("bag", "bag0", lambda st, p: build_bag(st, p, tex["bag"])))
    for i in range(2):
        s.append(("cable", f"cable{i}", lambda st, p, i=i: build_cable(st, p, 200 + i)))
    for i, (n, thin) in enumerate([(3, False), (5, False), (5, True), (7, True), (9, True), (11, False)]):
        s.append(("beam", f"beam{i}", lambda st, p, n=n, thin=thin: build_beam(st, p, n, thin)))
    for i, L in enumerate((4.0, 6.0, 8.0)):
        s.append(("axle", f"axle{i}", lambda st, p, L=L: build_axle(st, p, L)))
    for i, L in enumerate((1.6, 2.4, 3.2)):
        s.append(("pin", f"pin{i}", lambda st, p, L=L: build_pin(st, p, L)))
    return s


def build_pool(stage, tex, root="/World/Decoys"):
    """Creates every decoy once; returns a list of dicts {group, name, prim, shaders, dims}."""
    UsdGeom.Xform.Define(stage, root)
    pool = []
    for group, name, builder in specs(tex):
        item = builder(stage, f"{root}/{name}")
        item.update({"group": group, "name": name})
        pool.append(item)
    return pool


# ================================================================== FLOOR (table surface) materials
def _noise(rng, size, sigma):
    """Smooth random picture that tiles without seams (low-pass filtered noise), values about 0..1."""
    f = np.fft.fft2(rng.normal(size=(size, size)))
    k = np.fft.fftfreq(size)
    kk = k[:, None] ** 2 + k[None, :] ** 2
    a = np.fft.ifft2(f * np.exp(-kk * sigma)).real
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


def make_floor_textures(outdir, size=512):
    """Procedural floor / table pictures (wood, tiles, cloth, paper, concrete, marble, carpet, checker). Returns {name: (path, tile_cm)}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = {}

    def save(name, arr, tile_cm):
        p = outdir / f"{name}.png"
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(p)
        out[name] = (str(p), tile_cm)

    yy, xx = np.mgrid[0:size, 0:size]
    for i, base in enumerate([(176, 120, 72), (120, 78, 45), (214, 176, 120), (88, 60, 44)]):  # wood planks, 4 tones
        rng = np.random.default_rng(100 + i)
        n_pl = 6
        plank = (yy * n_pl // size)
        tone = rng.uniform(0.8, 1.15, n_pl)[plank]
        grain = _noise(rng, size, 3000)[:, ::1] * 0.5 + 0.5 * np.sin((xx / 4.0) + 6 * _noise(rng, size, 400))
        shade = tone * (0.85 + 0.2 * grain)
        a = np.array(base)[None, None, :] * shade[..., None]
        a[(yy % (size // n_pl)) < 2] *= 0.55  # seams between planks
        save(f"wood{i}", a, 40)
    for i, (c1, c2) in enumerate([((235, 235, 232), (150, 150, 150)), ((190, 110, 80), (90, 80, 75))]):  # tiles
        rng = np.random.default_rng(200 + i)
        n = 4
        cell = (yy * n // size) * n + (xx * n // size)
        jit = rng.uniform(0.9, 1.08, n * n)[cell]
        a = np.array(c1)[None, None, :] * jit[..., None]
        a *= (0.95 + 0.1 * _noise(rng, size, 800))[..., None]
        edge = ((yy % (size // n)) < 4) | ((xx % (size // n)) < 4)
        a[edge] = c2
        save(f"tile{i}", a, 40)
    for i, base in enumerate([(60, 90, 140), (160, 50, 50), (120, 120, 120)]):  # woven cloth
        rng = np.random.default_rng(300 + i)
        weave = 0.78 + 0.22 * (np.sin(xx * 1.6) * np.sin(yy * 1.6) > 0) + 0.06 * _noise(rng, size, 100)
        save(f"cloth{i}", np.array(base)[None, None, :] * weave[..., None], 20)
    for i, base in enumerate([(240, 240, 238), (190, 160, 120)]):  # paper / cardboard
        rng = np.random.default_rng(400 + i)
        a = np.array(base)[None, None, :] * (0.93 + 0.08 * _noise(rng, size, 300) + 0.02 * rng.normal(size=(size, size)))[..., None]
        save(f"paper{i}", a, 30)
    rng = np.random.default_rng(500)  # concrete
    a = 150 * (0.8 + 0.4 * _noise(rng, size, 1500) + 0.06 * rng.normal(size=(size, size)))
    save("concrete", np.stack([a, a, a * 0.98], -1), 50)
    rng = np.random.default_rng(600)  # marble
    n1 = _noise(rng, size, 1500)
    v = np.abs(np.sin((xx + 160 * n1) / 28.0))
    a = 230 - 90 * (v < 0.12)
    save("marble", np.stack([a, a, a * 1.02], -1), 50)
    for i, base in enumerate([(70, 80, 100), (110, 70, 60)]):  # carpet
        rng = np.random.default_rng(700 + i)
        a = np.array(base)[None, None, :] * (0.7 + 0.5 * _noise(rng, size, 40))[..., None]
        save(f"carpet{i}", a, 30)
    chk = (((yy // 64) + (xx // 64)) % 2) * 1.0
    save("checker", np.stack([60 + 170 * chk] * 3, -1), 30)
    return out


def build_floor(stage, path, tex, size=300.0):
    """A big flat surface at y = 0 (replaces the table cube) with one textured material per (picture, scale).
    Returns (prim, [material, ...])."""
    root = UsdGeom.Xform.Define(stage, path)
    q = _mesh(stage, f"{path}/Surface", [(-size / 2, 0, -size / 2), (size / 2, 0, -size / 2), (size / 2, 0, size / 2), (-size / 2, 0, size / 2)],
              [4], [0, 3, 2, 1], st=[(0, 0), (1, 0), (1, 1), (0, 1)])
    mats = []
    for name, (p, tile) in tex.items():
        for k, f in enumerate((0.6, 1.6)):  # the same picture at two sizes
            mats.append(textured_material(stage, f"{path}/Mat_{name}_{k}", p, 0.65, uv_scale=size / (tile * f)))
    return q.GetPrim(), mats


# ================================================================== MORE DECOY OBJECTS (everyday desk items and look-alike parts)
def _cone(stage, path, r, x0, x1, seg=12):
    """A cone along x: base circle (radius r) at x0, tip at x1."""
    pts = [(x0, r * math.cos(2 * math.pi * i / seg), r * math.sin(2 * math.pi * i / seg)) for i in range(seg)] + [(x1, 0, 0), (x0, 0, 0)]
    counts, idx = [], []
    for i in range(seg):
        j = (i + 1) % seg
        counts += [3, 3]
        idx += [i, j, seg, j, i, seg + 1]
    return _mesh(stage, path, pts, counts, idx)


def _body(stage, root, colour=(0.5, 0.5, 0.5), rough=0.45):
    mat, sh = geo.make_material(stage, f"{root.GetPath()}/Mat", colour, rough)
    _bind(root.GetPrim(), mat)
    return sh


def _dark(stage, root):
    return geo.make_material(stage, f"{root.GetPath()}/Dark", (0.01, 0.01, 0.01), 0.6)[0]


def build_pencil(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._cyl(stage, f"{path}/Shaft", 0.35, 14.0, (0, 0, 0), axis="X")
    sh = _body(stage, root, (0.9, 0.7, 0.1))
    tip = _cone(stage, f"{path}/Tip", 0.35, 7.0, 8.6)
    _bind(tip.GetPrim(), geo.make_material(stage, f"{path}/Wood", (0.85, 0.65, 0.4), 0.7)[0])
    pt = _cone(stage, f"{path}/Point", 0.12, 8.1, 8.6)
    _bind(pt.GetPrim(), _dark(stage, root))
    cap = geo._cyl(stage, f"{path}/Cap", 0.36, 1.2, (-7.4, 0, 0), axis="X")
    _bind(cap.GetPrim(), geo.make_material(stage, f"{path}/Eraser", (0.9, 0.5, 0.55), 0.8)[0])
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {}}


def build_coin(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._cyl(stage, f"{path}/Disc", 1.0, 0.12, (0, 0, 0))
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.8, 0.65, 0.3), 0.3)}, "dims": {}}


def build_dice(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/Cube", 1, 1, 1)
    sh = _body(stage, root, (0.9, 0.9, 0.9), 0.4)
    dark = _dark(stage, root)
    for k, (x, z) in enumerate([(-.25, -.25), (.25, -.25), (-.25, .25), (.25, .25), (0, 0)]):
        c = geo._cyl(stage, f"{path}/Hole_{k}", 0.09, 0.02, (x, 0.505, z))
        _bind(c.GetPrim(), dark)
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {}}


def build_tape(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._tube_mesh(stage, f"{path}/Ring", 1.0, 0.72, -0.25, 0.25)
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.8, 0.8, 0.75), 0.5)}, "dims": {}}


def build_clip(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    pts = []
    for t in np.linspace(0, 4 * math.pi, 50):
        k = t / math.pi
        pts.append((max(0.2, 1.6 - 0.26 * k) * math.cos(t) * (1 if math.cos(t) > 0 else 0.7), 0.0, max(0.1, 0.6 - 0.09 * k) * math.sin(t)))
    _sweep(stage, f"{path}/Wire", pts, 0.05, (0, 1, 0), sides=6)
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.7, 0.7, 0.72), 0.3)}, "dims": {}}


def build_cap(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._tube_mesh(stage, f"{path}/Wall", 1.0, 0.92, -0.25, 0.25)
    geo._cyl(stage, f"{path}/Top", 1.0, 0.06, (0, 0.22, 0))
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.8, 0.1, 0.1), 0.4)}, "dims": {}}


def build_usb(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/Body", 3.0, 0.5, 1.2, at=(0, 0, 0))
    m = geo._box(stage, f"{path}/Plug", 1.4, 0.25, 0.9, at=(2.2, 0, 0))
    _bind(m.GetPrim(), geo.make_material(stage, f"{path}/Metal", (0.7, 0.7, 0.72), 0.25)[0])
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.1, 0.1, 0.5), 0.35)}, "dims": {}}


def build_phone(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/Body", 7.2, 0.8, 15.0)
    sh = _body(stage, root, (0.04, 0.04, 0.05), 0.2)
    s = geo._box(stage, f"{path}/Screen", 6.8, 0.02, 14.4, at=(0, 0.41, 0))
    _bind(s.GetPrim(), geo.make_material(stage, f"{path}/ScreenMat", (0.02, 0.03, 0.06), 0.05)[0])
    return {"prim": root.GetPrim(), "shaders": {"body": sh}, "dims": {}}


def build_box(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._box(stage, f"{path}/Box", 1, 1, 1)
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.7, 0.55, 0.35), 0.8)}, "dims": {}}


def build_marble(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    UsdGeom.Sphere.Define(stage, f"{path}/Ball").GetRadiusAttr().Set(0.5)
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.2, 0.4, 0.8), 0.1)}, "dims": {}}


def build_gear(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    geo._cyl(stage, f"{path}/Disc", 0.4, 0.2, (0, 0, 0))
    for k in range(12):
        a = 2 * math.pi * k / 12
        _rbox(stage, f"{path}/Tooth_{k}", (0.14, 0.2, 0.12), (0.45 * math.cos(a), 0, 0.45 * math.sin(a)), -math.degrees(a))
    c = geo._cyl(stage, f"{path}/Hole_0", 0.09, 0.02, (0, 0.105, 0))
    _bind(c.GetPrim(), _dark(stage, root))
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.2, 0.2, 0.2), 0.4)}, "dims": {}}


def build_frame(stage, path):
    """A studless rectangular frame (like a window part): looks like a hollow block."""
    root = UsdGeom.Xform.Define(stage, path)
    for k, (sx, sz, x, z) in enumerate([(3.2, 0.4, 0, 0.6), (3.2, 0.4, 0, -0.6), (0.4, 0.8, 1.4, 0), (0.4, 0.8, -1.4, 0)]):
        geo._box(stage, f"{path}/Side_{k}", sx, 1.9, sz, at=(x, 0, z))
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.9, 0.9, 0.9), 0.4)}, "dims": {}}


def build_head(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    UsdGeom.Sphere.Define(stage, f"{path}/Head").GetRadiusAttr().Set(0.45)
    geo._cyl(stage, f"{path}/Neck", 0.2, 0.2, (0, 0.5, 0))
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.95, 0.8, 0.1), 0.35)}, "dims": {}}


def build_cone(stage, path):
    root = UsdGeom.Xform.Define(stage, path)
    pts = [(0.5 * math.cos(2 * math.pi * i / 16), 0, 0.5 * math.sin(2 * math.pi * i / 16)) for i in range(16)] + [(0, 1, 0), (0, 0, 0)]
    counts, idx = [], []
    for i in range(16):
        j = (i + 1) % 16
        counts += [3, 3]
        idx += [i, j, 16, j, i, 17]
    _mesh(stage, f"{path}/Cone", pts, counts, idx)
    return {"prim": root.GetPrim(), "shaders": {"body": _body(stage, root, (0.9, 0.35, 0.1), 0.6)}, "dims": {}}


# kind: (builder, copies, chance per picture, most in one picture, size range, rest height per unit size, radius per unit size)
OBJECTS = {
    "pencil": (build_pencil, 2, 0.20, 2, (0.8, 1.2), 0.35, 7.5),
    "coin": (build_coin, 3, 0.20, 3, (1.0, 1.4), 0.06, 1.0),
    "dice": (build_dice, 2, 0.15, 2, (1.2, 1.8), 0.5, 0.7),
    "tape": (build_tape, 1, 0.10, 1, (2.0, 3.0), 0.25, 1.0),
    "clip": (build_clip, 3, 0.15, 3, (0.8, 1.4), 0.05, 1.6),
    "cap": (build_cap, 2, 0.15, 2, (1.0, 1.6), 0.25, 1.0),
    "usb": (build_usb, 1, 0.10, 1, (1.0, 1.3), 0.25, 2.7),
    "phone": (build_phone, 1, 0.08, 1, (1.0, 1.0), 0.4, 8.0),
    "box": (build_box, 2, 0.15, 2, (2.0, 5.0), 0.5, 0.8),
    "marble": (build_marble, 3, 0.15, 3, (1.2, 2.0), 0.5, 0.5),
    "gear": (build_gear, 3, 0.20, 3, (2.0, 3.5), 0.1, 0.5),
    "frame": (build_frame, 2, 0.15, 2, (0.8, 1.2), 0.95, 1.8),
    "head": (build_head, 2, 0.10, 2, (1.6, 2.2), 0.45, 0.5),
    "cone": (build_cone, 1, 0.08, 1, (1.5, 3.0), 0.0, 0.5),
}


def build_objects(stage, root="/World/Objects"):
    """Creates every extra object once; returns [{group: 'obj_<kind>', name, prim, shaders, dims, cfg}]."""
    UsdGeom.Xform.Define(stage, root)
    pool = []
    for kind, cfg in OBJECTS.items():
        for c in range(cfg[1]):
            item = cfg[0](stage, f"{root}/{kind}{c}")
            item.update({"group": f"obj_{kind}", "name": f"{kind}{c}", "cfg": cfg})
            pool.append(item)
    return pool
