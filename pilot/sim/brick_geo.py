# Builds LEGO parts of any size from simple shapes (boxes, cylinders, one small mesh for slopes), in real LEGO dimensions.
# Pure USD (pxr) code, so it can be tested without Isaac Sim.  Units: 1 USD unit = 1 cm (the stage is set to that).
#
# Real LEGO dimensions (mm): stud pitch 8.0, outer width of one stud cell 7.8, brick body 9.6 high, plate body 3.2 high,
# stud 4.8 wide (radius 2.4) and about 1.7-1.8 high.
#
# TWO groups of classes:
#   * NAMED shapes: plain bricks and plates in the common sizes -> class "brick_2x4", "plate_1x5" ...
#   * FALLBACK parts: everything else that looks like a brick or plate (tiles, round parts, Technic, slopes, odd sizes)
#     -> class "other_brick" / "other_plate". They teach the model what is NOT one of the named shapes, so an unknown
#     size or part is called "other_..." instead of being forced into the nearest named class.
import math
from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

PITCH = 0.8  # cm, distance between stud centres
CLEAR = 0.02  # cm, a part is 0.2 mm narrower than its stud grid (7.8 mm per stud, not 8.0)
BODY_H = {"brick": 0.96, "plate": 0.32}
STUD_R, STUD_H = 0.24, 0.18
# Hollow underside (community measurements + LDraw; no official drawing found, see notes): wall 1.2 mm, roof 1.0 mm,
# under-tube 6.51 / 4.8 mm (outer / inner), centre post of 1xN parts about 3.0 mm (UNVERIFIED, real value may be nearer 4 mm).
WALL, ROOF = 0.12, 0.10
TUBE_OR, TUBE_IR, POST_R = 0.3255, 0.24, 0.15

# ---- edit these lists to add or remove classes: the generator, labels and data.yaml follow ----
# Named plain parts. (width in studs, length in studs). Chosen from the most common plates and bricks in LEGO sets.
SHAPES = {
    "plate": [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 8), (2, 2), (2, 3), (2, 4), (2, 6), (2, 8), (4, 4), (4, 6)],
    "brick": [(1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (2, 2), (2, 3), (2, 4), (2, 6)],
}

# Fallback parts: (class, body height kind, shape, width, length).  shape = plain | tile | round | technic_plate | technic_brick | slope | jumper | corner
OTHER = [
    ("other_plate", "plate", "tile", 1, 2), ("other_plate", "plate", "tile", 1, 4),
    ("other_plate", "plate", "tile", 2, 2), ("other_plate", "plate", "tile", 2, 4),
    ("other_plate", "plate", "round", 1, 1), ("other_plate", "plate", "round", 2, 2),
    ("other_plate", "plate", "jumper", 1, 2), ("other_plate", "plate", "corner", 2, 2),
    ("other_plate", "plate", "technic_plate", 1, 6), ("other_plate", "plate", "technic_plate", 2, 4),
    ("other_plate", "plate", "technic_plate", 2, 6), ("other_plate", "plate", "technic_plate", 2, 8),
    ("other_plate", "plate", "plain", 1, 10), ("other_plate", "plate", "plain", 2, 10),
    ("other_plate", "plate", "plain", 4, 8), ("other_plate", "plate", "plain", 6, 6),
    ("other_brick", "brick", "round", 1, 1), ("other_brick", "brick", "round", 2, 2),
    ("other_brick", "brick", "technic_brick", 1, 2), ("other_brick", "brick", "technic_brick", 1, 4),
    ("other_brick", "brick", "technic_brick", 1, 6),
    ("other_brick", "brick", "slope", 2, 2), ("other_brick", "brick", "slope", 2, 4),
    ("other_brick", "brick", "plain", 1, 5), ("other_brick", "brick", "plain", 1, 8),
    ("other_brick", "brick", "plain", 2, 8), ("other_brick", "brick", "plain", 4, 4),
    ("other_brick", "brick", "plain", 4, 6),
]


def class_name(kind, w, l):
    return f"{kind}_{w}x{l}"


def parts():
    """Every part the generator draws: a list of dicts. 'named' parts get 2 copies in the pool, fallback parts 1."""
    out = []
    for kind, sizes in SHAPES.items():
        for (w, l) in sizes:
            out.append({"cls": class_name(kind, w, l), "kind": kind, "shape": "plain", "w": w, "l": l, "named": True,
                        "key": f"{kind}_{w}x{l}"})
    for cls, kind, shape, w, l in OTHER:
        out.append({"cls": cls, "kind": kind, "shape": shape, "w": w, "l": l, "named": False,
                    "key": f"{cls}__{shape}_{w}x{l}"})
    return out


def classes():
    return sorted({p["cls"] for p in parts()})


def footprint(w, l):
    """Size of the part on the table in cm: (along x, along z)."""
    return (w * PITCH - CLEAR, l * PITCH - CLEAR)


def dims(part):
    """(size x, size z, body height, extra height of the studs on top) in cm."""
    fx, fz = footprint(part["w"], part["l"])
    stud = 0.0 if part["shape"] == "tile" else STUD_H
    return fx, fz, BODY_H[part["kind"]], stud


def _box(stage, path, sx, sy, sz, at=(0, 0, 0)):
    c = UsdGeom.Cube.Define(stage, path)
    c.GetSizeAttr().Set(1.0)
    x = UsdGeom.Xformable(c.GetPrim())
    x.AddTranslateOp().Set(Gf.Vec3d(*at))
    x.AddScaleOp().Set(Gf.Vec3f(sx, sy, sz))
    return c


def _cyl(stage, path, r, height, at, axis="Y"):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.GetAxisAttr().Set(axis)
    c.GetRadiusAttr().Set(r)
    c.GetHeightAttr().Set(height)
    UsdGeom.Xformable(c.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(*at))
    return c


def _slope_mesh(stage, path, fx, fz, h, front_h, flat):
    zs = fz / 2
    prof = [(-zs, -h / 2), (zs, -h / 2), (zs, -h / 2 + front_h), (-zs + flat, h / 2), (-zs, h / 2)]
    n = len(prof)
    pts = [Gf.Vec3f(-fx / 2, y, z) for z, y in prof] + [Gf.Vec3f(fx / 2, y, z) for z, y in prof]
    counts, idx = [n, n], list(range(n)) + list(range(2 * n - 1, n - 1, -1))
    for i in range(n):
        j = (i + 1) % n
        counts.append(4)
        idx += [i, j, n + j, n + i]
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set(Vt.Vec3fArray(pts))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx))
    m.GetDoubleSidedAttr().Set(True)
    return m


def _tube_mesh(stage, path, r_out, r_in, y0, y1, at=(0, 0), seg=24):
    """A hollow cylinder (ring wall) from y0 to y1 centred on `at` = (x, z); double-sided mesh."""
    pts, counts, idx = [], [], []
    for r in (r_out, r_in):
        for y in (y0, y1):
            for i in range(seg):
                a = 2 * math.pi * i / seg
                pts.append(Gf.Vec3f(at[0] + r * math.cos(a), y, at[1] + r * math.sin(a)))
    o0, o1, i0, i1 = 0, seg, 2 * seg, 3 * seg
    for i in range(seg):
        j = (i + 1) % seg
        for a, b in ((o0, o1), (i0, i1)):  # outer wall, inner wall
            counts.append(4); idx += [a + i, a + j, b + j, b + i]
        counts.append(4); idx += [o0 + i, o0 + j, i0 + j, i0 + i]  # bottom ring
        counts.append(4); idx += [o1 + i, o1 + j, i1 + j, i1 + i]  # top ring
    m = UsdGeom.Mesh.Define(stage, path)
    m.GetPointsAttr().Set(Vt.Vec3fArray(pts))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray(counts))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx))
    m.GetDoubleSidedAttr().Set(True)
    return m


def _hollow_box(stage, path, w, l, fx, fz, h):
    """Box body that is open at the bottom: roof + four walls, plus under-tubes (2xN) or centre posts (1xN)."""
    cav = h - ROOF  # depth of the cavity
    _box(stage, f"{path}/Roof", fx, ROOF, fz, at=(0, h / 2 - ROOF / 2, 0))
    wy = -h / 2 + cav / 2
    _box(stage, f"{path}/WallF", fx, cav, WALL, at=(0, wy, fz / 2 - WALL / 2))
    _box(stage, f"{path}/WallB", fx, cav, WALL, at=(0, wy, -fz / 2 + WALL / 2))
    _box(stage, f"{path}/WallL", WALL, cav, fz - 2 * WALL, at=(fx / 2 - WALL / 2, wy, 0))
    _box(stage, f"{path}/WallR", WALL, cav, fz - 2 * WALL, at=(-fx / 2 + WALL / 2, wy, 0))
    if w >= 2 and l >= 2:  # a tube between every 4 studs
        for i in range(w - 1):
            for j in range(l - 1):
                _tube_mesh(stage, f"{path}/Tube_{i}_{j}", TUBE_OR, TUBE_IR, -h / 2, h / 2 - ROOF,
                           ((i - (w - 2) / 2) * PITCH, (j - (l - 2) / 2) * PITCH))
    elif w == 1 and l >= 2:  # a thin post between neighbouring studs
        for j in range(l - 1):
            _cyl(stage, f"{path}/Post_{j}", POST_R, cav, (0, wy, (j - (l - 2) / 2) * PITCH))


def build_part(stage, path, part):
    """Create one part at `path`. Its origin is the CENTRE of the body, so a part lying on the table sits at y = body_h / 2.
    The material is bound on the parent by the caller, so the body and all studs inherit it."""
    w, l, shape = part["w"], part["l"], part["shape"]
    fx, fz, h, stud = dims(part)
    root = UsdGeom.Xform.Define(stage, path)
    dark = None

    def hole_material():
        nonlocal dark
        if dark is None:
            dark, _ = make_material(stage, f"{path}/HoleMat", (0.01, 0.01, 0.01), 0.6)
        return dark

    def stud_at(n, x, z):
        _cyl(stage, f"{path}/Stud_{n}", STUD_R, STUD_H, (x, h / 2 + STUD_H / 2, z))

    xs = [(i - (w - 1) / 2) * PITCH for i in range(w)]
    zs = [(j - (l - 1) / 2) * PITCH for j in range(l)]

    if shape == "round":
        _tube_mesh(stage, f"{path}/Wall", fx / 2, fx / 2 - WALL, -h / 2, h / 2 - ROOF)  # hollow underneath
        _cyl(stage, f"{path}/Roof", fx / 2, ROOF, (0, h / 2 - ROOF / 2, 0))
        stud_at(0, 0, 0)
    elif shape == "slope":
        _slope_mesh(stage, f"{path}/Body", fx, fz, h, BODY_H["plate"], PITCH)
        for n, x in enumerate(xs):
            stud_at(n, x, zs[0])  # studs only on the flat back row
    elif shape == "corner":  # an L of three stud cells (one corner missing)
        _box(stage, f"{path}/BodyA", fx, h, PITCH - CLEAR, at=(0, 0, zs[0]))
        _box(stage, f"{path}/BodyB", PITCH - CLEAR, h, PITCH - CLEAR, at=(xs[0], 0, zs[1]))
        for n, (x, z) in enumerate([(xs[0], zs[0]), (xs[1], zs[0]), (xs[0], zs[1])]):
            stud_at(n, x, z)
    else:  # plain, tile, jumper, technic_*: one box body
        if shape in ("slope", "corner"):
            _box(stage, f"{path}/Body", fx, h, fz)
        else:
            _hollow_box(stage, path, w, l, fx, fz, h)
        n = 0
        if shape == "tile":
            pass  # smooth top, no studs
        elif shape == "jumper":
            stud_at(0, 0, 0)  # one stud in the middle of a 1x2
        elif shape == "technic_plate":
            for x in xs:
                for j, z in enumerate(zs):
                    if j % 2 == 0:
                        stud_at(n, x, z)
                        n += 1
                    else:  # a round hole, drawn as a dark disc on the top face
                        c = _cyl(stage, f"{path}/Hole_{n}", STUD_R, 0.02, (x, h / 2 + 0.005, z))
                        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(hole_material())
                        n += 1
        else:
            for x in xs:
                for z in zs:
                    stud_at(n, x, z)
                    n += 1
        if shape == "technic_brick":  # holes through the side, along x, between the stud positions
            for j in range(l - 1):
                z = (j - (l - 2) / 2) * PITCH
                c = _cyl(stage, f"{path}/SideHole_{j}", STUD_R, fx + 0.02, (0, 0, z), axis="X")
                UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(hole_material())
    return root


def make_material(stage, path, colour, rough):
    """A plain plastic-like material; returns (material, shader) so the colour can be changed later without touching the stage structure."""
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat, sh


# Real LEGO colours (sRGB hex, from the LEGO colour guide). The family name is what the colour reader will learn later.
PALETTE = {
    "red": ["C91A09", "720E0F"],
    "blue": ["0055BF", "0A3463", "5A93DB"],
    "lightblue": ["9FC3E9", "36AEBF"],
    "green": ["237841", "184632", "A5CA18"],
    "yellow": ["F2CD37", "FAC80A"],
    "orange": ["FE8A18", "A95500"],
    "black": ["05131D"],
    "white": ["F2F3F2"],
    "gray": ["A0A5A9", "6D6E5C"],
    "brown": ["582A12", "7C503A"],
    "beige": ["E4CD9E", "D9BB7B"],
    "pink": ["FC97AC", "C870A0"],
    "purple": ["81007B", "CDA4DE"],
    "turquoise": ["008F9B", "55A5AF"],
}


def srgb_to_linear(hexstr):
    c = [int(hexstr[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(v ** 2.2 for v in c)
