# Generates labelled synthetic pictures of LEGO bricks and plates in Isaac Sim, in YOLO format.
# Version 2 of gen_sim_data.py:
#   * the bricks are BUILT in code (brick_geo.py) in the real LEGO sizes, so any size can be added by editing one list
#   * the class is the SHAPE only ("brick_1x3", "plate_1x5"), the COLOUR is random on every brick and is not part of the label
#   * wilder pictures: natural table colours, warm/cool light, bricks on their side or upside down, blur, noise, decoy objects
# Run it in the Isaac Sim GUI: Window > Script Editor > open this file > edit the GUI_ line below > Run.
import argparse
import math
import random
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--out", default="shapes_test", help="folder name inside pilot/ml/dataset_sim/")
ap.add_argument("--size", type=int, default=640)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val", type=float, default=0.1)
ap.add_argument("--max_hidden", type=float, default=0.6, help="skip bricks hidden more than this (0..1)")

# Inside the Isaac GUI there is no command line: edit this line instead.  First try 20 frames into "shapes_test".
GUI_FRAMES, GUI_OUT, GUI_SEED = 20, "variety_test", 1
try:
    import omni.kit.app

    IN_KIT = omni.kit.app.get_app() is not None
except ImportError:
    IN_KIT = False
args = ap.parse_args(["--frames", str(GUI_FRAMES), "--out", GUI_OUT, "--seed", str(GUI_SEED)] if IN_KIT else None)

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path("/home/saumy/KuantumCERN Project/pilot/sim")
if not (HERE / "brick_geo.py").exists():  # the Script Editor runs a temp copy, so __file__ points into /tmp
    HERE = Path("/home/saumy/KuantumCERN Project/pilot/sim")
sys.path.insert(0, str(HERE))
OUT = HERE.parent / "ml" / "dataset_sim" / args.out

if not IN_KIT:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RaytracedLighting", "experience": "/home/saumy/Desktop/apps/isaacsim.exp.full.kit"})

import numpy as np
import omni.replicator.core as rep
import omni.replicator.core.functional as rep_functional
import omni.usd
from PIL import Image, ImageFilter
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

import brick_geo as geo
import decoy_geo as dec

random.seed(args.seed)
np.random.seed(args.seed)

# ---------- 1. classes: one per named shape (kind + size) + the fallbacks other_brick / other_plate ----------
PARTS = geo.parts()
CLASSES = geo.classes()
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
print(f"{len(PARTS)} parts -> {len(CLASSES)} classes: {CLASSES}")

# ---------- 2. the stage ----------
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
UsdGeom.SetStageMetersPerUnit(stage, 0.01)  # 1 unit = 1 cm
UsdGeom.Xform.Define(stage, "/World")

FLOOR_TEX = dec.make_floor_textures(HERE / "floor_tex")
table, FLOOR_MATS = dec.build_floor(stage, "/World/Table", FLOOR_TEX)  # a flat surface at y = 0 with ~32 textured materials
table_mat, table_sh = geo.make_material(stage, "/World/Looks/Table", (0.5, 0.4, 0.3), 0.6)  # plain-colour option
table_bind = UsdShade.MaterialBindingAPI.Apply(table)
table_bind.Bind(table_mat)
print(f"{len(FLOOR_MATS)} floor materials")

dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
spot = UsdLux.SphereLight.Define(stage, "/World/Lamp")
spot.CreateRadiusAttr(8.0)
lamp_t = UsdGeom.Xformable(spot.GetPrim()).AddTranslateOp()

cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.GetHorizontalApertureAttr().Set(20.955)
cam.GetVerticalApertureAttr().Set(20.955)
cam.GetFocalLengthAttr().Set(16.4)  # ~65 degrees, like a phone
cam.GetClippingRangeAttr().Set(Gf.Vec2f(1, 2000))
cam_op = UsdGeom.Xformable(cam.GetPrim()).AddTransformOp()

W = H = args.size
rp = rep.create.render_product("/World/Cam", (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
bbox = rep.AnnotatorRegistry.get_annotator("bounding_box_2d_tight", init_params={"semanticTypes": ["class"]})
rgb.attach([rp])
bbox.attach([rp])


# ---------- 3. per-frame randomisation ----------
def rnd_table_colour():
    kind = random.random()
    if kind < 0.40:  # wood
        base = random.uniform(0.25, 0.65)
        return (base, base * random.uniform(0.6, 0.8), base * random.uniform(0.35, 0.55))
    if kind < 0.75:  # white / grey / black paper, desk, cloth
        v = random.uniform(0.05, 0.95)
        t = random.uniform(-0.05, 0.05)
        return (v + t, v, v - t)
    h = random.random()  # a coloured sheet, but mostly pale: strong colours were too frequent before
    s = random.uniform(0.1, 0.55)
    import colorsys

    return colorsys.hsv_to_rgb(h, s, random.uniform(0.35, 0.95))


def randomise_environment():
    if random.random() < 0.35:  # plain colour surface
        table_bind.Bind(table_mat)
        table_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rnd_table_colour()))
        table_sh.GetInput("roughness").Set(random.uniform(0.3, 0.9))
    else:  # wood, tiles, cloth, paper, concrete, marble, carpet or checker, at a random scale
        table_bind.Bind(random.choice(FLOOR_MATS))
    t = random.uniform(-1, 1)  # >0 warm indoor light, <0 cool daylight
    tint = Gf.Vec3f(1.0, 1 - 0.15 * t, 1 - 0.35 * t) if t > 0 else Gf.Vec3f(1 + 0.3 * t, 1 + 0.1 * t, 1.0)
    dome.CreateIntensityAttr(random.uniform(300, 1500))
    dome.CreateColorAttr(tint)
    spot.CreateIntensityAttr(random.uniform(0, 80000))
    lamp_t.Set(Gf.Vec3d(random.uniform(-40, 40), random.uniform(40, 90), random.uniform(-40, 40)))


def place_camera():
    dist = random.uniform(14, 30)
    elev = math.radians(random.uniform(30, 85))  # 90 = straight down
    azim = random.uniform(0, 2 * math.pi)
    eye = Gf.Vec3d(dist * math.cos(elev) * math.cos(azim), dist * math.sin(elev), dist * math.cos(elev) * math.sin(azim))
    target = Gf.Vec3d(random.uniform(-2, 2), 0, random.uniform(-2, 2))
    cam_op.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 1, 0)).GetInverse())


# ---------- 3b. a FIXED set of prims, created once (deleting/re-creating prims every frame crashed the renderer) ----------
COPIES = 2  # at most this many of the same NAMED shape in one picture (fallback parts: 1 copy each)
POOL = []
UsdGeom.Xform.Define(stage, "/World/Bricks")
for part in PARTS:
    for c in range(COPIES if part["named"] else 1):
        cls = part["cls"]
        name = f"{part['key']}_{c}"
        path = f"/World/Bricks/{name}"
        prim = geo.build_part(stage, path, part).GetPrim()
        mat, sh = geo.make_material(stage, f"/World/Looks/{name}", (0.5, 0.5, 0.5), 0.35)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
        rep_functional.modify.semantics(prim, {"class": [cls]}, mode="replace")  # the label, set once
        xf = UsdGeom.Xformable(prim)
        fx, fz, h, stud = geo.dims(part)
        POOL.append({
            "cls": cls, "key": part["key"], "named": part["named"], "prim": prim, "sh": sh,
            "t": xf.AddTranslateOp(), "spin": xf.AddRotateYOp(), "tilt": xf.AddRotateXYZOp(),
            "radius": 0.5 * math.hypot(fx, fz), "h": h, "fx": fx, "stud": stud,
        })
print(f"{len(POOL)} bricks in the pool")

# Decoys: things that are NOT parts (no label), so the model learns to ignore them: tyres, stickers, paper sheets, a bag, cables,
# Technic beams, axles, pins (decoy_geo.py) plus a few plain shapes.  All are created once, then hidden / moved each frame.
TEX = dec.make_textures(HERE / "decoy_tex")
DECOYS = dec.build_pool(stage, TEX)
for it in DECOYS:
    xf = UsdGeom.Xformable(it["prim"])
    it["t"], it["spin"], it["tilt"], it["s"] = xf.AddTranslateOp(), xf.AddRotateYOp(), xf.AddRotateXYZOp(), xf.AddScaleOp()
DECOYS += dec.build_objects(stage)  # everyday objects and look-alike parts
for it in DECOYS:
    if "t" not in it:
        xf = UsdGeom.Xformable(it["prim"])
        it["t"], it["spin"], it["tilt"], it["s"] = xf.AddTranslateOp(), xf.AddRotateYOp(), xf.AddRotateXYZOp(), xf.AddScaleOp()
print(f"{len(DECOYS)} decoys in the pool")

DIST = []  # plain shapes
UsdGeom.Xform.Define(stage, "/World/Distractors")
for i, spec in enumerate(["cube", "cyl", "sphere", "cube"]):
    if spec == "cube":
        p = UsdGeom.Cube.Define(stage, f"/World/Distractors/d{i}")
        p.GetSizeAttr().Set(1.0)
    elif spec == "sphere":
        p = UsdGeom.Sphere.Define(stage, f"/World/Distractors/d{i}")
        p.GetRadiusAttr().Set(0.5)
    else:
        p = UsdGeom.Cylinder.Define(stage, f"/World/Distractors/d{i}")
        p.GetAxisAttr().Set("Y")
        p.GetRadiusAttr().Set(0.5)
        p.GetHeightAttr().Set(1.0)
    xf = UsdGeom.Xformable(p.GetPrim())
    DIST.append({"spec": spec, "prim": p, "t": xf.AddTranslateOp(), "s": xf.AddScaleOp()})


def hide(item):
    item["t"].Set(Gf.Vec3d(0, -1000, 0))  # parked far below the table AND invisible
    UsdGeom.Imageable(item["prim"].GetPrim()).MakeInvisible()


def show(item):
    UsdGeom.Imageable(item["prim"].GetPrim()).MakeVisible()


def rnd_brick_colour():
    family = random.choice(list(geo.PALETTE))
    r, g, b = geo.srgb_to_linear(random.choice(geo.PALETTE[family]))
    j = random.uniform(0.85, 1.12)  # every brick is a little different (age, batch, light)
    return family, (min(1, r * j), min(1, g * j), min(1, b * j))


PLACED = []  # (x, z, radius) of everything solid on the table this frame, so decoys can keep clear of the parts


def spawn_bricks():
    for it in POOL:
        hide(it)
    free = {"named": {}, "other": {}}
    for it in POOL:
        free["named" if it["named"] else "other"].setdefault(it["key"], []).append(it)
    PLACED.clear()
    placed = PLACED
    n = random.randint(3, 12)
    span = 4 + 0.7 * n
    for _ in range(n):
        group = free["other"] if random.random() < 0.2 else free["named"]  # ~20% fallback parts, the rest named shapes
        keys = [k for k in group if group[k]] or [k for k in free["named"] if free["named"][k]]
        if not keys:
            break
        key = random.choice(keys)  # pick the SHAPE uniformly: balanced classes
        it = (group if key in group else free["named"])[key].pop()
        r = it["radius"]
        for _try in range(60):
            x, z = random.uniform(-span, span), random.uniform(-span, span)
            if all(math.hypot(x - px, z - pz) > r + pr + 0.15 for px, pz, pr in placed):
                break
        else:
            continue
        placed.append((x, z, r))
        _, colour = rnd_brick_colour()
        it["sh"].GetInput("diffuseColor").Set(Gf.Vec3f(*colour))
        it["sh"].GetInput("roughness").Set(random.uniform(0.2, 0.5))  # real ABS is glossy
        pose = random.random()
        if pose < 0.78:  # normal: studs up
            y, tilt = it["h"] / 2, (0, 0, 0)
        elif pose < 0.88:  # upside down: rests on its studs
            y, tilt = it["h"] / 2 + it["stud"], (180, 0, 0)
        else:  # lying on its long side (a part rolled over)
            y, tilt = it["fx"] / 2, (0, 0, 90)
        it["t"].Set(Gf.Vec3d(x, y, z))
        it["spin"].Set(random.uniform(0, 360))
        it["tilt"].Set(Gf.Vec3f(*tilt))
        show(it)


def free_spot(r, hi=18):
    for _ in range(30):
        x, z = random.uniform(-hi, hi), random.uniform(-hi, hi)
        if all(math.hypot(x - px, z - pz) > r + pr + 0.1 for px, pz, pr in PLACED):
            return x, z
    return None


def put(it, x, y, z, tilt=(0, 0, 0), scale=(1, 1, 1)):
    it["t"].Set(Gf.Vec3d(x, y, z))
    it["spin"].Set(random.uniform(0, 360))
    it["tilt"].Set(Gf.Vec3f(*tilt))
    it["s"].Set(Gf.Vec3f(*scale))
    show(it)


def paint(it, key, rgb):
    it["shaders"][key].GetInput("diffuseColor").Set(Gf.Vec3f(*rgb))


def grey(lo, hi):
    v = random.uniform(lo, hi)
    return (v, v, v)


def place_decoy(it):
    g, d = it["group"], it["dims"]
    if g == "tyre":  # 2-3.5 cm wide; flat, leaning (tilted) or standing on its edge
        s = random.uniform(2.0, 3.5)
        m = random.random()
        th = 0.0 if m < 0.4 else (random.uniform(25, 65) if m < 0.7 else 90.0)
        spot = free_spot(0.5 * s)
        if not spot:
            return
        PLACED.append((spot[0], spot[1], 0.5 * s))
        y = 0.5 * s * math.sin(math.radians(th)) + d["hw"] * s * math.cos(math.radians(th))
        paint(it, "tyre", grey(0.02, 0.12))
        if "hub" in it["shaders"]:
            paint(it, "hub", grey(0.4, 0.75) if random.random() < 0.8 else rnd_brick_colour()[1])
        put(it, spot[0], y, spot[1], tilt=(th, 0, 0), scale=(s, s, s))
    elif g == "beam":
        spot = free_spot(d["len"] / 2)
        if not spot:
            return
        PLACED.append((spot[0], spot[1], d["len"] / 2))
        paint(it, "body", grey(0.35, 0.75) if random.random() < 0.4 else (grey(0.02, 0.08) if random.random() < 0.5 else rnd_brick_colour()[1]))
        put(it, spot[0], d["h"] / 2, spot[1])
    elif g in ("axle", "pin"):
        spot = free_spot(d["len"] / 2)
        if not spot:
            return
        PLACED.append((spot[0], spot[1], d["len"] / 2))
        paint(it, "body", random.choice([grey(0.02, 0.08), grey(0.4, 0.7), (0.6, 0.1, 0.1), (0.1, 0.2, 0.6)]))
        put(it, spot[0], 0.24 if g == "axle" else 0.3, spot[1])
    elif g == "sticker":  # flat label on the table
        put(it, random.uniform(-15, 15), 0.06, random.uniform(-15, 15), scale=(random.uniform(3, 8), 1, random.uniform(2, 5)))
    elif g == "sheet":  # a sheet of coloured paper under the parts
        import colorsys

        paint(it, "body", colorsys.hsv_to_rgb(random.random(), random.uniform(0.15, 0.6), random.uniform(0.75, 1.0)))
        f = random.uniform(0.6, 1.2)
        put(it, random.uniform(-8, 8), 0.03, random.uniform(-8, 8), scale=(f, 1, f))
    elif g == "bag":  # tall, mostly at the edge of the picture
        a, r = random.uniform(0, 2 * math.pi), random.uniform(14, 26)
        paint(it, "body", grey(0.75, 0.95))
        paint(it, "strap", grey(0.02, 0.1))
        put(it, r * math.cos(a), 0.0, r * math.sin(a))
    elif g.startswith("obj_"):  # an everyday object or look-alike part
        _, _, chance, most, (lo, hi), rest, rad = it["cfg"]
        sc = random.uniform(lo, hi)
        spot = free_spot(rad * sc)
        if not spot:
            return
        PLACED.append((spot[0], spot[1], rad * sc))
        paint(it, "body", random.choice([rnd_brick_colour()[1], grey(0.03, 0.9), rnd_brick_colour()[1]]))
        flip = (180, 0, 0) if g in ("obj_cap", "obj_coin", "obj_gear") and random.random() < 0.3 else (0, 0, 0)
        put(it, spot[0], rest * sc, spot[1], tilt=flip, scale=(sc, sc, sc))
    elif g == "cable":
        paint(it, "body", random.choice([grey(0.02, 0.1), grey(0.8, 0.95), grey(0.3, 0.5)]))
        put(it, random.uniform(-10, 10), d["rad"], random.uniform(-10, 10))


# how often each kind of decoy shows up: (chance per picture, most copies in one picture)
GROUPS = {"tyre": (0.35, 2), "sticker": (0.45, 3), "sheet": (0.25, 1), "bag": (0.15, 1), "cable": (0.2, 1),
          "beam": (0.35, 3), "axle": (0.25, 2), "pin": (0.25, 2)}


for _kind, _cfg in dec.OBJECTS.items():
    GROUPS[f"obj_{_kind}"] = (_cfg[2], _cfg[3])


def spawn_distractors():
    for it in DECOYS:
        hide(it)
    for g, (prob, most) in GROUPS.items():
        if random.random() >= prob:
            continue
        items = [it for it in DECOYS if it["group"] == g]
        for it in random.sample(items, min(len(items), random.randint(1, most))):
            place_decoy(it)
    k = random.randint(0, len(DIST))
    for i, it in enumerate(DIST):
        if i >= k:
            hide(it)
            continue
        spec = it["spec"]
        s = random.uniform(0.8, 2.6)
        sc = (s * random.uniform(0.6, 1.4), s, s * random.uniform(0.6, 1.4))
        col = tuple(random.uniform(0.15, 0.85) for _ in range(3))
        it["t"].Set(Gf.Vec3d(random.uniform(-16, 16), sc[1] * 0.5, random.uniform(-16, 16)))
        it["s"].Set(Gf.Vec3f(*sc))
        it["prim"].GetDisplayColorAttr().Set([Gf.Vec3f(*col)])
        show(it)


def degrade(img):
    """Make the picture less perfect, like a phone photo: sometimes blurred, a little noise, small brightness change."""
    im = Image.fromarray(img)
    if random.random() < 0.35:
        im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.4, 1.4)))
    a = np.asarray(im).astype(np.float32)
    a *= random.uniform(0.85, 1.15)
    a += np.random.normal(0, random.uniform(0, 5), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# ---------- 4. loop: render + write labels ----------
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

kept = skipped = 0


def collect(k):
    global kept, skipped
    img = rgb.get_data()[:, :, :3]
    out = bbox.get_data()
    id2label = out["info"]["idToLabels"]
    lines = []
    for row in out["data"]:
        label = id2label[str(int(row["semanticId"]))]["class"]
        if label not in CLASS_ID:
            continue
        if float(row["occlusionRatio"]) > args.max_hidden:
            skipped += 1
            continue
        x1, y1 = max(0, float(row["x_min"])), max(0, float(row["y_min"]))
        x2, y2 = min(W, float(row["x_max"])), min(H, float(row["y_max"]))
        if x2 - x1 < 6 or y2 - y1 < 6:
            skipped += 1
            continue
        lines.append(f"{CLASS_ID[label]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    split = "val" if random.random() < args.val else "train"
    degrade(img).save(OUT / "images" / split / f"{k:06d}.jpg", quality=random.randint(80, 95))
    (OUT / "labels" / split / f"{k:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    kept += len(lines)
    print(f"frame {k + 1}/{args.frames}: {len(lines)} boxes ({split})")


def new_scene():
    randomise_environment()
    place_camera()
    spawn_bricks()
    spawn_distractors()


def write_yaml():
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


write_yaml()


def finish():
    write_yaml()
    print(f"done: {kept} boxes written, {skipped} skipped -> {OUT}")


# Resume: continue after the last written frame instead of overwriting.
existing = [int(f.stem) for f in (OUT / "images").glob("*/*.jpg") if f.stem.isdigit()]
START = max(existing) + 1 if existing else 0
random.seed(args.seed + START)
np.random.seed(args.seed + START)
print(f"starting at frame {START} of {args.frames}")

if IN_KIT:
    import asyncio

    async def run():
        for k in range(START, args.frames):
            new_scene()
            await rep.orchestrator.step_async(rt_subframes=4)
            collect(k)
        finish()

    asyncio.ensure_future(run())
else:
    for k in range(START, args.frames):
        new_scene()
        rep.orchestrator.step(rt_subframes=4)
        collect(k)
    finish()
    app.close()
