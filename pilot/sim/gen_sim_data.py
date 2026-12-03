# Generates labelled synthetic LEGO images with Isaac Sim + Replicator and writes them in YOLO format.
# Run with Isaac Sim's own Python (NOT the .venv):
#   cd /home/saumy/Desktop
#   ./python.sh "/home/saumy/KuantumCERN Project/pilot/sim/gen_sim_data.py" --frames 20 --out test20
#
# What it does for every frame:
#   1. throw away the bricks of the previous frame, pick 3-12 new bricks from the 24 in the kit
#   2. lay them flat on a table at random positions and rotations (no overlap)
#   3. randomise table colour, lights, camera position, a few distractor objects
#   4. render the picture and ask Replicator for each brick's box (+ how much of it is hidden)
#   5. write  images/<split>/n.jpg  and  labels/<split>/n.txt  ("class xc yc w h", fractions of the picture)
import argparse
import math
import random
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--out", default="test20", help="folder name inside pilot/ml/dataset_sim/")
ap.add_argument("--size", type=int, default=640, help="square picture size in pixels")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val", type=float, default=0.1, help="fraction of frames that go to the val split")
ap.add_argument("--max_hidden", type=float, default=0.6, help="skip bricks hidden more than this (0..1)")

# Inside the Isaac GUI (Script Editor) there is no command line and no __file__: edit this line instead.
GUI_FRAMES, GUI_OUT, GUI_SEED = 3000, "full", 1
try:
    import omni.kit.app  # only importable when Kit is already running, i.e. inside the GUI

    IN_KIT = omni.kit.app.get_app() is not None
except ImportError:
    IN_KIT = False
args = ap.parse_args(["--frames", str(GUI_FRAMES), "--out", GUI_OUT, "--seed", str(GUI_SEED)] if IN_KIT else None)

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # Script Editor without __file__
    HERE = Path("/home/saumy/KuantumCERN Project/pilot/sim")
if not (HERE.parent / "3DLego" / "Lego_Bricks" / "scene.usdc").exists():
    # The Script Editor runs a temporary copy of this file (/tmp/carb.../script_*.py), so __file__ points into /tmp.
    HERE = Path("/home/saumy/KuantumCERN Project/pilot/sim")
SCENE_USD = str(HERE.parent / "3DLego" / "Lego_Bricks" / "scene.usdc")  # the original is only READ, never saved
OUT = HERE.parent / "ml" / "dataset_sim" / args.out
KIT = "/scene/Meshes/Sketchfab_model/_988ed4b78d241e6b057f3780e0486d4_fbx/RootNode/KIT"

# Standalone: Isaac Sim must be started before any omni import. Inside the GUI it is already running.
if not IN_KIT:
    from isaacsim import SimulationApp

    # The default headless experience (isaacsim.exp.base.python.kit) fails on this install (extension version conflict).
    app = SimulationApp({
        "headless": True,
        "renderer": "RaytracedLighting",  # RTX real-time, fast enough
        "experience": "/home/saumy/Desktop/apps/isaacsim.exp.full.kit",
    })

import numpy as np
import omni.replicator.core as rep
import omni.replicator.core.functional as rep_functional
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

random.seed(args.seed)
np.random.seed(args.seed)

# ---------- 1. class scheme: kit prim name  ->  class name ----------
# "Dark_Blue", "Blue", "Baby_Blue" are all "blue" (your decision). The others are grouped the same way.
COLOUR = {
    "Dark_Blue": "blue", "Blue": "blue", "Baby_Blue": "lightblue",  # pale blue is NOT the mirror colour: keep it apart
    "Red": "red", "Dark_Red": "red",
    "Green": "green", "Lime": "green", "Olive_Green": "green",
    "Yellow": "yellow", "Dark_Yellow": "orange", "Orange": "orange",  # Dark_Yellow renders amber (#FBAB17), so it counts as orange
    "Baby_Pink": "pink", "Dark_Pink": "pink",
    "Violet": "purple", "Purple": "purple", "Baby_Violet": "purple",
    "Baby_Turquoise": "turquoise", "Dark_Turquoise": "turquoise",
    "White": "white", "Grey": "gray", "Baby_Grey": "gray", "Black": "black", "Brown": "brown",
    "Transparent": "transparent",
}


def class_of(prim_name: str) -> str:
    # "Brick_2x4_Dark_Blue" -> kind "Brick", grid "2x4", colour token "Dark_Blue"
    m = re.match(r"(Brick|Plane)_(\d+x\d+)_(.+)$", prim_name)
    kind = "brick" if m.group(1) == "Brick" else "plate"  # the kit calls plates "Plane"
    return f"{COLOUR[m.group(3)]}_{kind}_{m.group(2)}"


# ---------- 2. build the stage ----------
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)  # same as the brick file
UsdGeom.SetStageMetersPerUnit(stage, 0.01)  # 1 unit = 1 cm
UsdGeom.Xform.Define(stage, "/World")

# The whole kit once, hidden: it only exists so the materials (/scene/Materials/...) can be found by the copies.
lib = stage.DefinePrim("/scene")
lib.GetReferences().AddReference(SCENE_USD)
assert stage.GetPrimAtPath("/scene/Meshes").IsValid(), f"brick file did not load: {SCENE_USD}"
UsdGeom.Imageable(stage.GetPrimAtPath("/scene/Meshes")).MakeInvisible()

# Real LEGO is glossy ABS plastic, but the file's materials are very matte (roughness 0.96). Collect them so we can fix that per frame.
ROUGH = [a for q in Usd.PrimRange(stage.GetPrimAtPath("/scene/Materials")) for a in q.GetAttributes() if a.GetName() == "inputs:roughness"]
assert ROUGH, "no roughness inputs found on the brick materials"

# Names of the 24 bricks in the file.
src = Usd.Stage.Open(SCENE_USD)
BRICKS = sorted(c.GetName() for c in src.GetPrimAtPath(KIT).GetChildren())
# Which material each brick uses (read from the file). A copy of one brick loses this link, so we re-bind it below.
MAT = {}
for n in BRICKS:
    for q in Usd.PrimRange(src.GetPrimAtPath(f"{KIT}/{n}")):
        if q.GetTypeName() == "Mesh":
            t = q.GetRelationship("material:binding").GetTargets()
            if t:
                MAT[n] = t[0]
assert len(MAT) == len(BRICKS), f"no material found for: {[n for n in BRICKS if n not in MAT]}"
CLASSES = sorted({class_of(n) for n in BRICKS})
CLASS_ID = {c: i for i, c in enumerate(CLASSES)}
print(f"{len(BRICKS)} bricks -> {len(CLASSES)} classes")

# Brick footprints (cm) from the file, to keep copies from overlapping.
FOOT = {}
for n in BRICKS:
    g = re.search(r"(\d+)x(\d+)", n)
    FOOT[n] = (int(g.group(1)) * 0.8, int(g.group(2)) * 0.8)  # 1 stud = 0.8 cm


def radius(n):
    return 0.5 * math.hypot(*FOOT[n])


# Table: a big flat box whose top is at y = 0 (the bricks' base is at y = 0).
table = UsdGeom.Cube.Define(stage, "/World/Table")
table.GetSizeAttr().Set(1.0)
tx = UsdGeom.Xformable(table.GetPrim())
tx.AddTranslateOp().Set(Gf.Vec3d(0, -0.5, 0))
tx.AddScaleOp().Set(Gf.Vec3f(300, 1, 300))


def make_material(path, colour, rough):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat, sh


table_mat, table_sh = make_material("/World/Looks/Table", (0.5, 0.4, 0.3), 0.6)
UsdShade.MaterialBindingAPI.Apply(table.GetPrim()).Bind(table_mat)

# Lights: a dome (soft light from everywhere) + one sphere light (makes shadows).
dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
spot = UsdLux.SphereLight.Define(stage, "/World/Lamp")
spot.CreateRadiusAttr(8.0)
lamp_x = UsdGeom.Xformable(spot.GetPrim())
lamp_t = lamp_x.AddTranslateOp()

# Camera, roughly a phone: ~65 degrees field of view.
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.GetHorizontalApertureAttr().Set(20.955)
cam.GetVerticalApertureAttr().Set(20.955)
cam.GetFocalLengthAttr().Set(16.4)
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
    if kind < 0.35:  # wood
        base = random.uniform(0.25, 0.65)
        return (base, base * random.uniform(0.6, 0.8), base * random.uniform(0.35, 0.55))
    if kind < 0.65:  # grey / white / black
        v = random.uniform(0.05, 0.95)
        return (v, v, v)
    return tuple(random.uniform(0.1, 0.9) for _ in range(3))  # anything, including blue (hard case for the mirror)


def randomise_environment():
    table_sh.GetInput("diffuseColor").Set(Gf.Vec3f(*rnd_table_colour()))
    table_sh.GetInput("roughness").Set(random.uniform(0.3, 0.9))
    gloss = random.uniform(0.2, 0.45)  # real ABS: shiny, with highlights (the file says 0.96 = chalk)
    for a in ROUGH:
        a.Set(min(0.9, max(0.1, gloss + random.uniform(-0.05, 0.05))))
    warm = random.uniform(0.8, 1.0)
    dome.CreateIntensityAttr(random.uniform(300, 1500))
    dome.CreateColorAttr(Gf.Vec3f(1.0, warm, warm * random.uniform(0.85, 1.0)))
    spot.CreateIntensityAttr(random.uniform(0, 80000))
    lamp_t.Set(Gf.Vec3d(random.uniform(-40, 40), random.uniform(40, 90), random.uniform(-40, 40)))


def place_camera():
    dist = random.uniform(16, 32)
    elev = math.radians(random.uniform(35, 85))  # 90 = straight down
    azim = random.uniform(0, 2 * math.pi)
    eye = Gf.Vec3d(dist * math.cos(elev) * math.cos(azim), dist * math.sin(elev), dist * math.cos(elev) * math.sin(azim))
    target = Gf.Vec3d(random.uniform(-2, 2), 0, random.uniform(-2, 2))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 1, 0))
    cam_op.Set(view.GetInverse())


# ---------- 3b. a FIXED set of prims, created once ----------
# The first version deleted and re-created every brick each frame. The Isaac renderer crashed (segfault in librtx.scenedb),
# so now the scene never changes structure: we create the bricks once and only hide / move / rotate them.
COPIES = 2  # at most this many bricks of the same kind in one picture
POOL = []
UsdGeom.Xform.Define(stage, "/World/Bricks")
for name in BRICKS:
    for c in range(COPIES):
        prim = stage.DefinePrim(f"/World/Bricks/{name}_{c}")
        prim.GetReferences().AddReference(SCENE_USD, Sdf.Path(f"{KIT}/{name}"))  # a copy of that one brick
        # Re-bind the colour: USD drops bindings that point outside the copied subtree, which left bricks gray.
        material = UsdShade.Material(stage.GetPrimAtPath(MAT[name]))
        for q in Usd.PrimRange(prim):
            if q.GetTypeName() == "Mesh":
                UsdShade.MaterialBindingAPI.Apply(q).Bind(material)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()  # forget the grid position the brick had in the file
        rep_functional.modify.semantics(prim, {"class": [class_of(name)]}, mode="replace")  # <- the label, set once
        POOL.append({"name": name, "prim": prim, "t": xf.AddTranslateOp(), "r": xf.AddRotateYOp()})

DIST = []  # distractor shapes, also fixed
UsdGeom.Xform.Define(stage, "/World/Distractors")
for i, shape in enumerate([UsdGeom.Cube, UsdGeom.Cylinder, UsdGeom.Sphere, UsdGeom.Cube]):
    prim = shape.Define(stage, f"/World/Distractors/d{i}")
    xf = UsdGeom.Xformable(prim.GetPrim())
    DIST.append({"prim": prim, "t": xf.AddTranslateOp(), "s": xf.AddScaleOp()})


def hide(item):
    item["t"].Set(Gf.Vec3d(0, -1000, 0))  # parked far below the table AND invisible: it cannot end up in a picture
    UsdGeom.Imageable(item["prim"].GetPrim()).MakeInvisible()


def show(item):
    UsdGeom.Imageable(item["prim"].GetPrim()).MakeVisible()


def spawn_bricks():
    for it in POOL:
        hide(it)
    free = {n: [it for it in POOL if it["name"] == n] for n in BRICKS}
    placed = []  # (x, z, radius)
    n = random.randint(3, 12)
    span = 4 + 0.7 * n  # the area grows with the number of bricks (bricks must stay big enough in the picture)
    for _ in range(n):
        name = random.choice([k for k in BRICKS if free[k]])
        r = radius(name)
        for _try in range(60):  # try to find a free spot
            x, z = random.uniform(-span, span), random.uniform(-span, span)
            if all(math.hypot(x - px, z - pz) > r + pr + 0.15 for px, pz, pr in placed):
                break
        else:
            continue
        placed.append((x, z, r))
        it = free[name].pop()
        it["t"].Set(Gf.Vec3d(x, 0, z))
        it["r"].Set(random.uniform(0, 360))
        show(it)


def spawn_distractors():
    k = random.randint(0, 4)
    for i, it in enumerate(DIST):
        if i >= k:
            hide(it)
            continue
        s = random.uniform(1.5, 4)
        it["t"].Set(Gf.Vec3d(random.uniform(-18, 18), s * 0.5, random.uniform(-18, 18)))
        it["s"].Set(Gf.Vec3f(s * random.uniform(0.3, 1.5), s, s * random.uniform(0.3, 1.5)))
        it["prim"].GetDisplayColorAttr().Set([Gf.Vec3f(*[random.random() for _ in range(3)])])
        show(it)


# ---------- 4. loop: render + write labels ----------
for sub in ("images/train", "images/val", "labels/train", "labels/val"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)

kept = skipped = 0


def collect(k):
    """Read the annotators of the frame just rendered and write picture + label file."""
    global kept, skipped
    img = rgb.get_data()[:, :, :3]
    out = bbox.get_data()
    id2label = out["info"]["idToLabels"]
    lines = []
    for row in out["data"]:
        label = id2label[str(int(row["semanticId"]))]["class"]
        if label not in CLASS_ID:
            continue
        if float(row["occlusionRatio"]) > args.max_hidden:  # mostly hidden: a box here would teach the model to hallucinate
            skipped += 1
            continue
        x1, y1 = max(0, float(row["x_min"])), max(0, float(row["y_min"]))
        x2, y2 = min(W, float(row["x_max"])), min(H, float(row["y_max"]))
        if x2 - x1 < 6 or y2 - y1 < 6:  # too small to see
            skipped += 1
            continue
        lines.append(f"{CLASS_ID[label]} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    split = "val" if random.random() < args.val else "train"
    Image.fromarray(img).save(OUT / "images" / split / f"{k:06d}.jpg", quality=92)
    (OUT / "labels" / split / f"{k:06d}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    kept += len(lines)
    print(f"frame {k + 1}/{args.frames}: {len(lines)} boxes ({split})")


def new_scene():
    randomise_environment()
    place_camera()
    spawn_bricks()
    spawn_distractors()


def write_yaml():
    # ---------- 5. data.yaml for training (written at the start too, so a stopped run is still usable) ----------
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")


write_yaml()


def finish():
    write_yaml()
    print(f"done: {kept} boxes written, {skipped} skipped -> {OUT}")


# Resume: if the run was stopped (or Isaac crashed), start again from the next frame number instead of overwriting.
existing = [int(f.stem) for f in (OUT / "images").glob("*/*.jpg") if f.stem.isdigit()]
START = max(existing) + 1 if existing else 0
random.seed(args.seed + START)  # a different random stream than the frames already written
np.random.seed(args.seed + START)
print(f"starting at frame {START} of {args.frames}")

if IN_KIT:
    # In the GUI the app keeps running, so we must not block it: render with the async step.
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
        rep.orchestrator.step(rt_subframes=4)  # render (a few sub-frames so lights/materials settle)
        collect(k)
    finish()
    app.close()
