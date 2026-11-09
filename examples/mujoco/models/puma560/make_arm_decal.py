"""Give the PUMA 560 upper-arm housing (link3) a UV map and a decal texture.

The URDF's STL meshes carry no texture coordinates, so this script planar-projects
the housing onto its flat side faces (normal = +/-z in the mesh frame, the j2/j3
axis direction) and writes meshes/puma_link3.obj with per-corner texcoords. Faces
on the -z side get u mirrored so the lettering reads correctly from both sides.
The texture (textures/arm_decal.png) is the production livery: off-white with a
black stripe along the lower edge and "UNIMATE / PUMA 560" lettering, as on the
1986 Unimate photo and the RoboDK/Webots models.

Usage: python make_arm_decal.py   (run from models/puma560)
"""
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

BODY_RGB = (227, 227, 224)
MARGIN = 0.06  # texture border kept plain so edge faces (which map to the outline) stay white

mesh = trimesh.load("meshes/puma_link3.stl")
v, f = mesh.vertices, mesh.faces
lo, hi = v.min(0), v.max(0)
ext = hi - lo
print("link3 bounds (inches):", lo.round(2), hi.round(2))

# --- UVs: u along the arm's long axis (x), v along its height (y) --------------
uv_all = (v[:, :2] - lo[:2]) / ext[:2]
normals = mesh.face_normals
lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
vt = []
faces_out = []
for fi, tri in enumerate(f):
    flip = normals[fi][2] < 0
    idx = []
    for vi in tri:
        u, w = uv_all[vi]
        if flip:
            u = 1.0 - u
        vt.append(f"vt {u:.6f} {w:.6f}")
        idx.append((vi + 1, len(vt)))
    faces_out.append("f " + " ".join(f"{a}/{b}" for a, b in idx))
with open("meshes/puma_link3.obj", "w") as fh:
    fh.write("\n".join(lines + vt + faces_out) + "\n")
print(f"wrote meshes/puma_link3.obj ({len(v)} verts, {len(f)} faces, {len(vt)} texcoords)")

# --- texture ------------------------------------------------------------------
W = 2048
H = int(W * ext[1] / ext[0])
img = Image.new("RGB", (W, H), BODY_RGB)
d = ImageDraw.Draw(img)
m = int(MARGIN * H)
# black stripe along the lower long edge
stripe_h = int(0.11 * H)
d.rectangle([int(0.18 * W), H - m - stripe_h, int(0.92 * W), H - m], fill=(25, 25, 25))
# lettering above the stripe
bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
big = ImageFont.truetype(bold, int(0.21 * H))
small = ImageFont.truetype(bold, int(0.10 * H))
x0 = int(0.34 * W)
d.text((x0, int(0.30 * H)), "UNIMATE", font=big, fill=(190, 25, 25))
d.text((x0, int(0.56 * H)), "PUMA 560", font=small, fill=(25, 25, 25))
# MuJoCo samples v=0 at the top image row for this projection, so no vertical flip is needed.
img.save("textures/arm_decal.png")
print(f"wrote textures/arm_decal.png {W}x{H}")
