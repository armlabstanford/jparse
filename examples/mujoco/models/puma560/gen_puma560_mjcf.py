"""Generate puma560.xml (MJCF) from the nimasarli/puma560_description URDF.

The URDF only carries kinematics + visual STL meshes (inches). This script keeps
its link tree / joint placements verbatim and adds what a dynamic
MuJoCo model needs:
  * link masses from Armstrong et al. / Corke's PUMA 560 model (inertia is then
    derived by MuJoCo from each link's mesh volume);
  * joint limits from Corke (the URDF's +-90 deg everywhere are placeholders);
  * reflected motor inertia Jm*G^2 as joint armature and viscous friction B*G^2
    as joint damping (Corke's DH.Puma560 values).

Usage:  python gen_puma560_mjcf.py path/to/puma560_robot.urdf [white|black] > puma560.xml
"""
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Corke DH.Puma560, per DH link 1..6.  Masses: link 1 is 0 in Corke (rotates
# about vertical, only Izz matters) -> use 10 kg so the body is well-posed.
MASS = {"link2": 10.0, "link3": 17.4, "link4": 4.8, "link5": 0.82, "link6": 0.34, "link7": 0.09}
QLIM_DEG = {"j1": 160, "j2": 110, "j3": 135, "j4": 266, "j5": 100, "j6": 266}
JM = {"j1": 200e-6, "j2": 200e-6, "j3": 200e-6, "j4": 33e-6, "j5": 33e-6, "j6": 33e-6}
G = {"j1": -62.61, "j2": 107.82, "j3": -53.71, "j4": 76.04, "j5": 71.92, "j6": 76.69}
B = {"j1": 1.48e-3, "j2": 0.817e-3, "j3": 1.38e-3, "j4": 71.2e-6, "j5": 82.6e-6, "j6": 36.7e-6}
# Two real liveries (the URDF's blue/red/green are placeholders):
#  * "white": the common late-production / Westinghouse-Staubli-era look — off-white
#    arm with black wrist and grey base (matches the Webots and RoboDK models;
#    RoboDK render samples RGB ~228 body, ~57 wrist, ~152 base).
#  * "black": original Unimation livery from photos of the NASA PUMA and the
#    Deutsches Museum Unimate 500 PUMA (matte black arm ~RGB 16-41, black wrist).
# Upper-arm housing with texcoords + decal (see make_arm_decal.py); white livery only.
DECAL_MESH = {"link3": "puma_link3.obj"}
DECAL_LINK = {"white": {"link3": "decal"}, "black": {}}

LIVERIES = {
    "white": ({"body": "0.89 0.89 0.88 1", "base": "0.60 0.60 0.60 1", "wrist": "0.20 0.20 0.20 1"},
              {"link1": "base", "link2": "base", "link6": "wrist", "link7": "wrist"}),
    "black": ({"body": "0.13 0.13 0.14 1", "base": "0.20 0.20 0.21 1", "wrist": "0.07 0.07 0.07 1"},
              {"link1": "base", "link2": "base", "link6": "wrist", "link7": "wrist"}),
}


def origin(el):
    if el is None:
        return np.zeros(3), np.array([1.0, 0, 0, 0])
    xyz = np.array([float(v) for v in el.get("xyz", "0 0 0").split()])
    rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]
    q = Rot.from_euler("xyz", rpy).as_quat()  # x y z w
    return xyz, np.array([q[3], q[0], q[1], q[2]])  # w x y z


def f(v):
    return " ".join(f"{x:.6g}" for x in v)


def main(urdf_path, livery="white"):
    COLOR, LINK_COLOR = LIVERIES[livery]
    global DECAL_MESH
    if livery != "white":
        DECAL_MESH = {}
    root = ET.parse(urdf_path).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = root.findall("joint")
    child_joint = {j.find("child").get("link"): j for j in joints}

    out = ['<mujoco model="puma560">',
           '  <compiler angle="radian" meshdir="meshes" texturedir="textures" autolimits="true"/>',
           '  <option gravity="0 0 -9.81" timestep="0.002"/>',
           '  <default>',
           '    <joint type="hinge" limited="true"/>',
           '    <geom type="mesh" contype="0" conaffinity="0" group="1"/>',
           '  </default>',
           '  <asset>']
    for name in links:
        mesh = links[name].find("visual/geometry/mesh")
        fn = mesh.get("filename").split("/")[-1]
        if name in DECAL_MESH:  # UV-mapped copy written by make_arm_decal.py
            fn = DECAL_MESH[name]
        out.append(f'    <mesh name="{name}_mesh" file="{fn}" scale="{mesh.get("scale")}"/>')
    for c, rgba in COLOR.items():
        out.append(f'    <material name="{c}" rgba="{rgba}" specular="0.15" shininess="0.2"/>')
    if livery == "white":
        out.append('    <texture name="arm_decal" type="2d" file="arm_decal.png"/>')
        out.append('    <material name="decal" texture="arm_decal" specular="0.15" shininess="0.2"/>')
    out += ['  </asset>', '  <worldbody>']

    def emit(name, depth):
        ind = "  " * depth
        j = child_joint.get(name)
        if j is None:
            out.append(f'{ind}<body name="{name}">')
        else:
            pos, quat = origin(j.find("origin"))
            out.append(f'{ind}<body name="{name}" pos="{f(pos)}" quat="{f(quat)}">')
            jn = j.get("name")
            lim = np.radians(QLIM_DEG[jn])
            out.append(f'{ind}  <joint name="{jn}" axis="{j.find("axis").get("xyz")}" '
                       f'range="{-lim:.6g} {lim:.6g}" armature="{JM[jn]*G[jn]**2:.4g}" '
                       f'damping="{B[jn]*G[jn]**2:.4g}"/>')
        vis = links[name].find("visual")
        vpos, vquat = origin(vis.find("origin"))
        mat = DECAL_LINK[livery].get(name) or LINK_COLOR.get(name, "body")
        mass = f' mass="{MASS[name]}"' if name in MASS else ""
        out.append(f'{ind}  <geom mesh="{name}_mesh" pos="{f(vpos)}" quat="{f(vquat)}" '
                   f'material="{mat}"{mass}/>')
        if name == "link7":
            out.append(f'{ind}  <site name="flange" pos="0 0 0" size="0.005" rgba="1 1 0 1"/>')
        for jj in joints:
            if jj.find("parent").get("link") == name:
                emit(jj.find("child").get("link"), depth + 1)
        out.append(f'{ind}</body>')

    emit("link1", 2)
    out += ['  </worldbody>', '  <actuator>']
    # Joint velocity servos (tau = kv (v_cmd - v)); gains follow the reflected
    # inertia (Jm G^2 ~ 0.6-2.3 for the big joints, ~0.2 for the wrist) and are
    # sized so the servo dominates Corke's viscous friction B G^2 (up to 9.5).
    for jn in QLIM_DEG:
        kv = 300.0 if jn in ("j1", "j2", "j3") else 30.0
        out.append(f'    <velocity name="{jn}_vel" joint="{jn}" kv="{kv}"/>')
    out += ['  </actuator>', '</mujoco>']
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:3])
