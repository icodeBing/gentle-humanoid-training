"""Convert the checked-in, flattened training USD to a cached MuJoCo model.

Uses USD link inertias, joint frames, fixed hand points, visual meshes and the
actual eight foot collision spheres. No third-party G1 approximation is used.
PhysX contact solving is necessarily replaced by MuJoCo contact solving.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USD = ROOT / 'active_adaptation/assets/G1/g1_29dof_rev_1_0_flat.usd'
DEFAULT_CONFIG = Path(__file__).with_name('isaac_settle.yaml')
ASSET_SCHEMA = 1


def resolve(mapping, name):
    found = [value for pattern, value in mapping.items() if re.fullmatch(pattern, name)]
    if len(found) != 1:
        raise ValueError(f'Expected exactly one actuator pattern for {name}, got {found}')
    return found[0]


def vector(values):
    return ' '.join(f'{float(v):.10g}' for v in values)


def quaternion(q):
    return [q.GetReal(), *q.GetImaginary()]


def build_asset(usd=DEFAULT_USD, config=DEFAULT_CONFIG, output=None):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    usd, config = Path(usd).resolve(), Path(config).resolve()
    fingerprint = hashlib.sha256(usd.read_bytes() + config.read_bytes() + str(ASSET_SCHEMA).encode()).hexdigest()
    output = Path(output) if output else Path.home() / '.cache/gentle-sim2sim' / fingerprint[:16]
    target = output / 'g1.xml'
    manifest = output / 'asset.json'
    if target.is_file() and manifest.is_file() and json.loads(manifest.read_text()).get('fingerprint') == fingerprint:
        return target
    output.mkdir(parents=True, exist_ok=True)
    meshes = output / 'meshes'
    meshes.mkdir(exist_ok=True)
    cfg = yaml.safe_load(config.read_text())
    stage = Usd.Stage.Open(str(usd))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != 'Z':
        raise ValueError('Asset converter expects meters and Z-up')
    prims = list(Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()))
    bodies = {str(p.GetPath()): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    incoming, children = {}, {p: [] for p in bodies}
    for p in prims:
        if p.GetTypeName() not in ('PhysicsRevoluteJoint', 'PhysicsFixedJoint'):
            continue
        j = UsdPhysics.Joint(p)
        parents, childs = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if len(parents) != 1 or len(childs) != 1:
            raise ValueError('Unsupported joint relation: ' + str(p.GetPath()))
        parent, child = str(parents[0]), str(childs[0])
        if child in incoming:
            raise ValueError('Asset is not a joint tree')
        incoming[child] = (parent, p)
        children[parent].append(child)
    roots = set(bodies) - set(incoming)
    if len(roots) != 1:
        raise ValueError(f'Expected one floating root, got {roots}')
    root = ET.Element('mujoco', model='isaac_settle_g1')
    ET.SubElement(root, 'compiler', angle='radian', meshdir='meshes', fusestatic='false', balanceinertia='false')
    ET.SubElement(root, 'option', timestep='.005', gravity='0 0 -9.81', integrator='implicitfast', iterations='100', tolerance='1e-10')
    defaults = ET.SubElement(root, 'default')
    ET.SubElement(defaults, 'geom', friction=vector(cfg['friction']), solref='.02 1', solimp='.9 .95 .001')
    assets = ET.SubElement(root, 'asset')
    ET.SubElement(assets, 'texture', name='grid', type='2d', builtin='checker', rgb1='.22 .27 .3', rgb2='.14 .18 .21', width='256', height='256')
    ET.SubElement(assets, 'material', name='floor_mat', texture='grid', texrepeat='3 3', texuniform='true', reflectance='.1')
    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 .1', material='floor_mat', contype='1', conaffinity='2')
    ET.SubElement(world, 'light', pos='0 -2 4', dir='0 .3 -1', directional='true')
    actuators = ET.SubElement(root, 'actuator')
    cache = UsdGeom.XformCache()
    body_xml, joint_names = {}, []
    inertias = {}

    def add_body(path, parent_xml):
        prim = bodies[path]
        if path not in incoming:
            elem = ET.SubElement(parent_xml, 'body', name=prim.GetName(), pos=f'0 0 {cfg["root_height"]}')
            ET.SubElement(elem, 'freejoint', name='floating_base_joint')
        else:
            _, p = incoming[path]
            j = UsdPhysics.Joint(p)
            pos1, rot1 = j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()
            if np.linalg.norm(pos1) > 1e-7 or np.linalg.norm(np.array(quaternion(rot1)) - [1, 0, 0, 0]) > 1e-6:
                raise ValueError('Non-identity child joint frame requires an explicit converter extension')
            elem = ET.SubElement(parent_xml, 'body', name=prim.GetName(), pos=vector(j.GetLocalPos0Attr().Get()), quat=vector(quaternion(j.GetLocalRot0Attr().Get())))
            if p.GetTypeName() == 'PhysicsRevoluteJoint':
                rev = UsdPhysics.RevoluteJoint(p)
                axis = {'X': [1, 0, 0], 'Y': [0, 1, 0], 'Z': [0, 0, 1]}[rev.GetAxisAttr().Get()]
                name = p.GetName()
                effort = resolve(cfg['effort_limit_sim'], name)
                ET.SubElement(elem, 'joint', name=name, type='hinge', axis=vector(axis),
                              range=vector(np.deg2rad([rev.GetLowerLimitAttr().Get(), rev.GetUpperLimitAttr().Get()])),
                              armature=str(resolve(cfg['armature'], name)), damping='0', frictionloss='0',
                              actuatorfrcrange=vector([-effort, effort]))
                ET.SubElement(actuators, 'position', name=name, joint=name, kp=str(resolve(cfg['stiffness'], name)),
                              kv=str(resolve(cfg['damping'], name)), forcerange=vector([-effort, effort]))
                joint_names.append(name)
        mass_api = UsdPhysics.MassAPI(prim)
        mass = mass_api.GetMassAttr().Get()
        com = mass_api.GetCenterOfMassAttr().Get()
        diag = mass_api.GetDiagonalInertiaAttr().Get()
        axes = mass_api.GetPrincipalAxesAttr().Get()
        # The three 5g mimic links have no authored inertia or collision.
        # Give them a 1cm solid-sphere inertia, at their own link origin.
        if not diag or min(diag) <= 0:
            diag = [.4 * mass * .01 ** 2] * 3
            com, axes = Gf.Vec3f(0), Gf.Quatf(1)
        ET.SubElement(elem, 'inertial', pos=vector(com), mass=str(mass), diaginertia=vector(diag), quat=vector(quaternion(axes)))
        inertias[prim.GetName()] = dict(mass=mass, com=list(com), diagonal_inertia=list(diag))
        body_xml[path] = elem
        for child in children[path]:
            add_body(child, elem)
    add_body(next(iter(roots)), world)
    collision_count = mesh_count = 0
    for p in prims:
        if not (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Sphere)):
            continue
        path = str(p.GetPath())
        ancestors = [b for b in bodies if path.startswith(b + '/')]
        if not ancestors:
            continue
        body_path = max(ancestors, key=len)
        transform = cache.GetLocalToWorldTransform(p) * cache.GetLocalToWorldTransform(bodies[body_path]).GetInverse()
        collision = '/collisions/' in path
        if p.IsA(UsdGeom.Sphere):
            if not collision:
                continue
            pos = transform.ExtractTranslation()
            # Current asset uses unscaled collision spheres.
            scale = np.linalg.norm(np.array(transform)[:3, :3], axis=1)
            if not np.allclose(scale, 1):
                raise ValueError('Scaled collision sphere not supported')
            ET.SubElement(body_xml[body_path], 'geom', name=f'foot_collision_{collision_count}', type='sphere',
                          pos=vector(pos), size=str(UsdGeom.Sphere(p).GetRadiusAttr().Get()),
                          contype='2', conaffinity='1', group='3', rgba='.2 .5 .8 .6')
            collision_count += 1
        elif p.IsA(UsdGeom.Mesh):
            if collision:
                raise ValueError('Unexpected collision mesh; do not silently approximate it')
            mesh = UsdGeom.Mesh(p)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            matrix = np.asarray(transform)
            points = points @ matrix[:3, :3] + matrix[3, :3]
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            name = f'visual_{mesh_count}'
            file = meshes / f'{name}.obj'
            with file.open('w') as stream:
                for point in points:
                    stream.write('v ' + vector(point) + '\n')
                offset = 0
                reverse = mesh.GetOrientationAttr().Get() == 'leftHanded'
                for count in counts:
                    poly = indices[offset:offset+count] + 1
                    if reverse:
                        poly = poly[::-1]
                    for i in range(1, count-1):
                        stream.write(f'f {poly[0]} {poly[i]} {poly[i+1]}\n')
                    offset += count
            ET.SubElement(assets, 'mesh', name=name, file=file.name)
            color = '.18 .2 .23 1' if any(k in path for k in ['pelvis/visuals/pelvis/', 'head', 'rubber', 'ankle_roll']) else '.65 .68 .72 1'
            ET.SubElement(body_xml[body_path], 'geom', type='mesh', mesh=name, contype='0', conaffinity='0', group='2', rgba=color, density='0')
            mesh_count += 1
    if len(joint_names) != 29 or collision_count != 8:
        raise ValueError(f'Unexpected asset topology: {len(joint_names)} joints, {collision_count} colliders')
    ET.indent(root)
    ET.ElementTree(root).write(target, encoding='unicode')
    manifest.write_text(json.dumps(dict(fingerprint=fingerprint, source=str(usd), schema=ASSET_SCHEMA,
                                       joints=joint_names, inertias=inertias, foot_spheres=collision_count, meshes=mesh_count,
                                       mimic_inertia='5g links use 1cm solid-sphere fallback; USD has no authored inertia'), indent=2))
    print(f'[Asset] Built from training USD: {target}', flush=True)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usd', type=Path, default=DEFAULT_USD)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    print(build_asset(args.usd, args.config, args.output))
