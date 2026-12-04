"""CPU deployment contract, USD asset parity and optional real-policy tests."""
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim2sim.build_asset import build_asset, DEFAULT_CONFIG, DEFAULT_USD, resolve
from sim2sim.control import ActionProcessor, Proprioception, envelope
from sim2sim.runtime import Simulation, Load, draw_trajectory
from sim2sim.interaction import ConstantForce
from sim2sim.trajectory import RootTrajectory


def metadata():
    terms = {'command': {}, 'heading_command': {}, 'target_joint_pos_obs': {},
             'target_projected_gravity_b': {}, 'root_linvel_b': {'ema': .2}}
    for key in ['root_linvel_history', 'root_ang_vel_history', 'projected_gravity_history', 'joint_pos_history']:
        terms[key] = {'history_steps': [0, 1, 2, 3, 4, 8] if key == 'joint_pos_history' else [0, 1, 2, 3, 4], 'noise_std': 0.}
    terms['prev_actions'] = {'steps': 3}
    return dict(observation_terms=terms, default_joint_pos=list(np.arange(29) * .01),
                resolved_action_scaling=[.5]*29, joint_names=[f'j{i}' for i in range(29)],
                action_joint_names=[f'j{i}' for i in reversed(range(29))])


class ControlTests(unittest.TestCase):
    def test_returning_to_origin_preserves_walked_distance(self):
        trail = RootTrajectory([0, 0, .78], max_points=5, spacing=.1)
        for xy in [[1, 0], [1, 1], [0, 1], [0, 0]]:
            trail.update([*xy, .9])
        self.assertAlmostEqual(trail.displacement, 0.)
        self.assertAlmostEqual(trail.path_length, 4.)
        for x in range(1, 101):
            trail.update([x, 0, .78])
        self.assertLessEqual(len(trail.points), 5)
        self.assertAlmostEqual(trail.path_length, 104.)
        np.testing.assert_array_equal(trail.display_points()[0], [0, 0])
        np.testing.assert_array_equal(trail.display_points()[-1], [100, 0])
        # A long trail fits within the available visualization geometry.
        scene = mujoco.MjvScene(mujoco.MjModel.from_xml_string('<mujoco/>'), maxgeom=4)
        draw_trajectory(scene, trail)
        self.assertLessEqual(scene.ngeom, 4)

    def setUp(self):
        self.meta = metadata()
        self.cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())

    def test_exported_point_selects_link_or_legacy_com_velocity(self):
        sim = SimpleNamespace(rotation=np.eye(3),root=0,
            data=SimpleNamespace(qvel=np.array([1.,2.,3.,0.,0.,2.]),
                                 xipos=np.array([[.2,0.,0.]]),xpos=np.zeros((1,3))))
        sim.meta={'root_velocity_point':'link'}
        np.testing.assert_allclose(Simulation.velocity(sim)[0],[1,2,3])
        sim.meta={}
        np.testing.assert_allclose(Simulation.velocity(sim)[0],[1,2.4,3])

    def test_action_joint_mapping_and_substep_delay(self):
        action = ActionProcessor(self.meta, self.cfg, 4, delay=2)
        raw = np.linspace(-1, 1, 29)
        action.begin(raw)
        np.testing.assert_array_equal(action.target(0), self.meta['default_joint_pos'])
        np.testing.assert_array_equal(action.target(1), self.meta['default_joint_pos'])
        expected = np.array(self.meta['default_joint_pos']) + .9 * .5 * raw[::-1]
        np.testing.assert_allclose(action.target(2), expected)
        np.testing.assert_allclose(action.buffer[0], raw)
        np.testing.assert_allclose(action.target(3), np.array(self.meta['default_joint_pos']) + .99 * .5 * raw[::-1])

    def test_344_dim_history_heading_and_ema(self):
        obs = Proprioception(self.meta, np.ones(29), np.eye(3))
        for s in range(4):
            obs.post_physics(np.full(29, s), [1, 0, 0], s)
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
        obs.update(rotation, np.array([1., 0, 0]), np.zeros(3))
        out = obs.observation(rotation, np.zeros((3, 29)), 15.)
        self.assertEqual(out.shape, (1, 344))
        np.testing.assert_allclose(out[0, :3], [15, 0, -1], atol=1e-7)
        # 1+2+29+3 -> root linear EMA: rotate world-x to negative body-y.
        np.testing.assert_allclose(out[0, 35:38], [0, -(1-.8**4), 0])
        np.testing.assert_allclose(obs.history['joint_pos_history'][0], 2.5)
        np.testing.assert_allclose(obs.history['joint_pos_history'][1], 1.)
        self.assertEqual(out.dtype, np.float32)

    def test_wrong_term_order_is_rejected(self):
        self.meta['observation_terms'] = dict(reversed(list(self.meta['observation_terms'].items())))
        with self.assertRaisesRegex(ValueError, 'schema'):
            Proprioception(self.meta, np.zeros(29), np.eye(3))

    def test_326_dim_student_never_reads_root_linear_velocity(self):
        for key in ('root_linvel_b', 'root_linvel_history'):
            self.meta['observation_terms'].pop(key)
        first = Proprioception(self.meta, np.ones(29), np.eye(3))
        second = Proprioception(self.meta, np.ones(29), np.eye(3))
        for step in range(10):
            # None is deliberate: the new deployment observation can be built
            # without measuring or estimating any root linear velocity.
            first.post_physics(np.ones(29), None, step)
            second.post_physics(np.ones(29), [100., -200., 300.], step)
            first.update(np.eye(3), None, np.zeros(3))
            second.update(np.eye(3), np.full(3, np.nan), np.zeros(3))
        a = first.observation(np.eye(3), np.zeros((3, 29)), 15.)
        b = second.observation(np.eye(3), np.zeros((3, 29)), 15.)
        self.assertEqual(a.shape, (1, 326))
        np.testing.assert_array_equal(a, b)
        self.assertNotIn('root_linvel_history', first.history)

    def test_constant_force_keys_and_target_binding(self):
        force = ConstantForce(['left_hand_mimic', 'right_hand_mimic'])
        self.assertFalse(force.active)
        force.handle_key(ord('4'))
        force.handle_key(ord('Y'))
        force.handle_key(ord('V'))
        force.handle_key(ord('F'))
        np.testing.assert_array_equal(force.force, [0, -25, 0])
        force.handle_key(ord('B'))
        self.assertEqual(force.body, 'right_hand_mimic')
        force.handle_key(ord('J'), 'torso_link')
        self.assertEqual(force.body, 'torso_link')
        force.handle_key(ord('U'))
        self.assertEqual(force.magnitude, 24)
        force.handle_key(ord('I'))
        self.assertEqual(force.magnitude, 25)
        force.handle_key(ord('0'))
        np.testing.assert_array_equal(force.force, 0)

    def test_force_envelope_release_and_per_body_semantics(self):
        expected = {0:0,3:0,3.5:.5,4:1,10:1,11.5:.5,12:0,13:0}
        for t, value in expected.items():
            self.assertAlmostEqual(envelope(t,3,12,1), value)
        stub = type('Sim', (), {'interaction_bodies':['left_hand_mimic','right_hand_mimic'],
                               'rotation':np.eye(3), 'root':0})()
        # Stable loading doesn't need the spring-anchor setup to evaluate forces.
        load = Load.__new__(Load)
        load.mode,load.bodies,load.magnitude='stable',stub.interaction_bodies,10.
        load.direction=np.array([0.,1.,0.]);load.start,load.end,load.ramp=3,12,1
        force=load.forces(stub,5)
        np.testing.assert_allclose(sum(force.values()),[0,20,0])
        self.assertEqual(load.forces(stub,13),{})


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xml = build_asset()
        cls.model = mujoco.MjModel.from_xml_path(str(cls.xml))

    def test_inertias_and_collision_match_training_usd(self):
        from pxr import Usd, UsdPhysics
        stage = Usd.Stage.Open(str(DEFAULT_USD))
        bodies=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        self.assertEqual(self.model.nu,29)
        self.assertEqual(self.model.nbody,34)
        for prim in bodies:
            api=UsdPhysics.MassAPI(prim)
            b=self.model.body(prim.GetName())
            self.assertAlmostEqual(b.mass[0],api.GetMassAttr().Get(),places=6)
            diag=api.GetDiagonalInertiaAttr().Get()
            if diag and min(diag)>0:
                np.testing.assert_allclose(b.inertia,diag,rtol=1e-7)
        spheres=[g for g in range(self.model.ngeom) if self.model.geom_type[g]==mujoco.mjtGeom.mjGEOM_SPHERE and self.model.geom_contype[g]]
        self.assertEqual(len(spheres),8)
        for g in spheres:
            self.assertAlmostEqual(self.model.geom_size[g,0],.005,places=7)

    def test_source_actuator_gains_and_free_joint_com_velocity(self):
        cfg=yaml.safe_load(DEFAULT_CONFIG.read_text())
        for a in range(self.model.nu):
            name=self.model.actuator(a).name
            self.assertAlmostEqual(self.model.actuator_gainprm[a,0],resolve(cfg['stiffness'],name))
            self.assertAlmostEqual(self.model.actuator_biasprm[a,2],-resolve(cfg['damping'],name))
        data=mujoco.MjData(self.model)
        data.qpos[:7]=[0,0,.78,1,0,0,0]
        data.qvel[:6]=[1,2,3,0,0,2]
        mujoco.mj_forward(self.model,data)
        b=self.model.body('pelvis').id
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,data,mujoco.mjtObj.mjOBJ_BODY,b,velocity,0)
        expected=data.qvel[:3]+np.cross([0,0,2],data.xipos[b]-data.xpos[b])
        np.testing.assert_allclose(velocity[3:],expected,atol=1e-12)

    def test_rest_kinematics_and_fixed_hand_points(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = Usd.Stage.Open(str(DEFAULT_USD))
        cache = UsdGeom.XformCache()
        data = mujoco.MjData(self.model)
        data.qpos[:7] = [0, 0, 0, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, data)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rest = np.array(cache.GetLocalToWorldTransform(prim).ExtractTranslation())
                # The author's fixed hand joint frames differ from the USD
                # initial prim transform by 0.023mm. Honor the joint frames.
                np.testing.assert_allclose(data.xpos[self.model.body(prim.GetName()).id], rest, atol=3e-5, rtol=0)


@unittest.skipUnless(os.environ.get('SETTLE_EXPORT_DIR'), 'Set SETTLE_EXPORT_DIR for actual ONNX closed-loop verification')
class RealPolicyTests(unittest.TestCase):
    def test_constant_force_is_world_fixed_and_does_not_decay(self):
        sim = Simulation(os.environ['SETTLE_EXPORT_DIR'])
        sim.constant_force = ConstantForce(sim.interaction_bodies)
        sim.constant_force.handle_key(ord('4'))
        sim.constant_force.handle_key(ord('F'))
        load = Load(sim, 'off', ['left_hand_mimic'], 0, [1, 0, 0], 3, 12, 1, 100, .2)
        for _ in range(150):
            row = sim.step(load)
            self.assertEqual(row['constant_fx'], 25)
            self.assertEqual(row['constant_fy'], 0)
        # Even after translation/rotation the force stays +world X, not body X.
        sim.data.qpos[:3] += [1, 2, .1]
        sim.data.qpos[3:7] = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
        mujoco.mj_forward(sim.model, sim.data)
        sim.apply_external_wrenches(load, sim.data.time)
        body = sim.model.body('left_hand_mimic').id
        np.testing.assert_array_equal(sim.data.xfrc_applied[body, :3], [25, 0, 0])
        sim.constant_force.handle_key(ord('0'))
        sim.apply_external_wrenches(load, sim.data.time)
        np.testing.assert_array_equal(sim.data.xfrc_applied, 0)
        sim.constant_force.handle_key(ord('F'))
        sim.reset()
        self.assertFalse(sim.constant_force.active)
        np.testing.assert_array_equal(sim.last_constant_force, 0)

    def test_mouse_drag_wrench_adds_to_load_and_releases(self):
        sim = Simulation(os.environ['SETTLE_EXPORT_DIR'])
        load = Load(sim, 'stable', ['left_wrist_roll_link'], 10, [1, 0, 0], 0, 12, 0, 100, .2)
        perturb = mujoco.MjvPerturb()
        perturb.select = sim.model.body('left_wrist_roll_link').id
        perturb.localpos[:] = [.10, .02, 0]
        scene = mujoco.MjvScene(sim.model, maxgeom=1000)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(sim.model, camera)
        mujoco.mjv_updateScene(sim.model, sim.data, mujoco.MjvOption(), None, camera,
                             mujoco.mjtCatBit.mjCAT_ALL, scene)
        mujoco.mjv_initPerturb(sim.model, sim.data, scene, perturb)
        perturb.active = mujoco.mjtPertBit.mjPERT_TRANSLATE
        perturb.refselpos[0] += .02
        sim.apply_external_wrenches(load, 0, perturb)
        mouse = sim.last_mouse_wrench[perturb.select].copy()
        self.assertGreater(mouse[0], 0)
        self.assertGreater(np.linalg.norm(mouse[3:]), 0)
        np.testing.assert_allclose(sim.data.xfrc_applied[perturb.select, :3], mouse[:3] + [10, 0, 0])
        row = sim.step(load, perturb)
        self.assertGreater(row['mouse_fx'], 0)
        self.assertGreater(row['mouse_force_last_N'], 0)
        self.assertTrue(row['mouse_active'])
        # Mouse release must clear its wrench while retaining the scripted load.
        perturb.active = 0
        sim.apply_external_wrenches(load, sim.data.time, perturb)
        np.testing.assert_array_equal(sim.last_mouse_wrench, 0)
        np.testing.assert_allclose(sim.data.xfrc_applied[perturb.select, :3], [10, 0, 0])

    def test_reset_clears_all_policy_and_physics_history(self):
        sim = Simulation(os.environ['SETTLE_EXPORT_DIR'])
        model_id, data_id = id(sim.model), id(sim.data)
        load = Load(sim, 'off', ['left_hand_mimic'], 0, [1, 0, 0], 3, 12, 1, 100, .2)
        for _ in range(10):
            sim.step(load)
        self.assertGreater(sim.data.time, 0)
        self.assertGreater(sim.trajectory.path_length, 0)
        self.assertGreater(np.linalg.norm(sim.action.buffer), 0)
        sim.reset()
        self.assertEqual((model_id, data_id), (id(sim.model), id(sim.data)))
        self.assertEqual(sim.data.time, 0)
        np.testing.assert_array_equal(sim.current_obs, 0)
        np.testing.assert_array_equal(sim.action.buffer, 0)
        np.testing.assert_array_equal(sim.action.applied, 0)
        np.testing.assert_array_equal(sim.obs.ema_world, 0)
        np.testing.assert_array_equal(sim.data.xfrc_applied, 0)
        np.testing.assert_allclose(sim.q, sim.meta['default_joint_pos'])
        self.assertEqual(sim.trajectory.displacement, 0)
        self.assertEqual(sim.trajectory.path_length, 0)
        self.assertEqual(len(sim.trajectory.points), 1)

    def test_real_policy_stands_without_gpu(self):
        sim=Simulation(os.environ['SETTLE_EXPORT_DIR'])
        load=Load(sim,'off',['left_hand_mimic'],0,[1,0,0],3,12,1,100,.2)
        rows=[sim.step(load) for _ in range(250)]
        self.assertFalse(any(r['fallen'] for r in rows))
        self.assertLess(np.mean([np.hypot(r['vx'],r['vy']) for r in rows[-50:]]),.05)
        self.assertLess(np.mean(sim.inference_times),.02)


if __name__=='__main__':
    unittest.main()
