"""Loaded-point rewards, frame conventions and executed-target isolation."""
import math
import unittest

import torch

from test_standing_threshold import threshold_command
from test_standing_stable import ForceHelpers


def command():
    c = threshold_command(force=10, safe=15)
    c.focused_tracking = c.link_velocity_tracking = True
    c.active_position_sigma, c.active_velocity_sigma, c.displacement_scale_floor = .02, .15, .01
    c.focused_metric_sums = torch.zeros(8)
    c.before_update()
    c.force_keypoint_b.zero_()
    c.force_keypoint_b[0,5,0] = 10/300
    c.force_keypoint_w.copy_(c.force_keypoint_b)
    c.step(0)
    return c


class FocusedTrackingTests(unittest.TestCase):
    def test_correct_frozen_reverse_and_overshoot_are_distinguished(self):
        c = command()
        scores=[]
        for gain in [1, 0, -1, 2]:
            c.asset.data.body_pos_w[0,5,0]=gain*10/300
            scores.append((c.active_point_position()[0].item(), c.active_point_displacement_error()[0].item()))
        self.assertAlmostEqual(scores[0][0],1)
        self.assertAlmostEqual(scores[0][1],0)
        self.assertGreater(scores[0][0],scores[1][0])
        self.assertGreater(scores[1][0],scores[2][0])
        self.assertAlmostEqual(scores[1][1],-.5)
        self.assertAlmostEqual(scores[2][1],-1.5)
        self.assertAlmostEqual(scores[3][1],-.5)

    def test_unloaded_points_cannot_dilute_the_loaded_point(self):
        c=command()
        baseline=c.active_point_position()[0].clone()
        c.asset.data.body_pos_w[:,:5]=100
        torch.testing.assert_close(c.active_point_position()[0],baseline)
        self.assertLess(baseline.item(),.2)

    def test_local_displacement_is_invariant_to_base_translation_and_rotation(self):
        c=command()
        c.asset.data.body_pos_w[0,5,0]=10/300
        before=c.active_point_position()[0].clone()
        c.asset.data.root_pos_w[:]=torch.tensor([[2.,3.,1.]])
        c.asset.data.root_quat_w[:]=torch.tensor([[math.sqrt(.5),0,0,math.sqrt(.5)]])
        c.asset.data.body_pos_w[:]=c.asset.data.root_pos_w[:,None]
        c.asset.data.body_pos_w[0,5,1]+=10/300
        torch.testing.assert_close(c.active_point_position()[0],before,rtol=1e-4,atol=1e-4)

    def test_old_target_and_nominal_survive_next_event(self):
        c=command()
        c.asset.data.body_pos_w[0,5,0]=10/300
        c.force_keypoint_b.fill_(-9)
        c.nominal_hand_b.fill_(20)
        c.force_enable.zero_()
        self.assertAlmostEqual(c.active_point_position()[0].item(),1)

    def test_link_velocity_not_com_velocity_is_rewarded(self):
        c=command()
        c._reward_reference['hand_velocity'].zero_()
        c.asset.data.body_link_lin_vel_w=torch.zeros(1,7,3)
        c.asset.data.body_lin_vel_w.fill_(5)
        self.assertAlmostEqual(c.active_point_velocity()[0].item(),1)
        self.assertAlmostEqual(c.force_target_vel_tracking().item(),1)
        c.asset.data.root_link_lin_vel_w=torch.zeros(1,3)
        c.asset.data.root_lin_vel_w.fill_(5)
        self.assertAlmostEqual(c.body_rest_velocity()[0].item(),1)
        c.link_velocity_tracking=False
        self.assertLess(c.force_target_vel_tracking().item(),.001)

    def test_idle_weak_and_recovery_masks_are_finite(self):
        c=command()
        c._reward_reference_valid.zero_()
        c.force_keypoint_b.zero_();c.force_enable.zero_()
        for method in [c.active_point_position,c.active_point_velocity,c.active_point_displacement_error]:
            score,valid=method()
            self.assertTrue(torch.isfinite(score).all())
            self.assertFalse(valid.item())
        c.force_keypoint_b[0,5,0]=.02
        self.assertTrue(c.active_point_position()[1].item())

    def test_conditional_diagnostics_flag_reverse_and_exclude_above_safe(self):
        c=command()
        c.asset.data.body_pos_w[0,5,0]=-10/300
        c._accumulate_tracking_metrics()
        metrics=c.tracking_diagnostics()
        self.assertAlmostEqual(metrics['settle/below_safe_displacement_gain'],-1)
        self.assertAlmostEqual(metrics['settle/below_safe_reverse_fraction'],1)
        self.assertEqual(metrics['settle/below_safe_point_samples'],1)
        self.assertEqual(c.focused_metric_sums.sum().item(),0)
        c._reward_reference['input'][:]=torch.tensor([[25.,0,0]])
        c._accumulate_tracking_metrics()
        self.assertEqual(c.tracking_diagnostics()['settle/below_safe_point_samples'],0)

    def test_replay_preserves_link_com_and_interval_difference_separately(self):
        c=command()
        reference=ForceHelpers._force_reference_snapshot(c.env)
        c.asset.data.body_pos_w[0,5,0]=.01
        c.asset.data.body_link_lin_vel_w=torch.full((1,7,3),.25)
        c.asset.data.body_lin_vel_w=torch.full((1,7,3),-5.)
        snap=ForceHelpers._force_snapshot(c.env,reference=reference)
        row=ForceHelpers._force_record_rows(snap,0,.02,.005)[5]
        self.assertEqual(row['hand_velocity_point'],'link')
        self.assertEqual(row['hand_vel_actual_x_m_s'],.25)
        self.assertEqual(row['hand_vel_com_x_m_s'],-5.)
        self.assertAlmostEqual(row['hand_vel_fd_x_m_s'],.5)

    def test_parallel_idle_single_double_and_recovery_cases_keep_per_env_scores(self):
        c=command();n=4
        for name,value in list(vars(c).items()):
            if isinstance(value,torch.Tensor) and value.ndim and value.shape[0]==1:
                setattr(c,name,value.expand(n,*value.shape[1:]).clone())
        for name,value in vars(c.asset.data).items():
            if isinstance(value,torch.Tensor):setattr(c.asset.data,name,value.expand(n,*value.shape[1:]).clone())
        c.num_envs=n
        c._reward_reference_valid.zero_()
        c.force_keypoint_b=torch.zeros(n,6,3);c.nominal_hand_b=torch.zeros_like(c.force_keypoint_b)
        c.force_enable.zero_()
        # Idle; frozen hand; opposed pair correctly following; released hand recovering.
        c.force_keypoint_b[1:,5,0]=.03
        c.force_enable[1:3,5]=True
        c.force_enable[2,4]=True;c.force_keypoint_b[2,4,0]=-.03
        c.asset.data.body_pos_w.zero_()
        c.asset.data.body_pos_w[2,4:6]=c.force_keypoint_b[2,4:6]
        score,valid=c.active_point_position()
        self.assertEqual(score.shape,(n,1))
        torch.testing.assert_close(valid[:,0],torch.tensor([False,True,True,True]))
        self.assertAlmostEqual(score[2].item(),1)
        self.assertLess(score[1].item(),.3)


if __name__=='__main__':unittest.main()
