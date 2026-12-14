"""As2-W HIM observation, history and motor contracts."""

import unittest
from unittest.mock import patch

import numpy as np

from quadruped_sim.policies.him import HimActor
from quadruped_sim.robots.as2w import As2wSimulator


class TestAs2wSim(unittest.TestCase):
  def setUp(self):
    actor = HimActor(obs_dim=57, action_dim=16, backfill=True)
    with patch("quadruped_sim.robots.as2w.load_him_actor", return_value=actor):
      self.sim = As2wSimulator(him="mock.pt")

  def test_sensor_and_action_order(self):
    sim = self.sim
    sim.command[:] = [0, .3, 0]
    sim.data.qpos[sim.qadr[3]] = .2
    sim.data.qpos[sim.qadr[12]] = 42
    sim.data.qvel[sim.vadr[12]] = 5
    sim.last_action[:] = np.arange(16)
    obs = sim.observation()
    self.assertEqual(obs.shape, (57,))
    np.testing.assert_allclose(obs[:3], sim.command)
    np.testing.assert_allclose(obs[9:14], [0, 0, 0, 0, .2])
    np.testing.assert_allclose(obs[25:30], [0, 0, 0, .25, 0])
    np.testing.assert_array_equal(obs[41:], sim.last_action)

  def test_history_reset_and_wheel_speed_control(self):
    sim = self.sim
    sim.set_active(True)
    sim.command[1] = .3
    sim.policy_step()
    sim.command[1] = -.3
    sim.policy_step()
    np.testing.assert_allclose(sim.policy._history[0, :, 1], [-.3] + [.3] * 5)
    sim.reset()
    sim.policy_step()
    np.testing.assert_allclose(sim.policy._history[0, :, 1], [-.3] * 6)
    sim.target[12:] = [4, -4, 20, -20]
    sim.data.qvel[sim.vadr[12]] = 1
    sim.physics_step()
    np.testing.assert_allclose(sim.data.ctrl[12:], [3, -4, 15, -15])
