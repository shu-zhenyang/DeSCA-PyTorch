import unittest

import numpy as np
import torch

from desca import DeSCA, DeSCAConfig
from tests.synthetic_env import SyntheticEnv, SyntheticObservationBuilder


def small_config(**overrides):
    values = dict(
        hidden_width=16,
        batch_size=3,
        mini_batch_size=3,
        update_epochs=1,
        max_episodes=2,
        use_learning_rate_decay=False,
        seed=7,
    )
    values.update(overrides)
    return DeSCAConfig(**values)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.env = SyntheticEnv()
        self.algorithm = DeSCA(
            self.env, SyntheticObservationBuilder(), small_config()
        )
        self.observation = self.env.reset()

    def test_sampled_actions_respect_shapes_ranges_and_masks(self):
        sample = self.algorithm._sample_action(self.observation)
        action = sample.action

        self.assertEqual(action.access.shape, (2, 3))
        self.assertEqual(action.power.shape, (2,))
        self.assertEqual(action.feeder.shape, (3, 2))
        self.assertTrue(np.all(action.access >= 0.0))
        self.assertTrue(np.all(action.access <= 1.0))
        self.assertTrue(np.all(action.power >= 0.0))
        self.assertTrue(np.all(action.power <= 1.0))
        self.assertEqual(action.access[0, 2], 0.0)
        self.assertEqual(action.access[1, 0], 0.0)
        self.assertTrue(np.all(action.feeder.sum(axis=1) <= 1.0))
        self.assertEqual(action.feeder[0, 1], 0.0)
        self.assertEqual(action.feeder[2, 0], 0.0)
        for value in sample.log_probabilities + (sample.value,):
            self.assertTrue(np.isfinite(value))

    def test_no_access_forces_zero_power(self):
        sample = self.algorithm._sample_action(
            self.observation, deterministic=True
        )
        inactive = sample.action.access.sum(axis=1) == 0.0
        self.assertTrue(np.all(sample.action.power[inactive] == 0.0))

    def test_deterministic_action_is_repeatable(self):
        first = self.algorithm.act(self.observation, deterministic=True)
        second = self.algorithm.act(self.observation, deterministic=True)
        np.testing.assert_array_equal(first.access, second.access)
        np.testing.assert_allclose(first.power, second.power)
        np.testing.assert_array_equal(first.feeder, second.feeder)

    def test_observation_shape_errors_are_explicit(self):
        bad_observation = self.observation.__class__(
            state=np.zeros(3, dtype=np.float32),
            access_obs=self.observation.access_obs,
            feeder_context=self.observation.feeder_context,
            masks=self.observation.masks,
        )
        with self.assertRaisesRegex(ValueError, "invalid observation shapes"):
            self.algorithm.act(bad_observation)

    def test_non_finite_guard(self):
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            self.algorithm.assert_finite(
                "test value", torch.tensor([float("nan")])
            )


class ConfigTests(unittest.TestCase):
    def test_invalid_clips_are_rejected(self):
        with self.assertRaises(ValueError):
            DeSCAConfig(factor_clip=1.0)
        with self.assertRaises(ValueError):
            DeSCAConfig(credit_clip=0.0)


if __name__ == "__main__":
    unittest.main()
