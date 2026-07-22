import unittest

import numpy as np
import torch

from desca import DeSCA
from tests.synthetic_env import SyntheticEnv, SyntheticObservationBuilder
from tests.test_networks import small_config


class AlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.env = SyntheticEnv()
        self.algorithm = DeSCA(
            self.env, SyntheticObservationBuilder(), small_config()
        )

    def _fill_one_episode(self):
        self.algorithm._run_training_episode()
        return self.algorithm.buffer.stack(self.algorithm.device)

    def test_raw_credits_telescope(self):
        batch = self._fill_one_episode()
        credits, values = self.algorithm._raw_sequential_credits(batch)
        summed_credit = sum(credits.values())
        torch.testing.assert_close(summed_credit, values[-1] - values[0])

    def test_credit_and_factor_clips(self):
        credit = torch.tensor([-100.0, 0.0, 100.0])
        clipped_credit = self.algorithm._clip_credit(credit)
        self.assertEqual(float(clipped_credit.min()), -5.0)
        self.assertEqual(float(clipped_credit.max()), 5.0)

        factor = torch.tensor([0.0001, 1.0, 1000.0])
        clipped_factor = self.algorithm._clip_factor(factor)
        torch.testing.assert_close(
            clipped_factor, torch.tensor([0.1, 1.0, 10.0])
        )

    def test_update_is_finite_and_changes_parameters(self):
        self._fill_one_episode()
        before = [
            parameter.detach().clone()
            for parameter in self.algorithm.access_actor.parameters()
        ]
        metrics = self.algorithm.update()
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        after = list(self.algorithm.access_actor.parameters())
        self.assertTrue(
            any(not torch.equal(old, new) for old, new in zip(before, after))
        )

    def test_end_to_end_training_and_evaluation(self):
        history = self.algorithm.train(max_episodes=2)
        self.assertEqual(len(history), 2)
        self.assertIn("eval/return", history[-1])
        self.assertIn("update/actor_2_loss", history[-1])
        metrics = self.algorithm.evaluate()
        self.assertEqual(metrics["length"], 3.0)
        self.assertTrue(np.isfinite(metrics["return"]))

    def test_checkpoint_round_trip(self):
        self.algorithm._run_training_episode()
        state = self.algorithm.state_dict()
        restored = DeSCA(
            SyntheticEnv(), SyntheticObservationBuilder(), small_config()
        )
        restored.load_state_dict(state)
        self.assertEqual(restored.buffer.count, self.algorithm.buffer.count)
        for original, loaded in zip(
            self.algorithm.access_actor.parameters(),
            restored.access_actor.parameters(),
        ):
            torch.testing.assert_close(original, loaded)


if __name__ == "__main__":
    unittest.main()
