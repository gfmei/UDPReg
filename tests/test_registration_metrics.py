import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from lib.benchmark import evaluate_registration
from lib.registration_metrics import pose_errors, redwood_error_squared


class RegistrationMetricTests(unittest.TestCase):
    def test_pose_error_units(self):
        prediction = np.eye(4)
        prediction[:3, :3] = Rotation.from_euler('z', 30, degrees=True).as_matrix()
        prediction[0, 3] = .3
        rotation, translation = pose_errors(prediction, np.eye(4))
        self.assertAlmostEqual(rotation, 30)
        self.assertAlmostEqual(translation, .3)

    def test_information_error_identity_and_translation(self):
        prediction = np.eye(4)
        self.assertAlmostEqual(redwood_error_squared(prediction, np.eye(6)), 0)
        prediction[0, 3] = .1
        self.assertAlmostEqual(redwood_error_squared(prediction, np.eye(6)), .01)

    def test_first_ground_truth_pair_is_counted(self):
        pairs = np.array([[0, 2, 3]])
        transforms, information = np.eye(4)[None], np.eye(6)[None]
        precision, recall, flags = evaluate_registration(3, transforms, pairs.copy(), pairs,
                                                        transforms, information)
        self.assertEqual((precision, recall, flags), (1., 1., [0]))

    def test_uninformative_lomatch_information_is_not_a_success(self):
        error = redwood_error_squared(np.eye(4), np.zeros((6, 6)))
        self.assertTrue(np.isinf(error))
        self.assertFalse(error <= .2 ** 2)

    def test_empty_registration_set_is_finite(self):
        pairs = np.array([[0, 1, 2]])
        transforms, information = np.eye(4)[None], np.eye(6)[None]
        precision, recall, flags = evaluate_registration(2, transforms, pairs.copy(), pairs,
                                                        transforms, information)
        self.assertEqual((precision, recall, flags), (0., 0., [2]))


if __name__ == '__main__':
    unittest.main()
