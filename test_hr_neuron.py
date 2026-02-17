import unittest
import numpy as np
from hr_neuron import hindmarsh_rose, simulate

class TestHRNeuron(unittest.TestCase):
    def test_hindmarsh_rose_derivatives(self):
        # Test with known values
        t = 0
        state = [0, 0, 0]
        a, b, c, d, r, s, X, I = 1.0, 3.0, 1.0, 5.0, 0.001, 4.0, -1.6, 4.0

        # dxdt = y - a*x^3 + b*x^2 - z + I = 0 - 0 + 0 - 0 + 4 = 4
        # dydt = c - d*x^2 - y = 1 - 0 - 0 = 1
        # dzdt = r * (s * (x - X) - z) = 0.001 * (4 * (0 - (-1.6)) - 0) = 0.001 * 6.4 = 0.0064

        derivatives = hindmarsh_rose(t, state, a, b, c, d, r, s, X, I)
        self.assertAlmostEqual(derivatives[0], 4.0)
        self.assertAlmostEqual(derivatives[1], 1.0)
        self.assertAlmostEqual(derivatives[2], 0.0064)

    def test_simulation_runs(self):
        params = {
            'a': 1.0, 'b': 3.0, 'c': 1.0, 'd': 5.0,
            'r': 0.001, 's': 4.0, 'X': -1.6, 'I': 4.0,
            'x': 0.1, 'y': 0.1, 'z': 0.1
        }
        # Run a short simulation
        sol = simulate(params, t_max=10.0, dt_max=0.1)
        self.assertTrue(sol.success)
        self.assertTrue(len(sol.t) > 0)
        self.assertEqual(sol.y.shape[0], 3)
        self.assertEqual(sol.y.shape[1], len(sol.t))

if __name__ == '__main__':
    unittest.main()
