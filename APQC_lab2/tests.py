import unittest
import numpy as np

from main import (
    generate_keys,
    sign,
    sign_with_rejection,
    verify,
    hash_challenge,
    estimate_mean,
    estimate_midrange,
    N, M, Q, B, ETA, rng
)


class MLDSATests(unittest.TestCase):

    def test_matrix_dimensions(self):
        A, s, t = generate_keys()
        self.assertEqual(A.shape, (M, N))
        self.assertEqual(s.shape, (N,))
        self.assertEqual(t.shape, (M,))

    def test_secret_range(self):
        A, s, t = generate_keys()
        self.assertTrue(np.all(s >= -ETA))
        self.assertTrue(np.all(s <= ETA))

    def test_public_key(self):
        A, s, t = generate_keys()
        np.testing.assert_array_equal(t, (A @ s) % Q)

    def test_signature_generation(self):
        A, s, t = generate_keys()
        z, c = sign(A, s, "Test")
        self.assertEqual(z.shape, (N,))
        self.assertIn(c, [-1, 1])

    
    def test_modified_signature_out_of_bounds(self):
        A, s, t = generate_keys()
        message = "Test message"
        z, c = sign(A, s, message)

        z[0] = B + ETA + 1

        self.assertFalse(verify(A, t, message, z, c))


    def test_modified_signature_invalid(self):
        A, s, t = generate_keys()
        message = "Test message"
        z, c = sign(A, s, message)

        z[0] += 1

        self.assertFalse(verify(A, t, message, z, c))


    def test_rejection_bound(self):
        A, s, t = generate_keys()
        z, c = sign_with_rejection(A, s, "Rejection test")
        self.assertLessEqual(np.max(np.abs(z)), B - ETA)

    def test_rejection_estimators(self):
        A, s, t = generate_keys()
        accepted = []

        while len(accepted) < 5000:
            z, c = sign(A, s, f"Test {len(accepted)}")
            if np.max(np.abs(z)) <= B - ETA:
                accepted.append(c * z)

        accepted = np.array(accepted)

        np.testing.assert_array_equal(
            estimate_mean(accepted), np.zeros(N, dtype=int)
        )
        np.testing.assert_array_equal(
            estimate_midrange(accepted), np.zeros(N, dtype=int)
        )

    def test_nonce_reuse_formula(self):
        A, s, t = generate_keys()

        y = rng.integers(-B, B + 1, size=N)
        w = (A @ y) % Q

        found = False

        for i in range(100):
            message1 = f"Test A {i}"
            message2 = f"Test B {i}"

            c1 = hash_challenge(w, message1)
            c2 = hash_challenge(w, message2)

            if c1 != c2:
                found = True
                break

        self.assertTrue(found)

        z1 = y + c1 * s
        z2 = y + c2 * s

        recovered = (z1 - z2) // (c1 - c2)

        np.testing.assert_array_equal(recovered, s)

    def test_challenge_values(self):
        challenge = hash_challenge(
            np.zeros(M, dtype=int), "Test"
        )
        self.assertIn(challenge, [-1, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
