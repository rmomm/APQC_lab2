import numpy as np
import hashlib
import matplotlib.pyplot as plt

N = 8
M = 16
Q = 1009
B = 20
ETA = 3

RANDOM_SEED = 2026
rng = np.random.default_rng(RANDOM_SEED)


def generate_keys():
    A = rng.integers(0, Q, size=(M, N))
    s = rng.integers(-ETA, ETA + 1, size=N)
    t = (A @ s) % Q
    return A, s, t


def hash_challenge(w, message):
    data = str(w.tolist()).encode() + message.encode()
    digest = hashlib.sha256(data).digest()
    return 1 if digest[0] % 2 == 0 else -1


def sign(A, s, message):
    y = rng.integers(-B, B + 1, size=N)
    w = (A @ y) % Q
    c = hash_challenge(w, message)
    z = y + c * s
    return z, c


def sign_with_rejection(A, s, message):

    while True:
        z, c = sign(A, s, message)

        if np.max(np.abs(z)) <= B - ETA:
            return z, c


def verify(A, t, message, z, c):
    if np.max(np.abs(z)) > B + ETA:
        return False

    w = (A @ z - c * t) % Q
    return c == hash_challenge(w, message)


def estimate_mean(values):
    return np.floor(np.mean(values, axis=0) + 0.5).astype(int)


def estimate_midrange(values):
    minimum = np.min(values, axis=0)
    maximum = np.max(values, axis=0)

    return np.floor((maximum + minimum) / 2 + 0.5).astype(int)


def recovery_accuracy(estimate, secret):
    return np.mean(estimate == secret)


def statistical_attack():
    print("\nSTATISTICAL ATTACK")

    A, s, t = generate_keys()

    print("Secret vector:", s)

    K_values = [50, 100, 250, 500, 1500, 3000]

    max_K = max(K_values)
    observations = []

    for i in range(max_K):
        message = f"Message number {i}"
        z, c = sign(A, s, message)

        observations.append(c * z)

    observations = np.array(observations)

    mean_scores = []
    midrange_scores = []

    print("\nK       Mean accuracy    Midrange accuracy")

    for K in K_values:
        sample = observations[:K]

        mean_estimate = estimate_mean(sample)
        mid_estimate = estimate_midrange(sample)

        mean_score = recovery_accuracy(mean_estimate, s)
        mid_score = recovery_accuracy(mid_estimate, s)

        mean_scores.append(mean_score)
        midrange_scores.append(mid_score)

        print(f"{K:<7} {mean_score * 100:>8.2f}%"
              f"          {mid_score * 100:>8.2f}%")

    plt.figure(figsize=(9, 5))

    plt.plot(K_values, mean_scores, marker="o",
             label="Mean estimator")

    plt.plot(K_values, midrange_scores, marker="s",
             label="Midrange estimator")

    plt.xlabel("Number of signatures (K)")
    plt.ylabel("Correctly recovered coordinates")
    plt.title("Secret Recovery Without Rejection Sampling")

    plt.xticks(K_values)
    plt.ylim(-0.05, 1.05)
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig("statistical_attack.png", dpi=300)

    print("\nGraph saved: statistical_attack.png")

    plt.show()


def rejection_experiment():
    print("\nREJECTION SAMPLING EXPERIMENT")

    A, s, t = generate_keys()

    K = 5000

    before = []

    for i in range(K):
        z, c = sign(A, s, f"Before {i}")
        before.append(c * z)

    before = np.array(before)

    after = []
    attempts = 0

    while len(after) < K:
       attempts += 1
       z, c = sign(A, s, f"After {attempts}")

       if np.max(np.abs(z)) <= B - ETA:
        after.append(c * z)

    after = np.array(after)

    theoretical = ((2 * (B - ETA) + 1) / (2 * B + 1)) ** N
    empirical = K / attempts

    

    print("Accepted signatures:", K)
    print("Total attempts:", attempts)
    print(f"Theoretical acceptance: {theoretical * 100:.2f}%")
    print(f"Empirical acceptance: {empirical * 100:.2f}%")

    print("\nSecret vector:", s)
    print("Mean estimator:", estimate_mean(after))
    print("Midrange estimator:", estimate_midrange(after))

    print("\nMean estimate before:", estimate_mean(before))
    print("Midrange estimate before:", estimate_midrange(before))

    plt.figure(figsize=(10, 5))

    plt.hist(before[:, 0], bins=25, alpha=0.6,
             label="Without rejection")

    plt.hist(after[:, 0], bins=25, alpha=0.6,
             label="With rejection")

    plt.xlabel("Value of c*z[0]")
    plt.ylabel("Frequency")
    plt.title("Distribution Before and After Rejection Sampling")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("rejection_histogram.png", dpi=300)

    print("\nGraph saved: rejection_histogram.png")

    plt.show()



def nonce_reuse_experiment():
    print("\nNONCE REUSE EXPERIMENT")

    A, s, t = generate_keys()

    y = rng.integers(-B, B + 1, size=N)
    w = (A @ y) % Q

    message1 = None
    message2 = None
    c1 = None
    c2 = None

    for i in range(100):
        msg1 = f"Nonce message A {i}"
        msg2 = f"Nonce message B {i}"

        challenge1 = hash_challenge(w, msg1)
        challenge2 = hash_challenge(w, msg2)

        if challenge1 != challenge2:
            message1 = msg1
            message2 = msg2
            c1 = challenge1
            c2 = challenge2
            break

    if c1 is None:
        print("Could not find different challenges.")
        return

    z1 = y + c1 * s
    z2 = y + c2 * s

    recovered_s = (z1 - z2) // (c1 - c2)

    print("Challenge c1:", c1)
    print("Challenge c2:", c2)
    print("Original secret:", s)
    print("Recovered secret:", recovered_s)

    success = np.array_equal(s, recovered_s)

    print("Secret recovery successful:", success)

    assert success, "Nonce reuse test failed!"

    print("Nonce reuse test: PASSED")



def main():
    print("ML-DSA - SCENARIO 2.1")

    A, s, t = generate_keys()

    message = "Experimental message"
    z, c = sign(A, s, message)

    print("Matrix A shape:", A.shape)
    print("Secret vector s:", s)
    print("Public vector t:", t)
    print("Signature z:", z)
    print("Challenge c:", c)
    print("Signature verification:", verify(A, t, message, z, c))

    statistical_attack()
    rejection_experiment()
    nonce_reuse_experiment()


if __name__ == "__main__":
    main()
