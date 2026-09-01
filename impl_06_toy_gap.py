"""
Implementation 06 - Gap exponentiel : Unstructured Search
=========================================================

Section 5 du papier. Le probleme jouet qui *prouve* qu'inputs reels donnent
un gain exponentiel sur inputs binaires.

Probleme :
  * On dispose d'une corner function corner_b : R^k -> R avec b in {0,1}^k
    cache et inconnu de l'attaquant.
  * corner_b(x) = 1 quand x = b, 0 pour tout autre coin binaire.
  * Sur les reels, la fonction est continue (ReLU).

Question :
  * Combien de requetes pour trouver b ?

Reponses :
  * Attaquant restreint aux inputs binaires   : Omega(2^k) requetes (pire cas)
  * Attaquant libre d'utiliser des reels      : exactement k requetes

Ce code :
  * Implemente les deux strategies.
  * Mesure empiriquement le nombre de requetes.
  * Compare les temps.
"""

import time
import numpy as np
from impl_01_corner_functions import corner_function


# ---------------------------------------------------------------------------
# Attaque BINAIRE : brute force sur les coins
# ---------------------------------------------------------------------------
def attack_binary(oracle, k, order="random"):
    """
    Attaquant qui n'envoie que des inputs binaires.
    Retourne (b_devine, n_requetes).
    """
    if order == "random":
        indices = np.random.permutation(2**k)
    else:
        indices = range(2**k)

    n = 0
    for idx in indices:
        n += 1
        candidate = [(int(idx) >> j) & 1 for j in range(k-1, -1, -1)]
        if oracle(candidate) > 0.5:
            return candidate, n
    return None, n


# ---------------------------------------------------------------------------
# Attaque REELLE : axe par axe depuis le centre
# ---------------------------------------------------------------------------
def attack_real(oracle, k):
    """
    Attaquant qui envoie des inputs reels.
    Strategie : partir du centre (0.5, ..., 0.5), pousser chaque axe de k/2.
    Retourne (b_devine, n_requetes).
    """
    center = np.full(k, 0.5)
    b = [0] * k
    n = 0
    for i in range(k):
        x = center.copy()
        x[i] += k / 2.0
        n += 1
        val = oracle(x.tolist())
        b[i] = 1 if val > 1e-9 else 0
    return b, n


# ---------------------------------------------------------------------------
# Experiences
# ---------------------------------------------------------------------------
def experiment_small_k(k=8, n_trials=5):
    """
    Compare les deux strategies pour k petit (pour que le binaire finisse).
    """
    print("=" * 60)
    print(f"Experience 1 - k = {k}, {n_trials} essais")
    print("=" * 60)
    print(f"{'trial':>6} | {'b cible':>18} | {'req bin':>10} | {'req real':>9}")
    print("-" * 55)

    np.random.seed(0)
    bin_counts = []
    real_counts = []
    for t in range(n_trials):
        b_target = np.random.randint(0, 2, size=k).tolist()

        def oracle(x, b=b_target):
            return corner_function(b, x)

        _, nb = attack_binary(oracle, k)
        _, nr = attack_real(oracle, k)

        bin_counts.append(nb)
        real_counts.append(nr)
        print(f"{t:>6} | {str(b_target):>18} | {nb:>10} | {nr:>9}")

    print()
    print(f"Moyenne binaire : {np.mean(bin_counts):.1f} requetes")
    print(f"Moyenne reelle  : {np.mean(real_counts):.1f} requetes")
    print(f"Ratio           : {np.mean(bin_counts) / np.mean(real_counts):.1f}x")


def experiment_scaling():
    """
    Montre la croissance : binaire = 2^k, reelle = k.
    """
    print()
    print("=" * 60)
    print("Experience 2 - Croissance en fonction de k")
    print("=" * 60)
    print(f"{'k':>3} | {'2^k (worst bin)':>16} | {'k (real)':>10} | {'gain':>18}")
    print("-" * 56)
    for k in [4, 8, 12, 16, 24, 32, 64, 128]:
        binary_worst = 2**k
        real_cost = k
        gain = binary_worst // real_cost
        print(f"{k:>3} | {binary_worst:>16d} | {real_cost:>10d} | {gain:>18d}")
    print()
    print("Pour k=128 (taille cle AES), l'attaquant binaire doit tester")
    print("~10^38 candidats, l'attaquant reel n'en teste que 128.")


def experiment_timing():
    """
    Chronometre pratiquement les deux attaques sur k = 20.
    Le binaire va tester jusqu'a 2^20 = 1M requetes.
    """
    print()
    print("=" * 60)
    print("Experience 3 - Temps CPU concret pour k = 20")
    print("=" * 60)
    k = 20
    np.random.seed(2025)
    b_target = np.random.randint(0, 2, size=k).tolist()

    def oracle(x, b=b_target):
        return corner_function(b, x)

    print(f"  cible b = {b_target[:8]}...(tronque)")

    # Reel
    t0 = time.perf_counter()
    b_real, nr = attack_real(oracle, k)
    t_real = time.perf_counter() - t0
    print(f"  Attaque reelle : {nr} requetes en {t_real*1000:.2f} ms")
    print(f"    trouve = {b_real[:8]}... correct : {b_real == b_target}")

    # Binaire (peut etre long, on tente)
    print("  Attaque binaire (essai partiel)...")
    t0 = time.perf_counter()
    n_tries = 0
    # On utilise un ordre systematique pour eviter les collisions memoire
    found = False
    for idx in range(2**k):
        n_tries += 1
        cand = [(idx >> j) & 1 for j in range(k-1, -1, -1)]
        if oracle(cand) > 0.5:
            found = True
            break
        if time.perf_counter() - t0 > 10.0:
            print(f"    ABANDON apres 10 secondes ({n_tries} requetes testees)")
            break
    t_bin = time.perf_counter() - t0
    if found:
        print(f"  Attaque binaire : {n_tries} requetes en {t_bin:.2f} s")
    else:
        # Extrapolation
        rate = n_tries / t_bin
        expected = 2**(k-1) / rate  # moyenne
        print(f"    Debit observe : {rate:.0f} req/s")
        print(f"    Temps prevu moyen : {expected:.2f} s pour terminer")


def experiment_grover_comparison():
    """
    Petit tableau pour comparer classique, quantique (Grover), reel.
    """
    print()
    print("=" * 60)
    print("Experience 4 - Classique vs Quantique vs Reel (analytique)")
    print("=" * 60)
    print(f"{'k':>3} | {'Classic 2^k':>15} | {'Grover sqrt(2^k)':>18} | {'Reel k':>10}")
    print("-" * 55)
    for k in [8, 16, 32, 64, 128]:
        classic = 2**k
        # sqrt d'un int en Python : on utilise la division entiere binaire
        grover = 2**(k // 2) if k % 2 == 0 else int(2**(k/2))
        real = k
        # affichage en scientifique pour les grands nombres
        print(f"{k:>3} | {classic:>15e} | {grover:>18e} | {real:>10d}")
    print()
    print("Le gain reel est encore MEILLEUR que Grover pour ce probleme jouet.")


if __name__ == "__main__":
    experiment_small_k(k=8, n_trials=5)
    experiment_scaling()
    experiment_grover_comparison()
    experiment_timing()
    print()
    print("Fin des experiences sur le gap exponentiel.")
