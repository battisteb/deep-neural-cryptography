"""
Implementation 01 - Corner Functions
====================================

Brique de base du papier de Shamir "Deep Neural Cryptography".

Une corner function corner_b : R^k -> R indique si l'entree x est proche
du coin b in {0,1}^k du hypercube.

Formule :
    corner_b(x) = ReLU(sum_{i: b_i=1} x_i + sum_{i: b_i=0} (1 - x_i) - k + 1)

Proprietes cles :
  * Sur les 2^k coins du hypercube :
      - corner_b(b) = 1
      - corner_b(x) = 0 pour tout autre coin x
  * Sur les points reels (0.5, ..., 0.5) : sortie 0
  * Sur les points "extremes" hors du cube : sortie > 1 (fuite exploitable)
"""

import numpy as np


def relu(x):
    return np.maximum(0.0, x)


def corner_function(b, x):
    """
    Corner function du papier.

    Args
    ----
    b : array-like de {0, 1}, longueur k
        Le coin cible.
    x : array-like de reels, meme longueur
        Le point ou l'on evalue.

    Returns
    -------
    float
        Valeur de corner_b(x).
    """
    b = np.asarray(b, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    k = len(b)
    # somme sur b_i=1 de x_i  +  somme sur b_i=0 de (1 - x_i)
    s = np.sum(b * x + (1 - b) * (1 - x))
    return float(relu(s - k + 1))


def demo_corners_hypercube():
    """
    Verifie sur k=3 que corner_b vaut 1 en b et 0 partout ailleurs
    sur les 8 coins du cube.
    """
    print("=" * 60)
    print("Demo 1 - corner_b sur les coins du hypercube k=3")
    print("=" * 60)
    k = 3
    b = [1, 0, 1]
    print(f"b = {b}")
    print(f"{'coin':>10} | corner_b(coin)")
    print("-" * 28)
    for i in range(2**k):
        coin = [(i >> j) & 1 for j in range(k-1, -1, -1)]
        val = corner_function(b, coin)
        marker = " <- b" if coin == b else ""
        print(f"{str(coin):>10} | {val:.3f}{marker}")


def demo_center_gives_zero():
    """
    Verifie que corner_b(centre) = 0 pour tout b, des que k >= 2.
    C'est le point de depart de l'attaque par input reel.
    """
    print()
    print("=" * 60)
    print("Demo 2 - corner_b au centre du cube")
    print("=" * 60)
    for k in [2, 3, 8, 16, 32]:
        b = np.random.randint(0, 2, size=k)
        center = np.full(k, 0.5)
        val = corner_function(b, center)
        print(f"k={k:2d}  b={b.tolist()[:6]}...  corner_b(0.5,...,0.5) = {val:.3f}")


def demo_axis_movement():
    """
    Demontre le mecanisme de l'attaque : partir du centre, pousser un axe
    de k/2, et observer si la sortie devient positive.
    """
    print()
    print("=" * 60)
    print("Demo 3 - Attaque par mouvement d'axe (k=3, b=(1,0,1))")
    print("=" * 60)
    k = 3
    b = [1, 0, 1]
    center = np.full(k, 0.5)
    for i in range(k):
        x = center.copy()
        x[i] += k / 2.0  # pousser l'axe i
        val = corner_function(b, x)
        recovered = 1 if val > 0 else 0
        ok = "OK" if recovered == b[i] else "KO"
        print(f"  axe {i} : x = {x.tolist()}, corner_b = {val:.3f} "
              f"=> b_{i} = {recovered} (vrai b_{i}={b[i]}) [{ok}]")


def demo_leak_outside_cube():
    """
    Sur un input EXTRA-cube (avec des valeurs >>1), la corner function
    peut renvoyer de tres grandes valeurs, revelant b entierement.
    """
    print()
    print("=" * 60)
    print("Demo 4 - Fuite hors du cube (input non binaire)")
    print("=" * 60)
    k = 8
    b = np.random.randint(0, 2, size=k)
    # Un input "amplificateur" : b lui-meme mis a l'echelle
    x = 10.0 * b
    val = corner_function(b, x)
    print(f"  b = {b.tolist()}")
    print(f"  x = 10 * b = {x.tolist()}")
    print(f"  corner_b(x) = {val:.3f}  (enorme -> l'attaquant sait qu'il est proche de b)")


if __name__ == "__main__":
    demo_corners_hypercube()
    demo_center_gives_zero()
    demo_axis_movement()
    demo_leak_outside_cube()
    print()
    print("Fin des demos corner functions.")
