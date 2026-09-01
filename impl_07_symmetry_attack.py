"""
Implementation 07 - Attaque par symetrie (Section 7.1-7.2)
==========================================================

Le coeur du papier : recuperer la cle AES en TEMPS LINEAIRE en envoyant
des plaintexts REELS au DNN.

Idee :
  * NN_XOR2(x, k) = |x - k|.
  * Cette valeur absolue est SYMETRIQUE autour de x = k.
  * Donc pour k=0 : |(-eps)-0| = |(+eps)-0| = eps
    Pour k=1 : |(-eps)-1| = 1+eps  et  |(+eps)-1| = 1-eps  (differents !)
    Pour k=1 : |(1-eps)-1| = |(1+eps)-1| = eps  (collision)
  * Donc pour chaque bit i, on envoie 4 plaintexts (2 paires), on chiffre,
    on regarde quelle paire produit une collision.
  * La paire qui collide revele k_i.

Cout : 128 bits x 4 plaintexts = 512 chiffrements pour recuperer 128 bits.

Point subtil : la collision APRES ARK initial est PARFAITE (les 2 etats
sont IDENTIQUES). Comme les 10 rounds suivants sont deterministes, les 2
ciphertexts sont aussi identiques. C'est la magie.
"""

import numpy as np
import time
from impl_02_nn_xor_blocks import (
    bytes_to_bits128, bits128_to_bytes, nn_ark,
)
from impl_03_nn_sbox import nn_sb_state
from impl_04_nn_mixcolumns import nn_sr_bits, nn_mc_state
from impl_05_aes_as_dnn import key_schedule


# ---------------------------------------------------------------------------
# AES-as-DNN qui accepte un vecteur de 128 REELS en entree
# ---------------------------------------------------------------------------
def nn_aes_encrypt_real(bits_real, key_16):
    """
    Chiffre un vecteur de 128 reels via AES-as-DNN.
    Contrairement a nn_aes_encrypt de impl_05, on ne passe pas par bytes.
    On garde les valeurs FLOTTANTES en sortie.

    Retourne : array de 128 floats.
    """
    round_keys = key_schedule(key_16)
    round_keys_bits = [bytes_to_bits128(k) for k in round_keys]

    x = np.asarray(bits_real, dtype=np.float64).copy()

    # Pre-round ARK
    x = nn_ark(x, round_keys_bits[0])

    # 9 rounds pleins
    for r in range(1, 10):
        x = nn_sb_state(x)
        x = nn_sr_bits(x)
        x = nn_mc_state(x)
        x = nn_ark(x, round_keys_bits[r])

    # Round final (pas de MixColumns)
    x = nn_sb_state(x)
    x = nn_sr_bits(x)
    x = nn_ark(x, round_keys_bits[10])
    return x


# ---------------------------------------------------------------------------
# GenPairs_sym (Algorithme 5 du papier)
# ---------------------------------------------------------------------------
def gen_pairs_sym(p_bits, i, eps=0.1):
    """
    Genere 2 paires de plaintexts pour tester le bit i.

    p_bits : vecteur de base de 128 bits (0.0 ou 1.0), sera modifie sur i.
    i      : index du bit a attaquer.
    eps    : petite perturbation.

    Retourne : ((x0, x0p), (x1, x1p)) 4 vecteurs de 128 reels.
    """
    p = np.asarray(p_bits, dtype=np.float64)

    # Paire 0 : test pour k_i = 0
    x0 = p.copy(); x0[i] = -eps
    x0p = p.copy(); x0p[i] = +eps

    # Paire 1 : test pour k_i = 1
    x1 = p.copy(); x1[i] = 1 - eps
    x1p = p.copy(); x1p[i] = 1 + eps

    return (x0, x0p), (x1, x1p)


# ---------------------------------------------------------------------------
# Algorithme 4 : Key Recovery bit par bit
# ---------------------------------------------------------------------------
def recover_key_symmetry(key_16, eps=0.1, verbose=True, tol=1e-9,
                          n_bits_target=128, seed=0):
    """
    Attaque par symetrie complete.
    Retourne la cle devinee (bytes).
    """
    np.random.seed(seed)
    recovered = np.full(128, -1, dtype=int)  # -1 = pas encore recupere
    n_calls = 0
    n_fail_bits = 0

    max_attempts = 3
    for attempt in range(max_attempts):
        if verbose:
            print(f"\n  Tentative {attempt+1} : "
                  f"bits deja trouves = {np.sum(recovered != -1)}/{n_bits_target}")

        # Choisir un plaintext aleatoire binaire
        p_bytes = np.random.randint(0, 256, size=16, dtype=np.uint8)
        p_bits = bytes_to_bits128(bytes(p_bytes))

        for i in range(n_bits_target):
            if recovered[i] != -1:
                continue

            (x0, x0p), (x1, x1p) = gen_pairs_sym(p_bits, i, eps)

            c0  = nn_aes_encrypt_real(x0,  key_16); n_calls += 1
            c0p = nn_aes_encrypt_real(x0p, key_16); n_calls += 1
            c1  = nn_aes_encrypt_real(x1,  key_16); n_calls += 1
            c1p = nn_aes_encrypt_real(x1p, key_16); n_calls += 1

            collide0 = np.max(np.abs(c0 - c0p)) < tol
            collide1 = np.max(np.abs(c1 - c1p)) < tol

            if collide0 and not collide1:
                recovered[i] = 0
            elif collide1 and not collide0:
                recovered[i] = 1
            else:
                # unlucky cancellation, on essaie avec un autre p
                n_fail_bits += 1
                continue

        n_left = np.sum(recovered == -1)
        if n_left == 0:
            break

    if verbose:
        print(f"\n  Total chiffrements  : {n_calls}")
        print(f"  Cancellations rencontrees : {n_fail_bits}")

    return recovered, n_calls


def bits_to_key_bytes(bits128):
    """[b_0, b_1, ...b_127] -> 16 bytes."""
    key = bytearray(16)
    for byte_i in range(16):
        v = 0
        for bit_i in range(8):
            b = bits128[8*byte_i + bit_i]
            if b < 0: b = 0  # bit non recupere : on met 0
            v = (v << 1) | int(b)
        key[byte_i] = v
    return bytes(key)


# ---------------------------------------------------------------------------
# Test 1 : verification du principe sur 1 seul bit
# ---------------------------------------------------------------------------
def test_single_bit_recovery():
    print("=" * 60)
    print("Test 1 - Principe de l'attaque : recuperer le bit 0 de la cle")
    print("=" * 60)

    # Cle connue : premier bit vaut 0 (MSB de 0x2b = 0010 1011)
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    print(f"  Cle utilisee : {key.hex()}")
    print(f"  Premier byte : 0x{key[0]:02x} = {bin(key[0])[2:].zfill(8)}")
    print(f"  Bit 0 (MSB) attendu : {(key[0] >> 7) & 1}")
    print()

    eps = 0.1
    p_bytes = bytes.fromhex("00112233445566778899aabbccddeeff")
    p_bits = bytes_to_bits128(p_bytes)

    (x0, x0p), (x1, x1p) = gen_pairs_sym(p_bits, 0, eps)

    print("  Envoi de 4 plaintexts :")
    print(f"    x0 [bit0=-eps={-eps}]  x0'[bit0=+eps={+eps}]  (paire k_0=0)")
    print(f"    x1 [bit0=1-eps={1-eps}] x1'[bit0=1+eps={1+eps}]  (paire k_0=1)")
    print()

    print("  Chiffrement (peut prendre 2-3 min)...")
    t0 = time.perf_counter()
    c0  = nn_aes_encrypt_real(x0,  key)
    c0p = nn_aes_encrypt_real(x0p, key)
    c1  = nn_aes_encrypt_real(x1,  key)
    c1p = nn_aes_encrypt_real(x1p, key)
    dt = time.perf_counter() - t0
    print(f"  4 chiffrements en {dt:.1f} s")

    diff0 = np.max(np.abs(c0 - c0p))
    diff1 = np.max(np.abs(c1 - c1p))
    print()
    print(f"  Ecart max c0 vs c0' : {diff0:.6e}")
    print(f"  Ecart max c1 vs c1' : {diff1:.6e}")

    recovered = 0 if diff0 < diff1 else 1
    actual = (key[0] >> 7) & 1
    print(f"  => k_0 devine = {recovered}, k_0 reel = {actual}, "
          f"correct = {recovered == actual}")
    return recovered == actual


# ---------------------------------------------------------------------------
# Test 2 : recuperer les 8 premiers bits (= 1er byte)
# ---------------------------------------------------------------------------
def test_first_byte_recovery():
    print()
    print("=" * 60)
    print("Test 2 - Recuperer les 8 premiers bits de la cle")
    print("=" * 60)

    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    print(f"  Cle          : {key.hex()}")
    print(f"  1er byte cible : 0x{key[0]:02x} = {bin(key[0])[2:].zfill(8)}")
    print(f"  8 chiffrements de reference sur k=0 en 4 par bit = 32 forward passes")
    print()

    t0 = time.perf_counter()
    bits, n_calls = recover_key_symmetry(key, eps=0.1, verbose=True,
                                          n_bits_target=8, seed=42)
    dt = time.perf_counter() - t0

    # Compare aux 8 premiers bits de la cle
    real_bits = [(key[0] >> (7 - i)) & 1 for i in range(8)]
    ok = all(bits[i] == real_bits[i] for i in range(8))
    print()
    print(f"  8 bits recuperes : {bits[:8].tolist()}")
    print(f"  8 bits reels     : {real_bits}")
    print(f"  Correct          : {ok}")
    print(f"  Temps            : {dt:.1f} s ({n_calls} chiffrements)")
    return ok


# ---------------------------------------------------------------------------
# Test 3 : montrer la symetrie sur inputs reels (sans le chiffrement complet)
# ---------------------------------------------------------------------------
def test_symmetry_visualization():
    print()
    print("=" * 60)
    print("Test 3 - Visualisation de la symetrie |x - k|")
    print("=" * 60)
    print("Sortie de NN_XOR2(x, k) autour du 'centre' de symetrie")
    print()
    print("  x      | |x - 0| | |x - 1|")
    print("-" * 32)
    for x in np.linspace(-0.3, 1.3, 9):
        v0 = abs(x - 0)
        v1 = abs(x - 1)
        print(f"  {x:5.2f}  | {v0:.3f}   | {v1:.3f}")
    print()
    print("On voit : |x - 0| est symmetrique autour de x=0 (paire 0)")
    print("          |x - 1| est symmetrique autour de x=1 (paire 1)")
    print("=> les paires 'centrees' sur la valeur reelle du bit collident.")


if __name__ == "__main__":
    test_symmetry_visualization()
    ok1 = test_single_bit_recovery()
    # Le test complet est TRES long (chaque chiffrement DNN prend ~30s).
    # On le laisse en option.
    import sys
    if "--full" in sys.argv:
        ok2 = test_first_byte_recovery()
    else:
        print()
        print("=" * 60)
        print("Passer '--full' pour lancer aussi le test des 8 premiers bits")
        print("(long : ~15-30 min de calcul).")
        print("=" * 60)
        ok2 = None

    print()
    print("=" * 60)
    if ok2 is not None:
        print(f"BILAN : test 1 = {ok1}, test 2 = {ok2}")
    else:
        print(f"BILAN : test 1 = {ok1}")
    print("=" * 60)
