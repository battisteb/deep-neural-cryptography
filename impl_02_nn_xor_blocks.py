"""
Implementation 02 - NN_XOR et NN_ARK
====================================

Ces briques implementent XOR et AddRoundKey dans un DNN a ReLU.

Idee cle : sur des inputs binaires,
    XOR(x1, x2) = |x1 - x2| = ReLU(x1 - x2) + ReLU(x2 - x1)

Ce module fournit :
  * nn_xor2      : XOR de 2 bits
  * nn_xor8      : XOR de 2 bytes (bit-a-bit)
  * nn_xor128    : XOR de 2 mots 128 bits
  * nn_xor8_4    : XOR de 4 bytes (utilise dans MixColumns)
  * nn_ark       : AddRoundKey (XOR avec cle fixee dans les poids)

Verification : on compare a xor bit-a-bit standard sur tous les 4 bits
possibles pour NN_XOR2.
"""

import numpy as np


def relu(x):
    return np.maximum(0.0, x)


# ---------------------------------------------------------------------------
# NN_XOR de 2 bits
# ---------------------------------------------------------------------------
def nn_xor2(x1, x2):
    """
    XOR(x1, x2) = ReLU(x1 - x2) + ReLU(x2 - x1) = |x1 - x2|.

    Sur inputs binaires :
      (0,0) -> 0     (0,1) -> 1
      (1,0) -> 1     (1,1) -> 0

    Sur inputs reels, c'est la valeur absolue.
    """
    return relu(x1 - x2) + relu(x2 - x1)


# ---------------------------------------------------------------------------
# NN_XOR8 : XOR de 2 bytes representes comme vecteurs de 8 bits
# ---------------------------------------------------------------------------
def nn_xor8(a, b):
    """
    a, b : arrays de 8 bits (ou reels).
    Retourne un array de 8 valeurs, XOR bit-a-bit.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return relu(a - b) + relu(b - a)


# ---------------------------------------------------------------------------
# NN_XOR128 : XOR de 2 mots 128 bits
# ---------------------------------------------------------------------------
def nn_xor128(a, b):
    """
    a, b : arrays de 128 valeurs.
    Retourne un array de 128 valeurs, XOR bit-a-bit.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return relu(a - b) + relu(b - a)


# ---------------------------------------------------------------------------
# NN_XOR8 a 4 entrees
# ---------------------------------------------------------------------------
def nn_xor8_4(a, b, c, d):
    """
    XOR bit-a-bit de 4 bytes. Utilise dans MixColumns.

    Implementation : composition binaire :
        a XOR b XOR c XOR d = ((a XOR b) XOR c) XOR d

    Chaque XOR est en profondeur 1 de ReLU. Total : 3 niveaux -> profondeur 3
    en ReLU par bit de sortie.
    """
    step1 = nn_xor8(a, b)
    step2 = nn_xor8(step1, c)
    step3 = nn_xor8(step2, d)
    return step3


# ---------------------------------------------------------------------------
# NN_ARK : AddRoundKey
# ---------------------------------------------------------------------------
def nn_ark(state_bits, round_key_bits):
    """
    AddRoundKey : XOR entre le state (128 bits) et la round key (128 bits).

    En pratique dans le DNN, la round_key est *figee* dans les poids
    du reseau : le neurone qui traite le bit j calcule
        - XOR(x_j, 0) = x_j si k_j = 0
        - XOR(x_j, 1) = 1 - x_j si k_j = 1
    et sa formulation ReLU est constante en la valeur k_j.
    """
    return nn_xor128(state_bits, round_key_bits)


# ---------------------------------------------------------------------------
# Utils : conversion byte <-> vecteur de bits
# ---------------------------------------------------------------------------
def byte_to_bits(b):
    """0x53 -> [0,1,0,1,0,0,1,1]  (MSB first)."""
    return np.array([(b >> (7 - i)) & 1 for i in range(8)], dtype=np.float64)


def bits_to_byte(bits):
    """[0,1,0,1,0,0,1,1] -> 0x53. Arrondit au bit le plus proche."""
    bits = np.round(np.asarray(bits)).astype(int)
    v = 0
    for bit in bits:
        v = (v << 1) | int(bit)
    return v


def bytes_to_bits128(bytes_seq):
    """16 octets -> vecteur de 128 bits (MSB de chaque byte d'abord)."""
    bits = np.zeros(128, dtype=np.float64)
    for i, b in enumerate(bytes_seq):
        bits[8*i:8*(i+1)] = byte_to_bits(b)
    return bits


def bits128_to_bytes(bits):
    """Inverse de bytes_to_bits128."""
    bits = np.round(np.asarray(bits)).astype(int)
    out = bytearray(16)
    for i in range(16):
        out[i] = bits_to_byte(bits[8*i:8*(i+1)])
    return bytes(out)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_xor2_truth_table():
    print("=" * 60)
    print("Test 1 - Table de verite NN_XOR2")
    print("=" * 60)
    print("x1 | x2 | NN_XOR2 | XOR standard")
    print("-" * 40)
    ok = True
    for x1 in (0, 1):
        for x2 in (0, 1):
            r = nn_xor2(x1, x2)
            std = x1 ^ x2
            match = int(round(r)) == std
            ok = ok and match
            print(f" {x1} |  {x2} | {r:7.3f} | {std}")
    print(f"\nToutes correctes : {ok}")
    return ok


def test_xor8_random():
    print()
    print("=" * 60)
    print("Test 2 - NN_XOR8 sur 100 paires de bytes aleatoires")
    print("=" * 60)
    np.random.seed(0)
    all_ok = True
    for _ in range(100):
        a = np.random.randint(0, 256)
        b = np.random.randint(0, 256)
        a_bits = byte_to_bits(a)
        b_bits = byte_to_bits(b)
        r_bits = nn_xor8(a_bits, b_bits)
        r = bits_to_byte(r_bits)
        expected = a ^ b
        if r != expected:
            print(f"  ECHEC : a={a:#x}, b={b:#x}, dnn={r:#x}, std={expected:#x}")
            all_ok = False
    print(f"Toutes correctes : {all_ok}")
    return all_ok


def test_xor128_random():
    print()
    print("=" * 60)
    print("Test 3 - NN_XOR128 sur 10 paires de 16 bytes aleatoires")
    print("=" * 60)
    np.random.seed(42)
    all_ok = True
    for _ in range(10):
        a = bytes(np.random.randint(0, 256, size=16).tolist())
        b = bytes(np.random.randint(0, 256, size=16).tolist())
        a_bits = bytes_to_bits128(a)
        b_bits = bytes_to_bits128(b)
        r_bits = nn_xor128(a_bits, b_bits)
        r = bits128_to_bytes(r_bits)
        expected = bytes(x ^ y for x, y in zip(a, b))
        if r != expected:
            all_ok = False
            print(f"  ECHEC : {a.hex()} XOR {b.hex()} -> {r.hex()} != {expected.hex()}")
    print(f"Toutes correctes : {all_ok}")
    return all_ok


def test_ark_with_fixed_key():
    print()
    print("=" * 60)
    print("Test 4 - NN_ARK avec cle figee")
    print("=" * 60)
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    state = bytes.fromhex("3243f6a8885a308d313198a2e0370734")

    state_bits = bytes_to_bits128(state)
    key_bits = bytes_to_bits128(key)

    out_bits = nn_ark(state_bits, key_bits)
    out = bits128_to_bytes(out_bits)
    expected = bytes(x ^ y for x, y in zip(state, key))
    ok = out == expected
    print(f"State    : {state.hex()}")
    print(f"Key      : {key.hex()}")
    print(f"NN_ARK   : {out.hex()}")
    print(f"Expected : {expected.hex()}")
    print(f"OK       : {ok}")
    return ok


def test_leak_real_inputs():
    """
    Montre que sur inputs reels, NN_XOR2 = |x1 - x2| revele la cle.
    C'est l'attaque par symetrie du papier (jour 5).
    """
    print()
    print("=" * 60)
    print("Test 5 - Fuite reelle : NN_XOR2 sur inputs non binaires")
    print("=" * 60)
    print("On simule NN_ARK avec k=0 puis k=1, en variant l'input x1.")
    print("La sortie |x1 - k| est symmetrique autour de x1 = k.")
    print()
    print("  x1   | k=0 : |x1 - 0| | k=1 : |x1 - 1|")
    print("-" * 50)
    for x1 in [-0.5, 0.0, 0.3, 0.5, 0.7, 1.0, 1.5]:
        r0 = nn_xor2(x1, 0)
        r1 = nn_xor2(x1, 1)
        print(f"  {x1:5.2f} | {r0:14.3f} | {r1:15.3f}")
    print()
    print("L'attaquant qui envoie x1 = 0.5 obtient 0.5 dans les deux cas,")
    print("mais s'il envoie x1 = 0 puis x1 = 1, les sorties donnent {0, 1} ou {1, 0}")
    print("selon la valeur de la cle => cle revelee en 2 requetes.")


if __name__ == "__main__":
    r = []
    r.append(test_xor2_truth_table())
    r.append(test_xor8_random())
    r.append(test_xor128_random())
    r.append(test_ark_with_fixed_key())
    test_leak_real_inputs()
    print()
    print("=" * 60)
    print(f"BILAN : {sum(r)}/{len(r)} tests OK")
    print("=" * 60)
