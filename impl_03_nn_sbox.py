"""
Implementation 03 - NN_SB (S-box comme DNN a corner functions)
==============================================================

L'operation non-lineaire de AES : SubBytes applique la S-box a chaque byte.

Idee du papier :
  * Voir la S-box comme 8 fonctions booleennes f_0, ..., f_7 : {0,1}^8 -> {0,1}
    (chacune calculant un bit de sortie).
  * Pour chaque fonction f_o, lister l'ensemble C_o = { x in {0,1}^8 : f_o(x) = 1 }
    (les "coins actifs").
  * Le bit de sortie = somme des corner functions sur les coins de C_o :
        bit_o(x) = sum_{c in C_o} corner_c(x)
  * Sur inputs binaires, exactement UNE corner function est active a la fois,
    donc la somme est 0 ou 1. Sur reels, ca fuit.

Cout :
  * ~128 coins actifs par bit de sortie (S-box equilibree)
  * 8 bits de sortie
  * Environ 1024 neurones par S-box
"""

import numpy as np
from impl_01_corner_functions import corner_function
from impl_02_nn_xor_blocks import byte_to_bits, bits_to_byte

# S-box AES standard
SBOX = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
]


def build_active_corners_for_bit(lut, bit_index):
    """
    Pour une table de lookup (lut : {0,...,255} -> {0,...,255}) et un bit
    de sortie (0 = MSB, 7 = LSB), renvoie la liste des inputs binaires (8-bits)
    ou le bit de sortie vaut 1.
    """
    active = []
    for x in range(256):
        y = lut[x]
        bit_val = (y >> (7 - bit_index)) & 1
        if bit_val == 1:
            active.append(byte_to_bits(x))
    return active


# On precalcule les 8 listes de coins actifs pour la S-box.
SBOX_ACTIVE_CORNERS = [
    build_active_corners_for_bit(SBOX, o) for o in range(8)
]


def nn_sb_byte(x_bits):
    """
    Applique la DNN-S-box a un byte represente en vecteur de 8 bits.

    Pour chaque bit de sortie o :
        y_o = sum_{c in C_o} corner_c(x_bits)

    Sur inputs binaires : y_o vaut 0 ou 1.
    Sur inputs reels : y_o peut prendre des valeurs qui revelent x.
    """
    y = np.zeros(8, dtype=np.float64)
    for o in range(8):
        for c in SBOX_ACTIVE_CORNERS[o]:
            y[o] += corner_function(c, x_bits)
    return y


def nn_sb_state(state_bits_128):
    """
    Applique nn_sb_byte a chaque byte du state (16 bytes = 128 bits).
    """
    out = np.zeros(128, dtype=np.float64)
    for i in range(16):
        x = state_bits_128[8*i : 8*(i+1)]
        out[8*i : 8*(i+1)] = nn_sb_byte(x)
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_sbox_binary_correct():
    """
    Verifie que sur les 256 inputs binaires, NN_SB = S-box AES.
    """
    print("=" * 60)
    print("Test 1 - NN_SB sur les 256 inputs binaires")
    print("=" * 60)
    all_ok = True
    fails = 0
    for x in range(256):
        x_bits = byte_to_bits(x)
        y_bits = nn_sb_byte(x_bits)
        y = bits_to_byte(y_bits)
        expected = SBOX[x]
        if y != expected:
            all_ok = False
            fails += 1
            if fails <= 5:
                print(f"  ECHEC : x={x:#04x} => nn={y:#04x}, sbox={expected:#04x}")
    print(f"  {256-fails}/256 bytes OK ({256*100 // 256 if all_ok else (256-fails)*100//256}%)")
    print(f"  Correction totale : {all_ok}")
    return all_ok


def test_sbox_counts():
    """
    Compte le nombre de coins actifs pour chaque bit.
    Le papier annonce ~128 par bit (S-box equilibree).
    """
    print()
    print("=" * 60)
    print("Test 2 - Nombre de coins actifs par bit de sortie")
    print("=" * 60)
    total = 0
    for o in range(8):
        n = len(SBOX_ACTIVE_CORNERS[o])
        total += n
        print(f"  bit {o} : {n} coins actifs")
    print(f"  TOTAL : {total} neurones dans la couche cachee d'une S-box DNN")
    print(f"  (papier annonce ~1024 neurones par S-box)")


def test_sbox_state():
    """
    Verifie SubBytes sur les 16 bytes du state.
    """
    print()
    print("=" * 60)
    print("Test 3 - NN_SB sur un state complet")
    print("=" * 60)
    from impl_02_nn_xor_blocks import bytes_to_bits128, bits128_to_bytes
    state = bytes.fromhex("193de3bea0f4e22b9ac68d2ae9f84808")
    state_bits = bytes_to_bits128(state)
    out_bits = nn_sb_state(state_bits)
    out = bits128_to_bytes(out_bits)
    expected = bytes(SBOX[b] for b in state)
    ok = out == expected
    print(f"  Input    : {state.hex()}")
    print(f"  NN_SB    : {out.hex()}")
    print(f"  Expected : {expected.hex()}")
    print(f"  OK       : {ok}")
    return ok


def test_sbox_leak_on_real():
    """
    Montre que sur input reel, la sortie n'est PLUS un byte binaire.
    Elle contient des combinaisons lineaires de plusieurs corner functions.
    """
    print()
    print("=" * 60)
    print("Test 4 - Fuite sur input reel (attaque S-box)")
    print("=" * 60)
    # On evalue NN_SB au centre du hypercube
    x_bits = np.full(8, 0.5)
    y = nn_sb_byte(x_bits)
    print(f"  Input reel : {x_bits}")
    print(f"  Sortie DNN : {y}")
    print("  (Toutes les valeurs sont dans [0, ~1] mais NON binaires !)")


if __name__ == "__main__":
    r = []
    r.append(test_sbox_binary_correct())
    test_sbox_counts()
    r.append(test_sbox_state())
    test_sbox_leak_on_real()
    print()
    print("=" * 60)
    print(f"BILAN : {sum(r)}/{len(r)} tests binaires OK")
    print("=" * 60)
