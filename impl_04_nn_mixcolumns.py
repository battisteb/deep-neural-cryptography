"""
Implementation 04 - NN_MC (MixColumns comme DNN)
================================================

MixColumns multiplie chaque colonne du state par une matrice fixe dans F_{2^8}.

Difficulte : la multiplication par 2 (xtimes) inclut une reduction modulo
m(x) = x^8 + x^4 + x^3 + x + 1 (soit XOR avec 0x1b si le bit de poids fort
vaut 1). C'est non-lineaire au niveau bit.

Solution du papier : traiter MUL2 et MUL3 comme des tables de lookup
{0,1}^8 -> {0,1}^8, et les implementer avec des corner functions
(exactement comme la S-box).

Pour NN_MC d'une colonne, on assemble via XOR de 4 bytes :
   a_1 = MUL2(a_0) XOR MUL3(b_0) XOR c_0     XOR d_0
   b_1 = a_0       XOR MUL2(b_0) XOR MUL3(c_0) XOR d_0
   c_1 = a_0       XOR b_0       XOR MUL2(c_0) XOR MUL3(d_0)
   d_1 = MUL3(a_0) XOR b_0       XOR c_0     XOR MUL2(d_0)
"""

import numpy as np
from impl_01_corner_functions import corner_function
from impl_02_nn_xor_blocks import (
    byte_to_bits, bits_to_byte, nn_xor8_4,
    bytes_to_bits128, bits128_to_bytes,
)


# ---------------------------------------------------------------------------
# Tables MUL2 et MUL3 sur F_{2^8}
# ---------------------------------------------------------------------------
def xtimes(b):
    """Multiplication par 2 dans GF(2^8) avec m(x) = 0x11b."""
    return ((b << 1) & 0xff) ^ (0x1b if (b & 0x80) else 0)


MUL2_TABLE = [xtimes(b) for b in range(256)]
MUL3_TABLE = [xtimes(b) ^ b for b in range(256)]  # 3x = 2x XOR x


# ---------------------------------------------------------------------------
# Precalcul des coins actifs pour NN_MUL2 et NN_MUL3
# ---------------------------------------------------------------------------
def build_active_corners_for_bit(lut, bit_index):
    active = []
    for x in range(256):
        y = lut[x]
        bit_val = (y >> (7 - bit_index)) & 1
        if bit_val == 1:
            active.append(byte_to_bits(x))
    return active


MUL2_ACTIVE_CORNERS = [
    build_active_corners_for_bit(MUL2_TABLE, o) for o in range(8)
]
MUL3_ACTIVE_CORNERS = [
    build_active_corners_for_bit(MUL3_TABLE, o) for o in range(8)
]


# ---------------------------------------------------------------------------
# NN_MUL2 et NN_MUL3 (comme la S-box)
# ---------------------------------------------------------------------------
def nn_mul2_byte(x_bits):
    y = np.zeros(8, dtype=np.float64)
    for o in range(8):
        for c in MUL2_ACTIVE_CORNERS[o]:
            y[o] += corner_function(c, x_bits)
    return y


def nn_mul3_byte(x_bits):
    y = np.zeros(8, dtype=np.float64)
    for o in range(8):
        for c in MUL3_ACTIVE_CORNERS[o]:
            y[o] += corner_function(c, x_bits)
    return y


# ---------------------------------------------------------------------------
# NN_SR : ShiftRows (permutation pure, GRATUIT en neurones)
# ---------------------------------------------------------------------------
# Layout du state AES : 16 octets ranges par colonnes :
#   colonne c, ligne r  ->  index 4c + r
# ShiftRows : ligne r decale de r positions a gauche.
def shift_rows_state_bytes(state16):
    """Applique ShiftRows sur un array de 16 bytes."""
    out = np.zeros(16, dtype=state16.dtype)
    for c in range(4):
        for r in range(4):
            out[4*c + r] = state16[4*((c + r) % 4) + r]
    return out


def nn_sr_bits(state_bits):
    """
    Applique ShiftRows sur les 128 bits.
    C'est juste un re-arrangement de la topologie du DNN. Aucun neurone.
    """
    state_bits = np.asarray(state_bits)
    out = np.zeros_like(state_bits)
    for c in range(4):
        for r in range(4):
            src = 4*((c + r) % 4) + r
            dst = 4*c + r
            out[8*dst:8*(dst+1)] = state_bits[8*src:8*(src+1)]
    return out


# ---------------------------------------------------------------------------
# NN_MC : MixColumns par colonne (Algorithme 3 du papier)
# ---------------------------------------------------------------------------
def nn_mc_column(a, b, c, d):
    """
    a, b, c, d : bytes (vecteurs 8-bits) d'une colonne.
    Retourne (a', b', c', d') apres MixColumns.
    """
    mul2_a = nn_mul2_byte(a)
    mul2_b = nn_mul2_byte(b)
    mul2_c = nn_mul2_byte(c)
    mul2_d = nn_mul2_byte(d)
    mul3_a = nn_mul3_byte(a)
    mul3_b = nn_mul3_byte(b)
    mul3_c = nn_mul3_byte(c)
    mul3_d = nn_mul3_byte(d)

    a1 = nn_xor8_4(mul2_a, mul3_b, c,      d)
    b1 = nn_xor8_4(a,      mul2_b, mul3_c, d)
    c1 = nn_xor8_4(a,      b,      mul2_c, mul3_d)
    d1 = nn_xor8_4(mul3_a, b,      c,      mul2_d)
    return a1, b1, c1, d1


def nn_mc_state(state_bits_128):
    """
    Applique NN_MC sur chacune des 4 colonnes du state.
    Layout : bytes 0-3 = colonne 0, bytes 4-7 = colonne 1, etc.
    """
    out = np.zeros(128, dtype=np.float64)
    for c in range(4):
        a = state_bits_128[8*(4*c + 0) : 8*(4*c + 1)]
        b = state_bits_128[8*(4*c + 1) : 8*(4*c + 2)]
        cc = state_bits_128[8*(4*c + 2) : 8*(4*c + 3)]
        d = state_bits_128[8*(4*c + 3) : 8*(4*c + 4)]
        a1, b1, c1, d1 = nn_mc_column(a, b, cc, d)
        out[8*(4*c + 0) : 8*(4*c + 1)] = a1
        out[8*(4*c + 1) : 8*(4*c + 2)] = b1
        out[8*(4*c + 2) : 8*(4*c + 3)] = c1
        out[8*(4*c + 3) : 8*(4*c + 4)] = d1
    return out


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_mul2_correct():
    print("=" * 60)
    print("Test 1 - NN_MUL2 sur les 256 bytes")
    print("=" * 60)
    ok = True
    fails = 0
    for x in range(256):
        y_bits = nn_mul2_byte(byte_to_bits(x))
        y = bits_to_byte(y_bits)
        if y != MUL2_TABLE[x]:
            ok = False
            fails += 1
    print(f"  {256-fails}/256 bytes OK")
    return ok


def test_mul3_correct():
    print()
    print("=" * 60)
    print("Test 2 - NN_MUL3 sur les 256 bytes")
    print("=" * 60)
    ok = True
    fails = 0
    for x in range(256):
        y_bits = nn_mul3_byte(byte_to_bits(x))
        y = bits_to_byte(y_bits)
        if y != MUL3_TABLE[x]:
            ok = False
            fails += 1
    print(f"  {256-fails}/256 bytes OK")
    return ok


def test_mixcolumns_reference():
    print()
    print("=" * 60)
    print("Test 3 - NN_MC vs MixColumns reference")
    print("=" * 60)
    from impl_02_nn_xor_blocks import bytes_to_bits128, bits128_to_bytes

    # Vecteur de test FIPS-197 : apres SubBytes+ShiftRows du round 1
    # (tire d'AES-128 avec le key schedule standard)
    state = bytes.fromhex("d42711aee0bf98f1b8b45de51e415230")

    # Reference : MixColumns standard
    def mix_columns_ref(s):
        out = bytearray(16)
        for c in range(4):
            a0, a1, a2, a3 = s[4*c], s[4*c+1], s[4*c+2], s[4*c+3]
            out[4*c    ] = xtimes(a0) ^ (xtimes(a1) ^ a1) ^ a2 ^ a3
            out[4*c + 1] = a0 ^ xtimes(a1) ^ (xtimes(a2) ^ a2) ^ a3
            out[4*c + 2] = a0 ^ a1 ^ xtimes(a2) ^ (xtimes(a3) ^ a3)
            out[4*c + 3] = (xtimes(a0) ^ a0) ^ a1 ^ a2 ^ xtimes(a3)
        return bytes(out)

    # Il faut d'abord appliquer ShiftRows sur le state
    state_arr = np.frombuffer(state, dtype=np.uint8)
    state_sr = shift_rows_state_bytes(state_arr)
    expected_after_mc = mix_columns_ref(bytes(state_sr))

    # DNN : bits -> shift rows -> mix columns
    state_bits = bytes_to_bits128(state)
    bits_sr = nn_sr_bits(state_bits)
    out_bits = nn_mc_state(bits_sr)
    out = bits128_to_bytes(out_bits)

    ok = out == expected_after_mc
    print(f"  Input           : {state.hex()}")
    print(f"  Apres SR (bytes): {bytes(state_sr).hex()}")
    print(f"  NN_MC output    : {out.hex()}")
    print(f"  Expected        : {expected_after_mc.hex()}")
    print(f"  OK              : {ok}")
    return ok


if __name__ == "__main__":
    r = []
    r.append(test_mul2_correct())
    r.append(test_mul3_correct())
    r.append(test_mixcolumns_reference())
    print()
    print("=" * 60)
    print(f"BILAN : {sum(r)}/{len(r)} tests OK")
    print("=" * 60)
