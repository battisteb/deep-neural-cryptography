"""
Implementation 05 - AES-128 comme DNN complet (Algorithme 2 du papier)
======================================================================

Structure de NN_AES_k(p) :
    1. state <- NN_ARK(p, K_0)         # pre-round : XOR avec la cle initiale
    2. Pour i = 1..9 :
        state <- NN_SB(state)
        state <- NN_SR(state)           # gratuit
        state <- NN_MC(state)
        state <- NN_ARK(state, K_i)
    3. state <- NN_SB(state)
    4. state <- NN_SR(state)
    5. state <- NN_ARK(state, K_10)
    6. return state

Verification : sur les vecteurs FIPS-197, la sortie du DNN doit correspondre
EXACTEMENT au chiffre AES standard.
"""

import numpy as np
from impl_02_nn_xor_blocks import (
    bytes_to_bits128, bits128_to_bytes, nn_ark,
)
from impl_03_nn_sbox import nn_sb_state, SBOX
from impl_04_nn_mixcolumns import nn_sr_bits, nn_mc_state


# ---------------------------------------------------------------------------
# Key schedule AES-128 (identique a impl_aes_pedagogique.py)
# ---------------------------------------------------------------------------
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]


def key_schedule(key_16bytes):
    """
    Retourne 11 round keys, chacune sous forme d'un array de 16 bytes.
    """
    W = [list(key_16bytes[4*i:4*i+4]) for i in range(4)]
    for i in range(4, 44):
        temp = W[i-1][:]
        if i % 4 == 0:
            temp = [temp[1], temp[2], temp[3], temp[0]]
            temp = [SBOX[b] for b in temp]
            temp[0] ^= RCON[i//4 - 1]
        W.append([W[i-4][j] ^ temp[j] for j in range(4)])
    # Regroupement en 11 blocs de 16 bytes (mise en forme "par colonnes")
    round_keys = []
    for r in range(11):
        k = bytes(W[4*r + c][b] for c in range(4) for b in range(4))
        round_keys.append(k)
    return round_keys


# ---------------------------------------------------------------------------
# AES-as-DNN complet
# ---------------------------------------------------------------------------
def nn_aes_encrypt(plaintext_16, key_16, verbose=False):
    """
    Chiffrement AES-128 realise entierement par des primitives DNN.

    plaintext_16 : bytes de 16 octets
    key_16       : bytes de 16 octets

    Retourne : bytes de 16 octets (ciphertext)
    """
    round_keys = key_schedule(key_16)
    round_keys_bits = [bytes_to_bits128(k) for k in round_keys]

    x = bytes_to_bits128(plaintext_16)

    if verbose:
        print(f"  input p          : {plaintext_16.hex()}")
        print(f"  round key K_0    : {round_keys[0].hex()}")

    # Pre-round
    x = nn_ark(x, round_keys_bits[0])
    if verbose:
        print(f"  apres ARK(p,K_0) : {bits128_to_bytes(x).hex()}")

    # 9 rounds pleins
    for r in range(1, 10):
        x = nn_sb_state(x)
        x = nn_sr_bits(x)
        x = nn_mc_state(x)
        x = nn_ark(x, round_keys_bits[r])
        if verbose:
            print(f"  apres round {r:2d}   : {bits128_to_bytes(x).hex()}")

    # Round final (sans MixColumns)
    x = nn_sb_state(x)
    x = nn_sr_bits(x)
    x = nn_ark(x, round_keys_bits[10])

    return bits128_to_bytes(x)


# ---------------------------------------------------------------------------
# Reference : AES-128 standard, tire de aes_pedagogique.py
# ---------------------------------------------------------------------------
def _xtimes(b):
    return ((b << 1) & 0xff) ^ (0x1b if (b & 0x80) else 0)


def aes128_std(plaintext_16, key_16):
    """Version standard, pour comparaison."""
    def b2s(b):
        return [[b[r + 4*c] for c in range(4)] for r in range(4)]
    def s2b(s):
        return bytes(s[r][c] for c in range(4) for r in range(4))
    def sub(s): return [[SBOX[s[r][c]] for c in range(4)] for r in range(4)]
    def shift(s): return [[s[r][(c + r) % 4] for c in range(4)] for r in range(4)]
    def mix(s):
        out = [[0]*4 for _ in range(4)]
        for c in range(4):
            col = [s[r][c] for r in range(4)]
            out[0][c] = _xtimes(col[0]) ^ (_xtimes(col[1]) ^ col[1]) ^ col[2] ^ col[3]
            out[1][c] = col[0] ^ _xtimes(col[1]) ^ (_xtimes(col[2]) ^ col[2]) ^ col[3]
            out[2][c] = col[0] ^ col[1] ^ _xtimes(col[2]) ^ (_xtimes(col[3]) ^ col[3])
            out[3][c] = (_xtimes(col[0]) ^ col[0]) ^ col[1] ^ col[2] ^ _xtimes(col[3])
        return out
    def ark(s, k): return [[s[r][c] ^ k[r][c] for c in range(4)] for r in range(4)]

    Ks = [b2s(k) for k in key_schedule(key_16)]
    st = b2s(plaintext_16)
    st = ark(st, Ks[0])
    for r in range(1, 10):
        st = sub(st); st = shift(st); st = mix(st); st = ark(st, Ks[r])
    st = sub(st); st = shift(st); st = ark(st, Ks[10])
    return s2b(st)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_fips197_vector():
    print("=" * 60)
    print("Test 1 - AES-as-DNN sur le vecteur FIPS-197 Annexe B")
    print("=" * 60)
    plaintext = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    key       = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    expected  = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

    print("(Ceci va prendre 30-60 secondes...)")
    ct_dnn = nn_aes_encrypt(plaintext, key)
    ct_std = aes128_std(plaintext, key)

    print(f"  Plaintext           : {plaintext.hex()}")
    print(f"  Key                 : {key.hex()}")
    print(f"  Ciphertext AES std  : {ct_std.hex()}")
    print(f"  Ciphertext AES DNN  : {ct_dnn.hex()}")
    print(f"  Expected FIPS-197   : {expected.hex()}")
    print(f"  DNN == std          : {ct_dnn == ct_std}")
    print(f"  DNN == FIPS-197     : {ct_dnn == expected}")
    return ct_dnn == expected


def test_random_pair():
    print()
    print("=" * 60)
    print("Test 2 - AES-as-DNN sur une paire aleatoire")
    print("=" * 60)
    np.random.seed(1234)
    pt = bytes(np.random.randint(0, 256, size=16).tolist())
    k = bytes(np.random.randint(0, 256, size=16).tolist())

    print("(Ceci va prendre 30-60 secondes...)")
    ct_dnn = nn_aes_encrypt(pt, k)
    ct_std = aes128_std(pt, k)
    print(f"  Plaintext   : {pt.hex()}")
    print(f"  Key         : {k.hex()}")
    print(f"  CT AES std  : {ct_std.hex()}")
    print(f"  CT AES DNN  : {ct_dnn.hex()}")
    print(f"  Match       : {ct_dnn == ct_std}")
    return ct_dnn == ct_std


if __name__ == "__main__":
    r = []
    r.append(test_fips197_vector())
    r.append(test_random_pair())
    print()
    print("=" * 60)
    print(f"BILAN : {sum(r)}/{len(r)} tests OK")
    print("=" * 60)
