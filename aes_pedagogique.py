"""
AES-128 pedagogique. Pas optimise, mais lisible.
Pour comprendre, pas pour la production.

Test : execute ce fichier. Devrait afficher
  OK : True
si votre implementation correspond au vecteur de test du standard FIPS-197.
"""

# La S-box d'AES, table de 256 valeurs.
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

# Round constants pour le key schedule (10 valeurs)
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36]


def xtimes(b):
    """Multiplication par 2 dans GF(2^8)."""
    if b & 0x80:
        return ((b << 1) & 0xff) ^ 0x1b
    return (b << 1) & 0xff


def bytes_to_state(b):
    """Convertit 16 octets en matrice 4x4, remplie par colonnes."""
    return [[b[r + 4*c] for c in range(4)] for r in range(4)]


def state_to_bytes(s):
    """Inverse de bytes_to_state."""
    return bytes(s[r][c] for c in range(4) for r in range(4))


def sub_bytes(s):
    return [[SBOX[s[r][c]] for c in range(4)] for r in range(4)]


def shift_rows(s):
    return [[s[r][(c + r) % 4] for c in range(4)] for r in range(4)]


def mix_columns(s):
    new_s = [[0]*4 for _ in range(4)]
    for c in range(4):
        col = [s[r][c] for r in range(4)]
        new_s[0][c] = xtimes(col[0]) ^ (xtimes(col[1]) ^ col[1]) ^ col[2] ^ col[3]
        new_s[1][c] = col[0] ^ xtimes(col[1]) ^ (xtimes(col[2]) ^ col[2]) ^ col[3]
        new_s[2][c] = col[0] ^ col[1] ^ xtimes(col[2]) ^ (xtimes(col[3]) ^ col[3])
        new_s[3][c] = (xtimes(col[0]) ^ col[0]) ^ col[1] ^ col[2] ^ xtimes(col[3])
    return new_s


def add_round_key(s, k):
    return [[s[r][c] ^ k[r][c] for c in range(4)] for r in range(4)]


def key_schedule(key_16bytes):
    """Genere les 11 round keys K[0..10]."""
    W = [list(key_16bytes[4*i:4*i+4]) for i in range(4)]  # W0..W3
    for i in range(4, 44):
        temp = W[i-1][:]
        if i % 4 == 0:
            # RotByte
            temp = [temp[1], temp[2], temp[3], temp[0]]
            # SubByte
            temp = [SBOX[b] for b in temp]
            # XOR avec Rcon
            temp[0] ^= RCON[i//4 - 1]
        W.append([W[i-4][j] ^ temp[j] for j in range(4)])
    # Regrouper en 11 matrices 4x4 (K[i] est en colonnes)
    Ks = []
    for r in range(11):
        K = [[W[4*r + c][rrow] for c in range(4)] for rrow in range(4)]
        Ks.append(K)
    return Ks


def print_state(s, label=""):
    """Affiche un state en hex."""
    if label:
        print(f"  {label}:")
    for row in s:
        print("    " + " ".join(f"{b:02x}" for b in row))


def aes128_encrypt(plaintext_16, key_16, verbose=False):
    state = bytes_to_state(plaintext_16)
    Ks = key_schedule(key_16)

    if verbose:
        print_state(state, "Initial state")
        print_state(Ks[0], "K0")

    state = add_round_key(state, Ks[0])

    if verbose:
        print_state(state, "After pre-round ARK")

    for r in range(1, 10):
        state = sub_bytes(state)
        state = shift_rows(state)
        state = mix_columns(state)
        state = add_round_key(state, Ks[r])
        if verbose:
            print_state(state, f"After round {r}")

    # Round final (sans MixColumns)
    state = sub_bytes(state)
    state = shift_rows(state)
    state = add_round_key(state, Ks[10])

    if verbose:
        print_state(state, "After round 10 (final)")

    return state_to_bytes(state)


# ============= TEST =============
if __name__ == "__main__":
    print("=" * 60)
    print("AES-128 pedagogique -- test de validation FIPS-197")
    print("=" * 60)

    # Vecteur de test du standard FIPS-197 (Appendix B)
    plaintext = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
    key       = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    expected  = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

    ciphertext = aes128_encrypt(plaintext, key)

    print(f"\nPlaintext  : {plaintext.hex()}")
    print(f"Key        : {key.hex()}")
    print(f"Ciphertext : {ciphertext.hex()}")
    print(f"Expected   : {expected.hex()}")
    print(f"OK         : {ciphertext == expected}")

    print("\n" + "=" * 60)
    print("Trace verbose d'un chiffrement (Two One Nine Two)")
    print("=" * 60)

    plaintext2 = b"Two One Nine Two"
    key2 = b"Thats my Kung Fu"
    ciphertext2 = aes128_encrypt(plaintext2, key2, verbose=False)
    print(f"\nPlaintext  : {plaintext2.hex()} (= {plaintext2!r})")
    print(f"Key        : {key2.hex()} (= {key2!r})")
    print(f"Ciphertext : {ciphertext2.hex()}")
