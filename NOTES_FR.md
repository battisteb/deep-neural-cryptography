# Implementations — Deep Neural Cryptography (Shamir et al. 2025)

Suite d'implementations progressives suivant le papier de Shamir. Chaque fichier
est **auto-executable** et contient ses propres tests.

---

## 📂 Structure

```
etude_papier_shamir/
├── impl_00_README.md           <- ce fichier
├── impl_01_corner_functions.py <- brique fondamentale (Section 4)
├── impl_02_nn_xor_blocks.py    <- NN_XOR, NN_ARK
├── impl_03_nn_sbox.py          <- NN_SB (S-box via corner functions)
├── impl_04_nn_mixcolumns.py    <- NN_MUL2, NN_MUL3, NN_MC, NN_SR
├── impl_05_aes_as_dnn.py       <- AES complet realise en DNN (Algo 2)
├── impl_06_toy_gap.py          <- Gap exponentiel binaire vs reel (Section 5)
├── impl_07_symmetry_attack.py  <- Attaque par symetrie (Algos 4-5, Section 7.1-7.2)
└── aes_pedagogique.py          <- AES standard, deja present, pour reference
```

---

## 🎯 Ce que chaque fichier demontre

### `impl_01_corner_functions.py`

La brique fondamentale du papier :
```
corner_b(x) = ReLU( sum_{i:b_i=1} x_i + sum_{i:b_i=0} (1 - x_i) - k + 1 )
```

**Demontre** :
- Sur les 2^k coins du hypercube, corner_b vaut 1 en b, 0 ailleurs.
- Au centre (0.5, ..., 0.5), la sortie est 0 pour tout b (point de depart neutre).
- L'attaque « partir du centre, pousser sur un axe » revele b_i en 1 requete.
- Sur inputs *hors* du cube, la fonction peut renvoyer des valeurs enormes.

Executer :
```bash
python impl_01_corner_functions.py
```

---

### `impl_02_nn_xor_blocks.py`

Composition ReLU du XOR : `|x1 - x2| = ReLU(x1 - x2) + ReLU(x2 - x1)`.

**Demontre** :
- NN_XOR2 sur inputs binaires = XOR standard.
- NN_XOR8, NN_XOR128 pour bytes et mots 128 bits.
- NN_ARK avec cle figee dans les poids.
- La **fuite reelle** : sur inputs reels, |x - k| est symmetrique autour de k
  et permet a l'attaquant de deviner k.

Executer :
```bash
python impl_02_nn_xor_blocks.py
```

---

### `impl_03_nn_sbox.py`

La S-box vue comme 8 fonctions booleennes independantes, chacune implementee
par ~128 corner functions (une par input actif).

**Demontre** :
- NN_SB reproduit parfaitement la S-box AES sur les 256 inputs binaires.
- Chaque bit de sortie a **exactement 128 coins actifs** (S-box equilibree).
- Le total : **1024 neurones par S-box**, confirmant le chiffre du papier.
- La fuite sur input reel : la sortie n'est plus binaire.

Executer :
```bash
python impl_03_nn_sbox.py
```

---

### `impl_04_nn_mixcolumns.py`

MixColumns necessite MUL2 et MUL3 dans F_{2^8}. Ces multiplications sont
**non-lineaires au niveau bit** (a cause de la reduction modulo m(x)),
donc on les traite comme des lookup tables via corner functions.

**Demontre** :
- NN_MUL2 sur les 256 bytes = MUL2 standard.
- NN_MUL3 sur les 256 bytes = MUL3 standard.
- NN_SR (ShiftRows) : **0 neurone** ajoute (pure permutation topologique).
- NN_MC complet sur un state 128 bits = MixColumns standard.

Executer :
```bash
python impl_04_nn_mixcolumns.py
```

---

### `impl_05_aes_as_dnn.py`

Composition complete : NN_ARK + 9 (NN_SB + NN_SR + NN_MC + NN_ARK) + NN_SB + NN_SR + NN_ARK.

**Demontre** :
- Sur le vecteur de test FIPS-197, AES-as-DNN produit le meme ciphertext qu'AES standard.
- Sur une paire aleatoire (plaintext, cle), meme chose.

**Temps d'execution** : environ 30-60 secondes par chiffrement (~ 130 000 neurones
a evaluer, sans optimisation vectorielle globale).

Executer :
```bash
python impl_05_aes_as_dnn.py
```

---

### `impl_06_toy_gap.py`

Le probleme jouet « unstructured search » (Section 5). Prouve empiriquement
le gap exponentiel entre attaquant binaire et attaquant reel.

**Demontre** :
- Sur k=8, l'attaquant binaire tire en moyenne ~115 requetes ; le reel : 8.
- La table de croissance : k=128 => 10^38 requetes vs 128.
- L'attaquant reel est meme **meilleur que Grover quantique** pour ce probleme.
- Chronometrage concret : k=20 en 20 requetes reelles (< 1 ms) vs milliers de
  requetes binaires (~ 1 seconde).

Executer :
```bash
python impl_06_toy_gap.py
```

---

### `impl_07_symmetry_attack.py`

L'attaque phare du papier (Algorithmes 4 et 5, Section 7.1-7.2).

**Principe** :
1. Choisir un plaintext de base p aleatoire.
2. Pour chaque bit i :
   - Generer 2 paires de plaintexts modifies sur la coordonnee i :
     - Paire 0 : (p, bit i = -eps) et (p, bit i = +eps)  --> teste k_i = 0
     - Paire 1 : (p, bit i = 1-eps) et (p, bit i = 1+eps) --> teste k_i = 1
   - Chiffrer les 4 plaintexts.
   - **La paire qui produit une collision** revele k_i.

**Pourquoi la collision survit aux 10 rounds** :
- Apres ARK initial, les deux etats sont IDENTIQUES (la valeur absolue est
  symetrique autour du bit de cle).
- Les 10 rounds suivants sont DETERMINISTES : meme entree -> meme sortie.
- Donc les 2 ciphertexts sont exactement egaux.

**Demontre** :
- Sur le bit 0 de la cle FIPS-197 (0x2b), l'attaque recupere correctement k_0 = 0.
- L'ecart entre les ciphertexts de la paire "bonne" est exactement 0.0.
- L'ecart entre les ciphertexts de la paire "mauvaise" est enorme (~10^37).
- Cout : 4 chiffrements par bit x 128 bits = 512 chiffrements pour toute la cle.
  C'est *lineaire* en la taille de la cle, contre 2^128 en brute force.

Executer :
```bash
python impl_07_symmetry_attack.py           # test rapide sur 1 bit
python impl_07_symmetry_attack.py --full    # test sur les 8 premiers bits (long)
```

---

## 🔗 Dependencies entre fichiers

```
   impl_01                       (corner functions)
       |
       v
   impl_02  (utilise corner)     (NN_XOR, NN_ARK)
       |
       v
   impl_03  (utilise 01, 02)     (NN_SB)
       |
       v
   impl_04  (utilise 01, 02)     (NN_MC, NN_SR)
       |
       v
   impl_05  (utilise 02, 03, 04) (AES-as-DNN complet)
       |
       v
   impl_07  (utilise 02, 03, 04, 05)  (attaque par symetrie)


   impl_06  (utilise 01 seul)     (gap exponentiel)
```

---

## 📊 Bilan des experiences

| Fichier | Ce qu'on verifie | Statut |
|---------|------------------|--------|
| impl_01 | Corner functions marchent | OK |
| impl_02 | NN_XOR = XOR sur binaires | OK |
| impl_03 | NN_SB = S-box AES sur 256 inputs | OK |
| impl_04 | NN_MUL2, NN_MUL3, NN_MC = ref | OK |
| impl_05 | AES-as-DNN = AES sur vecteur FIPS-197 | OK |
| impl_06 | Gap 2^k vs k observe empiriquement | OK |
| impl_07 | k_0 recupere via attaque symetrie | OK |

---

## 🚀 Chemin d'apprentissage recommande

Pour saisir la logique du papier :

1. **Corner functions d'abord** (impl_01). Lisez le code, executez, comprenez
   pourquoi ca vaut 1 en b et 0 ailleurs.
2. **XOR-as-DNN** (impl_02). Voyez que |x - k| donne la fuite exploitable.
3. **S-box** (impl_03). Comprenez que chaque bit de sortie = somme de ~128 corners.
4. **AES complet** (impl_05). Verifiez sur FIPS-197 que le DNN "est" AES.
5. **Le gap jouet** (impl_06). Le "aha" moment : reels >> binaires.
6. **L'attaque** (impl_07). Combinez tout : la symetrie de |x-k| permet de
   recuperer la cle en temps lineaire.

---

## ⚠️ Notes de performance

Ces implementations sont **pedagogiques**, pas optimisees :
- Chaque S-box parcourt 1024 corner functions en pur Python.
- Chaque chiffrement AES-as-DNN prend ~30-60 secondes.
- Une version vectorisee (numpy tensoriel) tournerait en < 1 seconde.

Pour la production, on pourrait :
- Precompiler les S-boxes en matrices de poids une fois pour toutes.
- Utiliser jax/torch pour la propagation forward.
- Batcher plusieurs chiffrements.

Mais pour comprendre l'attaque, la lisibilite prime.

---

## 📖 Correspondance avec le papier

| Notre code | Papier |
|------------|--------|
| `corner_function(b, x)` | Definition 3 (Section 4) |
| `nn_xor2` | Figure 3.b |
| `nn_sb_byte` | Section 6 (NN_SB) |
| `nn_mc_column` | Algorithme 3 (Section 6) |
| `nn_aes_encrypt` | Algorithme 2 |
| `attack_real` (impl_06) | Preuve du gap exponentiel (Section 5) |
| `gen_pairs_sym` | Algorithme 5 (Section 7.1) |
| `recover_key_symmetry` | Algorithme 4 (Section 7.1) |
