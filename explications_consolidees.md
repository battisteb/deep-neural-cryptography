# 📚 Explications consolidées — points à clarifier

> Document pédagogique qui réunit toutes les explications détaillées posées en Q&R pendant la préparation. À utiliser comme référence supplémentaire en complément de la cheatsheet.

---

## Partie I — Concepts fondamentaux

### A. Poids, input, biais dans un neurone

Un neurone ReLU prend un vecteur d'entrée $x = (x_1, ..., x_n)$ et calcule :
$$
y = \mathrm{ReLU}\Big(\underbrace{w_1 x_1 + w_2 x_2 + ... + w_n x_n}_{\text{combinaison linéaire}} + \underbrace{b}_{\text{biais}}\Big)
$$

| Terme | Rôle | Exemple |
|---|---|---|
| **input** ($x_i$) | la donnée qui arrive (ce que tu veux traiter) | les bits du plaintext |
| **poids** ($w_i$) | coefficients **fixes**, choisis par le concepteur | $w_1 = +1, w_2 = -1$ pour NN_XOR |
| **biais** ($b$) | constante **fixe** ajoutée avant ReLU, déplace le seuil | $b = -n+1$ dans la corner function |
| **ReLU** | non-linéarité : $\max(0, \cdot)$ | renvoie 0 si la somme est négative |

**Mnémo** : Inputs varient. Poids et biais sont fixes.

Dans NN_AES, les poids et biais sont **conçus à la main** par les auteurs pour encoder AES (pas appris). Dans un DNN classique (ImageNet), ils seraient appris par descente de gradient.

**Exemple NN_XOR** :
$$
\mathrm{NN\_XOR}(x_1, x_2) = \mathrm{ReLU}(1 \cdot x_1 + (-1) \cdot x_2 + 0) + \mathrm{ReLU}(-1 \cdot x_1 + 1 \cdot x_2 + 0) = |x_1 - x_2|
$$
Deux neurones, chacun avec ses poids $\pm 1$ et biais nul.

---

### B. D'où vient la formule de la corner function ?

**Problème** : on veut une fonction $g_b : \mathbb{R}^n \to \mathbb{R}$ qui :
- vaut **1** au coin $b$
- vaut **0** à tous les autres coins binaires
- s'implémente avec **un seul neurone ReLU**

**Construction (en 3 étapes)** :

**Étape 1** — Une combinaison linéaire qui prend sa valeur maximale en $b$ parmi les coins.
Idée : récompenser les coordonnées qui collent à $b$.
- Si $b_i = 1$ : on ajoute $x_i$ (récompense quand $x_i$ est proche de 1).
- Si $b_i = 0$ : on ajoute $1 - x_i$ (récompense quand $x_i$ est proche de 0).
$$
L_b(x) = \sum_{i:\,b_i=1} x_i + \sum_{i:\,b_i=0}(1 - x_i)
$$

**Étape 2** — Vérifier les valeurs aux coins :
- Au coin $b$ : tous les termes valent 1 → $L_b(b) = n$.
- À un coin $c$ qui diffère de $b$ sur $d$ positions : $L_b(c) = n - d$.

| Coin | $L_b$ |
|---|---|
| $b$ | $n$ |
| voisin (1 bit) | $n-1$ |
| coin opposé | $0$ |

**Étape 3** — Isoler $n$ et envoyer le reste à 0.
Soustraire $n-1$ et appliquer ReLU :
$$
\boxed{\mathrm{corner}_b(x) = \mathrm{ReLU}\Big(\sum_{i:\,b_i=1} x_i + \sum_{i:\,b_i=0}(1-x_i) - n + 1\Big)}
$$

Vérification :
- Au coin $b$ : $\mathrm{ReLU}(n - n + 1) = 1$ ✓
- À un voisin : $\mathrm{ReLU}((n-1) - n + 1) = \mathrm{ReLU}(0) = 0$ ✓
- À tout autre coin : ReLU(négatif) = 0 ✓

C'est la formule **minimale** qui satisfait les contraintes. Pas magique : dictée par la géométrie.

---

### C. $b$ vs $x$ dans corner functions

**Confusion classique** : on a $\mathrm{corner}_b(x)$ avec deux vecteurs binaires/réels.

**Clarification** :
- **$b \in \{0,1\}^n$ = paramètre FIXE** = le coin de l'hypercube qu'on active.
- **$x \in \mathbb{R}^n$ = INPUT** = ce qu'on évalue.

**Mnémo** : *« $b$ dit quel coin, $x$ dit où on est »*.

**Propriété clé** : sur les coins binaires, $\mathrm{corner}_b(x) = 1$ ssi $x = b$, sinon 0.

---

## Partie II — AES en détail

### D. Est-ce que la S-box d'AES est toujours la même ?

**Oui.** Elle est **standardisée par FIPS-197** (la norme officielle du NIST). C'est une table fixe 256→256, identique dans toutes les implémentations conformes d'AES.

**Construction théorique** :
1. Inversion dans $\mathrm{GF}(2^8)$ (avec convention $0 \to 0$).
2. Transformation affine fixe sur les bits.

**Propriété universelle clé** : $\mathrm{Sbox}(0x52) = 0x00$ — c'est **le seul** input qui renvoie tout-zéro. Pas spécifique à une implémentation.

---

### E. Pourquoi 128 corner functions par bit de sortie de la S-box ?

**Construction (Algorithme 1)** : pour implémenter une fct booléenne $f : \{0,1\}^n \to \{0,1\}$ comme DNN :
$$
f_{\mathrm{NN}}(x) = \sum_{b \in \mathrm{Supp}(f)} \mathrm{corner}_b(x)
$$
où $\mathrm{Supp}(f) = \{b \in \{0,1\}^n : f(b) = 1\}$.

→ **Une corner function par valeur d'entrée $b$ telle que $f(b) = 1$.**

**Application à la S-box AES** :
- La S-box est $\{0,1\}^8 \to \{0,1\}^8$ → 256 inputs possibles, 8 bits de sortie.
- On la décompose en **8 fonctions booléennes** : $f_j(x)$ = le $j$-ème bit de $\mathrm{Sbox}(x)$.

**Pourquoi 128 par bit ?** — La S-box AES est **équilibrée** :
1. C'est une bijection $\{0,1\}^8 \to \{0,1\}^8$.
2. Composée d'une inversion $\mathrm{GF}(2^8)$ + transformation affine.
3. Conçue pour que chaque bit de sortie soit une fonction booléenne **équilibrée** (propriété cryptographique fondamentale).

Conséquence : chaque bit de sortie vaut 1 pour **exactement 128 inputs** sur les 256.

Donc $|\mathrm{Supp}(f_j)| = 128$ pour chaque $j$ → **128 corner functions par bit**.

**Total** : $8 \text{ bits} \times 128 = 1024$ corner functions par S-box.

**Calcul du total pour NN_AES** :
- 16 S-box par round × 1024 = 16 384 corners par round
- 10 rounds × 16 384 ≈ 164 000 neurones pour les S-box seules
- Plus XOR, MixColumns, etc.
- Chiffre final dans le papier : **128 670 neurones** (après factorisation)

---

### F. MixColumns — pourquoi mul2 et mul3 ?

**Ce que fait MixColumns** : multiplier chaque colonne (4 octets) de l'état par une matrice fixe dans $\mathrm{GF}(2^8)$ :
$$
\begin{pmatrix} s_0' \\ s_1' \\ s_2' \\ s_3' \end{pmatrix}
=
\begin{pmatrix}
2 & 3 & 1 & 1 \\
1 & 2 & 3 & 1 \\
1 & 1 & 2 & 3 \\
3 & 1 & 1 & 2
\end{pmatrix}
\begin{pmatrix} s_0 \\ s_1 \\ s_2 \\ s_3 \end{pmatrix}
$$

**Les coefficients 2 et 3 ne sont pas des entiers ordinaires** :
- `2` = polynôme $x$ (binaire `00000010`)
- `3` = polynôme $x + 1$ (binaire `00000011`)
- `1` = identité

**Pourquoi 2 et 3 ?** — Trois raisons :

1. **Diffusion maximale (MDS = Maximum Distance Separable)** : un seul bit modifié en entrée affecte **les 4 octets** de sortie. C'est ce qui rend AES résistant aux attaques différentielles.

2. **Implémentation rapide** :
   - `mul2(a)` = shift à gauche + XOR conditionnel avec `0x1B`.
   - `mul3(a)` = `mul2(a) ⊕ a`.
   - Très bon marché en hardware.

3. **Inversibilité** : la matrice est inversible dans $\mathrm{GF}(2^8)$, ce qui permet le déchiffrement (avec mul9, mul11, mul13, mul14).

**Comment `mul2` marche concrètement** :
- Polynôme irréductible : $x^8 + x^4 + x^3 + x + 1$ (= `0x11B`).
- Si bit haut de $a$ = 0 : `mul2(a)` = `a << 1`.
- Si bit haut de $a$ = 1 : `mul2(a)` = `(a << 1) ⊕ 0x1B`.

**Pourquoi `0x1B`** ? Parce que $x^8 \equiv x^4 + x^3 + x + 1 = 0x1B$ modulo le polynôme irréductible. Quand le décalage à gauche fait déborder le 8e bit, on doit le « replier » via cette équivalence.

**En DNN** : MixColumns est linéaire dans $\mathrm{GF}(2^8)$ mais **pas dans $\mathbb{R}$**. Dans le papier, on déplie la multiplication GF bit-par-bit → chaque bit de sortie devient une combinaison XOR de bits d'entrée → XOR se réimplémente avec ReLU. Cela contribue à l'explosion à 128 000 neurones.

---

## Partie III — L'attaque 0x52 (sanitized inputs)

### G. Réexplication détaillée de l'attaque S-box

**Contexte** :
- ClippedReLU force tous les inputs dans $[0, 1]$.
- L'attaque par symétrie ne fonctionne plus.
- On veut quand même récupérer la clé.

**Le fait clé** : $\mathrm{Sbox}(0x52) = 0x00$ — propriété universelle d'AES.

**Mécanisme du round 1** sur 1 octet :
$$
\text{octet sortie} = \mathrm{Sbox}(p_i \oplus k_i)
$$
- $p_i$ = octet de plaintext (choisi par l'attaquant).
- $k_i$ = octet de clé (inconnu).

**Idée centrale** : si on pouvait choisir $p_i$ tel que $p_i \oplus k_i = 0x52$, alors la S-box sortirait `0x00`. Cette sortie tout-zéro produit **une signature spectrale très détectable** dans le réseau : toutes les corner functions de cette S-box s'éteignent **en même temps**.

**Mais $k_i$ est inconnu** → on essaye **toutes** les valeurs $v \in \{0, ..., 255\}$ pour $p_i$ et on observe la sortie.

**Pour exactement une** des 256 valeurs $v$, on aura $v \oplus k_i = 0x52$, donc :
- La S-box du round 1 sort `0x00`.
- Le réseau produit une signature détectable.

**Une fois $v$ identifié** :
$$
v \oplus k_i = 0x52 \implies k_i = v \oplus 0x52
$$
→ On a retrouvé l'octet $k_i$ de la clé.

**Pourquoi 8192 plaintexts ?**
- 16 octets de clé à retrouver.
- Pour chaque octet : ~512 plaintexts pour distinguer le signal de la S-box-zéro du bruit de la sanitisation.
- $16 \times 512 = 8192$.

Ou en regroupant : 64 plaintexts par **bit** de clé × 128 bits = 8192.

**Complexité** : **linéaire** en taille de bloc, pas exponentielle ($2^{128}$ pour brute force).

---

## Partie IV — La défense en détail

### H. Les 3 zones d'input

**Pourquoi 3 zones ?** — Défi de la défense :

| Input | Comportement souhaité |
|---|---|
| binaire (coin) | exact AES |
| presque binaire (safe) | quasi-AES |
| au milieu (unsafe) | bloque toute fuite |

Mais un réseau ReLU est **toujours continu** — pas de discontinuité possible. Il faut une transition douce.

**D'où 3 zones par coordonnée $p_i$** :

| Si $p_i$ ∈ ... | Zone | STEP$(p_i)$ | RECT$(p_i)$ |
|---|---|---|---|
| $[0, 1/3]$ | safe-bas | 0 | 0 |
| $(1/3, 2/3)$ | **unsafe** | interpolation 0→1 | 1 |
| $[2/3, 1]$ | safe-haut | 1 | 0 |

**Visualisation de RECT** :
```
RECT(p):
  1 |          ____________
    |         /            \
    |        /              \
  0 |_______/                \________
    +-------+----------------+--------+ p
    0      1/3              2/3      1
```

**Visualisation de STEP** :
```
STEP(p):
  1 |                       _________
    |                      /
    |                     /
  0 |____________________/
    +----------+---------+-+---------+ p
    0        1/3        2/3        1
```

**Rôles** :
- **STEP** : « projette $p$ sur le coin binaire le plus proche ». Hors de $(1/3, 2/3)$ : 0 ou 1. Dedans : interpolation linéaire (continue).
- **RECT** : « détecte si $p$ est dans la zone unsafe ». 0 si déjà binaire. 1 si au milieu.

**MASK** :
$$
\mathrm{MASK}(p) = \sum_{i=1}^n \mathrm{RECT}(p_i) \geq 1 \iff \text{au moins une coord est unsafe}
$$

**Défense** :
$$
D_S(p) = \mathrm{ReLU}(D(\mathrm{STEP}(p)) - c \cdot \mathrm{MASK}(p))
$$
- Toutes coords safe : MASK = 0 → $D_S(p) = D(\mathrm{STEP}(p))$ = AES exact.
- Au moins une unsafe : MASK ≥ 1 → ReLU push à 0.
- Transition : interpolation continue ne dépendant **que de $p$**, jamais de $k$.

---

### I. Pourquoi MASK est-il key-independent ?

**Pourquoi c'est crucial** :
- Si MASK dépendait de $k$, alors la décision de zéroter révélerait des bits de $k$.
- Un attaquant pourrait observer « MASK déclenche pour ce $p$ mais pas pour cet autre » et en déduire de l'info sur $k$.

**Pourquoi MASK est key-independent dans le papier** :
$$
\mathrm{MASK}(p) = \sum_i \mathrm{RECT}(p_i)
$$
Chaque RECT regarde uniquement la **position géométrique** de $p_i$. Aucun XOR avec la clé, aucune S-box.

**Mantra** : *« MASK est un détecteur d'unsafe. Il regarde où est $p$, pas ce que vaut la clé. »*

Conséquence : la décision « safe / unsafe » est **publique**. L'attaquant qui choisit $p$ sait déjà à l'avance si MASK va déclencher. Aucune fuite.

---

### J. Pourquoi MASK utilise $p$ et pas $p' = \mathrm{STEP}(p)$ ?

**Rôle de STEP** : binarise $p$. Si $p_i = 0.4$, alors $\mathrm{STEP}(p_i) \approx 0.2$ (interpolation). Si $p_i = 0.8$, $\mathrm{STEP}(p_i) = 1$. **STEP perd l'info de position d'origine.**

**Rôle de MASK** : dire si $p$ vient d'une zone unsafe → besoin de **la valeur d'origine**, pas de la projection.

**Exemple concret** :
- $p^{(1)} = 0$ (binaire, safe).
- $p^{(2)} = 0.5$ (au centre, unsafe).
- Pour $p^{(2)}$, STEP interpolerait vers ~0.5 (transition).
- Si on appliquait MASK à $p'$, on **ne saurait plus** distinguer 0.5 (issu d'un input intermédiaire) de 0.5 (issu d'un input safe).

→ MASK doit lire l'input **original $p$**.

**Schéma** :
```
        ┌──> STEP(p) ──> D(STEP(p)) ──┐
   p ───┤                              ├──> ReLU(... - c·MASK) ──> D_S(p)
        └──> MASK(p) ──────────────────┘
```
Deux branches partent du même $p$, indépendamment.

---

### K. À quoi sert la constante $c$ ?

**Dans la défense** :
$$
D_S(p) = \mathrm{ReLU}(D(\mathrm{STEP}(p)) - c \cdot \mathrm{MASK}(p))
$$

- $D(\mathrm{STEP}(p)) \in [0, 1]$ par bit (sortie « brute » d'AES).
- $\mathrm{MASK}(p) \in [0, n]$ (0 si tout safe, ≥1 dès qu'une coord est unsafe).

**Choix de $c$** : on veut que dès que MASK ≥ 1, la soustraction $D - c \cdot \mathrm{MASK}$ soit ≤ 0 → ReLU clampe à 0.
- Si $c \geq 1$ et MASK ≥ 1 : suffisant.
- En pratique le papier prend $c$ assez grand pour dominer $D$ même quand MASK est juste un peu actif.

**Analogie** : $c$ = la dose. MASK = la quantité de poison détectée. Si MASK ≥ 1, la dose $c$ tue l'output.

---

### L. Overhead de la défense ?

**Quasi nul** :
- STEP : 2 ReLU/bit.
- RECT : 4 ReLU/bit.
- Total : 6 ReLU/bit × 128 bits = 768 ReLU.
- NN_AES : 128 000 neurones. → Ajout < 1 %.

**Benchmarks** :
- T-Tables AES sécurisé : **365 Mbps** (essentiellement identique à sans défense).
- Devant Llama 3.1 8B : la défense pèse **< 0.04 %** → effectivement gratuit.

---

### M. L'attaquant peut-il rester dans la safe region ?

**Non.** C'est exactement la garantie du théorème.

Dans la safe region :
- STEP renvoie un coin binaire.
- $D(\mathrm{STEP}(p)) = $ AES standard sur ce coin.
- L'attaquant ne reçoit que des réponses identiques à celles qu'il obtiendrait avec une attaque binaire classique.

→ L'analog leak ne lui rapporte rien de plus que le binaire.

---

## Partie V — Perfect Simulation et Théorème 1

### N. Pourquoi « perfect » et pas « computational » ?

| Type | Garantie | Hypothèse |
|---|---|---|
| **Computational** | distance négligeable ($< 2^{-\lambda}$) | un problème dur (LWE, RSA, etc.) |
| **Perfect** | distance **exactement 0** | aucune |

Ici, **perfect** : le simulateur reproduit la sortie **point par point**, déterministiquement. Pas de PRF, pas de LWE, aucune hypothèse de difficulté.

C'est aussi rare et précieux que la sécurité du **One-Time Pad**.

---

### O. Énoncé formel du Theorem 1

$$
\forall A \text{ PPT},\ \exists A' \text{ PPT} : \Delta(A^{D_S},\ A'^B) = 0
$$

Lecture :
- **$\forall A$ PPT** : pour tout adversaire en temps polynomial.
- **$\exists A'$ PPT** : il existe un autre adversaire en temps polynomial.
- **$A^{D_S}$** : $A$ qui peut interroger $D_S$ (le réseau sécurisé).
- **$A'^B$** : $A'$ qui peut interroger $B$ (AES binaire standard).
- **$\Delta = 0$** : leurs distributions de sortie sont strictement identiques.

**Sens** : pour chaque attaque imaginable contre $D_S$, il existe une attaque équivalente contre $B$. Donc $D_S$ est aussi sûr que $B$.

---

### P. Qu'est-ce qu'un adversaire PPT ?

**PPT = Probabilistic Polynomial-Time.**

Un adversaire PPT est un algorithme qui :
1. **Tourne en temps polynomial** en fonction du paramètre de sécurité $\lambda$ (= 128 pour AES-128).
2. Peut faire des **choix aléatoires** (probabilistic, i.e. tire des bits aléatoires).

C'est le **modèle standard** d'attaquant en cryptographie : « tout adversaire raisonnable et réaliste, qui ne peut pas attendre la fin de l'univers ».

- Polynomial en $\lambda = 128$ : $\lambda^2 = 16384$ opérations OK, $2^\lambda = 2^{128}$ trop long.
- Probabilistic : peut utiliser de l'aléa (Monte-Carlo, hash, etc.).

Dans le théorème, « $\forall A$ PPT » = « pour tout attaquant réaliste ».

---

### Q. Sketch de la preuve du Theorem 1

Découper $\mathbb{R}^n$ en $2^n$ orthants par les hyperplans $x_i = 1/2$.
Chaque orthant contient **1 coin binaire**.

Pour tout point $p$ d'un orthant :

**Cas 1 — $p$ safe** :
- STEP renvoie le coin $b$ de l'orthant.
- MASK = 0.
- $D_S(p) = D(b) = B(b)$.
- Le simulateur calcule $b$ localement et requête $B(b)$ → même réponse.

**Cas 2 — $p$ unsafe** :
- MASK ≥ 1.
- $D_S(p) = 0$.
- Le simulateur retourne 0 directement, sans requête → même réponse.

Dans les deux cas : sortie identique. **Distance = 0 partout sur $\mathbb{R}^n$.**

---

### R. Pourquoi distance **exactement** 0 ?

Parce que le simulateur produit la même valeur que $D_S$ **point par point**, pas seulement en distribution.

- Les distributions ne sont pas « proches » — elles sont **identiques fonctionnellement**.
- Quoi que fasse l'adversaire avec les sorties, il observerait la même chose dans les deux mondes.
- C'est de la simulation **parfaite**, pas approchée.

---

### S. Est-ce une preuve absolue d'AES ?

**Non.** C'est une **réduction**.

Le théorème dit : « $D_S$ est exactement aussi sûr que $B$ ». **Conditionnel** à la sécurité de $B$.

- Si AES binaire est cassé un jour → $D_S$ aussi.
- Le théorème dit : la défense **n'ajoute aucune nouvelle vulnérabilité** par rapport au binaire.

---

### T. Le théorème dépend-il de l'implémentation exacte ?

**Non.** Le théorème exige seulement que **$D(b) = B(b)$ pour tout $b \in \{0,1\}^n$** (coïncidence sur les coins binaires).

Tu peux choisir n'importe quel $D$ qui implémente AES sur le binaire. Tant que ça vaut AES sur les coins, le théorème tient.

---

## Partie VI — Orthants

### U. Qu'est-ce qu'un orthant ?

**Définition** : généralisation de « quadrant » à $n$ dimensions.

Autour d'un centre $c$ (ici $c = (1/2, ..., 1/2)$), un orthant est défini par les **signes** de $(x_i - c_i)$ pour chaque $i$.
- En 2D : 4 quadrants.
- En 3D : 8 octants.
- En $n$D : $2^n$ orthants.

**Visualisation 2D** : autour de $(1/2, 1/2)$ dans le carré unité :
```
   (0,1)             (1,1)
     +-------+-------+
     |   01  |   11  |
     |       |       |
     +-------+-------+   ← x_2 = 1/2
     |   00  |   10  |
     |       |       |
     +-------+-------+
   (0,0)             (1,0)
            ↑
         x_1 = 1/2
```

**Propriété clé** : chaque orthant contient **exactement un coin binaire**.

---

### V. Pourquoi les orthants servent dans la preuve ?

Parce que $\mathrm{STEP}(p)$ « projette » naturellement $p$ vers le **coin binaire de son orthant**.

La preuve traite chaque orthant séparément :
- 1 orthant ↔ 1 coin binaire $b$
- Pour tout $p$ safe dans l'orthant : $\mathrm{STEP}(p) = b$, donc $D(b) = B(b)$.
- Pour tout $p$ unsafe : output 0.

Sur les $2^n$ orthants → distance 0 partout → distance 0 globalement.

**Mantra** : *« $2^n$ orthants. $2^n$ coins binaires. Une bijection. Voilà la géométrie de la preuve. »*

---

## Partie VII — Questions rapides (Q22-Q30)

| # | Question | Réponse en 1 ligne |
|---|---|---|
| Q22 | Pourquoi AES ? | Cipher le plus structuré et étudié → test case parfait. |
| Q23 | Ça généralise ? | Oui, à tout $B : \{0,1\}^n \to \{0,1\}^m$ binaire. |
| Q24 | White-box ou black-box ? | Black-box (juste oracle, pas d'accès aux poids). |
| Q25 | Related-key ? | Hors scope — clé unique fixée. |
| Q26 | Autres attaques possibles ? | Probablement oui, mais la défense les couvre toutes via simulation. |
| Q27 | Génération des clés ? | Uniformes aléatoires dans $\{0,1\}^{128}$. |
| Q28 | Hardware ? | GPU PyTorch standard. |
| Q29 | Plus surprenant ? | Simulation parfaite (distance EXACTE 0). |
| Q30 | Suite ? | White-box, autres primitives, hardware, non-uniform networks. |

---

## Partie VIII — Récapitulatif de tous les chiffres clés

| Chiffre | Signification |
|---|---|
| **128 670** | Neurones dans NN_AES |
| **69** | Couches dans NN_AES |
| **10** | Rounds AES-128 |
| **128** | Bits du bloc AES-128 |
| **256** | Taille de la S-box (8→8 bits) |
| **128 / 256** | Inputs activant chaque bit de sortie de la S-box (équilibrage) |
| **1024** | Corner functions par S-box ($8 \times 128$) |
| **2** | ReLU par bit pour STEP |
| **4** | ReLU par bit pour RECT |
| **512 = 4 × 128** | Plaintexts pour l'attaque par symétrie (Algo 5) |
| **8192 = 16 × 512** | Plaintexts pour l'attaque S-box (Algo 6) |
| **1000 / 1000** | Clés récupérées avec $\varepsilon = 0.01$ |
| **687 / 1000** | Clés récupérées au 1er essai avec $\varepsilon = 0.1$ |
| **386 / 128 000** | Bits qui échouent avec $\varepsilon = 0.1$ (= 0.3 %) |
| **0x52** | Unique input avec S-box(0x52) = 0x00 |
| **0x1B** | Constante de mod réduction dans GF(2^8) pour mul2 |
| **365 Mbps** | Throughput chiffrement T-Tables sécurisé |
| **0.04 %** | Overhead de la défense devant Llama 3.1 8B |
| **0** | Distance statistique (Théorème 1) — **exactement** |
| **$2^n$** | Nombre d'orthants de $\mathbb{R}^n$ |

---

*Document de référence — à relire en complément de la cheatsheet le jour J.*
