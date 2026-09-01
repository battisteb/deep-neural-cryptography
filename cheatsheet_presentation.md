# 🎯 Cheatsheet PRÉSENTATION — Deep Neural Cryptography

> Document de référence rapide pour le jour J. À relire 30 min avant la présentation.
>
> Couvre : (1) points difficiles que tu as bloqués pendant les 14 jours, (2) détails techniques clés, (3) Q&R types.

---

## 🔢 Chiffres clés à connaître par cœur

| Chiffre | Signification |
|---|---|
| **128 670** | Nombre de neurones dans NN_AES (papier) |
| **69** | Nombre de couches dans NN_AES |
| **10** | Nombre de rounds AES-128 |
| **4 / 10** | S-box / 10 rounds : seule opération non-linéaire |
| **256** | Taille de la S-box (table 8→8 bits) |
| **1024** | Corner functions par S-box (Algo 1 — sum of corners) |
| **128** | Bits du bloc AES-128 |
| **2** | ReLU pour STEP (par bit) |
| **4** | ReLU pour RECT (par bit) |
| **512 = 4 × 128** | Plaintexts pour l'attaque par symétrie (Algo 5) |
| **8192 = 64 × 128** | Plaintexts pour l'attaque S-box (Algo 6) |
| **1000 / 1000** | Clés récupérées dans l'expérimentation (ε=0.01) |
| **687 / 1000** | Clés récupérées au 1er essai avec ε=0.1 |
| **386 / 128 000** | Bits qui échouent avec ε=0.1 (= 0.3 %) |
| **0x52** | Le seul input tel que S-box(0x52) = 0x00 |
| **365 Mbps** | Throughput chiffrement T-Tables sécurisé |
| **0.04 %** | Overhead de la défense devant Llama 3.1 8B |
| **0** | Distance statistique (Théorème 1) — pas négligeable, **exactement** 0 |
| **$2^n$** | Nombre d'orthants de $\mathbb{R}^n$ |
| **$\varepsilon = 0.1$ ou $0.01$** | Perturbation utilisée dans l'attaque |

---

## 🧩 Les 7 points où tu as eu du mal (et la clarification définitive)

### Point 1 — **$b$ vs $x$ dans les corner functions**

**Confusion** : on a $\mathrm{corner}_b(x)$ avec deux vecteurs binaires.

**Clarification** :
- **$b \in \{0,1\}^n$ = paramètre FIXE** = le coin de l'hypercube qu'on active.
- **$x \in \mathbb{R}^n$ = INPUT** = ce qu'on évalue.

$$
\mathrm{corner}_b(x) = \mathrm{ReLU}\!\Big(\sum_{i: b_i = 1} x_i + \sum_{i: b_i = 0}(1 - x_i) - n + 1\Big)
$$

**Mnémo** : *« $b$ dit quel coin, $x$ dit où on est »*.

**Propriété clé** : sur les coins binaires, $\mathrm{corner}_b(x) = 1$ ssi $x = b$, sinon 0.

---

### Point 2 — **Pourquoi `|x₁ − x₂|` est-il l'implémentation de XOR ?**

**Confusion** : la valeur absolue ne ressemble pas du tout à XOR.

**Clarification** :
- $\mathrm{XOR}(0,0) = 0 = |0-0|$
- $\mathrm{XOR}(0,1) = 1 = |0-1|$
- $\mathrm{XOR}(1,0) = 1 = |1-0|$
- $\mathrm{XOR}(1,1) = 0 = |1-1|$

**Forme DNN** :
$$
|x_1 - x_2| = \mathrm{ReLU}(x_1 - x_2) + \mathrm{ReLU}(x_2 - x_1)
$$

**Conséquence fatale** : la fonction est **symétrique** : $f(a, b) = f(b, a)$. Échanger 2 plaintexts symétriques par rapport à 0.5 ne change rien sur la sortie XOR : **c'est l'origine de l'attaque**.

---

### Point 3 — **Pourquoi la collision survit-elle aux 10 rounds malgré les S-box ?**

**Confusion** : la S-box est censée diffuser massivement les différences. Pourquoi la collision ne se brise pas ?

**Clarification** — il y a 2 niveaux :

1. **Sur les coins binaires** : NN_AES coïncide exactement avec AES. Si l'attaquant pose deux requêtes $p$ et $p'$ avec **les mêmes bits**, le réseau retourne strictement la même sortie. Pas de "diffusion qui casse" : la fonction est déterministe et identique à AES sur le binaire.

2. **Sur l'extension réelle (vrai cœur)** : NN_AES est continu. Quand on lui donne deux inputs symétriques (par exemple $0.1$ et $0.9$, qui valent tous deux $|x_1 - x_2| = 0.8$ après XOR), **le réseau produit la même valeur intermédiaire dès le premier round**. À partir de là, **tout le reste est identique** : les 9 rounds suivants reçoivent en entrée des valeurs identiques. La collision n'est PAS amplifiée — elle est gelée dès l'AddRoundKey du round 1.

**Mantra à retenir** : *"The collision freezes at round 1 — there's no difference left to amplify."*

---

### Point 4 — **Pourquoi S-box(0x52) = 0x00 est-il fatal ?**

**Confusion** : pourquoi un seul input cassant la S-box suffit à casser **tout** ClippedReLU ?

**Clarification** :
- $0x52$ est l'**unique** valeur 8-bit dont la S-box renvoie $0x00$.
- En binaire, $0x52 = 01010010$. En octets symétriques (autour de $0x80$), $0x52 \oplus 0xFF = 0xAD$. Ce qui compte : il y a **un seul** $v$ tel que tous les bits de la S-box soient nuls.
- **Conséquence** : on peut chercher $v$ tel que $\mathrm{Sbox}(v \oplus k) = 0$. Cela donne $v \oplus k = 0x52$, soit $k = v \oplus 0x52$.
- On injecte $v$ comme plaintext (sanitisé), on observe la sortie d'un round réduit, on retrouve $k$ octet par octet.

**Algorithme 6** exploite exactement ça : chercher 1 octet à la fois → 8192 plaintexts pour 16 octets.

---

### Point 5 — **Pourquoi MASK utilise $p$ et non $p' = \mathrm{STEP}(p)$ ?**

**Confusion** : si on fait STEP d'abord (qui projette sur $\{0,1\}^n$), pourquoi recalculer MASK sur l'input original ?

**Clarification** :
- $\mathrm{STEP}(p)$ : projette $p$ sur le coin le plus proche → on perd l'information "où exactement était $p$ ?".
- $\mathrm{MASK}(p)$ doit **détecter si $p$ était dans la zone "unsafe"** (le "multiwall" central, $p_i \in (1/3, 2/3)$ pour au moins un $i$).
- Cette détection **nécessite l'input réel $p$**, pas sa projection binaire $p'$.

**Forme exacte** :
$$
\mathrm{MASK}(p) = \sum_{i=1}^{n} \mathrm{RECT}_{1/3}(p_i)
$$
où $\mathrm{RECT}_{1/3}(x)$ vaut $1$ si $x \in (1/3, 2/3)$, $0$ aux extrémités, et interpole continûment.

**Schéma de la défense (Algo 7)** :
$$
D_S(p) = \mathrm{ReLU}\!\Big(D(\mathrm{STEP}(p)) - \mathrm{MASK}(p)\Big)
$$

→ Si $p$ binaire : $\mathrm{MASK}(p) = 0$, on récupère $D(p)$ exactement.
→ Si $p$ "unsafe" : $\mathrm{MASK}(p) \geq 1$, on force la sortie à 0.
→ Entre les deux : interpolation continue qui **ne dépend pas de la clé**.

---

### Point 6 — **Qu'est-ce que "Perfect Simulation" exactement ?**

**Confusion** : pourquoi le théorème est-il si fort ? Distance statistique = 0, vraiment ?

**Clarification** :

**Énoncé** : pour tout adversaire PPT $A$ avec oracle $D_S$ (réseau sécurisé), il existe $A'$ PPT avec oracle $B$ (AES binaire standard) tel que :
$$
\Delta(A^{D_S},\ A'^B) = 0
$$
— distance statistique **exactement** nulle (pas négligeable).

**Pourquoi c'est si fort** :
- Pas d'hypothèse calculatoire (pas de PRF, pas de LWE...).
- Pas de borne en $2^{-\lambda}$ : **0 absolu**.
- ⇒ Le réseau sécurisé est **strictement aussi sûr que AES binaire standard** : aucune nouvelle attaque, aucune fuite supplémentaire.

**Intuition** : pour toute requête réelle $p$ que pose $A$ à $D_S$, le simulateur $A'$ peut produire la même réponse **uniquement avec des requêtes binaires** à $B$. Donc tout ce que $A$ apprend, $A'$ l'apprend aussi.

---

### Point 7 — **Les orthants : qu'est-ce que c'est ?**

**Confusion** : c'est quoi un orthant, et pourquoi il y en a $2^n$ ?

**Clarification** :
- En 1D : $\mathbb{R}$ est divisé en 2 demi-droites par 0 (les "orthants 1D").
- En 2D : $\mathbb{R}^2$ est divisé en 4 quadrants (orthants 2D).
- En 3D : 8 octants.
- En $n$D : $2^n$ orthants définis par les signes de chaque coordonnée.

**Dans le papier** : on partitionne par les hyperplans $x_i = 1/2$ (et non $x_i = 0$).
- Chaque orthant contient **exactement un coin binaire**.
- Quand on calcule $\mathrm{STEP}(p)$, on est projeté sur le coin binaire de l'orthant de $p$.
- ⇒ La preuve se fait orthant par orthant : pour chaque orthant, on montre que $D_S$ et le simulateur produisent la même distribution.

**Mantra** : *"$2^n$ orthants, $2^n$ coins, bijection — that's the geometry of the proof."*

---

## 📐 Toutes les formules à connaître

### ReLU et briques
$$
\mathrm{ReLU}(x) = \max(0, x)
$$
$$
\mathrm{ClippedReLU}(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(x-1) \in [0, 1]
$$

### XOR-as-DNN
$$
\mathrm{NN\_XOR}(x_1, x_2) = \mathrm{ReLU}(x_1 - x_2) + \mathrm{ReLU}(x_2 - x_1) = |x_1 - x_2|
$$

### Corner function (Def 5)
$$
\mathrm{corner}_b(x) = \mathrm{ReLU}\!\Big(\sum_{i:b_i=1} x_i + \sum_{i:b_i=0}(1-x_i) - n + 1\Big)
$$

### Sum of corners (Def 6)
$$
f_{\mathrm{NN}}(x) = \sum_{b \in \mathrm{Supp}(f)} \mathrm{corner}_b(x)
$$
où $\mathrm{Supp}(f) = \{b \in \{0,1\}^n : f(b) = 1\}$.

### STEP (binarisation continue)
$$
\mathrm{STEP}_{1/3}(x) = 3\big(\mathrm{ReLU}(x - 1/3) - \mathrm{ReLU}(x - 2/3)\big)
$$
- Si $x \leq 1/3$ : 0
- Si $1/3 \leq x \leq 2/3$ : interpolation linéaire de 0 à 1
- Si $x \geq 2/3$ : 1

### RECT (détecteur de zone unsafe)
$$
\mathrm{RECT}_{1/3}(x) = 3\big(\mathrm{ReLU}(x) - \mathrm{ReLU}(x - 1/3) - \mathrm{ReLU}(x - 2/3) + \mathrm{ReLU}(x - 1)\big)
$$
- 0 pour $x \leq 0$ et $x \geq 1$
- 1 pour $x \in [1/3, 2/3]$ (zone "unsafe")
- transitions linéaires entre les deux

### MASK (somme des RECT)
$$
\mathrm{MASK}(p) = \sum_{i=1}^{n} \mathrm{RECT}_{1/3}(p_i)
$$

### Defense (Algo 7)
$$
D_S(p) = \mathrm{ReLU}\!\Big(D(\mathrm{STEP}(p)) - c \cdot \mathrm{MASK}(p)\Big)
$$
pour $c$ assez grand pour annuler $D$ sur les inputs unsafe.

### Théorème 1
$$
\forall\,A\ \mathrm{PPT},\ \exists\,A'\ \mathrm{PPT}:\quad \Delta(A^{D_S},\ A'^B) = 0
$$

---

## 🛠️ Les 4 opérations AES (express)

| Opération | Type | Effet |
|---|---|---|
| **AddRoundKey** | XOR avec sous-clé | linéaire |
| **SubBytes** | S-box (table 256→256) | **non-linéaire** (seule opération non-lin.) |
| **ShiftRows** | permutation circulaire | linéaire |
| **MixColumns** | mult. matricielle dans $\mathrm{GF}(2^8)$ | linéaire |

**Structure round** : `AddRoundKey → SubBytes → ShiftRows → MixColumns` (round 10 sans MixColumns).
**Total** : 10 rounds + 1 AddRoundKey initial = 11 AddRoundKey.
**Key schedule** : à partir d'une clé maître 128 bits, dérive 11 round-keys via des rotations + S-box + Rcon.

**Propriété AES S-box** :
- **Standardisée par FIPS-197** : la même partout.
- **Bijection** $\{0,1\}^8 \to \{0,1\}^8$.
- $\mathrm{Sbox}(0x52) = 0x00$ (point exploité par l'attaque sanitisée).
- $\mathrm{Sbox}(0x63) = 0x7C$ (point initial classique).

---

## 🎯 Algorithmes clés (résumés en 1 phrase)

| Algo | But | Idée |
|---|---|---|
| **Algo 1** | Implémenter une fct booléenne | Sum of corners sur le support |
| **Algo 2** | Construire NN_AES | Empiler les couches : XOR → S-box-sum-of-corners → ShiftRows → MixColumns |
| **Algo 3** | Implémenter S-box | 1024 corner functions (256 × 4 sorties) |
| **Algo 4** | Attaque générique sur input non-sanitisé | Boucle sur les paires symétriques |
| **Algo 5** | Attaque par symétrie | 4×128 plaintexts ; détecter collisions sur 1 byte → récupérer 1 byte de clé |
| **Algo 6** | Attaque S-box(0x52) sur ClippedReLU | $p_i = v \oplus 0x52$, observer la sortie |
| **Algo 7** | Défense : $D_S = \mathrm{ReLU}(D(\mathrm{STEP}(p)) - \mathrm{MASK}(p))$ | Sanitise + multiwall |
| **Algo 8** | Simulateur du théorème 1 | Calcule la projection, distingue safe/unsafe, output approprié |

---

## ❓ Questions probables d'experts + réponses prêtes

### Q1 — *Pourquoi pas un MAC ou un signature scheme à la place ?*
**R** : *Because the goal is to study the analog leakage of a deterministic primitive — AES is the simplest cipher with full structure (S-box, key schedule). A MAC wouldn't change the core question: how does ReLU continuity expose binary structure?*

### Q2 — *Le threat model est-il réaliste ? Qui pose des inputs réels à un AES ?*
**R** : *In Goldwasser et al. FOCS 2022, ciphertexts are real-valued by construction — the network embeds AES inside a continuous pipeline. So real-valued queries are inherent. More generally, any system that pipes DNN outputs into AES-as-DNN will produce non-binary inputs.*

### Q3 — *Combien de queries pour l'attaque ? Asymptotique ?*
**R** : *4 × 128 = 512 plaintexts for the symmetry attack on unsanitized inputs. 64 × 128 = 8192 for the S-box attack on ClippedReLU. Both are linear in the block size, not exponential.*

### Q4 — *Pourquoi le théorème dit "distance = 0" et pas "negligible" ?*
**R** : *Because the defense is purely combinatorial — no randomness, no PRF assumption. The simulator reproduces the output exactly: either it computes a binary corner (matches $B$), or it outputs 0 (the multiwall response, key-independent).*

### Q5 — *Le simulateur est-il efficace ? Combien de queries à $B$ par query à $D_S$ ?*
**R** : *One query. Algo 8 reads $p$, computes $\mathrm{STEP}(p)$ locally (no key needed), checks the safe/unsafe flag locally via MASK, and queries $B$ on the binary projection only if safe. So overhead is one binary query per real query.*

### Q6 — *Vous garantissez seulement la simulation parfaite. Le théorème dit-il que AES binaire est sûr ?*
**R** : *Exactly — the theorem is conditional: "the secured DNN leaks no more than binary AES". If binary AES is broken, $D_S$ is broken. The theorem is a reduction, not an unconditional security proof.*

### Q7 — *L'overhead est-il acceptable pour des applications réelles ?*
**R** : *Yes. T-Tables encryption + defense: 365 Mbps, essentially 0% overhead. Before Llama 3.1 8B: 0.04% — basically free.*

### Q8 — *Vous attaquez AES-as-DNN, mais en pratique AES tourne sur CPU, pas sur GPU. Pourquoi c'est important ?*
**R** : *Three scenarios: (1) AES embedded inside a larger DNN pipeline (e.g., the Goldwasser construction), (2) homomorphic-encryption-friendly AES, where evaluation happens through arithmetic circuits naturally extending to reals, (3) confidential inference protocols where ciphertexts traverse neural primitives. In all three, AES-as-DNN is the natural object to study.*

### Q9 — *La défense fonctionne-t-elle pour des ciphers autres qu'AES ?*
**R** : *Yes — STEP + MASK + ReLU is generic. Any binary primitive $B: \{0,1\}^n \to \{0,1\}^m$ can be wrapped this way. The theorem holds verbatim: $\Delta(D_S^B, B) = 0$.*

### Q10 — *La S-box(0x52) attack n'est-elle pas spécifique à AES ?*
**R** : *Yes, this specific attack exploits an algebraic property of the AES S-box. But the principle generalizes: for any cipher, there exist inputs that collapse the non-linearity, and a sanitized DNN implementation will leak through them. The lesson is structural: clipping alone is insufficient.*

### Q11 — *Pourquoi 0x52 et pas une autre valeur ?*
**R** : *0x52 is the unique 8-bit value $v$ such that $\mathrm{Sbox}(v) = 0x00$. The all-zero output makes every corner function evaluate to zero simultaneously, which produces a detectable signal.*

### Q12 — *Quelle est la perte de précision avec $\varepsilon = 0.1$ et l'erreur 386/128 000 ?*
**R** : *0.3% bit-error rate on the keystream — but the failures are in well-identified internal positions where the S-box arithmetic approaches 0.5. The authors trace each failure to a specific cancellation, and $\varepsilon = 0.01$ eliminates them entirely.*

### Q13 — *Si la défense annule la sortie sur les inputs unsafe, l'utilisateur perçoit-il une dégradation ?*
**R** : *In all "intended" use cases (binary or near-binary inputs), MASK $\approx 0$ and $D_S(p) \approx D(p)$. The zero output only triggers on adversarial inputs deep in the multiwall, which a legitimate user won't generate.*

### Q14 — *Y a-t-il un risque de side-channel timing dans la défense ?*
**R** : *Excellent question — the paper assumes black-box queries. STEP and MASK are uniform circuits with no data-dependent branching, so timing is constant. Real-world implementations would need to inherit constant-time AES primitives.*

### Q15 — *Quelle est la différence entre cette attaque et les attaques classiques par canal auxiliaire ?*
**R** : *Classical side-channel attacks (timing, power) exploit physical leakage of a binary device. Here, the leakage is algorithmic: the continuous extension of AES leaks through the real-valued semantics, independent of any hardware. It's an "analog attack on a digital algorithm running on an analog computer".*

### Q16 — *Pourquoi vous concentrez-vous sur ReLU et pas d'autres activations ?*
**R** : *ReLU is the dominant activation in modern DNNs and the simplest one that preserves the piecewise-linearity essential to the corner-function construction. The results extend qualitatively to other piecewise-linear activations (PReLU, GeLU's linear approximation).*

### Q17 — *Le papier dit "Perfect Simulation". N'y a-t-il pas une fuite si le simulateur peut produire des inputs unsafe ?*
**R** : *No — the simulator is deterministic on the input distribution. When the adversary submits $p$ unsafe, the simulator returns 0 without querying $B$. The output distributions match exactly.*

### Q18 — *Comment construit-on $\mathrm{Supp}(f)$ pour une S-box ? 256 entrées × 8 sorties = 2048 corners ?*
**R** : *Per output bit, the support is the set of inputs that produce a 1 in that bit. On average about 128 corners per bit, so 8 × 128 ≈ 1024 corners total — the paper's number. The full S-box uses 1024 corner functions evaluated in parallel.*

### Q19 — *Quelle est l'extension naturelle à AES-256 ?*
**R** : *Same construction with 14 rounds instead of 10, and the key schedule adapted. The number of corner functions per round is unchanged (S-box is identical). The attack remains linear in the block size.*

### Q20 — *Open questions ?*
**R** : *(1) Adaptive non-uniform networks (no fixed architecture). (2) Other primitives — block ciphers, hash functions, MACs. (3) Quantitative vs perfect simulation in lossy implementations. (4) Defense against adversaries with white-box (weight) access.*

---

## 🗣️ Phrases à mémoriser pour les transitions

1. *"Two worlds of computation: cryptography in zeros and ones, neural networks in the reals."*
2. *"AES becomes a deep neural network with about 128,000 neurons and 69 layers."*
3. *"The XOR neural network is symmetric: $f(a,b) = f(b,a)$. That's the crack in the wall."*
4. *"The collision freezes at round 1. There's no difference left for the S-box to amplify."*
5. *"100 percent success across 1000 random keys — AES-as-DNN is broken."*
6. *"How do we securely connect the jumpy binary values in a continuous way?"*
7. *"STEP sanitizes the input. MASK detects the unsafe region. ReLU subtracts the mask away."*
8. *"The statistical distance is exactly zero — not negligible. Zero."*
9. *"Two orthant cases. Safe: output is correct. Unsafe: output is zero, key-independent."*
10. *"Before Llama 3.1, the defense is essentially free: 0.04 percent overhead."*

---

## 🚨 Pièges à éviter pendant la présentation

- **Ne pas confondre** "STEP" (binarisation) et "MASK" (détecteur d'unsafe). Si tu hésites : STEP normalise, MASK détecte.
- **Ne pas dire** "L'attaque casse AES". → C'est **l'implémentation DNN de AES** qui est cassée, pas AES binaire.
- **Ne pas dire** "distance négligeable". → C'est **exactement** 0.
- **Ne pas dire** "le simulateur résout la sécurité". → Le simulateur **réduit** la sécurité de $D_S$ à celle de $B$.
- **Ne pas oublier** : la clé reste binaire dans tout le papier. Seuls les **inputs** sont réels.
- **Ne pas oublier** : 0x52 n'est PAS arbitraire — c'est l'unique préimage de 0x00 par la S-box AES.

---

## 🎯 Si on te coince : phrases de récupération

- *"That's a great question — let me think for a moment."* (gagner du temps)
- *"My intuition would be... but I'd need to verify the exact details in the paper."*
- *"The paper doesn't address this directly — it would be an interesting follow-up."*
- *"I focused on the core construction; for that specific point I'd refer to Appendix A/B/C."*
- *"Could you rephrase the question? I want to make sure I answer what you're asking."*

---

*Cheatsheet présentation — à imprimer recto-verso, à garder sur soi le jour J.*
