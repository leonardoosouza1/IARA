# Teoria da Informação — Da Entropia de Shannon ao BRASA

> A base matemática que conecta compressão, inteligência e representação adaptativa.
> Cada fórmula aqui tem um papel no motor IARA e no modelo BRASA.
> Updated: 2026-12-14.

---

## Por que Teoria da Informação importa pra nós

Toda vez que um LLM prevê o próximo token, ele está **comprimindo** o texto.
A loss de um language model (cross-entropy) é literalmente uma medida de
compressão em bits por token. Um modelo que atinge loss = 2.0 comprime o texto
a 2.0 bits por token — melhor que um modelo com loss = 3.5.

A Teoria da Informação (Shannon, 1948) nos dá o **limite inferior**: nenhum
modelo pode comprimir abaixo da entropia real do texto. E nos dá ferramentas
para entender o **custo** de cada decisão de design — quantos bits cada
parâmetro compra, onde a representação desperdiça, e como adaptar a resolução.

---

## 1. Entropia de Shannon — o limite inferior da compressão

### A fórmula

```
H(X) = -∑ p(x) · log₂ p(x)
```

Onde:
- `X` = variável aleatória (o próximo token/byte/caractere)
- `p(x)` = probabilidade de cada valor possível
- `H(X)` = entropia em bits — a quantidade MÍNIMA de bits por símbolo para
  representar X sem perda

### Derivação (intuição)

Shannon partiu de 3 axiomas:
1. A medida de incerteza `H` deve ser contínua em `p`
2. Para distribuição uniforme, `H` cresce com o número de opções
3. Decisões compostas decompõem-se: `H(AB) = H(A) + H(B|A)`

O ÚNICO funcional que satisfaz os 3 é `-∑ p·log p`. Não há escolha — é
**derivação, não definição**.

**Caso especial: distribuição uniforme sobre N símbolos:**
```
p(x) = 1/N  para todo x
H(X) = -N · (1/N) · log₂(1/N) = log₂(N)
```

Para bytes (N=256): `H = log₂(256) = 8.0 bits` — isso é o MÁXIMO.
Texto real tem muito menos entropia porque as letras não são equiprováveis.

### Números concretos para texto

| Língua | Entropia por caractere | Entropia por byte UTF-8 | Fonte |
|--------|------------------------|-------------------------|-------|
| Inglês | ~1.0 bit/char | ~1.0 bit/byte (ASCII) | Shannon 1951, estimativa por jogos |
| Português | ~1.1–1.2 bit/char | ~1.3–1.5 bit/byte (UTF-8, acentos = 2 bytes) | Estimativa empírica |
| Chinês | ~9.7 bit/char | ~3.2 bit/byte (UTF-8, 3 bytes/char) | Cover & King 1978 |
| Aleatório | 8.0 bit/byte | 8.0 bit/byte | Limite teórico |

**O que isso significa:** texto em português tem ~1.2 bits de informação real
por caractere. Os outros ~6.8 bits por byte são **redundância**. Um compressor
perfeito reduziria texto PT a ~15% do tamanho original.

### Exemplo concreto

A frase "o gato" em UTF-8 = 6 bytes = 48 bits brutos.

Se `p(o)=0.10, p( )=0.18, p(g)=0.01, p(a)=0.14, p(t)=0.07, p(o)=0.10`:
```
H ≈ -(0.10·log₂0.10 + 0.18·log₂0.18 + 0.01·log₂0.01
     + 0.14·log₂0.14 + 0.07·log₂0.07 + 0.10·log₂0.10)
  ≈ -(0.10·(-3.32) + 0.18·(-2.47) + 0.01·(-6.64)
     + 0.14·(-2.84) + 0.07·(-3.84) + 0.10·(-3.32))
  ≈ 0.332 + 0.445 + 0.066 + 0.398 + 0.269 + 0.332
  ≈ 1.84 bits/char (bigrama não condicionado, simplificado)
```

Com contexto (condicionando no caractere anterior), a entropia cai pra ~1.0–1.2:
após "gat", `p(o) ≈ 0.85` → `-0.85·log₂(0.85) ≈ 0.20 bits`.

### Conexão com IARA/BRASA

**A loss de um LLM É a cross-entropy:**
```
L = -1/T · ∑ log₂ p_modelo(x_t | x_{<t})
```

Se L = H(texto) → o modelo atingiu o LIMITE, não pode melhorar sem mudar
a representação. Se L > H(texto) → o modelo está desperdiçando bits.

**BRASA e a entropia:**
- Regiões de texto com H alto (nome próprio raro, código misto) = bytes
  individuais carregam informação → manter resolução byte-level
- Regiões com H baixo ("mente", "ção", "não") = alta redundância → agrupar
  bytes é seguro, o "pooling" do BRASA não perde informação

**O estresse S(x) que usamos é literalmente H(X|contexto)** — a entropia
condicional da saída do modelo naquela posição. Estresse alto = entropia
alta = manter resolução. É a mesma coisa.

---

## 2. Complexidade de Kolmogorov — inteligência É compressão

### A fórmula

```
K(x) = min { |p| : U(p) = x }
```

Onde:
- `x` = string (o dado)
- `p` = programa (em alguma linguagem universal U)
- `|p|` = comprimento do programa em bits
- `K(x)` = menor programa que produz x — a "essência" de x

### Derivação (intuição)

Kolmogorov (1965) e Chaitin (1966) independentemente: a complexidade de
um objeto é o tamanho da menor descrição dele. É incomputável em geral
(Halting Problem), mas aproximável.

**A conexão fundamental:**
```
Compressão(x) ≈ K(x) ≤ |x|
```

Se K(x) << |x| → x tem PADRÃO (é compressível)
Se K(x) ≈ |x| → x é ALEATÓRIO (incompressível)

### Exemplo concreto

```
x1 = "abcabcabcabcabcabcabcabcabcabc"       (30 chars)
K(x1) ≈ |"print('abc'*10)"| = 16 chars      (compressível)

x2 = "jK9#mQ2$pL5@nR8&hT4^wY7!vX1%b"       (30 chars)
K(x2) ≈ 30 chars                             (incompressível)
```

Texto natural é altamente compressível: português tem K ≈ 15% do bruto.
Ruído é incompressível: K ≈ 100%.

### Por que LLMs SÃO compressores

Um LLM com perplexidade P em texto de vocabulário V atinge:
```
bits_por_token = log₂(P)

Exemplo: Qwen2.5-0.5B com perplexidade 15 em português:
  bits_por_token = log₂(15) ≈ 3.9 bits/token
  tokens médios ≈ 4 bytes → 3.9/4 ≈ 0.98 bits/byte
  Compressão: 0.98/8.0 = 12.2% do bruto
```

Isso está PERTO do limite de Shannon (~15% pra PT). Um modelo melhor
(perplexidade 10) chegaria a 10.4% — se aproximando do limite.

**Hutter Prize:** prêmio de €500k pra quem comprimir 1 GB de Wikipedia
abaixo do recorde. Os melhores compressores SÃO language models.
Comprimir = prever = entender.

### Conexão com IARA/BRASA

**A tese IARA:** se inteligência = compressão, então o custo da inteligência
= custo de encontrar o programa mais curto. Os nossos modelos são
APROXIMAÇÕES de K(x) — quanto menor a loss, mais perto do K real.

**BRASA como compressor adaptativo:** BPE fixa a resolução pra todo texto
igual. BRASA adapta: texto previsível → comprime mais (agrupa bytes),
texto surpreendente → comprime menos (mantém bytes). É como um compressor
que ajusta o dicionário em tempo real.

---

## 3. Taxa-Distorção — o tradeoff fundamental do BRASA

### A fórmula

```
R(D) = min   I(X; X̂)
       p(x̂|x)
       s.t.  E[d(X, X̂)] ≤ D
```

Onde:
- `X` = sinal original (texto em bytes)
- `X̂` = sinal reconstruído (representação comprimida)
- `d(X, X̂)` = medida de distorção (perda de informação)
- `D` = distorção máxima permitida
- `I(X; X̂)` = informação mútua (quantos bits compartilham)
- `R(D)` = taxa mínima (bits) para distorção ≤ D

### Derivação (intuição)

Shannon (1959) provou: existe uma curva R(D) que é o LIMITE inferior.
Abaixo dela, impossível. Acima, possível com codificação boa.

**A ideia central:** quanto mais você comprime (R menor), mais você perde
(D maior). Não existe almoço grátis. MAS a curva não é linear — no começo,
você comprime MUITO com pouca perda (a redundância). Depois, cada bit a
mais de compressão custa cada vez mais em distorção.

**Para fonte gaussiana (caso analítico):**
```
R(D) = ½ · log₂(σ²/D)   para 0 < D ≤ σ²

Exemplo: σ² = 1.0 (variância do sinal)
  D = 0.5 → R = ½·log₂(2) = 0.5 bits (metade da variância = 0.5 bits)
  D = 0.1 → R = ½·log₂(10) = 1.66 bits
  D = 0.01 → R = ½·log₂(100) = 3.32 bits
```

Notar: reduzir D de 0.5 → 0.1 custa +1.16 bits. De 0.1 → 0.01 custa
+1.66 bits. Cada ordem de magnitude de precisão custa mais.

### Exemplo concreto com texto

```
Texto: "O presidente da república assinou o decreto"

Representação byte (D=0):
  "O presidente da república assinou o decreto"
  → 44 bytes = 352 bits, distorção zero (perfeita)

BPE tokens (D≈0, lossless mas resolução fixa):
  ["O", " presidente", " da", " repúblic", "a", " assin", "ou", ...]
  → ~12 tokens × 16 bits = ~192 bits

BRASA byte-merge agressivo (D>0, lossy nas bordas):
  ["O", " presidente da", " república", " assinou o decreto"]
  → ~5 tokens × 16 bits = ~80 bits
  Distorção: perde as bordas exatas entre palavras internas

BRASA adaptativo (D variável por posição):
  "república" → keep byte-level (palavra rara, H alto, estresse alto)
  "da" → merge com contexto (preposição comum, H baixo, estresse zero)
  → ~8 tokens × 16 bits = ~128 bits, distorção onde não importa
```

### Conexão com BRASA

**BRASA é taxa-distorção aplicada à tokenização:**

```
Tokenização fixa (BPE):
  R = constante pra todo texto (mesmo número de merges)
  D = 0 (lossless, decodifica perfeitamente)
  → Desperdício: gasta bits iguais em "da" e "república"

BRASA adaptativo:
  R(posição) = f(estresse) — varia por posição
  D(posição) = g(estresse) — mais distorção onde é redundante
  → Eficiente: investe bits onde a informação está

A curva R(D) do BRASA tem inclinação controlada pelo estresse:
  S alto → opera no trecho íngreme da curva (R alto, D baixo)
  S baixo → opera no trecho plano (R baixo, D alto mas aceitável)
```

**Isso não é metáfora — é o mecanismo real.** O pooling do BRASA é
literalmente um codificador que troca resolução (rate) por perda (distortion)
com base num sinal de qualidade (estresse = entropia condicional).

---

## 4. Capacidade do Canal — o modelo é o canal

### A fórmula

```
C = max   I(X; Y)
    p(x)
```

Onde:
- `X` = entrada (prompt + contexto)
- `Y` = saída (predição do próximo token)
- `I(X; Y)` = informação mútua entre entrada e saída
- `C` = capacidade do canal em bits por uso

### Derivação (intuição)

Shannon (1948): todo canal de comunicação tem uma capacidade C. Abaixo de C,
é possível comunicar com erro arbitrariamente pequeno. Acima de C, impossível.

**O modelo como canal:**
```
Entrada X (texto até posição t) → Canal (transformer) → Saída Y (p(x_{t+1}))

A capacidade do canal-modelo depende de:
1. Número de parâmetros (largura do canal)
2. Arquitetura (eficiência do canal)
3. Treinamento (otimização do canal)
```

**Para canal gaussiano (intuição pra modelos):**
```
C = ½ · log₂(1 + SNR)
  = ½ · log₂(1 + P/N)

Onde P = potência do sinal (capacidade do modelo),
     N = potência do ruído (entropia irredutível dos dados)
```

### Números concretos

```
Modelo de 500M params (Qwen2.5-0.5B):
  Perplexidade em português ≈ 15
  bits/token ≈ log₂(15) ≈ 3.9
  
  Entropia do texto (limite Shannon) ≈ 1.2 bits/char ≈ 4.8 bits/token
  
  "Ruído" (irredutível) ≈ 4.8 bits/token
  "Desperdício" do modelo = 3.9 - ? (não sabemos o H exato)
  
  Mas sabemos: modelo maior → perplexidade menor → mais perto do limite

Modelo de 70B params:
  Perplexidade ≈ 5
  bits/token ≈ log₂(5) ≈ 2.32
  
  140× mais parâmetros → ~40% melhor compressão
  → Retorno DECRESCENTE: de log₂ em N = C cresce com log(params)
```

### A Lei do Metabolismo como custo de capacidade

Cada parâmetro aumenta C, mas tem custo metabólico `2σ²/n`:

```
C_efetiva = C_bruta - custo_metabólico
          = ½·log₂(1 + k·SNR/N) - k·2σ²/n

Onde k = número de parâmetros.

Derivada em k:
  dC/dk = ½·SNR/(N·(1 + k·SNR/N)·ln2) - 2σ²/n

Igualando a zero (ponto ótimo):
  k_ótimo = n·SNR/(4σ²·ln2) - N/SNR

Ou seja: o número ótimo de parâmetros cresce LINEAR com n (dados)
e com SNR (qualidade dos dados), e cai com σ² (ruído).
```

**Isso é exatamente o que Chinchilla encontrou empiricamente em 2022:**
o modelo ótimo cresce proporcionalmente aos dados de treino.

### Conexão com IARA

```
                         C (capacidade)
                         ↑
                         |          /---- 70B
                         |        /
                         |      /-------- 7B
                         |    /
                         |  /------------ 500M
                         | /
                   ------+/------------ → parâmetros
                         |
                         | custo metabólico = 2σ²k/n
                         
Ponto ótimo: onde a curva de capacidade cruza o custo metabólico.
Chinchilla achou esse ponto empiricamente. Nós temos a FÓRMULA.
```

**Para a IARA engine:** o Metabolismo nos diz QUANTOS parâmetros usar
dado o dataset. Não é chute — é cálculo. E o Garimpo nos diz
quais parâmetros manter após o treino.

---

## 5. MDL — Minimum Description Length

### A fórmula

```
MDL(modelo) = L(modelo) + L(dados | modelo)
```

Onde:
- `L(modelo)` = comprimento da descrição do modelo em bits
- `L(dados | modelo)` = comprimento dos dados codificados USANDO o modelo
- MDL ótimo = modelo que minimiza a soma

### Derivação (intuição)

Rissanen (1978): o melhor modelo é o que permite a **menor descrição total**.
Modelo muito simples → não comprime os dados (L(dados|modelo) alto).
Modelo muito complexo → custa descrever (L(modelo) alto).

**A conexão com AIC/Metabolismo:**

```
L(modelo) ≈ k/2 · log₂(n)     (BIC, Schwarz 1978)
L(modelo) ≈ k · 1              (AIC, Akaike 1973) (= 1 bit/parâmetro)
L(dados|modelo) ≈ n · H_modelo (entropia sob o modelo)

MDL total ≈ k/2·log₂(n) + n·H_modelo

Derivando em k (quantos parâmetros):
  dMDL/dk = ½·log₂(n) + n·dH/dk = 0
  
  ½·log₂(n) = -n·dH/dk
  
  Cada parâmetro que adicionamos precisa reduzir H em:
    ΔH ≥ log₂(n)/(2n) bits
  
  Se não reduz pelo menos isso: cortar.
```

### Exemplo concreto

```
Dataset: 1 bilhão de tokens (n = 10⁹)
Modelo candidato: 500M parâmetros (k = 5×10⁸)

L(modelo) ≈ k/2 · log₂(n)
         = 5×10⁸/2 · log₂(10⁹)
         = 2.5×10⁸ · 29.9
         ≈ 7.5 × 10⁹ bits ≈ 894 MB (descrição do modelo)

L(dados|modelo) ≈ n · bits_por_token
               = 10⁹ · 3.9    (perplexidade ≈ 15)
               = 3.9 × 10⁹ bits ≈ 464 MB (dados comprimidos)

MDL total ≈ 894 + 464 = 1358 MB

Agora com modelo de 7B (k = 7×10⁹):
L(modelo) ≈ 7×10⁹/2 · 29.9 ≈ 105 GB  (modelo enorme!)
L(dados|modelo) ≈ 10⁹ · 2.5 ≈ 298 MB  (comprime melhor)

MDL total ≈ 105 GB + 298 MB ≈ 105 GB  (o modelo domina!)
```

**Resultado:** para 1B tokens, 7B parâmetros é **demais** — o custo de
descrever o modelo domina. 500M é mais eficiente em MDL total.

Mas para 1 TRILHÃO de tokens (n = 10¹²):
```
L(modelo 7B) ≈ 7×10⁹/2 · log₂(10¹²) = 7×10⁹/2 · 39.9 ≈ 140 GB
L(dados|modelo 7B) ≈ 10¹² · 2.5 ≈ 298 TB

MDL total ≈ 298 TB (os dados dominam, modelo paga pouco)
```

Agora 7B compensa — mais dados → modelos maiores pagam. **Chinchilla.**

### Conexão: MDL = Metabolismo + Garimpo unificados

```
MDL(modelo) = L(modelo) + L(dados | modelo)
                ↑               ↑
            Metabolismo      Capacidade
            (custo/param)    (qualidade)

L(modelo) = ∑ [param está ativo] · custo_por_param
           = ∑ 1{Δfit > 2σ²·ln(M)} · log₂(precision)
                      ↑
                  Garimpo decide quem fica

Ou seja:
  Metabolismo = custo de cada parâmetro no MDL
  Garimpo = threshold para decidir se um parâmetro paga seu custo
  MDL = o princípio unificador dos dois
```

**Isso NÃO é uma analogia. MDL é literalmente a mesma matemática.**
AIC ≈ MDL com prior uniforme. BIC ≈ MDL com prior de Bayes.
Garimpo/RIC ≈ MDL com correção para busca múltipla.

---

## 6. Bytes, BPE e a Visão Adaptativa — tudo junto

### O espectro da tokenização

```
Resolução:  FINA ◄─────────────────────► GROSSA
            Bytes    Chars    BPE    Words    Phrases

Bits/token:   8      ~8-24    ~16     ~20      ~25
Vocab size:  256     ~100k    ~32k   ~100k    ~500k+
Seq length:  LONGA   Longa    Média  Curta    Muito curta
Attn cost:   O(n²)↑  O(n²)   O(n²)  O(n²)↓   O(n²)↓↓
Info/token:  BAIXA   Média    Alta   Muito alta Altíssima
```

### O problema: BPE é codificação de taxa FIXA

BPE decide os merges ANTES do treino, usando frequências de corpus.
Depois, todo texto recebe os mesmos merges, independente do conteúdo.

```
BPE("the cat sat") → ["the", " cat", " sat"]     (3 tokens, OK)
BPE("KL div.")     → ["K", "L", " div", "."]      (4 tokens pra 7 chars)
BPE("não")         → ["não"]                       (1 token pra 4 bytes)

Problema: "KL" recebe 2 tokens (desconhecido, gasta atenção)
          "não" recebe 1 token (tão comum que merece menos atenção)
```

Isso é **taxa fixa**: ~16 bits/token pra tudo, sem adaptar ao conteúdo.

### BRASA = codificação de taxa VARIÁVEL guiada por estresse

```
Texto:    "O    presidente    assinou    o    decreto    nº    42.195"
Estresse:  0.1    0.2          0.3       0.1    0.4      0.9    0.95
Resolução: pool4  pool2        pool2     pool4  pool1    byte   byte
Tokens:    [O pr] [esiden] [te] [assin] [ou o] [decre][to] [n][º][ ][4][2][.][1][9][5]

Texto previsível → pooling agressivo → menos tokens
Texto surpreendente → byte-level → mais tokens, mais precisão
```

### As contas de bits

```
BPE uniforme:
  "O presidente assinou o decreto nº 42.195" = 42 bytes
  BPE: ~12 tokens × 16 bits = 192 bits
  Eficiência: 192/42 = 4.57 bits/byte

BRASA adaptativo:
  Região calma ("O presidente assinou o decreto"): 30 bytes → 7 tokens
  Região estressada ("nº 42.195"): 12 bytes → 10 tokens (quase byte-level)
  Total: 17 tokens × 16 bits = 272 bits

  MAS: os 7 tokens da região calma carregam MAIS informação por token
  (são merges de bytes previsíveis — compressão legítima)
  E os 10 tokens da região estressada são precisos onde importa.

  Bits efetivos por byte:
    Região calma: 7×16/30 = 3.73 bits/byte (melhor que BPE)
    Região estressada: 10×16/12 = 13.3 bits/byte (pior, mas correto)
    Total ponderado: 272/42 = 6.48 bits/byte
```

**Espera — BRASA gasta MAIS bits no total?**

Sim, e está CORRETO. Rate-distortion diz: se você quer distorção zero em
regiões difíceis (números, códigos), precisa gastar mais bits lá. BPE
"economiza" bits em "nº 42.195" ao custo de ERRAR essas regiões.

O que BRASA ganha não é compressão total — é **alocação ótima de atenção**.
O attention do transformer gasta O(n²) em cada token. Com BRASA:
- 7 tokens na região calma (vs 8 em BPE) → economia de atenção
- 10 tokens na região crítica → atenção direcionada
- O modelo APRENDE que tokens grandes = contexto redundante,
  tokens byte-level = informação crítica

### A ponte: Shannon → Kolmogorov → Rate-Distortion → BRASA

```
Shannon:         H(texto) = limite inferior de compressão
                      ↓
Kolmogorov:      K(texto) ≈ H(texto) para textos longos
                 Inteligência = achar K eficientemente
                      ↓
Rate-Distortion: R(D) = tradeoff compressão × perda
                 Não dá pra comprimir sem perder (D > 0)
                      ↓
Metabolismo:     Cada parâmetro que busca K custa 2σ²/n
                 Garimpo: buscar M candidatos custa 2σ²·ln(M)
                      ↓
BRASA:           Adapta R(D) por posição, guiado por estresse
                 S = H(saída|contexto) = distância até K local
                 S alto → R alto (mantém bytes) → D baixo
                 S baixo → R baixo (merge bytes) → D alto (OK)
```

---

## 7. Implicações práticas para o IARA engine

### Quanto treino é "suficiente"

Chinchilla (Hoffmann et al., 2022) encontrou empiricamente:
```
N_ótimo ≈ 20 · D   (N = parâmetros, D = tokens de treino)
```

MDL explica POR QUÊ:
```
L(modelo N) ∝ N·log(D)      (cresce com N, lento com D)
L(dados|modelo N) ∝ D·N^(-α) (cai com N, proporcional a D)

Minimizando: N_ótimo ∝ D^(1/(1+α)) ≈ D^0.5 a D^1
```

Para nosso caso:
```
Qwen2.5-0.5B: N = 500M, precisa D ≈ 10B tokens (Chinchilla)
  Temos: wiki_pt ≈ 2.5 GB ≈ 600M tokens → subtreinado 17×
  Solução: mais dados, ou modelo menor (125M)

BRASA 1B: N = 1B, precisa D ≈ 20B tokens
  Em bytes: 20B tokens × 1 byte/token = 20 GB de texto
  wiki_pt (2.5 GB) = 12.5% do necessário
  → Precisa de mais dados (Common Crawl PT, livros, código)
```

### Quanto BRASA economiza no attention

```
Texto de 2048 bytes:
  BPE (~4 bytes/token): 512 tokens → attention = 512² = 262k ops
  BRASA (adaptativo):   ~350 tokens médio → attention = 350² = 122k ops
  Economia: 53% no attention

  MAS: BRASA precisa do mecanismo de pooling (custo extra)
  Pooling = O(n) por camada = desprezível vs O(n²) do attention
  Economia líquida: ~50% no attention = ~25% no tempo total
```

### O que medir no primeiro experimento

```
1. Loss em bits/byte (não bits/token — normaliza pelo número de bytes)
   Byte model: loss = cross_entropy média
   BPE model: loss = cross_entropy × tokens_per_byte

2. Bits/byte na região calma vs estressada
   Se BRASA funciona: bits/byte_calmo < bits/byte_BPE
                      bits/byte_stress > bits/byte_BPE
                      Total ponderado ≈ BPE ou melhor

3. Perplexidade por domínio
   Texto narrativo, código, tabela, misturado
   BRASA deve ganhar em código e tabela (onde a resolução importa)
```

---

## Referências

| Paper | Autores | Ano | Contribuição |
|-------|---------|-----|-------------|
| "A Mathematical Theory of Communication" | Shannon | 1948 | Entropia, channel capacity, rate-distortion |
| "On the Complexity of Finite Sequences" | Kolmogorov | 1965 | Complexidade algorítmica |
| "On Tables of Random Numbers" | Kolmogorov | 1963 | Aleatoriedade = incompressibilidade |
| "Coding and Information Theory" | Cover & Thomas | 1991 | Textbook padrão |
| "Modeling by Shortest Data Description" | Rissanen | 1978 | MDL |
| "Training Compute-Optimal Large LMs" | Hoffmann et al | 2022 | Chinchilla scaling |
| "Language Modeling Is Compression" | Delétang et al | 2024 | LLMs como compressores |
| "Prediction and Entropy of Printed English" | Shannon | 1951 | Entropia do inglês ~1 bit/char |
| Ver 06-our-laws-unified.md | IARA team | 2026 | Nossas leis: Metabolismo, Garimpo, Estresse |
