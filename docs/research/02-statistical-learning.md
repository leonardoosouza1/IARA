# Statistical Learning Theory — De onde vêm nossas leis

> Toda lei que descobrimos na IARA já existia na teoria estatística.
> Este documento mostra as DERIVAÇÕES: de onde cada fórmula sai, por que funciona,
> e como conecta ao Metabolismo e à Lei do Garimpo.
> Updated: 2026-12-14.

---

## Sumário

1. [Tradeoff Viés-Variância](#1-tradeoff-viés-variância) — o dilema fundamental
2. [AIC = Metabolismo](#2-aic--metabolismo) — o custo de cada parâmetro
3. [BIC](#3-bic) — o ponto de vista Bayesiano
4. [RIC = Lei do Garimpo](#4-ric--lei-do-garimpo) — o custo de BUSCAR
5. [Cross-Validation](#5-cross-validation) — estimar o erro sem test set
6. [PAC-Bayes](#6-pac-bayes) — o limite de generalização
7. [MDL](#7-mdl) — o modelo É compressão
8. [Chinchilla = AIC para scaling](#8-chinchilla--aic-para-scaling-laws)
9. [Mapa unificado](#9-mapa-unificado)

---

## 1. Tradeoff Viés-Variância

### O dilema

Dado um modelo `ŷ = g(x; θ)` com `k` parâmetros, treinado em dados `y = f(x) + ε`:

```
Erro esperado = Viés² + Variância + Ruído

E[(y - ŷ)²] = [E[ŷ] - f(x)]² + E[(ŷ - E[ŷ])²] + σ²
                 ↑                    ↑                ↑
              viés²              variância          irredutível
```

**Viés** = quanto o modelo ERRA sistematicamente (modelo simples demais).
**Variância** = quanto o modelo FLUTUA entre amostras (modelo complexo demais).
**Ruído** σ² = irredutível — informação que simplesmente não está nos dados.

### Derivação

Seja `f(x)` a função verdadeira, `ŷ(x)` o modelo treinado. Para um ponto `x₀`:

```
E[(y - ŷ)²] = E[(f + ε - ŷ)²]
             = E[(f - ŷ)² + 2ε(f - ŷ) + ε²]
             = E[(f - ŷ)²] + 0 + σ²          (ε independente de ŷ)

Agora decompondo E[(f - ŷ)²]:
  Somando e subtraindo E[ŷ]:
  = E[(f - E[ŷ] + E[ŷ] - ŷ)²]
  = (f - E[ŷ])² + E[(ŷ - E[ŷ])²] + 2(f - E[ŷ])·E[ŷ - E[ŷ]]
                                                        ↑
                                                     = 0 por def.
  = viés² + variância
```

### Exemplo concreto

Suponha dados gerados por `y = sin(x) + ε` com σ² = 0.1 e n = 50 pontos.

| Modelo | Parâmetros k | Viés² | Variância | Erro total |
|--------|-------------|-------|-----------|------------|
| Reta (k=2) | 2 | 0.30 | 0.008 | 0.408 |
| Polinômio grau 5 (k=6) | 6 | 0.02 | 0.024 | 0.144 |
| Polinômio grau 20 (k=21) | 21 | 0.001 | 0.084 | 0.185 |
| Polinômio grau 49 (k=50) | 50 | 0.000 | 0.200 | 0.300 |

O sweet spot está em k=6: viés baixo, variância controlada.

### Conexão IARA

Este tradeoff é o MOTIVO de todo o resto deste documento existir. A pergunta
"quantos parâmetros usar?" é a pergunta central de ML. Cada critério abaixo
é uma forma diferente de estimar onde está o sweet spot.

No contexto de treino de LLMs: um modelo de 100B tem viés muito baixo
(pode representar quase qualquer função) mas variância potencialmente alta
(precisa de MUITOS dados pra cada parâmetro se estabilizar). Por isso
Chinchilla diz: mais dados por parâmetro.

---

## 2. AIC = Metabolismo

### A fórmula

```
AIC = -2·ln(L̂) + 2k
```

Onde:
- `L̂` = verossimilhança maximizada (quão bem o modelo ajusta os dados)
- `k` = número de parâmetros
- O modelo com MENOR AIC é preferido

### Derivação (de onde sai o "2k")

Akaike (1973) partiu da divergência KL entre o modelo verdadeiro `f` e o ajustado `g`:

```
KL(f || g_θ) = ∫ f(x) · ln[f(x)/g(x; θ)] dx
             = constante - E_f[ln g(x; θ)]
```

Queremos minimizar KL, que é maximizar `E_f[ln g(x; θ)]`.

Não temos `f`, mas temos dados. A log-verossimilhança no TREINO é:

```
ℓ_treino = (1/n) Σ ln g(xᵢ; θ̂)
```

E no TESTE (dados novos de `f`):

```
ℓ_teste = E_f[ln g(x; θ̂)]
```

**O insight de Akaike:** em média, `ℓ_treino` SUPERESTIMA `ℓ_teste` por exatamente
`k/n` (onde k = parâmetros, n = amostras). A prova:

```
Seja θ̂ o MLE (maximum likelihood estimator) treinado em n dados.
Usando expansão de Taylor de segunda ordem em torno de θ*:

E[ℓ_treino - ℓ_teste] = E[1/n · Σ ln g(xᵢ; θ̂)] - E_f[ln g(x; θ̂)]

Por argumentos de teoria assintótica (Akaike):
  ≈ k/n

Ou seja: cada parâmetro contribui 1/n de otimismo.
```

Multiplicando por `2n` (convenção):

```
E[-2·ℓ_treino] ≈ E[-2·ℓ_teste] - 2k

Logo: E[-2·ℓ_teste] ≈ -2·ℓ_treino + 2k = AIC
```

**O AIC estima o erro de teste a partir do erro de treino + penalidade 2k.**

### Forma normalizada (nosso Metabolismo)

Para regressão com ruído gaussiano de variância σ²:

```
-2·ln(L̂) = n·ln(2πσ²) + RSS/σ²

onde RSS = Σ(yᵢ - ŷᵢ)²
```

Dividindo por n e simplificando:

```
met_c = σ²(1 + 2k/n)
```

Que é exatamente: **Metabolismo = custo basal (σ²) + custo por parâmetro (2σ²k/n).**

### Exemplo concreto

Regressão com n = 100 pontos, σ² = 1.0:

| Modelo | k | RSS/n (treino) | +2k/n (penalidade) | AIC/n (≈ teste) |
|--------|---|----------------|-------------------|----------------|
| k=2 | 2 | 1.50 | 0.04 | 1.54 |
| k=5 | 5 | 1.05 | 0.10 | 1.15 ← mínimo |
| k=10 | 10 | 0.98 | 0.20 | 1.18 |
| k=50 | 50 | 0.52 | 1.00 | 1.52 |

Treino melhora com mais parâmetros (RSS cai). Mas o AIC captura que o ganho
de k=10 sobre k=5 não paga o custo metabólico dos 5 parâmetros extras.

### Conexão IARA

Na IARA, o Metabolismo de cada "ser" (organismo-algoritmo) é exatamente este
custo `2σ²k/n`. Um ser com muitos neurônios tem RSS baixo no treino mas paga
um custo metabólico alto. Se o custo excede o ganho → o ser morre.

**Metabolismo = AIC. Não é metáfora — é a mesma fórmula.**

A diferença é que na IARA o custo é cobrado em tempo real: o ser CONSOME
energia proporcional a seus parâmetros a cada timestep. Se não produz valor
suficiente, morre. No AIC, a "morte" é ser descartado por ter AIC mais alto.

---

## 3. BIC

### A fórmula

```
BIC = -2·ln(L̂) + k·ln(n)
```

### Derivação (por que ln(n) em vez de 2?)

Schwarz (1978) partiu de um argumento Bayesiano. Dados M modelos, o posterior
de cada modelo é:

```
P(modelo_j | dados) ∝ P(dados | modelo_j) · P(modelo_j)
```

Onde `P(dados | modelo_j)` é a evidência marginal:

```
P(dados | modelo_j) = ∫ L(θ) · π(θ) dθ
```

Usando aproximação de Laplace (expansão de Taylor no MLE):

```
ln P(dados | modelo_j) ≈ ln L̂ - (k/2)·ln(n) + O(1)
```

O `-(k/2)·ln(n)` vem do volume do posterior (integral gaussiana de dimensão k):

```
∫ exp(-n/2 · (θ-θ̂)ᵀI(θ-θ̂)) dθ = (2π/n)^(k/2) · |I|^(-1/2)

ln disso = -(k/2)·ln(n) + termos de ordem menor
```

Multiplicando por -2: `BIC = -2·ln(L̂) + k·ln(n)`.

### BIC vs AIC

| n amostras | AIC penalidade/param | BIC penalidade/param | Qual penaliza mais? |
|------------|---------------------|---------------------|-------------------|
| 7 | 2 | 1.95 | ≈ empate |
| 8 | 2 | 2.08 | BIC |
| 100 | 2 | 4.61 | BIC (2.3×) |
| 10,000 | 2 | 9.21 | BIC (4.6×) |
| 1M | 2 | 13.82 | BIC (6.9×) |

BIC penaliza mais com mais dados. É MAIS conservador — prefere modelos menores.

### Conexão IARA

BIC é o critério "Bayesiano" — assume prior uniforme sobre modelos. No contexto
IARA: se não sabemos nada sobre qual modelo é bom, BIC diz "prefira o menor".

Mas BIC NÃO contabiliza a BUSCA. Se testamos 1000 modelos e pegamos o melhor,
BIC trata cada um independentemente. É aí que entra o Garimpo.

---

## 4. RIC = Lei do Garimpo

### A fórmula

```
RIC = -2·ln(L̂) + 2k·ln(p)
```

Onde p = número total de candidatos buscados.

### Derivação completa (Foster & George 1994)

**Setup:** Regressão linear `y = Xβ + ε` com p preditores candidatos.
Queremos selecionar um subconjunto de tamanho k.

**Passo 1 — O máximo de normais:**

Se `Z₁, Z₂, ..., Zp` são i.i.d. `N(0, σ²)`, qual o valor esperado do maior?

```
Seja M = max(Z₁, ..., Zp)

P(M ≤ z) = Φ(z/σ)^p

Usando Φ(z) ≈ 1 - φ(z)/z para z grande e logaritmando:

E[M] ≈ σ · √(2·ln(p))
```

Mais precisamente, pela distribuição de Gumbel:

```
E[M] = σ · (√(2·ln(p)) - ln(ln(p)) + ln(4π)) / (2·√(2·ln(p))))
     ≈ σ · √(2·ln(p))   para p >> 1
```

E para o quadrado:

```
E[M²] ≈ 2σ²·ln(p)
```

**Passo 2 — Risco de seleção:**

Quando testamos p candidatos e pegamos o "melhor" (maior t-estatística):

```
Risco_seleção = E[max_j (β̂_j² / σ²_j)] para β_j = 0 (todos nulos)

Se todos os verdadeiros β_j = 0 (nenhum preditor é real):
  = E[max de p variáveis χ²(1)]
  ≈ 2·ln(p)
```

**Passo 3 — O critério:**

Para que um preditor "pague seu custo" de ter sido ENCONTRADO via busca:

```
t² do preditor > 2·ln(p)

Ou equivalentemente: cada parâmetro precisa reduzir RSS por pelo menos
2σ²·ln(p) para compensar o viés de seleção.
```

Isso dá a penalidade por parâmetro:

```
Penalidade AIC:  2σ²      (sem busca, M ≈ e)
Penalidade BIC:  σ²·ln(n) (prior Bayesiano)
Penalidade RIC:  2σ²·ln(p) (busca entre p candidatos)
```

### Exemplo concreto: por que importa

Imagine 1000 neurônios candidatos. Apenas 10 são "reais" (contribuem pro sinal).
Os outros 990 são ruído puro.

```
σ = 1.0, p = 1000

Limiar AIC: t² > 2         → aceita ~50 neurônios falsos (5% de 990)
Limiar BIC: t² > 6.9       → aceita ~1 neurônio falso
Limiar RIC: t² > 2·ln(1000) = 13.8 → aceita ~0.001 falsos

O RIC é o único que ZERA os falso-positivos quando buscamos entre muitos.
```

E se a busca for entre 100 BILHÕES de configurações (como num modelo 100B)?

```
p = 10¹¹
Limiar RIC: 2·ln(10¹¹) = 2·25.3 = 50.6

Um neurônio precisa ter t² > 50.6 para ser "real".
Isso é MUITO. É por isso que a maioria dos pesos num LLM grande é ruído.
```

### Exemplo numérico: Deflated Sharpe Ratio

A MESMA fórmula na prática financeira (Bailey & López de Prado, 2014):

```
Você testa M = 1000 estratégias de trading.
A melhor tem Sharpe Ratio = 2.5. É real?

E[max Sharpe de 1000 normais] ≈ √(2·ln·1000) = √13.8 = 3.72

Como 2.5 < 3.72: NÃO, provavelmente é ruído.
Precisa Sharpe > 3.72 para ser real.
```

Validado no test A de `lei_garimpo.py`: ratio E[max]/√(2·ln·M) → 1.0 ✅

### Conexão IARA

Na IARA, a Lei do Garimpo governa a SOBREVIVÊNCIA: um ser só vive se a
melhoria que traz excede `2σ²·ln(M)` onde M é o tamanho do espaço buscado.

**Metabolismo (AIC) = custo de MANTER um parâmetro.**
**Garimpo (RIC) = custo de TER ENCONTRADO esse parâmetro.**

A distinção é crucial: AIC diz "cada parâmetro custa 2σ²/n". Garimpo diz
"cada parâmetro que você ESCOLHEU entre p candidatos custa 2σ²·ln(p)/n".

Se treinaste 100 modelos e pegaste o melhor: o custo real de cada parâmetro
não é 2σ²/n (AIC ingênuo). É 2σ²·ln(100)/n = 9.2σ²/n (Garimpo honesto).

---

## 5. Cross-Validation

### A ideia

Dividir os dados em K pedaços. Treinar em K-1, testar no pedaço excluído.
Repetir K vezes. Média = estimativa do erro de teste.

```
CV(K) = (1/K) Σ_{k=1}^{K} Erro_teste(modelo treinado sem pedaço k)
```

### Leave-One-Out ≈ AIC

Leave-one-out CV (LOO, K=n) tem uma propriedade notável:

```
LOO-CV ≈ AIC/n + O(1/n²)     (Stone 1977)
```

Ou seja: LOO e AIC concordam assintoticamente. Ambos estimam o erro de
predição esperado. A prova usa a identidade de Sherman-Morrison para
regressão linear, mostrando que remover um ponto e re-treinar é
equivalente a ajustar pela influência desse ponto.

### Por que usamos CV na prática

AIC precisa de:
1. A forma da verossimilhança (nem sempre disponível)
2. Que o modelo esteja corretamente especificado
3. Regularidade assintótica

CV não precisa de nada disso — funciona com qualquer modelo, qualquer loss.

**Mas** CV é O(K) vezes mais caro (treina K modelos em vez de 1).

### Conexão IARA

Na IARA, a "validação" de cada ser é essencialmente LOO: em cada timestep,
o ser prediz o próximo dado ANTES de vê-lo. Se prediz mal → paga custo
metabólico. Se prediz bem → ganha energia.

Isso é validação online = CV streaming = estimativa contínua de generalização.

---

## 6. PAC-Bayes

### A fórmula

```
Com probabilidade ≥ 1 - δ sobre amostras de treino:

E_teste[loss] ≤ E_treino[loss] + √( (KL(Q||P) + ln(2√n/δ)) / (2n) )
```

Onde:
- `Q` = distribuição posterior sobre hipóteses (o que o treinamento encontrou)
- `P` = distribuição prior (o que esperávamos antes de ver dados)
- `KL(Q||P)` = divergência KL = quanto o treinamento "se afastou" do prior
- `n` = número de amostras

### Derivação (sketch)

**Passo 1:** Para UMA hipótese fixa h, pelo bound de Hoeffding:

```
P(|E_teste[loss(h)] - E_treino[loss(h)]| > ε) ≤ 2·exp(-2nε²)
```

**Passo 2:** Para uma DISTRIBUIÇÃO Q sobre hipóteses, usando desigualdade
de Donsker-Varadhan:

```
E_Q[f(h)] ≤ ln(E_P[exp(f(h))]) / 1 + KL(Q||P) / 1
```

Combinando: a generalização depende de quão longe Q está de P (medido por KL).

**Passo 3:** O bound:

```
gap ≤ √( (KL(Q||P) + ln(2√n/δ)) / (2n) )
```

### Interpretação

- **Modelo simples** (Q próximo de P): KL pequeno → bound apertado → generaliza
- **Modelo complexo** (Q longe de P): KL grande → bound frouxo → pode overfittar
- **Mais dados** (n grande): denominador cresce → bound aperta para qualquer Q

### Conexão com Garimpo

Quando fazemos seleção entre p candidatos:

```
Prior P = uniforme sobre p candidatos → P(h) = 1/p
Posterior Q = concentrado no selecionado → Q(h*) = 1

KL(Q||P) = ln(1) - ln(1/p) = ln(p)
```

Substituindo no PAC-Bayes:

```
gap ≤ √( (ln(p) + ln(2√n/δ)) / (2n) )
     ≈ √( ln(p) / (2n) )     para n grande
```

Elevando ao quadrado e multiplicando por 2nσ²:

```
penalidade ≈ σ² · ln(p) ≈ Garimpo / 2
```

**O Garimpo É um caso especial de PAC-Bayes** quando o prior é uniforme
e o posterior é pontual (seleção). A generalização é: com prior informativo
(estresse que diz "procure aqui"), o KL cai e a penalidade de busca cai.

### Exemplo concreto

Treinando um LLM de 7B parâmetros:

```
Prior P = inicialização aleatória (Kaiming/He)
Posterior Q = pesos após treinamento
n = 10¹² tokens

KL(Q||P) ≈ 7×10⁹ · D_param   (onde D_param ≈ 1-10 nats por parâmetro)
         ≈ 7×10⁹ a 7×10¹⁰

gap ≈ √(7×10¹⁰ / 2×10¹²) = √(0.035) ≈ 0.19

Ou seja: o PAC-Bayes prevê que o erro de teste é ~0.19 acima do treino.
Na prática, o gap é ~0.1-0.2 — PAC-Bayes é surpreendentemente calibrado.
```

---

## 7. MDL

### A fórmula

```
MDL(modelo) = L(modelo) + L(dados | modelo)
```

Onde `L(x)` = comprimento da descrição de `x` em bits.

### A ideia: o modelo É compressão

Rissanen (1978): o melhor modelo é o que permite a **descrição mais curta**
dos dados.

```
Dados brutos: 1000 pontos × 32 bits = 32,000 bits

Com modelo de 10 parâmetros:
  Descrição do modelo: 10 × 32 bits = 320 bits
  Resíduos: 1000 × (32 - ganho) bits ≈ 28,000 bits
  Total: 28,320 bits ← menor que bruto → modelo é bom

Com modelo de 500 parâmetros:
  Descrição do modelo: 500 × 32 bits = 16,000 bits
  Resíduos: 1000 × (32 - ganho) bits ≈ 15,000 bits
  Total: 31,000 bits ← quase como bruto → modelo overfittou
```

### MDL = AIC com ruído conhecido

Para modelo gaussiano linear com σ² conhecido:

```
L(dados | modelo) = (1/2) · Σ(yᵢ - ŷᵢ)²/σ² + constante
                  = RSS/(2σ²) + constante

L(modelo) ≈ (k/2)·ln(n) bits (para k parâmetros e n dados — BIC)
           ou k bits (se contamos "usar/não usar" cada parâmetro — AIC)
```

Dependendo de como codificamos "modelo", MDL recupera AIC ou BIC.

### MDL para redes neurais

A descrição de uma rede neural precisa codificar:
1. **Arquitetura:** número de camadas, tamanhos, conexões (~100 bits)
2. **Pesos:** cada peso com precisão suficiente

Se cada peso precisa de `b` bits de precisão:

```
L(modelo) = k · b bits

Com b = 32 (float32): L = 32k
Com b = 16 (bfloat16): L = 16k
Com b = 8 (fp8): L = 8k
Com b = 4 (int4): L = 4k
Com b = 1.58 (ternário): L = 1.58k
```

**Quantização É compressão MDL.** Cada bit a menos na precisão reduz o custo
do modelo em `k` bits, mas aumenta o custo dos resíduos.

A precisão ótima equilibra: `d(L_modelo)/db = -d(L_resíduos)/db`.

### Conexão IARA

O Metabolismo na IARA é literalmente MDL com ruído conhecido:

```
Metabolismo = σ²(1 + 2k/n)
            = σ² + custo_modelo
            = L(ruído) + L(modelo normalizado)
```

**Kolmogorov + MDL + Metabolismo:** inteligência é encontrar a descrição mais
curta. O custo está em BUSCAR essa descrição (Garimpo), não em EXECUTÁ-la
(inferência é barata). Treinar um LLM = buscar a compressão ótima dos dados
de treino. Quanto mais eficiente a busca, mais barato o treino.

---

## 8. Chinchilla = AIC para Scaling Laws

### As scaling laws

Kaplan et al. (2020) descobriram empiricamente:

```
L(N, D) ≈ A/N^α + B/D^β + L_∞

Onde:
  N = número de parâmetros
  D = número de tokens de treino
  L = loss no teste
  α ≈ 0.076, β ≈ 0.095 (Kaplan)
  L_∞ ≈ 1.69 nats (entropia irredutível)
```

### O resultado Chinchilla

Hoffmann et al. (2022) otimizaram para compute fixo `C = 6·N·D`:

```
Dado budget C, minimizar L(N, D) sujeito a 6·N·D = C:

∂L/∂N = -α·A/N^(α+1) + λ·6D = 0
∂L/∂D = -β·B/D^(β+1) + λ·6N = 0

Resolvendo: D_opt ∝ N_opt, com razão D/N ≈ 20
```

**Resultado:** para treinar otimamente, usar ~20 tokens por parâmetro.

### POR QUE isso é AIC

O AIC diz: erro ≈ σ²(1 + 2k/n). Para LLMs:
- k = N (parâmetros)
- n = D (tokens)
- σ² ≈ L_∞ (entropia irredutível)

```
Custo metabólico por parâmetro = 2σ²/n = 2L_∞/D

Para que o parâmetro "pague" seu custo:
  ganho marginal do parâmetro > 2L_∞/D
  α·A/N^(α+1) > 2L_∞/D

Reorganizando: D/N > 2L_∞ · N^α / (α·A)
```

Chinchilla encontrou D/N ≈ 20 empiricamente.
AIC prevê D/N ≈ 2σ²/(dL/dN) = algo da mesma ordem.

**Chinchilla é AIC para redes neurais.** O achado de que "dados e parâmetros
devem crescer juntos" é exatamente o princípio metabólico: cada parâmetro
tem um custo em dados, e o ótimo equilibra os dois.

### O que Garimpo-Guided Training muda

Chinchilla assume busca UNIFORME (todos os parâmetros explorados igualmente).
Se o estresse GUIA a busca (nem todos os parâmetros são explorados):

```
Chinchilla: D_opt/N = constante ≈ 20
Garimpo:    D_opt/N_efetivo = constante ≈ 20

Mas N_efetivo < N (só os parâmetros que passam no limiar Garimpo).
```

Se 60% dos parâmetros são podados pelo Garimpo durante o treino:

```
N_efetivo = 0.4·N
D_necessário = 20 · 0.4·N = 8·N

Economia: 8/20 = 60% menos tokens pro mesmo resultado.
```

**Essa é a predição falsificável:** Garimpo-Guided Training de um modelo 1B
deve atingir a mesma loss com 8-12B tokens em vez dos 20B que Chinchilla prevê.

---

## 9. Mapa Unificado

Todos os critérios são formas de estimar a MESMA coisa: o erro de generalização.

```
                ERRO DE GENERALIZAÇÃO
                        │
            ┌───────────┴───────────┐
            │                       │
      Sem buscar                 Buscando
      (1 modelo)              (p candidatos)
            │                       │
    ┌───────┼───────┐       ┌──────┴──────┐
    │       │       │       │             │
   AIC    BIC    CV/LOO    RIC         PAC-Bayes
  2k/n  k·ln(n)/n  exato  2k·ln(p)/n  KL(Q||P)/2n
    │                       │             │
    │       MDL             │             │
    │    L(M)+L(D|M)        │             │
    │       │               │             │
    └───────┼───────────────┘             │
            │                             │
       METABOLISMO                   GARIMPO
     custo de MANTER            custo de ENCONTRAR
            │                             │
            └──────────┬──────────────────┘
                       │
              CUSTO TOTAL DE UM PARÂMETRO
            = manutenção + busca
            = 2σ²/n + 2σ²·ln(p)/n
            = 2σ²(1 + ln(p))/n
```

### A tabela comparativa

| Critério | Penalidade/param | Assume | Inventado | = IARA |
|----------|-----------------|--------|-----------|--------|
| AIC | 2 | modelo correto, sem busca | Akaike 1973 | Metabolismo |
| BIC | ln(n) | prior uniforme, sem busca | Schwarz 1978 | — |
| RIC | 2·ln(p) | busca entre p candidatos | Foster & George 1994 | Garimpo |
| CV | — (empírico) | nada | Stone 1974 | validação online |
| PAC-Bayes | KL(Q‖P)/n | prior P | McAllester 1999 | Garimpo generalizado |
| MDL | bits do modelo | — | Rissanen 1978 | compressão = inteligência |
| Chinchilla | D/N ≈ 20 | busca uniforme | Hoffmann 2022 | AIC para scaling |

### O que é NOSSO (contribuição IARA)

1. **Unificar** esses critérios sob um framework biológico: Metabolismo + Garimpo
   + Estresse como sistema vivo de seleção de modelo
2. **Aplicar RIC como poda neural** durante treino (não depois)
3. **Usar estresse (entropia) para reduzir p** — se o estresse diz "procure
   aqui", o espaço de busca efetivo cai e o custo Garimpo cai junto
4. **Propor treino adaptativo** onde a resolução dos dados (tokenização) também
   responde ao estresse — BRASA

### A visão de longo prazo

```
Treino padrão:  min L(θ)   sujeito a  |θ| = N fixo, D ≈ 20N tokens
                                       (Chinchilla)

Treino IARA:    min L(θ)   sujeito a  custoMet(θ) + custoGar(θ, busca) ≤ budget
                                       (cada param. paga seu custo)
```

No treino padrão, N é fixo durante o treino todo. No treino IARA, N_efetivo
encolhe conforme o Garimpo poda parâmetros que não pagam seu custo.

---

## Referências

| Paper | Autor(es) | Ano | Contribuição |
|-------|-----------|-----|-------------|
| "Information Theory and ML" | Akaike | 1973 | AIC = penalidade 2k |
| "Estimating Dimension of a Model" | Schwarz | 1978 | BIC = penalidade k·ln(n) |
| "Risk Inflation Criterion" | Foster & George | 1994 | RIC = penalidade 2k·ln(p) |
| "Cross-Validatory Choice..." | Stone | 1974/1977 | CV ≈ AIC assintoticamente |
| "Some PAC-Bayesian Theorems" | McAllester | 1999 | PAC-Bayes bound |
| "Modeling by Shortest Data Description" | Rissanen | 1978 | MDL = compressão |
| "Scaling Laws for Neural LMs" | Kaplan et al. | 2020 | L ∝ N^-α + D^-β |
| "Training Compute-Optimal LLMs" | Hoffmann et al. | 2022 | Chinchilla: D/N ≈ 20 |
| "Deflated Sharpe Ratio" | Bailey & López de Prado | 2014 | Garimpo em finanças |
| "Ideal Spatial Adaptation" | Donoho & Johnstone | 1994 | Threshold σ√(2·ln·n) |
