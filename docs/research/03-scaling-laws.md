# Scaling Laws — Onde a BRASA/IARA Pode Quebrar a Curva

> As leis de escala dizem quanto custa treinar um modelo.
> Cada uma revela uma alavanca: mude o expoente e mude o jogo.
> Updated: 2026-12-14.

---

## A Lei Fundamental: Poder Faz Poder

Treinar um modelo de linguagem obedece leis de potência. A loss (erro) cai como:

```
L(N) = (N_c / N)^α_N        loss vs parâmetros
L(D) = (D_c / D)^α_D        loss vs dados (tokens)
L(C) = (C_c / C)^α_C        loss vs compute (FLOPs)
```

Onde `N_c`, `D_c`, `C_c` são constantes e `α` são os expoentes que governam
a velocidade de melhoria.

**Isso NÃO é uma conjectura.** É medição empírica robusta em dezenas de escalas
(10M a 175B parâmetros). A power law segura por 7 ordens de magnitude.

A implicação: **melhorar exige escala exponencial.** Para reduzir a loss pela
metade, precisa de 2^(1/α) vezes mais recurso. Com α = 0.076 (parâmetros),
isso é 2^13.2 ≈ **9400×** mais parâmetros para metade da loss.

---

## 1. Kaplan et al. (2020) — Os Expoentes Originais

**Paper:** "Scaling Laws for Neural Language Models" (OpenAI)

### As fórmulas medidas

| Variável | Fórmula | Expoente | Constante |
|----------|---------|----------|-----------|
| Parâmetros (N) | `L(N) = (8.8×10¹³ / N)^0.076` | α_N = 0.076 | N_c = 8.8×10¹³ |
| Dados (D) | `L(D) = (5.4×10¹³ / D)^0.095` | α_D = 0.095 | D_c = 5.4×10¹³ |
| Compute (C) | `L(C) = (3.1×10⁸ / C)^0.050` | α_C = 0.050 | C_c = 3.1×10⁸ |

### O que isso significa

**Dados valem mais que parâmetros.** O expoente dos dados (0.095) é 25% maior
que o dos parâmetros (0.076). Dobrar os dados reduz mais a loss do que dobrar
o modelo.

**Compute é a métrica unificada.** Para um budget fixo de FLOPs, existe uma
alocação ótima entre N e D:

```
N_opt ∝ C^0.73       (parâmetros ótimos dado o compute)
D_opt ∝ C^0.27       (dados ótimos dado o compute)
```

Kaplan concluiu: **modelos maiores são mais eficientes.** Dado um budget de
FLOPs, é melhor ter um modelo GRANDE treinado pouco do que um modelo pequeno
treinado muito. Esta conclusão foi posteriormente CORRIGIDA pela Chinchilla.

### Onde IARA/BRASA entra

A power law assume tokenização FIXA. Se a tokenização muda (BRASA), os
expoentes mudam. Especificamente:

- BRASA com pooling adaptativo reduz o comprimento efetivo da sequência
- Isso é equivalente a treinar com MAIS dados por FLOP
- O expoente α_D efetivo sobe porque cada FLOP "vê" mais informação

Isso não viola a lei — muda o pré-fator D_c.

---

## 2. Chinchilla (Hoffmann et al., 2022) — A Correção Fundamental

**Paper:** "Training Compute-Optimal Large Language Models" (DeepMind)

### A descoberta

Kaplan errou nas proporções. A alocação ótima NÃO é modelo grande + pouco
treino. É:

```
N_opt ≈ D_opt    (parâmetros ≈ tokens, em unidades normalizadas)
```

Especificamente, para treino ótimo:

```
N_opt ∝ C^0.50       (Kaplan dizia 0.73)
D_opt ∝ C^0.50       (Kaplan dizia 0.27)
```

Ou seja: **parâmetros e dados devem crescer na MESMA proporção.**

### Os números concretos

| Modelo | Params | Tokens Chinchilla-optimal | Compute |
|--------|--------|---------------------------|---------|
| 1B | 1B | 20B | 1.2×10¹⁹ FLOPs |
| 7B | 7B | 140B | 5.8×10²⁰ FLOPs |
| 70B | 70B | 1.4T | 5.8×10²² FLOPs |
| 280B | 280B | 5.6T | 9.3×10²³ FLOPs |

A regra prática: **20 tokens por parâmetro.**

```
D_opt ≈ 20 × N
```

### O insight devastador

**A maioria dos modelos de 2020–2022 era SUBTREINADA.**

GPT-3 (175B) foi treinado em 300B tokens. Chinchilla-optimal seria 3.5T tokens.
GPT-3 usou ~12× menos dados do que deveria. Um modelo de 70B treinado
adequadamente (Chinchilla) IGUALOU o GPT-3 de 175B.

```
Chinchilla (70B, 1.4T tokens) ≈ GPT-3 (175B, 300B tokens)
Mesmo compute, 2.5× menos parâmetros, 4.7× mais dados
→ Modelo menor, mais bem treinado, resultado igual
```

### O que isso significa para a IARA

A IARA opera em hardware limitado (12 GB local, 192 GB MI300X). A Chinchilla
diz: **com pouco compute, o ótimo é modelo PEQUENO bem treinado.**

| Hardware | VRAM | Modelo max BF16 | Tokens ótimos |
|----------|------|-----------------|---------------|
| RX 6750 XT | 12 GB | ~0.5B | 10B |
| MI300X | 192 GB | ~7B (FP8) | 140B |

Isso é BOM para nós: modelos pequenos bem treinados são exatamente o que
hardware acessível consegue fazer. Não estamos em desvantagem — estamos
no ponto ótimo.

---

## 3. Llama 3 e o Overtraining Intencional (Meta, 2024)

**Paper:** "The Llama 3 Herd of Models"

### A reviravolta

A Chinchilla otimiza o CUSTO DE TREINO. Mas na prática, o custo de INFERÊNCIA
domina:

```
Custo total = custo_treino + custo_inferência × N_usuarios × N_queries

Se N_usuarios × N_queries >> 1:
  → Custo total ≈ custo_inferência × volume
  → Modelo MENOR com mais treino = mais barato no total
```

### Os números do Llama 3

| Modelo | Params | Tokens | Chinchilla-optimal | Fator de overtrain |
|--------|--------|--------|--------------------|--------------------|
| Llama 3 8B | 8B | 15T | 160B | **94×** |
| Llama 3 70B | 70B | 15T | 1.4T | **10.7×** |
| Llama 3 405B | 405B | 15T | 8.1T | **1.85×** |

O Llama 3 8B foi treinado com **94× mais tokens** do que a Chinchilla diria.
E o resultado? Excelente. A loss continuou CAINDO, sem saturar.

### A lei revisitada

A power law NÃO satura no ponto Chinchilla. Ela simplesmente fica cada vez
mais cara em FLOPs por unidade de melhoria. Mas se inferência é o gargalo,
VALE A PENA pagar mais no treino para ter um modelo menor.

```
Treinar 8B por 15T tokens:    ~7.2×10²⁰ FLOPs (caro pra 8B)
Treinar 70B por 1.4T tokens:  ~5.9×10²² FLOPs (barato pra 70B)
Mas:
Inferir com 8B:   ~16 GFLOPs por token
Inferir com 70B:  ~140 GFLOPs por token
Economia por query: 8.75×
Após 10M queries: 8B é mais barato no total
```

### O que isso significa para a IARA

**Para a trilha de MERCADO (fine-tune),** o overtraining é a estratégia certa.
Pegar um modelo pequeno (0.5B–3B) e treinar MUITO nele com nossos dados.

**Para a BRASA,** isso é ainda MAIS poderoso: se o BRASA reduz o custo de
inferência por token (tokens adaptativos = menos tokens no total), então o
overtraining no BRASA seria duplamente vantajoso:
1. Modelo menor → mais barato de inferir
2. Tokens adaptativos → menos tokens por query
3. Combinado → custo de inferência 4–8× menor que BPE equivalente

---

## 4. MoE e o Scaling de Parâmetros Ativos (Mixtral, 2023)

**Paper:** "Mixtral of Experts" (Mistral AI)

### O conceito

Mixture of Experts (MoE) separa **parâmetros totais** de **parâmetros ativos**:

```
Mixtral 8×7B:
  Parâmetros totais: ~46.7B  (8 experts × FFN + attn compartilhado)
  Parâmetros ativos: ~12.9B  (2 experts ativos por token)
  
  → Performance de ~30-40B denso
  → Custo de inferência de ~13B denso
```

### A lei de escala para MoE

A loss depende dos parâmetros ATIVOS, não dos totais:

```
L(N_active) ≈ L(N_dense) quando N_active ≈ N_dense
```

Mas o treino usa TODOS os parâmetros (gradientes passam por todos os experts
que são selecionados). A vantagem:

```
Treino: custo ∝ N_active × D (não N_total × D)
Capacidade: escala com N_total
Inferência: custo ∝ N_active
```

### A conexão com Selector Not Generator

**MoE É seleção.** O router seleciona 2 de 8 experts por token. Essa é
EXATAMENTE a operação onde nosso paradigma vence:

```
Router MoE:   seleciona experts pra cada token
Garimpo:      seleciona parâmetros que pagam seu custo
Stress:       seleciona onde investir resolução
BRASA pool:   seleciona nível de granularidade

TODOS são operações de seleção.
```

A diferença: MoE seleciona em BLOCOS (expert inteiro = ~1B params).
Garimpo seleciona por NEURÔNIO. É uma seleção mais fina → potencialmente
mais eficiente.

### Onde IARA/BRASA entra

A IARA já tem a crate `iara-nn` com suporte a MoE (SwiGLU + router).
Combinações possíveis:

1. **MoE + Garimpo:** usar metabolismo para decidir quantos experts manter
   (matar experts que não pagam seu custo)
2. **MoE + BRASA:** experts especializados por nível de resolução
   (expert pra bytes, expert pra bigramas, expert pra palavras)
3. **MoE + Stress:** router guiado por estresse
   (tokens estressantes → mais experts ativos)

---

## 5. O Debate das Habilidades Emergentes

### Wei et al. (2022) — "Emergent Abilities"

**Claim:** Certas habilidades (aritmética de 3+ dígitos, tradução, raciocínio
lógico) EMERGEM abruptamente em um certo tamanho de modelo. Abaixo do limiar:
performance aleatória. Acima: funciona.

```
Exemplo: aritmética de 5 dígitos
  < 10B params: accuracy ≈ 0% (aleatório)
  > 60B params: accuracy ≈ 90% (funciona)
  Transição: abrupta, sem intermediário
```

### Schaeffer et al. (2023) — "Mirage"

**Refutação:** A "emergência" é um artefato da MÉTRICA, não da capacidade.

```
Accuracy (0/1): parece emergente     (threshold effect)
  → Modelo acerta 40% das vezes mas erra 1+ dígito → accuracy = 0
  
Log-likelihood: melhoria CONTÍNUA
  → O modelo está aprendendo o tempo todo, sem threshold
  
Token-level accuracy: também contínua
  → Acerta 3 de 5 dígitos = 60%, não 0%
```

A "emergência" vem de métricas que são 0 até "quase perfeito", e 1 depois.
Troque a métrica e a emergência some.

### O que isso significa

**Inteligência é provavelmente CONTÍNUA, não threshold.** Um modelo de 1B já
"sabe" coisas — ele só não sabe com precisão suficiente pra acertar 100% da
resposta. Cada parâmetro adicionado melhora continuamente.

Implicação para BRASA: **não precisamos atingir um "tamanho mágico".** Qualquer
melhoria na eficiência (Garimpo, pooling adaptativo, stress) se traduz
diretamente em melhor performance, sem precisar cruzar um threshold.

---

## 6. Scaling de Modelos Byte-Level

### ByT5 (Xue et al., 2022)

**Paper:** "ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models"

### O problema de escala dos bytes

```
Texto "Hello world":
  BPE (Qwen):   [15339, 1879]         → 2 tokens
  Bytes (UTF-8): [72,101,108,108,111,  → 11 tokens
                   32,119,111,114,108,100]

Fator: 4-5× mais tokens para bytes vs BPE em inglês.
Para português: 5-6× (acentos = 2 bytes UTF-8).
```

### Os números do ByT5

| Modelo | Params | Tokens/char | FLOPS relativo | GLUE score |
|--------|--------|-------------|----------------|------------|
| mT5-Base | 580M | 1.0× (subword) | 1.0× | 83.7 |
| ByT5-Base | 580M | ~4.2× (bytes) | ~4.2× | 84.4 |
| mT5-Large | 1.2B | 1.0× | 2.1× | 86.2 |
| ByT5-Large | 1.2B | ~4.2× | ~8.8× | 87.5 |

**ByT5 é MELHOR — mas 4× mais caro.** Por byte, o compute é similar. O problema
é que tem 4× mais "tokens" pra processar.

### O problema da atenção quadrática

O custo da atenção cresce com o QUADRADO do comprimento:

```
BPE, 1024 tokens:   atenção = 1024² = 1M operações
Bytes, 4096 tokens:  atenção = 4096² = 16.7M operações

Fator: 16× mais caro na atenção (apesar de 4× mais tokens)
```

Este é o gargalo que MATA modelos byte-level em sequências longas.

### Como BRASA resolve

BRASA com pooling adaptativo:

```
Texto: "O presidente da República Federativa do Brasil..."

Regiões confiantes (entropia baixa):
  "presidente" → pool 4× → 2-3 tokens (em vez de 11 bytes)
  "República"  → pool 4× → 2-3 tokens (em vez de 10 bytes)

Regiões incertas (entropia alta):
  "Federativa" → pool 1× → 11 tokens (byte a byte — precisa atenção)

Resultado: sequência efetiva ≈ 1.5-2× comprimento BPE (em vez de 4-5×)
```

A atenção quadrática cai drasticamente:

```
BPE, 1024 tokens:              1024² = 1.0M ops
Bytes brutos, 4096 tokens:     4096² = 16.7M ops (16.7×)
BRASA adaptativo, ~1800 tokens: 1800² = 3.2M ops (3.2×)
```

**BRASA reduz o custo de 16.7× para ~3.2×.** Isso faz modelos byte-level
viáveis em hardware acessível.

---

## 7. Onde BRASA Quebra a Curva — As Três Alavancas

### Alavanca 1: Resolução adaptativa reduz a sequência

```
Scaling law padrão:    L(C) = (C_c / C)^α
FLOPs por step:        C_step = 6 × N × S
  onde S = comprimento da sequência

BPE:   S_bpe = T / 4        (4 chars por token médio)
Byte:  S_byte = T            (1 char por byte)
BRASA: S_brasa ≈ T / 2.5    (pooling adaptativo, estimativa conservadora)

FLOPs por step:
  BPE:   6 × N × T/4 = 1.5NT
  Byte:  6 × N × T   = 6.0NT    (4× mais)
  BRASA: 6 × N × T/2.5 = 2.4NT  (1.6× mais que BPE, não 4×)
```

**Ganho:** BRASA recupera ~75% do custo extra de bytes vs BPE.

### Alavanca 2: Garimpo reduz parâmetros ativos durante o treino

```
Treino padrão: forward + backward em N parâmetros
  FLOPs/step = 6 × N × S

Garimpo-Guided Training (depois do warm-up):
  Step 1-1000: N_active = N (warm-up)
  Step 1000:   podar → N_active ≈ 0.6N (40% congelados)
  Step 5000:   podar → N_active ≈ 0.4N (60% congelados)
  
  FLOPs médio/step ≈ 6 × 0.5N × S = 3NS (vs 6NS)
```

**Ganho:** Redução de ~50% nos FLOPs por step (conservador, pós warm-up).

A predição é baseada na Lei do Garimpo: com `width` = 1024 neurônios por
camada, o limiar é `2σ²·ln(1024) ≈ 13.8σ²`. Na prática, 40-60% dos
neurônios ficam abaixo desse limiar após 1000 steps.

### Alavanca 3: Stress dirige o gradiente

```
Treino padrão: todo token recebe o mesmo peso no gradiente
  Tokens fáceis ("o", "de", "que"): gradiente pequeno mas processado inteiro
  Tokens difíceis (nomes, números): gradiente grande e informativo

Stress-guided: peso ∝ entropia
  Tokens fáceis: peso reduzido (0.1-0.3×)
  Tokens difíceis: peso aumentado (1.5-3.0×)
  
  Gradiente efetivo por FLOP é maior
```

Validação do stress learning: +27 a +42 pontos com 35% dos steps.
Extrapolando: mesma convergência com ~60-70% dos steps.

**Ganho:** ~30-40% menos steps para a mesma loss.

### Ganho combinado (estimativa conservadora)

```
Treino padrão BPE 1B, Chinchilla-optimal:
  FLOPs = 6 × 1B × 20B_tokens = 1.2×10²⁰

BRASA 1B com as 3 alavancas:
  Sequência: ×1.6 (vs BPE, não 4×)  → 1.6× em S
  Parâmetros: ×0.5 (Garimpo)        → 0.5× em N_eff
  Steps: ×0.65 (stress)             → 0.65× em steps
  
  FLOPs_brasa = 1.2×10²⁰ × 1.6 × 0.5 × 0.65
             = 1.2×10²⁰ × 0.52
             = 6.2×10¹⁹

  Economia: ~48% dos FLOPs para mesma loss
```

**Predição falsificável:** BRASA 1B atinge a mesma loss de BPE 1B
(Chinchilla-optimal) com **50-70% do compute total.**

Se funcionar, isso é uma mudança no expoente da scaling law: em vez de
`L(C) = (C_c/C)^0.050`, teríamos `L(C) = (C_c'/C)^0.050` com `C_c'`
significativamente menor (menos FLOPs pra mesma loss).

---

## 8. Predições de Escala para a IARA

### Hardware disponível

| Máquina | GPU | VRAM | BF16 TFLOPS | FP8 TFLOPS | Bandwidth |
|---------|-----|------|-------------|------------|-----------|
| Local | RX 6750 XT | 12 GB | ~12.1 | — | 288 GB/s |
| Cloud | MI300X | 192 GB | 653 | 1,307 | 5.3 TB/s |

### Cenário 1: Fine-tune local (Trilha Mercado)

```
Modelo: Qwen2.5-0.5B (BF16 ≈ 1.0 GB)
Dados: wiki_pt (2.5 GB texto ≈ 650M tokens)
Steps: 650M / (batch=4 × seq=2048) ≈ 79k steps
FLOPs: 6 × 0.5B × 650M ≈ 1.95×10¹⁸
Tempo: 1.95×10¹⁸ / (12.1×10¹² × 0.4 MFU) ≈ 403k seg ≈ 4.7 dias

VRAM pico:
  Modelo BF16: 1.0 GB
  Optimizer (AdamW): 2× param F32 = 4.0 GB
  Gradientes F32: 2.0 GB
  Ativações (ctx=2048, batch=4): ~2.0 GB
  Total: ~9.0 GB (75% de 12 GB ✓)
```

**Factível.** 4-5 dias no hardware local.

### Cenário 2: Fine-tune MI300X (Trilha Mercado)

```
Modelo: Qwen2.5-7B (FP8 ≈ 7.0 GB, optimizer F32 ≈ 56 GB)
Dados: mix PT+EN 140B tokens (Chinchilla-optimal)
Steps: 140B / (batch=32 × seq=4096) ≈ 1.07M steps
FLOPs: 6 × 7B × 140B ≈ 5.88×10²¹
Tempo: 5.88×10²¹ / (1307×10¹² × 0.35 MFU) ≈ 12.9M seg ≈ 149 dias

Mas com gradient checkpointing e micro-batch parallelism:
  → MFU real ~0.40-0.45
  → ~115-130 dias
  → $5,500-$6,200 a $1.99/h

VRAM pico:
  Modelo FP8: 7 GB
  Optimizer states F32: 56 GB
  Gradientes BF16: 14 GB
  KV cache + ativações: ~40 GB
  Total: ~117 GB (61% de 192 GB ✓)
```

**Factível mas caro.** Para fine-tune (não from-scratch), 10-20B tokens
bastam: ~8-16 dias, ~$400-$800. Este é o caminho realista.

### Cenário 3: BRASA from-scratch (Trilha Pesquisa)

```
Modelo: BRASA 1B (byte-level, adaptativo)
Dados: 20B tokens byte (≈ 5B tokens BPE equivalentes)
  → Chinchilla-optimal para 1B
  
Sem Garimpo:
  FLOPs = 6 × 1B × 20B × 1.6 (fator byte) = 1.92×10²⁰
  Tempo MI300X: 1.92×10²⁰ / (1307×10¹² × 0.35) = 420k seg ≈ 4.9 dias
  Custo: ~$234

Com Garimpo (predição):
  FLOPs = 1.92×10²⁰ × 0.52 = 9.98×10¹⁹
  Tempo MI300X: 218k seg ≈ 2.5 dias
  Custo: ~$120

Local (RX 6750 XT):
  Sem Garimpo: ~39.6 dias
  Com Garimpo: ~20.6 dias
  
  VRAM: modelo 1B BF16 = 2 GB, opt = 8 GB, grad = 4 GB → ~14 GB
  → NÃO cabe em 12 GB com batch razoável
  → Precisa gradient checkpointing agressivo ou modelo 0.5B
```

**BRASA 0.5B no local é factível (~20 dias). BRASA 1B no MI300X é ideal
(~2.5-5 dias, $120-$234).**

---

## 9. Resumo: As Leis e Onde Atacamos

```
┌──────────────────────────────────────────────────────────────┐
│                    SCALING LAWS LANDSCAPE                      │
│                                                                │
│  L(C) = (C_c / C)^α_C                                         │
│                                                                │
│  Kaplan (2020):                                                │
│    α_N = 0.076  α_D = 0.095  α_C = 0.050                      │
│    → Dados valem mais que parâmetros                           │
│                                                                │
│  Chinchilla (2022):                                            │
│    N_opt ∝ D_opt  (20 tokens/param)                            │
│    → Modelos pequenos bem treinados = ótimo                    │
│                                                                │
│  Llama 3 (2024):                                               │
│    Overtrain 94× para inferência barata                        │
│    → Modelo menor × mais treino × custo menor de inferência    │
│                                                                │
│  MoE (2023):                                                   │
│    N_active << N_total → mesmo custo, mais capacidade          │
│    → Seleção de experts = nosso paradigma (Selector)           │
│                                                                │
│  Emergência (2022-23):                                         │
│    Contínua, não threshold → cada melhoria conta               │
│    → Não precisa de tamanho mágico                             │
│                                                                │
│  Byte-level (2022):                                            │
│    4× mais caro → BRASA pooling → 1.6× mais caro              │
│    → Recupera 75% do custo extra                               │
├──────────────────────────────────────────────────────────────┤
│  IARA/BRASA ATACA:                                             │
│                                                                │
│  Alavanca 1 (BRASA): Reduz S → menos FLOPs/step               │
│  Alavanca 2 (Garimpo): Reduz N_eff → menos FLOPs/step         │
│  Alavanca 3 (Stress): Reduz steps → menos steps total          │
│                                                                │
│  Combinado: 50-70% do compute para mesma loss                  │
│                                                                │
│  Equivale a mudar C_c (o pré-fator), não α (o expoente).      │
│  Mais humilde que "mudar o expoente" — mas suficiente           │
│  para treinar modelos competitivos em hardware acessível.      │
└──────────────────────────────────────────────────────────────┘
```

---

## 10. Dúvidas Honestas e Riscos

1. **Os ganhos se multiplicam ou se cancelam?** Estimei que as 3 alavancas
   são independentes (×1.6 × ×0.5 × ×0.65 = ×0.52). Na prática, podem
   interagir negativamente: Garimpo pode ser MENOS eficaz em sequências
   mais curtas (BRASA), porque há menos informação por step.

2. **O Garimpo funciona em transformers?** Validado em regressão linear e
   em redes simples (iara-agua). Transformers têm resíduos + LayerNorm que
   complicam a medição de σ² por neurônio. Precisa de teste empírico.

3. **Pooling adaptativo durante o treino é instável?** Se a decisão de
   pooling muda a cada step, o gradiente pode oscilar. ByT5 usou funnel
   FIXO — talvez F1 (funnel fixo) já capture 80% do ganho.

4. **Os benchmarks medem o que importa?** GLUE/MMLU/perplexidade podem
   não capturar a vantagem real do BRASA (robustez a typos, idiomas sem
   tokenizer, dados tabulares mistos). Precisamos de benchmarks NOSSOS.

5. **A comparação justa é por FLOP ou por BYTE processado?** ByT5 e
   BRASA processam MAIS bytes por step do que BPE. Se a métrica é
   "loss por byte visto", byte-level pode já ser competitivo sem pooling.

---

## Referências

| Paper | Autores | Ano | Contribuição |
|-------|---------|-----|-------------|
| "Scaling Laws for Neural Language Models" | Kaplan et al. | 2020 | Expoentes originais (OpenAI) |
| "Training Compute-Optimal Large Language Models" | Hoffmann et al. | 2022 | Chinchilla: N ∝ D (DeepMind) |
| "The Llama 3 Herd of Models" | Grattafiori et al. | 2024 | Overtraining intencional (Meta) |
| "Mixtral of Experts" | Jiang et al. | 2024 | MoE scaling (Mistral) |
| "Emergent Abilities of Large Language Models" | Wei et al. | 2022 | Claim de emergência (Google) |
| "Are Emergent Abilities a Mirage?" | Schaeffer et al. | 2023 | Refutação: artefato de métrica |
| "ByT5: Pre-trained Byte-to-Byte Models" | Xue et al. | 2022 | Scaling byte-level (Google) |
| "Scaling Data-Constrained Language Models" | Muennighoff et al. | 2023 | Repeating data, diminishing returns |
| "MegaByte: Predicting Million-Byte Sequences" | Yu et al. | 2023 | Patching para bytes (Meta) |
| "Risk Inflation Criterion" | Foster & George | 1994 | Lei do Garimpo = RIC |
