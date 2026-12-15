# Sparsity & Selection — Por que Selecionar é Mais Barato que Gerar

> Do Lottery Ticket ao Selector not Generator: a literatura prova que a
> inteligência mora numa sub-rede esparsa. O problema é ACHAR essa sub-rede.
> Nossas ferramentas (Garimpo, Estresse, Metabolismo) atacam exatamente esse custo.
> Updated: 2026-12-14.

---

## A Pergunta que Move Este Documento

Um modelo de 100B de parâmetros funciona. Mas dentro dele existe uma sub-rede
de ~5B que faz o mesmo trabalho. A diferença entre treinar 100B e treinar 5B
direto é o CUSTO DE BUSCA: precisamos dos 100B para DESCOBRIR quais 5B importam.

**Se conseguirmos reduzir esse custo de busca, treinamos inteligência mais barato.**

Esse documento mapeia tudo o que a literatura já provou sobre sparsity, pruning,
routing e seleção — e onde nossas ferramentas entram.

---

## 1. Lottery Ticket Hypothesis — A Prova de que a Sub-rede Existe

### O paper original

**Frankle & Carlin, 2018** — "The Lottery Ticket Hypothesis: Finding Sparse,
Trainable Networks."

**Mecanismo:** Dentro de um modelo denso inicializado aleatoriamente, existe
uma sub-rede (o "bilhete premiado") que, quando treinada ISOLADAMENTE com os
mesmos pesos iniciais, alcança a mesma acurácia do modelo completo.

**Números publicados:**
- Redes fully connected: 10-20% dos pesos bastam (80-90% poda)
- Conv nets (VGG, ResNet): 3-15% dos pesos bastam
- O método: treina completo → poda por magnitude → reinicializa com pesos
  ORIGINAIS → retreina só a sub-rede → mesma acurácia

```
Modelo denso: 100% dos pesos → acurácia X
Sub-rede esparsa: 10% dos pesos → mesma acurácia X
MAS: precisou treinar os 100% primeiro para ENCONTRAR os 10%
```

### Scaling: bilhetes sem treinar

**Ramanujan et al., 2020** — "What's Hidden in a Randomly Weighted Neural Network?"

Resultado ainda mais forte: em modelos grandes o suficiente, existe uma sub-rede
que já funciona BEM SEM TREINO NENHUM — só seleção dos pesos certos dentro da
inicialização aleatória.

**Números:** No ResNet-50 com inicialização aleatória, encontraram sub-redes
com ~80% da acurácia do modelo treinado. Sem um único passo de gradiente.

**Implicação:** A inicialização aleatória de um modelo grande CONTÉM soluções.
O treino é uma forma cara de busca.

### O que significa para nós

O Lottery Ticket prova que a sub-rede existe. Ramanujan prova que ela existe
até antes de treinar. Mas os dois métodos usam TREINO + PODA DEPOIS para
encontrá-la. O custo está na busca.

**Conexão com a Lei do Garimpo:** Buscar entre M candidatos custa `2σ²·ln(M)`.
Num modelo de 100B parâmetros, o M é astronômico. É por isso que custa caro.

---

## 2. Pruning — Mapa do Território

Pruning é o campo que tenta encontrar a sub-rede premiada DEPOIS do treino.
Cada método é uma heurística diferente para decidir o que cortar.

### Magnitude Pruning (a baseline)

**Han et al., 2015** — "Learning both Weights and Connections for Efficient
Neural Networks."

Mecanismo: treina completo, remove os pesos com menor valor absoluto.
Simples, funciona razoavelmente, e é o baseline que todo mundo bate.

**Números:** 9× compressão em AlexNet, 13× em VGG-16, sem perda de acurácia
significativa.

Problema: magnitude não mede IMPORTÂNCIA. Um peso pequeno numa posição
crítica vale mais que um peso grande redundante.

### Movement Pruning

**Sanh et al., 2020** — "Movement Pruning: Adaptive Sparsity during Fine-Tuning."

Mecanismo: em vez de olhar o valor absoluto do peso, olha a MUDANÇA durante
o fine-tuning. Pesos que se movem pouco durante o treino são removidos.

**Números:** Em fine-tuning de BERT, movement pruning supera magnitude pruning
em todos os níveis de sparsity. Com 97% de poda, retém 95% da performance
(magnitude retém 85%).

Insight: o que importa não é o tamanho do peso, é se o treino está USANDO ele.
Pesos que não se movem são metabolicamente inativos — nosso vocabulário.

### Wanda — Structured Pruning at Scale

**Sun et al., 2023** — "A Simple and Effective Pruning Approach for Large
Language Models."

Mecanismo: poda por magnitude × ativação. Não olha só o peso — olha peso
VEZES a ativação média que passa por ele. Remove sem retreino.

**Números:**
- LLaMA-7B com 50% de poda: **1.19× perplexity** (quase sem degradação)
- LLaMA-13B com 50% de poda: 1.15× perplexity
- Sem retreino — single-pass, leva segundos
- Supera magnitude pruning em todos os tamanhos

Insight: ativação × peso é uma medida empírica de "quanto este peso contribui".
É uma heurística. Nós temos uma medida TEÓRICA: o custo metabólico.

### Nossa Poda Metabólica

**lei_garimpo.py test C** — Poda por limiar metabólico `2σ²·ln(width)`.

Mecanismo: o neurônio paga um custo metabólico proporcional a `2σ²·ln(M)`
(Lei do Garimpo, onde M = largura da camada). Se a contribuição do neurônio
(variância explicada) não excede esse custo, ele é removido.

**Números:** Supera magnitude pruning 6/6 em todos os cenários testados.

```
Comparação no test C (lei_garimpo.py):
  
  Magnitude pruning:    remove os menores pesos → perde informação
  Metabolic pruning:    remove os que não PAGAM seu custo → mantém informação
  
  Resultado: metabolic 6/6 ✅ vs magnitude
```

**Diferença fundamental:** magnitude é heurística ("pequeno = inútil").
Metabolismo é derivado matematicamente ("não paga custo = inútil").

**Conexão IARA:** implementar como critério de poda DURANTE treino
(Garimpo-Guided Training), não após.

---

## 3. Mixture of Experts — Routing É Seleção

### O que é MoE

Mixture of Experts divide a rede em N "especialistas" paralelos. Para cada
token, um ROUTER (gate) seleciona os top-k especialistas que processam aquele
token. Os demais ficam inativos.

```
Input token → Router → top-2 de 8 experts → soma ponderada → output

Cada token usa 2/8 = 25% dos parâmetros.
Modelo total: 8× maior, custo por token: ~2×
```

### GShard

**Lepikhin et al., 2020** — Google. 600B MoE com top-2 de 2048 experts.

Resultado: performance de um modelo 600B com custo computacional de um modelo
denso ~20×menor. A chave: cada token usa só 2 experts.

### Switch Transformer

**Fedus et al., 2021** — Google. Simplificou: top-1 routing (um expert por
token). Escala para 1.6T parâmetros.

**Números:** 7× speedup vs T5-Base com mesma compute. Treino 4× mais rápido
que T5-XXL para mesma qualidade.

### Mixtral 8×7B

**Mistral AI, 2024.** 8 experts de 7B, top-2 routing. Performance de Llama-2
70B com custo de ~13B.

### A insight: routing = seleção natural

O que o router faz? SELECIONA quais experts processam cada input. É exatamente
a mesma operação que a seleção natural faz com organismos: quem sobrevive
(processa) e quem morre (fica inativo).

**Expert dropout e load balancing:**
- Experts que nunca são selecionados = metabolicamente mortos
- Load balancing loss = pressão metabólica para manter experts vivos
- Se um expert não é usado, ele custa (memória) sem contribuir = custo sem
  variância explicada = exatamente o que o Metabolismo mede

**Conexão com nossas leis:**
- Router = Selector (nosso paradigma: SELECIONAR entre candidatos)
- Load balance loss ≈ pressão metabólica
- Expert inativo = neurônio que não paga `2σ²·ln(M)`
- Estresse poderia GUIAR o routing: tokens de alto estresse → mais experts,
  tokens confiantes → menos experts (adaptive computation)

---

## 4. Sparse Attention — Seleção no Nível dos Tokens

### O problema

Self-attention padrão: cada token atende a TODOS os outros. Custo: O(n²)
em sequência de comprimento n. Para n = 128k tokens, é proibitivo.

### Tipos de sparsidade em attention

| Tipo | Quem atende a quem | Paper |
|------|-------------------|-------|
| **Local/Sliding window** | Cada token atende a ±k vizinhos | Beltagy et al 2020, Mistral |
| **Dilated** | Atende a posições com gap fixo (1, 2, 4, 8...) | Longformer |
| **Global tokens** | Alguns tokens (CLS, etc.) atendem a todos | BigBird |
| **Random** | Subconjunto aleatório de pares | BigBird |
| **Learned** | Modelo aprende quais pares importam | Reformer, Routing Transformer |

### BigBird

**Zaheer et al., 2020** — Google. Combina local + global + random.

**Números:** O(n) em vez de O(n²). Desempenho próximo ao full attention em
vários benchmarks com sequências longas (até 4096 tokens na época).

### FlashAttention vs Sparse Attention

**Dao et al., 2022** — FlashAttention.

FlashAttention NÃO é sparse attention. Ele computa a mesma atenção EXATA,
mas otimiza a leitura/escrita de memória (tiling, sem materializar a matriz
N×N). É otimização de IO, não de matemática.

```
Full attention:     O(n²) math, O(n²) memory    → FlashAttention: O(n²) math, O(n) memory
Sparse attention:   O(n·k) math, O(n·k) memory  → math E memory menores
```

**Para a IARA:** FlashAttention é o próximo kernel a implementar (Tier 2).
Sparse attention é uma direção de pesquisa para contextos muito longos.

### Conexão com estresse

A insight que falta na sparse attention da literatura: quais tokens devem
atender a quais? Hoje as heurísticas são fixas (local, dilated, random) ou
aprendidas (router). Nenhuma usa ESTRESSE.

**Proposta:** tokens com alta entropia (estresssados) deveriam atender a
MAIS posições (precise mais contexto para resolver a incerteza). Tokens
confiantes poderiam usar atenção mais esparsa (já sabem o que fazer).

```
Estresse alto (S > threshold):  full attention → gasta mais, resolve incerteza
Estresse baixo (S < threshold): sparse attention → economiza sem perder
```

Isso é adaptive computation via estresse. Similar ao que Universal Transformer
(Dehghani et al., 2018) faz com número variável de camadas, mas aplicado à
densidade da atenção.

---

## 5. Selector not Generator — Nossa Tese Validada

### A auditoria cross-projeto (2026-07-10)

Revisamos todos os projetos do ecossistema IARA e classificamos cada resultado
como SELEÇÃO ou GERAÇÃO.

### Vitórias em seleção/routing/emergência

| Projeto | Tarefa | Resultado |
|---------|--------|-----------|
| iara-agua | Denoising | 737/737 seres emergem sem hyperparameters ✅ |
| lei_garimpo.py test C | Pruning metabólico | Supera magnitude 6/6 ✅ |
| Universe | Polyglot router | +5.5 dB, rotas emergem sem treino ✅ |
| Universe | Surviving subnetworks | Domínios emergem como máscaras ✅ |
| iara-agua | Water-recall | 100% vs trivial 3% ✅ |
| SD+swarm | Inpainting selection | +0.8 a +4.3 dB sobre SD base ✅ |

### Derrotas em geração/compressão

| Projeto | Tarefa | Resultado |
|---------|--------|-----------|
| iara-agua | Compressão | JPEG vence 5-18× ❌ |
| bytebrain | Pruning-perplexity | Wanda 1.19× vs nosso 1.60× ❌ |
| Universe | Hormone economy vs SGD | 3.32 vs 3.33 (empate) ❌ |
| bytebrain | Byte-LM coherence | Teto de qualidade ❌ |

### O padrão

```
Seleção:   dado um CONJUNTO de candidatos, escolher os melhores
           → nosso paradigma vence (provado em 6+ projetos)

Geração:   criar conteúdo NOVO a partir de um modelo
           → transformer/SGD vence (provado em 4+ projetos)

Combinação: gerador (transformer) + seletor (nossas leis) POR CIMA
            → supera o gerador sozinho (SD + swarm: +0.8 a +4.3 dB)
```

### O insight de 2026-07-21

> "O sistema-envelope (selector + memory + frozen generator) SUPERA um
> frozen generator sozinho em benchmarks não-estacionários, robustos e
> sem hyperparâmetros."

Validado empiricamente com Stable Diffusion inpainting: a seleção por enxame
sobre candidatos do SD supera o SD base usando APENAS dados observáveis.

### Implicação para a IARA engine

**Não tentamos substituir o transformer.** O transformer É o gerador.

**Nós adicionamos a camada de seleção POR CIMA:**
- Garimpo-Guided Training: seleciona quais pesos manter durante treino
- Estresse: seleciona onde investir compute (atenção, resolução)
- MoE routing: seleciona quais experts ativam (futuro)
- Poda metabólica: seleciona quais neurônios justificam seu custo

Cada uma dessas é uma instância do mesmo princípio: SELECIONAR é mais barato
que GERAR, quando você tem um gerador bom por baixo.

---

## 6. Neural Architecture Search — Seleção de Arquiteturas

### O que é NAS

NAS busca automaticamente a melhor arquitetura neural para uma tarefa.
É um meta-problema de SELEÇÃO: dentre bilhões de arquiteturas possíveis,
qual é a melhor?

### DARTS

**Liu et al., 2018** — Differentiable Architecture Search.

Mecanismo: define uma "supernet" com todas as operações possíveis em
cada posição. Treina pesos de seleção (alpha) junto com os pesos normais.
Depois do treino, poda as operações com alpha baixo.

**Custo:** equivalente a treinar um modelo denso ~4×. Muito mais barato que
NAS por reinforcement learning (~500× treinos), mas ainda caro.

### Conexão com Lottery Ticket

NAS e Lottery Ticket são o MESMO PROBLEMA em escalas diferentes:

| Escala | O que busca | Custo |
|--------|-------------|-------|
| Lottery Ticket | Quais PESOS manter | Treinar modelo completo |
| Pruning | Quais NEURÔNIOS manter | Treinar + podar |
| MoE routing | Quais EXPERTS usar por token | Router treinado |
| NAS | Qual ARQUITETURA usar | Treinar supernet |
| BRASA | Qual RESOLUÇÃO por posição | Estresse (proposto) |

São todos problemas de seleção com custo de busca `2σ²·ln(M)`.

### Estresse como guia para NAS

Se o estresse indica onde o modelo está incerto, ele também indica onde a
ARQUITETURA é insuficiente. Uma camada consistentemente estressada pode
precisar de mais capacidade (mais neurônios, mais atenção, MoE routing).

Isso é NAS guiado por estresse — sem treinar uma supernet, sem RL, sem
DARTS. Treina o modelo, mede onde sofre, adapta a arquitetura ali.

**Custo estimado:** 1 treino normal + medição de estresse + ajuste pontual.
Comparado a DARTS (4× treino) ou NAS clássico (500× treino), é uma
economia de 4-500×.

**Status:** proposta teórica, não implementada. Precisa de validação.

---

## 7. Sparsidade na Prática — O Plano para a IARA

### 7.1 Poda estruturada via Garimpo (curto prazo)

Não poda peso individual — poda BLOCOS (neurônios, heads de attention,
camadas inteiras). Bloco que não paga `2σ²·ln(M_bloco)` é congelado
ou removido.

```
Treino padrão:    forward(100%) → backward(100%) → update(100%)
                  Custo por step: N

Garimpo-Guided:   forward(100%) → backward(100%) → update(100%)  [warm-up, ~1000 steps]
                  → medir σ² por camada → aplicar limiar
                  forward(60%) → backward(60%) → update(60%)     [poda round 1]
                  → medir de novo
                  forward(35%) → backward(35%) → update(35%)     [poda round 2]
                  Custo total: ~40% do treino padrão
```

**Por que blocos, não pesos individuais:**
- GPU precisa de operações densas (matrizes regulares) para eficiência
- Pesos individuais esparsos → sparsity patterns irregulares → sem speedup real
- Blocos removidos = matrizes menores = speedup real no hardware

### 7.2 MoE com routing metabólico (médio prazo)

Futuro para a IARA engine: camada MoE onde o routing incorpora custo
metabólico. Experts que não pagam seu custo perdem prioridade no routing.

```
Router padrão:    score(expert_i) = W_gate · x    (linear projection)
Router metabólico: score(expert_i) = W_gate · x - λ · cost(expert_i)

onde cost(expert_i) = 2σ² · ln(N_experts) se expert_i não está contribuindo
```

Isso cria pressão seletiva: experts que não contribuem são naturalmente
desfavorecidos. Sem load balance loss artificial — a pressão metabólica
faz o trabalho.

### 7.3 Atenção adaptativa por estresse (longo prazo)

Tokens estressados (alta entropia) → atenção completa (precisa de contexto).
Tokens confiantes (baixa entropia) → atenção esparsa (sliding window basta).

```
Para cada token i:
  S_i = entropy(output_logits_i)
  
  if S_i > threshold:
    attend to ALL positions     (full attention, resolve incerteza)
  else:
    attend to ±window positions (sparse attention, economiza)
```

**Economia estimada:** se 70% dos tokens são confiantes e usam window=512
em vez de full attention sobre 4096, o custo de attention cai ~3×.

**Status:** teórico. Implementar DEPOIS do FlashAttention.

---

## 8. Síntese: O Mapa da Sparsidade

```
                     COMO ENCONTRAR A SUB-REDE CERTA
                     
  ┌──────────────────────────────────────────────────────────────┐
  │                                                               │
  │   LITERATURA                     IARA                         │
  │                                                               │
  │   Lottery Ticket ───────────── Prova que a sub-rede existe    │
  │   (precisa treinar completo)   (nosso problema: custo de      │
  │                                 busca 2σ²·ln(M))              │
  │                                                               │
  │   Magnitude pruning ────────── Heurística: "pequeno = inútil" │
  │   (baseline simples)           Nós: "não paga custo = inútil" │
  │                                                               │
  │   Movement pruning ─────────── "Sem movimento = inativo"      │
  │   (olha mudança no treino)     Similar ao nosso estresse       │
  │                                                               │
  │   Wanda ────────────────────── Magnitude × ativação           │
  │   (1.19× perplexity, 50%)     Nós: custo metabólico derivado  │
  │                                                               │
  │   MoE routing ──────────────── Seleção de experts por token   │
  │   (GShard, Switch, Mixtral)    Estresse poderia guiar routing  │
  │                                                               │
  │   Sparse attention ─────────── Seleção de pares de tokens     │
  │   (BigBird, Longformer)        Estresse indica onde ser denso  │
  │                                                               │
  │   NAS / DARTS ──────────────── Seleção de arquitetura         │
  │   (caro: 4-500× treinos)      Estresse como guia barato       │
  │                                                               │
  └──────────────────────────────────────────────────────────────┘
```

### A tese unificada

Todos os métodos acima são formas de SELEÇÃO operando em escalas diferentes:

| Escala | O que seleciona | Método atual | Custo | Proposta IARA |
|--------|----------------|--------------|-------|---------------|
| Peso | Quais pesos manter | Magnitude/Wanda | 1 treino + poda | Garimpo: `2σ²·ln(width)` durante treino |
| Neurônio | Quais neurônios ativar | Dropout/pruning | 1 treino + poda | Poda metabólica por bloco |
| Expert | Qual expert por token | Learned router | Treino do gate | Router com custo metabólico |
| Token pair | Quem atende a quem | Fixed pattern | Design manual | Estresse guia densidade |
| Resolução | Quantos bytes → token | BPE fixo | Design manual | BRASA: stress-guided pooling |
| Arquitetura | Qual rede usar | NAS/DARTS | 4-500× treinos | Estresse como sinal de NAS |

**O padrão:** em TODA escala, a seleção é um custo de busca `2σ²·ln(M)`.
Reduzir M (via estresse, via informação prévia, via estrutura) reduz o custo.

### O que JÁ foi provado vs o que é proposta

| Afirmação | Status |
|-----------|--------|
| Sub-redes esparsas funcionam | ✅ Provado (Lottery Ticket, 2018) |
| Poda metabólica supera magnitude | ✅ Provado (lei_garimpo.py test C, 6/6) |
| Selector + Generator > Generator sozinho | ✅ Provado (SD inpainting, +0.8-4.3 dB) |
| MoE routing = seleção (funciona) | ✅ Provado (Mixtral, Switch, GShard) |
| Garimpo-Guided Training economiza compute | ❌ Proposta teórica, precisa validar |
| Estresse guia routing/atenção | ❌ Proposta teórica, precisa validar |
| Estresse como NAS barato | ❌ Proposta especulativa |

### A predição falsificável deste documento

> Garimpo-Guided Training (poda estruturada por bloco durante treino, usando
> limiar `2σ²·ln(width_bloco)`) alcança a mesma loss final que treino
> padrão com 60-80% do compute total.

Se confirmar: paper + produto (o primeiro framework que usa custo metabólico
derivado matematicamente como critério de poda).

Se refutar: o limiar de regressão linear não se transfere para redes neurais
profundas (a Lei do Garimpo precisa de um fator de correção para deep nets).

---

## Referências

| Paper | Autores | Ano | Contribuição |
|-------|---------|-----|-------------|
| "The Lottery Ticket Hypothesis" | Frankle & Carlin | 2018 | Sub-redes esparsas treinadas isoladas = performance total |
| "What's Hidden in a Randomly Weighted NN" | Ramanujan et al. | 2020 | Sub-redes funcionam SEM treino em redes grandes |
| "Learning Weights and Connections" | Han et al. | 2015 | Magnitude pruning (9-13× compressão) |
| "Movement Pruning" | Sanh et al. | 2020 | Poda por mudança no fine-tuning (97% sparse, 95% perf) |
| "Wanda" | Sun et al. | 2023 | Magnitude × ativação (50% poda, 1.19× perplexity, sem retreino) |
| "GShard" | Lepikhin et al. | 2020 | 600B MoE, top-2 de 2048 experts |
| "Switch Transformers" | Fedus et al. | 2021 | Top-1 routing, 1.6T params, 7× speedup |
| "Mixtral of Experts" | Mistral AI | 2024 | 8×7B MoE, performance de 70B a custo de 13B |
| "BigBird" | Zaheer et al. | 2020 | Sparse attention O(n): local + global + random |
| "FlashAttention" | Dao et al. | 2022 | IO-aware exact attention, O(n) memory |
| "DARTS" | Liu et al. | 2018 | Differentiable NAS, 4× custo de treino |
| "Universal Transformers" | Dehghani et al. | 2018 | Adaptive computation (variable depth per token) |
| "Risk Inflation Criterion" | Foster & George | 1994 | Lei do Garimpo: busca entre M custa 2σ²·ln(M) |
| "Scaling Laws for Neural LMs" | Kaplan et al. | 2020 | Power-law scaling de loss com compute/data/params |
