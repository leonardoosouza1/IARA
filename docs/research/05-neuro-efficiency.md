# Neuro-Efficiency — O Cérebro como Blueprint de Custo Mínimo

> O que a biologia já resolveu sobre inteligência barata — e o que podemos copiar.
> Cada seção: a biologia, os números, o paralelo na IARA, e a honestidade sobre a analogia.
> Updated: 2026-12-14. Veja também: [06-our-laws-unified.md](06-our-laws-unified.md).

---

## A Pergunta Deste Documento

**O cérebro é 500.000× mais eficiente que um datacenter de IA. POR QUÊ?**

E — mais importante — quais dos truques do cérebro podemos roubar para a IARA/BRASA?

A resposta curta: **sparse activation + metabolic pruning + body-driven adaptation**.
Exatamente as três coisas que nossas leis já descrevem (Metabolismo, Garimpo, Corpo).
Essa convergência não é coincidência — é a mesma pressão termodinâmica atuando em
substratos diferentes.

---

## 1. O Orçamento Metabólico do Cérebro

### A biologia

O cérebro humano:
- **86 bilhões de neurônios** (Azevedo et al., 2009 — contagem por dissolução isotrópica)
- **~100 trilhões de sinapses** (Drachman, 2005)
- Consome **~20 Watts** — cerca de 20% do metabolismo basal do corpo
- Isso é **0.23 nanoWatts por neurônio** em média

O córtex cerebral (onde acontece o "pensamento"):
- ~20 bilhões de neurônios
- ~10W de consumo
- **0.5 nW por neurônio cortical**

### Os números comparados

```
                    Potência    Neurônios/Params    Energia por unidade
Cérebro humano:     20 W        86 × 10⁹            0.23 nW/neurônio
GPT-4 inference:    ~3-10 MW    ~1.8 × 10¹²         ~2-6 µW/param
GPT-4 training:     ~50-100 MW  ~1.8 × 10¹²         ~30-60 µW/param

Razão (inferência): ~500,000× menos eficiente que o cérebro
Razão (treino):     ~5,000,000× menos eficiente
```

Mesmo corrigindo pela diferença de substrato (elétrons vs íons), o gap é de
**ordens de magnitude**. Não é só o hardware — é a ARQUITETURA.

### O paralelo na IARA

Na IARA engine, o custo por parâmetro é dominado pela largura de banda de memória:
- RX 6750 XT: 288 GB/s, 12 GB VRAM → ~24 ns por parâmetro por acesso
- MI300X: 5.3 TB/s, 192 GB VRAM → ~1.3 ns por parâmetro por acesso

Cada parâmetro que NÃO PRECISA ser acessado economiza bandwidth. Isso é o
argumento direto de **sparse activation**: se 95% dos neurônios estão inativos
(como no cérebro), economizamos 95% da bandwidth.

### Honestidade da analogia: ★★★★☆ (forte)

O argumento termodinâmico é sólido. Ambos os sistemas (biológico e digital)
minimizam energia por operação sob restrição de orçamento. A diferença está no
substrato (analógico vs digital) e no grau de paralelismo (cérebro é massivamente
paralelo, GPU é moderadamente paralela). O gap de 500.000× é REAL, mas parte dele
é irredutível (limite de Landauer digital vs analógico). A parte redutível é a
que nos interessa: sparse activation e pruning.

---

## 2. Sparse Coding — O Cérebro Poupa por Default

### A biologia

**Fato fundamental:** a qualquer instante, apenas 1-5% dos neurônios corticais
estão ativos (Olshausen & Field, 2004; Barlow, 1972).

Isso não é ineficiência — é DESIGN. Vantagens da sparse coding:

1. **Energia:** neurônio inativo gasta ~0.001× o que gasta ativo (corrente de fuga
   vs potencial de ação). Se 95% está inativo, o custo cai ~20×
2. **Capacidade de memória:** padrões esparsos são mais distinguíveis. Num código
   denso, 50% dos bits são iguais entre dois padrões aleatórios. Num código com 5%
   de ativação, a sobreposição cai pra ~0.25% — muito mais fácil de distinguir
3. **Generalização:** ativações esparsas forçam cada neurônio a ser ESPECÍFICO
   (representar algo concreto), em vez de genérico. Isso reduz overfitting — que
   é exatamente a Lei do Metabolismo

### O grande exemplo: poda sináptica

```
Idade 2 anos:  ~100 trilhões de sinapses (máximo)
Adulto:        ~50 trilhões de sinapses
Redução:       50% das sinapses MORREM

A poda é guiada por USO: sinapses ativas sobrevivem,
sinapses inativas são eliminadas pelo sistema imunológico (microglia).
```

Isso é **exatamente** a Lei do Metabolismo aplicada pelo cérebro: cada sinapse
tem um custo metabólico. Se ela não "paga o custo" (não contribui pra computação
útil), é eliminada.

### Os números

- Custo por sinapse ativa: ~10⁴ moléculas de ATP por potencial de ação
- Custo por sinapse inativa: ~10¹ moléculas de ATP (manutenção)
- Razão: 1000:1 — manter uma sinapse inativa custa 0.1% de usá-la
- Mas com 100 trilhões de sinapses, o custo de manutenção IMPORTA

### O paralelo na IARA

**Metabolic pruning (Lei do Garimpo):** durante o treino, aplicar o limiar
`2σ²·ln(width)` por camada. Neurônios que não pagam o custo metabólico → congelar.

```
Cérebro:  sinapse inativa → microglia elimina → economia de ATP
IARA:     neurônio sub-limiar → congelar pesos → economia de FLOPs e bandwidth
```

A diferença: no cérebro a poda é IRREVERSÍVEL (a sinapse morre fisicamente).
Na IARA podemos CONGELAR (reversível) ou PODAR (irreversível). Congelar é mais
seguro — se depois o neurônio se torna relevante, podemos reativá-lo.

### Honestidade da analogia: ★★★★★ (muito forte)

Essa é a analogia mais direta de todas. Sparse coding + metabolic pruning no
cérebro e na IARA são o mesmo princípio: **recursos finitos + seleção por custo =
eliminação do que não contribui**. A matemática é literalmente a mesma (AIC/RIC).

---

## 3. Hebbian Learning + Homeostatic Plasticity

### A biologia

Dois mecanismos que trabalham JUNTOS:

**Hebbian learning** (Hebb, 1949): "Neurons that fire together, wire together."
Se o neurônio A repetidamente causa disparo do neurônio B, a sinapse A→B fica
mais forte. Isso é **correlation-based learning** — o equivalente biológico de
reforçar pesos correlacionados com a saída correta.

**Homeostatic plasticity** (Turrigiano, 2008): "But not too much." Se um neurônio
fica ativo DEMAIS, seu limiar de disparo SOBE (fica mais difícil de ativar).
Se fica inativo demais, o limiar DESCE. Isso mantém a taxa de ativação estável
em torno dos 1-5%.

### BCM Theory — O Limiar Deslizante

Bienenstock, Cooper & Munro (1982) formalizaram isso:

```
Δw = η · x · φ(y, θ_M)

Onde:
- Δw = mudança no peso (aprendizado)
- η = learning rate
- x = input
- φ(y, θ_M) = função de modificação:
    - se y > θ_M: potenciação (reforça) — LTP
    - se y < θ_M: depressão (enfraquece) — LTD
- θ_M = limiar DESLIZANTE que se adapta com a atividade média

θ_M = E[y²] / E[y]  (média quadrática dividida pela média)
```

**O ponto-chave:** o limiar θ_M SOBE quando o neurônio está muito ativo e
DESCE quando está pouco ativo. Isso impede runaway potentiation (todos os
pesos crescendo sem parar) e runaway depression (todos os pesos zerando).

### O paralelo na IARA: Stress Learning

A BCM theory É stress learning com outro nome:

```
BCM:          θ_M adapta com atividade → mais ativo = limiar mais alto
Stress:       S(x) = entropia → mais incerto = limiar mais alto

BCM:          y > θ_M → potenciar (aprender)
Stress:       S > 0.5 → aprender este exemplo

BCM:          y < θ_M → deprimir (esquecer)
Stress:       S < 0.5 → pular este exemplo

BCM:          θ_M desliza com E[y²]/E[y]
Stress:       limiar desliza com a entropia média do modelo
```

A diferença: BCM opera no nível de SINAPSE (peso individual), stress learning
opera no nível de EXEMPLO (input inteiro). BCM é mais granular. Poderíamos
implementar stress POR NEURÔNIO na IARA: cada neurônio tem sua entropia local,
e aprende só quando está estressado.

### Honestidade da analogia: ★★★★☆ (forte)

BCM → stress learning é uma correspondência funcional real (ambos usam limiar
adaptativo para decidir o que aprender). A diferença de granularidade (sinapse
vs exemplo) é significativa — BCM por neurônio seria mais fiel e potencialmente
mais poderoso. É testável: implementar stress por neurônio e comparar com stress
por exemplo.

---

## 4. Sono e Consolidação — Seleção do que Manter

### A biologia

Durante o sono NREM (ondas lentas):
- **Sharp-wave ripples** no hipocampo (Buzsáki, 2015): rajadas de 100-200 Hz
  que reativam padrões aprendidos durante o dia
- Replay acontece **20× mais rápido** que a experiência original
- Replay é SELETIVO: experiências com alta recompensa ou alto erro de predição
  (RPE) são preferencialmente reativadas (Diekelmann & Born, 2010)

Durante o sono REM (sonhos):
- **Consolidação sináptica**: fortalecimento das sinapses ativadas durante replay
- **Poda**: sinapses não reativadas enfraquecem (Tononi & Cirelli, 2003 —
  synaptic homeostasis hypothesis)

O resultado:
```
Antes do sono: muitas memórias fracas, algumas fortes
Durante sono:  replay seletivo (RPE tags) + poda de sinapses fracas
Depois do sono: menos memórias, mais fortes e mais generalizáveis
```

### Os números

- Duração típica de replay: 50-200ms (vs segundos-minutos da experiência)
- Fator de compressão: 20-100×
- Taxa de replay: ~1000 ripples/hora em NREM profundo
- Fração consolidada: estimada em ~10-30% das experiências do dia

### O paralelo na IARA: Stress Learning + RPE

Já implementamos a versão mais simples:
- **Replay = re-treinamento em exemplos selecionados** (como fizemos no stress
  learning: selecionar S > 0.5)
- **RPE tags = dopamina** (δ = r(t) - V(t) > 0 → consolidar)
- **Resultado validado:** sleep consolidation com uniform replay → 97-99% accuracy

O que FALTA (gap real):
1. **Replay acelerado** — no cérebro, replay é 20× mais rápido. Na IARA, replay
   é na mesma velocidade. Podemos fazer: reduzir a sequência (pegar só os tokens
   onde S > limiar), treinar em blocos comprimidos
2. **Poda durante "sono"** — aplicar Garimpo depois de N steps de treino: congelar
   neurônios sub-limiares, retreinar em exemplos de alta RPE, repetir
3. **Separação vigília/sono** — no cérebro, aprender e consolidar são fases
   DIFERENTES. Na IARA, fazemos tudo junto. Separar poderia ajudar: fase de
   exploração (learning rate alto, sem poda) → fase de consolidação (learning
   rate baixo, replay seletivo, poda)

### A fraqueza do nosso stress learning

O stress learning mostrou uma fraqueza real: **forgetting** (43-48% reaprendido
até 8×). Isso é exatamente o problema que o sono biológico resolve — consolidação
previne catastrophic forgetting selecionando O QUE manter.

Implementar ciclos de sono/vigília na IARA é um caminho direto pra atacar
o forgetting. E é testável: comparar treino contínuo vs treino com ciclos
(N steps ativos → M steps de replay seletivo + poda).

### Honestidade da analogia: ★★★☆☆ (moderada)

A ideia de replay seletivo + poda É biologicamente inspirada e funciona no nosso
stress learning (parcialmente). Mas "sono" num transformer é forçado — não há
pressão natural pra separar vigília de consolidação num modelo que processa
batches. A pergunta real é: **separar fases de exploração e consolidação AJUDA
numericamente?** Isso é testável e é o que importa. A metáfora de sono é útil
pra guiar o design, mas o resultado numérico é o juiz.

---

## 5. Neuromodulação e o Corpo — Por Que Adaptação Precisa de Estados Internos

### A biologia

Quatro neuromoduladores principais:

| Modulador | Fonte | Efeito computacional | Estado do corpo |
|-----------|-------|---------------------|-----------------|
| **Dopamina** | VTA, substantia nigra | RPE: δ = r(t) - V(t). Positivo → LTP, negativo → LTD | Recompensa, motivação |
| **Norepinefrina** | Locus coeruleus | Gain control: multiplica todas as respostas (↑ sinal-ruído) | Arousal, alerta, estresse |
| **Serotonina** | Núcleos da rafe | Inibição tônica: "paciência" — suprime ações impulsivas | Humor, saciedade |
| **Cortisol** | Eixo HPA, adrenal | Modula consolidação: alto → foco em ameaças; baixo → exploração | Estresse |

**O ponto crítico:** esses moduladores NÃO são sinais computacionais puros.
Eles são **sinais do CORPO**: dopamina responde a comida/sexo/novidade,
norepinefrina a perigo físico, serotonina a saciedade alimentar, cortisol a
estresse fisiológico.

**Sem corpo, esses sinais não existem.** Um cérebro desconectado do corpo
(caso pensado em filosofia como "brain in a vat") não teria dopamina oscilando
com recompensa, nem cortisol oscilando com estresse. Os parâmetros de
aprendizado seriam FIXOS.

### Nossa Lei N1 (Tese do Corpo)

> "Neuromodulation has high ceiling only with BODY — coupled internal states
> that make the optimal parameters VARY by situation."

Formalizado como:
```
G = teto_analitico(ρ, R, τ*, β*)

G é ALTO quando:
  - τ*, β* (parâmetros ótimos) VARIAM entre regimes
  - Os regimes são DISTINGUÍVEIS a partir do histórico
  - O corpo CRIA diversidade de regimes genuína

G é ~ZERO quando:
  - Parâmetros ótimos são constantes (sem corpo / sem regimes)
  - Mesmo com corpo, regimes são indistinguíveis
```

### Validação

**Experimento E1 (neuromod-lab):**
- Criaturas com corpo (estados internos acoplados: fome, estresse, energia)
  vs criaturas sem corpo (parâmetros fixos)
- Correlação entre gain medido e ceiling analítico: **+0.970**
- Criaturas com corpo se adaptam; sem corpo, neuromodulação não ajuda

**Experimento E2:**
- Mais complexidade do MUNDO não cria emergence (sem corpo)
- Mais complexidade do CORPO cria emergence
- Conclusão: é o corpo, não o mundo, que justifica adaptação

### O paralelo na IARA/BRASA

No BRASA, o "corpo" é o **estado adaptativo de resolução**:

```
Cérebro sem corpo:    parâmetros fixos → adaptação ≈ inútil (G ≈ 0)
Transformer padrão:   tokenização fixa → vocab adaptativo ≈ inútil

Cérebro com corpo:    parâmetros variam → adaptação PAGA (G >> 0)
BRASA com resolução:  tokenização adapta → stress-guided resolution PAGA
```

Tipos de texto diferentes (código, prosa, tabela, multilingue) criam "regimes"
diferentes. No regime "código", tokens longos (palavras-chave inteiras) são
eficientes. No regime "texto misto pt-en", byte-level pode ser melhor pra
alternar scripts sem perda.

### Honestidade da analogia: ★★★☆☆ (moderada)

A N1 está PROVADA para agentes evolutivos com corpos reais. A extensão para
texto é METAFÓRICA. "Regimes de texto" são análogos a "regimes corporais",
mas não são a mesma coisa — texto não tem fome, estresse fisiológico, ou
homeostasia.

O que salva a analogia: o PRINCÍPIO é genérico. A prova matemática de N1
não depende do corpo ser biológico — depende dos parâmetros ótimos VARIAREM.
Se provamos que os parâmetros ótimos de tokenização VARIAM entre tipos de texto
(o que é provável), a adaptação paga, e N1 se aplica.

**Teste decisivo:** medir G para regimes de texto. Se G > 0 significativamente,
a adaptação paga e a analogia é válida funcionalmente (mesmo sem ser biológica).

---

## 6. Eficiência Energética — Os Limites Físicos

### Limite de Landauer

O custo mínimo teórico de apagar 1 bit de informação (Landauer, 1961):

```
E_min = k_B · T · ln(2)

A temperatura ambiente (300 K):
E_min ≈ 3 × 10⁻²¹ J por bit apagado
```

Isso é o PISO termodinâmico. Nenhum computador, biológico ou digital, pode
fazer melhor que isso.

### Onde cada sistema está

```
                        Energia/operação    × Landauer
Limite de Landauer:     3 × 10⁻²¹ J        1×
Sinapse biológica:      ~10⁻¹⁵ J/spike     ~300.000× (10⁶×)
Transistor digital:     ~10⁻¹² J/switch    ~300.000.000× (10⁹×)

Biológico vs Digital:   sinapse é ~1000× mais eficiente que transistor
```

### POR QUÊ a biologia é mais eficiente?

Três razões fundamentais:

**1. Computação analógica vs digital**
- Transistor: cada operação move MUITOS elétrons (milhares) pra garantir
  margem de ruído entre 0 e 1
- Sinapse: cada operação envolve POUCOS íons (~10⁴ por spike) em gradientes
  contínuos
- Resultado: a sinapse PRECISA de menos energia por operação

**2. Sparse activation**
- GPU: TODAS as unidades computam em cada ciclo (dense computation)
- Cérebro: 1-5% ativo por vez (sparse computation)
- Resultado: 20-100× menos energia total por "pensamento"

**3. Metabolic pruning**
- GPU: 100% dos parâmetros são acessados toda passagem
- Cérebro: 50% das sinapses são podadas durante desenvolvimento
- Resultado: metade dos parâmetros, metade da energia

### O que podemos copiar na IARA

Não podemos mudar o substrato (digital vs analógico) — isso é hardware.
Mas podemos copiar as ESTRATÉGIAS:

```
Biologia            IARA implementação              Economia esperada
─────────────────────────────────────────────────────────────────────
Sparse activation   Activate only stressed neurons   50-95% bandwidth
Metabolic pruning   Garimpo threshold por camada     30-50% params
Homeostatic         BCM-like stress por neurônio     Estabilidade
Sleep/consolidation Ciclos explore/consolidate       Anti-forgetting
Body (N1)           Adaptive resolution state        Regime-dependent
```

### Honestidade da analogia: ★★★★☆ (forte para princípios, fraca para números)

Os PRINCÍPIOS (sparsity, pruning, homeostasis) são diretamente transferíveis.
Os NÚMEROS (1000× mais eficiente) NÃO são — a maior parte do gap é substrato.
Economia realista na IARA: 2-5× em compute, não 1000×. Mas 2-5× num treino
que custa milhões de dólares É significativo.

---

## 7. Mapa Resumo — Biologia → IARA

```
┌──────────────────────────────────────────────────────────────────────┐
│                    CÉREBRO (20W, 86B neurônios)                      │
│                                                                      │
│    Sparse coding ──────────────► Sparse activation na IARA           │
│    (1-5% ativos)                 (activate stressed neurons only)     │
│         │                                                            │
│    Metabolic pruning ──────────► Lei do Garimpo                      │
│    (100T→50T sinapses)           (2σ²·ln(width) threshold)           │
│         │                                                            │
│    BCM theory ─────────────────► Stress Learning                     │
│    (θ_M deslizante)             (entropy threshold adapts)           │
│         │                                                            │
│    Sleep consolidation ────────► Ciclos explore/consolidate          │
│    (replay + poda)               (TODO: implementar)                 │
│         │                                                            │
│    Neuromoduladores ───────────► N1 / Tese do Corpo                  │
│    (DA, NE, 5-HT, cortisol)     (confirmed: corr +0.970)            │
│         │                                                            │
│    RPE (dopamina) ─────────────► δ = r(t) - V(t)                    │
│    (surprise → consolidate)      (implemented: metabolism.rs)         │
│                                                                      │
│    LIMITAÇÃO: substrato analógico → 1000× mais eficiente             │
│    (não copiável; copiar as ESTRATÉGIAS: 2-5× ganho estimado)        │
└──────────────────────────────────────────────────────────────────────┘
```

## 8. Próximos Passos Concretos

1. **Sparse activation inference** — no BRASA, ativar só os neurônios onde
   stress > limiar. Medir economia de compute vs degradação de qualidade.
   Esperado: 50% economia com <5% degradação (baseado em cérebro: 95% inativo)

2. **BCM stress por neurônio** — em vez de stress por exemplo (S > 0.5), medir
   entropia por NEURÔNIO e treinar cada neurônio só quando ele está incerto.
   Mais granular que stress global. Inspirado diretamente na BCM.

3. **Ciclos sono/vigília** — alternar fases:
   - Vigília (N steps): learning rate alto, sem poda, explorar
   - Sono (M steps): learning rate baixo, replay de exemplos com RPE alto, poda
   Esperado: reduzir catastrophic forgetting (que hoje é 43-48%)

4. **Medir G para text regimes** — validar que a N1 se aplica a texto.
   Treinar BRASA com e sem resolução adaptativa em corpora mistos (pt/en/code).
   Se G > 0 significativamente → N1 vale pra texto.

---

## Referências

| Paper/Book | Authors | Year | Contribuição |
|------------|---------|------|-------------|
| "The Human Brain in Numbers" | Azevedo et al. | 2009 | 86B neurons counted |
| "Sparse coding with an overcomplete basis set" | Olshausen & Field | 1997 | Sparse coding theory |
| "The Organization of Behavior" | Hebb | 1949 | Hebbian learning |
| "Homeostatic plasticity in the developing nervous system" | Turrigiano | 2008 | Homeostatic regulation |
| "Theory for the development of neuron selectivity" | Bienenstock, Cooper & Munro | 1982 | BCM sliding threshold |
| "Hippocampal sharp wave-ripple" | Buzsáki | 2015 | Sleep replay |
| "The memory function of sleep" | Diekelmann & Born | 2010 | Selective consolidation |
| "Sleep and synaptic homeostasis" | Tononi & Cirelli | 2003 | SHY — pruning during sleep |
| "Irreversibility and Heat Generation" | Landauer | 1961 | Thermodynamic minimum |
| "Risk Inflation Criterion" | Foster & George | 1994 | RIC = Lei do Garimpo |
| "Information Theory and ML Principle" | Akaike | 1973 | AIC = Metabolismo |
| "Reward prediction error (Temporal difference)" | Schultz, Dayan & Montague | 1997 | DA = RPE |

---

## Glossário de Neurocience → IARA

| Termo biológico | Significado | Equivalente IARA |
|-----------------|-------------|-------------------|
| LTP | Long-term potentiation (sinapse mais forte) | Peso aumenta |
| LTD | Long-term depression (sinapse mais fraca) | Peso diminui |
| BCM threshold | Limiar adaptativo de disparo | Stress threshold S > 0.5 |
| Sharp-wave ripple | Replay rápido durante sono | Replay de exemplos seletivos |
| Microglia | Células imunes que eliminam sinapses | Garimpo pruning |
| DA (dopamine) | Sinal de surpresa/recompensa | RPE δ = r(t) - V(t) |
| NE (norepinephrine) | Sinal de alerta/arousal | Gain control (learning rate) |
| 5-HT (serotonin) | Sinal de inibição/paciência | Regularization (decay) |
| Cortisol | Sinal de estresse fisiológico | Entropy S(x) |
| Homeostasis | Manter ativação estável | BCM/stress threshold adapts |
| Sparse code | 1-5% ativos | Sparse activation |
| Synaptic pruning | 100T→50T sinapses | Metabolic pruning |
