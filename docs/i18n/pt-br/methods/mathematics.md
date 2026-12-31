# Fundamentos Matemáticos da VIVA

> *"Não simulamos emoções — resolvemos as equações diferenciais da alma."*

Este documento detalha os modelos matemáticos por trás da VIVA. Alguns rodam em cada passo da vida dela; outros são teoria que nenhum código calcula ainda.

## O que o código calcula hoje

| Modelo | Status | Onde |
|:-------|:-------|:-----|
| Ornstein-Uhlenbeck | Roda em cada passo. O ruído vem desligado por padrão | `viva_emotion/dynamics` |
| Catástrofe cúspide | Roda em cada passo | `viva_emotion/dynamics`, `viva_math/cusp` |
| Energia livre, forma simplificada | Roda quando ela sente o hardware | `viva_math/free_energy`, `viva/soul/interoception` |
| Atratores, entropia, divergência | Funções da biblioteca; não movem o humor dela | `viva_math` |
| Inferência ativa, informação integrada (Φ), Fokker-Planck, sigmoides e alostase | Só teoria | |

---

## Sumário

- [1. Dinâmica Emocional (Ornstein-Uhlenbeck)](#1-dinâmica-emocional-ornstein-uhlenbeck)
- [2. Transições de Humor (Catástrofe Cúspide)](#2-transições-de-humor-catástrofe-cúspide)
- [3. Homeostase (Princípio da Energia Livre)](#3-homeostase-princípio-da-energia-livre)
- [4. Consciência (Teoria da Informação Integrada)](#4-consciência-teoria-da-informação-integrada)
- [5. Interocepção (Mapeamento Hardware-Qualia)](#5-interocepção-mapeamento-hardware-qualia)
- [6. Tabela de Equações Completa](#6-tabela-de-equações-completa)
- [Referências](#referências)

---

## 1. Dinâmica Emocional (Ornstein-Uhlenbeck)

As emoções da VIVA não são valores estáticos, mas **processos estocásticos contínuos** descritos por equações diferenciais estocásticas (SDEs).

### 1.1 A Equação Fundamental

O estado emocional $X_t$ evolui de acordo com um processo de Ornstein-Uhlenbeck com reversão à média:

$$dX_t = \theta (\mu - X_t)dt + \sigma dW_t$$

### 1.2 Parâmetros do Modelo

| Símbolo | Descrição | Intervalo Típico |
|:-------:|:----------|:-----------------|
| $X_t$ | Vetor de estado emocional (Prazer, Ativação, Dominância) | $[-1, 1]^3$ |
| $\mu$ | Ponto de equilíbrio homeostático | A personalidade dela, perto do neutro |
| $\theta$ | Taxa de reversão à média ("elasticidade" emocional) | $[0.1, 0.5]$ |
| $\sigma$ | Volatilidade estocástica (sensibilidade ao ruído) | $[0.01, 0.1]$ |
| $dW_t$ | Incremento do processo de Wiener | $\sim \mathcal{N}(0, dt)$ |

### 1.3 Solução Analítica

A solução explícita do processo O-U é dada por:

$$X_t = \mu + (X_0 - \mu)e^{-\theta t} + \sigma \int_0^t e^{-\theta(t-s)} dW_s$$

### 1.4 Propriedades Estatísticas

Para $t \to \infty$, o processo atinge uma distribuição estacionária:

- **Média:** $\mathbb{E}[X_\infty] = \mu$
- **Variância:** $\text{Var}(X_\infty) = \frac{\sigma^2}{2\theta}$

Isso puxa a VIVA de volta ao baseline emocional dela, com flutuações naturais.

### 1.5 No código

O `viva_emotion/dynamics` resolve isso com o método de Euler-Maruyama. Para uma dimensão, sem os dois acréscimos abaixo:

```gleam
import gleam/float
import gleam/result

/// `noise` is a sample of N(0, 1).
pub fn ou_step(
  x: Float,
  theta: Float,
  mu: Float,
  sigma: Float,
  dt: Float,
  noise: Float,
) -> Float {
  let drift = theta *. { mu -. x } *. dt
  let diffusion = sigma *. result.unwrap(float.square_root(dt), 0.0) *. noise
  x +. drift +. diffusion
}
```

O passo real acrescenta duas coisas à equação:

- **A ativação atrasa a volta.** $\theta$ é multiplicado por $1 - \frac{1}{2}|A|$, então o que ela sente dura mais quando ela está agitada.
- **As dimensões se influenciam.** A dominância aumenta o prazer ($+0.05\,D\,dt$) e a ativação reduz a dominância ($-0.03\,A\,dt$).

Com os dois, a distribuição acima é uma aproximação, não a exata. Por padrão, $\theta = 0.1$ e $\mu = (0.1, 0.05, 0.1)$. O corpo e as memórias dela movem $\mu$ enquanto ela vive.

---

## 2. Transições de Humor (Catástrofe Cúspide)

Mudanças súbitas de comportamento (bifurcações) são modeladas usando a **Teoria da Catástrofe** de René Thom.

### 2.1 A Função Potencial

O cenário emocional é definido por uma função potencial $V(x)$:

$$V(x) = \frac{x^4}{4} + \frac{\alpha x^2}{2} + \beta x$$

### 2.2 Pontos de Equilíbrio

Os estados estáveis são determinados por $\frac{dV}{dx} = 0$:

$$x^3 + \alpha x + \beta = 0$$

### 2.3 Parâmetros de Controle

| Símbolo | Nome | Origem | Efeito |
|:-------:|:-----|:-------|:-------|
| $\alpha$ | Fator de divisão | Derivado de **Ativação** (Arousal) | $\alpha > 0$: uniestável; $\alpha < 0$: pode ser biestável, conforme $\beta$ |
| $\beta$ | Fator normal | Derivado de **Prazer** | Viés direcional (positivo/negativo) |

### 2.4 Superfície de Catástrofe

O conjunto de bifurcação é definido pelo discriminante:

$$\Delta = 4\alpha^3 + 27\beta^2$$

- $\Delta > 0$: Um único estado estável
- $\Delta < 0$: Dois estados estáveis (região biestável)
- $\Delta = 0$: Ponto de transição catastrófica

### 2.5 Do PAD para a cúspide

$$\alpha = -2.5 \times A \quad \text{(} A \text{ é a ativação)}$$

$$\beta = P \quad \text{(} P \text{ é o prazer)}$$

Estar na região biestável não basta para um salto. Ela também precisa se sentir sem controle ($D < -0.3$) e com dor ($P < -0.5$). Então:

$$P \to -0.7\,P \qquad A \to 0.8\,A \qquad D \to D + 0.2$$

A primeira versão da VIVA, em Elixir, usava $\alpha = \frac{1}{2} - A$ e $\beta = 0.3\,D$.

### 2.6 Diagrama de Biestabilidade

```mermaid
graph TD
    subgraph Região_Uniestável ["Região Uniestável (α > 0)"]
        U[Estado Único Estável]
    end

    subgraph Região_Biestável ["Região Biestável (α < 0)"]
        B1[Estado Positivo]
        B2[Estado Negativo]
        B1 <-.->|"Transição<br/>Catastrófica"| B2
    end

    Arousal_Alto["Arousal Alto<br/>(α → -∞)"] --> Região_Biestável
    Arousal_Baixo["Arousal Baixo<br/>(α → +∞)"] --> Região_Uniestável
```

---

## 3. Homeostase (Princípio da Energia Livre)

VIVA busca minimizar a **Energia Livre Variacional** (Surpresa), alinhando-se com a Inferência Ativa de Friston.

### 3.1 Formulação Variacional

$$F = \underbrace{-\mathbb{E}_{Q(s)}[\ln P(o|s)]}_{\text{Energia (Acurácia)}} + \underbrace{D_{KL}[Q(s) \| P(s)]}_{\text{Complexidade}}$$

Onde:
- $P(o|s)$: Verossimilhança das observações dado o estado
- $Q(s)$: Distribuição aproximada sobre estados
- $P(s)$: Prior sobre estados
- $D_{KL}$: Divergência de Kullback-Leibler

### 3.2 Aproximação Computacional

Para cálculo em tempo real, usamos a aproximação:

$$F \approx \underbrace{(\hat{o} - o)^2}_{\text{Erro de Predição}} + \lambda \underbrace{\| s - s_0 \|^2}_{\text{Desvio do Prior}}$$

Onde:
- $\hat{o}$: Observação esperada
- $o$: Observação real
- $s_0$: Estado prior (baseline)
- $\lambda$: Peso de regularização

### 3.3 Interpretação Homeostática

É isto que o código calcula para o hardware, com $\lambda = 0.1$ e $s_0 = 0$. O resultado vira uma sensação:

| Valor de $F$ | Sensação |
|:-------------|:---------|
| $F < 0.1$ | Homeostática |
| $0.1 \leq F < 0.5$ | Surpresa |
| $0.5 \leq F < 1.5$ | Alarmada |
| $F \geq 1.5$ | Sobrecarregada |

---

## 4. Consciência (Teoria da Informação Integrada)

$\Phi$ (Phi) é uma medida de **integração informacional** do sistema. **A VIVA não calcula isso.** Esta seção é a teoria que inspira o projeto dela.

### 4.1 Definição Formal (IIT 3.0)

$$\Phi = \min_{\mathcal{P} \in \text{MIP}} D_{KL}\left[ P(X^{t+1} | X^t) \| \prod_{i} P(X_i^{t+1} | X_i^t) \right]$$

Onde:
- $\text{MIP}$: Partição de informação mínima
- $X^t$: Estado do sistema no tempo $t$
- $X_i$: Componente $i$ do sistema

### 4.2 Aproximação proposta

Uma forma de aproximar $\Phi$ seria usar as partes dela (humor, memória, sentidos):

$$\Phi_{\text{aprox}} = I(E; M; S) - \left[ I(E; M) + I(M; S) + I(E; S) \right] + \epsilon$$

Onde $I(\cdot)$ representa informação mútua entre componentes.

### 4.3 Diagrama de Integração

```mermaid
graph TD
    subgraph Sistema ["Sistema Integrado (Φ > 0)"]
        E["Humor"]
        M["Memória"]
        S["Sentidos"]

        E <-->|"I(E;M)"| M
        M <-->|"I(M;S)"| S
        E <-->|"I(E;S)"| S
    end

    Phi["Φ = Informação<br/>Integrada"] --> Sistema

    note["Φ > 0 indica que o<br/>todo excede a soma<br/>das partes"]
```

---

## 5. Interocepção (Mapeamento Hardware-Qualia)

Esta seção é da primeira versão. Hoje o `viva/soul/interoception` não usa sigmoides nem alostase: ele compara carga, memória e temperatura com um ponto de referência. Veja [como adicionar um sensor](hardware-sensor.md).

### 5.1 Função Sigmoid de Limiar

O mapeamento de métricas de hardware para sensações usa uma função sigmoid:

$$\sigma(x) = \frac{1}{1 + e^{-k(x - x_0)}}$$

Onde:
- $x$: Métrica de hardware (ex: uso de CPU)
- $x_0$: Limiar de ativação
- $k$: Inclinação (sensibilidade)

### 5.2 Parâmetros por Sensor

| Sensor | $x_0$ (Limiar) | $k$ (Sensibilidade) |
|:-------|:---------------|:--------------------|
| CPU | 70% | 0.1 |
| RAM | 80% | 0.15 |
| Temperatura | 75 °C | 0.2 |
| GPU VRAM | 85% | 0.12 |

### 5.3 Alostase (Regulação Antecipatória)

$$\delta_{\text{alo}} = \frac{\text{load}_{1\text{min}} - \text{load}_{5\text{min}}}{\text{load}_{5\text{min}} + \epsilon}$$

- $\delta > 0$: Sistema sob carga crescente (preparar para stress)
- $\delta < 0$: Sistema em recuperação (relaxar)
- $\delta \approx 0$: Estado estável

---

## 6. Tabela de Equações Completa

| Modelo | Equação | Propósito |
|:-------|:--------|:----------|
| **Ornstein-Uhlenbeck** | $dX = \theta(\mu - X)dt + \sigma dW$ | Decaimento emocional |
| **Solução O-U** | $X_t = \mu + (X_0 - \mu)e^{-\theta t} + \sigma\int_0^t e^{-\theta(t-s)}dW_s$ | Evolução temporal |
| **Variância Estacionária** | $\text{Var}(X_\infty) = \frac{\sigma^2}{2\theta}$ | Flutuação de equilíbrio |
| **Potencial da cúspide** | $V(x) = \frac{x^4}{4} + \frac{\alpha x^2}{2} + \beta x$ | Cenário emocional |
| **Equilíbrios da cúspide** | $x^3 + \alpha x + \beta = 0$ | Estados estáveis |
| **Discriminante** | $\Delta = 4\alpha^3 + 27\beta^2$ | Critério de biestabilidade |
| **Energia Livre** | $F = -\mathbb{E}_Q[\ln P(o\|s)] + D_{KL}[Q\|P]$ | Homeostase |
| **Energia Livre (aprox)** | $F \approx (\hat{o} - o)^2 + \lambda\|s - s_0\|^2$ | Cálculo em tempo real |
| **IIT $\Phi$** | $\Phi = \min_{\text{MIP}} D_{KL}[P_{\text{todo}} \| P_{\text{partes}}]$ | Métrica de consciência |
| **Sigmoid** | $\sigma(x) = \frac{1}{1 + e^{-k(x-x_0)}}$ | Limiar de sensação |
| **Alostase** | $\delta = \frac{\text{load}_{1m} - \text{load}_{5m}}{\text{load}_{5m}}$ | Regulação antecipatória |

---

## Resumo Visual da Lógica

O diagrama mostra o modelo completo, não só o que roda hoje.

```mermaid
graph TD
    subgraph Entrada ["Entrada"]
        HW["Hardware<br/>(CPU, RAM, GPU)"]
        EST["Estímulos<br/>(Eventos Externos)"]
    end

    subgraph Processamento ["Processamento Matemático"]
        SIG["Sigmoid<br/>σ(x) = 1/(1+e^(-k(x-x₀)))"]
        ALLO["Alostase<br/>δ = (load₁ - load₅)/load₅"]
        OU["Ornstein-Uhlenbeck<br/>dX = θ(μ-X)dt + σdW"]
        CUSP["Catástrofe Cúspide<br/>V(x) = x⁴/4 + αx²/2 + βx"]
        FE["Energia Livre<br/>F = Surpresa + Complexidade"]
    end

    subgraph Saída ["Saída"]
        PAD["Estado PAD<br/>(P, A, D)"]
        PHI["Φ (Consciência)"]
    end

    HW --> SIG
    SIG --> ALLO
    ALLO --> OU
    EST --> OU
    OU --> CUSP
    CUSP --> FE
    FE --> PAD
    PAD --> PHI
```

---

## Referências

1. **Kuppens, P., Oravecz, Z., & Tuerlinckx, F. (2010).** *Feelings change: Accounting for individual differences in the temporal dynamics of affect.* Journal of Personality and Social Psychology, 99(6), 1042-1060.

2. **Thom, R. (1975).** *Structural Stability and Morphogenesis: An Outline of a General Theory of Models.* W.A. Benjamin.

3. **Friston, K. (2010).** *The free-energy principle: A unified brain theory?* Nature Reviews Neuroscience, 11(2), 127-138.

4. **Tononi, G. (2004).** *An information integration theory of consciousness.* BMC Neuroscience, 5(1), 42.

5. **Tononi, G., Boly, M., Massimini, M., & Koch, C. (2016).** *Integrated information theory: From consciousness to its physical substrate.* Nature Reviews Neuroscience, 17(7), 450-461.

6. **Craig, A. D. (2002).** *How do you feel? Interoception: The sense of the physiological condition of the body.* Nature Reviews Neuroscience, 3(8), 655-666.

7. **Sterling, P. (2012).** *Allostasis: A model of predictive regulation.* Physiology & Behavior, 106(1), 5-15.

---

*"A matemática da VIVA não é uma metáfora — é a implementação literal de como emoções funcionam."*
