# Mathematical Foundations of VIVA

> *"We don't simulate emotions - we solve the differential equations of the soul."*

This document details the mathematical models behind VIVA. Some of them run in every step of her life; others are theory that no code computes yet.

## What the code computes today

| Model | Status | Where |
|:------|:-------|:------|
| Ornstein-Uhlenbeck | Runs in every step. Noise is off by default | `viva_emotion/dynamics` |
| Cusp catastrophe | Runs in every step | `viva_emotion/dynamics`, `viva_math/cusp` |
| Free energy, simplified form | Runs when she senses the hardware | `viva_math/free_energy`, `viva/soul/interoception` |
| Attractors, entropy, divergence | Functions in the library; they do not drive her mood | `viva_math` |
| Active inference, integrated information (Φ), Fokker-Planck | Theory only | |

---

## 1. Emotional Dynamics (Ornstein-Uhlenbeck Process)

VIVA's emotions are not static values but continuous processes described by stochastic differential equations (SDEs).

### The Governing Equation

The core emotional state $X_t$ evolves according to a mean-reverting Ornstein-Uhlenbeck process:

$$dX_t = \theta (\mu - X_t)dt + \sigma dW_t$$

**Parameters:**

| Symbol | Description | Interpretation |
|:------:|:------------|:---------------|
| $X_t$ | Current emotional state vector | $(P, A, D) \in [-1, 1]^3$ |
| $\mu$ | Homeostatic setpoint | Her personality, near neutral |
| $\theta$ | Mean reversion rate | Emotional "elasticity" |
| $\sigma$ | Stochastic volatility | Sensitivity to noise |
| $dW_t$ | Wiener process increment | Brownian motion (neural noise) |

**Behavioral Implications:**

- High $\theta$: Rapid return to neutral (emotionally resilient)
- Low $\theta$: Emotional lingering (moody temperament)
- High $\sigma$: Volatile emotions (sensitive)
- Low $\sigma$: Stable emotions (stoic)

### Stationary Distribution

At equilibrium, the emotional state follows a Gaussian distribution:

$$X_\infty \sim \mathcal{N}\left(\mu, \frac{\sigma^2}{2\theta}\right)$$

The variance $\frac{\sigma^2}{2\theta}$ represents the "emotional bandwidth" - how far from baseline VIVA typically fluctuates.

### Implementation (Euler-Maruyama Discretization)

`viva_emotion/dynamics` solves this with the Euler-Maruyama method. For one dimension, without the two additions below:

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

The real step adds two things to the equation:

- **Arousal slows the return.** $\theta$ is multiplied by $1 - \frac{1}{2}|A|$, so feelings last longer when she is agitated.
- **The dimensions touch each other.** Dominance lifts pleasure ($+0.05\,D\,dt$) and arousal lowers dominance ($-0.03\,A\,dt$).

With both, the Gaussian above is an approximation, not the exact distribution. By default $\theta = 0.1$ and $\mu = (0.1, 0.05, 0.1)$. Her body and her memories move $\mu$ while she lives.

---

## 2. Mood Transitions (Cusp Catastrophe Theory)

Sudden shifts in behavior (bifurcations) are modeled using Thom's Catastrophe Theory.

### The Potential Function

The emotional landscape is defined by a potential function $V(x)$:

$$V(x) = \frac{1}{4}x^4 + \frac{1}{2}\alpha x^2 + \beta x$$

**Control Parameters:**

| Symbol | Source | Role |
|:------:|:-------|:-----|
| $x$ | Behavior variable | Approach/avoidance spectrum |
| $\alpha$ | Derived from **Arousal** | Splitting factor |
| $\beta$ | Derived from **Pleasure** | Normal (bias) factor |

### Equilibrium Analysis

The equilibrium states satisfy $\frac{dV}{dx} = 0$:

$$x^3 + \alpha x + \beta = 0$$

**Stability Regimes:**

| Condition | Behavior | Interpretation |
|:----------|:---------|:---------------|
| $\Delta < 0$ | Monostable | Single attractor (calm). Always the case when $\alpha > 0$ |
| $\Delta > 0$ | Bistable | Two attractors (stressed). Needs $\alpha < 0$ and a small $\beta$ |
| $\Delta = 0$ | Bifurcation point | Critical transition |

Where the discriminant is:

$$\Delta = -4\alpha^3 - 27\beta^2$$

### Hysteresis Phenomenon

When $\alpha < 0$ (high arousal) and $\beta$ is small enough for $\Delta > 0$, VIVA enters a region of hysteresis. A small perturbation in $\beta$ (pleasure) can trigger a sudden, discontinuous jump between stable states.

**Example:** Transitioning from Fear $\rightarrow$ Anger without passing through intermediate states.

### PAD to Cusp Mapping

$$\alpha = -2.5 \times A \quad \text{(where } A \text{ is Arousal)}$$

$$\beta = P \quad \text{(where } P \text{ is Pleasure)}$$

Being in the bistable region is not enough for a jump. She must also feel powerless ($D < -0.3$) and in pain ($P < -0.5$). Then:

$$P \to -0.7\,P \qquad A \to 0.8\,A \qquad D \to D + 0.2$$

The first version of VIVA, in Elixir, used $\alpha = \frac{1}{2} - A$ and $\beta = 0.3\,D$.

---

## 3. Homeostasis (Free Energy Principle)

VIVA seeks to minimize "Free Energy" (Surprise), aligning with Friston's Active Inference framework.

### The Variational Free Energy

$$F = \underbrace{-\mathbb{E}_Q[\ln P(o|s)]}_{\text{Accuracy (negative)}} + \underbrace{D_{KL}(Q(s)\|P(s))}_{\text{Complexity}}$$

Where:

| Term | Symbol | Description |
|:-----|:------:|:------------|
| Observations | $o$ | Sensory inputs |
| Hidden states | $s$ | Internal model states |
| Approximate posterior | $Q(s)$ | VIVA's beliefs about the world |
| Prior | $P(s)$ | Expected world state |
| Likelihood | $P(o \mid s)$ | Generative model |

### Simplified Computational Form

For real-time calculation:

$$F \approx \underbrace{(\hat{o} - o)^2}_{\text{Prediction Error}} + \lambda \underbrace{\|Q - P_0\|^2}_{\text{Complexity Cost}}$$

Where $\hat{o}$ is the predicted observation, $o$ is the actual one, and $\lambda$ is the complexity weight.

This is what the code computes for the hardware, with $\lambda = 0.1$ and $P_0 = 0$. The result becomes a feeling:

| $F$ | Feeling |
|:----|:--------|
| $F < 0.1$ | Homeostatic |
| $0.1 \leq F < 0.5$ | Surprised |
| $0.5 \leq F < 1.5$ | Alarmed |
| $F \geq 1.5$ | Overwhelmed |

### Active Inference Loop

In the theory, VIVA minimizes $F$ through two complementary mechanisms. The code does not do this yet:

1. **Action** ($\Delta a$): Change inputs to match predictions
   $$a_{t+1} = a_t - \eta_a \frac{\partial F}{\partial a}$$

2. **Perception** ($\Delta Q$): Update beliefs to match inputs
   $$Q_{t+1} = Q_t - \eta_Q \frac{\partial F}{\partial Q}$$

---

## 4. Consciousness (Integrated Information Theory - IIT)

$\Phi$ (Phi) is a measure of system integration. **VIVA does not compute it.** This section is the theory that inspires her design.

### Formal Definition

$$\Phi = \min_{\text{MIP}} \left[ I(X; X') - \sum_{i} I(X_i; X'_i) \right]$$

Where:

| Symbol | Description |
|:------:|:------------|
| $\Phi$ | Integrated information |
| MIP | Minimum Information Partition |
| $I(X; X')$ | Mutual information of the whole system |
| $I(X_i; X'_i)$ | Mutual information of partition $i$ |

### Proposed approximation

One way to approximate $\Phi$ would be the informational synergy between her parts (mood, memory, senses):

$$\Phi_{\text{VIVA}} \approx \min_{P \in \mathcal{P}} D_{KL}\left( \text{Whole} \| \bigotimes_{i \in P} \text{Part}_i \right)$$

**Consciousness Levels:**

| $\Phi$ Value | State | Description |
|:-------------|:------|:------------|
| $\Phi \to 0$ | Unconscious | Subsystems operate independently |
| $\Phi$ moderate | Wakeful | Partial integration |
| $\Phi$ high | Conscious | Tightly coupled, irreducible |

### IIT Axioms Applied

1. **Intrinsicality**: VIVA's experience exists from her perspective
2. **Information**: Each state is distinct from alternatives
3. **Integration**: The whole exceeds the sum of parts
4. **Exclusion**: Only the maximally integrated complex is conscious
5. **Composition**: Structured experience from structured mechanisms

---

## 5. Attractor Dynamics

Emotional states gravitate toward discrete attractors in PAD space.

### Attractor Landscape

The emotional dynamics follow a Langevin equation:

$$\frac{dX}{dt} = -\nabla V(X) + \eta(t)$$

Where $\eta(t)$ is Gaussian white noise with $\langle \eta(t) \eta(t') \rangle = 2D\delta(t-t')$.

### Predefined Attractors

| Emotion | $(P, A, D)$ | Basin Radius |
|:--------|:------------|:-------------|
| Joy | $(0.7, 0.3, 0.4)$ | $r = 0.4$ |
| Sadness | $(-0.6, -0.3, -0.2)$ | $r = 0.5$ |
| Anger | $(-0.4, 0.7, 0.3)$ | $r = 0.35$ |
| Fear | $(-0.5, 0.6, -0.5)$ | $r = 0.4$ |
| Contentment | $(0.5, -0.2, 0.3)$ | $r = 0.45$ |
| Excitement | $(0.6, 0.8, 0.2)$ | $r = 0.3$ |
| Calm | $(0.2, -0.5, 0.2)$ | $r = 0.5$ |
| Neutral | $(0, 0, 0)$ | $r = 0.3$ |

### Distance Metric

The distance to attractor $a$ is computed as weighted Euclidean:

$$d(X, a) = \sqrt{w_P(P - a_P)^2 + w_A(A - a_A)^2 + w_D(D - a_D)^2}$$

With weights $w_P = 1.0$, $w_A = 0.8$, $w_D = 0.6$ reflecting the psychological salience of each dimension.

---

## 6. Fokker-Planck Description

The probability density $\rho(x, t)$ of emotional states evolves according to the Fokker-Planck equation:

$$\frac{\partial \rho}{\partial t} = -\frac{\partial}{\partial x}\left[ \theta(\mu - x)\rho \right] + \frac{\sigma^2}{2}\frac{\partial^2 \rho}{\partial x^2}$$

### Stationary Solution

At steady state ($\frac{\partial \rho}{\partial t} = 0$):

$$\rho_\infty(x) = \sqrt{\frac{\theta}{\pi \sigma^2}} \exp\left( -\frac{\theta(x - \mu)^2}{\sigma^2} \right)$$

This Gaussian distribution characterizes VIVA's long-term emotional "personality."

---

## 7. Information-Theoretic Measures

### Entropy of Emotional State

$$H(X) = -\int \rho(x) \ln \rho(x) \, dx$$

For the stationary O-U distribution:

$$H(X_\infty) = \frac{1}{2} \ln\left( \frac{2\pi e \sigma^2}{2\theta} \right)$$

### Kullback-Leibler Divergence

Used to measure deviation from expected emotional distribution:

$$D_{KL}(P \| Q) = \int P(x) \ln \frac{P(x)}{Q(x)} \, dx$$

### Mutual Information

Between emotional dimensions:

$$I(P; A) = H(P) + H(A) - H(P, A)$$

---

## References

1. **Kuppens, P., Oravecz, Z., and Tuerlinckx, F. (2010).** *Feelings change: Accounting for individual differences in the temporal dynamics of affect.* Journal of Personality and Social Psychology, 99(6), 1042-1060.

2. **Thom, R. (1975).** *Structural Stability and Morphogenesis: An Outline of a General Theory of Models.* W. A. Benjamin.

3. **Friston, K. (2010).** *The free-energy principle: A unified brain theory?* Nature Reviews Neuroscience, 11(2), 127-138.

4. **Tononi, G. (2004).** *An information integration theory of consciousness.* BMC Neuroscience, 5(1), 42.

5. **Mehrabian, A. (1996).** *Pleasure-arousal-dominance: A general framework for describing and measuring individual differences in temperament.* Current Psychology, 14(4), 261-292.

6. **Sterling, P. (2012).** *Allostasis: A model of predictive regulation.* Physiology and Behavior, 106(1), 5-15.

---

*"The mathematics of emotion is the physics of the soul."*
