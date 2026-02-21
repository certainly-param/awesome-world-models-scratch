# Chapter 2: The Memory Model (M) 🧠

The "working memory" of a World Model. In Chapter 1 we learned to compress a single frame into a latent vector $z$. Now we need to learn **what happens next** — a model that captures time, causality, and physics.

---

## 1. Why Memory?

The Vision Model sees one snapshot at a time. It has no concept of:

- **Velocity:** Is the ball going left or right?
- **Gravity:** Will the ball fall?
- **Cause → Effect:** If I press the brake, the car slows down.

A single frame of a ball in mid-air tells you nothing about where it will be in the next frame. You need the **history** of previous frames to predict the future.

**The Memory Model (M) is a temporal predictor.** It takes a sequence of past latent states and predicts the distribution of the next latent state.

---

## 2. The Problem: The Time Gap

### Why can't the VAE predict the future?

The VAE from Chapter 1 is a **spatial** compressor. It knows what a digit looks like, but not what comes after it. It answers:

> "What is happening in this frame?"

But it cannot answer:

> "What will happen in the **next** frame?"

### The intuition: Temporal patterns

Imagine watching a pendulum swing. If you only see one photo of it at the 3 o'clock position, you don't know if it's swinging left or right. But if you saw the last three positions (1 o'clock → 2 o'clock → 3 o'clock), you'd confidently predict 4 o'clock.

**The Memory Model learns these temporal patterns** from sequences of latent vectors, the same way your brain does from sequences of experiences.

---

## 3. The Solution: Recurrent Neural Networks (RNNs)

### The LSTM: A Gated Memory Cell

A standard feedforward network processes one input and forgets it. A **Recurrent Neural Network (RNN)** maintains a **hidden state** $h_t$ that acts as a summary of everything it has seen so far.

We use the **LSTM (Long Short-Term Memory)** variant because vanilla RNNs struggle with long sequences (the vanishing gradient problem). An LSTM has **gates** that control information flow:

| Gate | Role |
|------|------|
| **Forget Gate** | Decides what to erase from memory |
| **Input Gate** | Decides what new info to write |
| **Output Gate** | Decides what to expose to the next layer |

At each timestep $t$, the LSTM takes:

- **Input:** The current latent vector $z_t$ (from the VAE encoder)
- **Previous hidden state:** $h_{t-1}$ (the "working memory")

And produces:

- **New hidden state:** $h_t$ (updated memory)
- **Output:** A prediction of the **next** latent vector $z_{t+1}$

---

## 4. What is an MDN-RNN?

A plain LSTM predicts a single point: "The next state will be exactly $z_{t+1} = [0.3, -0.1, ...]$."

But the real world is **stochastic** — the same situation can lead to different outcomes. A ball at the edge of a table could fall left or right. The same latent state could evolve in multiple valid ways.

### Mixture Density Network (MDN)

Instead of predicting a single point, the MDN head outputs a **mixture of Gaussians**: multiple possible next-states, each with a probability, mean, and variance.

$$
P(z_{t+1}) = \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(z_{t+1} \mid \mu_k, \sigma_k^2)
$$

| Symbol | Meaning |
|--------|---------|
| $K$ | Number of Gaussian components (e.g., 5) |
| $\pi_k$ | Mixing coefficient — the probability of component $k$ |
| $\mu_k$ | Mean of component $k$ |
| $\sigma_k$ | Standard deviation of component $k$ |

**Why is this a superpower for World Models?**

- **Multi-modal futures:** The model can say: "There's a 70% chance the ball goes left and 30% it goes right."
- **Uncertainty:** High $\sigma$ means "I'm not sure what happens next." Low $\sigma$ means "I'm confident."
- **Dreaming:** When generating futures, we can **sample** from the mixture, producing diverse and realistic rollouts.

---

## 5. The Architecture

### LSTM + MDN Head

We build the predictor in two stages:

| Component | Layer Type | Input | Output | Role |
|-----------|-----------|-------|--------|------|
| LSTM | Recurrent | $z_t$ (size $d$) | $h_t$ (size 256) | Capture temporal patterns |
| MDN Head (π) | Linear + Softmax | $h_t$ (256) | $K$ mixing coefficients | "Which Gaussian to use?" |
| MDN Head (μ) | Linear | $h_t$ (256) | $K \times d$ means | "Where is the center of each prediction?" |
| MDN Head (σ) | Linear + Exp | $h_t$ (256) | $K \times d$ std devs | "How spread out is each prediction?" |

The LSTM processes the sequence step-by-step, accumulating context in $h_t$. At each step, the MDN head reads $h_t$ and outputs the mixture parameters for predicting $z_{t+1}$.

---

## 6. The Loss Function

We want the predicted mixture to assign high probability to the **true** next state $z_{t+1}$. The loss is the **Negative Log-Likelihood (NLL)**:

$$
\mathcal{L} = -\log \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(z_{t+1} \mid \mu_k, \sigma_k^2)
$$

### Intuition

- If the true next state falls near a Gaussian with high $\pi_k$, the log-likelihood is high → loss is low ✅
- If no Gaussian covers the true state, the loss is high → the model learns to stretch or move its Gaussians → loss decreases 📉

### Comparison with Chapter 1's loss

| Chapter | Loss | What it measures |
|---------|------|-----------------|
| **Ch 1 (VAE)** | BCE + KL Divergence | "How well can I reconstruct this frame?" |
| **Ch 2 (MDN-RNN)** | Negative Log-Likelihood | "How well can I predict the next frame?" |

---

## 7. Knowledge Checks

### Temperature and creativity

When sampling from the mixture, we can scale $\sigma$ by a **temperature** $\tau$:

- **$\tau < 1$:** Sharper predictions, less variation (conservative dreaming)
- **$\tau = 1$:** Normal sampling
- **$\tau > 1$:** More randomness, more diverse futures (wild dreaming)

This is analogous to the temperature parameter in LLMs — it controls how "creative" the model is when generating.

### Why not just use MSE?

Mean Squared Error (MSE) forces the model to predict a single "average" future. If a ball can go left or right, MSE predicts it goes straight — which is neither outcome. MDN can represent both possibilities as separate Gaussians.

---

## 8. Setting Up the Lab 🛠️

**[→ Notebook: `02_mdn_rnn_sequence.ipynb`](../notebooks/02_mdn_rnn_sequence.ipynb)**

**Dataset:** A synthetic sine wave — a simple, predictable temporal pattern that trains in seconds on CPU.

**Goals for the notebook:**

1. Generate a sine-wave dataset as a sequence of values
2. Build an LSTM with a Mixture Density Network head
3. Train the model to predict the next value in the sequence
4. **The test:** Feed the model a seed sequence and let it "dream" forward — does it continue the wave?

> **Why not use Gym environments yet?**
>
> We want to isolate and understand the Memory Model on its own first. In a future chapter, we'll plug the VAE's latent vectors into this model and train on actual game frames. For now, sine waves give us a clean, visual way to see if temporal prediction is working.

---

## 9. Evaluating Your MDN-RNN Outputs

After training, you'll generate a prediction plot (`mdn_rnn_prediction.png`):

### Predicted vs. true sequence

The model is given a seed of real data and then asked to "dream" the rest on its own. Expect:

- **Good:** The predicted wave closely tracks the true sine wave's frequency and amplitude.
- **Expected:** Some drift after many predicted steps (error accumulates over time — this is normal).
- **Improvement:** More hidden units, longer training, or using teacher forcing can reduce drift.

### What success looks like

If the predicted line follows the shape and rhythm of the true sine wave for at least several cycles, the LSTM has successfully learned the temporal pattern. This is the same skill it will later use to "dream" future game states from latent vectors.

---

## 10. Connecting V and M: The Big Picture

After Chapters 1 and 2, you have two independent models:

| Model | Input | Output | Skill |
|-------|-------|--------|-------|
| **V (VAE)** | Raw pixels | Latent vector $z$ | Compression |
| **M (MDN-RNN)** | Sequence of $z$'s | Next $z$ distribution | Prediction |

In the full World Model pipeline, they work together:

1. **V** encodes each frame into $z_t$
2. **M** takes the sequence $z_1, z_2, \ldots, z_t$ and predicts $z_{t+1}$
3. A **Controller (C)** uses $z_t$ and $h_t$ to choose an action

The Controller is for a future chapter. For now, you've built the eyes **and** the memory. 🎉
