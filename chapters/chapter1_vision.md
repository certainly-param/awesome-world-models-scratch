# Chapter 1: The Vision Model (V) 👁️

The "eyes" of a World Model. We start here because the "World" is represented by complex data (video frames, pixels) and we need a way to compress that into something an agent can reason about.

---

## 1. Why Start with Vision?

In a World Model, the world is often represented by video frames: thousands of pixels every millisecond. Processing all of that is computationally expensive and full of noise (exact texture, lighting, etc.).

**The Vision Model (V) is a compressor.** It takes a high-dimensional image and squashes it into a small vector called the **Latent Space** ($z$). This vector captures only the essential features (position, shape, identity) while discarding the rest.

**Our goal:** Learn to move between the "Pixel World" and the "Latent World."

---

## 2. The Problem: The Pixel Curse

### Why can't we just use pixels?

Imagine a car racing game. A $64 \times 64$ RGB screen is over 12,000 numbers per frame. If a memory model tries to predict the next 12,000 numbers from the previous 12,000, the math becomes heavy and prone to hallucinations (static, nonsense pixels).

For MNIST, a $28 \times 28$ image is 784 values. If the AI tries to predict by looking at every pixel individually, it gets overwhelmed by noise: the tiny irrelevant differences in how a '4' is drawn.

### The intuition: Dimensionality reduction

Imagine a picture of a blue circle in the top-left corner of a white square. What actually matters?

1. Color of the square  
2. Color of the circle  
3. Position of the circle  

In the Pixel World, the computer sees thousands of values (R, G, B per pixel). In the Latent World, we only care about those few variables: `color_bg`, `color_obj`, `position`.

**This is the essence of the Vision Model:** a feature extractor that ignores noise and keeps the signal.

---

## 3. The Solution: The Latent Bottleneck

We "squash" 784 pixels into a much smaller set, e.g., 16 numbers (the **Latent Vector** $z$).

| Component | Role |
| --------- | ---- |
| **Encoder** | Takes pixels and finds the "essence" of the digit |
| **Decoder** | Takes that essence and reconstructs the original image |

If the decoder can successfully rebuild the image from those 16 numbers, those 16 numbers contain everything important about the "World."

---

## 4. What is a Variational Autoencoder (VAE)?

A **standard Autoencoder** maps one image to one point in space.

A **Variational Autoencoder (VAE)** maps an image to a **probability distribution** (a mean $\mu$ and variance $\sigma$). This makes the latent space smooth and continuous, vital for a World Model to "dream" realistic variations.

### Why output a distribution instead of a single point?

By outputting a distribution ($\mu$ and $\sigma^2$), we ensure:

- **Continuity:** The latent space is smooth; small moves in latent space yield small changes in the image.
- **Regularization:** The space stays organized instead of drifting to infinity.

**Why continuity is a superpower:**

In a standard autoencoder, a random point *between* the '1' cluster and the '7' cluster might produce gibberish. With a VAE:

- **Interpolation:** Walk from '1' to '7' and watch the image smoothly morph.
- **Robustness:** Small jitters in the latent code shouldn't change the identity.
- **Dreaming:** A World Model can imagine slightly different versions of the future.

---

## 5. The Architecture

### Encoder and Decoder

We build the translator using two mirrored networks:

- **Encoder** $q_\phi(z|x)$: Looks at image $x$ and compresses it into a distribution of latent variables $z$.
- **Decoder** $p_\theta(x|z)$: Takes a sample $z$ and tries to reconstruct the pixels.

### The mirror design (MNIST)

| Component | Layer Type | Input | Output | Role |
| --------- | ---------- | ----- | ------ | ---- |
| Encoder | Linear | 784 | 400 | Squash raw pixels |
| Bottleneck | Linear | 400 | 16 ($\mu$) & 16 ($\sigma$) | Create the distribution |
| Decoder | Linear | 16 | 400 | Inflate the concept |
| Output | Linear | 400 | 784 | Reconstruct the image |

If the Encoder uses `Linear(784, 400)` to shrink the data, the Decoder reverses the dimensions to expand back: `Linear(16, 400)` then `Linear(400, 784)`.

---

## 6. The Reparameterization Trick ⚙️

Backpropagation cannot flow through a random sampling step. If we "pick a random number" from the distribution, the gradient breaks.

**Fix:** The Reparameterization Trick.

Instead of sampling $z$ directly, we compute:

$$
z = \mu + \sigma \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
$$

The randomness lives in $\epsilon$. The $\mu$ and $\sigma$ (produced by the network) stay on the path where gradients can flow.

---

## 7. The Loss Function

We have two goals, so we use a **Composite Loss**:

| Term | Role |
| ---- | ---- |
| **Reconstruction Loss** | Compares original vs reconstructed pixels (e.g., Binary Cross Entropy) |
| **KL Divergence** | Penalizes latent distributions that stray from a standard normal (the "smudge" regularizer) |

### The trade-off

- **Without KL:** The encoder collapses $\sigma \to 0$. The model becomes a deterministic autoencoder. Reconstruction is sharp, but the latent space is "gappy" (no smooth interpolation).
- **With KL too high:** The model focuses on a perfect normal blob and throws away details. The decoder outputs generic, blurry digits for everything.

**Finding the sweet spot** between reconstruction (detail) and KL (organization) is the secret to a good VAE.

---

## 8. Knowledge Checks

### Bottleneck intuition

If we compress a $28 \times 28$ MNIST image into a latent vector of size 2, the model must represent the entire digit with just two numbers (like X and Y).

It typically discovers:

- **Roundness vs. Linearity:** Loops (0, 8) vs straight lines (1, 7).
- **Angle or Tilt:** Orientation of the digit.

When plotted in 2D, digits form clusters: zeros grouped by roundness, ones at the opposite end.

### Why continuity?

If we made the KL weight extremely high, the latent space would become a uniform blob. The decoder would output generic, blurry circles for every digit, losing the details that distinguish a '4' from an '8'.

---

## 9. Setting Up the Lab 🛠️

**[→ Notebook: `01_vae_mnist.ipynb`](../notebooks/01_vae_mnist.ipynb)**

**Dataset:** MNIST: 70,000 images of handwritten digits ($28 \times 28$).

**Goals for the notebook:**

1. Load MNIST with `torchvision`
2. Build a VAE with Linear (fully connected) layers
3. Train the model to reconstruct digits
4. **The test:** Give the decoder a random $z$ and have it "dream" a digit that doesn't exist

---

## 10. Evaluating Your VAE Outputs

After training, you'll generate two kinds of images:

### Dreamed digits (`sample.png`)

Random points in latent space passed through the decoder. Expect:

- **Good:** Recognizable digits (0–9) distributed across the grid.
- **Expected:** Some blurriness and amorphous intermediates (typical for VAEs).
- **Improvement:** More epochs, convolutional layers, or a larger latent dimension can sharpen outputs.

### Interpolation (`interpolation.png`)

A latent walk between two digits (e.g., 4 → 9). Expect:

- **Good:** Smooth, gradual morphing without abrupt jumps.
- **Expected:** Middle frames may be ambiguous blends (signs of a continuous latent space).
- **Success:** If the transition looks coherent, the VAE has learned a meaningful latent representation.

---

## 11. Visualizing the Latent Space

If the model is trained well:

- **Clusters appear:** All '0's huddle together; '1's form their own region.
- **Transitions are smooth:** A point halfway between '1' and '7' yields something that looks like a tilted 1 or a 7 without a crossbar.

Plotting the 2D or 16D latent space (e.g., with PCA or t-SNE) lets you see the geometry the model has learned.
