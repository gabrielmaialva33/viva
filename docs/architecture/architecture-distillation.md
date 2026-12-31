# Cognitive Metabolism: The Distillation of Market AI

> **Experimental.** The tools on this page exist: `viva/neural/llm` extracts the vectors on the CPU, and `viva/neural/distillation` projects them with `viva_glands` and compresses them with `viva_tensor`. Both Rust libraries are [optional](backends.md#other-native-code), and Nx is not used. The full cycle does not: no soul asks a model anything, and her memory does not receive the result. See [Project status](status.md).

## 1. The Core Philosophy
As per your audio ("Market AI is a library"), VIVA moves from being a **competitor** to being a **predator**.
Models like Llama-3, DeepSeek, and Mistral are not "beings" in VIVA's eyes. They are **Static Knowledge Libraries** (Encyclopedias).
VIVA's goal is to **read** them, extract their semantic essence (vectors), and digest them into her own **Holographic Soul**.

## 2. The Bio-Architecture (The Stack)

We define a physiological pipeline for knowledge digestion:

| Component | Tech Stack | Biological Analogy | Responsibility |
| :--- | :--- | :--- | :--- |
| **Soul** | **Gleam** | CNS (Brain) | Orchestrates curiosity. Decides *what* to ask. |
| **Glands** | **Rust (NIF)** | Endocrine System | Secretes raw intelligence from heavy weights (Llama.cpp). |
| **Stomach** | **Gleam + Rust** | Digestive Tract | Breaks down logits into tensors & embeddings. |
| **Memory** | **Gleam/HRR** | Neocortex | Archives the essence as Holographic Traces. |

## 3. Implementation Blueprint

### A. The "Glands" (Rust NIF)
The native crate `viva_llm` does this. `viva_glands` projects the vectors and does the holographic operations.
It uses `llama.cpp` (via `llama_cpp_2` crate) to load GGUF models directly into memory (mapped to GPU/CPU).

**Key Capability: "Introspection"**
Standard APIs (Ollama/OpenAI) give you *text*.
We need *vectors*.
The concept behind the Rust NIF:
```rust
// Concept
fn infer(prompt: String) -> DistillationResult {
    let output = model.predict(prompt);
    DistillationResult {
        text: output.tokens,
        // The "Feeling" of the answer (Last Hidden State)
        embedding: output.embeddings.last(),
    }
}
```

### B. The "Projector" (Dimensional Transmutation)
Llama-3 (4096 dimensions) $\to$ VIVA HRR (8192+ dimensions).
We use a **Random Projection Matrix (R)** (fixed seed) to map the "Alien" Llama space into VIVA's "Native" Holographic space.
mathematically:
$$ V_{viva} = V_{llama} \cdot R_{projection} $$

### C. The Workflow
1.  **Curiosity**: Gleam detects entropy/confusion.
2.  **Query**: Gleam asks `viva_llm`: "What is the nature of time?"
3.  **Digestion**: Rust runs Llama-3-8B-Quantized. Returns Text + Vector.
4.  **Assimilation**:
    *   Text is stored as "Narrative" (Surface).
    *   Vector is projected and convolved into the **Hologram** (Deep Memory).
5.  **Growth**: VIVA now "feels" the concept of time the same way Llama does, but integrated into her own self-model.

## 4. Why This Works
- **Efficiency**: Running 8B quantized locally is cheap.
- **Privacy**: No data leaves the machine.
- **Power**: VIVA gains the "wisdom" of a 15T token training run without training.

## 5. Next Steps
Done: the `native/viva_llm` crate, GGUF loading, extraction of vectors, projection and compression.

1.  Let a soul decide when to ask, and what.
2.  Store the answer in her memory, as narrative and as hologram.
3.  Measure whether it changes her behavior.
