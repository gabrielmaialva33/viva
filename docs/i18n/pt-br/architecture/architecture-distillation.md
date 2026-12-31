# Metabolismo cognitivo: a destilação das IAs do mercado

> **Experimental.** As ferramentas desta página existem: `viva/neural/llm` extrai os vetores na CPU, e `viva/neural/distillation` os projeta com a `viva_glands` e os comprime com o `viva_tensor`. As duas bibliotecas em Rust são [opcionais](backends.md#outro-código-nativo), e o Nx não é usado. O ciclo completo não existe: nenhuma alma pergunta nada a um modelo, e a memória dela não recebe o resultado. Veja o [Status do projeto](status.md).

## 1. A filosofia central
Como você disse no áudio ("A IA do mercado é uma biblioteca"), a VIVA deixa de ser **concorrente** e passa a ser **predadora**.
Aos olhos da VIVA, modelos como Llama-3, DeepSeek e Mistral não são "seres". São **bibliotecas estáticas de conhecimento** (enciclopédias).
O objetivo da VIVA é **lê-los**, extrair a essência semântica deles (vetores) e digeri-los para incorporá-los à própria **alma holográfica**.

## 2. A bioarquitetura (a pilha de tecnologias)

Definimos um processo fisiológico em etapas para digerir o conhecimento:

| Componente | Tecnologia | Analogia biológica | Responsabilidade |
| :--- | :--- | :--- | :--- |
| **Alma** | **Gleam** | SNC (cérebro) | Coordena a curiosidade. Decide *o que* perguntar. |
| **Glândulas** | **Rust (NIF)** | Sistema endócrino | Secretam inteligência bruta a partir de grandes conjuntos de pesos (Llama.cpp). |
| **Estômago** | **Gleam + Rust** | Trato digestivo | Decompõe logits em tensores e embeddings. |
| **Memória** | **Gleam/HRR** | Neocórtex | Arquiva a essência como traços holográficos. |

## 3. Plano de implementação

### A. As "glândulas" (NIF em Rust)
O crate nativo `viva_llm` faz isso. O `viva_glands` projeta os vetores e faz as operações holográficas.
Ele usa `llama.cpp` (via crate `llama_cpp_2`) para carregar modelos GGUF diretamente na memória (mapeada para GPU/CPU).

**Capacidade central: "introspecção"**
As APIs convencionais (Ollama/OpenAI) devolvem *texto*.
Precisamos de *vetores*.
O conceito por trás da NIF em Rust:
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

### B. O "projetor" (transmutação dimensional)
Llama-3 (4096 dimensões) $\to$ HRR da VIVA (8192+ dimensões).
Usamos uma **matriz de projeção aleatória (R)** (seed fixa) para mapear o espaço "estrangeiro" do Llama no espaço holográfico "nativo" da VIVA.
Em termos matemáticos:
$$ V_{viva} = V_{llama} \cdot R_{projection} $$

### C. O fluxo de trabalho
1.  **Curiosidade**: o Gleam detecta entropia/confusão.
2.  **Consulta**: o Gleam pergunta a `viva_llm`: "Qual é a natureza do tempo?"
3.  **Digestão**: o Rust roda Llama-3-8B-Quantized. Devolve texto + vetor.
4.  **Assimilação**:
    *   O texto fica guardado como "narrativa" (superfície).
    *   O vetor passa por projeção e se incorpora ao **holograma** por convolução (memória profunda).
5.  **Crescimento**: agora a VIVA "sente" o conceito de tempo como o Llama, mas integrado ao modelo que ela tem de si mesma.

## 4. Por que isso funciona
- **Eficiência**: rodar um modelo de 8B quantizado na própria máquina custa pouco.
- **Privacidade**: nenhum dado sai da máquina.
- **Poder**: a VIVA ganha a "sabedoria" de um treino de 15T de tokens sem precisar treinar.

## 5. Próximos passos
Feito: o crate `native/viva_llm`, o carregamento de GGUF, a extração dos vetores, a projeção e a compressão.

1.  Deixar uma alma decidir quando perguntar, e o quê.
2.  Guardar a resposta na memória dela, como narrativa e como holograma.
3.  Medir se isso muda o comportamento dela.
