# Architecture Map

The model follows the decoder-only GPT pattern. Every position predicts the token immediately to its right, so the training pair is `x[t] → y[t]`, where `y` is the input sequence shifted by one position.

```mermaid
flowchart TD
    A[Text] --> B[CharTokenizer.encode]
    B --> C[Token IDs]
    C --> D[Token Embedding]
    P[Position IDs] --> E[Position Embedding]
    D --> F[Add embeddings]
    E --> F
    F --> G[Pre-LN Transformer Block]
    G --> H[Repeat n_layer times]
    H --> I[Final LayerNorm]
    I --> J[Linear vocabulary head]
    J --> K[Logits]
    K --> L[Cross-entropy against shifted targets]

    G --> G1[LayerNorm]
    G1 --> G2[Causal multi-head self-attention]
    G2 --> G3[Residual add]
    G3 --> G4[LayerNorm]
    G4 --> G5[4x MLP with GELU]
    G5 --> G6[Residual add]
```

## Reference-diagram corrections

A simplified Transformer diagram may show attention followed by normalization and a feed-forward network. The implementation makes the residual structure explicit and uses the GPT-style pre-normalization order:

```text
x = x + attention(layer_norm_1(x))
x = x + mlp(layer_norm_2(x))
```

The causal mask is a lower-triangular boolean buffer. At time position `t`, scores for positions greater than `t` are replaced with the minimum representable floating-point value before softmax. This makes the next-token objective autoregressive during both training and generation.

The output projection shares its weight matrix with the token embedding. Weight tying reduces parameters and is a common language-model design choice; it also makes the relationship between input token representations and output vocabulary scores visible in the code.
