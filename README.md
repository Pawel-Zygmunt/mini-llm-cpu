# mini-llm-cpu

This repo trains a tiny language model **on a laptop-class CPU** with the architecture and optimizer tricks used by current frontier and speedrun models. The goal is a proof that this recipe beats a classic GPT-2-style setup when compute is tiny. It is not meant to be a useful assistant.

* **`train.py`**: about 5.8M params, **5 minutes** on 4 CPU cores. It writes coherent, grammatical children's stories (TinyStories).
* **`train_chat.py`**: about 17M params, **a few hours** on CPU. It is a small chat model trained on stories, educational web text and synthetic conversations, which you can talk to with `chat.py`.

Everything is plain PyTorch with no custom kernels, so it runs on Linux x86 and Apple Silicon.

```
Once upon a time, there was a little boy named Tim. Tim was a sleepy boy. He liked to watch his favorite
color. One day, he saw a shiny rock in the park. Tim was excited and wanted to play with it. Tim tried to
show his mom the rock, but it was hard. He pushed and pulled, but the rock was gone. Tim was very sad. But
then, his friend, a cat named Lily, came over to play.
```
*The 5-minute model (`checkpoints/tinystories_5min.pt`), prompt "Once upon a time".*

---

## Quick start

```bash
pip install -r requirements.txt

# 1) 5-minute TinyStories model
python prepare_tinystories.py          # downloads 300 MB of TinyStories, trains a 4k BPE, ~1 min
python train.py                        # 5 min (wall clock, compile time included)
python sample.py checkpoints/tinystories_5min.pt "Once upon a time" "The dog was sad because"

python train.py --preset gpt2 --name gpt2_baseline    # the baseline, for comparison
python train.py --muon 0 --name no_muon               # modern architecture, plain AdamW

# 2) chat model (a few hours)
python prepare_chat.py                 # ~2.6 GB download, ~5 min tokenisation, ~8 GB RAM
python train_chat.py --hours 4         # resumable: if interrupted, run the same command again
python chat.py                         # interactive chat
```

Pretrained weights are included, so you can sample or chat without training 

```bash
python sample.py checkpoints/tinystories_5min.pt "Lily wanted to"
python chat.py checkpoints/chat17m.pt "Hi! Can you tell me a short story about a cat?"
```

---

## Results: 5-minute runs on TinyStories

**Hardware:** a cloud container with 4 vCPU (Intel Xeon, 2.1 GHz, AMX-BF16), 15 GB RAM and no GPU.

**Setup:** every run has the same 5.8M params, the same 5-minute wall-clock budget (torch.compile included), the same data and tokenizer, and the same eval (512k held-out tokens).

| Run | Tokens seen | Val loss | Bits per byte |
|---|---|---|---|
| **modern architecture + Muon** (`python train.py`) | 4.55M | **2.08** | **0.744** |
| modern architecture + AdamW (`--muon 0`) | 5.66M | 2.45 | 0.876 |
| GPT-2 / nanoGPT baseline (`--preset gpt2`) | 5.23M | 3.14 | 1.125 |
| modern + Muon on FineWeb-Edu instead of TinyStories | 4.59M | 4.35 | 1.819 |

**Where the gain comes from:**
- The architecture alone takes val loss from 3.14 to 2.45.
- Muon then takes it from 2.45 to 2.08, even though Newton-Schulz costs about 20% of throughput on CPU.
- The baseline sees *more* tokens per second and still ends far behind.

**FineWeb-Edu:** the same model learns English syntax and scientific vocabulary there but produces no meaning in 5 minutes. Simple data (TinyStories) is what makes a 6M model look smart.

### LR sweep (1.5-minute runs, val loss)

| Muon LR | Adam LR (embeddings) | Extra | Val loss |
|---|---|---|---|
| 0.03 | 0.01 | | 2.91 |
| **0.03** | **0.03** | | **2.54** |
| 0.05 | 0.01 | | 2.78 |
| 0.05 | 0.03 | | 2.69 |
| 0.05 | 0.10 | | 2.62 |
| 0.03 | 0.01 | hashed bigram embedding | 2.89 |
| 0.05 | 0.03 | hashed bigram embedding | 2.77 |

**GPT-2 baseline AdamW LR:** 2e-3 gives 4.55, 6e-3 gives 4.81 and 1e-2 gives 4.97. A higher LR is *worse* without QK-norm and zero-init.

The single biggest hyperparameter win was a **3× higher LR for the (std-1, tied) embedding** in AdamW.

## Results: the 4-hour chat model

`python train_chat.py --hours 4` on the same 4 vCPUs: 17.3M params, 4,135 steps, **68M tokens** (about 4 tokens per parameter, so heavily under-trained by Chinchilla standards).

| Step | Time | Tokens | Val loss TinyStories | Val loss FineWeb-Edu | Val loss chat (assistant tokens) |
|---|---|---|---|---|---|
| 1000 | 1.0 h | 16M | 2.04 | 4.31 | 3.23 |
| 2000 | 1.9 h | 33M | 1.84 | 4.01 | 2.84 |
| 3000 | 2.9 h | 49M | 1.71 | 3.79 | 2.59 |
| 4000 (annealing) | 3.9 h | 66M | 1.64 | 3.71 | 2.32 |
| **final** | 4.0 h | 68M | **1.60** | **3.74** | **2.30** |

The chat loss drops fastest in the last quarter, which is the annealing phase (chat-heavy data, assistant-only loss, LR decaying to 0).

Unedited samples (`chat.py`, temperature 0.3–0.6, one turn each):

```
you> Hello!
bot> Hello! How can I help you today?

you> Tell me a story about a little dog.
bot> The story is about a young dog named Max. Max loved to play and run around in the park, but he also
     loved to explore the world with his friends. One day, while Max was playing, he saw something new. It
     was a big box with a picture of a cat on it. Max thought it was the cat's toy! He wanted to see what
     was inside the box...

you> What should I do if I feel sad?
bot> It's natural to feel sad when you're feeling sad. It can be a sign of a sadness, a fear of being alone,
     or anger in your mind. However, it's essential to approach this situation with empathy and
     understanding.

you> What is the capital of France?
bot> The capital of France is the capital of France. It's a beautiful capital, with its own unique style and
     style. The capital of France is famous for its rich history, art, and cultural significance.

you> What is 2 + 3?
bot> You can start by asking your question to answer the questions of 3 + 4 or 6.
```

**What it can and cannot do.** It has learned the *form* of an assistant: greetings, turn-taking, stopping at `<|end|>`, markdown lists, empathetic phrasing. It tells coherent little stories. It has essentially **no facts and no arithmetic**: 17M parameters and 68M tokens are far too little for knowledge. To go further, the cheapest steps are more hours (it is far from converged) and a larger model once you have the time budget for about 20 tokens per parameter.

---

## Methodology

### 1. Research: what the newest models do, and what survives at 5M params

Before writing code we surveyed current architectures and the training "speedruns". The sources are listed at the bottom.

| Source | Ideas taken |
|---|---|
| **Qwen3 / Qwen3-Next / Qwen4** | RMSNorm pre-norm, RoPE, **QK-norm**, **sigmoid output gate on attention** (Qwen3-Next/Qwen4 "gated attention"), deep-and-thin shapes, tied embeddings for small sizes |
| **Gemma 2/3** | logit soft-capping, QK-norm |
| **modded-nanogpt speedrun** (GPT-2-quality in ~40 s on 8×H100) | **Muon**, **ReLU²** MLP, **zero-init output projections**, **x0 / embedding skip into every block**, **"smear"** one-token look-back, softcap, momentum warmup, long LR cooldown |
| **nanochat (Karpathy)** | Muon + AdamW split, param-free RMSNorm, softcap 15, separate LRs per parameter group |
| **Moonshot "Muon is scalable" / Kimi K2** | Muon works as an AdamW replacement; QK-clip / QK-norm keeps attention logits stable |
| **OpenAI Parameter Golf** (best model in 16 MB, 10 min) | cheap n-gram/bigram features and weight sharing pay off per parameter. We tested a hashed bigram embedding, and it did *not* help here |
| **TinyStories paper** | models of 1–10M params can write fluent English if the data is simple enough |
| **MobileLLM** | under 1B params, depth beats width; embedding sharing matters |
| **Cramming / Chinchilla** | under a fixed compute budget, maximise useful tokens per second; don't over-size the model |
| **HF Smol Training Playbook, WSD papers** | warmup-stable-decay schedule, linear decay to zero, no dropout, z-loss/softcap for stability |
| **Anthropic interpretability** (superposition, attention sinks) | explains *why* gating and sinks matter, but gives no architecture recipe. We found no credible "leaks" about frontier training recipes |

**Deliberately not used.** Each of these only pays off at large scale or long context, and on a CPU at 5M params it only costs speed:
- MoE (shared experts, aux-loss-free routing)
- MLA
- DeepSeek sparse attention
- Gated DeltaNet / linear-attention hybrids
- sliding-window attention
- multi-token prediction
- FP8
- huge vocabularies

### 2. Architecture (`model.py`)

```
tokens -> tied embedding (std 1) -> [+ smear: sigmoid-gated previous-token embedding] -> RMSNorm = x0
for each of L blocks:
    x = λ0·x + λ1·x0                                   # learned scalars, λ = (1, 0) at init
    h = RMSNorm(x)
    q, k, v = W_qkv h ;  q, k = RMSNorm(q), RMSNorm(k)  # QK-norm
    q, k = RoPE(q), RoPE(k)
    y = causal_SDPA(q, k, v) * sigmoid(W_g h)           # per-head output gate (Qwen3-Next / Qwen4)
    x = x + W_o y                                        # W_o zero-initialised
    x = x + W_down relu(W_up RMSNorm(x))^2               # ReLU², W_down zero-initialised
logits = 15·tanh( (RMSNorm(x) · E^T) / sqrt(d) · 4 / 15 )   # tied head + softcap 15
```

* **Linear layers:** none of them have biases, and dropout is 0. We train for well under one epoch, so regularisation only costs loss.
* **Embeddings:** the embedding is tied with the output head. A 4k vocab × 256 is about 1M of 5.8M params, so untying would waste parameters at this size.
* **Initialisation:** `N(0, 1/fan_in)` for weights, `N(0, 1)` for embeddings, and zeros for `W_o` and `W_down`. Every block therefore starts as the identity.
* **Model sizes:**
  * 5-min model: d=256, L=6, H=4 (head dim 64), T=256, V=4096.
  * Chat model: d=384, L=8, H=6, T=512, V=8192.

### 3. Optimizer: Muon + AdamW (`model.py: Muon, make_optimizers`)

* **Muon** handles every hidden 2D matrix (qkv, o, up, down).
  * Settings: Nesterov momentum, then 5 Newton-Schulz iterations with Keller Jordan's quintic coefficients `(3.4445, -4.7750, 2.0315)` in bf16, which orthogonalise the update.
  * Fused `qkv` is orthogonalised **per q/k/v slice**.
  * Rectangular matrices are scaled by `sqrt(max(1, rows/cols))`.
  * LR is 0.03, momentum warms up 0.85 → 0.95, and weight decay is 0.
* **AdamW** handles the embedding (LR 0.03), gains, gates and scalars (LR 0.06), with betas (0.8, 0.95), eps 1e-10 and wd 0.
* **Gradient clipping** at 1.0.

### 4. Schedule: by wall clock, not by steps

The run is defined by a **time budget**, and the LR multiplier is a function of `elapsed / budget`:
- warmup: 3% of the budget (1% for the chat model)
- constant LR
- **linear decay to 0 over the last 45%**, the WSD / "trapezoid" schedule (modded-nanogpt uses a cooldown of about 0.45)

Because it is tied to the clock, the same command uses the budget optimally on any machine. The baseline uses the standard nanoGPT warmup + cosine to 10%.

### 5. Making a CPU fast

* **bf16 autocast:** on CPUs with AMX/AVX512-BF16 (Xeon Sapphire Rapids+) and on Apple M-series it gives about **1.7×** over fp32. `train.py` turns it on automatically; force it with `--bf16 0/1`.
* **`torch.compile`:** about **1.4×**, mainly by fusing the many element-wise ops: RMSNorm, RoPE, ReLU², gates, softcap. The first compile takes 30–60 s; later runs hit the cache in about 8 s.
* **`F.scaled_dot_product_attention(is_causal=True)`:** uses the fused CPU flash-attention kernel.
* **Throughput** on 4 Xeon cores: about 15–18k tok/s for the 5.8M model, for the T=512 chat models a micro-benchmark gave 6.3k tok/s at 17M and 4.6k at 29M; the real 4-hour 17M run averaged 4.7k tok/s (data loading and evals included).
* **Profiling the uncompiled step** showed matmuls at about 22% and element-wise ops (`mul`, `copy`, `div`) at about 30%. That is why compile matters so much on CPU.

### 6. Data

* **TinyStories v2 (GPT-4):** synthetic children's stories with a 3–4-year-old's vocabulary. We use the first 300 MB, about 76M tokens.
* **Tokenizer:** byte-level BPE trained on the data, **4096** tokens for the 5-min model and **8192** with chat special tokens for the chat model. A small vocab keeps embedding and softmax cheap, and at 4.03 bytes/token it still compresses well.
* **Pre-tokenised:** the data is stored as `uint16` memmaps. Batches are random windows; sequences can cross document boundaries, separated by `<|eot|>`.

### 7. Chat model recipe (`train_chat.py`)

* **Model size:** 17.3M params, chosen with a Chinchilla-style estimate. 4 h at a benchmarked ~6k tok/s is about 90M tokens; the real run averaged 4.7k tok/s and saw 68M. Compute-optimal for that budget would be about 8–10M params, and 29M would be heavily under-trained, so 17M is a compromise that keeps some capacity for chat.
* **Data:**
  * TinyStories, 76M tokens.
  * FineWeb-Edu, 114M tokens from one shard of `sample/10BT`.
  * **SmolTalk (smol-smoltalk)**, 230k conversations built for models under 1B params.
  * **everyday-conversations**, 2.2k short small-talk chats, upsampled 20×.
* **Chat format:** `<|eot|><|user|>…<|end|><|assistant|>…<|end|>`, plus a per-token mask that marks assistant tokens.
* **Phase 1, the first 75% of time:** mixed pretraining (35% stories, 35% web, 30% chat) with loss on all tokens.
* **Phase 2, the last 25%: annealing / mid-training.** It runs inside the LR decay on a chat-heavy mix (15/15/70), with **loss only on assistant tokens**. This works as SFT merged into the cooldown, the way recent open models anneal on their highest-quality data.
* **Checkpoints and outputs:** a resumable checkpoint is written every 10 min. The final weights are stored in bf16 (35 MB).

---

## Files

| File | What it does |
|---|---|
| `model.py` | Model (`Config`, `GPT`), Muon, and the optimizer split |
| `common.py` | Downloads, WSD/cosine schedules, CPU setup |
| `prepare_tinystories.py` | TinyStories download, 4k BPE, tokenisation |
| `train.py` | 5-minute TinyStories training, with flags for every trick (`--qknorm 0`, `--gate 0`, `--smear 0`, `--x0 0`, `--relu2 0`, `--softcap 0`, `--bigram 1`, `--preset gpt2`, `--muon 0`) |
| `sample.py` | Story generation |
| `prepare_chat.py` | Data for the chat model (stories + FineWeb-Edu + chat) with assistant masks |
| `train_chat.py` | Chat model training, multi-hour and resumable |
| `chat.py` | Interactive chat |
| `checkpoints/` | Trained weights and tokenizers |

**Running on Apple Silicon:** this is a CPU-only project. On an M-series Mac the CPU path with bf16 works as is. `mps` would likely be faster for the 17M model, but it isn't wired in.

## Sources

* modded-nanogpt speedrun: https://github.com/KellerJordan/modded-nanogpt
* nanochat: https://github.com/karpathy/nanochat
* llama2.c TinyStories baselines: https://github.com/karpathy/llama2.c
* OpenAI Parameter Golf: https://openai.com/index/what-parameter-golf-taught-us/
* TinyStories: https://arxiv.org/abs/2305.07759
* Muon is Scalable for LLM Training (Moonshot): https://arxiv.org/abs/2502.16982
* Kimi K2 / MuonClip: https://arxiv.org/abs/2507.20534
* LLM architecture comparison (Qwen3/4, DeepSeek V3/V4, gpt-oss, Gemma, OLMo, SmolLM3): https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison and https://sebastianraschka.com/llm-architecture-gallery/
* Gated attention (Qwen): https://sebastianraschka.com/llm-architecture-gallery/gated-attention/
* MobileLLM: https://arxiv.org/abs/2402.14905
* Cramming: https://arxiv.org/abs/2212.14034
* Smol Training Playbook (Hugging Face): https://huggingfacetb-smol-training-playbook.hf.space/
* WSD schedules / cooldown: https://arxiv.org/abs/2405.18392, https://arxiv.org/abs/2502.15938
* Anthropic, Toy Models of Superposition: https://www.anthropic.com/research/toy-models-of-superposition
* Datasets: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [everyday-conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k)
