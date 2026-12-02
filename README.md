# SCG-LM · a 46M-parameter language model

**Bronze in Foundational LLM Development at the 2026 Global Innovation Build Challenge V2.** Dave Maxuell trained this English model from scratch under the track’s 50M-parameter cap. It completes text and ranks answers to multiple-choice questions.

## Model releases

| Checkpoint | Training | Hugging Face |
| --- | --- | --- |
| **SCG-LM V2.1** · submitted | V2 fine-tuned on benchmark training splits | [Model card][v21-card] · [Files and weights][v21-files] |
| **SCG-LM V2** · base | Pretrained from scratch on 45B next-token targets | [Model card][v2-card] · [Files and weights][v2-files] |

[Run V2.1 locally](#try-the-submitted-model) · [Verify checkpoint hashes](checkpoints/README.md)

## Competition

[Official GIBC V2 event](https://gibc-v2.devpost.com/) · [Foundational LLM track](https://gibc-9eb4d.web.app/topic-llm.html) · [SLM_v2.1 winning entry (Bronze)](https://devpost.com/software/slm_v1) · [Project gallery](https://gibc-v2.devpost.com/project-gallery) · [Video demo](https://www.youtube.com/watch?v=5DqfGsqwrLk)

<p align="center">
  <a href="https://gibc-9eb4d.web.app/"><img src="v2/submission/readme/competition.png" width="380" alt="The official Global Innovation Build Challenge V2 website, with its globe and GIBC V2 logo."></a>
  <a href="https://devpost.com/software/slm_v1"><img src="v2/submission/readme/winning-entry.png" width="380" alt="The Devpost entry lists Bronze (one per track) for Global Innovation Build Challenge V2 and credits Dave Maxuell."></a>
</p>

## What does a 46M-parameter model choose?

We gave both checkpoints the same unfinished sentence and four possible endings. Each model scored the endings and picked the one it found most likely.

![Given a woman putting a kettle on the stove, V2 chose “takes the stove apart with a hammer.” The submitted V2.1 chose “waits for the water to boil and pours it over a tea bag.”](v2/submission/readme/model-demo.png)

The three hand-written examples also show where the model struggles. Both versions correctly picked carbon dioxide as the gas plants take in, and both chose a sunny window over an ice-filled cooler for storing ice cream. [All answers and scores](v2/submission/demo_choices.txt) · [Run the scoring demo](scripts/demo_choices.py)

## What changed after fine-tuning?

V2 learned from **45 billion next-token targets on one H100 in 31.9 hours**. We fine-tuned that base model for another 20.5 minutes on benchmark training questions. The submitted V2.1 raised mean accuracy across four tasks from **47.12% to 52.76%**. It also became worse at predicting held-out Wikipedia text, where perplexity rose from **23.85 to 25.46** (lower is better).

![V1, V2 base and V2.1 compared on four benchmarks and WikiText-103. HellaSwag showed the largest accuracy gain from V2 to V2.1, from 28.85% to 39.15%.](v2/submission/figures/fig5_results.png)

We chose V2.1 after seeing its official scores. It exceeded our pre-registered limit for degradation on Wikipedia. The V2 base is the reference for performance from pretraining alone. [Selection decision](v2/phases/task_tune/ADOPTION.json) · [Evaluation configuration](configs/evaluation.json)

<details>
<summary>Exact benchmark scores, training splits and selection criteria</summary>

| Model | HellaSwag | ARC-Easy | PIQA | WinoGrande | Mean accuracy | WikiText-103 perplexity ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V1 baseline (13B tokens) | 28.48 | 46.59 | 62.08 | 50.67 | 46.96 | 25.52 |
| V2 base (45B tokens) | 28.85 | 47.39 | 60.77 | 51.46 | 47.12 | **23.85** |
| **V2.1 (submitted)** | **39.15** | **54.12** | **65.34** | **52.41** | **52.76** | 25.46 |

Accuracy is zero-shot raw accuracy (%) from lm-evaluation-harness v0.4.12. WikiText-103 validation perplexity uses a context of 1,024 tokens and a stride of 512. V2.1 trained on the training splits of HellaSwag, ARC-Easy, ARC-Challenge, PIQA and WinoGrande. We excluded evaluation splits and removed detected overlaps. [Pinned evaluation configuration](configs/evaluation.json)

Our guard allowed a 0.01 increase in Wikipedia bits per byte. V2.1 increased it by 0.028, with perplexity 6.8% higher than V2. A 50/50 weight blend passed the guard with 49.60% mean accuracy and 24.09 perplexity. We selected the base checkpoint using development data before seeing its official scores. Its mean accuracy gain over V1 falls within the per-task standard errors. [V2.1 scores](v2/phases/task_tune/v2_1_evaluation.json) · [50/50 blend scores](v2/phases/wiseft/blend_evaluation.json)

![Development accuracy versus Wikipedia cost for fine-tuned candidates and blends with the base model.](v2/submission/figures/fig6_tradeoff.png)

</details>

## Inside the training run

The submission video shows how the corpus, training loop and evaluation fit together. Select the frame to watch it.

[![Watch the submitted SCG-LM demo on YouTube. The frame shows held-out loss falling from 3.17 to 2.97 during the final learning-rate decay.](v2/submission/readme/demo-video.jpg)](https://www.youtube.com/watch?v=5DqfGsqwrLk)

We trained a 12-layer transformer from random initialization. Sharing the input embedding with the output layer left room for the decoder blocks under the 50M cap. We kept that architecture from V1 and changed the data and trainer. Compiling the training step and processing 64 sequences per microbatch brought throughput from about 137,000 to 395,000 tokens per second. [Training throughput figures](v2/submission/figures/fig1_key_numbers.data.json)

![Architecture of the 12-layer decoder and a breakdown of its 46,346,752 parameters.](v2/submission/figures/fig8_architecture.png)

<details>
<summary>See the corpus, pipeline and full training curve</summary>

The corpus contained 22.45B unique tokens from DCLM, FineWeb-Edu, Wikipedia, StackExchange, Project Gutenberg and a targeted web-text slice. A classifier trained on benchmark training splits selected the targeted slice (15% of the mix). We deduplicated text, excluded 13-word overlaps with benchmark splits and WikiText-103, and blocked wikiHow and Instructables. [Data sources and licenses](v2/submission/BUILT_WITH.md)

![Unique tokens and share of training by corpus source.](v2/submission/figures/fig2_corpus.png)

We kept the V1 tokenizer and AdamW optimizer after registered checks. A warmup and stable learning rate preceded a linear decay over the final 10% of training. [Training configuration](v2/configs/main.json)

![Pretraining loss and held-out negative log-likelihood over the 45B-token run.](v2/submission/figures/fig4_training_curve.png)

![Five stages from corpus preparation through base-model selection, task tuning and official evaluation.](v2/submission/figures/fig0_pipeline.png)

</details>

<details>
<summary>Model specifications, parameter counts and compute</summary>

| Specification | Value |
| --- | --- |
| Type | Decoder-only causal transformer (`LlamaForCausalLM`), pre-norm |
| Parameters | 46,346,752 total; 37,958,144 non-embedding |
| Layers | 12 |
| Hidden size | 512 |
| Attention | Causal multi-head self-attention: 8 query heads and 8 key/value heads (no grouped-query sharing), head dimension 64, PyTorch SDPA |
| Feed-forward | SwiGLU: gate and up projections 512 → 1,376, down projection 1,376 → 512, SiLU activation |
| Normalization | RMSNorm (ε = 1e-5) before attention and before the feed-forward, plus a final RMSNorm |
| Position encoding | Rotary position embeddings (RoPE), θ = 10,000 |
| Context length | 1,024 tokens |
| Vocabulary | 16,384 tokens, byte-level BPE trained from scratch; pad 0, bos 1, eos 2, unk 3 |
| Embeddings | The input embedding and the output head share one 16,384 × 512 matrix |
| Bias, dropout | None: no bias in any projection, dropout 0 |
| Initialization | Random normal (std 0.02), seed 20260923; no pretrained weights |
| Weights | FP32 safetensors, 185 MB |

**Parameters by component**

| Component | Shape | Parameters | Share |
| --- | --- | ---: | ---: |
| Token embedding = LM head (tied) | 16,384 × 512 | 8,388,608 | 18.1% |
| Attention: q, k, v, o projections | 12 × 4 × 512 × 512 | 12,582,912 | 27.1% |
| Feed-forward: gate, up, down | 12 × 3 × 512 × 1,376 | 25,362,432 | 54.7% |
| RMSNorm weights | (24 + 1) × 512 | 12,800 | 0.03% |
| **Total** | | **46,346,752** | 3,653,248 under the 50,000,000 cap |

**Compute**

| | |
| --- | --- |
| Pretraining tokens | 44,999,966,720 (about 971 per parameter) |
| Pretraining compute | About 1.25 × 10<sup>19</sup> FLOPs (6·N·D with N = all parameters; attention FLOPs not included) |
| Fine-tuning (V2.1) | 41.2M task tokens + 61.0M replay tokens, about 0.2% of the pretraining compute |
| Inference | About 93 MFLOPs per generated token (2·N); KV cache 48 KiB per token in FP32 (2 × 12 layers × 512 × 4 bytes) |
| Hardware, software | One NVIDIA H100 NVL; PyTorch 2.10 (CUDA 12.8), Transformers 5.5.4; BF16 autocast with FP32 master weights |

</details>

## Try the submitted model

From the repository root, install the pinned packages in a Python 3.10 environment.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

Run this example to generate a text continuation on CPU. The tokenizer and weights download from Hugging Face on first use.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "davemaxuellkr/Global-Innovation-Build-Challenge-V2"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo).eval()
prompt = tokenizer("The water cycle begins when", return_tensors="pt")
tokens = model.generate(**prompt, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(tokens[0], skip_special_tokens=True))
```

To run the comparison shown above from a fresh checkout, download both weight files into the checkpoint directories that already contain their configurations and tokenizers.

```bash
hf download davemaxuellkr/Global-Innovation-Build-Challenge-V2 model.safetensors --local-dir checkpoints/v2_1
hf download davemaxuellkr/scglm-v2-46m model.safetensors --local-dir checkpoints/v2_best
PYTHONPATH=src python scripts/demo_choices.py
```

Run the CPU tests with `python -m pytest`. To verify the downloaded weights and run an offline forward pass, follow the [checkpoint verification instructions](checkpoints/README.md).

<details>
<summary>Repository map</summary>

| Path | Contents |
| --- | --- |
| [src/scglm](src/scglm/) · [src/scglm_v2](src/scglm_v2/) | Core model, token streams, corpus preparation, training and evaluation |
| [scripts](scripts/) · [configs](configs/) · [tests](tests/) | Demos, verification, run configuration and CPU tests |
| [v2](v2/) | Run configurations, corpus manifests, phase records and submission figures |
| [checkpoints](checkpoints/) | Tokenizers, configurations, file hashes and download instructions for the two released models |

</details>

## License and credits

Project code and documentation use the [MIT License](LICENSE). Dataset-derived records keep their source terms. The evaluation harness keeps its upstream license. [Dataset licenses](v2/submission/BUILT_WITH.md) · [V2.1 model card][v21-card] · [V2 base model card][v2-card]

Claude (Anthropic) assisted V2 research, implementation, tests and documentation. Codex/ChatGPT assisted V1 and this README. Competition and award screenshots are excerpts from the organizers’ site and Devpost. The video thumbnail comes from the submitted demo.

[v21-card]: https://huggingface.co/davemaxuellkr/Global-Innovation-Build-Challenge-V2
[v21-files]: https://huggingface.co/davemaxuellkr/Global-Innovation-Build-Challenge-V2/tree/main
[v2-card]: https://huggingface.co/davemaxuellkr/scglm-v2-46m
[v2-files]: https://huggingface.co/davemaxuellkr/scglm-v2-46m/tree/main
