# Released checkpoints

Both releases are 46,346,752-parameter English text-completion models. Each directory contains the tokenizer, model configuration and training provenance. Download the matching weights into that directory before loading it offline.

| Checkpoint | Training | Source and verification |
| --- | --- | --- |
| [v2_1](v2_1/) · submitted | V2 base plus three epochs on benchmark training questions with replay | [Hugging Face](https://huggingface.co/davemaxuellkr/Global-Innovation-Build-Challenge-V2) · [File hashes](ADOPTION_2026-10-01.json) |
| [v2_best](v2_best/) · base | Scratch pretraining on 45B next-token targets | [Hugging Face](https://huggingface.co/davemaxuellkr/scglm-v2-46m) · [File hashes](SELECTION_2026-10-01.json) |

From the repository root, after [installing the pinned packages](../README.md#try-the-submitted-model), run the following commands.

```bash
hf download davemaxuellkr/Global-Innovation-Build-Challenge-V2 model.safetensors --local-dir checkpoints/v2_1
hf download davemaxuellkr/scglm-v2-46m model.safetensors --local-dir checkpoints/v2_best
PYTHONPATH=src python scripts/verify_v2.py --checkpoint v2_1 --load
PYTHONPATH=src python scripts/verify_v2.py --checkpoint v2_best --load
```

The verifier hashes the checkpoint files, checks the recorded selection or adoption decision, and runs a CPU forward pass with the loaded weights. These are inference exports. Resuming the original optimizer trajectory requires the training run’s optimizer and RNG state.

V2.1 was chosen after its official scores were observed. Comparing it with V2 base shows the effect of task tuning on both benchmark accuracy and held-out text prediction. [Adoption decision](../v2/phases/task_tune/ADOPTION.json) · [Base selection](../v2/phases/final_selection/selection.json)
