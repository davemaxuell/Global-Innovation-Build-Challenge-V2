# V2 experiment records

The V2 base was pretrained on 45B next-token targets. The submitted V2.1 checkpoint adds benchmark task tuning. This directory contains the evidence for both stages and the alternatives evaluated along the way.

| Directory | What to look for |
| --- | --- |
| [configs](configs/) and [PLAN.md](PLAN.md) | Training configuration and the pretraining decision rules |
| [data](data/) | Corpus manifest, classifier metrics, tokenizer comparison and task-tuning counts |
| [phases](phases/) | Registrations, measurements and decisions for each experiment |
| [runs/main](runs/main/) | Main run fingerprint, progress samples, milestones, and the launch source snapshot |
| [reports](reports/) | Evaluation rehearsal and validation history |
| [submission](submission/) | Presentation figures, numerical chart data, demo transcript and dataset credits |

The pilot and annealing runs shared the same core source and configuration snapshot as the [main run](runs/main/snapshot/). The pilot also shared its [V2 source snapshot](runs/main/snapshot_v2/). The annealing run’s [distinct V2 snapshot](runs/anneal_quality/snapshot_v2/) is preserved separately.

[Training history](../TRAINING_PHASES.md) · [Reproduction guide](../CURRENT_PIPELINE.md) · [Released checkpoints](../checkpoints/README.md)
