# Training history

SCG-LM V2.1 descends from the 45B-token V2 base. The 13B-token V1 run served as a comparison. Both generations used the same 46,346,752-parameter architecture.

| Phase | Result | Evidence |
| --- | --- | --- |
| V1 baseline | Scratch training to 1B tokens, then continuations to 12B and 13B. The 13B base reached 46.96% mean accuracy and 25.52 WikiText-103 perplexity. | [Run status](runs/continuation_13b/status.json) · [Official evaluation](artifacts/phase_evaluation_v1/attempts/official_13b/01/output/summary.json) |
| V2 corpus, Sep 29 | Prepared 22.45B unique tokens across six sources and retained the V1 tokenizer after testing replacements. | [Preparation report](v2/phases/preparation/REPORT.md) · [Tokenizer study](v2/data/rich_v1/tokenizer_study/decision.json) |
| 1B-token pilot, Sep 29 | The development proxy averaged 43.31% against V1’s 42.91%. The pilot cleared the registered threshold, with a margin within sampling noise. | [Pilot report](v2/phases/pilot_1b/REPORT.md) |
| Main run, Sep 29–Oct 1 | Trained on 44,999,966,720 targets in 31.9 hours on one H100. After a validation error at update 10,000, training resumed from update 8,000. | [Run report](v2/phases/main/REPORT.md) · [Run record](v2/runs/main/run.json) |
| Base selection, Oct 1 | A quality-weighted decay improved development accuracy by 0.07 points against a required 0.5. The standard decay produced the selected V2 base. | [Decay comparison](v2/phases/anneal_quality/REPORT.md) · [Frozen selection](v2/phases/final_selection/selection.json) |
| Task tuning, Oct 1 | Three epochs of benchmark training questions with replay raised official mean accuracy to 52.76%. WikiText-103 perplexity rose to 25.46. | [Task-tuning report](v2/phases/task_tune/REPORT.md) |
| Weight interpolation, Oct 1 | A 50/50 blend of V2 and the tuned checkpoint passed the Wikipedia guard. Its official mean accuracy was 49.60% and perplexity was 24.09. | [Interpolation study](v2/phases/wiseft/REPORT.md) |
| Submission, Oct 1 | Dave Maxuell selected the fully tuned V2.1 after seeing the official results, overriding the registered Wikipedia guard. | [Adoption record](v2/phases/task_tune/ADOPTION.json) · [Submitted weights](https://huggingface.co/davemaxuellkr/Global-Innovation-Build-Challenge-V2) |
| Follow-up, Oct 1 | Stronger tuning, checkpoint averaging and a full-data retrain failed the combined development criteria. V2.1 remained the submission. | [Round-two results](v2/phases/round2/REPORT.md) |

For V1 tuning, preference learning, replay and the other experiments that informed these decisions, see the [experiment notes](FAILED_APPROACHES.md). The [original dated journal](https://github.com/davemaxuell/Global-Innovation-Build-Challenge-V2/blob/bce388e90a646e4fb089b24be2fe03f8ac35cf30/TRAINING_PHASES.md) preserves the launch-by-launch record.
