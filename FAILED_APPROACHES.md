# Experiments that changed the model choice

The same checkpoint can score better on multiple-choice questions and assign lower probability to ordinary English text. We measured both when deciding which SCG-LM checkpoint to release.

## Experiments on the competition model

| Experiment | Observed result | Decision |
| --- | --- | --- |
| A13 · Quality-weighted final decay | Giving more weight to educational text in the final 10% of training improved the development proxy by 0.07 points. The pre-registered threshold was 0.5. | Kept the standard decay for the V2 base. [Comparison](v2/phases/anneal_quality/REPORT.md) · [Selection](v2/phases/final_selection/selection.json) |
| A14 · Benchmark task tuning | Official mean accuracy rose from 47.12% to 52.76%. WikiText-103 perplexity rose from 23.85 to 25.46. Even with replay, the tuned checkpoint exceeded the Wikipedia guard. | The registered rule retained V2. Dave Maxuell selected V2.1 for submission after seeing the official scores. [Report](v2/phases/task_tune/REPORT.md) · [Adoption record](v2/phases/task_tune/ADOPTION.json) |
| Weight interpolation | A 50/50 blend passed the guard and reached 49.60% official mean accuracy at 24.09 perplexity. | Retained as a comparison. [Interpolation report](v2/phases/wiseft/REPORT.md) |
| A15 · Longer tuning, checkpoint averaging and full-data retraining | A stronger arm reached 57.31% on the held-out selection half, up from 53.67% for V2.1. It also lost ground on Wikipedia. The full-data retrain reached 1.0153 bits per byte against V2.1’s 1.0116. | Kept V2.1. The follow-up used development scores and did not run another official evaluation. [Report](v2/phases/round2/REPORT.md) · [Final check](v2/phases/round2/final.json) |

## Earlier experiments on V1

| Study | Finding |
| --- | --- |
| A01–A02 · Instruction tuning without replay | The mixed-data arm reached 49.10% on a procedural instruction panel, but WikiText-103 perplexity worsened from 25.52 to 27.63. |
| A03–A06 · Preference optimization and online reinforcement learning | Small-scale DPO changed procedural accuracy by −0.05 points (95% paired interval −1.12 to +0.98). Larger DPO runs finished 6.46–9.91 points below their immediate SFT parents on the three-domain development measure. Positive-only tuning and the online RL pilots also failed to improve on their parents. |
| A07 · Output-head adapter | Science and commonsense confirmation accuracy was 15.36% for the adapter, 15.47% for the base and 17.46% for full SFT. The paired intervals included zero. |
| A08–A09 · Knowledge-heavy SFT and choice discrimination | Knowledge-heavy tuning improved development accuracy from 16.07% to 19.54%, but its worst-source loss exceeded the retention threshold. In the separate choice study, the control hit its stopping rule at update 8, before the choice-loss candidate trained. |
| A10–A12 · Data filtering and matched-update RL | A seed mismatch stopped the first filtering run before any optimizer update. In the corrected run, curated data scored 0.20 points below random sampling and had worse held-out loss on each source. The matched-update RL comparison established no difference. |

The [original experiment log](https://github.com/davemaxuell/Global-Innovation-Build-Challenge-V2/blob/bce388e90a646e4fb089b24be2fe03f8ac35cf30/FAILED_APPROACHES.md) records the recipes, budgets, uncertainty intervals and individual stopping criteria. The [training history](TRAINING_PHASES.md) puts these studies in order.
