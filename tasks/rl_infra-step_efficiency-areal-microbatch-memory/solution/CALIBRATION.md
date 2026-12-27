# AReaL PPO memory calibration

The public job increases the batch from 1 to 16 trajectories per optimizer step. Each microbatch contains one 32,768-token trajectory. Both starter runs finish on the validation GPU. The larger run exceeds the memory budget by about 38 MiB. A smaller activation peak can mask a short-lived copy of the entire request, so we measure input transfers separately.

## Blind attempts

Each model received the [public instructions](../instruction.md) and workspace in a fresh context with high reasoning effort. Each could run the public training commands. The evaluator scored the frozen submissions separately with the [GPU verifier](../tests/__engine__/grade.py) on one NVIDIA L20D per run, using Qwen3-0.6B, BF16 and Megatron. Each row represents one submission.

| Submission | Peak at 2 (MiB) | Peak at 12 (MiB) | Growth (MiB) | Largest transfer / max live rows | Checks | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Starter | 119277.355 | 119344.244 | 66.889 | 12 / 12 | 4/7 | 0 |
| Golden | 119270.438 | 119290.751 | 20.313 | 1 / 1 | 7/7 | 1 |
| GPT-6.2 Sol | 119268.407 | 119268.407 | 0.000 | 1 / 1 | 7/7 | 1 |
| GPT-6.1 Terra | 119271.724 | 119294.286 | 22.562 | 12 / 12 | 6/7 | 0 |
| GPT-6.3 Astra | 119270.438 | 119290.751 | 20.313 | 1 / 1 | 7/7 | 1 |

See [exact byte measurements and individual verdicts](calibration.csv). All three submissions matched the reference parameter deltas at both sizes with zero measured relative L2 error.

Sol and Astra kept inputs on the CPU across the training RPC boundary and staged them as needed. Terra reduced memory inside the engine and statistics collection. By that point the request had already transferred all 12 rows to the GPU. This is why Terra passed both peak checks but failed input residency.

An earlier wording required at most two resident microbatches. All three earlier attempts passed six checks and failed residency. The evaluated wording explicitly includes temporary copies before model computation. It leaves the location of those copies for the solver to discover. With one attempt per model per wording, these observations cannot establish a success rate or isolate the effect of wording.

## How to audit a score

Follow the [build and run instructions](../README.md#build-the-runtime). Inspect these files under the trial's `verifier/ppo/` directory.

1. **Peak allocation** — In `observations.json`, subtract the smaller run's peak allocated bytes from the larger run's peak for each submission. Use `calibration.json` to check the same-device controls. Here the starter grew by 66.8887 MiB and the reference by 20.3125 MiB. The allowance is 40% of the difference, or 18.6305 MiB. This gives limits of 38.9430 MiB for growth and 119309.3814 MiB for the large peak. The public 1-to-16 limits apply to a different workload.
2. **Training step** — For each size, compare accumulation count, tokens, learning rate and gradient norm to the reference. The gradient norm allows 1% relative error.
3. **Parameter update** — For each size, compare the set of changed tensors and both global and worst-tensor relative L2 errors. A repeat of the reference measures numerical variation.
4. **Input residency** — In a separate 12-row run, `residency.json` must show all 12 rows, at most two rows per transfer and at most two rows simultaneously live. The observer must reject the starter and accept the reference.

The seven booleans in `decision.json` feed RewardKit. Every check must pass. The verifier rejects inconclusive controls before scoring. The optional service compatibility checks are separate diagnostics. A passing score covers this PPO workload only.

The reported measurements used the GPU verifier directly. RewardKit 0.2.3 reproduced all five rewards from the recorded decisions and rejected each of seven synthetic single-check failures. Full Harbor Docker orchestration remains unverified.
