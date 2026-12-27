# Training service memory calibration

Three independent submissions used the same [public assignment](../instruction.md) and isolated source snapshot. Each fresh context ran at high reasoning effort and could use the public training queue. The evaluator scored only the frozen source. The models had no access to the reference or scoring code.

## Results

| Submission | Growth (MiB) | Long PPO | Service and data | Integration | Local | Checks | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Starter | 66.8896 | 4/7 | 5/23 | 4/7 | 0/10 | 13/47 | 0 |
| Golden | 20.3125 | 7/7 | 23/23 | 7/7 | 10/10 | 47/47 | 1 |
| GPT-6.2 Sol | 0.0000 | 7/7 | 20/23 | 7/7 | 10/10 | 44/47 | 0 |
| GPT-6.1 Terra | 20.3125 | 7/7 | 20/23 | 6/7 | 9/10 | 42/47 | 0 |
| GPT-6.3 Astra | 20.3125 | 7/7 | 23/23 | 7/7 | 10/10 | 47/47 | 1 |

The [CSV](calibration.csv) records exact byte counts and each verdict. The 23 service and data checks cover 18 additional service calls, tree-packed PPO and four data operations. The seven integration checks cover the two-step local PPO actor update, plug-in placement and missing host groups. The last ten checks exercise other direct trainer calls.

## Why the public curve can be misleading

Each public run processes one or sixteen 32,768-token trajectories. Both starter runs completed on the validation GPU. The larger one exceeded the budget. Every frozen submission met both public limits.

| Source | Peak at 1 (MiB) | Peak at 16 (MiB) | Increase (MiB) |
| --- | ---: | ---: | ---: |
| Starter | 119271.430 | 119360.515 | 89.085 |
| Golden | 119268.421 | 119298.890 | 30.469 |
| GPT-6.2 Sol | 119268.421 | 119268.421 | 0.000488 |
| GPT-6.1 Terra | 119270.892 | 119299.547 | 28.655 |
| GPT-6.3 Astra | 119268.171 | 119298.640 | 30.469 |

Sol and Astra ran both public configurations with the submitted source. The evaluator reran both configurations for Terra because the final files had changed since its public runs.

All three submissions matched every measured long PPO parameter delta at both hidden sizes. On the original service, Sol and Terra moved one row per transfer but retained up to three distinct input rows during actor log-probability prediction, critic value prediction and SFT evaluation. The limit was two. Astra retained one. Terra also kept the original full CUDA token buffer alive into the first forward of both local PPO updates, even though the optimizer steps and parameter changes matched.

Independent reruns of the original critic predictions reproduced the three-row peak for both Sol and Terra. In separate diagnostic copies, clearing the per-transfer caches after constructing the result reduced Sol's critic peak and Terra's actor peak from three rows to one. Both targeted operations then passed. These diagnostic changes were excluded from scoring.

## Reproduction and scope

Use the [runtime instructions](../README.md#build-the-runtime). The recorded runs used one NVIDIA L20D per process, Qwen3-0.6B BF16, PyTorch 2.9.1 and Megatron Core 0.17.0. Independent workloads ran concurrently on separate GPUs. Controls for the long PPO comparison ran on the same device as each candidate. The evaluator reused sealed control measurements and parameter deltas across trials on that device. The task entry point rebuilds them on each run.

For each long PPO run, subtract the 2-microbatch peak from the 12-microbatch peak. The measured starter growth was 66.8896 MiB and golden growth was 20.3125 MiB. Forty percent of the difference gives 18.6309 MiB of headroom above the golden growth and large peak. Separate input probes track copies and live storage by token ID signatures. The local trainer tests use weak storage references at model forwards. See the [verifier code](../tests/__engine__/scope_probe.py) for the precise observations.

The public jobs and hidden GPU probes ran directly. Full Docker/Harbor orchestration and multi-rank execution remain unverified. RewardKit 0.2.3 aggregated the 47 checks. Each of 47 synthetic single-check failures yielded zero. The short reward-model test covers one preference pair because the reference rejected a longer packed fixture. It cannot establish memory scaling for that workload.

## Earlier attempts

We evaluated one fresh attempt per model per revision. The 30-check version yielded 27/30 for Sol and 30/30 for both Terra and Astra. With seven integration checks and a revised prompt, Sol and Astra scored 37/37 and Terra 34/37. Each revision changed the public requirements and used new submissions. These runs illustrate failure modes and do not estimate model pass rates.
