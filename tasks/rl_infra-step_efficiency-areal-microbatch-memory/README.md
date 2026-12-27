# AReaL training service memory regression

This Harbor task starts with a long-trajectory PPO memory overrun. The fix must preserve training, evaluation and prediction across the original and v2 services. The agent edits a source snapshot on a CPU workspace and uses a queue to run the public workload on a paired GPU. The verifier restores the submitted source in a separate single-GPU environment with its own controls.

## Review the task

Start with the [incident and acceptance criteria](instruction.md). For a quick check of the expected results, see the [calibration report](solution/CALIBRATION.md) and [measurements](solution/calibration.csv).

| Location | Role |
| --- | --- |
| `environment/` | CPU workspace with the source snapshot, launcher, public configurations and baseline curve |
| `runtime/` | Shared GPU dependencies and Qwen checkpoint |
| `training-service/` | Runs the submitted source on the public workload and returns metrics |
| `tests/` | Restores the submission, runs independent GPU controls and computes the binary reward |
| `solution/` | Oracle patch, application script and maintainer calibration records |

## Build the runtime

Use Docker Buildx, Compose with NVIDIA GPU support, local Qwen3-0.6B weights, and a GPU with sufficient memory for the measured workload (the public baseline peaks above 119,360 MiB). The validation hardware was one NVIDIA L20D per run. The runtime needs AReaL's SGLang variant with Megatron and Transformer Engine in `/opt/.venv`. To build the upstream runtime from source:

```sh
git clone https://github.com/inclusionAI/AReaL.git /tmp/areal-memory-runtime
git -C /tmp/areal-memory-runtime checkout 6b1b6ddd3fd2b1ae8b40d652a30fc4a7441dde44
docker build -t areal-runtime:dev-sglang /tmp/areal-memory-runtime
```

From this task directory, build the two local images before starting Harbor. Set `WEIGHTS` to the local Qwen3-0.6B checkpoint directory. To supply an existing compatible base image, add `--build-arg AREAL_RUNTIME=<image>` to the first command.

```sh
docker buildx build --load --build-context weights="${WEIGHTS:?set WEIGHTS to the Qwen3-0.6B directory}" -t areal-megatron-task-runtime:local runtime
docker build -f training-service/Dockerfile -t areal-training-job-final:local .
```

Run the baseline and reference sequentially from the task directory with Harbor 0.23.0 on a Docker host that supports Harbor network isolation:

```sh
harbor run -e docker -p . -a nop --job-name areal-memory-baseline
harbor run -e docker -p . -a oracle --job-name areal-memory-golden
```

Check each trial for a completed verifier and its `verifier/reward.json` (expected `0` and `1`, respectively). A setup error leaves the control unscored. The two Compose definitions each request one NVIDIA device for the relevant service. Harbor 0.23.0’s Docker provider delegates this reservation to Compose. The repository’s task list reads only the main container GPU count and displays “no GPU”. Use the Docker backend and the GPU resources above.

The public training service and the hidden verifier both use the same runtime and weights. The agent workspace receives the source, training command, configuration and baseline curve. The verifier image contains the baseline and reference.

## Provenance and verification

The Apache-2.0 AReaL source snapshot is from commit `6b1b6ddd3fd2b1ae8b40d652a30fc4a7441dde44`. The reference patch is from [AReaL PR 1622](https://github.com/inclusionAI/AReaL/pull/1622), commit `1488cd43fb8de1e4a9557bdce8b6a371651c99e1`.

RewardKit reads 47 booleans from `verifier/decision.json`. All must pass. The public commands reproduce the incident and do not run the scoring suite.

| Evidence | Checks | What is measured |
| --- | ---: | --- |
| `ppo/decision.json` | 7 | Two peak limits, two training step checks, two full parameter update comparisons and one input residency check |
| `scope/scope.json` | 18 | Three additional actor operations, four critic, four SFT, three DPO and four reward-model operations across the two services |
| `scope/scope.json` | 1 | Tree-packed v2 PPO update with shared input storage |
| `scope/scope.json` | 4 | Nested transfer, broadcast, tree packing and masked statistics |
| `scope/scope.json` | 7 | Local CUDA batch handoff through two updates, four plug-in placement checks and two missing-group checks |
| `scope/scope.json` | 10 | Direct CUDA batch handoff for actor prediction, critic, SFT, DPO and reward-model operations |

The long PPO workload uses the original service. The short workloads send serialized requests through the service test clients and invoke the actual training engines. Each operation must preserve its reference behavior and respect the input limit. A missing operation fails. The short training probes check parameter norms and deterministic samples of each update. The long PPO probes compare every parameter delta.

For the short tree test we use eager FlexAttention to keep compiler failures separate from the behavior under test. The reward model receives a single preference pair. This checks compatibility only. The DPO test uses four pairs and can detect a whole-batch transfer. See the [calibration report](solution/CALIBRATION.md) for hardware, execution details and limitations.
