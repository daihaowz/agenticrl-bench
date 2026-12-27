# AReaL long-trajectory microbatch memory

This Harbor task reproduces accumulation-dependent device memory in single-GPU Megatron training with Qwen3-0.6B. The agent edits a source snapshot on a CPU workspace and uses a queue to run the public workload on a paired GPU. The verifier restores the submitted source in a separate single-GPU environment with its own controls.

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

RewardKit requires all seven checks in `verifier/ppo/decision.json` to pass. The long-trajectory verifier measures one PPO update after warm-up. It runs hidden configurations with 2 and 12 microbatches, checks peak allocation and actual input residency, and compares the complete one-step parameter update against a same-device reference. The two public configurations differ only in accumulation count. The recorded incident is a budget overrun; both baseline runs completed.

Maintainers can also check 23 service behaviors, including evaluation, tree inputs and single-rank collectives. Inside the verifier environment, with the submitted source restored, run:

```sh
/opt/.venv/bin/python -I /tests/__engine__/scope_grade.py /opt/control/gold /app /logs/verifier/diagnostics
```

This writes per-operation checks to `diagnostics/scope.json`. These diagnostics do not affect the PPO reward. Direct single-GPU runs of the PPO verifier scored the baseline 0 and the upstream reference 1. The Docker/Harbor end-to-end scores are still unverified.
