# AReaL long-trajectory microbatch memory

This Harbor task reproduces accumulation-dependent device memory in single-GPU Megatron training with Qwen3-0.6B. The agent edits a source snapshot on a CPU workspace and uses a queue to run the public workload on a paired GPU. The verifier restores the submitted source in a separate single-GPU environment with its own controls.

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

Check each trial for a completed verifier and its `verifier/reward.txt` (expected `0` and `1`, respectively). A setup error leaves the control unscored. The two Compose definitions each request one NVIDIA device for the relevant service. Harbor 0.23.0’s Docker provider delegates this reservation to Compose.

The public training service and the hidden verifier both use the same runtime and weights. The agent workspace receives the source, training command, configuration and baseline curve. The verifier image contains the baseline and reference.

## Provenance and verification

The Apache-2.0 AReaL source snapshot is from commit `6b1b6ddd3fd2b1ae8b40d652a30fc4a7441dde44`. The reference patch is from [AReaL PR 1622](https://github.com/inclusionAI/AReaL/pull/1622), commit `1488cd43fb8de1e4a9557bdce8b6a371651c99e1`.

The long-trajectory gate compares hidden runs with 2 and 12 microbatches, peak allocation, actual input-ID transfers and full parameter updates against a same-device reference. Short 128-token fixtures check the original and v2 services, tree inputs and single-rank collectives. The DPO fixture exercises four preference pairs. The reward-model fixture exercises the numerical behavior of one pair. The verifier observes input residency using token IDs; multi-rank behavior is outside the measured scope.

In direct single-GPU experiments the baseline failed and the reference passed. The reference passed all 23 short behavior cases. The Docker and Harbor orchestration was checked statically; the public upstream runtime build recipe and full container trial have not been exercised end to end.
