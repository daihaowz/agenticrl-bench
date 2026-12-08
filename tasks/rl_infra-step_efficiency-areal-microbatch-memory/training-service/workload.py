"""Single-device PPO training job for the queue worker. No scoring or reference data."""

import argparse
import json
import os
from pathlib import Path

# The image's Inductor ptxas cannot compile sm_103a on B300.
# Use the same eager AReaL loss kernels in both revisions.
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"
import torch
from areal.api import FinetuneSpec
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import PPOActorConfig, OptimizerConfig, MicroBatchSpec
from areal.engine.megatron_engine import MegatronPPOActor
from flask import Flask
from areal.infra.rpc.guard import engine_blueprint as guard
from areal.infra.rpc.guard.app import GuardState
from areal.infra.rpc.serialization import serialize_value
from areal.utils import seeding, stats_tracker


def batch(count, length, seed):
    gen = torch.Generator().manual_seed(seed)
    shape = (count, length)
    mask = torch.ones(shape, dtype=torch.bool)
    mask[:, -1] = False
    logp = torch.full(shape, -12.0)
    return [
        dict(
            input_ids=torch.randint(100, 50000, shape, generator=gen),
            attention_mask=torch.ones(shape, dtype=torch.bool),
            loss_mask=mask,
            rewards=torch.ones(count),
            advantages=torch.randn(shape, generator=gen),
            logprobs=logp,
            prox_logp=logp.clone(),
            kl_rewards=torch.zeros(shape),
            tot_rewards=torch.zeros(shape),
        )
    ]


def update(client, data):
    request = dict(
        engine_name="actor/0", method="ppo_update", args=serialize_value([data])
    )
    response = client.post("/call", json=request)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["status"] == "success"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    cfg_data = json.loads(a.config.read_text())
    assert int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == cfg_data["devices"] == 1
    length = cfg_data["tokens_per_microbatch"]
    seeding.set_random_seed(1701, key="trainer0")
    cfg = PPOActorConfig(
        backend="megatron:d1",
        experiment_name="training_job",
        trial_name="single",
        path=os.environ.get("ACTOR_MODEL", "/opt/actor-model"),
        ppo_n_minibatches=cfg_data["optimizer_minibatches"],
        dtype=cfg_data["precision"],
        mb_spec=MicroBatchSpec(max_tokens_per_mb=length),
        optimizer=OptimizerConfig(lr=cfg_data["learning_rate"], warmup_steps=0, weight_decay=0.0),
        use_decoupled_loss=False,
    )
    cfg.megatron.use_deterministic_algorithms = True

    def initialize():
        actor = MegatronPPOActor(cfg)
        actor.create_process_group(
            parallel_strategy=ModelAllocation.from_str(cfg.backend).parallel
        )
        actor.initialize(
            None,
            ft_spec=FinetuneSpec(
                total_train_epochs=1, dataset_size=1024, train_batch_size=1
            ),
        )
        return actor

    engine = guard._submit_to_engine_thread("initialize", initialize)
    app = Flask(__name__)
    app.config["guard_state"] = GuardState()
    app.register_blueprint(guard.engine_bp)
    guard._engines["actor/0"] = engine
    client = app.test_client()
    steps = []
    optimizer_step = engine.optimizer_step

    def record_step():
        stat = optimizer_step()
        steps.append({k: float(v) for k, v in stat.items()})
        print("Optimizer update:", steps[-1], flush=True)
        return stat

    engine.optimizer_step = record_step
    warm = batch(1, length, 8)
    warm[0]["advantages"].zero_()
    update(client, warm)
    assert steps[-1]["grad_norm"] == 0.0, steps[-1]
    guard._submit_to_engine_thread("export", stats_tracker.export_all)
    data = batch(cfg_data["microbatches"], length, cfg_data["seed"])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    update(client, data)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    a.out.mkdir(exist_ok=True, parents=True)
    assert (
        len(steps) == 2
        and steps[-1]["update_successful"] == 1
        and steps[-1]["grad_norm"] > 0
    )
    (a.out / "metrics.json").write_text(
        json.dumps(
            dict(
                peak=peak,
                start=start,
                reserved=reserved,
                count=cfg_data["microbatches"],
                tokens=length,
                grad=steps[-1]["grad_norm"],
                lr=steps[-1]["lr"],
                gpu=torch.cuda.get_device_name(),
            )
        )
    )
    guard._submit_to_engine_thread("destroy", engine.destroy)
    guard.cleanup_engine_thread()


if __name__ == "__main__":
    main()
