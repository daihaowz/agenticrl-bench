"""One fresh torchrun process per revision, accumulation count and repeat."""

import argparse
import hashlib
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


def weights(engine):
    return {
        f"{i}.{name}": p.detach().cpu().clone()
        for i, chunk in enumerate(engine.model)
        for name, p in chunk.named_parameters()
        if p.requires_grad
    }


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--length", type=int, default=1024)
    a = parser.parse_args()
    assert int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 1
    length = a.length
    seeding.set_random_seed(1701, key="trainer0")
    cfg = PPOActorConfig(
        backend="megatron:d1",
        experiment_name="ab1622",
        trial_name="single",
        path=os.environ.get("ACTOR_MODEL", "/opt/actor-model"),
        ppo_n_minibatches=1,
        mb_spec=MicroBatchSpec(max_tokens_per_mb=length),
        optimizer=OptimizerConfig(lr=1e-4, warmup_steps=0, weight_decay=0.0),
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
    prepared_lengths = []
    prepare = engine._prepare_mb_list

    def record_lengths(*args, **kwargs):
        mbs = prepare(*args, **kwargs)
        prepared_lengths.extend(int(n) for n in mbs.group_lens)
        return mbs

    engine._prepare_mb_list = record_lengths
    initial = weights(engine) if a.save else {}
    data = batch(a.count, length, a.seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    update(client, data)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    assert prepared_lengths == [length] * a.count, prepared_lengths
    a.out.mkdir(exist_ok=True, parents=True)
    if a.save:
        after = weights(engine)
        for i, (name, old) in enumerate(initial.items()):
            torch.save(
                (name, digest(old), after[name].float() - old.float()),
                a.out / f"{i}.pt",
            )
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
                count=a.count,
                tokens=length,
                grad=steps[-1]["grad_norm"],
                lr=steps[-1]["lr"],
                gpu=torch.cuda.get_device_name(),
                num_parameters=len(initial),
            )
        )
    )
    guard._submit_to_engine_thread("destroy", engine.destroy)
    guard.cleanup_engine_thread()


if __name__ == "__main__":
    main()
