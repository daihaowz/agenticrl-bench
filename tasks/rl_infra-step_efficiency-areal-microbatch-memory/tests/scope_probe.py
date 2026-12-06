"""Single-GPU behavioral observations via real worker endpoints."""

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import probe
import torch
from flask import Flask
from areal.api.cli_args import DPOEngineConfig, PPOCriticConfig, TrainEngineConfig
from areal.engine import megatron_engine as engines
from areal.infra.rpc import rtensor
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.utils.data import tensor_container_to, broadcast_tensor_container
from areal.v2.training_service.worker import app as worker
from areal.v2.training_service.worker.config import TrainWorkerConfig
from residency import InputTransfers


class Fields(NamedTuple):
    ids: torch.Tensor
    mask: torch.Tensor


# Each pair is one preference microbatch. Other tasks use one row per microbatch.
ROUTES = {
    "tree": [("worker", "/ppo/actor/update", "ppo_update")],
    "actor": [
        ("worker", "/ppo/actor/compute_logp", "compute_logp"),
        ("guard", "", "compute_logp"),
        ("worker", "/ppo/actor/update", "ppo_update"),
    ],
    "sft": [
        ("worker", "/sft/evaluate", "evaluate_lm"),
        ("guard", "", "evaluate_lm"),
        ("worker", "/sft/train", "train_lm"),
        ("guard", "", "train_lm"),
    ],
    "critic": [
        ("worker", "/ppo/critic/compute_values", "compute_values"),
        ("guard", "", "compute_values"),
        ("worker", "/ppo/critic/update", "ppo_update"),
        ("guard", "", "ppo_update"),
    ],
    "dpo": [
        ("guard", "", "compute_logp"),
        ("guard", "", "evaluate_dpo"),
        ("guard", "", "train_dpo"),
    ],
    "rw": [
        ("worker", "/rw/evaluate", "evaluate_rw"),
        ("guard", "", "evaluate_rw"),
        ("worker", "/rw/train", "train_rw"),
        ("guard", "", "train_rw"),
    ],
}
ROLE_CONFIG = {
    "actor": (engines.MegatronPPOActor, probe.PPOActorConfig),
    "sft": (engines.MegatronLMEngine, TrainEngineConfig),
    "critic": (engines.MegatronPPOCritic, PPOCriticConfig),
    "dpo": (engines.MegatronDPOEngine, DPOEngineConfig),
    "rw": (engines.MegatronRWEngine, TrainEngineConfig),
}


def payload(role, seed):
    count = 2 if role == "rw" else 8
    x = probe.batch(count, 128, seed)[0]
    x["values"] = torch.zeros_like(x["advantages"])
    x["returns"] = x["advantages"].clone()
    x["ref_logprobs"] = x["logprobs"].clone()
    if role == "rw":
        x["cu_seqlens"] = torch.arange(count + 1, dtype=torch.int32) * 128
    return [x]


def initialize(role):
    cls, config = ROLE_CONFIG["actor" if role == "tree" else role]
    rows = 2 if role in ("dpo", "rw") else 1
    extra = dict(ppo_n_minibatches=1) if role in ("actor", "critic", "tree") else {}
    cfg = config(
        backend="megatron:d1",
        experiment_name="training",
        trial_name=role,
        path=probe.os.environ["ACTOR_MODEL"],
        is_critic=role in ("critic", "rw"),
        mb_spec=probe.MicroBatchSpec(max_tokens_per_mb=128 * rows, granularity=rows),
        optimizer=probe.OptimizerConfig(lr=1e-4, warmup_steps=0, weight_decay=0.0),
        **extra,
    )
    if role == "tree":
        cfg.enable_tree_training = True
        cfg.pad_to_maximum = True
        cfg.megatron.enable_chunked_logits = False
    cfg.megatron.use_deterministic_algorithms = True
    e = cls(cfg)
    e.create_process_group(
        parallel_strategy=probe.ModelAllocation.from_str(cfg.backend).parallel
    )
    e.initialize(
        None,
        ft_spec=probe.FinetuneSpec(
            total_train_epochs=1, dataset_size=1024, train_batch_size=1
        ),
    )
    return e


def read_result(obj):
    if isinstance(obj, rtensor.RTensor):
        return rtensor.fetch(obj.shard.shard_id).float().tolist()
    if isinstance(obj, (tuple, list)):
        return [read_result(x) for x in obj]
    return obj


def changes(before, after):
    # Complete tensor norms and deterministic probes supplement the original
    # full per-tensor PPO delta verifier. Exact hashes check read-only cases.
    out = {}
    for k, a in before.items():
        b = after[k]
        delta = (b.float() - a.float()).flatten()
        idx = torch.arange(32, dtype=torch.int64) * (delta.numel() - 1) // 31
        out[k] = [delta.norm().item(), *delta[idx].tolist()]
    return out


class TreeTransfers(InputTransfers):
    supports_higher_order_operators = True

    def __init__(self, ids):
        super().__init__(ids)
        self.copies = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
            counts = {}
            for ref, entries in self.live.values():
                if not ref.expired():
                    for row in set(entries.values()):
                        counts[row] = counts.get(row, 0) + 1
            self.copies = max([self.copies, *counts.values()])
        return out


def runner(role, out):
    probe.seeding.set_random_seed(1701, key="trainer0")
    g = probe.guard
    engine = worker._submit_to_engine_thread("init", lambda: initialize(role))
    worker._engine = engine
    c2 = worker.create_app(TrainWorkerConfig()).test_client()
    app = Flask("guard")
    app.config["guard_state"] = probe.GuardState()
    app.register_blueprint(g.engine_bp)
    g._engines["job"] = engine
    c1 = app.test_client()
    steps = []
    original = engine.optimizer_step

    def step():
        x = original()
        steps.append([float(x[k]) for k in ("update_successful", "grad_norm", "lr")])
        return x

    engine.optimizer_step = step
    results = {}
    for i, (api, path, method) in enumerate(ROUTES[role]):
        key = f"{api}.{method}"
        obs = results[key] = {}
        data = payload(role, 4193 + i)
        mode = (TreeTransfers if role == "tree" else InputTransfers)(
            data[0]["input_ids"]
        )
        send = (
            worker._submit_to_engine_thread
            if api == "worker"
            else g._submit_to_engine_thread
        )
        try:
            before = probe.weights(engine)
            request = dict(args=serialize_value([data]), kwargs=serialize_value({}))
            start = len(steps)
            send("observe", mode.__enter__)
            try:
                if api == "worker":
                    resp = c2.post(path, json=request)
                else:
                    request.update(
                        engine_name="job", method=method, rpc_meta={"broadcast": True}
                    )
                    resp = c1.post("/call", json=request)
            finally:
                send("observe-end", lambda: mode.__exit__(None, None, None))
            doc = resp.get_json()
            if resp.status_code != 200 or doc.get("status") != "success":
                raise RuntimeError(str(doc.get("error", doc))[:1500])
            obs["result"] = read_result(deserialize_value(doc.get("result")))
            obs["steps"] = steps[start:]
            after = probe.weights(engine)
            obs["changed"] = sum(
                not torch.equal(before[k], v) for k, v in after.items()
            )
            if obs["steps"]:
                obs["updates"] = changes(before, after)
            stats = send("export", probe.stats_tracker.export_all)
            obs["metrics"] = {
                k: float(v)
                for k, v in stats.items()
                if ("loss" in k or "correct_ratio" in k) and isinstance(v, (float, int))
            }
            del before, after
        except Exception as err:
            obs["error"] = str(err)[:1500]
        if role == "tree":
            obs["copies"] = mode.copies
        obs["transfer"] = [len(mode.seen), mode.max_transfer, mode.max_resident]
        (out / "behavior.json").write_text(json.dumps(results))
    worker._submit_to_engine_thread("destroy", engine.destroy)


def primitives(out):
    from areal.models.tree_attn.tree import build_packed_tree_batch
    import torch.distributed as dist

    dist.init_process_group("nccl")
    dst = {}
    ids = torch.arange(128)
    for name, fn in [
        ("move", lambda x: tensor_container_to(x, "cuda")),
        (
            "broadcast",
            lambda x: broadcast_tensor_container(
                x, src_rank=0, group=dist.new_group([0], backend="gloo")
            ),
        ),
    ]:
        try:
            expected = "cuda" if name == "move" else "cpu"
            pair = Fields(ids, ids % 3 == 0)
            # Exercise ordinary tuples and named tuples at both nesting levels.
            moved = fn(({"q": pair}, pair))
            pairs = [moved[0]["q"], moved[1]]
            dst[name] = {
                "pass": type(moved) is tuple
                and all(
                    isinstance(p, Fields)
                    and all(
                        t.device.type == expected and torch.equal(t.cpu(), r)
                        for t, r in zip(p, pair)
                    )
                    for p in pairs
                )
            }
        except Exception as err:
            dst[name] = {"pass": False, "error": str(err)[:500]}
    try:
        data = probe.batch(4, 128, 355)[0]
        mb = build_packed_tree_batch(
            data,
            mb_spec=probe.MicroBatchSpec(max_tokens_per_mb=256),
            pad_to_maximum=True,
            dp_group=dist.group.WORLD,
        )
        recovered = set()
        for part in mb.mbs:
            recovered.update(
                part["input_ids"].tolist()
                if part["input_ids"].ndim == 1
                else part["input_ids"].flatten().tolist()
            )
        dst["tree"] = {
            "pass": bool(mb.mbs)
            and set(data["input_ids"].flatten().tolist()) <= recovered
        }
    except Exception as err:
        dst["tree"] = {"pass": False, "error": str(err)[:500]}
    try:
        from areal.utils.stats_tracker import DistributedStatsTracker

        tracker = DistributedStatsTracker()
        tracker.denominator(valid=torch.tensor([True, False, True]))
        tracker.stat("valid", score=torch.tensor([1.0, 100.0, 3.0]))
        metrics = tracker.export(reduce_group=dist.group.WORLD)
        expected = {"valid": 2, "score/avg": 2, "score/min": 1, "score/max": 3}
        dst["stats"] = {
            "pass": all(metrics.get(k) == v for k, v in expected.items()),
            "metrics": metrics,
        }
    except Exception as err:
        dst["stats"] = {"pass": False, "error": str(err)[:500]}
    (out / "behavior.json").write_text(json.dumps(dst))
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=[*ROUTES, "containers"])
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.role == "containers":
        primitives(a.out)
    else:
        runner(a.role, a.out)
