"""Train one parameter-matched FNO across two Burgers viscosities."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from baselines_1d_burgers import FNO1d, build_schedule, relative_l2
from burgers_common import NU, configure_backend, count_parameters, load_split, set_seed


ROOT = Path(__file__).resolve().parent.parent
DATA_001 = ROOT / "datasets" / "pdebench_burgers_official"
DATA_01 = ROOT / "datasets" / "external" / "burgers_nu0.1_full"


class ConditionalFNO1d(FNO1d):
    def __init__(
        self,
        modes: int,
        width: int,
        n_layers: int,
        out_channels: int,
    ) -> None:
        super().__init__(modes, width, n_layers, out_channels)
        self.viscosity_condition = nn.Linear(2, width)
        nn.init.zeros_(self.viscosity_condition.weight)
        nn.init.zeros_(self.viscosity_condition.bias)

    def forward(
        self,
        u0: torch.Tensor,
        viscosity: torch.Tensor,
    ) -> torch.Tensor:
        features = self.lift(u0.unsqueeze(1))
        log_ratio = torch.log(viscosity / NU).unsqueeze(-1)
        condition = self.viscosity_condition(
            torch.cat([log_ratio, log_ratio.square()], dim=-1)
        )
        features = features + condition[:, :, None]
        for spectral, local in zip(self.spectral, self.local):
            features = F.gelu(spectral(features) + local(features))
        field = self.project(features)
        return field.permute(0, 2, 1)


def load_cache(path: Path, limit: int):
    cache = path.with_suffix(".cache.npy")
    if cache.exists():
        fields = np.load(cache, mmap_mode="r", allow_pickle=False)
        if fields.shape[0] < limit:
            raise ValueError(
                f"{cache} has {fields.shape[0]} samples, expected {limit}"
            )
        return fields[:limit]
    return load_split(path, limit)


def gather_fields(fields, indices: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(fields):
        return fields[indices]
    values = np.asarray(fields[indices.numpy()], dtype=np.float32)
    return torch.from_numpy(values)


def as_batch(fields, start: int, stop: int, device: torch.device):
    if torch.is_tensor(fields):
        return fields[start:stop].to(device)
    values = np.array(fields[start:stop], dtype=np.float32, copy=True)
    return torch.from_numpy(values).to(device)


def predict(
    model: ConditionalFNO1d,
    fields,
    viscosity: float,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], 64):
            batch = as_batch(fields, start, start + 64, device)
            labels = torch.full(
                (batch.size(0),),
                viscosity,
                device=device,
            )
            outputs.append(model(batch[:, :, 0, 0], labels).cpu())
    model.train()
    return torch.cat(outputs, dim=0)


def evaluate(
    model: ConditionalFNO1d,
    fields_001,
    fields_01,
    device: torch.device,
) -> dict:
    first = predict(model, fields_001, NU, device)
    second = predict(model, fields_01, 0.1, device)
    target_001 = torch.from_numpy(
        np.array(fields_001[..., 0], dtype=np.float32, copy=True)
    )
    target_01 = torch.from_numpy(
        np.array(fields_01[..., 0], dtype=np.float32, copy=True)
    )
    l2_001 = relative_l2(first, target_001)
    l2_01 = relative_l2(second, target_01)
    return {
        "nu0.01_l2": l2_001,
        "nu0.1_l2": l2_01,
        "score": 0.5 * (l2_001 + l2_01),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--modes", type=int, default=10)
    parser.add_argument("--width", type=int, default=104)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / "conditional_fno_s7_6k"
        ),
    )
    args = parser.parse_args()
    if args.grad_accum < 1 or args.batch_size % args.grad_accum:
        raise ValueError("invalid gradient accumulation")
    micro_batch = args.batch_size // args.grad_accum
    if micro_batch % 2:
        raise ValueError("micro batch size must be even")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_backend(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_001 = load_cache(
        DATA_001 / "burgers_nu0.01_train_000.parquet",
        8000,
    )
    train_01 = load_cache(DATA_01 / "train.npz", 8000)
    dev_001 = load_cache(DATA_001 / "burgers_nu0.01_dev.parquet", 1000)
    dev_01 = load_cache(DATA_01 / "dev.npz", 1000)
    test_001 = load_cache(DATA_001 / "burgers_nu0.01_test.parquet", 1000)
    test_01 = load_cache(DATA_01 / "test.npz", 1000)

    model = ConditionalFNO1d(
        args.modes,
        args.width,
        args.layers,
        101,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = build_schedule(
        optimizer,
        args.lr,
        args.steps,
        args.warmup,
    )
    best_score = float("inf")
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    started = time.time()

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        data_001_sum = 0.0
        data_01_sum = 0.0
        for _ in range(args.grad_accum):
            half = micro_batch // 2
            index_001 = torch.randint(0, train_001.shape[0], (half,))
            index_01 = torch.randint(0, train_01.shape[0], (half,))
            target = torch.cat(
                [
                    gather_fields(train_001, index_001),
                    gather_fields(train_01, index_01),
                ],
                dim=0,
            ).to(device=device, non_blocking=True)
            viscosity = torch.cat(
                [
                    torch.full((half,), NU, device=device),
                    torch.full((micro_batch - half,), 0.1, device=device),
                ]
            )
            prediction = model(target[:, :, 0, 0], viscosity)
            data_001 = F.mse_loss(
                prediction[:half],
                target[:half, :, :, 0],
            )
            data_01 = F.mse_loss(
                prediction[half:],
                target[half:, :, :, 0],
            )
            loss = 0.5 * (data_001 + data_01)
            loss_sum += float(loss.detach())
            data_001_sum += float(data_001.detach())
            data_01_sum += float(data_01.detach())
            (loss / args.grad_accum).backward()
            del prediction, target, viscosity, data_001, data_01, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            metrics = evaluate(model, dev_001, dev_01, device)
            point = {
                "step": step + 1,
                "loss": loss_sum / args.grad_accum,
                "data_nu0.01": data_001_sum / args.grad_accum,
                "data_nu0.1": data_01_sum / args.grad_accum,
                **metrics,
            }
            history.append(point)
            print(point, flush=True)
            if metrics["score"] < best_score:
                best_score = metrics["score"]
                best_step = step + 1
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_001, test_01, device)
    result = {
        "model": "conditional_fno",
        "parameter_count": count_parameters(model),
        "best_step": best_step,
        "best_dev_score": best_score,
        "test": test_metrics,
        "config": vars(args) | {"output_dir": str(args.output_dir)},
        "training_seconds": time.time() - started,
        "history": history,
    }
    torch.save(
        {
            "state_dict": best_state,
            "config": result["config"],
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
