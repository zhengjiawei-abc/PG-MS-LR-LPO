"""Jointly fine-tune the Burgers operator on Nu=0.01 and Nu=0.1."""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from burgers_common import NU, count_parameters, load_split, relative_l2, set_seed
from coord_attention_operator import CoordAttentionOperator, OperatorConfig
from pde_residual_1d import normalized_pde_residual


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = (
    ROOT
    / "experiments"
    / "outputs_burgers_dataset"
    / "official_n8000"
    / "latent_pde_all_lowrank_joint"
    / "model.pt"
)
DATA_001 = ROOT / "datasets" / "pdebench_burgers_official"
DATA_01_FULL = ROOT / "datasets" / "external" / "burgers_nu0.1_full"


def load_npz(path: Path, limit: int) -> torch.Tensor:
    with np.load(path, allow_pickle=False) as data:
        fields = data["fields"][:limit]
    return torch.from_numpy(fields).float()


def load_cache(path: Path, limit: int):
    if not path.exists():
        return None
    fields = np.load(path, mmap_mode="r", allow_pickle=False)
    if fields.shape[0] < limit:
        raise ValueError(
            f"{path} has {fields.shape[0]} samples, expected {limit}"
        )
    return fields[:limit]


def gather_fields(fields, indices: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(fields):
        return fields[indices]
    values = np.asarray(fields[indices.numpy()], dtype=np.float32)
    return torch.from_numpy(values)


def as_tensor(fields) -> torch.Tensor:
    if torch.is_tensor(fields):
        return fields
    return torch.from_numpy(np.array(fields, dtype=np.float32, copy=True))


def predict(
    model: CoordAttentionOperator,
    fields: torch.Tensor,
    viscosity: float,
) -> torch.Tensor:
    model.eval()
    outputs = []
    parameter = next(model.parameters())
    device = parameter.device
    dtype = parameter.dtype
    label = torch.full(
        (1,),
        viscosity,
        device=device,
        dtype=dtype,
    )
    with torch.no_grad():
        for start in range(0, fields.shape[0], 64):
            batch = as_tensor(fields[start : start + 64]).to(
                device=device,
                dtype=dtype,
                non_blocking=True,
            )
            labels = label.expand(batch.size(0))
            outputs.append(
                model.forward_grid(
                    batch[:, :, 0, 0],
                    viscosity=labels,
                ).cpu()
            )
    model.train()
    return torch.cat(outputs, dim=0)


def evaluate(
    model: CoordAttentionOperator,
    fields_001: torch.Tensor,
    fields_01: torch.Tensor,
) -> dict:
    first = predict(model, fields_001, NU)
    second = predict(model, fields_01, 0.1)
    l2_001 = relative_l2(first, as_tensor(fields_001[..., 0]))
    l2_01 = relative_l2(second, as_tensor(fields_01[..., 0]))
    return {
        "nu0.01_l2": l2_001,
        "nu0.1_l2": l2_01,
        "score": 0.5 * (l2_001 + l2_01),
    }


def selection_score(metrics: dict, objective: str) -> float:
    if objective == "mean":
        return metrics["score"]
    key = "nu0.01_l2" if objective == "nu001" else "nu0.1_l2"
    return metrics[key]


def data_objective(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """MSE or energy-balanced MSE for the per-sample relative-L2 metric."""
    squared_error = (prediction - target).flatten(1).square()
    if mode == "mse":
        return squared_error.mean()
    energy = target.flatten(1).square().mean(dim=1).clamp_min(1.0e-8)
    weights = (energy.mean() / energy).clamp(0.25, 4.0)
    weights = weights / weights.mean().clamp_min(1.0e-8)
    return (squared_error.mean(dim=1) * weights).mean()


def pde_objective(
    prediction: torch.Tensor,
    viscosity: float,
) -> torch.Tensor:
    relative_mse, _ = normalized_pde_residual(
        prediction,
        "burgers",
        1.0,
        nu=viscosity,
    )
    return relative_mse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--distill-weight", type=float, default=1.0)
    parser.add_argument(
        "--loss",
        choices=("mse", "energy_balanced"),
        default="mse",
    )
    parser.add_argument("--physics-weight", type=float, default=0.0)
    parser.add_argument(
        "--viscosity-film-conditioning",
        action="store_true",
    )
    parser.add_argument("--nu001-weight", type=float, default=0.5)
    parser.add_argument("--nu01-weight", type=float, default=0.5)
    parser.add_argument(
        "--selection",
        choices=("mean", "nu001", "nu01"),
        default="mean",
    )
    parser.add_argument(
        "--nu01-data-dir",
        type=Path,
        default=DATA_01_FULL,
    )
    parser.add_argument("--nu01-train-samples", type=int, default=8000)
    parser.add_argument("--grid-length", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument(
        "--viscosity-spectral-gain",
        action="store_true",
    )
    parser.add_argument(
        "--enforce-initial-condition",
        action="store_true",
    )
    parser.add_argument(
        "--train-scope",
        choices=("all", "decoder", "spectral_gain", "refiner"),
        default="all",
    )
    parser.add_argument(
        "--output-physics-refiner",
        action="store_true",
    )
    parser.add_argument("--output-refiner-hidden", type=int, default=16)
    parser.add_argument("--output-refiner-kernel", type=int, default=5)
    parser.add_argument(
        "--output-refiner-viscosity",
        action="store_true",
    )
    parser.add_argument("--output-refiner-experts", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / "nu001_01_s7_6k"
        ),
    )
    args = parser.parse_args()
    if args.grad_accum < 1:
        raise ValueError("--grad-accum must be positive")
    if args.batch_size % args.grad_accum != 0:
        raise ValueError("--batch-size must be divisible by --grad-accum")
    micro_batch_size = args.batch_size // args.grad_accum
    if micro_batch_size % 2 != 0:
        raise ValueError("micro batch size must be even")
    task_weight_sum = args.nu001_weight + args.nu01_weight
    if task_weight_sum <= 0:
        raise ValueError("at least one task weight must be positive")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        args.source_checkpoint,
        map_location=device,
        weights_only=False,
    )
    valid = set(OperatorConfig.__dataclass_fields__)
    operator = {
        key: value
        for key, value in checkpoint["operator"].items()
        if key in valid
    }
    operator["viscosity_conditioning"] = True
    operator["viscosity_film_conditioning"] = (
        args.viscosity_film_conditioning
    )
    operator["viscosity_spectral_gain"] = args.viscosity_spectral_gain
    operator["grid_output_physics_refiner"] = args.output_physics_refiner
    operator["grid_output_physics_refiner_hidden"] = args.output_refiner_hidden
    operator["grid_output_physics_refiner_kernel"] = args.output_refiner_kernel
    operator["grid_output_refiner_viscosity"] = args.output_refiner_viscosity
    operator["grid_output_refiner_experts"] = args.output_refiner_experts
    if args.grid_length is not None:
        operator["grid_length"] = args.grid_length
    if args.rollout_steps is not None:
        operator["rollout_steps"] = args.rollout_steps
    operator["grid_enforce_initial_condition"] = (
        args.enforce_initial_condition
    )
    config = OperatorConfig(**operator)
    model = CoordAttentionOperator(config).to(device)
    current = model.state_dict()
    compatible = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if key in current and current[key].shape == value.shape
    }
    model.load_state_dict(compatible, strict=False)
    if args.train_scope == "decoder":
        for module in (model.context, model.dynamics):
            for parameter in module.parameters():
                parameter.requires_grad = False
    elif args.train_scope == "spectral_gain":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for block in model.dynamics.blocks:
            if block.spectral.viscosity_gain is not None:
                for parameter in block.spectral.viscosity_gain.parameters():
                    parameter.requires_grad = True
    elif args.train_scope == "refiner":
        if (
            model.grid_output_physics_refiner is None
            and model.grid_output_physics_refiner_experts is None
        ):
            raise ValueError(
                "refiner scope requires --output-physics-refiner"
            )
        for parameter in model.parameters():
            parameter.requires_grad = False
        if model.grid_output_physics_refiner is not None:
            for parameter in model.grid_output_physics_refiner.parameters():
                parameter.requires_grad = True
        if model.grid_output_physics_refiner_experts is not None:
            for refiner in model.grid_output_physics_refiner_experts:
                for parameter in refiner.parameters():
                    parameter.requires_grad = True
        if model.output_refiner_viscosity_scale is not None:
            model.output_refiner_viscosity_scale.requires_grad = True
    teacher = None
    if args.distill_weight > 0 and args.nu001_weight > 0:
        teacher = CoordAttentionOperator(config).to(device).eval()
        teacher.load_state_dict(compatible, strict=False)
        for parameter in teacher.parameters():
            parameter.requires_grad = False

    train_001_path = DATA_001 / "burgers_nu0.01_train_000.parquet"
    train_001 = load_cache(train_001_path.with_suffix(".cache.npy"), 8000)
    if train_001 is None:
        train_001 = load_split(train_001_path, 8000)
    train_01 = load_cache(
        args.nu01_data_dir / "train.cache.npy",
        args.nu01_train_samples,
    )
    if train_01 is None:
        train_01 = load_npz(
            args.nu01_data_dir / "train.npz",
            args.nu01_train_samples,
        )
    dev_001_path = DATA_001 / "burgers_nu0.01_dev.parquet"
    dev_001 = load_cache(dev_001_path.with_suffix(".cache.npy"), 1000)
    if dev_001 is None:
        dev_001 = load_split(dev_001_path, 1000)
    dev_01 = load_cache(args.nu01_data_dir / "dev.cache.npy", 1000)
    if dev_01 is None:
        dev_01 = load_npz(args.nu01_data_dir / "dev.npz", 1000)
    test_001_path = DATA_001 / "burgers_nu0.01_test.parquet"
    test_001 = load_cache(test_001_path.with_suffix(".cache.npy"), 1000)
    if test_001 is None:
        test_001 = load_split(test_001_path, 1000)
    test_01 = load_cache(args.nu01_data_dir / "test.cache.npy", 1000)
    if test_01 is None:
        test_01 = load_npz(args.nu01_data_dir / "test.npz", 1000)

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.lr,
        weight_decay=1.0e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=1.0e-6,
    )
    best_score = float("inf")
    best_step = 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    start_step = 0
    elapsed_before = 0.0
    training_state_path = args.output_dir / "training_state.pt"
    if args.resume and training_state_path.exists():
        state = torch.load(
            training_state_path,
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_score = state["best_score"]
        best_step = state["best_step"]
        best_state = state["best_state"]
        history = state["history"]
        start_step = state["step"]
        elapsed_before = state["elapsed_seconds"]
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if "cuda_rng_state" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        print(
            f"resumed from step {start_step} at dev {best_score:.6f}",
            flush=True,
        )
    else:
        initial_metrics = evaluate(model, dev_001, dev_01)
        best_score = selection_score(initial_metrics, args.selection)
        best_step = 0
        best_state = copy.deepcopy(model.state_dict())
        print(
            f"initial dev {best_score:.6f} {initial_metrics}",
            flush=True,
        )
    started = time.time()
    model.train()

    for step in range(start_step, args.steps):
        if args.train_scope == "refiner":
            model.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        data_001_sum = 0.0
        data_01_sum = 0.0
        distillation_sum = 0.0
        pde_sum = 0.0
        for _ in range(args.grad_accum):
            half = micro_batch_size // 2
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
                    torch.full((micro_batch_size - half,), 0.1, device=device),
                ]
            )
            prediction = model.forward_grid(
                target[:, :, 0, 0],
                viscosity=viscosity,
            )
            data_001 = data_objective(
                prediction[:half],
                target[:half, :, :, 0],
                args.loss,
            )
            data_01 = data_objective(
                prediction[half:],
                target[half:, :, :, 0],
                args.loss,
            )
            if teacher is not None:
                with torch.no_grad():
                    teacher_001 = teacher.forward_grid(
                        target[:half, :, 0, 0],
                        viscosity=torch.full((half,), NU, device=device),
                    )
                distillation = torch.mean(
                    (prediction[:half] - teacher_001) ** 2
                )
            else:
                teacher_001 = None
                distillation = prediction.new_zeros(())
            if args.physics_weight > 0:
                pde_001 = pde_objective(prediction[:half], NU)
                pde_01 = pde_objective(
                    prediction[half:],
                    0.1,
                )
                physics_loss = 0.5 * (pde_001 + pde_01)
            else:
                physics_loss = prediction.new_zeros(())
            data_loss = (
                args.nu001_weight * data_001
                + args.nu01_weight * data_01
            ) / task_weight_sum
            loss = (
                data_loss
                + args.distill_weight * distillation
                + args.physics_weight * physics_loss
            )
            loss_sum += float(loss.detach())
            data_001_sum += float(data_001.detach())
            data_01_sum += float(data_01.detach())
            distillation_sum += float(distillation.detach())
            pde_sum += float(physics_loss.detach())
            (loss / args.grad_accum).backward()
            del prediction, data_loss, loss, data_001, data_01, distillation
            del physics_loss
            del target, viscosity
            if teacher_001 is not None:
                del teacher_001
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        if torch.cuda.is_available() and (step + 1) % 50 == 0:
            torch.cuda.empty_cache()

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            metrics = evaluate(model, dev_001, dev_01)
            point = {
                "step": step + 1,
                "loss": loss_sum / args.grad_accum,
                "data_nu0.01": data_001_sum / args.grad_accum,
                "data_nu0.1": data_01_sum / args.grad_accum,
                "distillation": distillation_sum / args.grad_accum,
                "physics_loss": pde_sum / args.grad_accum,
                **metrics,
            }
            point["selection_score"] = selection_score(
                metrics,
                args.selection,
            )
            history.append(point)
            print(point, flush=True)
            if point["selection_score"] < best_score:
                best_score = point["selection_score"]
                best_step = step + 1
                best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {
                    "step": step + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_step": best_step,
                    "best_state": best_state,
                    "history": history,
                    "elapsed_seconds": elapsed_before + time.time() - started,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    ),
                },
                training_state_path,
            )

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_001, test_01)
    result = {
        "source_checkpoint": str(args.source_checkpoint),
        "parameter_count": count_parameters(model),
        "trainable_parameters": sum(
            parameter.numel() for parameter in trainable_parameters
        ),
        "best_step": best_step,
        "best_dev_score": best_score,
        "test": test_metrics,
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "seed": args.seed,
            "distill_weight": args.distill_weight,
            "loss": args.loss,
            "physics_weight": args.physics_weight,
            "viscosity_film_conditioning": (
                args.viscosity_film_conditioning
            ),
            "nu001_weight": args.nu001_weight,
            "nu01_weight": args.nu01_weight,
            "selection": args.selection,
            "train_scope": args.train_scope,
            "output_physics_refiner": args.output_physics_refiner,
            "output_refiner_hidden": args.output_refiner_hidden,
            "output_refiner_kernel": args.output_refiner_kernel,
            "output_refiner_viscosity": args.output_refiner_viscosity,
            "output_refiner_experts": args.output_refiner_experts,
            "nu01_data_dir": str(args.nu01_data_dir),
            "nu01_train_samples": args.nu01_train_samples,
            "grid_length": args.grid_length,
            "rollout_steps": args.rollout_steps,
            "viscosity_spectral_gain": args.viscosity_spectral_gain,
            "enforce_initial_condition": args.enforce_initial_condition,
            "resumed": args.resume,
        },
        "training_seconds": elapsed_before + time.time() - started,
        "history": history,
    }
    torch.save(
        {
            "state_dict": best_state,
            "operator": asdict(config),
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
