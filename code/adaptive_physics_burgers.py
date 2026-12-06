"""Visually adaptive physics training for the multi-viscosity Burgers operator."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.animation import PillowWriter

from burgers_common import NU, count_parameters, relative_l2
from conditional_fno_burgers import load_cache
from coord_attention_operator import CoordAttentionOperator, OperatorConfig
from finetune_multiviscosity_burgers import (
    gather_fields,
)
from pde_residual_1d import pde_derivative_fields


ROOT = Path(__file__).resolve().parent.parent
DATA_001 = ROOT / "datasets" / "pdebench_burgers_official"
DATA_01 = ROOT / "datasets" / "external" / "burgers_nu0.1_full"
DEFAULT_SOURCE = (
    ROOT
    / "experiments"
    / "burgers_multiviscosity"
    / "nu001_01_s7_spectral_gain_ft2k"
    / "model.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-6)
    parser.add_argument("--physics-weight", type=float, default=2.0e-4)
    parser.add_argument("--min-physics-weight", type=float, default=1.0e-6)
    parser.add_argument("--max-physics-weight", type=float, default=1.0e-3)
    parser.add_argument("--physics-weight-decay", type=float, default=0.7)
    parser.add_argument("--physics-weight-growth", type=float, default=1.15)
    parser.add_argument("--physics-warmup", type=int, default=100)
    parser.add_argument("--ema-decay", type=float, default=0.95)
    parser.add_argument("--weight-gamma", type=float, default=0.5)
    parser.add_argument("--weight-min", type=float, default=0.25)
    parser.add_argument("--weight-max", type=float, default=4.0)
    parser.add_argument("--data-focus", type=float, default=0.5)
    parser.add_argument("--data-error-gamma", type=float, default=0.3)
    parser.add_argument("--data-error-max", type=float, default=2.0)
    parser.add_argument("--score-weight", type=float, default=0.01)
    parser.add_argument("--max-l2-increase", type=float, default=0.001)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--residual-eval-samples", type=int, default=128)
    parser.add_argument("--dev-samples", type=int, default=1000)
    parser.add_argument("--test-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / "adaptive_physics_s7"
        ),
    )
    return parser.parse_args()


def viscosity_tasks(dev_samples: int, test_samples: int):
    return {
        "nu0.01": (
            load_cache(DATA_001 / "burgers_nu0.01_train_000.parquet", 8000),
            load_cache(DATA_001 / "burgers_nu0.01_dev.parquet", dev_samples),
            load_cache(DATA_001 / "burgers_nu0.01_test.parquet", test_samples),
            NU,
        ),
        "nu0.1": (
            load_cache(DATA_01 / "train.npz", 8000),
            load_cache(DATA_01 / "dev.npz", dev_samples),
            load_cache(DATA_01 / "test.npz", test_samples),
            0.1,
        ),
    }


def normalized_residual_map(
    prediction: torch.Tensor,
    viscosity: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual, u_t, u_x, u_xx = pde_derivative_fields(
        prediction,
        "burgers",
        1.0,
        nu=viscosity,
    )
    denominator = (
        u_t.square()
        + (prediction * u_x).square()
        + (viscosity * u_xx).square()
    )
    ratio = residual.square() / denominator.detach().clamp_min(1.0e-12)
    return ratio, residual


def adaptive_weights(
    ema: torch.Tensor,
    gamma: float,
    minimum: float,
    maximum: float,
) -> torch.Tensor:
    smoothed = F.avg_pool2d(
        ema[None, None],
        kernel_size=3,
        stride=1,
        padding=1,
    )[0, 0]
    weight = (smoothed / smoothed.mean().clamp_min(1.0e-12)).clamp_min(
        1.0e-12
    ).pow(gamma)
    weight = weight.clamp(minimum, maximum)
    return weight / weight.mean()


def evaluate(
    model: CoordAttentionOperator,
    tasks: dict,
    device: torch.device,
    batch_size: int,
    residual_samples: int,
) -> dict:
    metrics = {}
    l2_values = []
    pde_values = []
    for name, (_, dev, _, viscosity) in tasks.items():
        prediction = predict_fields(
            model,
            dev,
            viscosity,
            device,
            batch_size,
        )
        target = torch.from_numpy(
            np.array(dev[..., 0], dtype=np.float32, copy=True)
        )
        l2 = relative_l2(prediction, target)
        if residual_samples > 0:
            subset = prediction[:residual_samples].to(device)
            pde_map, _ = normalized_residual_map(subset, viscosity)
            pde = float(pde_map.mean().sqrt())
        else:
            pde = 0.0
        metrics[name] = {"l2": l2, "pde_rms": pde}
        l2_values.append(l2)
        pde_values.append(pde)
    metrics["mean_l2"] = float(np.mean(l2_values))
    metrics["mean_pde_rms"] = float(np.mean(pde_values))
    return metrics


def predict_fields(
    model: CoordAttentionOperator,
    fields,
    viscosity: float,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, fields.shape[0], batch_size):
            batch = torch.from_numpy(
                np.array(
                    fields[start : start + batch_size],
                    dtype=np.float32,
                    copy=True,
                )
            ).to(device)
            labels = torch.full(
                (batch.size(0),),
                viscosity,
                device=device,
            )
            outputs.append(
                model.forward_grid(batch[:, :, 0, 0], labels).cpu()
            )
    model.train()
    return torch.cat(outputs, dim=0)


def save_animation(
    frames: list[dict],
    output: Path,
) -> None:
    if not frames:
        return
    figure = plt.figure(figsize=(15, 8))
    writer = PillowWriter(fps=4)
    with writer.saving(figure, str(output), dpi=110):
        for frame in frames:
            figure.clf()
            axes = figure.subplots(2, 3)
            target = frame["target"]
            prediction = frame["prediction"]
            error = np.abs(prediction - target)
            vmax = max(np.abs(target).max(), np.abs(prediction).max())
            image = axes[0, 0].imshow(
                target,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            axes[0, 0].set_title("target")
            figure.colorbar(image, ax=axes[0, 0])
            image = axes[0, 1].imshow(
                prediction,
                origin="lower",
                aspect="auto",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            axes[0, 1].set_title("prediction")
            figure.colorbar(image, ax=axes[0, 1])
            image = axes[1, 0].imshow(
                error,
                origin="lower",
                aspect="auto",
                cmap="magma",
            )
            axes[1, 0].set_title("absolute error")
            figure.colorbar(image, ax=axes[1, 0])
            image = axes[1, 1].imshow(
                frame["data_weight"],
                origin="lower",
                aspect="auto",
                cmap="viridis",
            )
            axes[1, 1].set_title("data-error weight")
            figure.colorbar(image, ax=axes[1, 1])
            image = axes[1, 2].imshow(
                frame["weight"],
                origin="lower",
                aspect="auto",
                cmap="viridis",
            )
            axes[1, 2].set_title("physics-residual weight")
            figure.colorbar(image, ax=axes[1, 2])
            axes[0, 2].axis("off")
            figure.suptitle(
                f"step {frame['step']} | dev L2 {frame['l2']:.6f} | "
                f"physics weight {frame['physics_weight']:.2e}"
            )
            figure.tight_layout()
            writer.grab_frame()
    plt.close(figure)


def save_dashboard(
    history: list[dict],
    weight_history: list[dict],
    output: Path,
) -> None:
    if not history:
        return
    steps = [point["step"] for point in history]
    figure, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes[0, 0].plot(steps, [p["dev_mean_l2"] for p in history], label="L2")
    pde_axis = axes[0, 0].twinx()
    pde_axis.plot(
        steps,
        [p["dev_mean_pde_rms"] for p in history],
        color="#D97706",
        label="PDE RMS",
    )
    axes[0, 0].legend(loc="upper left")
    pde_axis.legend(loc="upper right")
    axes[0, 0].set_title("dev metrics")
    axes[0, 1].plot(steps, [p["data_loss"] for p in history], label="data")
    axes[0, 1].plot(steps, [p["pde_loss"] for p in history], label="pde")
    weight_axis = axes[0, 1].twinx()
    weight_axis.plot(
        steps,
        [p["physics_weight"] for p in history],
        color="#7C3AED",
        linestyle="--",
        label="physics weight",
    )
    axes[0, 1].legend(loc="upper left")
    weight_axis.legend(loc="upper right")
    axes[0, 1].set_title("training losses")
    for name in ("nu0.01", "nu0.1"):
        axes[1, 0].plot(
            steps,
            [p[f"{name}_l2"] for p in history],
            label=name,
        )
    axes[1, 0].legend()
    axes[1, 0].set_title("per-viscosity L2")
    if weight_history:
        weights = np.stack(
            [frame["data_weight"].mean(axis=0) for frame in weight_history]
        )
        image = axes[1, 1].imshow(
            weights,
            origin="lower",
            aspect="auto",
            cmap="viridis",
        )
        axes[1, 1].set_title("data-error weight evolution")
        figure.colorbar(image, ax=axes[1, 1])
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=170)
    plt.close(figure)


def save_web_3d(frames: list[dict], output: Path) -> None:
    if not frames:
        return
    payload = []
    for frame in frames:
        target = np.asarray(frame["target"])[::8, ::4]
        prediction = np.asarray(frame["prediction"])[::8, ::4]
        payload.append(
            {
                "step": int(frame["step"]),
                "l2": float(frame["l2"]),
                "physics_weight": float(frame["physics_weight"]),
                "target": target.round(6).tolist(),
                "prediction": prediction.round(6).tolist(),
                "error": np.abs(prediction - target).round(6).tolist(),
                "data_weight": np.asarray(frame["data_weight"])[::8, ::4]
                .round(6)
                .tolist(),
                "physics_weight_map": np.asarray(frame["weight"])[::8, ::4]
                .round(6)
                .tolist(),
            }
        )
    data_json = json.dumps(payload, separators=(",", ":")).replace(
        "</",
        "<\\/",
    )
    document = f"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adaptive Physics 3D Dynamics</title>
<style>
:root{{--bg:#07121b;--panel:#0d1e2a;--ink:#dcecf5;--muted:#7fa0b2;--teal:#2dd4bf;--orange:#fb923c;}}
*{{box-sizing:border-box}}body{{margin:0;background:radial-gradient(circle at 15% 10%,#123043,#07121b 55%);color:var(--ink);font:13px/1.45 ui-monospace,Consolas,monospace}}
header{{padding:16px 20px;border-bottom:1px solid #193746;display:flex;align-items:center;gap:18px;flex-wrap:wrap}}
h1{{font:600 19px/1.2 ui-sans-serif,system-ui;margin:0;color:#fff}}#readout{{color:var(--muted)}}#readout b{{color:var(--teal)}}
.controls{{margin-left:auto;display:flex;align-items:center;gap:10px}}button{{background:#123244;color:white;border:1px solid #24536a;border-radius:8px;padding:7px 13px;cursor:pointer}}button:hover{{border-color:var(--teal)}}
input[type=range]{{width:min(38vw,420px);accent-color:var(--teal)}}
main{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:14px;min-height:calc(100vh - 76px)}}
.card{{background:linear-gradient(180deg,#0e2431f2,#091923f2);border:1px solid #183847;border-radius:12px;overflow:hidden;height:420px;position:relative}}
.card h2{{font:600 12px/1 ui-sans-serif;margin:0;padding:10px 12px;color:#a8c5d4;border-bottom:1px solid #173441;letter-spacing:.04em;text-transform:uppercase}}
canvas{{display:block;width:100%;height:382px;cursor:grab}}canvas:active{{cursor:grabbing}}
.note{{position:absolute;right:10px;bottom:8px;color:#648497;font-size:10px;pointer-events:none}}
@media(max-width:1050px){{main{{grid-template-columns:repeat(2,1fr)}}.card:nth-child(5){{grid-column:span 2;}}}}
</style>
<header>
  <div><h1>Adaptive Physics 3D Dynamics</h1><div id="readout"></div></div>
  <div class="controls"><button id="play">Pause</button><input id="slider" type="range" min="0" value="0"><span id="frameLabel"></span></div>
</header>
<main>
  <section class="card"><h2>Target u*(x,t)</h2><canvas id="c0"></canvas><span class="note">drag to rotate</span></section>
  <section class="card"><h2>Prediction u(x,t)</h2><canvas id="c1"></canvas><span class="note">drag to rotate</span></section>
  <section class="card"><h2>Absolute error |u-u*|</h2><canvas id="c2"></canvas><span class="note">drag to rotate</span></section>
  <section class="card"><h2>Data-error weight</h2><canvas id="c3"></canvas><span class="note">drag to rotate</span></section>
  <section class="card"><h2>PDE-residual weight</h2><canvas id="c4"></canvas><span class="note">drag to rotate</span></section>
</main>
<pre id="err" style="display:none;position:fixed;left:0;bottom:0;margin:0;padding:8px;background:#4c1010;color:#fff;z-index:99"></pre>
<script>
const DATA={data_json};
window.onerror=(msg,src,line,col)=>{{const e=document.getElementById('err');e.style.display='block';e.textContent=`${{msg}} @ ${{line}}:${{col}}`;}};
const ids=['c0','c1','c2','c3','c4'];
const canvases=ids.map(id=>document.getElementById(id));
const ctxs=canvases.map(c=>c.getContext('2d'));
let frame=0,yaw=-0.72,pitch=0.48,playing=true,drag=false,lx=0,ly=0,lastFrameTime=0;
document.getElementById('slider').max=DATA.length-1;

function rangeOf(key){{let lo=Infinity,hi=-Infinity;for(const f of DATA)for(const row of f[key])for(const v of row){{lo=Math.min(lo,v);hi=Math.max(hi,v)}}if(hi-lo<1e-9)hi=lo+1;return [lo,hi]}}
const ranges={{target:rangeOf('target'),prediction:rangeOf('prediction'),error:rangeOf('error'),data_weight:rangeOf('data_weight'),physics_weight_map:rangeOf('physics_weight_map')}};

function colorMap(t,kind){{
  t=Math.max(0,Math.min(1,t));
  const stops=kind==='error'?[[0,10,18,35],[.35,88,30,110],[.7,235,80,48],[1,255,235,130]]:[[0,20,32,80],[.35,25,115,135],[.7,90,200,135],[1,244,245,120]];
  for(let i=1;i<stops.length;i++)if(t<=stops[i][0]){{const a=stops[i-1],b=stops[i],u=(t-a[0])/(b[0]-a[0]);return `rgb(${{a[1]+u*(b[1]-a[1])|0}},${{a[2]+u*(b[2]-a[2])|0}},${{a[3]+u*(b[3]-a[3])|0}})`}}
  return 'rgb(250,250,180)';
}}
function project(x,y,z,cx,cy,scale){{
  const cyaw=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);
  const X=(x-.5),Y=(y-.5),Z=(z-.5);
  const x1=cyaw*X-sy*Y,y1=sy*X+cyaw*Y,z1=Z;
  const y2=cp*y1-sp*z1,z2=sp*y1+cp*z1;
  const persp=1/(1.9-z2*.55);
  return [cx+x1*scale*persp,cy-y2*scale*persp,z2];
}}
function drawSurface(canvas,ctx,values,kind,label){{
  const dpr=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;
  if(canvas.width!==w*dpr||canvas.height!==h*dpr){{canvas.width=w*dpr;canvas.height=h*dpr}}
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  const rows=values.length,cols=values[0].length,[lo,hi]=ranges[kind],cx=w*.5,cy=h*.55,scale=Math.min(w,h)*.58;
  const quads=[];
  for(let i=0;i<rows-1;i++)for(let j=0;j<cols-1;j++){{
    const pts=[];
    for(const [di,dj] of [[0,0],[1,0],[1,1],[0,1]]){{
      const v=values[i+di][j+dj],z=(v-lo)/(hi-lo);
      const p=project(j/(cols-1),i/(rows-1),z,cx,cy,scale);pts.push(p);
    }}
    const depth=pts.reduce((s,p)=>s+p[2],0)/4;
    const v=(values[i][j]+values[i+1][j]+values[i+1][j+1]+values[i][j+1])/4;
    quads.push({{pts,depth,color:colorMap((v-lo)/(hi-lo),kind),v}});
  }}
  quads.sort((a,b)=>a.depth-b.depth);
  for(const q of quads){{ctx.beginPath();ctx.moveTo(q.pts[0][0],q.pts[0][1]);for(let k=1;k<4;k++)ctx.lineTo(q.pts[k][0],q.pts[k][1]);ctx.closePath();ctx.fillStyle=q.color;ctx.fill();ctx.strokeStyle='rgba(3,10,18,.20)';ctx.lineWidth=.35;ctx.stroke();}}
  ctx.lineWidth=1.35;
  for(let i=0;i<rows;i+=2){{const avg=values[i].reduce((a,b)=>a+b,0)/cols;ctx.strokeStyle=colorMap((avg-lo)/(hi-lo),kind);ctx.beginPath();for(let j=0;j<cols;j++){{const z=(values[i][j]-lo)/(hi-lo),p=project(j/(cols-1),i/(rows-1),z,cx,cy,scale);if(j===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1]);}}ctx.stroke();}}
  ctx.strokeStyle='rgba(226,244,255,.24)';ctx.lineWidth=.62;
  for(let j=0;j<cols;j+=2){{ctx.beginPath();for(let i=0;i<rows;i++){{const z=(values[i][j]-lo)/(hi-lo),p=project(j/(cols-1),i/(rows-1),z,cx,cy,scale);if(i===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1]);}}ctx.stroke();}}
  ctx.fillStyle='rgba(220,236,245,.82)';ctx.font='11px monospace';ctx.fillText(label,10,h-12);
}}
function draw(){{
  const f=DATA[frame];
  drawSurface(canvases[0],ctxs[0],f.target,'target','u*(x,t)');
  drawSurface(canvases[1],ctxs[1],f.prediction,'prediction','u(x,t)');
  drawSurface(canvases[2],ctxs[2],f.error,'error','|u-u*|');
  drawSurface(canvases[3],ctxs[3],f.data_weight,'data_weight','data-error weight');
  drawSurface(canvases[4],ctxs[4],f.physics_weight_map,'physics_weight_map','PDE-residual weight');
  document.getElementById('readout').innerHTML=`frame <b>${{frame+1}}/${{DATA.length}}</b> · step <b>${{f.step}}</b> · dev L2 <b>${{f.l2.toFixed(6)}}</b> · physics weight <b>${{f.physics_weight.toExponential(2)}}</b>`;
  document.getElementById('frameLabel').textContent=`${{f.step}}`;
  document.getElementById('slider').value=frame;
}}
function tick(ts){{if(playing&&ts-lastFrameTime>1100){{frame=(frame+1)%DATA.length;lastFrameTime=ts;draw();}}requestAnimationFrame(tick)}}
document.getElementById('play').onclick=e=>{{playing=!playing;e.target.textContent=playing?'Pause':'Play'}};
document.getElementById('slider').oninput=e=>{{frame=+e.target.value;draw()}};
canvases.forEach(c=>{{c.onmousedown=e=>{{drag=true;lx=e.clientX;ly=e.clientY}};}});
window.onmouseup=()=>drag=false;
window.onmousemove=e=>{{if(!drag)return;yaw+=(e.clientX-lx)*.008;pitch=Math.max(-1.2,Math.min(1.2,pitch+(e.clientY-ly)*.006));lx=e.clientX;ly=e.clientY;draw()}};
window.onresize=draw;
window.addEventListener('load',()=>{{draw();setTimeout(draw,120);requestAnimationFrame(tick);}});
</script>
</html>"""
    output.write_text(document, encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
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
    config = OperatorConfig(**operator)
    model = CoordAttentionOperator(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.train()

    tasks = viscosity_tasks(args.dev_samples, args.test_samples)
    ema = {
        name: torch.ones(256, 101, device=device)
        for name in tasks
    }
    data_ema = {
        name: torch.ones(256, 101, device=device)
        for name in tasks
    }
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1.0e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=1.0e-7,
    )
    initial_dev = evaluate(
        model,
        tasks,
        device,
        args.eval_batch_size,
        args.residual_eval_samples,
    )
    data_budget = initial_dev["mean_l2"] * (1.0 + args.max_l2_increase)
    physics_weight = args.physics_weight
    best_score = initial_dev["mean_pde_rms"]
    best_l2 = initial_dev["mean_l2"]
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    print(
        {
            "step": 0,
            "dev_mean_l2": initial_dev["mean_l2"],
            "dev_mean_pde_rms": initial_dev["mean_pde_rms"],
            "data_budget": data_budget,
            "physics_weight": physics_weight,
        },
        flush=True,
    )
    history = []
    frames = []
    weight_history = []
    started = time.time()
    micro = args.batch_size
    half = micro // 2
    if half < 1 or micro % 2:
        raise ValueError("--batch-size must be positive and even")

    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        loss_data_sum = 0.0
        loss_pde_sum = 0.0
        current_residual = {}
        current_error = {}
        for _ in range(args.grad_accum):
            target_parts = []
            viscosity_parts = []
            for name in ("nu0.01", "nu0.1"):
                train = tasks[name][0]
                indices = torch.randint(0, train.shape[0], (half,))
                target_parts.append(gather_fields(train, indices))
                viscosity = tasks[name][3]
                viscosity_parts.append(
                    torch.full((half,), viscosity)
                )
            target = torch.cat(target_parts, dim=0).to(device)
            viscosity = torch.cat(viscosity_parts, dim=0).to(device)
            prediction = model.forward_grid(target[:, :, 0, 0], viscosity)
            error_map = (prediction - target[:, :, :, 0]).square()
            group_pde_losses = []
            group_data_losses = []
            offset = 0
            for name in ("nu0.01", "nu0.1"):
                count = half
                group_prediction = prediction[offset : offset + count]
                residual_map, _ = normalized_residual_map(
                    group_prediction,
                    tasks[name][3],
                )
                group_error = error_map[offset : offset + count]
                weight = torch.ones_like(ema[name])
                if step + 1 > args.physics_warmup:
                    weight = adaptive_weights(
                        ema[name],
                        args.weight_gamma,
                        args.weight_min,
                        args.weight_max,
                    )
                data_weight = 1.0 + args.data_focus * (
                    adaptive_weights(
                        data_ema[name],
                        args.data_error_gamma,
                        0.5,
                        args.data_error_max,
                    )
                    - 1.0
                )
                group_pde_losses.append((residual_map * weight).mean())
                group_data_losses.append(
                    (group_error * data_weight).sum()
                    / data_weight.sum()
                )
                current_residual[name] = residual_map.detach().mean(0)
                current_error[name] = group_error.detach().mean(0)
                offset += count
            data_loss = 0.5 * (group_data_losses[0] + group_data_losses[1])
            pde_loss = 0.5 * (group_pde_losses[0] + group_pde_losses[1])
            ramp = min(1.0, (step + 1) / max(args.physics_warmup, 1))
            loss = data_loss + physics_weight * ramp * pde_loss
            (loss / args.grad_accum).backward()
            loss_data_sum += float(data_loss.detach())
            loss_pde_sum += float(pde_loss.detach())
            del prediction, target, data_loss, pde_loss, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for name, residual in current_residual.items():
                ema[name].mul_(args.ema_decay).add_(
                    residual,
                    alpha=1.0 - args.ema_decay,
                )
            for name, error in current_error.items():
                data_ema[name].mul_(args.ema_decay).add_(
                    error,
                    alpha=1.0 - args.ema_decay,
                )

        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            metrics = evaluate(
                model,
                tasks,
                device,
                args.eval_batch_size,
                args.residual_eval_samples,
            )
            score = metrics["mean_l2"] + args.score_weight * metrics[
                "mean_pde_rms"
            ]
            point = {
                "step": step + 1,
                "data_loss": loss_data_sum / args.grad_accum,
                "pde_loss": loss_pde_sum / args.grad_accum,
                "dev_mean_l2": metrics["mean_l2"],
                "dev_mean_pde_rms": metrics["mean_pde_rms"],
                "nu0.01_l2": metrics["nu0.01"]["l2"],
                "nu0.1_l2": metrics["nu0.1"]["l2"],
                "score": score,
                "physics_weight": physics_weight,
                "data_budget": data_budget,
                "within_budget": metrics["mean_l2"] <= data_budget,
            }
            history.append(point)
            feasible = metrics["mean_l2"] <= data_budget
            if feasible and metrics["mean_pde_rms"] < best_score:
                best_score = metrics["mean_pde_rms"]
                best_l2 = metrics["mean_l2"]
                best_step = step + 1
                best_state = copy.deepcopy(model.state_dict())
            if feasible and metrics["mean_l2"] <= best_l2:
                physics_weight = min(
                    args.max_physics_weight,
                    physics_weight * args.physics_weight_growth,
                )
            elif not feasible:
                physics_weight = max(
                    args.min_physics_weight,
                    physics_weight * args.physics_weight_decay,
                )
            print(point, flush=True)

            name = "nu0.1"
            dev = tasks[name][1]
            sample = np.array(dev[0], dtype=np.float32)[None]
            sample_prediction = predict_fields(
                model,
                sample,
                tasks[name][3],
                device,
                1,
            ).numpy()[0]
            weight = adaptive_weights(
                ema[name],
                args.weight_gamma,
                args.weight_min,
                args.weight_max,
            ).detach().cpu().numpy()
            data_weight = adaptive_weights(
                data_ema[name],
                args.data_error_gamma,
                0.5,
                args.data_error_max,
            ).detach().cpu().numpy()
            frames.append(
                {
                    "step": step + 1,
                    "l2": metrics[name]["l2"],
                    "target": sample[0, :, :, 0],
                    "prediction": sample_prediction,
                    "weight": weight,
                    "data_weight": data_weight,
                    "physics_weight": physics_weight,
                }
            )
            weight_history.append(
                {
                    "step": step + 1,
                    "weight": weight,
                    "data_weight": data_weight,
                }
            )
            model.train()

    model.load_state_dict(best_state)
    final_dev = evaluate(
        model,
        tasks,
        device,
        args.eval_batch_size,
        args.residual_eval_samples,
    )
    for name, (_, _, test, viscosity) in tasks.items():
        prediction = predict_fields(
            model,
            test,
            viscosity,
            device,
            args.eval_batch_size,
        )
        target = torch.from_numpy(
            np.array(test[..., 0], dtype=np.float32, copy=True)
        )
        final_dev[f"test_{name}_l2"] = relative_l2(prediction, target)
    result = {
        "source_checkpoint": str(args.source_checkpoint),
        "parameter_count": count_parameters(model),
        "best_step": best_step,
        "best_score": best_score,
        "best_l2": best_l2,
        "data_budget": data_budget,
        "dev": final_dev,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "training_seconds": time.time() - started,
        "history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state, "operator": operator},
        args.output_dir / "model.pt",
    )
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    save_animation(frames, args.output_dir / "training_dynamics.gif")
    save_web_3d(frames, args.output_dir / "training_dynamics_3d.html")
    save_dashboard(
        history,
        weight_history,
        args.output_dir / "training_dashboard.png",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
