"""Live HTTP + Web 3D controller for adaptive Burgers physics training."""
from __future__ import annotations

import argparse
import copy
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from adaptive_physics_burgers import (
    adaptive_weights,
    evaluate,
    normalized_residual_map,
    predict_fields,
    viscosity_tasks,
)
from burgers_common import count_parameters, relative_l2
from coord_attention_operator import CoordAttentionOperator, OperatorConfig
from finetune_multiviscosity_burgers import gather_fields


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = (
    ROOT
    / "experiments"
    / "burgers_multiviscosity"
    / "adaptive_physics_s7_5k"
    / "model.pt"
)


def downsample(values: torch.Tensor | np.ndarray) -> list:
    array = np.asarray(values)
    return array[::8, ::4].round(6).tolist()


class LiveTrainer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.RLock()
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        checkpoint = torch.load(
            args.source_checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        valid = set(OperatorConfig.__dataclass_fields__)
        self.operator = {
            key: value
            for key, value in checkpoint["operator"].items()
            if key in valid
        }
        config = OperatorConfig(**self.operator)
        self.model = CoordAttentionOperator(config).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.train()
        self.tasks = viscosity_tasks(args.dev_samples, args.test_samples)
        self.ema = {
            name: torch.ones(256, 101, device=self.device)
            for name in self.tasks
        }
        self.data_ema = {
            name: torch.ones(256, 101, device=self.device)
            for name in self.tasks
        }
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=1.0e-4,
        )
        self.step = 0
        self.status = "running"
        self.history = []
        self.control = {
            "physics_weight": args.physics_weight,
            "data_focus": args.data_focus,
            "lr": args.lr,
            "paused": False,
            "auto_weight": True,
        }
        self.initial_dev = evaluate(
            self.model,
            self.tasks,
            self.device,
            args.eval_batch_size,
            args.residual_eval_samples,
        )
        self.best_l2 = self.initial_dev["mean_l2"]
        self.best_pde = self.initial_dev["mean_pde_rms"]
        self.score_weight = args.score_weight
        self.best_score = (
            self.best_l2 + self.score_weight * self.best_pde
        )
        self.data_budget = self.best_l2 * (1.0 + args.max_l2_increase)
        self.best_state = copy.deepcopy(self.model.state_dict())
        self.best_step = 0
        self.current_metrics = dict(self.initial_dev)
        self.metrics_split = "dev"
        self.final_test = None
        self.frame = self._build_frame(step=0, l2=self.best_l2)

    def _build_frame(self, step: int, l2: float) -> dict:
        name = "nu0.1"
        sample = np.array(self.tasks[name][1][0], dtype=np.float32)[None]
        prediction = predict_fields(
            self.model,
            sample,
            self.tasks[name][3],
            self.device,
            1,
        ).numpy()[0]
        target = sample[0, :, :, 0]
        data_weight = adaptive_weights(
            self.data_ema[name],
            self.args.data_error_gamma,
            0.5,
            self.args.data_error_max,
        ).detach().cpu().numpy()
        physics_weight_map = adaptive_weights(
            self.ema[name],
            self.args.weight_gamma,
            self.args.weight_min,
            self.args.weight_max,
        ).detach().cpu().numpy()
        return {
            "step": step,
            "l2": float(l2),
            "physics_weight": float(self.control["physics_weight"]),
            "target": downsample(target),
            "prediction": downsample(prediction),
            "error": downsample(np.abs(prediction - target)),
            "data_weight": downsample(data_weight),
            "physics_weight_map": downsample(physics_weight_map),
        }

    def update_control(self, payload: dict) -> None:
        with self.lock:
            for key in (
                "physics_weight",
                "data_focus",
                "lr",
                "paused",
                "auto_weight",
            ):
                if key in payload:
                    self.control[key] = payload[key]
            if "lr" in payload:
                for group in self.optimizer.param_groups:
                    group["lr"] = float(payload["lr"])

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "status": self.status,
                "step": self.step,
                "steps": self.args.steps,
                "metrics": self.current_metrics,
                "metrics_split": self.metrics_split,
                "final_test": self.final_test,
                "control": dict(self.control),
                "best_step": self.best_step,
                "best_l2": self.best_l2,
                "best_pde": self.best_pde,
                "best_score": self.best_score,
                "history": self.history[-30:],
                "frame": self.frame,
            }

    def _step(self) -> None:
        target_parts = []
        viscosity_parts = []
        micro = self.args.micro_batch_size
        half = micro // 2
        for name in ("nu0.01", "nu0.1"):
            train = self.tasks[name][0]
            indices = torch.randint(0, train.shape[0], (half,))
            target_parts.append(gather_fields(train, indices))
            viscosity_parts.append(
                torch.full((half,), self.tasks[name][3])
            )
        target = torch.cat(target_parts, dim=0).to(self.device)
        viscosity = torch.cat(viscosity_parts, dim=0).to(self.device)
        prediction = self.model.forward_grid(target[:, :, 0, 0], viscosity)
        error_map = (prediction - target[:, :, :, 0]).square()
        pde_losses = []
        data_losses = []
        current_residual = {}
        current_error = {}
        offset = 0
        for name in ("nu0.01", "nu0.1"):
            residual_map, _ = normalized_residual_map(
                prediction[offset : offset + half],
                self.tasks[name][3],
            )
            weight = adaptive_weights(
                self.ema[name],
                self.args.weight_gamma,
                self.args.weight_min,
                self.args.weight_max,
            )
            data_weight = 1.0 + self.control["data_focus"] * (
                adaptive_weights(
                    self.data_ema[name],
                    self.args.data_error_gamma,
                    0.5,
                    self.args.data_error_max,
                )
                - 1.0
            )
            pde_losses.append((residual_map * weight).mean())
            group_error = error_map[offset : offset + half]
            data_losses.append(
                (group_error * data_weight).sum() / data_weight.sum()
            )
            current_residual[name] = residual_map.detach().mean(0)
            current_error[name] = group_error.detach().mean(0)
            offset += half
        data_loss = 0.5 * (data_losses[0] + data_losses[1])
        pde_loss = 0.5 * (pde_losses[0] + pde_losses[1])
        loss = (
            data_loss
            + float(self.control["physics_weight"]) * pde_loss
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        with torch.no_grad():
            for name in ("nu0.01", "nu0.1"):
                self.ema[name].mul_(self.args.ema_decay).add_(
                    current_residual[name],
                    alpha=1.0 - self.args.ema_decay,
                )
                self.data_ema[name].mul_(self.args.ema_decay).add_(
                    current_error[name],
                    alpha=1.0 - self.args.ema_decay,
                )
        self.step += 1
        if self.step % self.args.eval_every == 0 or self.step >= self.args.steps:
            metrics = evaluate(
                self.model,
                self.tasks,
                self.device,
                self.args.eval_batch_size,
                self.args.residual_eval_samples,
            )
            feasible = metrics["mean_l2"] <= self.data_budget
            score = (
                metrics["mean_l2"]
                + self.score_weight * metrics["mean_pde_rms"]
            )
            if feasible and score < self.best_score:
                self.best_score = score
                self.best_pde = metrics["mean_pde_rms"]
                self.best_l2 = metrics["mean_l2"]
                self.best_step = self.step
                self.best_state = copy.deepcopy(self.model.state_dict())
            if self.control["auto_weight"]:
                if feasible and metrics["mean_l2"] <= self.best_l2:
                    self.control["physics_weight"] = min(
                        self.args.max_physics_weight,
                        float(self.control["physics_weight"])
                        * self.args.physics_weight_growth,
                    )
                elif not feasible:
                    self.control["physics_weight"] = max(
                        self.args.min_physics_weight,
                        float(self.control["physics_weight"])
                        * self.args.physics_weight_decay,
                    )
            self.current_metrics = metrics
            self.frame = self._build_frame(self.step, metrics["mean_l2"])
            self.history.append(
                {
                    "step": self.step,
                    "l2": metrics["mean_l2"],
                    "pde": metrics["mean_pde_rms"],
                    "data_loss": float(data_loss.detach()),
                    "pde_loss": float(pde_loss.detach()),
                    "physics_weight": float(self.control["physics_weight"]),
                    "score": score,
                    "within_budget": feasible,
                }
            )

    def run(self) -> None:
        while self.step < self.args.steps:
            with self.lock:
                if self.control["paused"]:
                    need_step = False
                else:
                    need_step = True
            if not need_step:
                time.sleep(0.25)
                continue
            try:
                with self.lock:
                    self._step()
            except Exception as error:
                with self.lock:
                    self.status = f"error: {error}"
                return
        with self.lock:
            self.model.load_state_dict(self.best_state)
            test_tasks = {
                name: (
                    self.tasks[name][0],
                    self.tasks[name][2],
                    self.tasks[name][2],
                    self.tasks[name][3],
                )
                for name in self.tasks
            }
            test = evaluate(
                self.model,
                test_tasks,
                self.device,
                self.args.eval_batch_size,
                self.args.residual_eval_samples,
            )
            best_dev = evaluate(
                self.model,
                self.tasks,
                self.device,
                self.args.eval_batch_size,
                self.args.residual_eval_samples,
            )
            result = {
                "parameter_count": count_parameters(self.model),
                "best_step": self.best_step,
                "best_l2": self.best_l2,
                "best_pde": self.best_pde,
                "best_score": self.best_score,
                "dev": best_dev,
                "test": test,
                "control": self.control,
                "history": self.history,
                "config": {
                    key: str(value) if isinstance(value, Path) else value
                    for key, value in vars(self.args).items()
                },
            }
            self.args.output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "state_dict": self.best_state,
                    "operator": self.operator,
                    "ema": {
                        name: values.detach().cpu()
                        for name, values in self.ema.items()
                    },
                    "data_ema": {
                        name: values.detach().cpu()
                        for name, values in self.data_ema.items()
                    },
                },
                self.args.output_dir / "model.pt",
            )
            (self.args.output_dir / "metrics.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.current_metrics = best_dev
            self.metrics_split = "dev"
            self.final_test = test
            self.frame = self._build_frame(self.best_step, best_dev["mean_l2"])
            self.status = "finished"

    def replay(self, metrics_path: Path) -> None:
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
        checkpoint = torch.load(
            self.args.output_dir / "model.pt",
            map_location=self.device,
            weights_only=False,
        )
        with self.lock:
            self.model.load_state_dict(checkpoint["state_dict"])
            self.model.eval()
            for key, target in (
                ("ema", self.ema),
                ("data_ema", self.data_ema),
            ):
                saved = checkpoint.get(key, {})
                for name, values in saved.items():
                    if name in target:
                        target[name].copy_(
                            torch.as_tensor(values, device=self.device)
                        )
            self.status = "finished"
            self.step = int(
                result.get("config", {}).get("steps", self.args.steps)
            )
            self.best_step = int(result.get("best_step", self.step))
            self.best_l2 = float(result["dev"]["mean_l2"])
            self.best_pde = float(result["dev"]["mean_pde_rms"])
            self.best_score = float(
                result.get("best_score", self.best_l2)
            )
            self.current_metrics = result["dev"]
            self.metrics_split = "dev"
            self.final_test = result["test"]
            self.history = result.get("history", [])
            self.control.update(result.get("control", {}))
            self.frame = self._build_frame(
                self.best_step,
                self.current_metrics["mean_l2"],
            )


def page_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Live Adaptive Physics 3D</title>
<style>
:root{--bg:#07121b;--panel:#0d1e2a;--ink:#dcecf5;--muted:#7fa0b2;--teal:#2dd4bf}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 10%,#123043,#07121b 55%);color:var(--ink);font:13px/1.45 ui-monospace,Consolas,monospace}
header{padding:14px 18px;border-bottom:1px solid #193746;display:flex;align-items:center;gap:14px;flex-wrap:wrap}
h1{font:600 19px/1.2 ui-sans-serif,system-ui;margin:0;color:#fff}#readout{color:var(--muted)}#readout b{color:var(--teal)}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.control{display:flex;gap:5px;align-items:center;color:var(--muted)}input[type=range]{width:110px;accent-color:var(--teal)}button{background:#123244;color:#fff;border:1px solid #24536a;border-radius:7px;padding:6px 11px;cursor:pointer}button:hover{border-color:var(--teal)}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;padding:14px}.card{background:linear-gradient(180deg,#0e2431f2,#091923f2);border:1px solid #183847;border-radius:12px;overflow:hidden;height:420px;position:relative}.card h2{font:600 12px/1 ui-sans-serif;margin:0;padding:10px 12px;color:#a8c5d4;border-bottom:1px solid #173441;text-transform:uppercase}canvas{display:block;width:100%;height:382px;cursor:grab}.note{position:absolute;right:10px;bottom:8px;color:#648497;font-size:10px}
@media(max-width:1050px){main{grid-template-columns:repeat(2,1fr)}}@media(max-width:720px){main{grid-template-columns:1fr}.card{height:340px}canvas{height:302px}}
</style>
<header><div><h1>Live Adaptive Physics 3D</h1><div id="readout">loading...</div></div>
<div class="controls">
<button id="pause">Pause</button>
<label class="control">physics <input id="pw" type="range" min="0" max="0.0005" step="0.000005"></label>
<label class="control">data focus <input id="df" type="range" min="0" max="1" step="0.05"></label>
<label class="control">lr <input id="lr" type="range" min="-8" max="-5" step="0.1"></label>
<label class="control"><input id="auto" type="checkbox"> auto</label>
</div></header>
<main>
<section class="card"><h2>Target u*(x,t)</h2><canvas id="c0"></canvas><span class="note">drag to rotate</span></section>
<section class="card"><h2>Prediction u(x,t)</h2><canvas id="c1"></canvas><span class="note">drag to rotate</span></section>
<section class="card"><h2>Absolute error |u-u*|</h2><canvas id="c2"></canvas><span class="note">drag to rotate</span></section>
<section class="card"><h2>Data-error weight</h2><canvas id="c3"></canvas><span class="note">drag to rotate</span></section>
<section class="card"><h2>PDE-residual weight</h2><canvas id="c4"></canvas><span class="note">drag to rotate</span></section>
</main>
<script>
const ids=['c0','c1','c2','c3','c4'],canvases=ids.map(id=>document.getElementById(id)),ctxs=canvases.map(c=>c.getContext('2d'));
let STATE=null,yaw=-0.72,pitch=0.48,drag=false,lx=0,ly=0,controlsInitialized=false;
function colorMap(t,kind){t=Math.max(0,Math.min(1,t));const stops=kind==='error'?[[0,20,10,40],[.35,110,30,120],[.7,245,85,50],[1,255,235,130]]:[[0,24,36,88],[.35,30,125,145],[.7,100,210,145],[1,245,245,120]];for(let i=1;i<stops.length;i++)if(t<=stops[i][0]){const a=stops[i-1],b=stops[i],u=(t-a[0])/(b[0]-a[0]);return `rgb(${a[1]+u*(b[1]-a[1])|0},${a[2]+u*(b[2]-a[2])|0},${a[3]+u*(b[3]-a[3])|0})`}return 'rgb(245,245,130)'}
function project(x,y,z,cx,cy,scale){const cyaw=Math.cos(yaw),sy=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch);const X=x-.5,Y=y-.5,Z=z-.5,x1=cyaw*X-sy*Y,y1=sy*X+cyaw*Y,z1=Z,y2=cp*y1-sp*z1,z2=sp*y1+cp*z1,persp=1/(1.9-z2*.55);return [cx+x1*scale*persp,cy-y2*scale*persp]}
function range(values){let lo=Infinity,hi=-Infinity;for(const row of values)for(const v of row){lo=Math.min(lo,v);hi=Math.max(hi,v)}if(hi-lo<1e-9)hi=lo+1;return [lo,hi]}
function drawSurface(canvas,ctx,values,kind){const dpr=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight;if(canvas.width!==w*dpr||canvas.height!==h*dpr){canvas.width=w*dpr;canvas.height=h*dpr}ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);const rows=values.length,cols=values[0].length,[lo,hi]=range(values),cx=w*.5,cy=h*.54,scale=Math.min(w,h)*.61;ctx.lineWidth=1.45;for(let i=0;i<rows;i+=2){let sum=0;for(const v of values[i])sum+=v;ctx.strokeStyle=colorMap((sum/cols-lo)/(hi-lo),kind);ctx.beginPath();for(let j=0;j<cols;j++){const z=(values[i][j]-lo)/(hi-lo),p=project(j/(cols-1),i/(rows-1),z,cx,cy,scale);if(j===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1])}ctx.stroke()}ctx.strokeStyle='rgba(220,240,255,.25)';ctx.lineWidth=.55;for(let j=0;j<cols;j+=2){ctx.beginPath();for(let i=0;i<rows;i++){const z=(values[i][j]-lo)/(hi-lo),p=project(j/(cols-1),i/(rows-1),z,cx,cy,scale);if(i===0)ctx.moveTo(p[0],p[1]);else ctx.lineTo(p[0],p[1])}ctx.stroke()}}
function draw(){if(!STATE||!STATE.frame)return;const f=STATE.frame;drawSurface(canvases[0],ctxs[0],f.target,'target');drawSurface(canvases[1],ctxs[1],f.prediction,'prediction');drawSurface(canvases[2],ctxs[2],f.error,'error');drawSurface(canvases[3],ctxs[3],f.data_weight,'data');drawSurface(canvases[4],ctxs[4],f.physics_weight_map,'physics');const m=STATE.metrics||{},t=STATE.final_test;document.getElementById('readout').innerHTML=`<b>${STATE.status}</b> · step <b>${STATE.step}/${STATE.steps}</b> · best <b>${STATE.best_step}/${STATE.steps}</b> · ${STATE.metrics_split||'dev'} L2 <b>${(m.mean_l2||f.l2).toFixed(6)}</b> · PDE <b>${(m.mean_pde_rms||0).toFixed(5)}</b>${t?` · test L2 <b>${t.mean_l2.toFixed(6)}</b> · test PDE <b>${t.mean_pde_rms.toFixed(5)}</b>`:''} · weight <b>${(STATE.control.physics_weight||0).toExponential(2)}</b>`;document.getElementById('pause').textContent=STATE.control.paused?'Resume':'Pause';if(!controlsInitialized){document.getElementById('pw').value=STATE.control.physics_weight;document.getElementById('df').value=STATE.control.data_focus;document.getElementById('lr').value=Math.log10(STATE.control.lr);document.getElementById('auto').checked=STATE.control.auto_weight;controlsInitialized=true}}
async function refresh(){try{const r=await fetch('/state',{cache:'no-store'});STATE=await r.json();draw()}catch(e){document.getElementById('readout').textContent='server disconnected: '+e}setTimeout(refresh,900)}
async function send(payload){await fetch('/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});refresh()}
document.getElementById('pause').onclick=()=>send({paused:!STATE.control.paused});
document.getElementById('pw').oninput=e=>send({physics_weight:+e.target.value,auto_weight:false});
document.getElementById('df').oninput=e=>send({data_focus:+e.target.value});
document.getElementById('lr').oninput=e=>send({lr:Math.pow(10,+e.target.value)});
document.getElementById('auto').onchange=e=>send({auto_weight:e.target.checked});
canvases.forEach(c=>c.onmousedown=e=>{drag=true;lx=e.clientX;ly=e.clientY});
window.onmouseup=()=>drag=false;window.onmousemove=e=>{if(!drag)return;yaw+=(e.clientX-lx)*.008;pitch=Math.max(-1.2,Math.min(1.2,pitch+(e.clientY-ly)*.006));lx=e.clientX;ly=e.clientY;draw()};window.onresize=draw;refresh();
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    trainer: LiveTrainer

    def log_message(self, format: str, *args) -> None:
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, page_html().encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/state":
            body = json.dumps(self.trainer.snapshot()).encode("utf-8")
            self._send(200, body, "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if self.path != "/control":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        self.trainer.update_control(payload)
        body = json.dumps(self.trainer.snapshot()).encode("utf-8")
        self._send(200, body, "application/json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--replay-metrics", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-7)
    parser.add_argument("--physics-weight", type=float, default=2.0e-5)
    parser.add_argument("--min-physics-weight", type=float, default=5.0e-9)
    parser.add_argument("--max-physics-weight", type=float, default=5.0e-4)
    parser.add_argument("--physics-weight-decay", type=float, default=0.7)
    parser.add_argument("--physics-weight-growth", type=float, default=1.15)
    parser.add_argument("--data-focus", type=float, default=0.5)
    parser.add_argument("--data-error-gamma", type=float, default=0.3)
    parser.add_argument("--data-error-max", type=float, default=2.0)
    parser.add_argument("--weight-gamma", type=float, default=0.5)
    parser.add_argument("--weight-min", type=float, default=0.25)
    parser.add_argument("--weight-max", type=float, default=4.0)
    parser.add_argument("--ema-decay", type=float, default=0.95)
    parser.add_argument("--max-l2-increase", type=float, default=0.0002)
    parser.add_argument("--score-weight", type=float, default=0.01)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--residual-eval-samples", type=int, default=64)
    parser.add_argument("--dev-samples", type=int, default=256)
    parser.add_argument("--test-samples", type=int, default=256)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "burgers_multiviscosity"
            / "live_web_training"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    trainer = LiveTrainer(args)
    Handler.trainer = trainer
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    if args.replay_metrics is not None:
        trainer.replay(args.replay_metrics)
    else:
        thread = threading.Thread(target=trainer.run, daemon=True)
        thread.start()
    print(f"live dashboard: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
