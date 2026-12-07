# Reproducibility Protocol

## Environment

- Python 3.12
- PyTorch 2.14.1 + CUDA 13.0
- NVIDIA RTX 4060 Laptop GPU, 8 GB
- CPU-only execution is supported but not benchmarked

Create or reuse the project virtual environment:

```powershell
code\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
```

## Data

All headline data come from the official PDEBench datasets:

- `datasets/pdebench_burgers_official`
- `datasets/pdebench_advection_beta1_official`
- `datasets/pdebench_advection_beta{01,02,04,07,20,40,70}_official`
- `datasets/pdebench_diff_sorp_official`
- `datasets/pdebench_diff_react_2d_t10`
- `datasets/pdebench_ns_incom_2d`

The external Burgers `Nu=0.1` test set is fetched without downloading the
full 8.2 GB HDF5:

```powershell
code\.venv\Scripts\python.exe datasets\fetch_burgers_external.py `
  --url https://hf-mirror.com/datasets/pdebench/Burgers/resolve/main/1D_Burgers_Sols_Nu0.1.hdf5 `
  --output datasets\external\burgers_nu0.1\test.npz `
  --samples 1000
```

The full fair cross-viscosity comparison uses the official partitions
`train=1000:9000`, `dev=9000:10000`, and `test=0:1000`:

```powershell
code\.venv\Scripts\python.exe datasets\download_parallel.py `
  --url https://hf-mirror.com/datasets/pdebench/Burgers/resolve/main/1D_Burgers_Sols_Nu0.1.hdf5 `
  --output datasets\pdebench_raw\1D_Burgers_Sols_Nu0.1.hdf5 `
  --sha256 8d6a049dddb30820a09abb7b5092c0960ab04661941ed58b990786a30c0d0e5a `
  --connections 32

code\.venv\Scripts\python.exe datasets\fetch_burgers_external.py `
  --input datasets\pdebench_raw\1D_Burgers_Sols_Nu0.1.hdf5 `
  --output datasets\external\burgers_nu0.1_full\train.npz `
  --start 1000 --samples 8000 --batch-size 128
```

Copy the existing official `dev.npz` and `test.npz` into
`datasets\external\burgers_nu0.1_full`, then convert all three splits:

```powershell
code\.venv\Scripts\python.exe datasets\npz_fields_to_parquet.py `
  --input-dir datasets\external\burgers_nu0.1_full `
  --output-dir datasets\external\burgers_nu0.1_full_parquet `
  --prefix burgers_nu0.1_full --parameters Burgers_Sols_Nu0.1
```

## Training and Evaluation

Primary 1D dual-metric runs:

```powershell
code\.venv\Scripts\python.exe code\run_pg_derivative_refiner_queue.py `
  --seeds 7 11 23 --steps 4000

code\.venv\Scripts\python.exe code\run_pg_advection_output_refiner_queue.py `
  --seeds 7 11 23 --steps 4000
```

Residual and statistical audits:

```powershell
code\.venv\Scripts\python.exe code\analyze_residual_credibility.py
code\.venv\Scripts\python.exe code\analyze_paired_statistics.py
code\.venv\Scripts\python.exe code\analyze_2d_physics.py
```

External generalization:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --steps 6000 --batch-size 64 --lr 0.0001 --eval-every 250 --seed 7

code\.venv\Scripts\python.exe code\evaluate_burgers_external_viscosity.py
code\.venv\Scripts\python.exe code\evaluate_advection_refiner_generalization.py
```

Fair trained-FNO baseline for `Nu=0.1`:

```powershell
code\.venv\Scripts\python.exe datasets\npz_fields_to_parquet.py `
  --input-dir datasets\external\burgers_nu0.1 `
  --output-dir datasets\external\burgers_nu0.1_parquet `
  --prefix burgers_nu0.1 --parameters Burgers_Sols_Nu0.1

code\.venv\Scripts\python.exe code\baselines_1d_burgers.py `
  --model fno --data-dir datasets\external\burgers_nu0.1_parquet `
  --dataset-prefix burgers_nu0.1 --train-samples 2000 `
  --dev-samples 1000 --test-samples 1000 `
  --steps 24000 --batch-size 64 --width 104 --modes 10 --layers 4 `
  --seed 7 --output-dir experiments\burgers_multiviscosity\fno_nu0.1_s7_24k
```

Full-data baselines and the conditional PG model:

```powershell
code\.venv\Scripts\python.exe code\baselines_1d_burgers.py `
  --model fno --data-dir datasets\external\burgers_nu0.1_full_parquet `
  --dataset-prefix burgers_nu0.1_full --train-samples 8000 `
  --dev-samples 1000 --test-samples 1000 `
  --steps 24000 --batch-size 64 --width 104 --modes 10 --layers 4 `
  --seed 7 --output-dir experiments\burgers_multiviscosity\fno_nu0.1_full_s7_24k

code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --steps 6000 --batch-size 64 --grad-accum 16 `
  --lr 0.0001 --eval-every 250 --seed 7 `
  --distill-weight 0.0 --train-scope all `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_6k_full
```

The reported low-memory run used gradient accumulation to keep effective batch
size 64 while other applications occupied the 8 GB GPU. On an idle GPU,
`--grad-accum 1` uses the same optimizer-step budget directly. Every 250-step
evaluation writes `training_state.pt`; pass `--resume` to continue from it.

The retained latent-conditioning model adds a zero-initialized 576-parameter
FiLM branch before each latent PDE nonlinear update:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --steps 6000 --batch-size 64 --grad-accum 4 `
  --lr 0.0001 --eval-every 250 --seed 7 `
  --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning `
  --nu001-weight 0.5 --nu01-weight 0.5 --selection mean `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_latent_film
```

For the single-viscosity attribution control, set `--nu001-weight 0`,
`--nu01-weight 1`, and `--selection nu01`.

The retained seed-7 FiLM model is refined without changing parameters:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_1k_latent_film\model.pt `
  --steps 2000 --batch-size 64 --grad-accum 4 --lr 0.00002 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --nu001-weight 0.5 --nu01-weight 0.5 `
  --selection mean --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_film_ft2k_lr2e5

code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_film_ft2k_lr2e5\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.000005 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --nu001-weight 0.5 --nu01-weight 0.5 `
  --selection mean --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_film_ft1k_lr5e6

code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_film_ft1k_lr5e6\model.pt `
  --steps 500 --batch-size 64 --grad-accum 4 --lr 0.000005 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --enforce-initial-condition `
  --nu001-weight 0.5 --nu01-weight 0.5 --selection mean `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_film_ic500
```

The retained viscosity-conditioned latent spectral gain starts from the
initial-condition model. Train the new 96-parameter gain together with the full
model for 1K steps, then refine twice:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_film_ic500\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.00001 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --viscosity-spectral-gain `
  --enforce-initial-condition `
  --nu001-weight 0.5 --nu01-weight 0.5 --selection mean `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_spectral_gain_full1k

code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_spectral_gain_full1k\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.000005 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --viscosity-spectral-gain `
  --enforce-initial-condition `
  --nu001-weight 0.5 --nu01-weight 0.5 --selection mean `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_spectral_gain_ft1k

code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\nu001_01_s7_spectral_gain_ft1k\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.000002 `
  --eval-every 250 --seed 7 --distill-weight 0.0 --train-scope all `
  --viscosity-film-conditioning --viscosity-spectral-gain `
  --enforce-initial-condition `
  --nu001-weight 0.5 --nu01-weight 0.5 --selection mean `
  --nu01-data-dir datasets\external\burgers_nu0.1_full `
  --nu01-train-samples 8000 `
  --output-dir experiments\burgers_multiviscosity\nu001_01_s7_spectral_gain_ft2k
```

The unified conditional FNO baseline uses the same two-viscosity data and
parameter budget, with a zero-initialized viscosity embedding after the lifting
layer:

```powershell
code\.venv\Scripts\python.exe code\conditional_fno_burgers.py `
  --steps 24000 --batch-size 64 --grad-accum 4 `
  --lr 0.001 --warmup 200 --eval-every 500 `
  --modes 10 --width 104 --layers 4 --seed 7 `
  --output-dir experiments\burgers_multiviscosity\conditional_fno_s7_24k
```

The same command with `--steps 6000 --eval-every 250` is the matched-short
control; it demonstrates that the conditional FNO is still undertrained at 6K.
Repeat the 24K command with `--seed 11` and `--seed 23` for the reported
three-seed summary.

Error and structural diagnostics:

```powershell
code\.venv\Scripts\python.exe code\analyze_multiviscosity_errors.py
code\.venv\Scripts\python.exe code\sweep_grid_length.py
code\.venv\Scripts\python.exe code\sweep_rollout_steps.py
```

The decoder sweep checks unchanged weights; the 128-grid and 17-step adapted
controls are trained through `finetune_multiviscosity_burgers.py` with
`--grid-length` and `--rollout-steps`, respectively.

Closed-loop visual physics training:

```powershell
code\.venv\Scripts\python.exe code\adaptive_physics_burgers.py `
  --steps 1000 --batch-size 8 --grad-accum 4 --lr 0.000002 `
  --physics-weight 0.0002 --physics-warmup 100 --ema-decay 0.95 `
  --data-focus 0.5 --data-error-gamma 0.3 --data-error-max 2.0 `
  --max-l2-increase 0.001 --eval-every 100 --eval-batch-size 8 `
  --residual-eval-samples 128 --dev-samples 1000 --test-samples 1000 `
  --output-dir experiments\burgers_multiviscosity\adaptive_physics_s7_1k

code\.venv\Scripts\python.exe code\adaptive_physics_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\adaptive_physics_s7_1k\model.pt `
  --steps 1000 --batch-size 4 --grad-accum 2 --lr 0.000001 `
  --physics-weight 0.0001 --min-physics-weight 0.0000001 `
  --max-physics-weight 0.0003 --physics-warmup 100 --ema-decay 0.95 `
  --data-focus 0.5 --data-error-gamma 0.3 --data-error-max 2.0 `
  --max-l2-increase 0.0005 --eval-every 100 --eval-batch-size 2 `
  --residual-eval-samples 32 --dev-samples 1000 --test-samples 1000 `
  --output-dir experiments\burgers_multiviscosity\adaptive_physics_s7_2k

code\.venv\Scripts\python.exe code\adaptive_physics_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\adaptive_physics_s7_2k\model.pt `
  --steps 1000 --batch-size 8 --grad-accum 4 --lr 0.0000005 `
  --physics-weight 0.00005 --min-physics-weight 0.00000005 `
  --max-physics-weight 0.00015 --max-l2-increase 0.0003 `
  --eval-every 100 --eval-batch-size 8 --residual-eval-samples 128 `
  --dev-samples 1000 --test-samples 1000 `
  --output-dir experiments\burgers_multiviscosity\adaptive_physics_s7_3k

code\.venv\Scripts\python.exe code\adaptive_physics_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\adaptive_physics_s7_3k\model.pt `
  --steps 1000 --batch-size 8 --grad-accum 4 --lr 0.00000025 `
  --physics-weight 0.000025 --min-physics-weight 0.00000001 `
  --max-physics-weight 0.00008 --max-l2-increase 0.0002 `
  --eval-every 100 --eval-batch-size 8 --residual-eval-samples 128 `
  --dev-samples 1000 --test-samples 1000 `
  --output-dir experiments\burgers_multiviscosity\adaptive_physics_s7_4k

code\.venv\Scripts\python.exe code\adaptive_physics_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\adaptive_physics_s7_4k\model.pt `
  --steps 500 --batch-size 8 --grad-accum 4 --lr 0.0000001 `
  --physics-weight 0.0000125 --min-physics-weight 0.000000005 `
  --max-physics-weight 0.00004 --max-l2-increase 0.0001 `
  --eval-every 50 --eval-batch-size 8 --residual-eval-samples 128 `
  --dev-samples 1000 --test-samples 1000 `
  --output-dir experiments\burgers_multiviscosity\adaptive_physics_s7_5k
```

Live browser-controlled physics training:

```powershell
code\.venv\Scripts\python.exe code\live_physics_web.py `
  --source-checkpoint experiments\burgers_multiviscosity\adaptive_physics_s7_5k\model.pt `
  --steps 500 --micro-batch-size 8 --lr 0.0000002 `
  --physics-weight 0.00001 --min-physics-weight 0.000000005 `
  --max-physics-weight 0.00004 --physics-weight-decay 0.7 `
  --physics-weight-growth 1.15 --data-focus 0.8 `
  --data-error-gamma 0.3 --data-error-max 2.0 `
  --weight-gamma 0.5 --ema-decay 0.95 `
  --max-l2-increase 0.0001 --score-weight 0.01 `
  --eval-every 50 --eval-batch-size 8 --residual-eval-samples 128 `
  --dev-samples 1000 --test-samples 1000 --seed 7 `
  --port 8768 `
  --output-dir experiments\burgers_multiviscosity\live_web_training_v3
```

Open `http://127.0.0.1:8768` while the process runs. The page controls the
training thread's physics weight, data focus, learning rate, pause state, and
automatic budget loop. It renders target, prediction, absolute error, data-error
weight, and PDE-residual weight as rotatable 3D surfaces. After completion, the
same run can be viewed read-only without retraining:

```powershell
code\.venv\Scripts\python.exe code\live_physics_web.py `
  --replay-metrics experiments\burgers_multiviscosity\live_web_training_v3\metrics.json `
  --output-dir experiments\burgers_multiviscosity\live_web_training_v3 `
  --steps 500 --port 8768
```

The command above reproduces `live_web_training_v3`; the earlier `v2` run used
the same controls before the explicit seed option and produced test mean L2
within `2.2e-7`. Both runs select on dev and evaluate test once.

Two continuation audits start from `live_web_training_v3/model.pt` and keep all
other flags from the live command:

```text
v4: --steps 1000 --lr 1e-7 --seed 11 --eval-every 100
    --port 8770 --output-dir experiments\burgers_multiviscosity\live_web_training_v4
v5: --steps 500  --lr 2e-7 --seed 23 --eval-every 50
    --port 8771 --output-dir experiments\burgers_multiviscosity\live_web_training_v5
```

Their lowest dev L2 values were `0.0206544` and `0.0206479`, neither below the
v3 best `0.0206464`. The controller therefore retained the v3 checkpoint in
both runs. This is the current convergence boundary of the dynamic weighting.

Energy-balanced objective fine-tuning starts from the v3 checkpoint:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\live_web_training_v3\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.000003 `
  --eval-every 200 --seed 7 --distill-weight 0 --loss energy_balanced `
  --viscosity-film-conditioning --viscosity-spectral-gain `
  --enforce-initial-condition `
  --output-dir experiments\burgers_multiviscosity\energy_balanced_ft_1k
```

The next three stages use the same flags with:

```text
FT-2K: source=energy_balanced_ft_1k, lr=2e-6, seed=11
FT-3K: source=energy_balanced_ft_2k, lr=1e-6, seed=23
FT-4K: source=energy_balanced_ft_3k, lr=5e-7, seed=31
FT-5K: source=energy_balanced_ft_4k, lr=5e-7, seed=43,
       nu001-weight=0.35, nu01-weight=0.65
```

Each stage selects on dev and evaluates test once. The best selected dev score is
`0.019769`; test is `0.020211` in the training script and `0.020211` in the
shared evaluator, with PDE RMS `0.75729`. A further 500-step run at `2.5e-7`
did not beat this dev score. The summary and figure can be rebuilt with:

```powershell
code\.venv\Scripts\python.exe analysis_plots_clean\make_energy_balanced_figure.py
```

PINN weight sweep uses the same 500-step command with these overrides:

| run | task weights (0.01/0.1) | PDE weight | seed | output |
|---|---:|---:|---:|---|
| task25 | 0.25 / 0.75 | 0 | 53 | `weight_task25_500` |
| task20 | 0.20 / 0.80 | 0 | 71 | `weight_task20_500` |
| task15 | 0.15 / 0.85 | 0 | 79 | `weight_task15_500` |
| task20 + PDE5 | 0.20 / 0.80 | 5e-6 | 83 | `weight_task20_pde5_500` |
| task20 + PDE20 | 0.20 / 0.80 | 2e-5 | 89 | `weight_task20_pde20_500` |
| task20 + PDE100 | 0.20 / 0.80 | 1e-4 | 97 | `weight_task20_pde100_500` |

The task sweep starts from `energy_balanced_taskweight_5k/model.pt`; the PDE
sweep starts from `weight_task20_500/model.pt`. Results are selected on dev;
test and PDE RMS are read after selection. The L2-priority result is
`0.020107 / 0.75809`; the balanced point is `0.020128 / 0.75745`. Rebuild the
weight figure with:

```powershell
code\.venv\Scripts\python.exe analysis_plots_clean\make_pinn_weight_sweep.py
```

Lightweight output PDE refiner, stage 1:

```powershell
code\.venv\Scripts\python.exe code\finetune_multiviscosity_burgers.py `
  --source-checkpoint experiments\burgers_multiviscosity\weight_task20_pde20_500\model.pt `
  --steps 1000 --batch-size 64 --grad-accum 4 --lr 0.001 `
  --eval-every 100 --seed 199 --distill-weight 0 `
  --nu001-weight 0.2 --nu01-weight 0.8 --physics-weight 0.0001 `
  --loss energy_balanced --train-scope refiner --output-physics-refiner `
  --output-refiner-hidden 32 --output-refiner-kernel 7 `
  --output-refiner-experts 2 `
  --viscosity-film-conditioning --viscosity-spectral-gain `
  --enforce-initial-condition `
  --output-dir experiments\burgers_multiviscosity\refiner_h32x2k7_s1
```

Stage 2 uses the stage-1 checkpoint as source, `--lr 0.0005`, the same flags,
and seed 211. The two other seed pairs are `223/227` and `229/233`. The frozen
base plus two `1,697`-parameter experts gives 502,813 parameters total. Each chain
selects on dev and evaluates test once.

Three-seed result: test L2 `0.017741 ± 0.000034`, PDE RMS
`0.71454 ± 0.00171`. Conditional FNO point estimate is
`0.018383 ± 0.000233`; the L2 difference is not statistically significant
(seed Welch `p=0.039`, paired `p=0.080`, borderline). Rebuild the figure with:

```powershell
code\.venv\Scripts\python.exe analysis_plots_clean\make_refiner_three_seed_figure.py
```

The same-test paired comparison between the three PG refiner seeds and the three
Conditional FNO seeds can be rebuilt with:

```powershell
code\.venv\Scripts\python.exe analysis_plots_clean\paired_refiner_vs_fno.py
```

It computes seed-averaged per-sample relative L2, paired t-test, Wilcoxon, and
a 20,000-sample bootstrap CI. Unified L2 is statistically indistinguishable
from FNO (`p=0.080`, CI is borderline), while `Nu=0.01` favors PG and `Nu=0.1`
favors FNO.

The adaptive trainer writes `training_dynamics.gif`, `training_dashboard.png`,
`metrics.json`, `training_dynamics_3d.html`, and the best checkpoint. The live
trainer writes `metrics.json` and a checkpoint containing both weights and EMA
maps. The dev L2 budget controls the global physics weight; the per-position
data and physics weights are generated from their EMA maps. Test is evaluated
once after restoring the best dev state.

## Selection Rules

- Checkpoints are selected on `dev`, never on `test`.
- Live Web runs select on dev and evaluate test once after restoring the best
  dev checkpoint; browser controls act on the optimizer, not on test data.
- Energy-balanced fine-tuning evaluates the source checkpoint first, then keeps
  the lowest dev mean L2; test is read only after the best state is restored.
- Lightweight refiner runs freeze the full base model, train only the zero-init
  output refiner, select on dev, and evaluate test once after restoring the
  best state.
- Burgers derivative refiner: at most 2% dev L2 increase; lowest dev residual.
- Advection output refiner: at most 30% dev L2 increase; lowest dev residual.
- External evaluations use frozen weights and perform no test-time tuning.
- The historical 3-seed Burgers and Advection results remain exploratory because
  the final hyperparameter boundary was informed by test behavior. The external
  viscosity and cross-beta checks are the primary unseen-data evidence.

## Statistical Protocol

- Common 1000-sample test split for paired comparisons.
- 20,000 paired bootstrap resamples.
- Paired t-test and Wilcoxon signed-rank test.
- Holm correction over four primary claims:
  Burgers L2, Burgers residual, Advection L2, Advection residual.

## Expected Artifacts

- `analysis_plots_clean/pino_comparison.json`
- `analysis_plots_clean/residual_credibility.json`
- `analysis_plots_clean/paired_statistics.json`
- `analysis_plots_clean/burgers_external_nu0.1.json`
- `analysis_plots_clean/burgers_multiviscosity.json`
- `analysis_plots_clean/multiviscosity_error_diagnostic.json`
- `analysis_plots_clean/burgers_grid_length_sweep.json`
- `analysis_plots_clean/burgers_rollout_steps_sweep.json`
- `analysis_plots_clean/adaptive_physics_training.json`
- `analysis_plots_clean/adaptive_physics_training.gif`
- `analysis_plots_clean/adaptive_physics_dashboard.png`
- `analysis_plots_clean/adaptive_physics_training_3d.html`
- `analysis_plots_clean/adaptive_physics_live_web.png`
- `analysis_plots_clean/energy_balanced_finetune.png`
- `analysis_plots_clean/energy_balanced_finetune.json`
- `analysis_plots_clean/pinn_weight_sweep.png`
- `analysis_plots_clean/pinn_weight_sweep.json`
- `analysis_plots_clean/make_pinn_weight_sweep.py`
- `analysis_plots_clean/refiner_three_seed.png`
- `analysis_plots_clean/refiner_three_seed.json`
- `analysis_plots_clean/make_refiner_three_seed_figure.py`
- `analysis_plots_clean/paired_refiner_vs_fno.json`
- `analysis_plots_clean/paired_refiner_vs_fno.py`
- `analysis_plots_clean/advection_refiner_generalization.json`
- `analysis_plots_clean/physics_2d_audit.json`
- `analysis_plots_clean/diffusion_sorption_audit.json`
- `docs/EXPERIMENT_AUDIT_20261127.md`

Checkpoints and datasets are intentionally excluded from Git. Preserve them
locally or publish them separately with SHA256 checksums.
