# examples

Example inputs for the two kinds of prediction, and the scripts that use them. Run every command from the repository
root. Requires numpy, pandas, torch.

```
examples/
├── README.md
├── kernel_inputs/                         kernel prediction
│   ├── kernel_inputs.csv                  example input
│   └── prepare_data.py                    builds such an input CSV from your own ncu profiles
├── app_inputs/                            application prediction: one attention-cuda run on H200
│   ├── ncu/attention-cuda__894646bb.csv   its ncu profile (long form, `ncu --csv`)
│   └── nsys/attention-cuda__894646bb.csv  its nsys kernel times (one line per kernel launch: name and duration)
└── predict_app.py                         predicts one application run on one GPU
```

`kernel_inputs/kernel_inputs.csv` has 1,007 rows (147 kernels, Yoshida-san's HeCBench profiles), each a source -> target
pair between two different GPUs among A100, H100 and GB200. It includes `Issued Instructions [inst]`, so the
instruction-issue limit and the execution-cycle breakdown are computed.

## Kernel prediction: kernel_inputs/

One row per kernel and target GPU: the kernel's ncu metrics on the source GPU (`src_gpu`), plus the spec columns of the
source and the target GPU (`tgt_gpu`). The target GPU is never profiled; it is described by its specs only.

```
python MLP_NN/mlp-nn.py --csv examples/kernel_inputs/kernel_inputs.csv --row all --confidence --out kernel_pred.csv
python PINN/pinn.py   --csv examples/kernel_inputs/kernel_inputs.csv --row 3 --out kernel_pred_row3.csv
```

Output: per kernel, the predicted execution time, memory throughput, occupancy and stall breakdown on the target GPU;
`--confidence` adds confidence levels and expected errors. Details in `MLP_NN/README.md` and `PINN/README.md`.

### Your own kernels: kernel_inputs/prepare_data.py

`prepare_data.py` builds only this kernel input CSV (not application inputs). It takes ncu profiles taken on a source
GPU (files or folders; long-form `ncu --csv` exports, or wide CSVs with one row per kernel) and writes one row per
kernel and target GPU:

```
python examples/kernel_inputs/prepare_data.py --ncu examples/app_inputs/ncu/attention-cuda__894646bb.csv \
    --src H200 --tgt H100,GB200 --out inputs.csv
python MLP_NN/mlp-nn.py --csv inputs.csv --row all --out pred.csv
```

- Targets are columns of `data/v4/gpu_microarch_specs.csv`. For a GPU that is not in it, pass its specs with
  `--target-specs my_gpu.csv` (same layout; `data/dummy_gpu_specs_ship5.csv` is a worked example).
- `--runtime-inputs FILE` adds actual values, e.g. a target's DRAM latency. For a GPU outside the training set it also
  sets the operating clock (`sm_clock_operating`); for a GPU the models were trained on (e.g. GB200), pass the same file
  to `mlp-nn.py` / `pinn.py --runtime-inputs`, which apply it.
- `--smem-config BYTES` sets the target's shared-memory carveout (for a new SM design).

## Application prediction: app_inputs/ and predict_app.py

Reads one application run on a base GPU directly (the ncu profile and the nsys kernel times; no `prepare_data.py`
step), predicts every kernel on the target GPU and sums time x launches.

```
# a GPU from the spec sheet
python examples/predict_app.py --ncu examples/app_inputs/ncu/attention-cuda__894646bb.csv \
    --nsys examples/app_inputs/nsys/attention-cuda__894646bb.csv --base H200 \
    --specs data/v4/gpu_microarch_specs.csv --gpu H100 --model mlpnn --out app_pred.csv
# a hypothetical GPU (H200 x 8)
python examples/predict_app.py --ncu examples/app_inputs/ncu/attention-cuda__894646bb.csv \
    --nsys examples/app_inputs/nsys/attention-cuda__894646bb.csv --base H200 \
    --specs data/dummy_gpu_specs_ship5.csv --gpu G3_8X --model mlpnn --out app_pred.csv
# a trained GPU at another clock (GB200 at 2.062 GHz)
python examples/predict_app.py --ncu examples/app_inputs/ncu/attention-cuda__894646bb.csv \
    --nsys examples/app_inputs/nsys/attention-cuda__894646bb.csv --base H200 \
    --specs data/v4/gpu_microarch_specs.csv --gpu GB200 --target-clock 2.062 --model mlpnn --out app_pred.csv
# the same, with memory-bound kernels scaled to that clock
python examples/predict_app.py --ncu examples/app_inputs/ncu/attention-cuda__894646bb.csv \
    --nsys examples/app_inputs/nsys/attention-cuda__894646bb.csv --base H200 \
    --specs data/v4/gpu_microarch_specs.csv --gpu GB200 --target-clock 2.062 --clock-mem-rule --model mlpnn --out app_pred.csv
```

| Option | Meaning |
|---|---|
| `--ncu`, `--nsys` | the run's ncu profile and nsys kernel-time file on the base GPU |
| `--base` | the GPU the run was profiled on |
| `--specs`, `--gpu` | spec sheet and the target column in it |
| `--model` | `mlpnn` (MLP-NN v4.55, default) or `pinn` (PINN v3.26) |
| `--target-nsys` | optional: nsys file of the same run measured on the target, to report the actual error |
| `--target-clock` | SM clock the target GPU runs at [GHz]. Default: the clock a trained GPU's training data ran at (e.g. GB200 1.09), for a spec-sheet GPU the sheet's `sm_clock_boost` |
| `--runtime-inputs` | optional, repeatable: actual GPU values (`spec,unit,<GPU columns>`, columns of trained GPUs) applied on top of the model's `runtime_inputs_training.csv`, e.g. `sm_clock_operating` [GHz] of a GPU that runs at another clock than in training |
| `--clock-mem-rule` | optional (2026-12-25, off by default): for a trained GPU at another clock than its training data, kernels at >= 80% of the base GPU's achievable DRAM bandwidth are scaled by the clock law in `examples/clock_rule.py`; the other kernels keep the `--target-clock` prediction (see below) |
| `--out` | CSV the result row is appended to (one row per call) |

Output (one line on stdout, one row in `--out`): predicted base and target times, speedup, anchored target time
(measured base time / speedup), the seed spread, and a status: `known` (measured on the target, actual error given),
`interpolated` (inside the trained range, 80% range given) or `extrapolated` (outside it, seed spread only). The
script's header describes every column. The last four columns give the target clock used [GHz]
(`target_clock_GHz`), the clock the model's training data of that GPU ran at (`training_clock_GHz`, NaN for a
spec-sheet GPU), where the clock comes from (`target_clock_from`: `--target-clock`, `--runtime-inputs`, `training`
or `sheet boost`) and `clock_mem_rule` (`off`, or `on: target x<factor>`). A trained GPU run at another clock than in
training is `extrapolated`.

`--clock-mem-rule`: `--target-clock` rescales the compute peaks but not the DRAM bandwidth the SMs can draw, and the
models learned each trained GPU at the clock of its training data only. For GB200 that is 1.09 GHz, where its SMs
cannot reach the full bandwidth, so memory-bound kernels come out too slow at 2.062 GHz. With the option, kernels
that run at >= 80% of the base GPU's achievable bandwidth are predicted at the training clock and scaled by
`A(f_train) / A(f_run)`, `A(f) = (BW^-4 + (30 B x SMs x f)^-4)^(-1/4)` (GB200 1.09 -> 2.062 GHz: x0.667), never
faster than the datasheet bandwidth; the anchored time of such a kernel never goes below its roofline at the run
clock, and `speedup` follows the anchored time. A note on stderr gives the number of kernels scaled. Nothing changes
for a spec-sheet GPU or at the training clock.
