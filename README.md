# Qwen LLM single device training

`run_signal.py` provides training, a synchronized throughput benchmark, and a
PyTorch profiler run. All three modes call the same `train_step` implementation.
Run from the repository root after installing PyTorch, Transformers, and Datasets
and placing the model and JSONL dataset at the command line paths.

```powershell
python run_signal.py --mode train --run-name sft_001
python run_signal.py --mode train --run-name sft_001 --resume
python run_signal.py --mode benchmark --benchmark-steps 50
python run_signal.py --mode profile --profile-active 5
```

Run these commands from the repository root. `src/disttrain/profiler.py`
is a package module called by `run_signal.py`; running it directly does not
initialize the model or dataset. Its name avoids shadowing Python's `profile`
module when IDEs add the package directory to `PYTHONPATH`.

`--resume` starts at the epoch after `latest.pt`; it requires the same `--run-name`.
Training shuffles samples with an epoch seed, so epoch level resume uses the same
sample order. A new run must have a new name; without `--run-name`, a UTC timestamp
is generated. Benchmark and profile update a fresh in-memory model but never write
checkpoints.

Output layout under `--output-dir` (default `output/signal`):

```text
train/<run-name>/
  run.json                 arguments, model and environment
  logs/run.log
  metrics/train_steps.csv  one row per optimizer step
  checkpoints/latest.pt    model, optimizer, scheduler, epoch and RNG state
benchmark/<run-name>/
  run.json
  logs/run.log
  metrics/steps.csv         measured steps after warmup
  metrics/summary.json
profile/<run-name>/
  run.json
  logs/run.log
  traces/trace.json        Chrome trace
  traces/cpu_ops.txt
  traces/gpu_ops.txt       CUDA runs only
```

Benchmark `step_wall_ms` includes DataLoader wait, H2D transfer, training and the
final synchronization. GPU phase timings come from CUDA events. Throughput uses
this full wall time and distinguishes valid input tokens from supervised tokens.
Profiler instrumentation adds overhead, so profile results are not throughput
results. `latest.pt` is saved only after a complete epoch; mid-epoch exact resume
is not supported.
