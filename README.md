# Presence vs position: block featurizers and calendar manifolds in Gemma

Code for testing whether block-sparse featurizers (multi-dimensional SAE units) hold the
weekday and month manifolds of Gemma 2 2B and Gemma 3 4B. A unit can fire for every weekday
(*presence*) without its coordinates telling the model which weekday it is (*position*). 

## Layout

```
manifolds/   library code
run/         entry points, run from the project root as  python -m run.<name>
scripts/     shell pipelines (base.sh holds the shared prelude, env.sh the config/layer)
configs/     YAML configs (pilot = Gemma 2, g3_blocks = Gemma 3, smoke = tiny CPU test)
results/     Gemma 2 results and figures      results_g3/   Gemma 3 block-width results
logs/        logs of the runs behind the results
```

| module | contents |
|---|---|
| `config.py` | config loading, paths, seeding, JSON output |
| `model.py` | model loading, residual-stream recording (`ResidualRecorder`) and patching (`ResidualPatch`) |
| `text.py` | FineWeb-Edu streaming or local text, token packing |
| `concepts.py` | the templated concept benchmark (weekday, month, year, hue, number, plural) |
| `tasks.py` | next-value prompts ("If today is Monday, then tomorrow is") |
| `languages.py` | EN / FR / DE / ES / HI words, sentences and prompts |
| `block_sae.py` | `BlockSAE`: TopK SAE, plain, Grassmann, group-lasso, mixed-size and anchored blocks |
| `trainer.py` | matched-budget training loop shared by cached and streaming training |
| `act_buffer.py` | GPU buffer over cached activation shards |
| `block_ops.py` | finding a concept's block, block codes, code clouds, geodesics |
| `patch_ops.py` | activation patching, logit differences, DAS directions |
| `steer_ops.py` | steering paths and path metrics |
| `scoring.py` | all-layer activations and multi-token answer scoring |
| `geometry.py`, `torch_fit.py` | centroids, circle / line scores, probes, periodic spline, kNN shortest paths |
| `gemma_scope.py` | Gemma Scope and Gemma Scope 2 SAEs |
| `plotting.py` | shared figure style and helpers |

## Running

Requirements are in `requirements.txt` (CUDA build of torch). Optional: `datasets` to
stream FineWeb-Edu, `huggingface_hub` for the Gemma Scope SAEs. Set `model_path` in the config

| command | what it does |
|---|---|
| `python -m run.check_env` | read-only environment report |
| `bash scripts/smoke.sh` | tiny random Gemma on CPU, runs every step (about 2 min) |
| `bash scripts/00_check.sh` | model, hooks, answer tokens |
| `bash scripts/01_benchmark.sh` | benchmark and geometry at every layer, sets the layer |
| `bash scripts/02_cache.sh` | cache activations at that layer |
| `bash scripts/03_train.sh` | SAE and block featurizers, one GPU pass per seed |
| `bash scripts/04_evaluate.sh` | FVU, delta CE, capture metrics |
| `bash scripts/05_block_sizes.sh` | mixed block sizes and selection rules |
| `bash scripts/06_steer.sh` | steering inside blocks vs linear / spline / SAE swap |
| `bash scripts/07_patch.sh` | block / subspace / DAS patching with projections |

Run names, result files and figure names are the same as in the logs, so the code reads
the saved `results/` and checkpoints directly.
