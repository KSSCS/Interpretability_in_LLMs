import argparse
import time

from manifolds.act_buffer import ActivationBuffer
from manifolds.block_sae import SELECT_RULES
from manifolds.config import (
    activation_dir,
    load_config,
    read_json,
    resolve_path,
    set_seed,
    study_layer,
)
from manifolds.trainer import (
    MODES,
    TrainingRun,
    amp_context,
    apply_size_overrides,
    parse_spec,
    profile_steps,
    report_progress,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--spec", action="append", default=[])
    parser.add_argument("--mode", default=None, choices=MODES)
    parser.add_argument("--b", type=int, default=2)
    parser.add_argument("--sizes", default="1,2,3")
    parser.add_argument("--select", default=None, choices=SELECT_RULES)
    parser.add_argument("--antilock_every", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data_seed", type=int, default=None)
    parser.add_argument("--name", default=None)
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--tokens", type=float, default=None)
    parser.add_argument("--total_dims", type=int, default=None)
    parser.add_argument("--active_dims", type=int, default=None)
    parser.add_argument("--profile", action="store_true")
    return parser, parser.parse_args()


def main():
    parser, args = parse_args()
    cfg = load_config(args.config)
    train_cfg, device = cfg["train"], cfg["device"]
    apply_size_overrides(train_cfg, args.total_dims, args.active_dims)
    layer = study_layer(args, cfg)
    act_dir = activation_dir(cfg, layer)
    meta = read_json(act_dir / "meta.json")
    d, scale = meta["d"], meta["scale"]

    defaults = dict(
        mode=args.mode,
        b=args.b,
        sizes=args.sizes,
        select=args.select,
        antilock=args.antilock_every,
        seed=args.seed,
        name=args.name,
    )
    spec_texts = args.spec or ([""] if args.mode else [])
    if not spec_texts:
        parser.error("give --mode or at least one --spec")
    specs = [parse_spec(text, defaults) for text in spec_texts]
    data_seed = args.data_seed if args.data_seed is not None else specs[0]["seed"]
    set_seed(data_seed)

    batch_size = train_cfg["batch_size"]
    total = int(args.tokens or train_cfg["tokens"]) // batch_size
    buffer = ActivationBuffer(
        act_dir / "train",
        batch_size,
        device,
        scale,
        buffer_tokens=int(train_cfg.get("gpu_buffer_tokens", 8e6)),
        refresh_every=train_cfg.get("buffer_refresh_every", 200),
        seed=data_seed,
    )
    loader = iter(buffer)
    print(
        f"training {len(specs)} featurizer(s) on identical batches: steps={total} "
        f"batch={batch_size} amp={train_cfg.get('amp', 'none')} device={device}"
    )
    run_root = resolve_path(cfg, "runs")
    runs = [TrainingRun(s, cfg, layer, d, scale, device, total, run_root, meta) for s in specs]
    x0 = next(loader)
    for run in runs:
        run.init_from_batch(x0)

    amp_ctx = amp_context(train_cfg, device)
    t0 = time.time()
    if args.profile:
        profile_steps(runs, loader, amp_ctx, t0, device)
        return
    for step in range(total):
        x = next(loader)
        messages = [run.step(x, step, amp_ctx, t0) for run in runs]
        if messages[0] is not None:
            report_progress(step, total, batch_size, t0, device, messages)
    for run in runs:
        run.save()


if __name__ == "__main__":
    main()
