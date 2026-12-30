"""Run one configuration-driven CNNYOLO experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fabric_common import pipeline as P  # noqa: E402
from fabric_common.experiment_config import resolve  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="yolo11n_main", help="Name in configs/experiments.yaml")
    p.add_argument("--model", help="Override the model in the profile")
    p.add_argument("--seed", type=int)
    p.add_argument("--init", choices=["pretrained", "scratch"])
    p.add_argument("--data-version", choices=["v1", "second"])
    p.add_argument("--mode", choices=["smoke", "full", "resume"])
    p.add_argument("--n-gpu", type=int)
    p.add_argument("--dry-run", action="store_true", help="Print the resolved configuration only")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--resume-test", action="store_true")
    p.add_argument("--train-only", action="store_true", help="Skip post-training validation/export")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    exp = resolve(args.profile, model=args.model, seed=args.seed, init=args.init,
                  data_version=args.data_version, mode=args.mode, n_gpu=args.n_gpu)
    print(json.dumps(exp.as_dict(), indent=2))
    if args.dry_run:
        return 0

    ctx = P.setup(exp.model, exp.seed, exp.init, exp.data_version, exp.mode,
                  n_gpu=exp.n_gpu, batch_ladder=exp.batch_ladder, notes=exp.notes)
    P.part_b_environment(ctx)
    P.part_c_model(ctx)
    P.part_d_checks(ctx, run_smoke=not args.skip_smoke, run_resume_test=args.resume_test)
    P.part_d_train(ctx)
    if not args.train_only and P.ready(ctx):
        P.part_e_validation(ctx)
        P.part_f_test(ctx)
        P.part_g_performance(ctx)
        P.part_h_visuals(ctx)
        P.part_i_export(ctx)
    print(f"run_dir={ctx.rdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
