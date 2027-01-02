import argparse
import json
from pathlib import Path

from .cf_experiment import DEFAULT_CF_CONFIG, run_counterfactuals
from .concepts import run_concept_audit
from .experiment import DEFAULT_CONFIG, run
from .image_experiment import run_image
from .paired_audit import run_paired_audit
from .repeated import run_repeated
from .sanity import run_sanity_checks
from .viewer import render_viewer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic explanation benchmark")
    parser.add_argument("command", choices=["run", "view"])
    parser.add_argument("experiment", nargs="?", choices=["synthetic", "image", "repeat", "counterfactuals", "paired", "sanity", "concepts"])
    parser.add_argument("--profile", choices=["pilot"], default="pilot")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/xai-pilot"))
    parser.add_argument("--runs", nargs="+", type=Path, help="Completed run directories for view")
    parser.add_argument("--dataset", type=Path, help="Verified local 28x28 binary NPZ")
    parser.add_argument("--sha256", help="Expected SHA256 of the local dataset")
    parser.add_argument("--confirm-data-terms", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-seed", type=int)
    parser.add_argument("--target", choices=["image", "synthetic", "counterfactuals"], default="image")
    args = parser.parse_args(argv)
    if args.command == "view":
        if args.experiment is not None or not args.runs:
            parser.error("view requires --runs <dir...> and does not take an experiment name")
        render_viewer(args.runs, args.output)
        print(f"Research viewer HTML: {args.output}")
        return
    if args.runs:
        parser.error("--runs is only for view")
    if args.experiment is None:
        parser.error("run requires an experiment (synthetic, image, repeat, counterfactuals, paired, sanity, concepts)")
    if args.experiment == "concepts":
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.seeds is not None:
            parser.error("concepts only accepts --output and --data-seed")
        run_concept_audit(args.output, data_seed=args.data_seed)
        print(f"Concept CAV audit artifacts: {args.output}")
        return
    if args.experiment == "sanity":
        if args.config or args.seeds is not None:
            parser.error("sanity does not accept --config or --seeds")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        run_sanity_checks(
            args.output, args.dataset, args.sha256, args.confirm_data_terms, data_seed=args.data_seed
        )
        print(f"Sanity check artifacts: {args.output}")
        return
    if args.experiment == "paired":
        if args.config or args.seeds is not None:
            parser.error("paired does not accept --config or --seeds")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        run_paired_audit(
            args.output, args.dataset, args.sha256, args.confirm_data_terms, data_seed=args.data_seed
        )
        print(f"Paired audit artifacts: {args.output}")
        return
    if args.experiment == "counterfactuals":
        if args.dataset or args.sha256 or args.confirm_data_terms or args.seeds is not None or args.data_seed is not None:
            parser.error("counterfactuals only accepts --config and --output")
        config = json.loads(args.config.read_text()) if args.config else DEFAULT_CF_CONFIG
        run_counterfactuals(args.output, config)
        print(f"Counterfactual pilot artifacts: {args.output}")
        return
    if args.experiment == "repeat":
        if args.target == "image":
            if args.config:
                parser.error("image repeat does not accept tabular config")
            if args.dataset and (not args.sha256 or not args.confirm_data_terms):
                parser.error("local data requires --sha256 and --confirm-data-terms")
            if not args.dataset and (args.sha256 or args.confirm_data_terms):
                parser.error("--sha256 and --confirm-data-terms require --dataset")
            extra = ({"path": args.dataset, "sha256": args.sha256,
                      "terms_confirmed": args.confirm_data_terms} if args.dataset else None)
            run_repeated(
                args.output, run_image, seeds=args.seeds or (41, 42, 43),
                data_seed=41 if args.data_seed is None else args.data_seed,
                group_keys=('environment', 'baseline', 'method'),
                metric_keys=('mean_deletion_logit_drop', 'mean_insertion_logit_gain', 'mean_synthetic_signal_concentration', 'mean_synthetic_shortcut_concentration'),
                comparator=(2, 'random_control'),
                synthetic=not bool(args.dataset), runner_kwargs=extra,
            )
        elif args.target == "synthetic":
            if args.dataset or args.sha256 or args.confirm_data_terms:
                parser.error("synthetic repeat does not accept image dataset flags")
            cfg = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
            run_repeated(
                args.output, run, seeds=args.seeds or (41, 42, 43),
                data_seed=42 if args.data_seed is None else args.data_seed,
                group_keys=('environment', 'model', 'method'),
                metric_keys=('auroc', 'brier', 'mean_top_feature_abs_probability_drop',
                             'mean_proxy_abs_score', 'top1_agreement_with_fixed_shapley',
                             'mean_rank_corr_with_fixed_shapley'),
                comparator=(2, 'random_ranking_control'),
                synthetic=True, runner_kwargs={"config": cfg},
            )
        else:
            if args.dataset or args.sha256 or args.confirm_data_terms:
                parser.error("counterfactuals repeat does not accept image dataset flags")
            cfg = json.loads(args.config.read_text()) if args.config else DEFAULT_CF_CONFIG
            run_repeated(
                args.output, run_counterfactuals, seeds=args.seeds or (41, 42, 43),
                data_seed=42 if args.data_seed is None else args.data_seed,
                group_keys=('environment', 'model', 'method'),
                metric_keys=('outcome_validity_rate', 'feasibility_rate', 'valid_and_feasible_rate',
                             'mean_normalized_l2_valid', 'mean_normalized_l2_valid_and_feasible'),
                comparator=(2, 'unconstrained'),
                synthetic=True, runner_kwargs={"config": cfg},
            )
        print(f"Repeatability artifacts: {args.output}")
        return
    if args.seeds is not None or args.data_seed is not None:
        parser.error("seed overrides are only for repeat")

    if args.experiment == "image":
        if args.config:
            parser.error("image pilot does not accept tabular config")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        run_image(args.output, args.dataset, args.sha256, args.confirm_data_terms)
        print(f"Image pilot artifacts: {args.output}")
        return
    if args.dataset or args.sha256 or args.confirm_data_terms:
        parser.error("dataset arguments are only for image")
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"XAI synthetic artifacts: {args.output}")
