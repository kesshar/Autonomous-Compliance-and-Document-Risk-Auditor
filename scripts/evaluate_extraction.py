#!/usr/bin/env python3
"""CLI script to evaluate contract extraction pipelines across CUAD, ContractNLI, ICAT, and Indian datasets."""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.data.adapters import (
    ContractNLIAdapter,
    CUADAdapter,
    CustomIndianAdapter,
    ICATAdapter,
)
from src.data.splits import filter_documents_by_split, load_splits
from src.evaluation.evaluator import ExtractionEvaluator
from src.extraction.baseline import RuleBasedBaselineExtractor
from src.extraction.hybrid_extractor import HierarchicalHybridExtractor
from src.extraction.llm import LLMExtractor


def main():
    settings = get_settings()

    parser = argparse.ArgumentParser(
        description="Evaluate contract clause extraction across harmonized legal datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=["cuad", "contract_nli", "icat", "indian"],
        default="cuad",
        help="Dataset adapter to evaluate against (default: cuad).",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=settings.RAW_DATA_DIR / "cuad" / "CUAD_v1" / "CUAD_v1.json",
        help="Path to dataset file.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=settings.CUAD_CATEGORIES_CONFIG_PATH,
        help="Path to categories/rules YAML config.",
    )
    parser.add_argument(
        "--extractor",
        choices=["baseline", "hybrid", "llm"],
        default="baseline",
        help="Extractor implementation ('baseline', 'hybrid', or 'llm'). Default: baseline",
    )
    parser.add_argument(
        "--split",
        choices=["test", "val", "train", "all"],
        default="test",
        help="Document split to evaluate on. Default: test",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=settings.PROCESSED_DATA_DIR / "splits.json",
        help="Path to split manifest JSON file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save evaluation JSON and CSV reports.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Limit the number of evaluated documents (useful for quick diagnostics).",
    )
    parser.add_argument(
        "--iou-thresh",
        type=float,
        default=settings.EVAL_IOU_THRESHOLD,
        help="Jaccard IoU threshold for evidence span matching.",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable detailed logging output.",
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # 1. Initialize Extractor
    if args.extractor == "llm":
        extractor = LLMExtractor()
        is_ok, msg = extractor.check_configuration()
        if not is_ok:
            print("\n[ERROR] Model evaluation cannot run because LLM provider is not configured.", file=sys.stderr)
            print(f"Details: {msg}", file=sys.stderr)
            print("Configure environment variables in .env or run with '--extractor baseline' / '--extractor hybrid'.", file=sys.stderr)
            sys.exit(1)
    elif args.extractor == "hybrid":
        llm = LLMExtractor()
        is_ok, _ = llm.check_configuration()
        inner = llm if is_ok else RuleBasedBaselineExtractor()
        extractor = HierarchicalHybridExtractor(inner_extractor=inner)
    else:
        extractor = RuleBasedBaselineExtractor()

    # 2. Resolve Data Path
    data_path = args.data_path
    if not data_path.exists() and args.dataset == "cuad":
        alt_paths = [
            settings.RAW_DATA_DIR / "cuad" / "CUAD_v1.json",
            settings.RAW_DATA_DIR / "cuad" / "CUAD_v1" / "CUAD_v1.json",
            settings.RAW_DATA_DIR / "cuad" / "test.json",
            settings.RAW_DATA_DIR / "cuad" / "master_clauses.csv",
        ]
        for ap in alt_paths:
            if ap.exists():
                data_path = ap
                print(f"[INFO] Using detected dataset path: {data_path}")
                break

    if not data_path.exists():
        print(f"\n[ERROR] Dataset file not found at: {data_path}", file=sys.stderr)
        sys.exit(1)

    # 3. Load Target Categories / Rules
    import yaml
    with open(args.config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}

    if "categories" in config_data:
        target_categories: List[str] = [c["name"] for c in config_data["categories"]]
    else:
        target_categories = [r["name"] for r in config_data.get("rules", [])]

    # 4. Load Dataset via Canonical Adapter
    if args.dataset == "cuad":
        adapter = CUADAdapter(target_categories=target_categories, config_path=args.config_path)
    elif args.dataset == "contract_nli":
        adapter = ContractNLIAdapter()
    elif args.dataset == "icat":
        adapter = ICATAdapter()
    else:
        adapter = CustomIndianAdapter()

    use_split_filter = args.split != "all" and args.dataset == "cuad" and args.split_manifest.exists()
    load_limit = None if use_split_filter else args.max_docs
    documents = adapter.load(data_path, max_documents=load_limit)
    if not documents:
        print(f"[ERROR] No documents loaded from {data_path}.", file=sys.stderr)
        sys.exit(1)

    # For non-CUAD datasets without explicit --config-path override, infer categories from annotations
    if args.dataset in {"contract_nli", "icat"}:
        discovered = sorted({cat for doc in documents.values() for cat in doc.annotations.keys()})
        if discovered:
            target_categories = discovered

    # 5. Filter by Split if applicable, then apply --max-docs to the target split
    if use_split_filter:
        print(f"[INFO] Filtering documents using split '{args.split}' from {args.split_manifest}...")
        manifest = load_splits(args.split_manifest)
        documents = filter_documents_by_split(documents, manifest, args.split)
        if args.max_docs is not None and len(documents) > args.max_docs:
            documents = dict(list(documents.items())[: args.max_docs])
        print(f"[INFO] {len(documents)} documents retained in '{args.split}' split.")

    # 6. Run Evaluation
    output_dir = args.output_dir or (settings.REPORTS_DIR / args.dataset)
    evaluator = ExtractionEvaluator(
        extractor=extractor,
        category_config_path=args.config_path,
        iou_threshold=args.iou_thresh,
    )

    print(f"\nRunning {args.extractor} evaluation on {len(documents)} {args.dataset.upper()} contracts across {len(target_categories)} attributes...")
    report = evaluator.evaluate_documents(documents, target_categories)
    paths = evaluator.save_reports(report, output_dir=output_dir, prefix=f"{args.dataset}_{args.extractor}")

    # 7. Console Summary
    print("\n" + "=" * 92)
    print(f"               {args.dataset.upper()} ({args.extractor.upper()}) EXTRACTION BENCHMARK RESULTS")
    print("=" * 92)
    header = f"{'Category':<35} | {'Prec':<7} | {'Recall':<7} | {'F1':<7} | {'ExactM':<7} | {'IoU':<7} | {'Gold':<5} | {'Pred':<5}"
    print(header)
    print("-" * 92)

    for cat_name, cm in report.categories.items():
        print(
            f"{cat_name[:35]:<35} | "
            f"{cm.precision:<7.4f} | "
            f"{cm.recall:<7.4f} | "
            f"{cm.f1:<7.4f} | "
            f"{cm.exact_match_ratio:<7.4f} | "
            f"{cm.avg_jaccard_iou:<7.4f} | "
            f"{cm.total_gold_instances:<5} | "
            f"{cm.total_predictions:<5}"
        )

    print("-" * 92)
    agg = report.aggregate_metrics
    print(f"{'--- MACRO AVERAGE ---':<35} | {agg.macro_precision:<7.4f} | {agg.macro_recall:<7.4f} | {agg.macro_f1:<7.4f} | {'-':<7} | {'-':<7} | {'-':<5} | {'-':<5}")
    print(f"{'--- MICRO AVERAGE ---':<35} | {agg.micro_precision:<7.4f} | {agg.micro_recall:<7.4f} | {agg.micro_f1:<7.4f} | {'-':<7} | {'-':<7} | {'-':<5} | {'-':<5}")
    print("=" * 92)
    print(f"\nReports saved to:\n  JSON: {paths['json_report']}\n  CSV:  {paths['csv_summary']}\n  Errs: {paths['error_examples']}\n")


if __name__ == "__main__":
    main()
