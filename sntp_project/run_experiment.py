"""Run the CPU reference experiment on the released MATLAB data and exported CSV."""
import argparse
import csv
import platform
import shutil
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

from classifiers import cross_validate
from dataset import DEFAULT_DATA, load_data
from ranking import evaluate, rank_period
from report import classifier_report, ranking_plot, write_rows


def graph_report(out, data, seed):
    metrics, diagnostics = [], []
    rng = np.random.default_rng(seed)
    with (out / "rankings.csv").open("w", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["period_limit", "rank", "UserID", "betweenness"])
        for limit in (1, 2, 3):
            ranking, scores, stats = rank_period(data.transactions, data.labels, data.num_users, limit, rng)
            writer.writerows((limit, i, u, scores[u - 1]) for i, u in enumerate(ranking, 1))
            diagnostics.append(dict(period_limit=limit, **stats))
            metrics.extend(dict(period_limit=limit, **r) for r in evaluate(ranking, data.sir))
            print(f"PeriodID <= {limit}: {stats['rumor_transactions']} rumor transactions, "
                  f"{stats['root_tree_users']} users in root tree", flush=True)
    write_rows(out / "graph_diagnostics.csv", diagnostics)
    write_rows(out / "ranking_metrics.csv", metrics)
    ranking_plot(out, metrics)


def publish_results(stage, output_dir, mode):
    """Retain a complete run when Windows has an existing output file open."""
    archive_root = output_dir.parent / "runs"
    archive_root.mkdir(exist_ok=True)
    archive_dir = archive_root / f"{mode}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    shutil.copytree(stage, archive_dir)

    output_dir.mkdir(exist_ok=True)
    try:
        for path in stage.iterdir():
            path.replace(output_dir / path.name)
    except PermissionError:
        print("An existing output file is locked. Complete results were saved to "
              f"{archive_dir}", flush=True)
        return archive_dir
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Directory containing Covid_Twitter_Data.mat and transactions.csv")
    parser.add_argument("--smoke", action="store_true",
                        help="400 stratified messages, five folds, one CNN epoch; full graph")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per model")
    parser.add_argument("--output-dir", type=Path,
                        help="Optional directory for the current run's output files")
    args = parser.parse_args()
    if args.threads < 1 or not 0 <= args.seed < 2**32 - 5:
        parser.error("Use positive threads and a seed from 0 through 4294967290")
    mode = "smoke" if args.smoke else "full"
    data = load_data(args.data_dir)
    print(f"Validated {len(data.labels)} messages, {len(data.transactions)} transactions "
          f"and {data.num_users} user IDs. Starting {mode} run.", flush=True)
    out = args.output_dir or Path(__file__).resolve().parent / "outputs" / mode
    out = out.resolve()
    out.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp, threadpool_limits(limits=args.threads):
        stage = Path(temp)
        results = cross_validate(data, args.smoke, args.seed, args.threads)
        classifier_report(stage, *results)
        graph_report(stage, data, args.seed)
        write_rows(stage / "run.csv", [dict(
            mode=mode, seed=args.seed, folds=5, cnn_epochs=1 if args.smoke else 4,
            threads=args.threads, device="cpu", cv_messages=len(results[0]),
            transactions=len(data.transactions), users=data.num_users, python=platform.python_version(),
            numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
            sklearn=sklearn.__version__, matplotlib=matplotlib.__version__,
        )])
        saved_to = publish_results(stage, out, mode)
    print(f"Completed. Outputs: {saved_to}", flush=True)


if __name__ == "__main__":
    main()
