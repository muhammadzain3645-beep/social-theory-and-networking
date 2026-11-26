"""Inspect the transaction CSV and its companion MATLAB dataset."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from dataset import DEFAULT_DATA, load_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    data = load_data(parser.parse_args().data_dir)
    labels = data.labels
    period_counts = Counter(data.transactions[:, 3])
    message_ids = data.transactions[:, 2]
    invalid_message_ids = np.count_nonzero((message_ids < 1) | (message_ids > len(labels)))

    print(f"Transactions shape (rows, columns): {data.transactions.shape}")
    print(f"Messages.Vectors shape (messages, features): {data.vectors.shape}")
    print(f"Messages.Labels shape: {(labels.size, 1)}")
    print(f"Network.NumUsers shape: (1, 1), users: {data.num_users}")
    print(f"GroundTruth.SIR_Ranking shape: {(data.sir.size, 1)}")

    print("Transactions per PeriodID:")
    for period, count in sorted(period_counts.items()):
        print(f"  {period}: {count}")

    print("Messages per label:")
    label_values, label_counts = np.unique(labels, return_counts=True)
    for label, count in zip(label_values, label_counts):
        print(f"  {label}: {count}")

    print(f"All transaction MessageIDs in [1, {labels.size}]: {invalid_message_ids == 0}"
          f" ({invalid_message_ids} out of range)")

    top_ids = data.sir[:300]
    distinct_count = np.unique(top_ids).size
    in_range_count = np.count_nonzero((top_ids >= 1) & (top_ids <= data.num_users))
    print(f"First 300 SIR IDs distinct: {distinct_count == 300} ({distinct_count} distinct)")
    print(f"First 300 SIR IDs in [1, {data.num_users}]: {in_range_count == 300}"
          f" ({in_range_count} in range)")


if __name__ == "__main__":
    main()
