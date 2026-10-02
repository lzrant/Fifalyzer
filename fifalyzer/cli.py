from __future__ import annotations

import argparse
import json

from .pipeline import analyze_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze FIFA Stats CSV files and produce report-ready JSON.")
    parser.add_argument("csv_path", help="Path to a FIFA/EA FC stats CSV file.")
    parser.add_argument("-o", "--output", help="Optional JSON report output path.")
    args = parser.parse_args()

    report = analyze_csv(args.csv_path, output_path=args.output)
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
