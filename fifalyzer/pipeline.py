from __future__ import annotations

from pathlib import Path

from .cleaning import clean_rows
from .parsing import read_csv
from .reports import AnalysisReport, build_report


def analyze_csv(path: str | Path, *, output_path: str | Path | None = None) -> AnalysisReport:
    dataset = clean_rows(read_csv(path))
    report = build_report(dataset)
    if output_path is not None:
        report.write_json(output_path)
    return report
