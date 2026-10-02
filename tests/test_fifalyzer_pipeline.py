from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from fifalyzer import analyze_csv
from fifalyzer.cleaning import clean_rows
from fifalyzer.parsing import normalize_row, parse_money


SAMPLE_ROWS = [
    {
        "Name": "Bukayo Saka",
        "Club": "Arsenal",
        "Position": "RW",
        "Age": "24",
        "OVA": "86",
        "POT": "90",
        "Value": "€110M",
        "Wage": "€160K",
        "PAC": "85",
        "SHO": "82",
        "PAS": "81",
        "DRI": "88",
        "DEF": "60",
        "PHY": "70",
    },
    {
        "Name": "Erling Haaland",
        "Club": "Manchester City",
        "Position": "ST",
        "Age": "26",
        "OVA": "91",
        "POT": "94",
        "Value": "€180M",
        "Wage": "€300K",
        "PAC": "89",
        "SHO": "93",
        "PAS": "66",
        "DRI": "81",
        "DEF": "45",
        "PHY": "88",
    },
    {
        "Name": "High Upside Midfielder",
        "Club": "Arsenal",
        "Position": "CM",
        "Age": "20",
        "OVA": "72",
        "POT": "86",
        "Value": "€3.5M",
        "Wage": "€25K",
        "PAC": "74",
        "SHO": "68",
        "PAS": "78",
        "DRI": "77",
        "DEF": "70",
        "PHY": "72",
    },
]


def test_normalizes_common_fifa_headers_and_money_values() -> None:
    row = normalize_row(SAMPLE_ROWS[0])

    assert row["player"] == "Bukayo Saka"
    assert row["team"] == "Arsenal"
    assert row["overall"] == "86"
    assert parse_money("€3.5M") == 3_500_000
    assert parse_money("€250K") == 250_000


def test_pipeline_generates_actionable_report(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path, SAMPLE_ROWS)
    output_path = tmp_path / "report.json"

    report = analyze_csv(csv_path, output_path=output_path)
    payload = report.to_dict()

    assert payload["validation"]["passed"] is True
    assert payload["kpis"]["players_analyzed"] == 3
    assert payload["team_summary"][0]["team"] == "Manchester City"
    assert payload["top_players"][0]["player"] == "Erling Haaland"
    assert payload["value_opportunities"][0]["player"] == "High Upside Midfielder"
    assert "team_strength_bar" in payload["visualizations"]
    assert json.loads(output_path.read_text())["kpis"]["teams_analyzed"] == 2


def test_validation_flags_bad_rows_without_blocking_valid_records() -> None:
    rows = [normalize_row(row) for row in SAMPLE_ROWS]
    rows.append(
        {
            "player": "",
            "team": "Bad Data FC",
            "position": "CB",
            "age": "99",
            "overall": "120",
            "potential": "125",
            "value_eur": "-1",
            "wage_eur": "1000",
        }
    )

    dataset = clean_rows(rows)

    assert dataset.validation.passed is True
    assert dataset.validation.invalid_row_count == 1
    assert dataset.row_count == 4
    assert len(dataset.columns["player"]) == 3
    assert any("blank player" in warning for warning in dataset.validation.warnings)


def test_cli_prints_json_report(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path, SAMPLE_ROWS)

    result = subprocess.run(
        [sys.executable, "-m", "fifalyzer.cli", str(csv_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = json.loads(result.stdout)
    assert payload["kpis"]["players_analyzed"] == 3


def test_vectorized_pipeline_handles_10k_rows(tmp_path: Path) -> None:
    rows = []
    for index in range(10_000):
        base = SAMPLE_ROWS[index % len(SAMPLE_ROWS)].copy()
        base["Name"] = f"{base['Name']} {index}"
        base["OVA"] = str(65 + (index % 30))
        base["POT"] = str(70 + (index % 25))
        rows.append(base)
    csv_path = _write_csv(tmp_path, rows)

    report = analyze_csv(csv_path)

    assert report.validation.passed is True
    assert report.kpis["players_analyzed"] == 10_000
    assert len(report.visualizations["potential_vs_value_scatter"]["points"]) == 200


def _write_csv(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    csv_path = tmp_path / "players.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path
