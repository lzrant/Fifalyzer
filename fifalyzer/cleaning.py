from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parsing import parse_float, parse_money
from .validation import RATING_COLUMNS, ValidationReport, validate_columns, validate_dataset


STRING_COLUMNS = ("player", "team", "position", "nationality")
NUMERIC_COLUMNS = ("age", "overall", "potential", *RATING_COLUMNS[2:], "value_eur", "wage_eur")


@dataclass(frozen=True)
class CleanDataset:
    columns: dict[str, np.ndarray]
    validation: ValidationReport

    @property
    def row_count(self) -> int:
        return self.validation.row_count


def clean_rows(rows: list[dict[str, str]]) -> CleanDataset:
    column_errors = validate_columns(rows)
    if column_errors:
        return CleanDataset(columns={}, validation=ValidationReport(row_count=len(rows), errors=column_errors))

    columns: dict[str, np.ndarray] = {}
    for column in STRING_COLUMNS:
        columns[column] = np.array([row.get(column, "").strip() for row in rows], dtype=str)

    for column in NUMERIC_COLUMNS:
        parser = parse_money if column in {"value_eur", "wage_eur"} else parse_float
        columns[column] = np.array([parser(row.get(column, "")) for row in rows], dtype=float)

    validation = validate_dataset(columns)
    valid_mask = _valid_row_mask(columns)
    if np.any(~valid_mask):
        columns = {name: values[valid_mask] for name, values in columns.items()}

    return CleanDataset(columns=columns, validation=validation)


def _valid_row_mask(columns: dict[str, np.ndarray]) -> np.ndarray:
    row_count = len(columns["player"])
    mask = np.ones(row_count, dtype=bool)
    for text_column in ("player", "team", "position"):
        mask &= np.char.str_len(columns[text_column].astype(str)) > 0
    mask &= ~np.isnan(columns["age"])
    mask &= (columns["age"] >= 15) & (columns["age"] <= 50)
    mask &= ~np.isnan(columns["overall"])
    mask &= ~np.isnan(columns["potential"])
    mask &= (columns["value_eur"] >= 0) & (columns["wage_eur"] >= 0)
    return mask
