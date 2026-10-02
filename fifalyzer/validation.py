from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


REQUIRED_COLUMNS = {
    "player",
    "team",
    "position",
    "age",
    "overall",
    "potential",
    "value_eur",
    "wage_eur",
}

RATING_COLUMNS = (
    "overall",
    "potential",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
)


@dataclass(frozen=True)
class ValidationReport:
    row_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    invalid_row_count: int = 0

    @property
    def passed(self) -> bool:
        return not self.errors


def validate_columns(rows: list[dict[str, str]]) -> list[str]:
    available = set().union(*(row.keys() for row in rows)) if rows else set()
    missing = sorted(REQUIRED_COLUMNS - available)
    return [f"Missing required column: {column}" for column in missing]


def validate_dataset(columns: dict[str, np.ndarray]) -> ValidationReport:
    row_count = len(next(iter(columns.values()))) if columns else 0
    errors: list[str] = []
    warnings: list[str] = []
    invalid_mask = np.zeros(row_count, dtype=bool)

    if row_count == 0:
        errors.append("CSV contains no player rows.")
        return ValidationReport(row_count=row_count, errors=errors)

    for text_column in ("player", "team", "position"):
        missing = np.char.str_len(columns[text_column].astype(str)) == 0
        if np.any(missing):
            invalid_mask |= missing
            warnings.append(f"{int(np.sum(missing))} rows have blank {text_column} values.")

    age = columns["age"]
    bad_age = np.isnan(age) | (age < 15) | (age > 50)
    if np.any(bad_age):
        invalid_mask |= bad_age
        warnings.append(f"{int(np.sum(bad_age))} rows have ages outside the expected 15-50 range.")

    for rating_column in RATING_COLUMNS:
        if rating_column not in columns:
            continue
        ratings = columns[rating_column]
        present = ~np.isnan(ratings)
        bad_rating = (rating_column in {"overall", "potential"} and ~present) | (present & ((ratings < 0) | (ratings > 99)))
        if np.any(bad_rating):
            invalid_mask |= bad_rating
            warnings.append(f"{int(np.sum(bad_rating))} rows have invalid {rating_column} ratings.")

    for money_column in ("value_eur", "wage_eur"):
        money = columns[money_column]
        negative = money < 0
        if np.any(negative):
            invalid_mask |= negative
            warnings.append(f"{int(np.sum(negative))} rows have negative {money_column}.")

    duplicate_keys = np.char.add(np.char.add(columns["player"].astype(str), "::"), columns["team"].astype(str))
    duplicate_count = row_count - len(np.unique(duplicate_keys))
    if duplicate_count:
        warnings.append(f"{duplicate_count} duplicate player/team rows detected.")

    return ValidationReport(
        row_count=row_count,
        errors=errors,
        warnings=warnings,
        invalid_row_count=int(np.sum(invalid_mask)),
    )
