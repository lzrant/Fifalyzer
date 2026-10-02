from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable


HEADER_ALIASES = {
    "name": "player",
    "player": "player",
    "longname": "player",
    "club": "team",
    "team": "team",
    "nationality": "nationality",
    "nation": "nationality",
    "position": "position",
    "positions": "position",
    "bestposition": "position",
    "age": "age",
    "ova": "overall",
    "overall": "overall",
    "potential": "potential",
    "pot": "potential",
    "value": "value_eur",
    "valueeur": "value_eur",
    "wage": "wage_eur",
    "wageeur": "wage_eur",
    "pac": "pace",
    "pace": "pace",
    "sho": "shooting",
    "shooting": "shooting",
    "pas": "passing",
    "passing": "passing",
    "dri": "dribbling",
    "dribbling": "dribbling",
    "def": "defending",
    "defending": "defending",
    "phy": "physic",
    "physic": "physic",
    "physical": "physic",
}


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return [normalize_row(row) for row in reader]


def normalize_row(row: dict[str, str] | None) -> dict[str, str]:
    if not row:
        return {}
    normalized: dict[str, str] = {}
    for key, value in row.items():
        canonical = HEADER_ALIASES.get(_header_key(key), key.strip())
        normalized[canonical] = "" if value is None else str(value).strip()
    return normalized


def parse_money(value: object) -> float:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE", "-"}:
        return 0.0
    multiplier = 1.0
    if text.endswith(("M", "m")):
        multiplier = 1_000_000.0
        text = text[:-1]
    elif text.endswith(("K", "k")):
        multiplier = 1_000.0
        text = text[:-1]
    text = text.replace("€", "").replace("$", "").replace("£", "")
    return float(text) * multiplier


def parse_float(value: object, *, default: float = float("nan")) -> float:
    text = str(value or "").strip().replace(",", "")
    if not text or text.upper() in {"N/A", "NA", "NONE", "-"}:
        return default
    return float(text.rstrip("%"))


def _header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def iter_sample_rows() -> Iterable[dict[str, str]]:
    yield {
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
    }
