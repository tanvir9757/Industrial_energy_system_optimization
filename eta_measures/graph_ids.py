"""Identifiers to reference attachment points in an energy-system graph.

This module defines a small, stable ID scheme so :mod:`eta_measures.effects`
can reference *where* an effect applies without depending on a concrete graph
implementation or a solver backend.

## Supported target_id formats

- ``sink:<sink_id>``
- ``unit:<unit_id>``
- ``net:<commodity>``
- ``arc:<commodity>:<u>-><v>``

Where ``<commodity>`` is one of :class:`CommodityId` and the remaining parts
are identifier-like strings (letters, digits, underscore, dash).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import re
from typing import Literal


class CommodityId(StrEnum):
    ELECTRICITY = "electricity"
    GAS = "gas"
    WARM_AIR = "warm_air"
    H2 = "h2"
    STEAM_3BAR = "steam_3bar"
    STEAM_7BAR = "steam_7bar"
    STEAM_13BAR = "steam_13bar"
    CHILLED_WATER = "chilled_water"
    WARM_WATER = "warm_water"
    HOT_WATER = "hot_water"
    COMPRESSED_AIR = "compressed_air"


TargetKind = Literal[
    "sink", "unit", "net", "arc"
]  # A Variable from the type TargetKind is only allowed to be one of the four values in the Literal: "sink", "unit", "net", "arc".

_IDENT_RE = re.compile(r"^[a-zA-Z0-9_-]+$")


@dataclass(frozen=True, slots=True, kw_only=True)
class TargetId:
    """Parsed representation of a `target_id`."""

    kind: TargetKind
    commodity: CommodityId | None = None
    sink_id: str | None = None
    unit_id: str | None = None
    u: str | None = None
    v: str | None = None

    def __str__(self) -> str:  # stable round-trip for logging / debugging
        if self.kind == "sink":
            return f"sink:{self.sink_id}"
        if self.kind == "unit":
            return f"unit:{self.unit_id}"
        if self.kind == "net":
            return f"net:{self.commodity}"
        if self.kind == "arc":
            return f"arc:{self.commodity}:{self.u}->{self.v}"
        # pragma: no cover - defensive; kind is a Literal
        raise ValueError(f"Unknown kind {self.kind!r}")


def _validate_ident(value: str, *, field: str) -> str:
    if not value or not _IDENT_RE.fullmatch(value):
        raise ValueError(f"Invalid {field}: {value!r}. Expected [a-zA-Z0-9_-]+.")
    return value


def parse_commodity(value: str) -> CommodityId:
    """Parse commodity string to :class:`CommodityId`."""

    try:
        return CommodityId(str(value))
    except Exception as err:
        allowed = ", ".join(c.value for c in CommodityId)
        raise ValueError(f"Unknown commodity {value!r}. Allowed: {allowed}.") from err


def parse_target_id(value: str) -> TargetId:
    """Parse and validate a `target_id` string."""

    if not isinstance(value, str) or not value:
        raise ValueError("target_id must be a non-empty string.")

    if value.startswith("sink:"):
        sink_id = _validate_ident(value[len("sink:") :], field="sink_id")
        return TargetId(kind="sink", sink_id=sink_id)

    if value.startswith("unit:"):
        unit_id = _validate_ident(value[len("unit:") :], field="unit_id")
        return TargetId(kind="unit", unit_id=unit_id)

    if value.startswith("net:"):
        commodity = parse_commodity(value[len("net:") :])
        return TargetId(kind="net", commodity=commodity)

    if value.startswith("arc:"):
        # arc:<commodity>:<u>-><v>
        rest = value[len("arc:") :]
        try:
            commodity_part, uv = rest.split(":", 1)
            u_part, v_part = uv.split("->", 1)
        except ValueError as err:
            raise ValueError("Invalid arc target_id. Expected 'arc:<commodity>:<u>-><v>'.") from err
        commodity = parse_commodity(commodity_part)
        u = _validate_ident(u_part, field="u")
        v = _validate_ident(v_part, field="v")
        return TargetId(kind="arc", commodity=commodity, u=u, v=v)

    raise ValueError("Invalid target_id prefix. Expected one of: 'sink:', 'unit:', 'net:', 'arc:'.")
