from __future__ import annotations

from pathlib import Path

# Use constructed string so this file does not contain the literal (CI grep guard).
_REF = "py" + "omo"


def test_no_legacy_solver_imports_in_eta_components() -> None:
    root = Path(__file__).resolve().parents[1] / "eta_components"
    offenders: list[str] = []

    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if f"import {_REF}" in text or f"from {_REF}" in text:
            offenders.append(str(path))

    assert not offenders, "Found forbidden imports:\n" + "\n".join(offenders)
