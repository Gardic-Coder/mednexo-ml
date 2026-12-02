from __future__ import annotations

import json
from pathlib import Path

NOTEBOOKS = sorted(Path(__file__).resolve().parents[1].glob("notebooks/*.ipynb"))


def test_notebooks_exist() -> None:
    assert NOTEBOOKS, "no hay notebooks"


def test_notebooks_are_thin_and_clean() -> None:
    for path in NOTEBOOKS:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["nbformat"] >= 4, path
        assert data["cells"], path
        assert data["cells"][0]["cell_type"] == "markdown", f"{path.name}: falta cabecera"
        header = "".join(data["cells"][0]["source"])
        assert "Objetivo" in header, f"{path.name}: la cabecera no explica el objetivo"

        for cell in data["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell.get("outputs", []) == [], f"{path.name}: celda con outputs"
            assert cell.get("execution_count") is None, f"{path.name}: celda ejecutada"

        code = "\n".join(
            "".join(cell["source"]) for cell in data["cells"] if cell["cell_type"] == "code"
        )
        # La lógica vive en src/, no en el notebook.
        assert "def train" not in code, f"{path.name}: define entrenamiento inline"
        assert "import torch" not in code, f"{path.name}: importa torch inline"
