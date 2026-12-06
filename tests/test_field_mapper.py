from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mednexo_ml.rag.embed import l2_normalize
from mednexo_ml.rag.field_mapper import (
    build_anchor_index,
    evaluate_field_mapper,
    extract_vitals_regex,
    load_test_cases,
    map_clinical_text,
    segment_clinical_text,
)


class _ToySemanticEmbedder:
    """Embedder determinista en CPU que proyecta palabras clave clínicas a ejes ortogonales."""

    model_id = "toy-semantic-32d"
    dimensions = 32

    _AXES: dict[str, tuple[int, tuple[str, ...]]] = {
        "MOTIVO_CONSULTA": (
            0,
            ("acude", "consulta", "viene", "dolor", "fiebre", "traido", "cefalea"),
        ),
        "ANTECEDENTES": (
            1,
            (
                "hipertenso",
                "alergico",
                "cirugia",
                "diabetico",
                "metformina",
                "niega",
                "madre",
                "operado",
            ),
        ),
        "EXAMEN_FISICO": (
            2,
            (
                "examen",
                "ta:",
                "pa ",
                "fc:",
                "fc ",
                "abdomen",
                "ruidos",
                "glasgow",
                "crepitantes",
                "consciente",
            ),
        ),
        "IMPRESION_DIAGNOSTICA": (
            3,
            ("plantea", "compatible", "impresion", "sospecha", "diagnostico", "sindrome"),
        ),
        "PLAN_TRATAMIENTO": (
            4,
            (
                "indica",
                "solicitar",
                "administra",
                "hidratacion",
                "paracetamol",
                "amoxicilina",
                "ayuno",
                "control",
            ),
        ),
    }

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        rows = []
        for raw in texts:
            t = raw.lower()
            vec = np.zeros(self.dimensions, dtype=np.float32)
            matched = False
            for axis, kws in self._AXES.values():
                hits = sum(1 for kw in kws if kw in t)
                if hits:
                    vec[axis] = float(hits)
                    matched = True
            if not matched:
                seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:4], "little")
                rng = np.random.default_rng(seed)
                vec[8:] = rng.standard_normal(self.dimensions - 8).astype(np.float32)
            rows.append(vec)
        return l2_normalize(np.vstack(rows))


def test_segment_clinical_text_preserves_decimals_and_splits_connectors() -> None:
    raw = "Acude por fiebre de 38.6 grados. Al examen físico TA: 120/80 mmHg, Temp: 37.5 °C."
    segs = segment_clinical_text(raw)
    assert len(segs) == 2
    assert "38.6" in segs[0]
    assert "37.5" in segs[1]


def test_extract_vitals_regex_multiple_formats() -> None:
    text = (
        "PA 140/90 mmHg, FC: 88 lpm, FR 20 rpm, Temp: 37.8 °C, "
        "SpO2: 96%, peso 78.5 kg, talla 172 cm, glicemia 185 mg/dL."
    )
    vitals = extract_vitals_regex(text)
    assert vitals["ta_sistolica"] == 140
    assert vitals["ta_diastolica"] == 90
    assert vitals["fc_lpm"] == 88
    assert vitals["fr_rpm"] == 20
    assert vitals["temp_c"] == 37.8
    assert vitals["spo2_pct"] == 96
    assert vitals["peso_kg"] == 78.5
    assert vitals["talla_cm"] == 172
    assert vitals["glicemia_mg_dl"] == 185


def test_anchor_index_mapping_and_fallback_por_ubicar(repo_root: Path, tmp_path: Path) -> None:
    emb = _ToySemanticEmbedder()
    anchors_out = tmp_path / "anchors.json"
    index = build_anchor_index(
        repo_root / "configs" / "field_anchors_v1.yaml",
        emb,
        out_path=anchors_out,
    )
    assert index["total_anchors"] == 40
    assert anchors_out.is_file()
    assert index["size_kb"] < 100

    res = map_clinical_text(
        "El paciente es diabético y toma metformina. "
        "El estacionamiento cierra a las ocho. "
        "Al examen físico TA: 120/80, FC: 82 lpm, Temp: 37.5 °C.",
        index,
        emb,
        threshold=0.70,
        min_margin=0.05,
    )
    assert "ANTECEDENTES" in res["fields"]
    assert "POR_UBICAR" in res["fields"]
    assert "EXAMEN_FISICO" in res["fields"]
    assert res["vitals"]["ta_sistolica"] == 120
    assert res["vitals"]["fc_lpm"] == 82
    assert res["vitals"]["temp_c"] == 37.5


def test_evaluate_field_mapper_end_to_end(repo_root: Path) -> None:
    emb = _ToySemanticEmbedder()
    index = build_anchor_index(repo_root / "configs" / "field_anchors_v1.yaml", emb)
    cases = load_test_cases(repo_root / "configs" / "field_mapping_test_cases.jsonl")
    report = evaluate_field_mapper(cases, index, emb)
    assert report["best_config"]["accuracy"] >= 0.70
    assert report["vitals_regex_accuracy"] >= 0.80
    assert len(report["demos"]) == 5
