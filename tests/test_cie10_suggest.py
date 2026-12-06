from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mednexo_ml.rag.cie10_suggest import (
    Cie10Suggester,
    evaluate_cie10_suggestions,
    extract_candidate_spans,
)
from mednexo_ml.rag.embed import l2_normalize
from mednexo_ml.rag.pack import build_sqlite_rag


class _MiniCieEmbedder:
    model_id = "mini-cie-16d"
    dimensions = 16

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        rows = []
        for raw in texts:
            t = raw.lower()
            v = np.zeros(self.dimensions, dtype=np.float32)
            if any(k in t for k in ("presion", "presión", "hipertension", "hipertensión")):
                v[0] = 1.0
            elif "orina" in t or "urinaria" in t:
                v[1] = 1.0
            elif "covid" in t or "u07.1" in t:
                v[2] = 1.0
            else:
                seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:4], "little")
                v[4:] = np.random.default_rng(seed).standard_normal(self.dimensions - 4)
            rows.append(v)
        return l2_normalize(np.vstack(rows))


def test_extract_candidate_spans_skips_vitals_and_meds() -> None:
    note = (
        "Paciente acude por infección de orina. "
        "Al examen físico TA: 140/90 mmHg, FC: 88 lpm. "
        "Se indica amoxicilina 500 mg cada 8 horas."
    )
    spans = extract_candidate_spans(note)
    texts = [s["original_span"].lower() for s in spans]
    assert any("infección de orina" in t for t in texts)
    assert all("140/90" not in t and "amoxicilina" not in t for t in texts)


def test_cie10_suggester_and_evaluation(tmp_path: Path) -> None:
    emb = _MiniCieEmbedder()
    cie_rows = [
        {
            "code": "I10",
            "code_0": "I00-I99",
            "code_1": "I10-I15",
            "code_2": "I10",
            "description": "Hipertensión esencial (primaria)",
            "level": "2",
            "source": "oms",
        },
        {
            "code": "N39.0",
            "code_0": "N00-N99",
            "code_1": "N30-N39",
            "code_2": "N39",
            "description": "Infección de vías urinarias, sitio no especificado",
            "level": "3",
            "source": "oms",
        },
        {
            "code": "U07.1",
            "code_0": "U00-U99",
            "code_1": "U00-U49",
            "code_2": "U07",
            "description": "COVID-19, virus identificado",
            "level": "3",
            "source": "oms-post-2019",
        },
    ]
    cie_vecs = emb.encode([f"{r['code']} - {r['description']}" for r in cie_rows])
    db_path = tmp_path / "rag_ligero.db"
    build_sqlite_rag(
        db_path,
        chunks=[],
        chunk_vectors=np.zeros((0, 16), dtype=np.float32),
        cie10_rows=cie_rows,
        cie10_vectors=cie_vecs,
        meta={"version": "0.1.0"},
    )

    suggester = Cie10Suggester(db_path)
    res = suggester.suggest_in_note(
        "Paciente con presión alta y sospecha de infección de orina.",
        emb,
        min_score=0.80,
        prefix="",
    )
    assert res["suggestions_count"] == 2
    codes = {item["suggestions"][0]["code"] for item in res["items"]}
    assert codes == {"I10", "N39.0"}

    cases_p = tmp_path / "cases.jsonl"
    cases_p.write_text(
        '{"term":"presión alta","expected_code_prefixes":["I10"]}\n'
        '{"term":"covid-19","expected_code_prefixes":["U07.1"]}\n',
        encoding="utf-8",
    )
    ev = evaluate_cie10_suggestions(cases_p, suggester, emb, prefix="")
    assert ev["recall_at_1"] == 1.0
