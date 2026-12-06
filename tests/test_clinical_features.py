from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from mednexo_ml.rag.clinical_features import (
    ClinicalTemplateSpec,
    DoctorNoteRecord,
    DoctorNotesSearchIndex,
    PatientHistoryIndex,
    PatientNoteRecord,
    TemplateRecommender,
    annotate_smart_notebook,
    check_allergy_contraindications,
)
from mednexo_ml.rag.embed import l2_normalize
from mednexo_ml.rag.field_mapper import build_anchor_index


class _MiniFeatureEmbedder:
    model_id = "mini-feature-16d"
    dimensions = 16

    def encode(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        rows = []
        for raw in texts:
            t = raw.lower()
            v = np.zeros(self.dimensions, dtype=np.float32)
            if any(k in t for k in ("edema", "disnea", "insuficiencia", "furosemida")):
                v[0] = 1.0
            elif any(k in t for k in ("alerg", "alérg", "rash", "amoxicilina", "antibiótico")):
                v[1] = 1.0
            elif any(k in t for k in ("prenatal", "embaraz", "gestant", "obstetric")):
                v[2] = 1.0
            elif any(k in t for k in ("moto", "trauma", "fractura", "accidente")):
                v[3] = 1.0
            elif any(k in t for k in ("dolor abdominal", "fiebre", "acude por")):
                v[4] = 1.0
            elif any(
                k in t
                for k in (
                    "ta:",
                    "fc:",
                    "examen físico",
                    "murmullo",
                    "ruidos",
                    "abdomen blando",
                    "hidratado",
                    "frecuencia cardíaca",
                )
            ):
                v[5] = 1.0
            elif any(k in t for k in ("indica", "solicitar", "cada 8 horas")):
                v[6] = 1.0
            else:
                seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:4], "little")
                v[8:] = np.random.default_rng(seed).standard_normal(self.dimensions - 8)
            rows.append(v)
        return l2_normalize(np.vstack(rows))


def test_patient_history_cross_reference() -> None:
    emb = _MiniFeatureEmbedder()
    history = [
        PatientNoteRecord(
            note_id="h1",
            date="2026-08-10",
            summary="Insuficiencia cardíaca descompensada",
            text="Se ajusta furosemida 40 mg VO cada 12 horas por disnea y edema.",
        ),
        PatientNoteRecord(
            note_id="h2",
            date="2025-11-02",
            summary="Control oftalmológico",
            text="Agudeza visual conservada, sin cataratas.",
        ),
    ]
    idx = PatientHistoryIndex(history, emb)
    res = idx.cross_reference("Acude por edema en miembros inferiores y disnea", emb, min_score=0.8)
    assert len(res["alerts"]) == 1
    assert res["alerts"][0]["note_id"] == "h1"


def test_doctor_notes_semantic_search_beats_lexical_like() -> None:
    emb = _MiniFeatureEmbedder()
    notes = [
        DoctorNoteRecord(
            note_id="n1",
            date="2026-10-01",
            specialty="medicina_interna",
            text="Presentó rash cutáneo pruriginoso tras iniciar amoxicilina.",
        ),
        DoctorNoteRecord(
            note_id="n2",
            date="2026-10-02",
            specialty="traumatologia",
            text="Caída de moto con fractura de clavícula derecha.",
        ),
    ]
    idx = DoctorNotesSearchIndex(notes, emb)
    query = "paciente con reacción alérgica a antibióticos"
    sem = idx.search(query, emb, top_k=1, min_score=0.7)
    assert sem["hits"][0]["note_id"] == "n1"
    assert idx.lexical_like_baseline(query, top_k=1) == []


def test_allergy_contraindications_safety_and_negation() -> None:
    # Caso peligroso: alergia a penicilina + plan con amoxicilina
    danger = check_allergy_contraindications(
        "Hipertenso. Alérgico a la penicilina y AINEs.",
        "Se indica amoxicilina 500 mg cada 8 horas e ibuprofeno 400 mg si dolor.",
    )
    assert danger["has_alert"] is True
    families = {a["family"] for a in danger["alerts"]}
    assert "betalactamicos_penicilina" in families
    assert "aines" in families

    # Caso con adjetivo clínico ("documentada") y contraste yodado
    iodine = check_allergy_contraindications(
        "Alergia documentada a contraste yodado.",
        "Solicitar TAC de abdomen con medio de contraste yodado.",
    )
    assert iodine["has_alert"] is True
    assert iodine["alerts"][0]["family"] == "yodo_contraste"

    # Caso seguro con negación: NO debe disparar falsa alerta
    safe_neg = check_allergy_contraindications(
        "Niega alergias a medicamentos. Niega alergia a penicilina.",
        "Se indica amoxicilina 500 mg cada 8 horas por 7 días.",
    )
    assert safe_neg["has_alert"] is False

    # Caso seguro con fármaco alternativo (azitromicina en alérgico a penicilina)
    safe_alt = check_allergy_contraindications(
        "Alérgico a la penicilina.",
        "Se indica azitromicina 500 mg VO cada 24 horas por 5 días.",
    )
    assert safe_alt["has_alert"] is False


def test_template_recommender() -> None:
    emb = _MiniFeatureEmbedder()
    templates = [
        ClinicalTemplateSpec(
            template_id="obstetricia_prenatal",
            name="Control Prenatal",
            specialty="obstetricia",
            anchors=("Consulta prenatal de embarazo", "Gestante acude a control obstétrico"),
        ),
        ClinicalTemplateSpec(
            template_id="trauma_urgencias",
            name="Trauma y Urgencias",
            specialty="urgencias_trauma",
            anchors=("Accidente en moto con fractura", "Politraumatismo en urgencias"),
        ),
    ]
    rec = TemplateRecommender(templates, emb)
    out1 = rec.recommend("Consulta prenatal 24 semanas, embarazo sin complicaciones", emb)
    out2 = rec.recommend("Caída de moto con posible fractura de fémur", emb)
    assert out1["recommended_template_id"] == "obstetricia_prenatal"
    assert out2["recommended_template_id"] == "trauma_urgencias"


def test_annotate_smart_notebook() -> None:
    emb = _MiniFeatureEmbedder()
    anchors_path = Path("configs/field_anchors_v1.yaml")
    anchor_index = build_anchor_index(anchors_path, emb, prefix="query: ")
    out = annotate_smart_notebook(
        raw_text="Acude por dolor abdominal y fiebre. Al examen físico TA: 120/80 mmHg, FC: 84 lpm. Recordar llamar al técnico del aire.",
        anchor_index=anchor_index,
        embedder=emb,
        threshold=0.70,
        min_margin=0.01,
    )
    assert out["blocks_count"] == 3
    assert any(b["section"] == "EXAMEN_FISICO" and b.get("inline_vitals") for b in out["blocks"])
    assert any(b["needs_review"] is True for b in out["blocks"])
