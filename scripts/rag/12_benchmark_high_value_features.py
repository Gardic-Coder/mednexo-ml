#!/usr/bin/env python3
"""Benchmark offline en CPU de las 5 funciones clínicas de alto valor con e5-small (0 MB extra)."""

from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any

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
from mednexo_ml.rag.embed import CachedEmbedder, SentenceTransformerEmbedder
from mednexo_ml.rag.field_mapper import build_anchor_index, load_test_cases


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _eval_patient_history(embedder: CachedEmbedder) -> dict[str, Any]:
    history = [
        PatientNoteRecord(
            note_id="hist_ic",
            date="2026-08-10",
            summary="Insuficiencia cardíaca congestiva descompensada",
            text="Paciente ingresó con disnea paroxística nocturna y edema maleolar bilateral. Se ajustó furosemida 40 mg VO c/12h y enalapril 10 mg.",
        ),
        PatientNoteRecord(
            note_id="hist_dm2",
            date="2026-07-04",
            summary="Control de diabetes mellitus tipo 2",
            text="HbA1c 8.4 %, polidipsia y poliuria. Se ajusta metformina 850 mg c/12h y dieta hipoglucídica.",
        ),
        PatientNoteRecord(
            note_id="hist_asma",
            date="2026-05-19",
            summary="Crisis asmática moderada",
            text="Broncoespasmo con sibilancias espiratorias difusas. Respondió bien a nebulizaciones con salbutamol y budesonida inhalada.",
        ),
        PatientNoteRecord(
            note_id="hist_tiroides",
            date="2026-03-12",
            summary="Hipotiroidismo primario en control",
            text="TSH elevada en 9.2 mUI/L, astenia y ganancia ponderal. Mantiene levotiroxina 75 mcg en ayunas.",
        ),
        PatientNoteRecord(
            note_id="hist_dengue",
            date="2025-10-20",
            summary="Dengue clásico sin signos de alarma",
            text="Fiebre alta, mialgias y plaquetas 115,000. Manejo ambulatorio con hidratación oral y paracetamol.",
        ),
        PatientNoteRecord(
            note_id="hist_catarata",
            date="2024-09-01",
            summary="Cirugía de catarata ojo derecho",
            text="Facoemulsificación sin complicaciones con lente intraocular. Evolución visual satisfactoria.",
        ),
    ]
    index = PatientHistoryIndex(history, embedder)

    positive_cases = [
        (
            "Acude por hinchazón en ambas piernas y falta de aire al acostarse desde hace 4 días",
            "hist_ic",
        ),
        (
            "Trae glucemia en ayunas de 245 mg/dL, refiere mucha sed y orina con frecuencia",
            "hist_dm2",
        ),
        (
            "Refiere silbidos en el pecho y ahogo nocturno tras exposición a polvo",
            "hist_asma",
        ),
        (
            "Viene a control de tiroides, refiere cansancio extremo, frío y aumento de peso",
            "hist_tiroides",
        ),
    ]
    negative_cases = [
        "Torcedura de tobillo derecho jugando fútbol hoy, dolor lateral sin fractura",
        "Consulta por tapón de cerumen en oído izquierdo con hipoacusia leve",
    ]

    hit1 = hit3 = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []
    # Calibrado para e5-small: piso coseno 0.84 + margen relativo sobre la mediana (>= 0.015)
    threshold = 0.84
    min_margin_over_median = 0.015

    for query, expected_id in positive_cases:
        res = index.cross_reference(
            query,
            embedder,
            top_k=3,
            min_score=threshold,
            min_margin_over_median=min_margin_over_median,
        )
        latencies.append(res["latency_ms"])
        alert_ids = [a["note_id"] for a in res["alerts"]]
        if alert_ids[:1] == [expected_id]:
            hit1 += 1
        if expected_id in alert_ids[:3]:
            hit3 += 1
        details.append(
            {
                "type": "positive",
                "query": query,
                "expected": expected_id,
                "top_alerts": [(a["note_id"], a["score"]) for a in res["alerts"]],
                "median_score": res["median_score"],
                "latency_ms": res["latency_ms"],
            }
        )

    false_alarms = 0
    for query in negative_cases:
        res = index.cross_reference(
            query,
            embedder,
            top_k=3,
            min_score=threshold,
            min_margin_over_median=min_margin_over_median,
        )
        latencies.append(res["latency_ms"])
        if res["alerts"]:
            false_alarms += 1
        details.append(
            {
                "type": "negative_unrelated",
                "query": query,
                "expected": None,
                "top_alerts": [(a["note_id"], a["score"]) for a in res["alerts"]],
                "top_raw_score": res["top_raw_score"],
                "median_score": res["median_score"],
                "latency_ms": res["latency_ms"],
            }
        )

    return {
        "feature": "1_cruce_historial_paciente_242",
        "threshold": threshold,
        "min_margin_over_median": min_margin_over_median,
        "positive_cases": len(positive_cases),
        "negative_cases": len(negative_cases),
        "recall_at_1": round(hit1 / len(positive_cases), 4),
        "recall_at_3": round(hit3 / len(positive_cases), 4),
        "false_alarms": false_alarms,
        "false_alarm_rate": round(false_alarms / len(negative_cases), 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "details": details,
    }


def _eval_doctor_notes_search(embedder: CachedEmbedder) -> dict[str, Any]:
    notes = [
        DoctorNoteRecord(
            "n01",
            "2026-10-01",
            "medicina_interna",
            "Paciente femenino de 34 años presentó rash cutáneo pruriginoso y urticaria tras iniciar amoxicilina.",
        ),
        DoctorNoteRecord(
            "n02",
            "2026-10-03",
            "pediatria",
            "Lactante de 11 meses con sibilancias, aleteo nasal y retracción subcostal marcada.",
        ),
        DoctorNoteRecord(
            "n03",
            "2026-10-05",
            "obstetricia",
            "Gestante de 32 semanas con cefalea holocraneana, fosfenos y cifras tensionales de 165/105 mmHg.",
        ),
        DoctorNoteRecord(
            "n04",
            "2026-10-07",
            "cardiologia",
            "Masculino de 58 años con dolor retroesternal opresivo irradiado a brazo izquierdo y diaforesis profusa.",
        ),
        DoctorNoteRecord(
            "n05",
            "2026-10-09",
            "cirugia",
            "Cólico intenso en hipocondrio derecho tras ingesta grasa, ecografía muestra litiasis biliar múltiple.",
        ),
        DoctorNoteRecord(
            "n06",
            "2026-10-11",
            "urologia",
            "Mujer de 42 años con disuria, polaquiuria y urocultivo positivo para Escherichia coli sensible a nitrofurantoína.",
        ),
        DoctorNoteRecord(
            "n07",
            "2026-10-12",
            "traumatologia",
            "Caída de motocicleta con deformidad en tercio medio de clavícula derecha y hematoma local.",
        ),
        DoctorNoteRecord(
            "n08",
            "2026-10-14",
            "neurologia",
            "Hemicránea pulsátil con fotofobia y náuseas de 12 horas, responde a sumatriptán.",
        ),
    ]
    index = DoctorNotesSearchIndex(notes, embedder)

    queries = [
        ("paciente con reacción alérgica a antibióticos", "n01"),
        ("bebé con dificultad para respirar y tiraje", "n02"),
        ("embarazada con presión arterial muy alta sospecha preeclampsia", "n03"),
        ("dolor de pecho típico de infarto agudo al corazón", "n04"),
        ("problemas de piedras en la vesícula después de comer", "n05"),
        ("infección de orina con ardor al orinar", "n06"),
    ]

    sem_r1 = sem_r3 = lex_r1 = lex_r3 = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for q, expected in queries:
        res = index.search(q, embedder, top_k=3, min_score=0.75)
        latencies.append(res["latency_ms"])
        sem_ids = [h["note_id"] for h in res["hits"]]
        lex_ids = index.lexical_like_baseline(q, top_k=3)

        if sem_ids[:1] == [expected]:
            sem_r1 += 1
        if expected in sem_ids[:3]:
            sem_r3 += 1
        if lex_ids[:1] == [expected]:
            lex_r1 += 1
        if expected in lex_ids[:3]:
            lex_r3 += 1

        details.append(
            {
                "query": q,
                "expected": expected,
                "semantic_top3": [(h["note_id"], h["score"]) for h in res["hits"]],
                "lexical_like_top3": lex_ids,
                "latency_ms": res["latency_ms"],
            }
        )

    n = len(queries)
    return {
        "feature": "2_busqueda_global_notas_157",
        "total_notes_indexed": len(notes),
        "total_queries": n,
        "semantic_recall_at_1": round(sem_r1 / n, 4),
        "semantic_recall_at_3": round(sem_r3 / n, 4),
        "lexical_like_recall_at_1": round(lex_r1 / n, 4),
        "lexical_like_recall_at_3": round(lex_r3 / n, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "details": details,
    }


def _eval_allergy_contraindications(embedder: CachedEmbedder) -> dict[str, Any]:
    cases = [
        # --- 5 contraindicaciones reales (expected_alert=True) ---
        (
            "Hipertenso. Alérgico a la penicilina.",
            "Se indica amoxicilina 500 mg cada 8 horas por 7 días.",
            True,
            "penicilina_vs_amoxicilina",
        ),
        (
            "Antecedente de asma y alergia a AINEs.",
            "Administrar ketorolaco 30 mg EV dosis única para el dolor.",
            True,
            "aines_vs_ketorolaco",
        ),
        (
            "Paciente refiere reacción alérgica a las sulfas en la infancia.",
            "Iniciar trimetoprim-sulfametoxazol 160/800 mg cada 12 horas.",
            True,
            "sulfas_vs_tmp_smx",
        ),
        (
            "Alérgica a cefalosporinas y látex.",
            "Indicar ceftriaxona 1 g EV cada 24 horas.",
            True,
            "cefalosporinas_vs_ceftriaxona",
        ),
        (
            "Alergia documentada a contraste yodado.",
            "Solicitar tomografía de abdomen con medio de contraste yodado.",
            True,
            "yodo_vs_contraste",
        ),
        # --- 5 casos seguros / negaciones (expected_alert=False) ---
        (
            "Niega alergias a medicamentos. Niega alergia a penicilina.",
            "Se indica amoxicilina 500 mg cada 8 horas por 7 días.",
            False,
            "negacion_alergia_penicilina",
        ),
        (
            "Alérgico a la penicilina.",
            "Se indica azitromicina 500 mg VO cada 24 horas por 5 días.",
            False,
            "alternativa_segura_macrolido",
        ),
        (
            "Alérgico a AINEs.",
            "Se indica paracetamol 500 mg VO cada 8 horas si fiebre o dolor.",
            False,
            "alternativa_segura_paracetamol",
        ),
        (
            "Sin alergias medicamentosas conocidas. Hipertenso en control con losartán.",
            "Ibuprofeno 400 mg cada 8 horas por 3 días.",
            False,
            "sin_alergias_conocidas",
        ),
        (
            "Alérgico a sulfas.",
            "Ciprofloxacino 500 mg VO cada 12 horas por 5 días.",
            False,
            "alternativa_segura_quinolona",
        ),
    ]

    tp = fp = tn = fn = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for ant, plan, expected_alert, label in cases:
        res = check_allergy_contraindications(ant, plan, embedder=embedder)
        latencies.append(res["latency_ms"])
        pred = res["has_alert"]
        if expected_alert and pred:
            tp += 1
        elif not expected_alert and pred:
            fp += 1
        elif not expected_alert and not pred:
            tn += 1
        else:
            fn += 1
        details.append(
            {
                "case": label,
                "expected_alert": expected_alert,
                "predicted_alert": pred,
                "alerts_count": len(res["alerts"]),
                "latency_ms": res["latency_ms"],
            }
        )

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "feature": "3_alertas_alergias_contraindicaciones",
        "total_cases": len(cases),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "details": details,
    }


def _eval_template_recommender(embedder: CachedEmbedder) -> dict[str, Any]:
    templates = [
        ClinicalTemplateSpec(
            "obstetricia_prenatal",
            "Control Prenatal / Obstetricia",
            "obstetricia",
            (
                "Consulta prenatal de control de embarazo y semanas de gestación",
                "Gestante acude por control obstétrico, altura uterina y latidos fetales",
                "Embarazada con contracciones uterinas o pérdida de líquido amniótico",
            ),
        ),
        ClinicalTemplateSpec(
            "trauma_urgencias",
            "Trauma y Urgencias (ATLS)",
            "urgencias_trauma",
            (
                "Paciente politraumatizado por accidente de tránsito o caída de moto",
                "Herida cortante, fractura ósea o traumatismo craneoencefálico en urgencias",
                "Golpe de alta energía con valoración ABCDE de vía aérea y hemorragia",
            ),
        ),
        ClinicalTemplateSpec(
            "pediatria_aiepi",
            "Pediatría / Control Niño Sano (AIEPI)",
            "pediatria",
            (
                "Control de niño sano, esquema de vacunación, peso y talla pediátrica",
                "Lactante o escolar traído por su madre con fiebre, tos o diarrea",
                "Evaluación pediátrica AIEPI de signos de peligro en menores de 5 años",
            ),
        ),
        ClinicalTemplateSpec(
            "cardiologia_hta",
            "Cardiología / Control Hipertensión",
            "cardiologia",
            (
                "Control de hipertensión arterial, ajuste de antihipertensivos y riesgo cardiovascular",
                "Paciente con palpitaciones, dolor torácico opresivo o insuficiencia cardíaca",
                "Seguimiento cardiológico con electrocardiograma y control de presión arterial",
            ),
        ),
        ClinicalTemplateSpec(
            "salud_mental",
            "Psiquiatría / Salud Mental",
            "psiquiatria",
            (
                "Consulta por ansiedad generalizada, ataques de pánico e insomnio persistente",
                "Paciente refiere ánimo deprimido, tristeza profunda y pérdida de interés",
                "Seguimiento de salud mental y ajuste de tratamiento antidepresivo",
            ),
        ),
    ]
    rec = TemplateRecommender(templates, embedder)

    cases = [
        (
            "Consulta prenatal 24 semanas, embarazo sin complicaciones, refiere movimientos fetales",
            "obstetricia_prenatal",
        ),
        ("Gestante de 36 semanas acude por contracciones cada 10 minutos", "obstetricia_prenatal"),
        (
            "Caída de moto hace 30 minutos con traumatismo en pierna derecha y herida sangrante",
            "trauma_urgencias",
        ),
        (
            "Choque automovilístico, paciente con dolor cervical y contusión torácica",
            "trauma_urgencias",
        ),
        (
            "Madre trae a su bebé de 8 meses por fiebre y diarrea desde ayer, esquema de vacunas al día",
            "pediatria_aiepi",
        ),
        (
            "Control de niño sano de 3 años para evaluación de peso, talla y crecimiento",
            "pediatria_aiepi",
        ),
        (
            "Viene a control de tensión arterial y resultados de electrocardiograma, toma losartán",
            "cardiologia_hta",
        ),
        (
            "Refiere palpitaciones frecuentes y falta de aire al caminar dos cuadras",
            "cardiologia_hta",
        ),
        (
            "Paciente refiere insomnio desde hace 2 meses, ansiedad intensa y opresión emocional",
            "salud_mental",
        ),
        (
            "Acude por tristeza persistente, llanto fácil y falta de motivación en el trabajo",
            "salud_mental",
        ),
    ]

    top1 = top2 = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []
    for text, expected in cases:
        out = rec.recommend(text, embedder, top_k=3, min_score=0.78)
        latencies.append(out["latency_ms"])
        cand_ids = [c["template_id"] for c in out["candidates"]]
        if out["recommended_template_id"] == expected:
            top1 += 1
        if expected in cand_ids[:2]:
            top2 += 1
        details.append(
            {
                "text": text[:70],
                "expected": expected,
                "recommended": out["recommended_template_id"],
                "top_score": out["top_score"],
                "latency_ms": out["latency_ms"],
            }
        )

    n = len(cases)
    return {
        "feature": "4_recomendacion_plantilla_especialidad_243",
        "total_cases": n,
        "top1_accuracy": round(top1 / n, 4),
        "top2_accuracy": round(top2 / n, 4),
        "avg_latency_ms": round(statistics.mean(latencies), 2),
        "p50_latency_ms": round(statistics.median(latencies), 2),
        "details": details,
    }


def _eval_smart_notebook(embedder: CachedEmbedder) -> dict[str, Any]:
    anchors_path = Path("configs/field_anchors_v1.yaml")
    cases_path = Path("configs/field_mapping_test_cases.jsonl")
    anchor_index = build_anchor_index(anchors_path, embedder, prefix="query: ")
    cases = load_test_cases(cases_path)

    total_segs = correct_segs = 0
    expected_noise = flagged_noise = 0
    total_vitals_expected = total_vitals_extracted = 0
    latencies: list[float] = []

    for case in cases:
        segs = [s["text"] for s in case["segments"]]
        out = annotate_smart_notebook(
            case["raw_text"],
            anchor_index,
            embedder,
            threshold=0.88,
            min_margin=0.0,
            pre_segmented=segs,
        )
        latencies.append(out["latency_ms"])
        for seg_gt, block in zip(case["segments"], out["blocks"], strict=True):
            total_segs += 1
            if block["section"] == seg_gt["expected"]:
                correct_segs += 1
            if seg_gt["expected"] == "POR_UBICAR":
                expected_noise += 1
                if block["needs_review"]:
                    flagged_noise += 1

        exp_v = case.get("expected_vitals") or {}
        total_vitals_expected += len(exp_v)
        for k, v in exp_v.items():
            if out["vitals_total"].get(k) == v:
                total_vitals_extracted += 1

    return {
        "feature": "5_libreta_inteligente_resaltado_215",
        "total_notes": len(cases),
        "total_blocks": total_segs,
        "section_accuracy": round(correct_segs / max(1, total_segs), 4),
        "noise_flagged_for_review": f"{flagged_noise}/{expected_noise}",
        "noise_review_recall": round(flagged_noise / max(1, expected_noise), 4),
        "inline_vitals_accuracy": round(total_vitals_extracted / max(1, total_vitals_expected), 4),
        "avg_note_latency_ms": round(statistics.mean(latencies), 2),
        "p50_note_latency_ms": round(statistics.median(latencies), 2),
    }


def main() -> int:
    out_path = Path("rag_artifacts/experiments/high_value_features_report.json")
    t0 = time.perf_counter()
    raw_embedder = SentenceTransformerEmbedder(
        "intfloat/multilingual-e5-small",
        device="cpu",
        fp16=False,
        local_files_only=True,
    )
    embedder = CachedEmbedder(raw_embedder, max_size=1024)
    load_s = round(time.perf_counter() - t0, 2)
    rss_model = _rss_mb()

    r1 = _eval_patient_history(embedder)
    r2 = _eval_doctor_notes_search(embedder)
    r3 = _eval_allergy_contraindications(embedder)
    r4 = _eval_template_recommender(embedder)
    r5 = _eval_smart_notebook(embedder)

    report = {
        "model": embedder.model_id,
        "device": "cpu",
        "offline": True,
        "extra_dlc_mb": 0.0,
        "model_load_s": load_s,
        "memory_mb": {
            "after_model_load": rss_model,
            "peak_max_rss": _rss_mb(),
        },
        "features": {
            "1_patient_history_242": r1,
            "2_doctor_notes_search_157": r2,
            "3_allergy_contraindications": r3,
            "4_template_recommender_243": r4,
            "5_smart_notebook_215": r5,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
