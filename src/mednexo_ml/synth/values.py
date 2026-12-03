"""Valores sintéticos clínicamente coherentes para las plantillas.

Todo es ficticio y determinista con semilla. El proveedor por defecto no usa
red ni LLM: genera el registro estructurado y el renderizador proyecta los
spans. Un proveedor externo (por ejemplo un LLM) solo puede aportar valores,
nunca etiquetas.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import date, timedelta
from typing import Any, Protocol

from mednexo_ml.corpus import data as corpus_data
from mednexo_ml.synth.templates import FieldSpec, TemplateSpec

# --- PII sintética ----------------------------------------------------------


def _check_digit(body: str) -> str:
    """Dígito verificador módulo 11 para identificadores sintéticos."""
    weights = [2, 3, 4, 5, 6, 7, 2, 3]
    total = sum(int(char) * weight for char, weight in zip(body, weights, strict=True))
    remainder = total % 11
    check = 11 - remainder
    if check == 11:
        return "0"
    if check == 10:
        return "X"
    return str(check)


def synthetic_record_id(rng: random.Random) -> str:
    body = "".join(str(rng.randint(0, 9)) for _ in range(8))
    return f"HC-{body}-{_check_digit(body)}"


def valid_record_id(value: str) -> bool:
    if len(value) != 13 or not value.startswith("HC-") or value[11] != "-":
        return False
    body = value[3:11]
    if not body.isdigit():
        return False
    return value[12] == _check_digit(body)


def synthetic_phone(rng: random.Random) -> str:
    return f"0412-{rng.randint(100, 999)}.{rng.randint(10, 99)}.{rng.randint(10, 99)}"


def synthetic_email(rng: random.Random, name: str) -> str:
    local = name.lower().replace(" ", ".").translate(str.maketrans("áéíóúñü", "aeiounu"))
    return f"{local}@example.test"


# --- Vocabulario clínico ----------------------------------------------------

INSTITUTIONS = (
    "Hospital General Metropolitano",
    "Clínica Santa Clara",
    "Centro Médico Los Robles",
    "Hospital Universitario del Norte",
    "Ambulatorio Urbano La Esperanza",
)

SERVICES = (
    "medicina interna",
    "cardiología",
    "neumología",
    "gastroenterología",
    "endocrinología",
    "neurología",
    "emergencia",
    "medicina familiar",
)

DOCTORS = (
    "Dr. Andrés Molina",
    "Dra. Beatriz Salas",
    "Dr. Carlos Rondón",
    "Dra. Diana Paredes",
    "Dr. Emilio Guzmán",
    "Dra. Fabiola Herrera",
)

NURSES = (
    "Enf. Gabriela Núñez",
    "Enf. Héctor Bravo",
    "Enf. Irene Campos",
    "Enf. Julián Ortega",
    "Enf. Karina Duarte",
)

ADDRESSES = (
    "Urb. Los Pinos, Av. Principal, Res. Los Álamos, piso 3",
    "Av. Libertador, Edificio Centro Plaza, piso 8, oficina B",
    "Calle Real de Sabana Grande, Quinta Marisol, piso 2",
    "Urb. La Trinidad, Calle 4, Res. Villa Clara, apto 5-B",
    "Sector El Paraíso, Av. Sucre, C.C. Los Cedros, local 14",
)

GENERIC_PHRASES = (
    "sin hallazgos adicionales",
    "evolución satisfactoria",
    "sin cambios significativos",
    "hallazgos dentro de lo esperado",
)


@dataclass(frozen=True)
class Medication:
    name: str
    presentation: str
    doses: tuple[str, ...]
    routes: tuple[str, ...]
    frequencies: tuple[str, ...]
    duration: str
    quantities: tuple[int, ...] = (10, 20, 30)


@dataclass(frozen=True)
class ClinicalCase:
    key: str
    symptom: str
    diagnosis: str
    secondary: str
    history: str
    allergy: str
    physical_exam: str
    plan: str
    evolution: str
    recommendation: str
    summary: str
    indication: str
    reason: str
    observation: str
    medication: Medication
    lab_profile: str = "normal"
    vitals: dict[str, str] = dataclass_field(default_factory=dict)


MEDICATIONS = {
    "ibuprofeno": Medication(
        "ibuprofeno",
        "tabletas",
        ("400 mg", "600 mg"),
        ("oral",),
        ("cada 8 horas", "cada 12 horas"),
        "7 días",
        (10, 20),
    ),
    "omeprazol": Medication(
        "omeprazol",
        "cápsulas",
        ("20 mg", "40 mg"),
        ("oral",),
        ("en ayunas", "una vez al día"),
        "14 días",
        (14, 28),
    ),
    "salbutamol": Medication(
        "salbutamol",
        "inhalador",
        ("100 mcg", "200 mcg"),
        ("inhalatoria",),
        ("cada 6 horas", "cada 8 horas"),
        "5 días",
        (1, 2),
    ),
    "amoxicilina": Medication(
        "amoxicilina",
        "cápsulas",
        ("500 mg", "875 mg"),
        ("oral",),
        ("cada 8 horas", "cada 12 horas"),
        "10 días",
        (21, 30),
    ),
    "losartán": Medication(
        "losartán",
        "tabletas",
        ("50 mg", "100 mg"),
        ("oral",),
        ("cada 12 horas", "una vez al día"),
        "30 días",
        (30, 60),
    ),
    "metformina": Medication(
        "metformina",
        "tabletas",
        ("850 mg", "1000 mg"),
        ("oral",),
        ("cada 12 horas", "una vez al día"),
        "30 días",
        (30, 60),
    ),
    "sulfato ferroso": Medication(
        "sulfato ferroso",
        "tabletas",
        ("325 mg",),
        ("oral",),
        ("una vez al día", "en ayunas"),
        "90 días",
        (30, 90),
    ),
    "levotiroxina": Medication(
        "levotiroxina",
        "tabletas",
        ("50 mcg", "75 mcg", "100 mcg"),
        ("oral",),
        ("en ayunas", "una vez al día"),
        "30 días",
        (30, 60),
    ),
    "nitrofurantoína": Medication(
        "nitrofurantoína",
        "cápsulas",
        ("100 mg",),
        ("oral",),
        ("cada 12 horas",),
        "7 días",
        (14, 21),
    ),
}


CASES = (
    ClinicalCase(
        key="migrana",
        symptom="cefalea pulsátil de tres días de evolución",
        diagnosis="migraña sin aura",
        secondary="trastorno de ansiedad",
        history="migrañas recurrentes desde la adolescencia",
        allergy="niega alergias medicamentosas",
        physical_exam="paciente alerta, sin déficit neurológico focal",
        plan="analgesia y control ambulatorio",
        evolution="refiere mejoría parcial del dolor",
        recommendation="evitar desencadenantes y control en siete días",
        summary="consulta por cefalea persistente",
        indication="acudir a emergencia si presenta déficit neurológico",
        reason="cefalea refractaria a tratamiento ambulatorio",
        observation="sin hallazgos de alarma",
        medication=MEDICATIONS["ibuprofeno"],
    ),
    ClinicalCase(
        key="gastritis",
        symptom="dolor epigástrico urente de dos días",
        diagnosis="gastritis aguda",
        secondary="reflujo gastroesofágico",
        history="consumo frecuente de antiinflamatorios",
        allergy="niega alergias medicamentosas",
        physical_exam="abdomen blando, doloroso en epigastrio",
        plan="inhibidor de bomba de protones y dieta blanda",
        evolution="dolor abdominal en descenso",
        recommendation="evitar café, alcohol y antiinflamatorios",
        summary="dolor epigástrico de reciente aparición",
        indication="tomar el medicamento antes del desayuno",
        reason="dolor epigástrico persistente",
        observation="sin signos de sangrado digestivo",
        medication=MEDICATIONS["omeprazol"],
    ),
    ClinicalCase(
        key="asma",
        symptom="disnea de esfuerzo y tos seca",
        diagnosis="asma bronquial exacerbada",
        secondary="rinitis alérgica",
        history="asma desde la infancia",
        allergy="alergia a la penicilina",
        physical_exam="sibilancias espiratorias bilaterales",
        plan="broncodilatador de rescate y control",
        evolution="disnea en mejoría tras el inhalador",
        recommendation="usar el inhalador de rescate si hay crisis",
        summary="exacerbación asmática leve",
        indication="técnica inhalatoria supervisada",
        reason="disnea progresiva",
        observation="saturación limítrofe al ingreso",
        medication=MEDICATIONS["salbutamol"],
        lab_profile="inflammation",
        vitals={"saturation": "92 %", "heart_rate": "104"},
    ),
    ClinicalCase(
        key="neumonia",
        symptom="fiebre y tos productiva",
        diagnosis="neumonía adquirida en la comunidad",
        secondary="deshidratación leve",
        history="sin antecedentes pulmonares relevantes",
        allergy="niega alergias medicamentosas",
        physical_exam="crepitantes en base derecha",
        plan="antibiótico y control de fiebre",
        evolution="fiebre intermitente, tolera vía oral",
        recommendation="completar el antibiótico y control en 48 horas",
        summary="cuadro respiratorio febril",
        indication="hidratación abundante y reposo",
        reason="fiebre y tos de cinco días",
        observation="leucocitosis con desviación izquierda",
        medication=MEDICATIONS["amoxicilina"],
        lab_profile="inflammation",
        vitals={"temperature": "38.6 °C", "heart_rate": "102"},
    ),
    ClinicalCase(
        key="hipertension",
        symptom="cefalea occipital y cifras tensionales elevadas",
        diagnosis="hipertensión arterial no controlada",
        secondary="dislipidemia",
        history="hipertensión en tratamiento irregular",
        allergy="niega alergias medicamentosas",
        physical_exam="ruidos cardíacos rítmicos, sin edemas",
        plan="ajuste de antihipertensivo y control",
        evolution="cifras tensionales en descenso",
        recommendation="registro diario de presión arterial",
        summary="control de hipertensión",
        indication="reducir el consumo de sal",
        reason="cifras tensionales elevadas",
        observation="sin signos de daño de órgano blanco",
        medication=MEDICATIONS["losartán"],
        vitals={"pressure": "158/96 mmHg"},
    ),
    ClinicalCase(
        key="diabetes",
        symptom="poliuria y sed intensa",
        diagnosis="diabetes mellitus tipo 2 descompensada",
        secondary="obesidad",
        history="diabetes de cinco años de evolución",
        allergy="niega alergias medicamentosas",
        physical_exam="mucosas secas, sin lesiones en pies",
        plan="ajuste de antidiabético y educación",
        evolution="glicemia en descenso progresivo",
        recommendation="control de glicemia y alimentación",
        summary="descompensación glucémica",
        indication="monitoreo de glicemia capilar",
        reason="hiperglicemia persistente",
        observation="HbA1c elevada",
        medication=MEDICATIONS["metformina"],
        lab_profile="diabetes",
    ),
    ClinicalCase(
        key="anemia",
        symptom="astenia y palidez",
        diagnosis="anemia ferropénica",
        secondary="menorragia",
        history="sangrado menstrual abundante",
        allergy="niega alergias medicamentosas",
        physical_exam="palidez mucocutánea, sin ictericia",
        plan="hierro oral y estudio de causa",
        evolution="tolera el hierro oral",
        recommendation="control con hemograma en un mes",
        summary="anemia microcítica",
        indication="tomar el hierro con jugo cítrico",
        reason="astenia y palidez",
        observation="ferritina baja",
        medication=MEDICATIONS["sulfato ferroso"],
        lab_profile="anemia",
    ),
    ClinicalCase(
        key="hipotiroidismo",
        symptom="fatiga y aumento de peso",
        diagnosis="hipotiroidismo primario",
        secondary="dislipidemia",
        history="tiroiditis crónica",
        allergy="niega alergias medicamentosas",
        physical_exam="piel seca, bocio leve",
        plan="reposición hormonal y control",
        evolution="sin reacciones adversas",
        recommendation="control de TSH en seis semanas",
        summary="hipotiroidismo en seguimiento",
        indication="tomar la hormona en ayunas",
        reason="fatiga y bradipsiquia",
        observation="TSH elevada",
        medication=MEDICATIONS["levotiroxina"],
        lab_profile="thyroid",
    ),
    ClinicalCase(
        key="infeccion-urinaria",
        symptom="disuria y dolor lumbar",
        diagnosis="infección del tracto urinario",
        secondary="litiasis renal",
        history="infecciones urinarias recurrentes",
        allergy="niega alergias medicamentosas",
        physical_exam="dolor en fosa lumbar derecha",
        plan="antibiótico y hidratación",
        evolution="dolor lumbar en mejoría",
        recommendation="completar el antibiótico y control",
        summary="cuadro urinario bajo",
        indication="aumentar la ingesta de líquidos",
        reason="disuria persistente",
        observation="leucocituria y nitritos positivos",
        medication=MEDICATIONS["nitrofurantoína"],
        lab_profile="inflammation",
        vitals={"temperature": "37.8 °C"},
    ),
    ClinicalCase(
        key="lumbalgia",
        symptom="dolor lumbar mecánico",
        diagnosis="lumbalgia mecánica",
        secondary="contractura muscular",
        history="trabajo con carga de peso",
        allergy="niega alergias medicamentosas",
        physical_exam="dolor a la palpación paravertebral",
        plan="analgesia y fisioterapia",
        evolution="dolor en mejoría parcial",
        recommendation="evitar cargas y realizar ejercicios de estiramiento",
        summary="dolor lumbar sin signos de alarma",
        indication="aplicar calor local",
        reason="dolor lumbar de una semana",
        observation="sin déficit motor",
        medication=MEDICATIONS["ibuprofeno"],
    ),
)


LAB_UNITS = {
    "lab_hemoglobin": "g/dL",
    "lab_hematocrit": "%",
    "lab_leukocytes": "/mm3",
    "lab_platelets": "/mm3",
    "lab_glucose": "mg/dL",
    "lab_creatinine": "mg/dL",
    "lab_sodium": "mEq/L",
    "lab_potassium": "mEq/L",
    "lab_tsh": "mUI/L",
    "lab_hba1c": "%",
}

LAB_PROFILES = {
    "normal": {
        "lab_hemoglobin": 13.8,
        "lab_hematocrit": 41.2,
        "lab_leukocytes": 7200,
        "lab_platelets": 245000,
        "lab_glucose": 92,
        "lab_creatinine": 0.9,
        "lab_sodium": 139,
        "lab_potassium": 4.1,
        "lab_tsh": 2.3,
        "lab_hba1c": 5.4,
    },
    "anemia": {
        "lab_hemoglobin": 9.2,
        "lab_hematocrit": 29.5,
        "lab_leukocytes": 6800,
        "lab_platelets": 310000,
        "lab_glucose": 88,
        "lab_creatinine": 0.8,
        "lab_sodium": 138,
        "lab_potassium": 4.0,
        "lab_tsh": 2.1,
        "lab_hba1c": 5.2,
    },
    "diabetes": {
        "lab_hemoglobin": 13.1,
        "lab_hematocrit": 39.8,
        "lab_leukocytes": 8100,
        "lab_platelets": 260000,
        "lab_glucose": 186,
        "lab_creatinine": 1.0,
        "lab_sodium": 137,
        "lab_potassium": 4.4,
        "lab_tsh": 2.6,
        "lab_hba1c": 8.4,
    },
    "inflammation": {
        "lab_hemoglobin": 12.6,
        "lab_hematocrit": 37.9,
        "lab_leukocytes": 14200,
        "lab_platelets": 380000,
        "lab_glucose": 104,
        "lab_creatinine": 1.1,
        "lab_sodium": 136,
        "lab_potassium": 4.2,
        "lab_tsh": 2.4,
        "lab_hba1c": 5.8,
    },
    "renal": {
        "lab_hemoglobin": 11.8,
        "lab_hematocrit": 35.1,
        "lab_leukocytes": 7600,
        "lab_platelets": 230000,
        "lab_glucose": 96,
        "lab_creatinine": 1.9,
        "lab_sodium": 135,
        "lab_potassium": 5.4,
        "lab_tsh": 2.8,
        "lab_hba1c": 5.6,
    },
    "thyroid": {
        "lab_hemoglobin": 12.9,
        "lab_hematocrit": 38.7,
        "lab_leukocytes": 6400,
        "lab_platelets": 240000,
        "lab_glucose": 90,
        "lab_creatinine": 0.9,
        "lab_sodium": 140,
        "lab_potassium": 4.0,
        "lab_tsh": 7.8,
        "lab_hba1c": 5.5,
    },
}

_DECIMAL_LABS = {
    "lab_hemoglobin",
    "lab_hematocrit",
    "lab_creatinine",
    "lab_potassium",
    "lab_tsh",
    "lab_hba1c",
}
_THOUSANDS_LABS = {"lab_leukocytes", "lab_platelets"}


@dataclass(frozen=True)
class Patient:
    name: str
    record_id: str
    age: int
    sex: str
    phone: str
    email: str
    address: str


@dataclass
class _Context:
    patient: Patient
    case: ClinicalCase
    rng: random.Random
    today: date
    admission: date
    discharge: date
    control: date
    time: str


def make_patient(rng: random.Random) -> Patient:
    name = corpus_data.name(rng)
    return Patient(
        name=name,
        record_id=synthetic_record_id(rng),
        age=rng.randint(18, 88),
        sex=rng.choice(("femenino", "masculino")),
        phone=synthetic_phone(rng),
        email=synthetic_email(rng, name),
        address=rng.choice(ADDRESSES),
    )


def _context(rng: random.Random) -> _Context:
    case = rng.choice(CASES)
    today = date(2026, 1, 1) + timedelta(days=rng.randint(0, 364))
    admission = today - timedelta(days=rng.randint(1, 10))
    return _Context(
        patient=make_patient(rng),
        case=case,
        rng=rng,
        today=today,
        admission=admission,
        discharge=today,
        control=today + timedelta(days=rng.randint(7, 30)),
        time=f"{rng.randint(6, 22):02d}:{rng.choice(('00', '15', '30', '45'))}",
    )


def _fmt_date(value: date) -> str:
    return value.strftime("%d/%m/%Y")


def _with_unit(value: str, field: FieldSpec) -> str:
    if field.unit and not value.endswith(field.unit):
        return f"{value} {field.unit}"
    return value


def _thousands(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _jitter(value: float, rng: random.Random) -> float:
    return value * rng.uniform(0.97, 1.03)


def _lab_value(role: str, profile: str, rng: random.Random, field: FieldSpec) -> str:
    values = LAB_PROFILES.get(profile, LAB_PROFILES["normal"])
    raw = _jitter(float(values[role]), rng)
    if role in _THOUSANDS_LABS:
        rendered = _thousands(int(round(raw)))
    elif role in _DECIMAL_LABS:
        rendered = f"{raw:.1f}"
    else:
        rendered = str(int(round(raw)))
    return _with_unit(rendered, field)


def _vital_value(role: str, ctx: _Context, field: FieldSpec) -> str:
    key = role.split("_", 1)[1] if role.startswith("vital_") else role
    override = ctx.case.vitals.get(key)
    if override:
        return _with_unit(override, field)
    rng = ctx.rng
    if role == "vital_pressure":
        return f"{rng.randint(110, 138)}/{rng.randint(68, 88)} mmHg"
    if role == "vital_heart_rate":
        return _with_unit(str(rng.randint(62, 96)), field)
    if role == "vital_temperature":
        return _with_unit(f"{rng.uniform(36.2, 37.1):.1f}", field)
    if role == "vital_saturation":
        return _with_unit(str(rng.randint(95, 99)), field)
    if role == "vital_respiratory_rate":
        return _with_unit(str(rng.randint(13, 20)), field)
    if role == "weight":
        return _with_unit(f"{rng.uniform(55, 95):.1f}", field)
    if role == "height":
        return _with_unit(str(rng.randint(150, 190)), field)
    if role == "fluid_balance":
        sign = rng.choice(("positivo", "negativo"))
        return f"balance hídrico {sign} de {rng.choice((200, 300, 400, 500))} ml"
    return _with_unit(str(rng.randint(1, 100)), field)


def _text_value(role: str, ctx: _Context) -> str:
    case = ctx.case
    mapping = {
        "chief_complaint": case.symptom,
        "symptom": case.symptom,
        "history": case.history,
        "allergy": case.allergy,
        "physical_exam": case.physical_exam,
        "diagnosis": case.diagnosis,
        "secondary_diagnosis": case.secondary,
        "plan": case.plan,
        "evolution": case.evolution,
        "recommendation": case.recommendation,
        "summary": case.summary,
        "indication": case.indication,
        "reason": case.reason,
        "observation": case.observation,
        "institution": ctx.rng.choice(INSTITUTIONS),
        "service": ctx.rng.choice(SERVICES),
        "clinician": ctx.rng.choice(DOCTORS),
        "nurse": ctx.rng.choice(NURSES),
        "patient_name": ctx.patient.name,
        "patient_id": ctx.patient.record_id,
        "patient_phone": ctx.patient.phone,
        "patient_address": ctx.patient.address,
        "bed": f"{ctx.rng.randint(1, 4)}-{ctx.rng.randint(1, 20):02d}",
        "shift": ctx.rng.choice(("mañana", "tarde", "noche")),
        "time": ctx.time,
        "date": _fmt_date(ctx.today),
        "datetime": f"{_fmt_date(ctx.today)} {ctx.time}",
        "admission_date": _fmt_date(ctx.admission),
        "discharge_date": _fmt_date(ctx.discharge),
        "sample_date": _fmt_date(ctx.today),
        "control_date": _fmt_date(ctx.control),
        "patient_age": str(ctx.patient.age),
        "patient_sex": ctx.patient.sex,
    }
    if role in mapping:
        return mapping[role]
    return ctx.rng.choice(GENERIC_PHRASES)


def _fallback(field: FieldSpec, ctx: _Context) -> str:
    rng = ctx.rng
    if field.type == "enum":
        return rng.choice(field.enum or ("no registrado",))
    if field.type == "integer":
        return _with_unit(str(rng.randint(1, 30)), field)
    if field.type == "decimal":
        return _with_unit(f"{rng.uniform(1, 20):.1f}", field)
    if field.type == "date":
        return _fmt_date(ctx.today)
    if field.type == "datetime":
        return f"{_fmt_date(ctx.today)} {ctx.time}"
    if field.type == "identifier":
        return synthetic_record_id(rng)
    return rng.choice(GENERIC_PHRASES)


class ValueProvider(Protocol):
    """Contrato mínimo: dado un template, devolver un valor por campo."""

    def values_for(self, template: TemplateSpec, rng: random.Random) -> dict[str, str]: ...


class DeterministicValueProvider:
    """Proveedor local, determinista y sin red."""

    def values_for(self, template: TemplateSpec, rng: random.Random) -> dict[str, str]:
        ctx = _context(rng)
        groups = self._groups(template, ctx)
        values: dict[str, str] = {}
        for field in template.fields:
            values[field.field_id] = self._value(field, ctx, groups)
        return values

    def _groups(self, template: TemplateSpec, ctx: _Context) -> dict[str, dict[str, str]]:
        groups: dict[str, dict[str, str]] = {}
        for group_id in sorted({field.group for field in template.fields if field.group}):
            medication = ctx.case.medication
            if group_id != "medicacion":
                alternatives = [
                    item for item in MEDICATIONS.values() if item.name != medication.name
                ]
                medication = ctx.rng.choice(alternatives)
            groups[group_id] = {
                "medication": medication.name,
                "presentation": medication.presentation,
                "dose": ctx.rng.choice(medication.doses),
                "route": ctx.rng.choice(medication.routes),
                "frequency": ctx.rng.choice(medication.frequencies),
                "duration": medication.duration,
                "quantity": str(ctx.rng.choice(medication.quantities)),
            }
        return groups

    def _value(self, field: FieldSpec, ctx: _Context, groups: dict[str, dict[str, str]]) -> str:
        role = field.role
        if role and field.group and field.group in groups:
            bundle = groups[field.group]
            if role in bundle:
                return bundle[role]

        if role:
            if role in LAB_UNITS:
                return _lab_value(role, ctx.case.lab_profile, ctx.rng, field)
            if role == "patient_age":
                return _with_unit(str(ctx.patient.age), field)
            if role.startswith("vital_") or role in {
                "weight",
                "height",
                "fluid_balance",
            }:
                return _vital_value(role, ctx, field)
            return _text_value(role, ctx)
        return _fallback(field, ctx)


class CallableValueProvider:
    """Proveedor opcional: delega en una función externa solo para valores.

    La función recibe el template y un `random.Random` y devuelve un diccionario
    `field_id -> str`. No puede aportar spans ni etiquetas; el renderizador los
    proyecta después. No se usa en CI ni en el pipeline por defecto.
    """

    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def values_for(self, template: TemplateSpec, rng: random.Random) -> dict[str, str]:
        raw = self._fn(template, rng)
        if not isinstance(raw, dict):
            raise ValueError("el proveedor externo debe devolver un diccionario")
        values: dict[str, str] = {}
        for field in template.fields:
            value = raw.get(field.field_id, "")
            if not isinstance(value, str):
                raise ValueError(f"valor no textual para '{field.field_id}'")
            values[field.field_id] = value
        return values
