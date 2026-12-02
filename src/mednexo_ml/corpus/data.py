"""Datos sintéticos compartidos por el generador de corpus.

Todo es determinista con semilla y completamente ficticio: no hay PHI real en
este repositorio ni en los corpus que se generan a partir de él.
"""

from __future__ import annotations

import random

FIRST_NAMES = [
    "María",
    "Ana",
    "Carla",
    "José",
    "Luis",
    "Pedro",
    "Rosa",
    "Elena",
    "Miguel",
    "Daniela",
    "Andrés",
    "Gabriela",
    "Jorge",
    "Valentina",
    "Ricardo",
    "Beatriz",
    "Fernando",
    "Lucía",
    "Alberto",
    "Camila",
]

LAST_NAMES = [
    "González",
    "Pérez",
    "Rodríguez",
    "Méndez",
    "Fernández",
    "Rojas",
    "Martínez",
    "Hernández",
    "Silva",
    "Vargas",
    "Castillo",
    "Ramos",
    "Torres",
    "Ramírez",
    "Blanco",
    "Mendoza",
    "Ochoa",
    "Salazar",
]

LABS = [
    "LABORATORIO CLÍNICO SANTA ROSA",
    "LABORATORIO CENTRAL DE CARACAS",
    "CLÍNICA METROPOLITANA, UNIDAD DE LABORATORIO",
    "HOSPITAL UNIVERSITARIO DE CARACAS",
    "CENTRO MÉDICO LOS CHAGUARAMOS",
]

ADDRESSES = [
    "Urb. Los Chaguaramos, Av. Principal, Res. Los Pinos, piso 3",
    "Av. Libertador, Edificio Centro Plaza, piso 12, oficina B",
    "Calle Real de Sabana Grande, Quinta Ana María, piso 2",
    "Urb. La Trinidad, Calle 4, Res. Villa Clara, apto 5-B",
    "Sector El Paraíso, Av. Sucre, C.C. Los Cedros, local 14",
]

DOCTORS = [
    "Dr. Juan Rodríguez",
    "Dra. Carla Méndez",
    "Dr. José Antonio Fernández",
    "Dra. Ana Rojas",
    "Dr. Luis Salazar",
]

ANALYTES = [
    ("Hemoglobina", "12.5", "g/dL", "12.0 - 16.0"),
    ("Hematocrito", "38.2", "%", "36 - 46"),
    ("Leucocitos", "7.800", "/mm3", "4.000 - 11.000"),
    ("Plaquetas", "245.000", "/mm3", "150.000 - 450.000"),
    ("Glicemia en ayunas", "92", "mg/dL", "70 - 100"),
    ("Creatinina", "1.1", "mg/dL", "0.6 - 1.2"),
    ("Urea", "32", "mg/dL", "15 - 45"),
    ("Sodio", "138", "mEq/L", "135 - 145"),
    ("Potasio", "4.2", "mEq/L", "3.5 - 5.1"),
    ("Cloro", "101", "mEq/L", "98 - 107"),
    ("Colesterol total", "185", "mg/dL", "< 200"),
    ("LDL", "110", "mg/dL", "< 130"),
    ("HDL", "48", "mg/dL", "> 40"),
    ("Triglicéridos", "140", "mg/dL", "< 150"),
    ("TGO (AST)", "24", "U/L", "5 - 40"),
    ("TGP (ALT)", "28", "U/L", "5 - 41"),
    ("Bilirrubina total", "0.8", "mg/dL", "0.2 - 1.2"),
    ("TSH", "2.4", "mUI/L", "0.4 - 4.0"),
    ("HbA1c", "5.6", "%", "4.0 - 5.7"),
    ("PCR", "3.2", "mg/L", "< 5"),
]

SYMPTOMS = [
    "cefalea de tres días de evolución",
    "dolor abdominal en fosa ilíaca derecha",
    "disnea de esfuerzo progresiva",
    "fiebre intermitente y tos seca",
    "mareos y palpitaciones",
]

DRUGS = [
    ("losartán", "50 mg cada 12 horas"),
    ("metformina", "850 mg cada 12 horas"),
    ("omeprazol", "20 mg en ayunas"),
    ("acetaminofén", "500 mg cada 8 horas"),
    ("ibuprofeno", "400 mg cada 8 horas"),
]

DISEASES = ["hipertensión arterial", "diabetes mellitus tipo 2", "asma bronquial", "hipotiroidismo"]


def name(rng: random.Random) -> str:
    first = rng.choice(FIRST_NAMES)
    last = f"{rng.choice(LAST_NAMES)} {rng.choice(LAST_NAMES)}"
    return f"{first} {last}"


def cedula(rng: random.Random) -> str:
    digits = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(rng.choice([7, 8]) - 1)]
    body = "".join(map(str, digits))
    return f"{rng.choice('VE')}-{body[:2]}.{body[2:5]}.{body[5:]}"


def phone(rng: random.Random) -> str:
    return f"04{rng.randint(12, 26)}-{rng.randint(100, 999)}.{rng.randint(10, 99)}.{rng.randint(10, 99)}"


def email(rng: random.Random, full_name: str) -> str:
    local = full_name.lower().replace(" ", ".").translate(str.maketrans("áéíóúñ", "aeioun"))
    domain = rng.choice(["correo.com", "gmail.com", "outlook.es", "example.org"])
    return f"{local}@{domain}"


def rif(rng: random.Random) -> str:
    return f"J-{rng.randint(10000000, 39999999)}-{rng.randint(0, 9)}"


def date(rng: random.Random) -> str:
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2023, 2026)}"
