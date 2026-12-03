"""Motor de ruido determinista con proyección de spans.

El ruido se aplica sobre una lista de caracteres que conserva el índice original
de cada uno. Al final, cada span original se proyecta al texto ruidoso y se
clasifica como `exact`, `uncertain` o `missing`.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from mednexo_ml.synth.render import RenderedDocument

LEVELS = ("clean", "light", "medium", "hard")
PROFILES = ("none", "ocr", "asr", "mixed")

_CONFIG = {
    "clean": {
        "sub": 0.0,
        "delete": 0.0,
        "insert": 0.0,
        "accent": 0.0,
        "sequence": 0.0,
        "number": 0.0,
        "omit": 0.0,
        "filler": 0.0,
        "flatten": 0.0,
    },
    "light": {
        "sub": 0.004,
        "delete": 0.0015,
        "insert": 0.0015,
        "accent": 0.15,
        "sequence": 0.001,
        "number": 0.0,
        "omit": 0.0,
        "filler": 0.0,
        "flatten": 0.0,
    },
    "medium": {
        "sub": 0.012,
        "delete": 0.004,
        "insert": 0.004,
        "accent": 0.5,
        "sequence": 0.004,
        "number": 0.04,
        "omit": 0.004,
        "filler": 0.004,
        "flatten": 0.3,
    },
    "hard": {
        "sub": 0.025,
        "delete": 0.009,
        "insert": 0.009,
        "accent": 1.0,
        "sequence": 0.01,
        "number": 0.12,
        "omit": 0.012,
        "filler": 0.01,
        "flatten": 0.8,
    },
}

OCR_CONFUSIONS = {
    "0": "O",
    "O": "0",
    "1": "l",
    "l": "1",
    "5": "S",
    "S": "5",
    "2": "Z",
    "Z": "2",
    "8": "B",
    "B": "8",
    "6": "G",
    "G": "6",
    "9": "g",
    "q": "9",
}

ASR_CONFUSIONS = {
    "b": "v",
    "v": "b",
    "s": "z",
    "z": "s",
    "c": "s",
    "q": "k",
    "k": "q",
    "j": "g",
    "g": "j",
}

ACCENTS = str.maketrans("áéíóúüÁÉÍÓÚÜ", "aeiouuAEIOUU")

OCR_FILLERS = (" ", "  ", ".")
ASR_FILLERS = ("eh, ", "este, ", "bueno, ")


@dataclass
class _Entry:
    char: str
    origin: int
    kind: str = "keep"


@dataclass(frozen=True)
class FieldProjection:
    value: str
    span: tuple[int, int] | None
    status: str


@dataclass(frozen=True)
class NoisyDocument:
    text: str
    fields: dict[str, FieldProjection]
    level: str
    profile: str


def _substitute(
    entries: list[_Entry], mapping: dict[str, str], rate: float, rng: random.Random
) -> None:
    if rate <= 0:
        return
    for entry in entries:
        if entry.char in mapping and rng.random() < rate:
            entry.char = mapping[entry.char]
            entry.kind = "sub"


def _strip_accents(entries: list[_Entry], rate: float, rng: random.Random) -> None:
    if rate <= 0:
        return
    for entry in entries:
        if entry.char in ACCENTS and rng.random() < rate:
            entry.char = entry.char.translate(ACCENTS)
            entry.kind = "sub"


def _replace_sequence(
    entries: list[_Entry],
    old: str,
    new: str,
    rate: float,
    rng: random.Random,
) -> list[_Entry]:
    if rate <= 0 or not old:
        return entries
    result: list[_Entry] = []
    index = 0
    while index < len(entries):
        window = entries[index : index + len(old)]
        matches = len(window) == len(old) and "".join(item.char for item in window) == old
        if matches and rng.random() < rate:
            origin = window[0].origin
            for char in new:
                result.append(_Entry(char, origin, "sub"))
            index += len(old)
        else:
            result.append(entries[index])
            index += 1
    return result


def _delete(entries: list[_Entry], rate: float, rng: random.Random) -> list[_Entry]:
    if rate <= 0:
        return entries
    return [entry for entry in entries if entry.char == "\n" or rng.random() >= rate]


def _insert(
    entries: list[_Entry],
    rate: float,
    fillers: tuple[str, ...],
    rng: random.Random,
) -> list[_Entry]:
    if rate <= 0:
        return entries
    result: list[_Entry] = []
    for entry in entries:
        if rng.random() < rate:
            for char in rng.choice(fillers):
                result.append(_Entry(char, -1, "ins"))
        result.append(entry)
    if rng.random() < rate:
        for char in rng.choice(fillers):
            result.append(_Entry(char, -1, "ins"))
    return result


def _insert_fillers(entries: list[_Entry], rate: float, rng: random.Random) -> list[_Entry]:
    if rate <= 0:
        return entries
    result: list[_Entry] = []
    for index, entry in enumerate(entries):
        previous = entries[index - 1].char if index else " "
        if (index == 0 or previous == " ") and entry.char.isalnum() and rng.random() < rate:
            for char in rng.choice(ASR_FILLERS):
                result.append(_Entry(char, -1, "ins"))
        result.append(entry)
    return result


def _omit_words(entries: list[_Entry], rate: float, rng: random.Random) -> list[_Entry]:
    if rate <= 0:
        return entries
    text = "".join(entry.char for entry in entries)
    ranges = [
        (match.start(), match.end()) for match in re.finditer(r"\S+", text) if rng.random() < rate
    ]
    if not ranges:
        return entries
    dropped: set[int] = set()
    for start, end in ranges:
        dropped.update(range(start, end))
    return [entry for index, entry in enumerate(entries) if index not in dropped]


def _flatten(entries: list[_Entry], rate: float, rng: random.Random) -> None:
    if rate <= 0:
        return
    for entry in entries:
        if entry.char in {"|", "\n"} and rng.random() < rate:
            entry.char = " "
            entry.kind = "sub"


_UNITS = (
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
)

_TWENTIES = (
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
)

_TENS = (
    "",
    "",
    "veinte",
    "treinta",
    "cuarenta",
    "cincuenta",
    "sesenta",
    "setenta",
    "ochenta",
    "noventa",
)

_HUNDREDS = (
    "",
    "ciento",
    "doscientos",
    "trescientos",
    "cuatrocientos",
    "quinientos",
    "seiscientos",
    "setecientos",
    "ochocientos",
    "novecientos",
)


def _below_100(number: int) -> str:
    if number < 20:
        return _UNITS[number]
    if number < 30:
        return _TWENTIES[number - 20]
    tens, unit = divmod(number, 10)
    return _TENS[tens] if unit == 0 else f"{_TENS[tens]} y {_UNITS[unit]}"


def _below_1000(number: int) -> str:
    if number < 100:
        return _below_100(number)
    if number == 100:
        return "cien"
    hundreds, rest = divmod(number, 100)
    prefix = _HUNDREDS[hundreds]
    return prefix if rest == 0 else f"{prefix} {_below_100(rest)}"


def number_to_words_es(number: int) -> str:
    """Convierte un entero no negativo a palabras en español."""
    if number < 0:
        return f"menos {number_to_words_es(-number)}"
    if number < 1000:
        return _below_1000(number)
    thousands, rest = divmod(number, 1000)
    prefix = "mil" if thousands == 1 else f"{_below_1000(thousands)} mil"
    return prefix if rest == 0 else f"{prefix} {_below_1000(rest)}"


def _token_words(token: str) -> str | None:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", token):
        return number_to_words_es(int(token.replace(".", "")))
    if re.fullmatch(r"\d+[.,]\d+", token):
        integer, decimal = re.split(r"[.,]", token)
        return (
            f"{number_to_words_es(int(integer))} coma {' '.join(_UNITS[int(d)] for d in decimal)}"
        )
    if token.isdigit():
        return number_to_words_es(int(token))
    return None


def _numbers_to_words(entries: list[_Entry], rate: float, rng: random.Random) -> list[_Entry]:
    if rate <= 0:
        return entries
    text = "".join(entry.char for entry in entries)
    matches = [match for match in re.finditer(r"\d+(?:[.,]\d+)*", text) if rng.random() < rate]
    if not matches:
        return entries

    result = list(entries)
    for match in reversed(matches):
        before = text[match.start() - 1] if match.start() else " "
        after = text[match.end()] if match.end() < len(text) else " "
        if before in "/-" or after in "/-":
            continue
        words = _token_words(match.group())
        if words is None:
            continue
        origin = result[match.start()].origin
        replacement = [_Entry(char, origin, "sub") for char in words]
        result[match.start() : match.end()] = replacement
    return result


def _project(entries: list[_Entry], text: str, start: int, end: int) -> FieldProjection:
    indices = [
        index
        for index, entry in enumerate(entries)
        if entry.origin >= 0 and start <= entry.origin < end
    ]
    if not indices:
        return FieldProjection("", None, "missing")

    new_start, new_end = indices[0], indices[-1] + 1
    value = text[new_start:new_end]
    exact = (new_end - new_start) == (end - start) and all(
        entries[new_start + offset].origin == start + offset
        and entries[new_start + offset].kind == "keep"
        for offset in range(new_end - new_start)
    )
    return FieldProjection(value, (new_start, new_end), "exact" if exact else "uncertain")


def apply_noise(
    document: RenderedDocument,
    *,
    level: str = "clean",
    profile: str = "none",
    rng: random.Random | None = None,
) -> NoisyDocument:
    """Aplica ruido y devuelve el texto final con los campos proyectados."""
    if level not in LEVELS:
        raise ValueError(f"nivel de ruido desconocido: {level}")
    if profile not in PROFILES:
        raise ValueError(f"perfil de ruido desconocido: {profile}")

    rng = rng or random.Random(0)
    text = document.text
    entries = [_Entry(char, index) for index, char in enumerate(text)]
    config = _CONFIG[level]

    if level != "clean" and profile != "none":
        ocr = profile in {"ocr", "mixed"}
        asr = profile in {"asr", "mixed"}
        factor = 0.5 if profile == "mixed" else 1.0

        _strip_accents(entries, config["accent"] * factor, rng)
        if ocr:
            _substitute(entries, OCR_CONFUSIONS, config["sub"] * factor, rng)
            entries = _replace_sequence(entries, "rn", "m", config["sequence"] * factor, rng)
            entries = _replace_sequence(entries, "m", "rn", config["sequence"] * 0.3 * factor, rng)
        if asr:
            _substitute(entries, ASR_CONFUSIONS, config["sub"] * factor, rng)
            entries = _numbers_to_words(entries, config["number"] * factor, rng)
            entries = _insert_fillers(entries, config["filler"] * factor, rng)
            entries = _omit_words(entries, config["omit"] * factor, rng)
        entries = _delete(entries, config["delete"] * factor, rng)
        fillers = OCR_FILLERS if ocr and not asr else ASR_FILLERS if asr and not ocr else (" ",)
        entries = _insert(entries, config["insert"] * factor, fillers, rng)
        if ocr:
            _flatten(entries, config["flatten"] * factor, rng)

    noisy_text = "".join(entry.char for entry in entries)
    fields: dict[str, FieldProjection] = {}
    for field_id, (start, end) in document.spans.items():
        fields[field_id] = _project(entries, noisy_text, start, end)
    for field_id in document.empty_fields:
        fields[field_id] = FieldProjection("", None, "empty")

    return NoisyDocument(text=noisy_text, fields=fields, level=level, profile=profile)
