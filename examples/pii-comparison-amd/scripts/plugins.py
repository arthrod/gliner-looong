"""
Plugin registry (labels, descriptions, normalizers) for the experiment harness.

You can:
- add new label sets
- override descriptions
- swap normalization strategies

The goal is to make experimenting cheap without rewriting scripts.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Callable, Optional

# -----------------------------
# Label sets
# -----------------------------

LABEL_SETS: Dict[str, List[str]] = {
    # Short-ish, high-value PII
    "pii_short": [
        "name",
        "middle_name",
        "surnames",
        "email",
        "phone",
        "street",
        "building_number",
        "neighborhood",
        "city_name",
        "state_abbr",
        "state",
        "cep",
        "cpf",
        "rg",
        "pis",
        "cnpj",
        "cei",
        "birthdate",
        "creditcard",
    ],
    # Long free-form attributes (your "entity values are long" regime)
    "pii_long": [
        "race_or_ethnicity",
        "religious_conviction",
        "political_opinion",
        "organization_affiliation",
        "medical_data",
        "sexual_data",
    ],
    # Everything
    "pii_all": [],  # filled in after definitions
}

LABEL_SETS["pii_all"] = sorted(set(LABEL_SETS["pii_short"] + LABEL_SETS["pii_long"]))

# -----------------------------
# Default label descriptions (GLiNER2 supports label->description dicts)
# -----------------------------

DEFAULT_DESCRIPTIONS: Dict[str, str] = {
    # short PII
    "name": "Given name or first name of a person (not surname).",
    "middle_name": "Middle name of a person.",
    "surnames": "Last name(s) or family name(s) of a person.",
    "email": "Email address.",
    "phone": "Telephone number (any common formatting).",
    "street": "Street name for a postal address.",
    "building_number": "Building / house number in an address.",
    "neighborhood": "Neighborhood, district, or locality within a city.",
    "city_name": "City name.",
    "state_abbr": "State/region abbreviation attached to a city (e.g., 'SP', 'RJ').",
    "state": "State or region name.",
    "cep": "Brazilian postal code (CEP).",
    "cpf": "Brazilian tax ID number (CPF).",
    "rg": "Brazilian identity number (RG).",
    "pis": "Brazilian PIS/PASEP number.",
    "cnpj": "Brazilian company registry number (CNPJ).",
    "cei": "Brazilian CEI identifier.",
    "birthdate": "Date of birth.",
    "creditcard": "Credit card number.",
    # long PII / sensitive attributes
    "race_or_ethnicity": "Race or ethnicity description (often a long phrase).",
    "religious_conviction": "Religious belief or conviction (often a sentence/paragraph).",
    "political_opinion": "Political opinions, alignment, or affiliation (often long free-form).",
    "organization_affiliation": "Membership/affiliation with organizations, unions, parties, etc. (often long free-form).",
    "medical_data": "Medical history, diagnosis, prescriptions, or health information (often long).",
    "sexual_data": "Sexual orientation/behavioral information or related sensitive content (often long).",
}

# -----------------------------
# Normalization
# -----------------------------

def _strip_accents(s: str) -> str:
    # Unicode NFKD decomposes characters; remove combining marks.
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


def normalize_text_basic(s: str) -> str:
    """
    Conservative normalization: whitespace + casefold.
    """
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s.casefold()


def normalize_text_aggressive(s: str) -> str:
    """
    More aggressive: remove accents, collapse whitespace, drop most punctuation.
    Useful for fuzzy matching / diagnostics.
    """
    s = _strip_accents(s)
    s = s.strip().casefold()
    s = re.sub(r"\s+", " ", s)
    # keep digits/letters and spaces, replace everything else with space
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


NORMALIZERS: Dict[str, Callable[[str], str]] = {
    "basic": normalize_text_basic,
    "aggressive": normalize_text_aggressive,
}

# -----------------------------
# Label name normalization from dataset keys
# -----------------------------

_KEY_MAP = {
    # dataset uses uppercase keys for some fields
    "MEDICAL_DATA": "medical_data",
    "SEXUAL_DATA": "sexual_data",
    "RACE_OR_ETHNICITY": "race_or_ethnicity",
    "RELIGIOUS_CONVICTION": "religious_conviction",
    "POLITICAL_OPINION": "political_opinion",
    "ORGANIZATION_AFFILIATION": "organization_affiliation",
    "BIRTHDATE": "birthdate",
    "CREDITCARD": "creditcard",
    # allow synonyms (just in case)
    "credit_card": "creditcard",
    "credit_card_number": "creditcard",
    "city_uf": "state_abbr",
}


def normalize_label_key(k: str) -> str:
    k = k.strip()
    if k in _KEY_MAP:
        return _KEY_MAP[k]
    # normalize to snake-ish
    k2 = k.strip().lower()
    return _KEY_MAP.get(k2, k2)


def get_labels(label_set: str, extra_labels: Optional[List[str]] = None) -> List[str]:
    if label_set not in LABEL_SETS:
        raise KeyError(f"Unknown label_set={label_set}. Available: {sorted(LABEL_SETS)}")
    labels = list(LABEL_SETS[label_set])
    if extra_labels:
        labels = sorted(set(labels + list(extra_labels)))
    return labels


def get_descriptions(
    labels: List[str],
    include_descriptions: bool,
    override: Optional[Dict[str, str]] = None,
):
    """
    Returns:
      - if include_descriptions: dict[label] = description
      - else: list[label]
    """
    if not include_descriptions:
        return labels
    d = {}
    for lab in labels:
        d[lab] = DEFAULT_DESCRIPTIONS.get(lab, f"Entity of type '{lab}'.")
    if override:
        d.update(override)
    return d
