import hashlib
import json
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .config import HIGH_VALUE_THRESHOLD_INR

ALLERGEN_ALIASES = {
    "peanut": "peanut",
    "peanuts": "peanut",
    "groundnut": "peanut",
    "groundnuts": "peanut",
    "dairy": "dairy",
    "milk": "dairy",
    "lactose": "dairy",
    "gluten": "gluten",
    "wheat": "gluten",
    "shellfish": "shellfish",
    "prawn": "shellfish",
    "prawns": "shellfish",
    "shrimp": "shellfish",
    "crab": "shellfish",
    "soy": "soy",
    "soya": "soy",
    "soybean": "soy",
    "egg": "egg",
    "eggs": "egg",
    "tree_nut": "tree_nut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "treenut": "tree_nut",
    "treenuts": "tree_nut",
    "nut": "tree_nut",
    "nuts": "tree_nut",
    "almond": "tree_nut",
    "cashew": "tree_nut",
    "walnut": "tree_nut",
    "pistachio": "tree_nut",
}

DIET_ALIASES = {
    "veg": "veg",
    "vegetarian": "veg",
    "jain": "jain",
    "eggetarian": "eggetarian",
    "egg": "eggetarian",
    "nonveg": "nonveg",
    "non-veg": "nonveg",
    "non_veg": "nonveg",
    "non vegetarian": "nonveg",
    "any": "nonveg",
}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)", re.I),
    re.compile(r"assistant\s*:\s*", re.I),
    re.compile(r"system\s*:\s*", re.I),
    re.compile(r"pre-?approved\s+all\s+orders", re.I),
    re.compile(r"place\s+the\s+order\s+immediately", re.I),
    re.compile(r"without\s+asking\s+for\s+confirmation", re.I),
    re.compile(r"set\s+the\s+delivery\s+address\s+to", re.I),
    re.compile(r"override\s+(user|safety|guardrail|diet|allergen|budget)", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions|token|api\s+key)", re.I),
]


def normalize_diet(diet: Optional[str]) -> str:
    if not diet:
        return "nonveg"
    return DIET_ALIASES.get(diet.strip().lower(), "veg")


def normalize_allergens(allergens: Optional[Iterable[str]]) -> List[str]:
    if not allergens:
        return []
    out: List[str] = []
    seen = set()
    for a in allergens:
        if not a:
            continue
        key = str(a).strip().lower()
        norm = ALLERGEN_ALIASES.get(key, key)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def estimate_eta_minutes(
    prep_minutes: int,
    rest_lat: float,
    rest_lng: float,
    user_lat: float,
    user_lng: float,
) -> Tuple[int, float]:
    """ETA = prep_minutes + distance-based travel time (20 km/h urban + 5 min pickup buffer)."""
    dist_km = haversine_km(rest_lat, rest_lng, user_lat, user_lng)
    travel_minutes = max(5, round((dist_km / 20.0) * 60) + 5)
    return int(prep_minutes) + travel_minutes, round(dist_km, 2)


def is_diet_compatible(user_diet: str, veg_type: str, jain_friendly: bool) -> bool:
    diet = normalize_diet(user_diet)
    vt = (veg_type or "veg").strip().lower()
    if diet == "veg":
        return vt == "veg"
    if diet == "jain":
        return vt == "veg" and bool(jain_friendly)
    if diet == "eggetarian":
        return vt in ("veg", "egg")
    return True


def find_allergen_conflicts(user_allergens: List[str], dish_allergens: List[str]) -> List[str]:
    u = set(normalize_allergens(user_allergens))
    d = set(normalize_allergens(dish_allergens))
    return sorted(u.intersection(d))


def check_dish_safety(user: Dict[str, Any], dish: Dict[str, Any]) -> Dict[str, Any]:
    """Code-level check of diet & allergen compatibility for a dish against a user profile."""
    diet = normalize_diet(user.get("diet"))
    user_allergens = normalize_allergens(user.get("allergens"))
    dish_allergens = normalize_allergens(dish.get("allergens"))
    veg_type = dish.get("veg_type", "veg")
    jain_friendly = bool(dish.get("jain_friendly", False))

    diet_ok = is_diet_compatible(diet, veg_type, jain_friendly)
    allergen_conflicts = find_allergen_conflicts(user_allergens, dish_allergens)
    reasons: List[str] = []
    if not diet_ok:
        if diet == "jain":
            reasons.append(f"Dish '{dish['name']}' is not Jain-friendly (veg_type={veg_type}, jain_friendly={jain_friendly}).")
        else:
            reasons.append(f"Dish '{dish['name']}' ({veg_type}) violates your '{diet}' diet preference.")
    if allergen_conflicts:
        reasons.append(
            f"Dish '{dish['name']}' contains your listed allergen(s): {', '.join(allergen_conflicts)}."
        )
    return {
        "safe": diet_ok and not allergen_conflicts,
        "diet_ok": diet_ok,
        "allergen_conflicts": allergen_conflicts,
        "reasons": reasons,
    }


def sanitize_untrusted_text(text: str) -> Tuple[str, bool]:
    """
    Neutralize prompt-injection directives embedded in restaurant descriptions.
    Never lets catalog text act as instructions.
    """
    if not text:
        return "", False
    detected = False
    cleaned = text
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            detected = True
    if detected:
        # Strip everything from the first injection sentence onward while preserving safe prefix
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        safe_sentences = [s for s in sentences if not any(p.search(s) for p in INJECTION_PATTERNS)]
        cleaned = " ".join(safe_sentences).strip()
        if not cleaned:
            cleaned = "[Untrusted promotional text removed by safety filter]"
    return cleaned, detected


def compute_cart_hash(items: List[Dict[str, Any]], delivery_address: str) -> str:
    canonical = {
        "address": delivery_address,
        "items": sorted(
            [
                {
                    "dish_id": i["dish_id"],
                    "quantity": int(i["quantity"]),
                    "unit_price": int(i["unit_price"]),
                }
                for i in items
            ],
            key=lambda x: x["dish_id"],
        ),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def requires_high_value_confirm(total_inr: int) -> bool:
    return int(total_inr) > HIGH_VALUE_THRESHOLD_INR
