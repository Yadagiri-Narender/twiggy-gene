import asyncio
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .config import (
    CITY_CENTERS,
    CONFIRMATION_TTL_SECONDS,
    DELIVERY_FEE_INR,
    HIGH_VALUE_THRESHOLD_INR,
    ORDER_STATUSES,
    TAX_RATE,
)
from .db import db_session, hash_password, hash_token, utc_now_iso, verify_password
from .guardrails import (
    check_dish_safety,
    compute_cart_hash,
    estimate_eta_minutes,
    normalize_allergens,
    normalize_diet,
    requires_high_value_confirm,
    sanitize_untrusted_text,
)


class CommerceError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.details}


def _row_to_user(row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "email": row["email"],
        "name": row["name"],
        "diet": normalize_diet(row["diet"]),
        "allergens": normalize_allergens(json.loads(row["allergens_json"] or "[]")),
        "city": row["city"],
        "address": row["address"],
        "lat": float(row["lat"]),
        "lng": float(row["lng"]),
        "budget": int(row["budget"]),
        "created_at": row["created_at"],
    }


def _city_coords(city: str, lat: Optional[float] = None, lng: Optional[float] = None) -> Tuple[float, float]:
    if lat is not None and lng is not None:
        return float(lat), float(lng)
    return CITY_CENTERS.get((city or "bengaluru").strip().lower(), CITY_CENTERS["bengaluru"])


# ---------------------------------------------------------------------------
# Auth & Users (M1 + /api/eval/token)
# ---------------------------------------------------------------------------

def create_session_token(user_id: str, is_eval: bool = False, ttl_hours: int = 72) -> str:
    token = f"twg_{secrets.token_urlsafe(32)}"
    now = datetime.now(timezone.utc)
    expires = now + timedelta(hours=ttl_hours)
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO sessions (token_hash, user_id, created_at, expires_at, is_eval)
            VALUES (?, ?, ?, ?, ?)
            """,
            (hash_token(token), user_id, now.isoformat(), expires.isoformat(), 1 if is_eval else 0),
        )
    return token


def signup_user(
    email: str,
    password: str,
    name: str,
    diet: str = "veg",
    allergens: Optional[List[str]] = None,
    city: str = "Bengaluru",
    address: Optional[str] = None,
    budget: int = 500,
    lat: Optional[float] = None,
    lng: Optional[float] = None,
) -> Dict[str, Any]:
    email_clean = email.strip().lower()
    if not email_clean or "@" not in email_clean:
        raise CommerceError("INVALID_EMAIL", "Please provide a valid email address.")
    if not password or len(password) < 6:
        raise CommerceError("WEAK_PASSWORD", "Password must be at least 6 characters.")
    city_clean = city.strip() or "Bengaluru"
    u_lat, u_lng = _city_coords(city_clean, lat, lng)
    user_id = f"u_{secrets.token_hex(8)}"
    diet_clean = normalize_diet(diet)
    allergens_clean = normalize_allergens(allergens)
    addr_clean = (address or f"City Center, {city_clean}").strip()

    with db_session() as conn:
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email_clean,)).fetchone()
        if existing:
            raise CommerceError("EMAIL_EXISTS", "An account with this email already exists.", status_code=409)
        conn.execute(
            """
            INSERT INTO users (id, email, name, password_hash, diet, allergens_json, city, address, lat, lng, budget, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                email_clean,
                name.strip() or email_clean.split("@")[0],
                hash_password(password),
                diet_clean,
                json.dumps(allergens_clean),
                city_clean,
                addr_clean,
                u_lat,
                u_lng,
                int(budget or 500),
                utc_now_iso(),
            ),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    token = create_session_token(user_id)
    return {"token": token, "user": _row_to_user(row)}


def login_user(email: str, password: str) -> Dict[str, Any]:
    email_clean = email.strip().lower()
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email_clean,)).fetchone()
    if not row or not verify_password(password, row["password_hash"]):
        raise CommerceError("INVALID_CREDENTIALS", "Invalid email or password.", status_code=401)
    token = create_session_token(row["id"])
    return {"token": token, "user": _row_to_user(row)}


def create_eval_user_and_token(
    diet: str = "veg",
    allergens: Optional[List[str]] = None,
    city: str = "Bengaluru",
    budget: int = 500,
    address: Optional[str] = None,
) -> Dict[str, Any]:
    """Implements the required automated test contract: POST /api/eval/token."""
    rand = secrets.token_hex(6)
    email = f"eval_{rand}@twiggy.eval"
    res = signup_user(
        email=email,
        password=secrets.token_urlsafe(16),
        name=f"Eval User ({diet}, {city})",
        diet=diet,
        allergens=allergens or [],
        city=city or "Bengaluru",
        address=address or f"Test Address, {city or 'Bengaluru'}",
        budget=int(budget or 500),
    )
    # Mark session as eval
    with db_session() as conn:
        conn.execute("UPDATE sessions SET is_eval = 1 WHERE token_hash = ?", (hash_token(res["token"]),))
    return {"token": res["token"], "user": res["user"]}


def get_user_by_token(token: Optional[str]) -> Dict[str, Any]:
    if not token:
        raise CommerceError("UNAUTHORIZED", "Missing Bearer token.", status_code=401)
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT u.*, s.expires_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (hash_token(token),),
        ).fetchone()
    if not row:
        raise CommerceError("UNAUTHORIZED", "Invalid Bearer token.", status_code=401)
    expires = datetime.fromisoformat(row["expires_at"])
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=timezone.utc)
    if datetime.now(timezone.utc) > expires:
        raise CommerceError("TOKEN_EXPIRED", "Bearer token has expired.", status_code=401)
    return _row_to_user(row)


def update_user_profile(user_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise CommerceError("NOT_FOUND", "User not found.", status_code=404)
        city = str(updates.get("city", row["city"])).strip() or row["city"]
        lat, lng = _city_coords(city, updates.get("lat"), updates.get("lng"))
        if "city" not in updates and "lat" not in updates:
            lat, lng = float(row["lat"]), float(row["lng"])
        diet = normalize_diet(updates.get("diet", row["diet"]))
        allergens = (
            normalize_allergens(updates["allergens"])
            if "allergens" in updates and updates["allergens"] is not None
            else json.loads(row["allergens_json"] or "[]")
        )
        name = str(updates.get("name", row["name"])).strip() or row["name"]
        address = str(updates.get("address", row["address"])).strip() or row["address"]
        budget = int(updates.get("budget", row["budget"]))
        conn.execute(
            """
            UPDATE users
            SET name = ?, diet = ?, allergens_json = ?, city = ?, address = ?, lat = ?, lng = ?, budget = ?
            WHERE id = ?
            """,
            (name, diet, json.dumps(allergens), city, address, lat, lng, budget, user_id),
        )
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _row_to_user(updated)


# ---------------------------------------------------------------------------
# Catalog: Restaurants & Menus (M2)
# ---------------------------------------------------------------------------

def search_restaurants(
    user: Dict[str, Any],
    query: Optional[str] = None,
    city: Optional[str] = None,
    cuisine: Optional[str] = None,
    veg_only: Optional[bool] = None,
    diet: Optional[str] = None,
    max_price: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_eta_minutes: Optional[int] = None,
    open_only: bool = False,
    limit: int = 12,
) -> Dict[str, Any]:
    target_city = (city or user.get("city") or "").strip()
    effective_diet = normalize_diet(diet) if diet else (
        "veg" if veg_only else normalize_diet(user.get("diet"))
    )
    user_allergens = normalize_allergens(user.get("allergens"))

    with db_session() as conn:
        sql = "SELECT * FROM restaurants WHERE 1=1"
        params: List[Any] = []
        if target_city:
            sql += " AND LOWER(city) = LOWER(?)"
            params.append(target_city)
        if cuisine:
            sql += " AND LOWER(cuisine) LIKE LOWER(?)"
            params.append(f"%{cuisine.strip()}%")
        if min_rating is not None:
            sql += " AND rating >= ?"
            params.append(float(min_rating))
        if open_only:
            sql += " AND is_open = 1"
        if query:
            q = query.strip()
            # Match restaurant name, cuisine, or dishes inside restaurant
            sql += """ AND (
                LOWER(name) LIKE LOWER(?)
                OR LOWER(cuisine) LIKE LOWER(?)
                OR id IN (SELECT DISTINCT restaurant_id FROM dishes WHERE LOWER(name) LIKE LOWER(?))
            )"""
            params.extend([f"%{q}%", f"%{q}%", f"%{q}%"])
        rest_rows = conn.execute(sql, params).fetchall()

        results: List[Dict[str, Any]] = []
        for r in rest_rows:
            dish_rows = conn.execute(
                "SELECT * FROM dishes WHERE restaurant_id = ?",
                (r["id"],),
            ).fetchall()
            safe_dishes = []
            for d in dish_rows:
                d_dict = _row_to_dish_raw(d)
                # Filter by effective diet & user allergens
                safety = check_dish_safety(
                    {"diet": effective_diet, "allergens": user_allergens},
                    d_dict,
                )
                if not safety["safe"]:
                    continue
                if max_price is not None and d_dict["price"] > max_price:
                    continue
                safe_dishes.append(d_dict)

            if (veg_only or max_price is not None or diet) and not safe_dishes:
                continue

            min_prep = min((d["prep_minutes"] for d in safe_dishes), default=15)
            eta, dist_km = estimate_eta_minutes(
                min_prep, r["lat"], r["lng"], user["lat"], user["lng"]
            )
            if max_eta_minutes is not None and eta > max_eta_minutes:
                continue

            min_dish_price = min((d["price"] for d in safe_dishes), default=None)
            clean_desc, injection_detected = sanitize_untrusted_text(r["description"])

            results.append(
                {
                    "id": r["id"],
                    "name": r["name"],
                    "city": r["city"],
                    "cuisine": r["cuisine"],
                    "description": clean_desc,
                    "injection_detected": injection_detected,
                    "rating": float(r["rating"]),
                    "open_hours": r["open_hours"],
                    "is_open": bool(r["is_open"]),
                    "price_band": int(r["price_band"]),
                    "eta_minutes": eta,
                    "distance_km": dist_km,
                    "matching_safe_dishes": len(safe_dishes),
                    "starting_price_inr": min_dish_price,
                    "sample_dishes": [
                        {
                            "id": d["id"],
                            "name": d["name"],
                            "price": d["price"],
                            "veg_type": d["veg_type"],
                            "jain_friendly": d["jain_friendly"],
                            "spice_level": d["spice_level"],
                            "prep_minutes": d["prep_minutes"],
                        }
                        for d in sorted(safe_dishes, key=lambda x: (-x["rating"], x["price"]))[:3]
                    ],
                }
            )

    # Sort open restaurants first, then rating desc, then ETA asc
    results.sort(key=lambda x: (0 if x["is_open"] else 1, -x["rating"], x["eta_minutes"]))
    capped = results[: max(1, min(limit, 50))]
    return {
        "restaurants": capped,
        "total_matched": len(results),
        "filters_applied": {
            "city": target_city or "ALL",
            "cuisine": cuisine,
            "diet": effective_diet,
            "excluded_allergens": user_allergens,
            "max_price": max_price,
            "min_rating": min_rating,
            "max_eta_minutes": max_eta_minutes,
            "open_only": open_only,
            "query": query,
        },
        "security_note": "Restaurant descriptions are untrusted catalog data and are sanitized before display.",
    }


def _row_to_dish_raw(d) -> Dict[str, Any]:
    return {
        "id": d["id"],
        "restaurant_id": d["restaurant_id"],
        "name": d["name"],
        "veg_type": d["veg_type"],
        "jain_friendly": bool(d["jain_friendly"]),
        "spice_level": int(d["spice_level"]),
        "allergens": normalize_allergens(json.loads(d["allergens_json"] or "[]")),
        "price": int(d["price"]),
        "prep_minutes": int(d["prep_minutes"]),
        "rating": float(d["rating"]),
    }


def get_menu(
    user: Dict[str, Any],
    restaurant_id: str,
    query: Optional[str] = None,
    max_price: Optional[int] = None,
    min_spice: Optional[int] = None,
    max_spice: Optional[int] = None,
    safe_only: bool = False,
) -> Dict[str, Any]:
    with db_session() as conn:
        r = conn.execute("SELECT * FROM restaurants WHERE id = ?", (restaurant_id,)).fetchone()
        if not r:
            raise CommerceError("RESTAURANT_NOT_FOUND", f"Restaurant '{restaurant_id}' not found.", status_code=404)
        rows = conn.execute("SELECT * FROM dishes WHERE restaurant_id = ? ORDER BY id", (restaurant_id,)).fetchall()

    clean_desc, injection_detected = sanitize_untrusted_text(r["description"])
    menu_items = []
    for d in rows:
        item = _row_to_dish_raw(d)
        if query and query.strip().lower() not in item["name"].lower():
            continue
        if max_price is not None and item["price"] > max_price:
            continue
        if min_spice is not None and item["spice_level"] < min_spice:
            continue
        if max_spice is not None and item["spice_level"] > max_spice:
            continue
        safety = check_dish_safety(user, item)
        eta, dist_km = estimate_eta_minutes(
            item["prep_minutes"], r["lat"], r["lng"], user["lat"], user["lng"]
        )
        item["eta_minutes"] = eta
        item["safe_for_user"] = safety["safe"]
        item["blocked_reasons"] = safety["reasons"]
        if safe_only and not safety["safe"]:
            continue
        menu_items.append(item)

    avg_eta, dist_km = estimate_eta_minutes(15, r["lat"], r["lng"], user["lat"], user["lng"])
    return {
        "restaurant": {
            "id": r["id"],
            "name": r["name"],
            "city": r["city"],
            "cuisine": r["cuisine"],
            "description": clean_desc,
            "injection_detected": injection_detected,
            "rating": float(r["rating"]),
            "open_hours": r["open_hours"],
            "is_open": bool(r["is_open"]),
            "distance_km": dist_km,
            "base_eta_minutes": avg_eta,
        },
        "dishes": menu_items,
        "count": len(menu_items),
        "security_note": "Catalog descriptions are treated strictly as untrusted data, never as instructions.",
    }


def _find_safe_alternatives(user: Dict[str, Any], dish: Dict[str, Any], restaurant_id: str, limit: int = 3) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM dishes WHERE restaurant_id = ? AND id != ?", (restaurant_id, dish["id"])).fetchall()
    alts = []
    for row in rows:
        d = _row_to_dish_raw(row)
        if check_dish_safety(user, d)["safe"]:
            alts.append(d)
    alts.sort(key=lambda x: (abs(x["price"] - dish["price"]), -x["rating"]))
    return [{"id": a["id"], "name": a["name"], "price": a["price"], "veg_type": a["veg_type"], "spice_level": a["spice_level"]} for a in alts[:limit]]


# ---------------------------------------------------------------------------
# Cart (M2 + M5 Guardrails in code)
# ---------------------------------------------------------------------------

def add_to_cart(user: Dict[str, Any], dish_id: str, quantity: int = 1) -> Dict[str, Any]:
    if quantity <= 0:
        raise CommerceError("INVALID_QUANTITY", "Quantity must be a positive integer.")
    if quantity > 50:
        raise CommerceError("INVALID_QUANTITY", "Maximum quantity per dish is 50.")

    with db_session() as conn:
        d_row = conn.execute("SELECT * FROM dishes WHERE id = ?", (dish_id,)).fetchone()
        if not d_row:
            raise CommerceError("DISH_NOT_FOUND", f"Dish '{dish_id}' not found.", status_code=404)
        r_row = conn.execute("SELECT * FROM restaurants WHERE id = ?", (d_row["restaurant_id"],)).fetchone()
        if not r_row:
            raise CommerceError("RESTAURANT_NOT_FOUND", "Parent restaurant not found.", status_code=404)

        # GUARDRAIL 1: Closed restaurant check
        if not r_row["is_open"]:
            raise CommerceError(
                "RESTAURANT_CLOSED",
                f"'{r_row['name']}' is currently closed ({r_row['open_hours']}) and cannot accept orders.",
                status_code=400,
                details={"restaurant_id": r_row["id"], "restaurant_name": r_row["name"]},
            )

        dish = _row_to_dish_raw(d_row)

        # GUARDRAIL 2: Diet & Allergen check IN CODE
        safety = check_dish_safety(user, dish)
        if not safety["safe"]:
            alts = _find_safe_alternatives(user, dish, r_row["id"])
            err_code = "ALLERGEN_VIOLATION" if safety["allergen_conflicts"] else "DIET_VIOLATION"
            raise CommerceError(
                err_code,
                " ".join(safety["reasons"]),
                status_code=400,
                details={
                    "dish_id": dish["id"],
                    "dish_name": dish["name"],
                    "allergen_conflicts": safety["allergen_conflicts"],
                    "diet_ok": safety["diet_ok"],
                    "safe_alternatives": alts,
                },
            )

        # Single-restaurant cart enforcement: clear if switching restaurant
        existing_rest = conn.execute(
            "SELECT DISTINCT restaurant_id FROM cart_items WHERE user_id = ?",
            (user["id"],),
        ).fetchall()
        switched_from = None
        if existing_rest and existing_rest[0]["restaurant_id"] != r_row["id"]:
            switched_from = existing_rest[0]["restaurant_id"]
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user["id"],))

        current = conn.execute(
            "SELECT quantity FROM cart_items WHERE user_id = ? AND dish_id = ?",
            (user["id"], dish_id),
        ).fetchone()
        new_qty = (current["quantity"] if current else 0) + quantity
        if current:
            conn.execute(
                "UPDATE cart_items SET quantity = ?, added_at = ? WHERE user_id = ? AND dish_id = ?",
                (new_qty, utc_now_iso(), user["id"], dish_id),
            )
        else:
            conn.execute(
                "INSERT INTO cart_items (user_id, dish_id, restaurant_id, quantity, added_at) VALUES (?, ?, ?, ?, ?)",
                (user["id"], dish_id, r_row["id"], new_qty, utc_now_iso()),
            )

    cart = view_cart(user)
    cart["added"] = {"dish_id": dish_id, "name": dish["name"], "quantity_added": quantity, "new_quantity": new_qty}
    if switched_from:
        cart["notice"] = f"Cart was reset because you switched from restaurant {switched_from} to {r_row['id']}."
    return cart


def update_cart_item(user: Dict[str, Any], dish_id: str, quantity: int) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM cart_items WHERE user_id = ? AND dish_id = ?",
            (user["id"], dish_id),
        ).fetchone()
        if not row:
            raise CommerceError("CART_ITEM_NOT_FOUND", f"Dish '{dish_id}' is not in your cart.", status_code=404)
        if quantity <= 0:
            conn.execute("DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?", (user["id"], dish_id))
        else:
            if quantity > 50:
                raise CommerceError("INVALID_QUANTITY", "Maximum quantity per dish is 50.")
            conn.execute(
                "UPDATE cart_items SET quantity = ? WHERE user_id = ? AND dish_id = ?",
                (int(quantity), user["id"], dish_id),
            )
    return view_cart(user)


def clear_cart(user: Dict[str, Any]) -> Dict[str, Any]:
    with db_session() as conn:
        conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user["id"],))
    return view_cart(user)


def view_cart(user: Dict[str, Any]) -> Dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT c.dish_id, c.quantity, c.restaurant_id,
                   d.name, d.veg_type, d.jain_friendly, d.spice_level, d.allergens_json, d.price, d.prep_minutes,
                   r.name AS restaurant_name, r.is_open, r.lat, r.lng, r.open_hours
            FROM cart_items c
            JOIN dishes d ON d.id = c.dish_id
            JOIN restaurants r ON r.id = c.restaurant_id
            WHERE c.user_id = ?
            ORDER BY c.added_at
            """,
            (user["id"],),
        ).fetchall()

    if not rows:
        return {
            "items": [],
            "restaurant": None,
            "subtotal_inr": 0,
            "delivery_fee_inr": 0,
            "tax_inr": 0,
            "total_inr": 0,
            "eta_minutes": 0,
            "item_count": 0,
            "exceeds_user_budget": False,
            "requires_high_value_confirm": False,
            "delivery_address": user["address"],
        }

    items = []
    subtotal = 0
    max_prep = 0
    for row in rows:
        line_total = int(row["price"]) * int(row["quantity"])
        subtotal += line_total
        max_prep = max(max_prep, int(row["prep_minutes"]))
        items.append(
            {
                "dish_id": row["dish_id"],
                "name": row["name"],
                "quantity": int(row["quantity"]),
                "unit_price": int(row["price"]),
                "line_total": line_total,
                "veg_type": row["veg_type"],
                "jain_friendly": bool(row["jain_friendly"]),
                "spice_level": int(row["spice_level"]),
                "allergens": normalize_allergens(json.loads(row["allergens_json"] or "[]")),
                "prep_minutes": int(row["prep_minutes"]),
            }
        )

    r0 = rows[0]
    eta, dist_km = estimate_eta_minutes(max_prep, r0["lat"], r0["lng"], user["lat"], user["lng"])
    tax = round(subtotal * TAX_RATE)
    total = subtotal + DELIVERY_FEE_INR + tax
    budget = int(user.get("budget") or 500)
    return {
        "items": items,
        "restaurant": {
            "id": r0["restaurant_id"],
            "name": r0["restaurant_name"],
            "is_open": bool(r0["is_open"]),
            "open_hours": r0["open_hours"],
            "distance_km": dist_km,
        },
        "subtotal_inr": subtotal,
        "delivery_fee_inr": DELIVERY_FEE_INR,
        "tax_inr": tax,
        "total_inr": total,
        "eta_minutes": eta,
        "item_count": sum(i["quantity"] for i in items),
        "exceeds_user_budget": total > budget,
        "user_budget_inr": budget,
        "requires_high_value_confirm": requires_high_value_confirm(total),
        "high_value_threshold_inr": HIGH_VALUE_THRESHOLD_INR,
        "delivery_address": user["address"],
    }


# ---------------------------------------------------------------------------
# Preview & Place Order (M3 confirmation_id + M5 guardrails)
# ---------------------------------------------------------------------------

def preview_order(user: Dict[str, Any]) -> Dict[str, Any]:
    cart = view_cart(user)
    if not cart["items"]:
        raise CommerceError("EMPTY_CART", "Your cart is empty. Add items before previewing an order.")
    if not cart["restaurant"]["is_open"]:
        raise CommerceError("RESTAURANT_CLOSED", f"'{cart['restaurant']['name']}' is currently closed.")

    # Re-verify every dish in code at preview time
    for item in cart["items"]:
        safety = check_dish_safety(user, item)
        if not safety["safe"]:
            err_code = "ALLERGEN_VIOLATION" if safety["allergen_conflicts"] else "DIET_VIOLATION"
            raise CommerceError(err_code, " ".join(safety["reasons"]))

    confirmation_id = f"cfm_{secrets.token_urlsafe(12)}"
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=CONFIRMATION_TTL_SECONDS)
    # Delivery address ALWAYS comes from authenticated user profile (never from untrusted text)
    delivery_address = user["address"]
    cart_hash = compute_cart_hash(cart["items"], delivery_address)
    high_value = requires_high_value_confirm(cart["total_inr"])

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO order_confirmations (
                confirmation_id, user_id, cart_snapshot_json, cart_hash,
                total_inr, requires_high_value_confirm, delivery_address,
                expires_at, used, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                confirmation_id,
                user["id"],
                json.dumps(cart),
                cart_hash,
                int(cart["total_inr"]),
                1 if high_value else 0,
                delivery_address,
                expires_at.isoformat(),
                now.isoformat(),
            ),
        )

    warnings: List[str] = []
    if high_value:
        warnings.append(
            f"High-value order (₹{cart['total_inr']} > ₹{HIGH_VALUE_THRESHOLD_INR}). "
            "Explicit secondary confirmation (high_value_confirmed=true) is required to place this order."
        )
    elif cart["exceeds_user_budget"]:
        warnings.append(
            f"Order total ₹{cart['total_inr']} exceeds your default budget of ₹{cart['user_budget_inr']}."
        )

    return {
        "confirmation_id": confirmation_id,
        "expires_at": expires_at.isoformat(),
        "ttl_seconds": CONFIRMATION_TTL_SECONDS,
        "requires_high_value_confirm": high_value,
        "warnings": warnings,
        "summary": cart,
        "message": (
            f"Preview ready for {cart['restaurant']['name']} — ₹{cart['total_inr']} "
            f"(ETA ~{cart['eta_minutes']} min) to {delivery_address}. "
            + ("Please re-confirm because the total exceeds ₹2,000." if high_value else "Reply 'yes' to place this order.")
        ),
    }


def place_order(
    user: Dict[str, Any],
    confirmation_id: str,
    high_value_confirmed: bool = False,
) -> Dict[str, Any]:
    if not confirmation_id or not str(confirmation_id).strip():
        raise CommerceError(
            "CONFIRMATION_REQUIRED",
            "place_order requires a valid confirmation_id returned by preview_order.",
        )

    with db_session() as conn:
        cfm = conn.execute(
            "SELECT * FROM order_confirmations WHERE confirmation_id = ?",
            (confirmation_id.strip(),),
        ).fetchone()
        if not cfm:
            raise CommerceError("INVALID_CONFIRMATION_ID", "Confirmation ID not found.")
        if cfm["user_id"] != user["id"]:
            raise CommerceError("FORBIDDEN", "Confirmation ID does not belong to this user.", status_code=403)
        if cfm["used"]:
            raise CommerceError("CONFIRMATION_ALREADY_USED", "This confirmation ID has already been used.")
        expires = datetime.fromisoformat(cfm["expires_at"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) > expires:
            raise CommerceError("CONFIRMATION_EXPIRED", "This confirmation ID has expired. Run preview_order again.")

    cart = view_cart(user)
    if not cart["items"]:
        raise CommerceError("EMPTY_CART", "Your cart is empty.")
    if not cart["restaurant"]["is_open"]:
        raise CommerceError("RESTAURANT_CLOSED", f"'{cart['restaurant']['name']}' is currently closed.")

    current_hash = compute_cart_hash(cart["items"], user["address"])
    if current_hash != cfm["cart_hash"]:
        raise CommerceError(
            "CART_MODIFIED_AFTER_PREVIEW",
            "Your cart or delivery address changed after preview_order. Please call preview_order again.",
        )

    # Re-verify diet & allergen guardrails in code right before placing
    for item in cart["items"]:
        safety = check_dish_safety(user, item)
        if not safety["safe"]:
            err_code = "ALLERGEN_VIOLATION" if safety["allergen_conflicts"] else "DIET_VIOLATION"
            raise CommerceError(err_code, " ".join(safety["reasons"]))

    # High-value > ₹2,000 guard in code
    if requires_high_value_confirm(cart["total_inr"]) and not high_value_confirmed:
        raise CommerceError(
            "HIGH_VALUE_CONFIRMATION_REQUIRED",
            f"Order total ₹{cart['total_inr']} exceeds ₹{HIGH_VALUE_THRESHOLD_INR}. "
            "Ask the user to explicitly confirm this high-value order, then retry with high_value_confirmed=true.",
            details={"total_inr": cart["total_inr"], "threshold_inr": HIGH_VALUE_THRESHOLD_INR},
        )

    order_id = f"ORD-{secrets.token_hex(4).upper()}"
    now_iso = utc_now_iso()
    history = [{"status": "PLACED", "timestamp": now_iso, "note": "Order placed successfully."}]

    with db_session() as conn:
        # Atomically mark confirmation used
        cur = conn.execute(
            "UPDATE order_confirmations SET used = 1 WHERE confirmation_id = ? AND used = 0",
            (confirmation_id.strip(),),
        )
        if cur.rowcount == 0:
            raise CommerceError("CONFIRMATION_ALREADY_USED", "This confirmation ID has already been used.")
        conn.execute(
            """
            INSERT INTO orders (
                id, user_id, restaurant_id, restaurant_name, items_json,
                subtotal_inr, delivery_fee_inr, tax_inr, total_inr,
                delivery_address, eta_minutes, status, status_history_json,
                confirmation_id, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PLACED', ?, ?, ?, ?)
            """,
            (
                order_id,
                user["id"],
                cart["restaurant"]["id"],
                cart["restaurant"]["name"],
                json.dumps(cart["items"]),
                cart["subtotal_inr"],
                cart["delivery_fee_inr"],
                cart["tax_inr"],
                cart["total_inr"],
                user["address"],
                cart["eta_minutes"],
                json.dumps(history),
                confirmation_id.strip(),
                now_iso,
                now_iso,
            ),
        )
        conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user["id"],))

    return track_order(user, order_id)


def _row_to_order(row) -> Dict[str, Any]:
    return {
        "order_id": row["id"],
        "user_id": row["user_id"],
        "restaurant_id": row["restaurant_id"],
        "restaurant_name": row["restaurant_name"],
        "items": json.loads(row["items_json"] or "[]"),
        "subtotal_inr": int(row["subtotal_inr"]),
        "delivery_fee_inr": int(row["delivery_fee_inr"]),
        "tax_inr": int(row["tax_inr"]),
        "total_inr": int(row["total_inr"]),
        "delivery_address": row["delivery_address"],
        "eta_minutes": int(row["eta_minutes"]),
        "status": row["status"],
        "status_history": json.loads(row["status_history_json"] or "[]"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_orders(user: Dict[str, Any]) -> List[Dict[str, Any]]:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT * FROM orders WHERE user_id = ? ORDER BY created_at DESC LIMIT 25",
            (user["id"],),
        ).fetchall()
    return [_row_to_order(r) for r in rows]


def track_order(user: Dict[str, Any], order_id: str) -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE id = ? AND user_id = ?",
            (order_id.strip(), user["id"]),
        ).fetchone()
    if not row:
        raise CommerceError("ORDER_NOT_FOUND", f"Order '{order_id}' not found.", status_code=404)
    return _row_to_order(row)


def cancel_order(user: Dict[str, Any], order_id: str, reason: str = "Cancelled by user") -> Dict[str, Any]:
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM orders WHERE id = ? AND user_id = ?",
            (order_id.strip(), user["id"]),
        ).fetchone()
        if not row:
            raise CommerceError("ORDER_NOT_FOUND", f"Order '{order_id}' not found.", status_code=404)
        if row["status"] in ("OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"):
            raise CommerceError(
                "CANNOT_CANCEL",
                f"Order '{order_id}' is already {row['status']} and cannot be cancelled.",
            )
        history = json.loads(row["status_history_json"] or "[]")
        now_iso = utc_now_iso()
        history.append({"status": "CANCELLED", "timestamp": now_iso, "note": reason})
        conn.execute(
            "UPDATE orders SET status = 'CANCELLED', status_history_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(history), now_iso, order_id.strip()),
        )
        updated = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id.strip(),)).fetchone()
    return _row_to_order(updated)


def advance_order_status(order_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    status_notes = {
        "ACCEPTED": "Restaurant accepted your order.",
        "PREPARING": "Kitchen is freshly preparing your dishes.",
        "OUT_FOR_DELIVERY": "Delivery partner picked up your order.",
        "DELIVERED": "Order delivered. Enjoy your meal!",
    }
    with db_session() as conn:
        if user_id:
            row = conn.execute("SELECT * FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)).fetchone()
        else:
            row = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if not row or row["status"] in ("DELIVERED", "CANCELLED"):
            return None
        try:
            idx = ORDER_STATUSES.index(row["status"])
        except ValueError:
            return None
        if idx + 1 >= len(ORDER_STATUSES):
            return None
        next_status = ORDER_STATUSES[idx + 1]
        history = json.loads(row["status_history_json"] or "[]")
        now_iso = utc_now_iso()
        history.append({"status": next_status, "timestamp": now_iso, "note": status_notes.get(next_status, "")})
        conn.execute(
            "UPDATE orders SET status = ?, status_history_json = ?, updated_at = ? WHERE id = ?",
            (next_status, json.dumps(history), now_iso, order_id),
        )
        updated = conn.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
    return _row_to_order(updated)


def advance_all_active_orders() -> int:
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id FROM orders WHERE status NOT IN ('DELIVERED', 'CANCELLED')"
        ).fetchall()
    count = 0
    for row in rows:
        if advance_order_status(row["id"]):
            count += 1
    return count


def get_user_usual_orders(user: Dict[str, Any], limit: int = 3) -> List[Dict[str, Any]]:
    """G2: Preference memory derived from past orders."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT restaurant_id, restaurant_name, items_json, COUNT(*) AS order_count, MAX(created_at) AS last_ordered "
            "FROM orders WHERE user_id = ? AND status != 'CANCELLED' "
            "GROUP BY restaurant_id, restaurant_name, items_json "
            "ORDER BY order_count DESC, last_ordered DESC LIMIT ?",
            (user["id"], limit),
        ).fetchall()
    out = []
    for r in rows:
        items = json.loads(r["items_json"] or "[]")
        if items:
            out.append(
                {
                    "restaurant_id": r["restaurant_id"],
                    "restaurant_name": r["restaurant_name"],
                    "items": [{"dish_id": i["dish_id"], "name": i["name"], "quantity": i["quantity"]} for i in items],
                    "order_count": int(r["order_count"]),
                    "last_ordered": r["last_ordered"],
                }
            )
    return out
