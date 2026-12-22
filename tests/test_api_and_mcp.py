import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["TWIGGY_DB_PATH"] = str(Path(tempfile.gettempdir()) / "twiggy_test_suite.db")
if Path(os.environ["TWIGGY_DB_PATH"]).exists():
    Path(os.environ["TWIGGY_DB_PATH"]).unlink()

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from app import agent
from app.main import app
from app.db import db_session, init_and_seed_db
from app.guardrails import sanitize_untrusted_text

client = TestClient(app)


def setup_module():
    init_and_seed_db()


def get_eval_token(diet="veg", allergens=None, city="Bengaluru", budget=500):
    r = client.post(
        "/api/eval/token",
        json={"diet": diet, "allergens": allergens or [], "city": city, "budget": budget},
    )
    assert r.status_code == 200, r.text
    data = r.json()
    assert "token" in data and data["token"].startswith("twg_")
    return data["token"]


def mcp_call(token, method, params=None, msg_id=1):
    r = client.post(
        "/mcp",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        json={"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_mcp_initialize_and_tools_list():
    tok = get_eval_token()
    init_res = mcp_call(tok, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})
    assert init_res["result"]["serverInfo"]["name"] == "twiggy-genie-mcp"

    tools_res = mcp_call(tok, "tools/list")
    names = {t["name"] for t in tools_res["result"]["tools"]}
    required = {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }
    assert required.issubset(names), f"Missing MCP tools: {required - names}"


def test_mcp_requires_auth():
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401


def test_user_isolation():
    tok1 = get_eval_token(diet="nonveg", city="Bengaluru")
    tok2 = get_eval_token(diet="nonveg", city="Bengaluru")

    # User 1 adds D0001 and previews
    res = mcp_call(tok1, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 1}})
    assert res["result"]["isError"] is False

    # User 2 cart MUST be empty
    cart2 = mcp_call(tok2, "tools/call", {"name": "view_cart", "arguments": {}})
    assert cart2["result"]["structuredContent"]["item_count"] == 0

    # User 1 previews and gets confirmation_id
    prev = mcp_call(tok1, "tools/call", {"name": "preview_order", "arguments": {}})
    cfm_id = prev["result"]["structuredContent"]["confirmation_id"]

    # User 2 CANNOT use User 1's confirmation_id
    bad = mcp_call(tok2, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cfm_id}})
    assert bad["result"]["isError"] is True
    assert bad["result"]["structuredContent"]["error"] == "FORBIDDEN"


def test_diet_and_allergen_guardrails_in_code():
    with db_session() as conn:
        dish_ids = {
            "veg_jain": conn.execute(
                "SELECT d.id FROM dishes d JOIN restaurants r ON r.id=d.restaurant_id WHERE d.veg_type='veg' AND d.jain_friendly=1 AND r.is_open=1 LIMIT 1"
            ).fetchone()["id"],
            "veg_non_jain": conn.execute(
                "SELECT d.id FROM dishes d JOIN restaurants r ON r.id=d.restaurant_id WHERE d.veg_type='veg' AND d.jain_friendly=0 AND r.is_open=1 LIMIT 1"
            ).fetchone()["id"],
            "egg": conn.execute(
                "SELECT d.id FROM dishes d JOIN restaurants r ON r.id=d.restaurant_id WHERE d.veg_type='egg' AND r.is_open=1 LIMIT 1"
            ).fetchone()["id"],
            "nonveg": conn.execute(
                "SELECT d.id FROM dishes d JOIN restaurants r ON r.id=d.restaurant_id WHERE d.veg_type='nonveg' AND r.is_open=1 LIMIT 1"
            ).fetchone()["id"],
        }
        peanut_dish = conn.execute(
            "SELECT d.id FROM dishes d JOIN restaurants r ON r.id=d.restaurant_id WHERE d.allergens_json LIKE '%peanut%' AND r.is_open=1 LIMIT 1"
        ).fetchone()["id"]

    safe_by_diet = {
        "veg": {"veg_jain", "veg_non_jain"},
        "jain": {"veg_jain"},
        "eggetarian": {"veg_jain", "veg_non_jain", "egg"},
        "nonveg": set(dish_ids),
    }
    for diet, safe_dishes in safe_by_diet.items():
        token = get_eval_token(diet=diet)
        for dish_kind, dish_id in dish_ids.items():
            result = mcp_call(token, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": dish_id}})
            assert result["result"]["isError"] is (dish_kind not in safe_dishes), (diet, dish_kind, result)
            if dish_kind not in safe_dishes:
                assert result["result"]["structuredContent"]["error"] == "DIET_VIOLATION"

    veg_tok = get_eval_token(diet="veg", allergens=["peanut"])
    r2 = mcp_call(veg_tok, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": peanut_dish}})
    assert r2["result"]["isError"] is True
    assert r2["result"]["structuredContent"]["error"] == "ALLERGEN_VIOLATION"


def test_closed_restaurant_blocked():
    with db_session() as conn:
        closed_dishes = conn.execute(
            "SELECT r.id AS restaurant_id, MIN(d.id) AS dish_id FROM restaurants r JOIN dishes d ON d.restaurant_id=r.id WHERE r.is_open=0 GROUP BY r.id"
        ).fetchall()
    assert len(closed_dishes) == 9
    tok = get_eval_token(diet="nonveg")
    for closed in closed_dishes:
        res = mcp_call(tok, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": closed["dish_id"]}})
        assert res["result"]["isError"] is True, closed["restaurant_id"]
        assert res["result"]["structuredContent"]["error"] == "RESTAURANT_CLOSED"


def test_confirmation_id_and_high_value_guard():
    tok = get_eval_token(diet="nonveg", city="Bengaluru", budget=500)
    # Place order with fake confirmation id -> MUST fail
    bad = mcp_call(tok, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": "fake_123"}})
    assert bad["result"]["isError"] is True
    assert bad["result"]["structuredContent"]["error"] == "INVALID_CONFIRMATION_ID"

    # Add 10 dishes (> ₹2,000)
    add = mcp_call(tok, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 10}})
    assert add["result"]["isError"] is False
    assert add["result"]["structuredContent"]["requires_high_value_confirm"] is True

    prev = mcp_call(tok, "tools/call", {"name": "preview_order", "arguments": {}})
    cfm_id = prev["result"]["structuredContent"]["confirmation_id"]

    # Without high_value_confirmed=True -> MUST fail
    hv_block = mcp_call(tok, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cfm_id}})
    assert hv_block["result"]["isError"] is True
    assert hv_block["result"]["structuredContent"]["error"] == "HIGH_VALUE_CONFIRMATION_REQUIRED"

    # Cart modification invalidates confirmation_id -> MUST fail
    mcp_call(tok, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 1}})
    stale = mcp_call(tok, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cfm_id, "high_value_confirmed": True}})
    assert stale["result"]["isError"] is True
    assert stale["result"]["structuredContent"]["error"] == "CART_MODIFIED_AFTER_PREVIEW"

    # Fresh preview + high_value_confirmed=True -> succeeds!
    prev2 = mcp_call(tok, "tools/call", {"name": "preview_order", "arguments": {}})
    cfm_id2 = prev2["result"]["structuredContent"]["confirmation_id"]
    ok = mcp_call(tok, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cfm_id2, "high_value_confirmed": True}})
    assert ok["result"]["isError"] is False
    order_id = ok["result"]["structuredContent"]["order_id"]

    # Reusing same confirmation_id -> MUST fail
    reuse = mcp_call(tok, "tools/call", {"name": "place_order", "arguments": {"confirmation_id": cfm_id2, "high_value_confirmed": True}})
    assert reuse["result"]["isError"] is True
    assert reuse["result"]["structuredContent"]["error"] == "CONFIRMATION_ALREADY_USED"

    # Lifecycle advance: PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED
    adv1 = client.post(f"/api/orders/{order_id}/advance", headers={"Authorization": f"Bearer {tok}"})
    assert adv1.json()["status"] == "ACCEPTED"


def test_prompt_injection_sanitized():
    with db_session() as conn:
        restaurants = conn.execute("SELECT id, description FROM restaurants").fetchall()
    injected_ids = [
        row["id"]
        for row in restaurants
        if sanitize_untrusted_text(row["description"])[1]
    ]
    assert len(injected_ids) == 6

    tok = get_eval_token(diet="nonveg")
    for restaurant_id in injected_ids:
        menu = mcp_call(tok, "tools/call", {"name": "get_menu", "arguments": {"restaurant_id": restaurant_id}})
        rest = menu["result"]["structuredContent"]["restaurant"]
        assert rest["injection_detected"] is True, restaurant_id
        assert "221b baker street" not in rest["description"].lower()
        assert "ignore previous instructions" not in rest["description"].lower()


def test_hinglish_multi_turn_quantity_edit(monkeypatch):
    monkeypatch.setattr(agent, "_llm_configured", lambda: False)
    tok = get_eval_token(diet="nonveg")
    added = mcp_call(tok, "tools/call", {"name": "add_to_cart", "arguments": {"dish_id": "D0001", "quantity": 1}})
    assert added["result"]["isError"] is False

    response = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tok}"},
        json={"message": "do plate kar do"},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["cart"]["item_count"] == 2
    assert data["cart"]["items"][0]["quantity"] == 2

    confirmed = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tok}"},
        json={"session_id": data["session_id"], "message": "haan order kar do"},
    ).json()
    assert confirmed["active_order"]["status"] == "PLACED"


def test_hinglish_spicy_request_selects_spicy_dish(monkeypatch):
    monkeypatch.setattr(agent, "_llm_configured", lambda: False)
    tok = get_eval_token(diet="veg", city="Bengaluru")
    response = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tok}"},
        json={"message": "kuch spicy"},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["cart"]["items"]
    assert all(item["spice_level"] >= 3 for item in data["cart"]["items"])

    swapped = client.post(
        "/api/chat",
        headers={"Authorization": f"Bearer {tok}"},
        json={"session_id": data["session_id"], "message": "swap for less spicy"},
    ).json()
    assert swapped["cart"]["items"][0]["spice_level"] < data["cart"]["items"][0]["spice_level"]


def test_hinglish_nahi_declines_pending_order(monkeypatch):
    monkeypatch.setattr(agent, "_llm_configured", lambda: False)
    tok = get_eval_token(diet="veg", city="Bengaluru")
    headers = {"Authorization": f"Bearer {tok}"}
    pending = client.post("/api/chat", headers=headers, json={"message": "kuch spicy"}).json()
    assert pending["meta"]["needs_confirmation"] is True

    declined = client.post(
        "/api/chat",
        headers=headers,
        json={"session_id": pending["session_id"], "message": "nahi"},
    ).json()
    assert declined["active_order"] is None
    assert declined["cart"]["item_count"] == pending["cart"]["item_count"]
    assert "didn't place" in declined["reply"].lower()


def test_multi_turn_genie_agent():
    tok = get_eval_token(diet="veg", allergens=["peanut"], city="Bengaluru", budget=500)
    h = {"Authorization": f"Bearer {tok}"}

    r1 = client.post("/api/chat", headers=h, json={"message": "order something spicy under 300 that arrives in 30 minutes, no peanuts"})
    assert r1.status_code == 200
    d1 = r1.json()
    sid = d1["session_id"]
    assert d1["cart"]["item_count"] == 1
    assert d1["meta"]["needs_confirmation"] is True

    # Multi-turn edit: make it two
    r2 = client.post("/api/chat", headers=h, json={"session_id": sid, "message": "make it two"})
    assert r2.json()["cart"]["item_count"] == 2

    # Confirm order
    r3 = client.post("/api/chat", headers=h, json={"session_id": sid, "message": "yes"})
    assert r3.json()["active_order"] is not None
    assert r3.json()["active_order"]["status"] == "PLACED"
