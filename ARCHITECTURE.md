# Twiggy Genie · Architecture

```
Claude / Cursor / MCP Inspector          Genie Web App (SSE + Web Speech)
           │                                         │
           │ Streamable HTTP                         │ REST / SSE
           │ Authorization: Bearer twg_...           │ /api/chat/stream, /api/orders/{id}/stream
           ▼                                         ▼
    ┌──────────────────────────────────────────────────────────┐
    │                    FastAPI Application                   │
    │  ┌────────────────┐  ┌───────────────┐  ┌─────────────┐ │
    │  │  /mcp router   │  │ /api/* routes │  │ Genie Agent │ │
    │  │ JSON-RPC 2.0   │  │ Auth/Cart/Ord │  │ Tool-caller │ │
    │  └───────┬────────┘  └───────┬───────┘  └──────┬──────┘ │
    │          └───────────────────┼─────────────────┘        │
    │                              ▼                          │
    │           Shared Commerce Service + Code Guardrails     │
    │   (Diet · Allergens · Closed Rest · ETA · Sanitizer ·   │
    │    confirmation_id SHA-256 hash · > ₹2,000 two-step)    │
    │                              │                          │
    │                              ▼                          │
    │         SQLite (WAL mode) · Background Order Simulator  │
    └──────────────────────────────────────────────────────────┘
```

## Key Design Decisions

1. **Single source of truth (`app/commerce.py`):** Both REST (`/api/*`) and MCP (`/mcp`) dispatch to the exact same service layer, so guardrails and user isolation cannot drift between clients.
2. **Code-enforced guardrails (`app/guardrails.py`):**
   - **Diet:** `veg` allows only `veg`; `jain` requires `veg` and `jain_friendly=true`; `eggetarian` allows `veg`/`egg`; `nonveg` allows all.
   - **Allergens:** Normalized synonym mapping (`peanuts`/`groundnuts` → `peanut`, `prawns`/`shrimp` → `shellfish`, `almonds`/`cashews` → `tree_nut`, etc.) checked on `add_to_cart`, `preview_order`, and `place_order`.
   - **Closed restaurants:** `is_open == false` rejected before cart mutation.
   - **Prompt injections:** Regex sanitization strips directives from restaurant descriptions and sets `injection_detected=true`. Crucially, delivery address is always read from the authenticated user's DB record—never from tool arguments or catalog text.
3. **Confirmation ID Security Model:**
   - `preview_order` creates a random `cfm_<token>` in `order_confirmations` with `expires_at` (+600s), `user_id`, `used=0`, and `cart_hash = SHA256(address, sorted(dish_id, qty, unit_price))`.
   - `place_order` atomically marks `used=1` via `UPDATE ... WHERE confirmation_id=? AND used=0` only after validating ownership, expiry, unchanged `cart_hash`, safety checks, and `high_value_confirmed=true` when `total_inr > 2000`.
4. **ETA Calculation:**
   `ETA = prep_minutes + max(5, round((haversine_km / 20.0) * 60) + 5)` (20 km/h urban speed + 5 min pickup buffer).
5. **Order Lifecycle Simulator:**
   Async background task advances active orders every `ORDER_SIM_STEP_SECONDS` (default 12s): `PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`.
6. **Database Portability:**
   SQLite (WAL mode) keeps local dev and automated evaluation zero-dependency; replacing `db_session()` with Postgres/psycopg keeps all service queries clean.
