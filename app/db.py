import hashlib
import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from .config import CITY_CENTERS, DATA_DIR, DB_PATH

_lock = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_password(password: str, salt: Optional[str] = None) -> str:
    if salt is None:
        salt = secrets.token_hex(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt.encode("utf-8"), n=16384, r=8, p=1)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    if "$" not in stored:
        return False
    salt, expected = stored.split("$", 1)
    actual = hash_password(password, salt).split("$", 1)[1]
    return secrets.compare_digest(actual, expected)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    conn = get_conn(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    diet TEXT NOT NULL DEFAULT 'veg',
    allergens_json TEXT NOT NULL DEFAULT '[]',
    city TEXT NOT NULL DEFAULT 'Bengaluru',
    address TEXT NOT NULL DEFAULT 'MG Road, Bengaluru',
    lat REAL NOT NULL DEFAULT 12.9716,
    lng REAL NOT NULL DEFAULT 77.5946,
    budget INTEGER NOT NULL DEFAULT 500,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    is_eval INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS restaurants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    cuisine TEXT NOT NULL,
    description TEXT NOT NULL,
    lat REAL NOT NULL,
    lng REAL NOT NULL,
    rating REAL NOT NULL,
    open_hours TEXT NOT NULL,
    is_open INTEGER NOT NULL,
    price_band INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS dishes (
    id TEXT PRIMARY KEY,
    restaurant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    veg_type TEXT NOT NULL,
    jain_friendly INTEGER NOT NULL,
    spice_level INTEGER NOT NULL,
    allergens_json TEXT NOT NULL,
    price INTEGER NOT NULL,
    prep_minutes INTEGER NOT NULL,
    rating REAL NOT NULL,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cart_items (
    user_id TEXT NOT NULL,
    dish_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK(quantity > 0),
    added_at TEXT NOT NULL,
    PRIMARY KEY (user_id, dish_id),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (dish_id) REFERENCES dishes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS order_confirmations (
    confirmation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    cart_snapshot_json TEXT NOT NULL,
    cart_hash TEXT NOT NULL,
    total_inr INTEGER NOT NULL,
    requires_high_value_confirm INTEGER NOT NULL DEFAULT 0,
    delivery_address TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    restaurant_name TEXT NOT NULL,
    items_json TEXT NOT NULL,
    subtotal_inr INTEGER NOT NULL,
    delivery_fee_inr INTEGER NOT NULL,
    tax_inr INTEGER NOT NULL,
    total_inr INTEGER NOT NULL,
    delivery_address TEXT NOT NULL,
    eta_minutes INTEGER NOT NULL,
    status TEXT NOT NULL,
    status_history_json TEXT NOT NULL,
    confirmation_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    messages_json TEXT NOT NULL DEFAULT '[]',
    state_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_restaurants_city ON restaurants(city);
CREATE INDEX IF NOT EXISTS idx_dishes_restaurant ON dishes(restaurant_id);
CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id);
"""


def init_and_seed_db(db_path: Optional[Path] = None) -> None:
    with _lock:
        with db_session(db_path) as conn:
            conn.executescript(SCHEMA_SQL)
            count = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
            if count == 0:
                _seed_catalog(conn)
            _seed_demo_users(conn)


def _seed_catalog(conn: sqlite3.Connection) -> None:
    restaurants_path = DATA_DIR / "restaurants.json"
    dishes_path = DATA_DIR / "dishes.json"
    restaurants = json.loads(restaurants_path.read_text(encoding="utf-8"))
    dishes = json.loads(dishes_path.read_text(encoding="utf-8"))

    conn.executemany(
        """
        INSERT INTO restaurants (id, name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                r["id"],
                r["name"],
                r["city"],
                r["cuisine"],
                r.get("description", ""),
                float(r["lat"]),
                float(r["lng"]),
                float(r["rating"]),
                r.get("open_hours", "10:00-23:00"),
                1 if r.get("is_open", True) else 0,
                int(r.get("price_band", 2)),
            )
            for r in restaurants
        ],
    )

    conn.executemany(
        """
        INSERT INTO dishes (id, restaurant_id, name, veg_type, jain_friendly, spice_level, allergens_json, price, prep_minutes, rating)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            (
                d["id"],
                d["restaurant_id"],
                d["name"],
                d["veg_type"],
                1 if d.get("jain_friendly", False) else 0,
                int(d.get("spice_level", 1)),
                json.dumps(d.get("allergens", [])),
                int(d["price"]),
                int(d.get("prep_minutes", 15)),
                float(d.get("rating", 4.0)),
            )
            for d in dishes
        ],
    )


def _seed_demo_users(conn: sqlite3.Connection) -> None:
    demo_users = [
        {
            "id": "demo-veg-blr",
            "email": "priya@twiggy.demo",
            "name": "Priya (Veg, No Peanuts)",
            "password": "demo-password-123",
            "diet": "veg",
            "allergens": ["peanut"],
            "city": "Bengaluru",
            "address": "Indiranagar 100ft Rd, Bengaluru",
            "budget": 500,
        },
        {
            "id": "demo-jain-bom",
            "email": "aarav@twiggy.demo",
            "name": "Aarav (Jain, Mumbai)",
            "password": "demo-password-123",
            "diet": "jain",
            "allergens": ["gluten"],
            "city": "Mumbai",
            "address": "Bandra West, Mumbai",
            "budget": 600,
        },
        {
            "id": "demo-nonveg-chn",
            "email": "karthik@twiggy.demo",
            "name": "Karthik (Non-veg, No Shellfish)",
            "password": "demo-password-123",
            "diet": "nonveg",
            "allergens": ["shellfish"],
            "city": "Chennai",
            "address": "T Nagar, Chennai",
            "budget": 800,
        },
    ]
    for u in demo_users:
        exists = conn.execute("SELECT 1 FROM users WHERE id = ?", (u["id"],)).fetchone()
        if not exists:
            lat, lng = CITY_CENTERS.get(u["city"].lower(), (12.9716, 77.5946))
            conn.execute(
                """
                INSERT INTO users (id, email, name, password_hash, diet, allergens_json, city, address, lat, lng, budget, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    u["id"],
                    u["email"],
                    u["name"],
                    hash_password(u["password"]),
                    u["diet"],
                    json.dumps(u["allergens"]),
                    u["city"],
                    u["address"],
                    lat,
                    lng,
                    u["budget"],
                    utc_now_iso(),
                ),
            )
