import asyncio
import json
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import agent, commerce
from .commerce import CommerceError
from .config import ORDER_SIM_STEP_SECONDS
from .db import init_and_seed_db
from .mcp_server import router as mcp_router

STATIC_DIR = Path(__file__).resolve().parent / "static"


async def _order_simulator_loop():
    """Background simulator advancing active orders through the lifecycle."""
    while True:
        await asyncio.sleep(max(1.0, ORDER_SIM_STEP_SECONDS))
        try:
            commerce.advance_all_active_orders()
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_and_seed_db()
    sim_task = asyncio.create_task(_order_simulator_loop())
    try:
        yield
    finally:
        sim_task.cancel()
        try:
            await sim_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Twiggy Genie API & MCP Server",
    version="1.0.0",
    description="Twiggy Commerce API, remote Streamable HTTP MCP server (/mcp), and Genie AI ordering agent.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(CommerceError)
async def commerce_error_handler(request: Request, exc: CommerceError):
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


def require_user(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    token = None
    if authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
    return commerce.get_user_by_token(token)


# Include MCP Streamable HTTP endpoint (/mcp)
app.include_router(mcp_router)


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------

class SignupRequest(BaseModel):
    email: str
    password: str
    name: str = ""
    diet: str = "veg"
    allergens: List[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    address: Optional[str] = None
    budget: int = 500


class LoginRequest(BaseModel):
    email: str
    password: str


class EvalTokenRequest(BaseModel):
    diet: str = "veg"
    allergens: List[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = 500
    address: Optional[str] = None


class ProfileUpdateRequest(BaseModel):
    name: Optional[str] = None
    diet: Optional[str] = None
    allergens: Optional[List[str]] = None
    city: Optional[str] = None
    address: Optional[str] = None
    budget: Optional[int] = None
    lat: Optional[float] = None
    lng: Optional[float] = None


class AddCartItemRequest(BaseModel):
    dish_id: str
    quantity: int = 1


class UpdateCartItemRequest(BaseModel):
    quantity: int


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    high_value_confirmed: bool = False


class CancelOrderRequest(BaseModel):
    reason: str = "Cancelled by user"


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Health & Required Automated Test Token Contract
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok", "service": "twiggy-genie", "mcp_endpoint": "/mcp"}


@app.post("/api/eval/token")
def eval_token(req: EvalTokenRequest):
    """Required contract: creates a fresh isolated user with profile and returns {"token": "..."}."""
    res = commerce.create_eval_user_and_token(
        diet=req.diet,
        allergens=req.allergens,
        city=req.city,
        budget=req.budget,
        address=req.address,
    )
    return {"token": res["token"], "user": res["user"]}


# ---------------------------------------------------------------------------
# Auth & Profile (M1)
# ---------------------------------------------------------------------------

@app.post("/api/auth/signup")
def signup(req: SignupRequest):
    return commerce.signup_user(
        email=req.email,
        password=req.password,
        name=req.name,
        diet=req.diet,
        allergens=req.allergens,
        city=req.city,
        address=req.address,
        budget=req.budget,
    )


@app.post("/api/auth/login")
def login(req: LoginRequest):
    return commerce.login_user(req.email, req.password)


@app.get("/api/profile")
def get_profile(user: Dict[str, Any] = Depends(require_user)):
    return user


@app.put("/api/profile")
def update_profile(req: ProfileUpdateRequest, user: Dict[str, Any] = Depends(require_user)):
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    return commerce.update_user_profile(user["id"], updates)


@app.get("/api/profile/usuals")
def get_usuals(user: Dict[str, Any] = Depends(require_user)):
    return {"usuals": commerce.get_user_usual_orders(user)}


@app.get("/api/suggestions")
def get_suggestions(user: Dict[str, Any] = Depends(require_user)):
    hour = datetime.now().hour
    if 5 <= hour < 11:
        period = "Breakfast"
        prompts = [
            f"Something light under ₹250 in {user['city']}",
            "Crispy masala dosa arriving in 30 minutes",
            "Healthy breakfast bowl",
        ]
    elif 11 <= hour < 15:
        period = "Lunch"
        prompts = [
            "Order something spicy under ₹300 that arrives in 30 minutes",
            "A light lunch under ₹350",
            "Biryani for two",
        ]
    elif 15 <= hour < 19:
        period = "Evening Snack"
        prompts = [
            "Chaat or street food under ₹200",
            "A dessert under ₹150",
            "Kuch spicy snacks dikhao",
        ]
    else:
        period = "Dinner"
        prompts = [
            "Spicy dinner under ₹350",
            "Biryani for two",
            "Order 10 paneer biryanis for the office",
        ]
    return {"period": period, "prompts": prompts}


# ---------------------------------------------------------------------------
# Commerce API (M2)
# ---------------------------------------------------------------------------

@app.get("/api/restaurants")
def list_restaurants(
    query: Optional[str] = Query(default=None),
    city: Optional[str] = Query(default=None),
    cuisine: Optional[str] = Query(default=None),
    veg_only: Optional[bool] = Query(default=None),
    diet: Optional[str] = Query(default=None),
    max_price: Optional[int] = Query(default=None),
    min_rating: Optional[float] = Query(default=None),
    max_eta_minutes: Optional[int] = Query(default=None),
    open_only: bool = Query(default=False),
    limit: int = Query(default=20, ge=1, le=50),
    user: Dict[str, Any] = Depends(require_user),
):
    return commerce.search_restaurants(
        user=user,
        query=query,
        city=city,
        cuisine=cuisine,
        veg_only=veg_only,
        diet=diet,
        max_price=max_price,
        min_rating=min_rating,
        max_eta_minutes=max_eta_minutes,
        open_only=open_only,
        limit=limit,
    )


@app.get("/api/restaurants/{restaurant_id}/menu")
def restaurant_menu(
    restaurant_id: str,
    query: Optional[str] = Query(default=None),
    max_price: Optional[int] = Query(default=None),
    min_spice: Optional[int] = Query(default=None),
    max_spice: Optional[int] = Query(default=None),
    safe_only: bool = Query(default=False),
    user: Dict[str, Any] = Depends(require_user),
):
    return commerce.get_menu(
        user=user,
        restaurant_id=restaurant_id,
        query=query,
        max_price=max_price,
        min_spice=min_spice,
        max_spice=max_spice,
        safe_only=safe_only,
    )


@app.get("/api/cart")
def get_cart(user: Dict[str, Any] = Depends(require_user)):
    return commerce.view_cart(user)


@app.post("/api/cart/items")
def add_cart_item(req: AddCartItemRequest, user: Dict[str, Any] = Depends(require_user)):
    return commerce.add_to_cart(user, req.dish_id, req.quantity)


@app.patch("/api/cart/items/{dish_id}")
def patch_cart_item(dish_id: str, req: UpdateCartItemRequest, user: Dict[str, Any] = Depends(require_user)):
    return commerce.update_cart_item(user, dish_id, req.quantity)


@app.delete("/api/cart/items/{dish_id}")
def delete_cart_item(dish_id: str, user: Dict[str, Any] = Depends(require_user)):
    return commerce.update_cart_item(user, dish_id, 0)


@app.delete("/api/cart")
def empty_cart(user: Dict[str, Any] = Depends(require_user)):
    return commerce.clear_cart(user)


@app.post("/api/orders/preview")
def preview_order_api(user: Dict[str, Any] = Depends(require_user)):
    return commerce.preview_order(user)


@app.post("/api/orders")
def place_order_api(req: PlaceOrderRequest, user: Dict[str, Any] = Depends(require_user)):
    return commerce.place_order(user, req.confirmation_id, req.high_value_confirmed)


@app.get("/api/orders")
def get_orders(user: Dict[str, Any] = Depends(require_user)):
    return {"orders": commerce.list_orders(user)}


@app.get("/api/orders/{order_id}")
def get_order(order_id: str, user: Dict[str, Any] = Depends(require_user)):
    return commerce.track_order(user, order_id)


@app.post("/api/orders/{order_id}/cancel")
def cancel_order_api(order_id: str, req: CancelOrderRequest, user: Dict[str, Any] = Depends(require_user)):
    return commerce.cancel_order(user, order_id, req.reason)


@app.post("/api/orders/{order_id}/advance")
def advance_order_api(order_id: str, user: Dict[str, Any] = Depends(require_user)):
    """Demo/test helper to immediately advance an order one step in the lifecycle."""
    updated = commerce.advance_order_status(order_id, user_id=user["id"])
    if not updated:
        return commerce.track_order(user, order_id)
    return updated


@app.get("/api/orders/{order_id}/stream")
async def stream_order_status(order_id: str, token: Optional[str] = Query(default=None), authorization: Optional[str] = Header(default=None)):
    """G3: Live order tracking pushed over SSE."""
    bearer = token
    if not bearer and authorization and authorization.lower().startswith("bearer "):
        bearer = authorization.split(" ", 1)[1].strip()
    user = commerce.get_user_by_token(bearer)
    # Validate ownership upfront
    commerce.track_order(user, order_id)

    async def event_gen():
        last_status = None
        for _ in range(120):
            order = commerce.track_order(user, order_id)
            if order["status"] != last_status:
                last_status = order["status"]
                yield f"event: status\ndata: {json.dumps(order)}\n\n"
            if order["status"] in ("DELIVERED", "CANCELLED"):
                break
            await asyncio.sleep(2.0)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Genie Agent Chat (M4 + G1 Streaming + Tool-Call Trace)
# ---------------------------------------------------------------------------

@app.post("/api/chat")
def chat_sync(req: ChatRequest, user: Dict[str, Any] = Depends(require_user)):
    sid = req.session_id or f"chat_{secrets.token_hex(6)}"
    return agent.run_agent_turn(user, sid, req.message)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, user: Dict[str, Any] = Depends(require_user)):
    sid = req.session_id or f"chat_{secrets.token_hex(6)}"
    result = agent.run_agent_turn(user, sid, req.message)

    async def sse_gen():
        for step in result["tool_trace"]:
            yield f"event: tool_call\ndata: {json.dumps(step)}\n\n"
            await asyncio.sleep(0.03)
        # Stream reply in smooth chunks
        reply = result["reply"]
        chunk_size = 18
        for i in range(0, len(reply), chunk_size):
            yield f"event: token\ndata: {json.dumps({'text': reply[i:i+chunk_size]})}\n\n"
            await asyncio.sleep(0.015)
        yield f"event: cart\ndata: {json.dumps(result['cart'])}\n\n"
        if result.get("active_order"):
            yield f"event: order\ndata: {json.dumps(result['active_order'])}\n\n"
        yield f"event: done\ndata: {json.dumps({'session_id': sid, 'mode': result['mode'], 'latency_ms': result['latency_ms'], 'meta': result['meta']})}\n\n"

    return StreamingResponse(sse_gen(), media_type="text/event-stream")


# Static Genie Web UI
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(str(STATIC_DIR / "index.html"))
