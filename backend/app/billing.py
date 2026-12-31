"""Browser-scoped Stripe subscriptions with explicit live-mode activation."""
import os
import re
import secrets

from fastapi import APIRouter, HTTPException, Request

from app.hosted import cache

router = APIRouter(prefix="/billing")
PLANS = "https://autofuse-ai-theta.vercel.app/plans"


def live():
    return os.getenv("AUTOFUSE_BILLING_MODE") == "live"


def client():
    from stripe import StripeClient

    key = os.getenv("STRIPE_SECRET_KEY", "")
    prefixes = ("sk_live_", "rk_live_") if live() else ("sk_test_", "rk_test_")
    if not key.startswith(prefixes):
        raise HTTPException(503, "Stripe checkout is unavailable.")
    return StripeClient(key)


def session(request: Request):
    token = request.headers.get("X-AutoFuse-Session", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", token):
        return None
    with cache() as redis:
        identifier = redis.get(("autofuse:live:" if live() else "autofuse:billing:") + token)
    if not identifier:
        return None
    return client().v1.checkout.sessions.retrieve(
        identifier.decode(), {"expand": ["subscription"]}
    )


def active(checkout):
    return bool(
        checkout and checkout.livemode == live() and checkout.status == "complete"
        and checkout.payment_status == "paid" and checkout.subscription
        and checkout.subscription.status == "active"
        and checkout.metadata and "plan" in checkout.metadata
        and checkout.metadata["plan"] == "autofuse-pro-9"
    )


@router.get("/plan")
def plan(request: Request):
    return {"pro": active(session(request)), "test_mode": not live()}


@router.post("/checkout")
def checkout(request: Request):
    previous = session(request)
    if active(previous):
        raise HTTPException(409, "Pro is already active in this browser.")
    if previous and previous.status == "open":
        return {"url": previous.url}
    token = secrets.token_urlsafe(32)
    with cache() as redis:
        bucket = "autofuse:checkout:hour"
        if redis.incr(bucket) == 1:
            redis.expire(bucket, 3600)
        if int(redis.get(bucket)) > 60:
            raise HTTPException(429, "Checkout is busy. Try again later.")
        created = client().v1.checkout.sessions.create({
            "mode": "subscription",
            "metadata": {"plan": "autofuse-pro-9"},
            "line_items": [{"quantity": 1, "price_data": {
                "currency": "eur", "unit_amount": 900, "recurring": {"interval": "month"},
                "product_data": {"name": "AutoFuse Pro"},
            }}],
            "success_url": PLANS + "?checkout=success",
            "cancel_url": PLANS,
        })
        redis.setex(("autofuse:live:" if live() else "autofuse:billing:") + token, 90 * 86400, created.id)
    return {"url": created.url, "token": token}


@router.post("/portal")
def portal(request: Request):
    current = session(request)
    if not active(current):
        raise HTTPException(403, "An active Pro subscription is required.")
    return {"url": client().v1.billing_portal.sessions.create({
        "customer": current.customer, "return_url": PLANS,
    }).url}
