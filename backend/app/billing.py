"""Browser-scoped Stripe sandbox subscriptions for the hosted workbench."""
import os
import re
import secrets

from fastapi import APIRouter, HTTPException, Request

from app.hosted import cache

router = APIRouter(prefix="/billing")
PLANS = "https://autofuse-ai-theta.vercel.app/plans"


def client():
    from stripe import StripeClient

    key = os.getenv("STRIPE_SECRET_KEY", "")
    if not key.startswith(("sk_test_", "rk_test_")):
        raise HTTPException(503, "Stripe sandbox checkout is unavailable.")
    return StripeClient(key)


def session(request: Request):
    token = request.headers.get("X-AutoFuse-Session", "")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", token):
        return None
    with cache() as redis:
        identifier = redis.get("autofuse:billing:" + token)
    if not identifier:
        return None
    return client().v1.checkout.sessions.retrieve(
        identifier.decode(), {"expand": ["subscription"]}
    )


def active(checkout):
    return bool(
        checkout and not checkout.livemode and checkout.status == "complete"
        and checkout.payment_status == "paid" and checkout.subscription
        and checkout.subscription.status == "active"
        and checkout.metadata.get("plan") == "autofuse-pro-9"
    )


@router.get("/plan")
def plan(request: Request):
    return {"pro": active(session(request)), "test_mode": True}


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
        redis.setex("autofuse:billing:" + token, 90 * 86400, created.id)
    return {"url": created.url, "token": token}


@router.post("/portal")
def portal(request: Request):
    current = session(request)
    if not active(current):
        raise HTTPException(403, "An active Pro subscription is required.")
    return {"url": client().v1.billing_portal.sessions.create({
        "customer": current.customer, "return_url": PLANS,
    }).url}
