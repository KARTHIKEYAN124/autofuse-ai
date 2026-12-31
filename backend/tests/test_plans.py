from types import SimpleNamespace

import pytest

from app.billing import active
from app.core.limits import validate_workload


def test_pro_limit():
    with pytest.raises(ValueError):
        validate_workload("add", 65537, 3)
    validate_workload("add", 1000000, 3, pro=True)
    for operation, size in [("multiply", 65537), ("add", 1000001)]:
        with pytest.raises(ValueError):
            validate_workload(operation, size, 3, pro=True)


def test_subscription_requires_paid_active_sandbox():
    checkout = SimpleNamespace(livemode=False, status="complete", payment_status="paid",
                               metadata={"plan": "autofuse-pro-9"}, subscription=SimpleNamespace(status="active"))
    assert active(checkout)
    assert not active(None)
    checkout.subscription.status = "canceled"
    assert not active(checkout)
    checkout.subscription.status = "active"
    checkout.payment_status = "unpaid"
    assert not active(checkout)
