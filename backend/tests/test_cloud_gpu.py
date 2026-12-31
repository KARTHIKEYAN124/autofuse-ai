from app.execution.gpu import _make_inputs, _reference


def test_fused_gpu_reference_exercises_both_relu_branches():
    operation = "fused_add_multiply_relu"
    result = _reference(operation, _make_inputs(operation, 65536))
    assert (result == 0).any()
    assert (result > 0).any()


def test_cloud_access_requires_explicit_sandbox_opt_in(monkeypatch):
    from app.cloud_gpu import enabled
    monkeypatch.setenv("AUTOFUSE_GPU_URL", "https://worker.example.com")
    monkeypatch.setenv("AUTOFUSE_GPU_TOKEN", "test-token")
    monkeypatch.delenv("AUTOFUSE_BILLING_MODE", raising=False)
    monkeypatch.delenv("GPU_ALLOW_SANDBOX", raising=False)
    assert not enabled()
    monkeypatch.setenv("GPU_ALLOW_SANDBOX", "1")
    assert enabled()
