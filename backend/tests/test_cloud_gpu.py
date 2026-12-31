from app.execution.gpu import _make_inputs, _reference


def test_fused_gpu_reference_exercises_both_relu_branches():
    operation = "fused_add_multiply_relu"
    result = _reference(operation, _make_inputs(operation, 65536))
    assert (result == 0).any()
    assert (result > 0).any()
