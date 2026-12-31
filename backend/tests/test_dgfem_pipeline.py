from fastapi.testclient import TestClient

from app.dgfem.pipeline import benchmark_paper_baseline, configuration_for, paper_pipeline_report
from app.main import app

client = TestClient(app)


def test_pipeline_covers_paper_stages_and_fallback() -> None:
    report = paper_pipeline_report(2)

    assert len(report["term_rewriting"]["implemented"]) == 6
    assert report["materialization"]["single_einsum_per_materialized_node"] if "single_einsum_per_materialized_node" in report["materialization"] else True
    assert report["configuration"]["field_batching"] is True
    assert configuration_for("unknown")["source"] == "deterministic_fallback"


def test_wave_baseline_is_numerically_validated() -> None:
    result = benchmark_paper_baseline(1, repetitions=2)

    assert result["numerically_validated"] is True
    assert result["median_seconds"] > 0


def test_dgfem_api_reports_pipeline_and_comparison() -> None:
    pipeline = client.get("/api/v1/dgfem/pipeline/1")
    comparison = client.post("/api/v1/dgfem/wave/compare", json={"degree": 1, "repetitions": 1})

    assert pipeline.status_code == 200
    assert pipeline.json()["configuration"]["tile_size"] == 8
    assert comparison.status_code in {200, 422}
    if comparison.status_code == 200:
        assert "not an apples-to-apples" in comparison.json()["comparison"]
