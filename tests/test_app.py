"""Integration tests for the Flask image classifier web app."""

from __future__ import annotations

import io
import json

import pytest
from PIL import Image

import app as flask_module


def _make_png_bytes(color=(120, 180, 220), size=(64, 64)) -> io.BytesIO:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture()
def client():
    flask_module.app.config["TESTING"] = True
    with flask_module.app.test_client() as test_client:
        yield test_client


def test_health_and_home_page(client):
    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"CIFAR-10" in res_home.data

    res_health = client.get("/health")
    assert res_health.status_code == 200
    data = res_health.get_json()
    assert data["status"] == "ok"


def test_api_models_and_samples(client):
    res_models = client.get("/api/models")
    assert res_models.status_code == 200
    payload = res_models.get_json()
    assert "models" in payload
    assert len(payload["classes"]) == 10

    res_samples = client.get("/api/samples")
    assert res_samples.status_code == 200
    assert "samples" in res_samples.get_json()


def test_predict_rejects_missing_and_invalid_files(client):
    res_empty = client.post("/api/predict", data={})
    assert res_empty.status_code == 400

    res_bad_ext = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res_bad_ext.status_code == 400

    res_corrupt = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(b"not a valid png"), "fake.png")},
        content_type="multipart/form-data",
    )
    assert res_corrupt.status_code == 400


def test_predict_valid_image_when_models_exist(client):
    models_data = client.get("/api/models").get_json()
    if not models_data["models"]:
        pytest.skip("No trained models registered yet.")

    res = client.post(
        "/api/predict",
        data={"image": (_make_png_bytes(), "test.png"), "gradcam": "true"},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["mode"] == "single"
    assert data["predicted_class"] in models_data["classes"]
    assert len(data["probabilities"]) == 10
    assert data["gradcam"] is not None
    assert data["gradcam"]["overlay_data_url"].startswith("data:image/png;base64,")

    res_cmp = client.post(
        "/api/predict",
        data={"image": (_make_png_bytes(), "test.png"), "compare_all": "true", "gradcam": "false"},
        content_type="multipart/form-data",
    )
    assert res_cmp.status_code == 200
    cmp_data = res_cmp.get_json()
    assert cmp_data["mode"] == "compare"
    assert len(cmp_data["results"]) == len(models_data["models"])


def test_metrics_and_eda_endpoints_when_present(client):
    if flask_module.METRICS_PATH.exists():
        res = client.get("/api/metrics")
        assert res.status_code == 200
        body = json.loads(res.data)
        assert "best_model" in body and "models" in body
    if flask_module.EDA_REPORT_PATH.exists():
        res = client.get("/api/eda")
        assert res.status_code == 200
        body = json.loads(res.data)
        assert "integrity_checks" in body
