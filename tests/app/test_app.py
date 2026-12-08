def test_home_page(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.get("/")
    assert response.status_code == 200
    assert "Doxa" in response.text
    assert "TrierOps" in response.text
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "DENY"
    assert response.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "default-src 'self'" in (response.headers.get("Content-Security-Policy") or "")


def test_predict_success(fastapi_client) -> None:
    client, mock_pipeline = fastapi_client
    response = client.post("/predict", data={"text": "Great movie!"})
    assert response.status_code == 200
    mock_pipeline.run_prediction_pipeline.assert_called_once_with("Great movie!")


def test_predict_empty_input_returns_422_envelope(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.post("/predict", data={"text": ""})
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "VALIDATION_ERROR"
    assert "detail" in payload


def test_predict_whitespace_input_returns_422_envelope(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.post("/predict", data={"text": "   \n\t  "})
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "HTTP_422"


def test_predict_unhandled_error_returns_500_envelope(fastapi_client) -> None:
    client, mock_pipeline = fastapi_client
    mock_pipeline.run_prediction_pipeline.side_effect = RuntimeError("boom")
    response = client.post("/predict", data={"text": "test review"})
    assert response.status_code == 500
    payload = response.json()
    assert payload["detail"] == "Internal server error"
    assert payload["code"] == "INTERNAL_ERROR"
    assert payload["request_id"]


def test_predict_too_long_returns_422_envelope(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.post("/predict", data={"text": "a" * 10001})
    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "VALIDATION_ERROR"


def test_predict_browser_html_error_renders_alert(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.post("/predict", data={"text": ""}, headers={"Accept": "text/html"})
    assert response.status_code == 422
    assert 'role="alert"' in response.text


def test_healthz_endpoint(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readyz_endpoint(fastapi_client) -> None:
    client, mock_pipeline = fastapi_client
    mock_pipeline._model = None
    mock_pipeline._vectorizer = None
    unready = client.get("/readyz")
    assert unready.status_code == 503
    assert unready.json() == {"status": "not_ready"}

    mock_pipeline._model = object()
    mock_pipeline._vectorizer = object()
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}


def test_metrics_endpoint(fastapi_client) -> None:
    client, _ = fastapi_client
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "app_request_count" in response.text
