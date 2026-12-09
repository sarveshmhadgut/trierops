import asyncio
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache

import psutil
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.logger import logging, shutdown_logging
from src.pipeline.prediction_pipeline import PredictionPipeline

_PROCESS = psutil.Process(os.getpid())
_PREDICT_SEMAPHORE = threading.BoundedSemaphore(16)
_is_shutting_down = False


@lru_cache(maxsize=1)
def get_pipeline() -> PredictionPipeline:
    """Return a lazily initialized singleton PredictionPipeline."""
    return PredictionPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Preheat inference artifacts on startup and flush logs on shutdown."""
    global _is_shutting_down
    _is_shutting_down = False
    try:
        await asyncio.to_thread(get_pipeline().preheat)
    except Exception as e:
        logging.warning("Preheat failed: %s", e)
    yield
    _is_shutting_down = True
    shutdown_logging()


app = FastAPI(title="Doxa Sentiment API (TrierOps)", lifespan=lifespan)


@app.middleware("http")
async def add_security_headers(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attach request ID and defensive HTTP security headers to every response."""
    raw_request_id = request.headers.get("X-Request-ID", "")
    request_id = (
        raw_request_id
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", raw_request_id)
        else uuid.uuid4().hex[:12]
    )
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers.setdefault("X-Request-ID", request_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "form-action 'self'; frame-ancestors 'none'",
    )
    response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
    response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


class ErrorResponse(BaseModel):
    """Uniform JSON error envelope."""

    detail: str
    code: str
    request_id: str | None = None


class HealthResponse(BaseModel):
    """Health and readiness probe response."""

    status: str


def _wants_html(request: Request) -> bool:
    return "text/html" in request.headers.get("accept", "")


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def _request_id(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def _submitted_text(request: Request) -> str:
    return str(getattr(request.state, "submitted_text", ""))


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exception: StarletteHTTPException) -> Response:
    ERROR_COUNT.labels(type=type(exception).__name__, endpoint=_route_label(request)).inc()
    if _wants_html(request):
        return templates.TemplateResponse(
            request,
            "index.html",
            {"result": None, "text": _submitted_text(request), "error": str(exception.detail)},
            status_code=exception.status_code,
        )
    return JSONResponse(
        status_code=exception.status_code,
        content=ErrorResponse(
            detail=str(exception.detail),
            code=f"HTTP_{exception.status_code}",
            request_id=_request_id(request),
        ).model_dump(),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exception: RequestValidationError
) -> Response:
    ERROR_COUNT.labels(type=type(exception).__name__, endpoint=_route_label(request)).inc()
    if _wants_html(request):
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "result": None,
                "text": _submitted_text(request),
                "error": "Please enter between 1 and 10,000 characters.",
            },
            status_code=422,
        )
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            detail="Invalid request payload",
            code="VALIDATION_ERROR",
            request_id=_request_id(request),
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exception: Exception) -> Response:
    request_id = _request_id(request)
    logging.exception("Unhandled error [request_id=%s]", request_id)
    ERROR_COUNT.labels(type=type(exception).__name__, endpoint=_route_label(request)).inc()
    if _wants_html(request):
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "result": None,
                "text": _submitted_text(request),
                "error": "Something went wrong while analyzing your review. Please try again.",
            },
            status_code=500,
        )
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            detail="Internal server error",
            code="INTERNAL_ERROR",
            request_id=request_id,
        ).model_dump(),
    )


# Mount static files
app.mount("/static", StaticFiles(directory="app/static"), name="static")

templates = Jinja2Templates(directory="app/templates")

registry = CollectorRegistry()

REQUEST_COUNT = Counter(
    "app_request_count",
    "Total number of requests to the app",
    ["method", "endpoint"],
    registry=registry,
)
REQUEST_LATENCY = Histogram(
    "app_request_latency_seconds",
    "Latency of requests in seconds",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    registry=registry,
)
PREDICTION_COUNT = Counter(
    "model_prediction_count",
    "Count of predictions for each class",
    ["prediction"],
    registry=registry,
)
INPUT_LENGTH = Histogram(
    "app_input_length_chars",
    "Length of input text in characters",
    buckets=[0, 50, 100, 200, 500, 1000, 2000, 5000, float("inf")],
    registry=registry,
)
ERROR_COUNT = Counter(
    "app_error_count",
    "Total number of errors",
    ["type", "endpoint"],
    registry=registry,
)
MEMORY_USAGE = Gauge(
    "app_memory_usage_bytes",
    "Memory usage of the application in bytes",
    registry=registry,
)


def update_system_metrics() -> None:
    memory_info = _PROCESS.memory_info()
    MEMORY_USAGE.set(memory_info.rss)


@app.get(
    "/",
    response_class=HTMLResponse,
    summary="Render home page",
    tags=["UI"],
    responses={500: {"model": ErrorResponse}},
)
def home(request: Request) -> Response:
    REQUEST_COUNT.labels(method="GET", endpoint="/").inc()
    start_time = time.time()

    try:
        update_system_metrics()
        return templates.TemplateResponse(request, "index.html", {"result": None, "text": ""})
    except Exception:
        raise
    finally:
        REQUEST_LATENCY.labels(endpoint="/").observe(time.time() - start_time)


@app.post(
    "/predict",
    response_class=HTMLResponse,
    summary="Predict review sentiment",
    tags=["Inference"],
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
@app.post(
    "/api/v1/predict",
    response_class=HTMLResponse,
    summary="Predict review sentiment (v1)",
    tags=["Inference"],
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict(request: Request, text: str = Form(..., min_length=1, max_length=10000)) -> Response:
    REQUEST_COUNT.labels(method="POST", endpoint="/predict").inc()

    t0 = time.time()
    try:
        request.state.submitted_text = text[:10000]
        if not text.strip():
            raise HTTPException(status_code=422, detail="Review text cannot be blank")

        INPUT_LENGTH.observe(len(text))

        if not _PREDICT_SEMAPHORE.acquire(timeout=5.0):
            raise HTTPException(status_code=503, detail="Server busy, please retry")
        try:
            prediction = get_pipeline().run_prediction_pipeline(text)
        finally:
            _PREDICT_SEMAPHORE.release()

        PREDICTION_COUNT.labels(prediction=str(prediction)).inc()
        update_system_metrics()

        if _wants_html(request):
            return templates.TemplateResponse(
                request, "index.html", {"result": prediction, "text": text}
            )
        return JSONResponse(status_code=200, content={"prediction": prediction})
    except Exception:
        raise
    finally:
        REQUEST_LATENCY.labels(endpoint="/predict").observe(time.time() - t0)


@app.get(
    "/healthz",
    response_model=HealthResponse,
    summary="Liveness health probe",
    tags=["Observability"],
)
async def healthz() -> JSONResponse:
    return JSONResponse(status_code=200, content={"status": "ok"})


@app.get(
    "/readyz",
    response_model=HealthResponse,
    summary="Readiness probe",
    tags=["Observability"],
    responses={503: {"model": HealthResponse}},
)
async def readyz() -> JSONResponse:
    if _is_shutting_down:
        return JSONResponse(status_code=503, content={"status": "shutting_down"})
    pipeline = await asyncio.to_thread(get_pipeline)
    if (
        getattr(pipeline, "_model", None) is not None
        and getattr(pipeline, "_vectorizer", None) is not None
    ):
        return JSONResponse(status_code=200, content={"status": "ready"})
    return JSONResponse(status_code=503, content={"status": "not_ready"})


@app.get(
    "/metrics",
    summary="Expose Prometheus metrics",
    tags=["Observability"],
    responses={500: {"model": ErrorResponse}},
)
async def metrics() -> Response:
    update_system_metrics()
    return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn

    logging.info("Starting FastAPI app...")
    uvicorn.run(app, host="0.0.0.0", port=8080)

__all__ = [
    "app",
    "lifespan",
    "get_pipeline",
    "ErrorResponse",
    "HealthResponse",
    "update_system_metrics",
    "home",
    "predict",
    "healthz",
    "readyz",
    "metrics",
]
