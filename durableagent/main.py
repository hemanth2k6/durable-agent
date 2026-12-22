"""FastAPI application entrypoint for DurableAgent."""

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from durableagent import __version__
from durableagent.api.agents import router as agents_router
from durableagent.api.runs import router as runs_router
from durableagent.api.tools import router as tools_router
from durableagent.db import get_db
from durableagent.metrics import render_metrics
from durableagent.ui import UI_HTML


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="DurableAgent",
        version=__version__,
        description="Durable agent runtime backed by PostgreSQL and an OpenAI-compatible LLM gateway.",
    )

    @application.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @application.get("/ready", tags=["health"])
    def ready(db: Session = Depends(get_db)) -> dict[str, str]:
        """Readiness probe verifying database connectivity."""
        try:
            db.execute(text("SELECT 1"))
        except SQLAlchemyError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database unavailable",
            ) from exc
        return {"status": "ok", "database": "ok"}

    @application.get("/metrics", tags=["observability"])
    def metrics(db: Session = Depends(get_db)) -> Response:
        """Prometheus metrics exposition endpoint."""
        payload, content_type = render_metrics(db)
        return Response(content=payload, media_type=content_type)

    @application.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """Redirect root to the minimal run timeline UI."""
        return RedirectResponse(url="/ui")

    @application.get("/ui", response_class=HTMLResponse, tags=["ui"])
    def run_timeline_ui() -> HTMLResponse:
        """Serve the minimal run timeline UI."""
        return HTMLResponse(content=UI_HTML)

    application.include_router(agents_router)
    application.include_router(runs_router)
    application.include_router(tools_router)
    return application


app = create_app()
