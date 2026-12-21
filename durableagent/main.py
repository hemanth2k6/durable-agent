"""FastAPI application entrypoint for DurableAgent."""

from fastapi import Depends, FastAPI, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from durableagent import __version__
from durableagent.api.agents import router as agents_router
from durableagent.api.runs import router as runs_router
from durableagent.api.tools import router as tools_router
from durableagent.db import get_db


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

    application.include_router(agents_router)
    application.include_router(runs_router)
    application.include_router(tools_router)
    return application


app = create_app()
