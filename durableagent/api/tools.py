"""Endpoints for inspecting registered tools."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from durableagent.schemas import ToolRead
from durableagent.tools import ToolRegistry, get_tool_registry

router = APIRouter(prefix="/tools", tags=["tools"])


@router.get("", response_model=list[ToolRead])
def list_tools(
    registry: ToolRegistry = Depends(get_tool_registry),
) -> list[ToolRead]:
    """List all registered tools along with schemas, timeouts, and safety flags."""
    return [
        ToolRead(
            name=spec.name,
            description=spec.description,
            parameters=spec.parameters,
            timeout_seconds=spec.timeout_seconds,
            side_effecting=spec.side_effecting,
            requires_approval=spec.requires_approval,
        )
        for spec in registry.list_tools()
    ]
