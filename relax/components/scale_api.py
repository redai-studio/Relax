# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Shared HTTP request and response models for elastic inference services."""

from typing import List, Optional

from pydantic import BaseModel, Field


class CancelResponse(BaseModel):
    """Response model for cancel operation."""

    request_id: str
    status: str
    message: str


class CancelAllScaleOutRequestsRequest(BaseModel):
    """Request model for cancel all scale-out requests."""

    model_name: Optional[str] = Field(None, description="Filter: only cancel requests for this model")
    status_filter: Optional[str] = Field(None, description="Filter: only cancel requests with this status")
    dry_run: bool = Field(False, description="If true, preview what would be cancelled without actually cancelling")


class CancelAllScaleOutRequestsResponse(BaseModel):
    """Response model for cancel all scale-out requests."""

    succeeded: List[str] = Field(..., description="List of cancelled request IDs")
    skipped: List[dict] = Field(  # pyright: ignore[reportMissingTypeArgument]
        ..., description="List of requests that couldn't be cancelled, with reasons"
    )
    total_count: int = Field(..., description="Total requests matching filters")
    dry_run: bool = Field(..., description="Whether this was a dry-run")
    filters: dict = Field(..., description="Filters that were applied")  # pyright: ignore[reportMissingTypeArgument]


class ScaleInAPIRequest(BaseModel):
    """API request model for scale-in operation."""

    model_name: str = Field(default="default", description="Target model name")
    num_replicas: int = Field(
        default=0,
        ge=0,
        description="Target number of remaining replicas after scale-in. If > 0, takes priority over engine_urls.",
    )
    engine_urls: List[str] = Field(
        default_factory=list,
        description="Engine URLs to remove (e.g., ['http://localhost:30000', 'http://localhost:30001'])",
    )
    force: bool = Field(default=False, description="Force removal without waiting for drain")
    timeout_secs: Optional[float] = Field(default=None, gt=0, description="Total timeout for the operation")
    dry_run: bool = Field(default=False, description="Preview which engines would be removed without removing them")
