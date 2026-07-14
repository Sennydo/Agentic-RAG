from pydantic import BaseModel, Field
from typing import Any


# Canonical data model for one chunk ("block") of a parsed document.
# A RagBlock is the smallest embeddable unit (paragraph, list, code block, ...)
# and carries its text plus the metadata needed to trace it back to the source
# (id, originating file, block type, heading breadcrumb, line numbers, etc.).
class RagBlock(BaseModel):
    id: str
    source_path: str
    block_type: str
    text: str
    heading_path: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)  # No line info
