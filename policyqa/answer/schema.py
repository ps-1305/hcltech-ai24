"""The structured answer the LLM must return (validated JSON via Ollama's `format`)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Citation(BaseModel):
    evidence_id: str = Field(description="ID of the passage, exactly as given in square brackets")
    quote: str = Field(description="Words copied exactly from that passage that support the claim")


class Draft(BaseModel):
    answer: str = Field(description="Short answer with [1], [2] markers in the order of the citations. "
                                    "Empty if insufficient_evidence is true.")
    citations: list[Citation] = Field(default_factory=list)
    version_note: str = Field("", description="Which version is used; say if a passage is superseded or a draft")
    conflicts: list[str] = Field(default_factory=list,
                                 description="Rules in different documents that disagree, each naming both evidence IDs")
    insufficient_evidence: bool = Field(False, description="True if the passages do not answer the question")
    missing: str = Field("", description="If insufficient_evidence: what information is missing")
