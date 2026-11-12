
from pydantic import BaseModel, Field
from typing import List


class SourceCitation(BaseModel):
    source: str = Field(description="Source document filename")
    page_number: int = Field(description="Page number in the PDF")
    excerpt: str = Field(
        description="Relevant supporting text from the retrieved document"
    )


class RAGResponse(BaseModel):
    """Structured RAG response."""

    answer: str = Field(description="The answer to the question")
    confidence: str = Field(description="high, medium, or low")
    sources_used: List[SourceCitation] = Field(
        description="Sources that directly support the answer"
    )
