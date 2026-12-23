import uuid
from pydantic import BaseModel, Field
from typing import List


class MinimalSource(BaseModel):
    """Identify a character range in a corpus file."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question without a reference answer or sources."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question with its answer and reference sources."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a collection of answered or unanswered questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Represent ranked source locations returned for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent search results augmented with a generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Represent search results for a dataset and the requested k value."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent answered search results for a dataset."""

    search_results: List[MinimalAnswer]
    k: int
