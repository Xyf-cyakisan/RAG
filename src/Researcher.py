from .FileManager import FileManager

from .data_models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
import bm25s
import re
from pathlib import Path
from tqdm import tqdm


class Researcher:
    """Tokenize questions and retrieve relevant corpus chunks with BM25."""

    __KEYWORDS_PYTHON: set[str] = {
        "def",
        "class",
        "import",
        "from",
        "return",
        "if",
        "else",
        "elif",
        "for",
        "while",
        "try",
        "except",
        "with",
        "as",
        "pass",
        "none",
        "true",
        "false",
        "and",
        "or",
        "not",
        "in",
        "is",
        "lambda",
        "yield",
        "async",
        "await",
        "self",
    }

    @staticmethod
    def tokenize(
        texte: str, extension: str | None = None, min_len: int = 3
    ) -> list[str]:
        """Normalize text into searchable tokens.

        Args:
            texte: Text to tokenize.
            extension: Optional file extension for language-specific filters.
            min_len: Minimum accepted token length.

        Returns:
            Lowercase tokens that pass the length and keyword filters.
        """
        exclure_keywords = (
            Researcher.__KEYWORDS_PYTHON if extension == ".py" else {}
        )
        texte = re.sub(r"([a-z])([A-Z])", r"\1 \2", texte)
        texte = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", texte)

        texte = re.sub(r'[_\-./\\:@#()\[\]{}<>,;=!?|&*+%^~`"\']+', " ", texte)

        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", texte)
        tokens = [t.lower() for t in tokens]

        return [
            t
            for t in tokens
            if len(t) >= min_len and t not in exclure_keywords
        ]

    @staticmethod
    def search(
        query: str,
        retriever: bm25s.BM25,
        all_chunks: list[MinimalSource],
        k: int = 5,
    ) -> list[MinimalSource]:
        """Retrieve the top-k source locations for a query.

        Args:
            query: Question or text to search for.
            retriever: Indexed BM25 retriever.
            all_chunks: Source metadata ordered like the indexed documents.
            k: Maximum number of results to return.

        Returns:
            Retrieved source locations in ranking order.
        """
        query_tokens = [Researcher.tokenize(query)]

        indices, _ = retriever.retrieve(
            query_tokens,
            k=min(k, len(all_chunks)),
        )

        sources = []
        for chunk_index in indices[0]:
            source = all_chunks[int(chunk_index)]
            sources.append(source)

        return sources

    @staticmethod
    def search_dataset(
        dataset_path: Path,
        retriever: bm25s.BM25,
        all_chunks: list[MinimalSource],
        k: int = 10,
    ) -> StudentSearchResults:
        """Search every question in a JSON dataset.

        Args:
            dataset_path: Path to a dataset of unanswered questions.
            retriever: Indexed BM25 retriever.
            all_chunks: Source metadata ordered like the indexed documents.
            k: Maximum number of results to return per question.

        Returns:
            Search results with question identifiers and retrieved sources.
        """
        dataset_file = Path(dataset_path)
        dataset = FileManager.get_json_data(RagDataset, dataset_file)

        results = []

        for question in tqdm(
            dataset.rag_questions,
            desc="Researching sources",
            unit="question",
        ):
            sources = Researcher.search(
                query=question.question,
                retriever=retriever,
                all_chunks=all_chunks,
                k=k,
            )

            results.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=sources,
                )
            )

        output = StudentSearchResults(
            search_results=results,
            k=k,
        )
        return output
