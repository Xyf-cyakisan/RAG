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
    def research_best_chunk(
        chunks: list[MinimalSource],
        k: int,
        dataset_path: Path,
        retriever: bm25s.BM25,
    ) -> StudentSearchResults:
        text_chunks = FileManager.get_txt_chunks(chunks)
        token_chunks = [
            Researcher.tokenize(text, Path(source.file_path).suffix)
            + Researcher.tokenize(Path(source.file_path).name) * 10
            for source, text in zip(chunks, text_chunks)
        ]
        retriever.index(token_chunks)
        return Researcher.search_dataset(
            dataset_path=dataset_path,
            retriever=retriever,
            all_chunks=chunks,
            k=k,
        )

    @staticmethod
    def search(
        query: str,
        retriever: bm25s.BM25,
        all_chunks: list[MinimalSource],
        k: int = 5,
    ) -> list[MinimalSource]:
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
