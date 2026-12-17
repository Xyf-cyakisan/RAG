from pathlib import Path
import uuid
from .Evaluator import Evaluator
from .Answerer import Answerer
from .data_models import (MinimalSearchResults,
                          MinimalSource, RagDataset, StudentSearchResults)
from .Researcher import Researcher
from .Chunker import Chunker
from .JsonManager import JsonManager
import bm25s


class RAGCLI:
    @staticmethod
    def __set_bm25s(chunks: list[MinimalSource]) -> bm25s.BM25:
        bm25 = bm25s.BM25()
        text_chunks = JsonManager.get_txt_chunks(chunks)
        token_chunks = [
            Researcher.tokenize(text, Path(source.file_path).suffix)
            + Researcher.tokenize(Path(source.file_path).name) * 10
            for source, text in zip(chunks, text_chunks)
        ]
        bm25.index(token_chunks)
        return bm25

    @staticmethod
    def index(max_chunk_size: int = 2000) -> str:
        if max_chunk_size > 2000 or max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be between 1 and 2000.")
        chunks = Chunker.get_chunks(max_chunk_size)
        JsonManager.write_in_json(
            "data/processed/indices.json", chunks
        )
        return (f"{len(chunks)} chunks created.\nSaved in "
                "'data/processed/indices.json'")

    @staticmethod
    def search(query: str, k: int = 5) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        chunks = JsonManager.get_indices()
        retriever = RAGCLI.__set_bm25s(chunks)
        JsonManager.write_in_json(
            Path(
                "data/output/search_results"
                "/UnansweredQuestions/single_query.json"
            ),
            MinimalSearchResults(
                question_id="\\",
                question=query,
                retrieved_sources=Researcher.search(
                    query, retriever, chunks, k
                ),
            ),
        )
        return (
            "Saved in 'data/output/search_results"
            "/UnansweredQuestions/single_query.json'"
        )

    @staticmethod
    def search_dataset(
        dataset_path: str = Path(
            "data/datasets/UnansweredQuestions/" "dataset_docs_public.json"
        ),
        k: int = 5,
        save_directory: str = Path(
            "data/output/search_results" "/UnansweredQuestions"
        ),
    ) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        dataset_path = (
            Path(dataset_path)
            if isinstance(dataset_path, str)
            else dataset_path
        )
        save_directory = (
            Path(save_directory)
            if isinstance(save_directory, str)
            else save_directory
        )
        chunks = JsonManager.get_indices()
        retriever = RAGCLI.__set_bm25s(chunks)
        save_file = save_directory.as_posix() + "/" + dataset_path.name
        JsonManager.write_in_json(
            save_file,
            Researcher.research_best_chunk(chunks, k, dataset_path, retriever)
        )
        return f"Saved in '{save_file}'"

    @staticmethod
    def answer(query: str, k: int = 5) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        chunks = JsonManager.get_indices()
        retriever = RAGCLI.__set_bm25s(chunks)
        best_chunks = Researcher.search(query, retriever, chunks, k)
        text_sources = JsonManager.get_txt_chunks(best_chunks)
        tokenizer, llm = Answerer.get_tokenizer_and_llm()
        answer = Answerer.get_answer(
            str(uuid.uuid4()), query, best_chunks, text_sources, tokenizer, llm
        )
        JsonManager.write_in_json(
            "data/output/search_results_and_answer/single_query.json", answer
        )
        return (
            answer.answer + "\n\n" + "Saved in 'data/output/"
            "search_results_and_answer/single_query.json'"
        )

    @staticmethod
    def answer_dataset(
        student_search_results_path: Path = Path(
            "data/output/search_results/"
            "UnansweredQuestions/"
            "dataset_docs_public.json"
        ),
        save_directory: Path = Path("data/output/search_results_and_answer"),
    ) -> str:
        student_search_results_path = (
            Path(student_search_results_path)
            if isinstance(student_search_results_path, str)
            else student_search_results_path
        )
        save_directory = (
            Path(save_directory)
            if isinstance(save_directory, str)
            else save_directory
        )
        chunks = JsonManager.get_indices()
        save_file = (
            save_directory.as_posix() + "/" + student_search_results_path.name
        )
        JsonManager.write_in_json(
            save_file,
            Answerer.get_answer_dataset(student_search_results_path, chunks),
        )
        return f"Saved in '{save_file}'"

    @staticmethod
    def evaluate(student_search_results_path: Path, dataset_path: Path) -> str:
        student_search_results_path = Path(student_search_results_path)
        dataset_path = Path(dataset_path)
        student_search_results = JsonManager.get_json_data(
            StudentSearchResults, student_search_results_path
        )
        given_dataset = JsonManager.get_json_data(RagDataset, dataset_path)
        evaluation = Evaluator.evaluate_sources(
            student_search_results, given_dataset
        )
        results_str = ""
        for k, percentage in zip([1, 3, 5, 10], evaluation):
            results_str += (
                f"Recall@{k}: {percentage} "
                f"({str(int(percentage * 100))}%)"
                f" {"\n" if k != 10 else ""}"
            )
        return (
            "Evaluated Questions: "
            f"{len(student_search_results.search_results)}\n"
            f"{results_str}"
        )
