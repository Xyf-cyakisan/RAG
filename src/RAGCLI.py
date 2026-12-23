from pathlib import Path
import uuid
from .Evaluator import Evaluator
from .Answerer import Answerer
from .data_models import (MinimalSearchResults, RagDataset,
                          StudentSearchResults)
from .Researcher import Researcher
from .Chunker import Chunker
from .FileManager import FileManager
import bm25s


class RAGCLI:
    """Expose indexing, retrieval, answering, and evaluation commands."""

    @staticmethod
    def __set_bm25s() -> bm25s.BM25:
        """Load the persisted BM25 index.

        Returns:
            The loaded BM25 retriever.
        """
        return bm25s.BM25.load("data/processed/bm25s")

    @staticmethod
    def index(max_chunk_size: int = 2000) -> str:
        """Chunk the corpus and persist its BM25 index.

        Args:
            max_chunk_size: Maximum chunk width, from 100 to 2000 characters.

        Returns:
            A message describing the number of chunks saved.

        Raises:
            TypeError: If ``max_chunk_size`` is not an integer.
            ValueError: If ``max_chunk_size`` is outside the supported range.
        """
        if type(max_chunk_size) is not int:
            raise TypeError("'max_chunk_size' must be an integer.")
        if max_chunk_size > 2000 or max_chunk_size <= 99:
            raise ValueError("max_chunk_size must be between 100 and 2000.")
        chunks = Chunker.get_chunks(max_chunk_size)
        bm25 = bm25s.BM25()
        text_chunks = FileManager.get_txt_chunks(chunks)
        token_chunks = [
            Researcher.tokenize(text, Path(source.file_path).suffix)
            + Researcher.tokenize(Path(source.file_path).name) * 10
            for source, text in zip(chunks, text_chunks)
        ]
        bm25.index(token_chunks)
        bm25.save("data/processed/bm25s")
        FileManager.write_in_json(
            Path("data/processed/indices.json"), chunks
        )
        return (f"{len(chunks)} chunks created.\nSaved in "
                "'data/processed/indices.json'")

    @staticmethod
    def search(query: str, k: int = 5,
               save_directory: str = "data/output/search_results"
               "/UnansweredQuestions") -> str:
        """Retrieve and save the top-k sources for one query.

        Args:
            query: Question to search for.
            k: Maximum number of sources to retrieve.
            save_directory: Directory where ``single_query.json`` is written.

        Returns:
            A message identifying the saved search-results file.

        Raises:
            TypeError: If an argument has an invalid type.
            ValueError: If the query is empty or k is not positive.
        """
        if (type(query) is not str or type(k) is not int or
           type(save_directory) is not str):
            raise TypeError("'query' must be a string and 'k' must"
                            " be an integer.")
        p_save_directory = Path(save_directory + "/single_query.json")
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        chunks = FileManager.get_indices()
        retriever = RAGCLI.__set_bm25s()
        FileManager.write_in_json(
            p_save_directory,
            MinimalSearchResults(
                question_id=str(uuid.uuid4()),
                question=query,
                retrieved_sources=Researcher.search(
                    query, retriever, chunks, k
                ),
            ),
        )
        return (
            f"Saved in '{p_save_directory}'"
        )

    @staticmethod
    def search_dataset(
        dataset_path: str = (
            "data/datasets/UnansweredQuestions/dataset_docs_public.json"),
        k: int = 5,
        save_directory: str = (
            "data/output/search_results/UnansweredQuestions")) -> str:
        """Retrieve sources for every question in a dataset.

        Args:
            dataset_path: JSON dataset containing the questions.
            k: Maximum number of sources to retrieve per question.
            save_directory: Directory for the results JSON; created if needed.

        Returns:
            A message identifying the saved search-results file.

        Raises:
            TypeError: If an argument has an invalid type.
            ValueError: If k is not positive.
            FileNotFoundError: If the dataset or index files are missing.
        """
        if (type(dataset_path) is not str or
           type(k) is not int or
           type(save_directory) is not str):
            raise TypeError("'dataset_path' and 'save_directory'"
                            " must be paths, 'k' must be an integer.")
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        p_dataset_path = Path(dataset_path)
        p_save_directory = Path(save_directory)
        if not p_dataset_path.exists():
            raise FileNotFoundError("Given path do not exist.")
        chunks = FileManager.get_indices()
        retriever = RAGCLI.__set_bm25s()
        save_file = p_save_directory.as_posix() + "/" + p_dataset_path.name
        FileManager.write_in_json(
            Path(save_file),
            Researcher.search_dataset(p_dataset_path, retriever,
                                      chunks, k)
        )
        return f"Saved in '{save_file}'"

    @staticmethod
    def answer(query: str, k: int = 5,
               save_directory: str = "data/output/search_results_and_answer"
               ) -> str:
        """Retrieve context, generate an answer, and save the result.

        Args:
            query: Question to answer.
            k: Maximum number of sources to retrieve for context.
            save_directory: Directory where ``single_query.json`` is written.

        Returns:
            The generated answer and the output-file location.

        Raises:
            TypeError: If an argument has an invalid type.
            ValueError: If the query is empty or k is not positive.
        """
        if (type(query) is not str or type(k) is not int
           or type(save_directory) is not str):
            raise TypeError("'query' and 'save_directory' must be strings and "
                            "'k' must be an integer.")
        p_save_directory = Path(save_directory + "/single_query.json")
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        chunks = FileManager.get_indices()
        retriever = RAGCLI.__set_bm25s()
        best_chunks = Researcher.search(query, retriever, chunks, k)
        text_sources = FileManager.get_txt_chunks(best_chunks)
        tokenizer, pipe = Answerer.get_tokenizer_and_pipeline()
        answer = Answerer.get_answer(
            str(uuid.uuid4()), query, best_chunks, text_sources, tokenizer,
            pipe
        )
        FileManager.write_in_json(
            p_save_directory,
            answer
        )
        return (
            answer.answer + "\n\n" + f"Saved in '{p_save_directory}'"
        )

    @staticmethod
    def answer_dataset(
        student_search_results_path: str = (
            "data/output/search_results/"
            "UnansweredQuestions/"
            "dataset_docs_public.json"
        ),
        save_directory: str = ("data/output/search_results_and_answer"),
    ) -> str:
        """Generate answers for a saved dataset of search results.

        Args:
            student_search_results_path: JSON file containing search results.
            save_directory: Directory where the answered JSON is written.

        Returns:
            A message identifying the saved answer file.

        Raises:
            TypeError: If an argument has an invalid type.
            FileNotFoundError: If the search-results file does not exist.
        """
        if (type(student_search_results_path) is not str or
           type(save_directory) is not str):
            raise TypeError("'student_search_results_path' and "
                            "'save_directory'"
                            " must be paths.")
        p_student_search_results_path = Path(student_search_results_path)
        p_save_directory = Path(save_directory)
        if not p_student_search_results_path.exists():
            raise FileNotFoundError("Given path do not exist.")
        save_file = (
            p_save_directory.as_posix() + "/" +
            p_student_search_results_path.name
        )
        FileManager.write_in_json(
            Path(save_file),
            Answerer.get_answer_dataset(p_student_search_results_path),
        )
        return f"Saved in '{save_file}'"

    @staticmethod
    def evaluate(student_search_results_path: str, dataset_path: str) -> str:
        """Evaluate retrieved sources against an answered dataset.

        Args:
            student_search_results_path: JSON file containing search results.
            dataset_path: JSON file containing reference questions and sources.

        Returns:
            Recall at 1, 3, 5, and 10 for the supplied questions.

        Raises:
            TypeError: If a path argument is not a string.
            FileNotFoundError: If either input file does not exist.
        """
        if (type(student_search_results_path) is not str or
           type(dataset_path) is not str):
            raise TypeError("'student_search_results_path' and "
                            "'dataset_path'"
                            " must be paths.")
        p_student_search_results_path = Path(student_search_results_path)
        p_dataset_path = Path(dataset_path)
        if (not p_dataset_path.exists() or
           not p_student_search_results_path.exists()):
            raise FileNotFoundError("Given paths do not exist.")
        student_search_results = FileManager.get_json_data(
            StudentSearchResults, p_student_search_results_path
        )
        given_dataset = FileManager.get_json_data(RagDataset, p_dataset_path)
        evaluation = Evaluator.evaluate_sources(
            student_search_results, given_dataset
        )
        results_str = ""
        for k, percentage in zip([1, 3, 5, 10], evaluation):
            results_str += (
                f"Recall@{k}: {percentage} "
                f"({str(round(float(percentage * 100), 1))}%)"
                f" {"\n" if k != 10 else ""}"
            )
        return (f"Questions evaluated {len(given_dataset.rag_questions)}:\n"
                + results_str)
