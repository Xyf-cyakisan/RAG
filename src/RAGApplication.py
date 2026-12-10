from pathlib import Path
from .Evaluator import Evaluator
from .Answerer import Answerer
from .data_models import MinimalSearchResults, RagDataset, StudentSearchResults
from .Researcher import Researcher
from .Chunker import Chunker
from .JsonManager import JsonManager
import bm25s


class RAGApplication:
    @staticmethod
    def index(max_chunk_size: int = 2000) -> str:
        JsonManager.write_in_json(
            "data/processed/indices.json", Chunker.get_chunks(max_chunk_size)
        )
        return "Saved in 'data/processed/indices.json'"

    @staticmethod
    def search(query: str, k: int = 5) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        retriever = bm25s.BM25()
        chunks = JsonManager.get_indices()
        token_chunks = [
            Researcher.get_tokenizer(Path(source.file_path).suffix)(text)
            for source, text in zip(chunks, Researcher.get_txt_chunks(chunks))
        ]
        retriever.index(token_chunks)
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
        return ("Saved in 'data/output/search_results"
                "/UnansweredQuestions/single_query.json'")

    @staticmethod
    def search_dataset(
        dataset_path: str = Path("data/datasets/UnansweredQuestions/"
                                 "dataset_docs_public.json"),
        k: int = 5,
        save_directory: str = Path("data/output/search_results"
                                   "/UnansweredQuestions"),
    ) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        dataset_path = (Path(dataset_path) if
                        isinstance(dataset_path, str) else dataset_path)
        save_directory = (Path(save_directory) if
                          isinstance(save_directory, str) else save_directory)
        chunks = JsonManager.get_indices()
        save_file = save_directory.as_posix() + "/" + dataset_path.name
        JsonManager.write_in_json(
            save_file,
            Researcher.research_best_chunk(chunks, k, dataset_path),
        )
        return f"Saved in '{save_file}'"

    @staticmethod
    def answer(query: str, k: int = 5) -> str:
        if k <= 0:
            raise ValueError("k must be a positive integer and not 0.")
        if query == "":
            raise ValueError("Query must be a defined non empty string.")
        retriever = bm25s.BM25()
        chunks = JsonManager.get_indices()
        token_chunks = [
            Researcher.get_tokenizer(Path(source.file_path).suffix)(text)
            for source, text in zip(chunks, Researcher.get_txt_chunks(chunks))
        ]
        retriever.index(token_chunks)
        best_chunks = Researcher.search(
            query,
            retriever,
            chunks,
            k
        )
        text_sources = []
        for source in best_chunks:
            text_sources.append(Path(source.file_path).read_text(
            )[source.first_character_index: source.last_character_index + 1])
        tokenizer, llm = Answerer.get_tokenizer_and_llm()
        answer = Answerer.get_answer("None", query, best_chunks,
                                     text_sources, tokenizer, llm)
        JsonManager.write_in_json(
            "data/output/search_results_and_answer/single_query.json",
            answer)
        return (answer.answer + "\n\n" + "Saved in 'data/output/"
                "search_results_and_answer/single_query.json'")

    @staticmethod
    def answer_dataset(
        student_search_results_path: Path = Path("data/output/search_results/"
                                                 "UnansweredQuestions/"
                                                 "dataset_docs_public.json"),
        save_directory: Path = Path("data/output/search_results_and_answer")
    ) -> str:
        student_search_results_path = (Path(student_search_results_path) if
                                       isinstance(
                                           student_search_results_path, str)
                                       else student_search_results_path)
        save_directory = (Path(save_directory) if
                          isinstance(save_directory, str) else save_directory)
        chunks = JsonManager.get_indices()
        save_file = (save_directory.as_posix()
                     + "/" + student_search_results_path.name)
        JsonManager.write_in_json(
            save_file,
            Answerer.get_answer_dataset(student_search_results_path, chunks)
            )
        return f"Saved in '{save_file}'"

    @staticmethod
    def evaluate(
        student_search_results_path: Path, dataset_path: Path
    ) -> str:
        student_search_results_path = Path(student_search_results_path)
        dataset_path = Path(dataset_path)
        student_search_results = JsonManager.get_json_data(
            StudentSearchResults, student_search_results_path
        )
        given_dataset = JsonManager.get_json_data(
            RagDataset, dataset_path
        )
        evaluation = Evaluator.evaluate_sources(student_search_results,
                                                given_dataset)
        results_str = ""
        for k, percentage in zip([1, 3, 5, 10], evaluation):
            results_str += (f"Recall@{k}: {percentage} "
                            f"({str(percentage)[2:]}%)"
                            f" {"\n" if k != 10 else ""}")
        return ("Evaluated Questions: "
                f"{len(student_search_results.search_results)}\n"
                f"{results_str}")
