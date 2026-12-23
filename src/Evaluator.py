from .data_models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults
    )


class Evaluator:
    """Measure retrieval quality against annotated source locations."""

    @staticmethod
    def __check_intersection(stud_chunk: MinimalSource,
                             expected_chunk: MinimalSource) -> bool:
        """Check whether two source spans overlap enough to count as a hit.

        Args:
            stud_chunk: Retrieved source location.
            expected_chunk: Reference source location.

        Returns:
            Whether the spans share a file and have an IoU of at least 0.05.
        """
        if stud_chunk.file_path != expected_chunk.file_path:
            return False
        intersection = max(
            0,
            min(stud_chunk.last_character_index + 1,
                expected_chunk.last_character_index + 1)
            - max(stud_chunk.first_character_index,
                  expected_chunk.first_character_index)
        )
        length_stud = (stud_chunk.last_character_index + 1
                       - stud_chunk.first_character_index)
        length_answer = (expected_chunk.last_character_index + 1
                         - expected_chunk.first_character_index)
        union = (length_answer + length_stud) - intersection
        if intersection == 0:
            return False
        if intersection / union >= 0.05:
            return True
        else:
            return False

    @staticmethod
    def evaluate_sources(
        student_search_results: StudentSearchResults,
            given_dataset: RagDataset
                        ) -> list[float]:
        """Calculate mean per-question source recall at k values 1, 3, 5, 10.

        Args:
            student_search_results: Retrieved sources for each question.
            given_dataset: Questions and their expected source locations.

        Returns:
            Recall scores ordered by k: 1, 3, 5, and 10.

        Raises:
            ValueError: If paired question identifiers do not match.
            TypeError: If a reference question is not answered.
        """
        if not given_dataset.rag_questions:
            raise ValueError("No given questions to check")
        ks: dict[int, list[float]] = {
            1: [],
            3: [],
            5: [],
            10: []
        }
        for (stud_question,
             answered_question) in zip(student_search_results.search_results,
                                       given_dataset.rag_questions):
            if stud_question.question_id != answered_question.question_id:
                raise ValueError("Evaluation cannot proceed because of "
                                 "comparaison between differents questions"
                                 f"IDS ('{stud_question.question_id}' != "
                                 f"'{answered_question.question_id}')")
            if not isinstance(answered_question, AnsweredQuestion):
                raise TypeError("dataset_path needs"
                                " AnsweredQuestion objects.")
            min_cross = False
            for k in ks.keys():
                key_k = k
                if k > len(stud_question.retrieved_sources):
                    k = len(stud_question.retrieved_sources)
                to_check = stud_question.retrieved_sources[:k]
                if not answered_question.sources:
                    ks[key_k].append(True)
                    continue
                all_passed = []
                for expected_source in answered_question.sources:
                    min_cross = any(Evaluator.__check_intersection(
                        source, expected_source) for source
                        in to_check
                        )
                    all_passed.append(min_cross)
                ks[key_k].append(float(all_passed.count(True)
                                       / len(all_passed)))
        results = []
        if (len(student_search_results.search_results)
           < len(given_dataset.rag_questions)):
            rest = given_dataset.rag_questions[len(ks[3]):]
            for key_k in ks.keys():
                ks[key_k].extend([0] * len(rest))
        for key_k in ks.keys():
            results.append(float(sum(ks[key_k])
                                 / len(ks[key_k])))
        return results
