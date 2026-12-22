from .data_models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults
    )


class Evaluator:
    @staticmethod
    def __check_intersection(stud_chunk: MinimalSource,
                             expected_chunk: MinimalSource) -> bool:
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
        ks: dict[int, list[bool]] = {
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
            for pk, k in zip([0] + list(ks.keys()), ks.keys()):
                key_k = k
                if min_cross is True:
                    ks[key_k].append(min_cross)
                    continue
                if k > len(stud_question.retrieved_sources):
                    k = len(stud_question.retrieved_sources)
                to_check = stud_question.retrieved_sources[pk:k]
                for source in to_check:
                    if not answered_question.sources:
                        raise ValueError("Question '"
                                         f"{answered_question.question}'"
                                         " has no source to check.")
                    min_cross = all(Evaluator.__check_intersection(
                        source, expected_source) for expected_source
                        in answered_question.sources
                        )
                    if min_cross:
                        break
                ks[key_k].append(min_cross)
        results = []
        for key_k in ks.keys():
            results.append(float(ks[key_k].count(True)
                           / len(ks[key_k])))
        return results
