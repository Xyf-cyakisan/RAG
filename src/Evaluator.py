from .data_models import AnsweredQuestion, RagDataset, StudentSearchResults


class Evaluator:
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
                    if (source.file_path
                       != answered_question.sources[0].file_path):
                        continue
                    else:
                        answer_source = answered_question.sources[0]
                        intersection = max(
                            0,
                            min(source.last_character_index,
                                answer_source.last_character_index)
                            - max(source.first_character_index,
                                  answer_source.first_character_index)
                        )
                        length_stud = (source.last_character_index
                                       - source.first_character_index)
                        length_answer = (answer_source.last_character_index
                                         - answer_source.first_character_index)
                        union = (length_answer + length_stud) - intersection
                        if intersection == 0:
                            continue
                        else:
                            if intersection / union >= 0.05:
                                min_cross = True
                                break
                ks[key_k].append(min_cross)
        results = []
        for key_k in ks.keys():
            results.append(float(ks[key_k].count(True)
                           / len(ks[key_k])))
        return results
