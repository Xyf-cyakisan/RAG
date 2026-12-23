"""Analyze failed retrieval queries using the same span IoU criterion."""

import argparse
import json
from pathlib import Path
from typing import Any


IOU_THRESHOLD = 0.05


def compute_iou(expected: dict[str, Any],
                retrieved: dict[str, Any]) -> float:
    """Calculate intersection-over-union for two source locations.

    Args:
        expected: Reference source location.
        retrieved: Retrieved source location to compare.

    Returns:
        The spans' intersection-over-union, or zero for different files.
    """
    if expected["file_path"] != retrieved["file_path"]:
        return 0.0

    start_a = expected["first_character_index"]
    end_a = expected["last_character_index"]
    start_b = retrieved["first_character_index"]
    end_b = retrieved["last_character_index"]

    intersection = max(0, min(end_a, end_b) - max(start_a, start_b))
    union = (end_a - start_a) + (end_b - start_b) - intersection
    return intersection / union if union > 0 else 0.0


def analyze(reference_path: Path, student_path: Path, k: int) -> None:
    """Report failed questions and compare their expected source spans.

    Args:
        reference_path: JSON file containing reference questions and sources.
        student_path: JSON file containing retrieved student sources.
        k: Number of top-ranked sources to evaluate for each question.

    Returns:
        None.
    """
    reference_data = json.loads(reference_path.read_text(encoding="utf-8"))
    student_data = json.loads(student_path.read_text(encoding="utf-8"))

    student_results = {
        result["question_id"]: result["retrieved_sources"]
        for result in student_data["search_results"]
    }

    failed = 0
    evaluated = 0
    total_recall = 0.0

    for question in reference_data["rag_questions"]:
        expected_sources = question.get("sources", [])
        if not expected_sources:
            continue

        evaluated += 1
        retrieved_sources = student_results.get(question["question_id"], [])
        found = sum(
            any(compute_iou(expected, source) >= IOU_THRESHOLD
                for source in retrieved_sources[:k])
            for expected in expected_sources
        )
        recall = found / len(expected_sources)
        total_recall += recall

        if recall == 1.0:
            continue

        failed += 1
        print("=" * 80)
        print(f"QUESTION : {question['question']}")
        print(f"ANSWER   : {question.get('answer', '')}")
        print(f"RECALL@{k} : {recall:.1%}")
        print("\nSOURCES ATTENDUES :")

        for expected in expected_sources:
            print(f"\n{expected['file_path']}")
            print(f"Position : {expected['first_character_index']}"
                  f" -> {expected['last_character_index']}")

            best_rank = next((
                rank for rank, source in enumerate(retrieved_sources, 1)
                if compute_iou(expected, source) >= IOU_THRESHOLD
            ), None)

            if best_rank is not None:
                print(f"Source correcte au rang {best_rank}")
            elif any(compute_iou(expected, source) > 0
                     for source in retrieved_sources):
                print("Passage partiellement trouve, IoU insuffisante")
            elif any(source["file_path"] == expected["file_path"]
                     for source in retrieved_sources):
                print("Bon fichier, mais mauvais passage")
            else:
                print("Fichier absent des resultats")

        print("\nSOURCES TROUVEES :")
        for rank, source in enumerate(retrieved_sources, 1):
            best_iou = max(compute_iou(expected, source)
                           for expected in expected_sources)
            print(f"{rank}. {source['file_path']}")
            print(f"   Position : {source['first_character_index']}"
                  f" -> {source['last_character_index']}")
            print(f"   IoU : {best_iou:.4f}")

    print("=" * 80)
    print(f"Questions evaluees : {evaluated}")
    print(f"Questions en echec : {failed}")
    if evaluated:
        print(f"Recall@{k} : {total_recall / evaluated:.2%}")
    else:
        print("Aucune question avec source de reference.")


def main() -> None:
    """Parse command-line options and analyze the selected dataset.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["docs", "code"], nargs="?",
                        default="docs")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--student", type=Path)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be positive")

    filename = f"dataset_{args.dataset}_public.json"
    reference = args.reference or (
        Path("data/datasets/AnsweredQuestions") / filename
    )
    student = args.student or (
        Path("data/output/search_results/UnansweredQuestions") / filename
    )
    try:
        analyze(reference, student, args.k)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
