.SILENT: install run index search search_dataset answer answer_dataset evaluate clean fclean lint lint-strict debug

MAX_CHUNK_SIZE = 2000
K = 5
DATASET_PATH = "data/datasets/UnansweredQuestions/dataset_docs_public.json"
DATASET_E_PATH = "data/datasets/AnsweredQuestions/dataset_docs_public.json"
SAVE_DIRECTORY = "data/output/search_results/UnansweredQuestions"
STUDENT_SEARCH_RESULTS_PATH = "data/output/search_results/UnansweredQuestions/dataset_docs_public.json"
SAVE_A_DIRECTORY = "data/output/search_results_and_answer/"
COMMAND = "index"

install:
	uv sync

run:
	uv run python3 -m src $(COMMAND)

index:
	uv run python3 -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

search:
	uv run python3 -m src search "$(QUERY)" --k $(K) --save_directory $(SAVE_DIRECTORY)

search_dataset:
	uv run python3 -m src search_dataset --dataset_path "$(DATASET_PATH)" --k $(K) --save_directory "$(SAVE_DIRECTORY)"

answer:
	uv run python3 -m src answer "$(QUERY)" --k $(K) --save_directory $(SAVE_A_DIRECTORY)

answer_dataset:
	uv run python3 -m src answer_dataset  --student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH)" --save_directory "$(SAVE_A_DIRECTORY)"

evaluate:
	uv run python3 -m src evaluate  --student_search_results_path "$(STUDENT_SEARCH_RESULTS_PATH)" --dataset_path "$(DATASET_E_PATH)"

clean:
	rm -rf */*/*/__pycache__
	rm -rf */*/__pycache__
	rm -rf */__pycache__
	rm -rf __pycache__
	rm -rf */*/*/.mypy_cache
	rm -rf */*/.mypy_cache
	rm -rf */.mypy_cache
	rm -rf .mypy_cache
	rm -rf */*/*/.pytest_cache
	rm -rf */*/.pytest_cache
	rm -rf */.pytest_cache
	rm -rf .pytest_cache

fclean: clean
	rm -rf .venv
	rm -rf uv.lock
	uv cache clean

lint:
	uv run python -m flake8 . && printf '\033[1;32mFlake8 all good !\033[0m\n'; uv run python -m mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --follow-imports=silent

lint-strict:
	uv run python -m flake8 . && printf '\033[1;32mFlake8 all good !\033[0m\n'; uv run python -m mypy . --strict --follow-imports=silent

debug:
	uv run python -m pdb -m src $(COMMAND)