from pathlib import Path
from typing import Any
from pydantic import BaseModel
import json
from .data_models import MinimalSource


class JsonManager:
    @staticmethod
    def write_in_json(file_name: str, datas: list[BaseModel] | BaseModel
                      ) -> None:
        file = Path(file_name)
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(datas, list):
            to_dump = [data.model_dump(mode="json") for
                       data in datas]
        else:
            to_dump = datas.model_dump(mode="json")
        with open(file, "w") as output_file:
            json.dump(to_dump, output_file, indent=4)

    @staticmethod
    def get_indices() -> list[MinimalSource]:
        try:
            with open(
                "data/processed/indices.json", encoding="utf-8"
            ) as indice_file:
                return [MinimalSource(**chunk)
                        for chunk in json.load(indice_file)]
        except FileNotFoundError:
            raise FileNotFoundError("Warning, 'data/processed/indices.json'"
                                    " file not found, please run 'make index' "
                                    "or 'python3 -m index' commands first.")
        except KeyError:
            raise KeyError("Warning, 'data/processed/indices.json' all "
                           "keys not found.")

    @staticmethod
    def get_json_data(py_cls: BaseModel, file_path: Path) -> Any:
        return py_cls.model_validate_json(
            file_path.read_text(encoding="utf-8")
        )

    @staticmethod
    def get_txt_chunks(og_chunks: list[MinimalSource]) -> list[str]:
        text_chunks = []
        for chunk in og_chunks:
            with open(chunk.file_path, "r") as file:
                text_chunks.append(file.read()[
                    chunk.first_character_index:
                    chunk.last_character_index + 1])
        return text_chunks
