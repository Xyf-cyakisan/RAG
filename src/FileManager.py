from pathlib import Path
from typing import Any
from pydantic import BaseModel
import json
from .data_models import MinimalSource


class FileManager:
    @staticmethod
    def read_file(file_path: Path) -> str:
        try:
            return file_path.read_text()
        except FileNotFoundError:
            raise FileNotFoundError(f"Warning, '{file_path}'"
                                    " file not found.")
        except PermissionError:
            raise PermissionError(f"'{file_path}' file is not "
                                  "accessible because of permissions.")

    @staticmethod
    def write_in_json(file: Path, datas: list[Any] | Any
                      ) -> None:
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(datas, list):
            to_dump = [data.model_dump(mode="json") for
                       data in datas]
        else:
            to_dump = datas.model_dump(mode="json")
        try:
            with open(file, "w") as output_file:
                json.dump(to_dump, output_file, indent=4)
        except PermissionError:
            raise PermissionError(f"'{file.as_posix()}' is not "
                                  "accesssible because of permissions.")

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
        except PermissionError:
            raise PermissionError("Indice file is not accessible because of "
                                  "permissions.")

    @staticmethod
    def get_json_data(py_cls: type[BaseModel], file_path: Path) -> Any:
        try:
            return py_cls.model_validate_json(
                file_path.read_text(encoding="utf-8")
            )
        except FileNotFoundError:
            raise FileNotFoundError(f"Warning, '{file_path.as_posix()}'"
                                    " file not found.")
        except PermissionError:
            raise PermissionError(f"'{file_path.as_posix()}' "
                                  "file is not accessible"
                                  " because of permissions.")

    @staticmethod
    def get_txt_chunks(og_chunks: list[MinimalSource]) -> list[str]:
        text_chunks = []
        for chunk in og_chunks:
            try:
                with open(chunk.file_path, "r") as file:
                    text_chunks.append(file.read()[
                        chunk.first_character_index:
                        chunk.last_character_index + 1])
            except FileNotFoundError:
                raise FileNotFoundError(f"Warning, '{chunk.file_path}'"
                                        " file not found.")
            except PermissionError:
                raise PermissionError(f"'{chunk.file_path}' file is not "
                                      "accessible because of permissions.")
        return text_chunks
