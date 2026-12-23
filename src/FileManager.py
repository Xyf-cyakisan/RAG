from pathlib import Path
from typing import Any
from pydantic import BaseModel
import json
from .data_models import MinimalSource


class FileManager:
    """Read corpus files and serialize or load project data."""

    @staticmethod
    def read_file(file_path: Path) -> str:
        """Read a text file from the corpus.

        Args:
            file_path: Path to the file to read.

        Returns:
            The file contents as text.

        Raises:
            FileNotFoundError: If the file does not exist.
            PermissionError: If the file cannot be read.
        """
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
        """Write Pydantic model data to a JSON file.

        Parent directories are created when they do not already exist.

        Args:
            file: Destination JSON path.
            datas: A model or list of models to serialize.

        Returns:
            None.
        """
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
        """Load indexed source-location metadata from disk.

        Returns:
            The source locations stored in ``data/processed/indices.json``.

        Raises:
            FileNotFoundError: If the index metadata has not been created.
            PermissionError: If the metadata file cannot be read.
        """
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
        """Parse and validate a JSON file as a Pydantic model.

        Args:
            py_cls: Model class used to validate the JSON data.
            file_path: JSON file to read.

        Returns:
            The validated model instance.

        Raises:
            FileNotFoundError: If the JSON file does not exist.
            PermissionError: If the JSON file cannot be read.
        """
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
        """Read text spans corresponding to source locations.

        Args:
            og_chunks: Source locations whose text should be retrieved.

        Returns:
            Text for each location, in the same order as the input.

        Raises:
            FileNotFoundError: If a source file does not exist.
            PermissionError: If a source file cannot be read.
        """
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
