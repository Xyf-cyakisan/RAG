import ast
from pathlib import Path
from typing import Callable

from src.FileManager import FileManager
from .data_models import MinimalSource
import tqdm


class Chunker:
    """Split supported source files into indexed character-range chunks."""

    @staticmethod
    def __get_file_cutter(file_type: str
                          ) -> Callable[[Path, int], list[MinimalSource]]:
        """Select the chunking function for a file type.

        Args:
            file_type: File category, such as ``PYTHON`` or ``MARKDOWN``.

        Returns:
            A function that chunks a file of the requested type.

        Raises:
            KeyError: If the file type is not supported.
        """
        return {
            "TEXT": Chunker.__cut_file,
            "MARKDOWN": Chunker.__cut_file,
            "PYTHON": Chunker.__cut_python_file
        }[file_type]

    @staticmethod
    def get_chunks(max_chunk_size: int) -> list[MinimalSource]:
        """Chunk supported files under the raw corpus directory.

        Args:
            max_chunk_size: Maximum target width for each chunk.

        Returns:
            Source locations for all chunks found in the corpus.
        """
        chunks: list[MinimalSource] = []
        files = [path for path in Path("data/raw").rglob("*") if
                 path.name.endswith((".py", ".md", ".txt"))]
        for path in tqdm.tqdm(files, desc="Chunking all data files",
                              unit="file"):
            chunks.extend(Chunker.__get_file_cutter(
                Chunker.__get_file_type(path))(
                    path, max_chunk_size))
        return chunks

    @staticmethod
    def __get_file_type(file: Path) -> str:
        """Determine the chunking category from a file extension.

        Args:
            file: Path whose extension determines its file category.

        Returns:
            ``PYTHON``, ``MARKDOWN``, or ``TEXT``.
        """
        if file.name.endswith(".py"):
            return "PYTHON"
        elif file.name.endswith(".md"):
            return "MARKDOWN"
        else:
            return "TEXT"

    @staticmethod
    def __cut_file(file: Path, max_chunk_size: int) -> list[MinimalSource]:
        """Split a text file at paragraph boundaries with overlapping spans.

        Args:
            file: Text or Markdown file to split.
            max_chunk_size: Maximum target width for each chunk.

        Returns:
            Source locations describing the generated chunks.
        """
        chunks = []
        try:
            text = FileManager.read_file(file)
        except PermissionError:
            return []
        len_text = len(text)
        start = 0
        last_end = None
        while True:
            if start + max_chunk_size - 1 >= len_text:
                end = len_text
            elif text[start:start + max_chunk_size].rfind("\n\n") != -1:
                end = start + text[start:start + max_chunk_size].rfind("\n\n")
                if last_end == end:
                    end = start + max_chunk_size - 1
            else:
                end = start + max_chunk_size - 1
            chunks.append(
                MinimalSource(file_path=file.as_posix(),
                              first_character_index=start,
                              last_character_index=end)
            )
            if end == len_text:
                break
            start = (end + 1) - ((end - start) // 8 if (end - start) //
                                 8 != 0 else 0)
            last_end = end
        return chunks

    @staticmethod
    def __cut_python_file(file: Path, max_chunk_size: int
                          ) -> list[MinimalSource]:
        """Split top-level Python definitions into bounded source spans.

        If the file cannot be parsed, it is chunked as plain text instead.

        Args:
            file: Python source file to split.
            max_chunk_size: Maximum target width for each chunk.

        Returns:
            Source locations describing the generated chunks.

        Raises:
            ValueError: If a parsed definition has no end line.
        """
        try:
            source = FileManager.read_file(file)
        except PermissionError:
            return []
        try:
            tree = ast.parse(source, filename=str(file))
        except SyntaxError:
            return Chunker.__cut_file(file, max_chunk_size)
        chunks: list[MinimalSource] = []
        length = [0]
        for line in source.splitlines(keepends=True):
            length.append(length[-1] + len(line))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef,
                                 ast.AsyncFunctionDef)):
                first_line = node.lineno
                if node.decorator_list:
                    first_line = node.decorator_list[0].lineno
                end_line = node.end_lineno
                if not isinstance(end_line, int):
                    raise ValueError("Unknown error encountered while"
                                     f" cutting python file '{file}'")
                start = length[first_line - 1]
                end = length[end_line]
                for chunk_s in range(start, end, max_chunk_size):
                    if (chunk_s + max_chunk_size - 1) >= end:
                        chunk_e = end
                    else:
                        chunk_e = chunk_s + max_chunk_size - 1
                    chunks.append(MinimalSource(
                        file_path=file.as_posix(),
                        first_character_index=chunk_s,
                        last_character_index=chunk_e)
                                                )
        return chunks
