import csv
from typing import Any, Iterable, Iterator, Optional, Union
from unittest.mock import MagicMock

from azure.storage.blob import BlobProperties
from azure.storage.fileshare import FileProperties
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents.base import Document

_TEST_BLOBS: list[dict[str, Any]] = [
    {
        "blob_name": "csv_file.csv",
        "blob_content": "col1,col2\nval1,val2\nval3,val4",
    },
    {
        "blob_name": "directory/test_file.txt",
        "blob_content": "test content",
    },
    {
        "blob_name": "json_file.json",
        "blob_content": "{'test': 'test content'}",
    },
]

_TEST_DATALAKE_BLOBS: list[dict[str, Any]] = [
    *_TEST_BLOBS,
    {
        "blob_name": "directory",
        "blob_content": "",
        "metadata": {"hdi_isfolder": "true"},
    },
]

_TEST_FILES: list[dict[str, Any]] = [
    {
        "file_path": "csv_file.csv",
        "file_content": "col1,col2\nval1,val2\nval3,val4",
    },
    {
        "file_path": "directory/test_file.txt",
        "file_content": "test content",
    },
    {
        "file_path": "json_file.json",
        "file_content": "{'test': 'test content'}",
    },
]


# This custom CSV loader follows the langchain_community.document_loaders.CSVLoader
# interface. We are not directly using it to avoid adding langchain_community as a
# dependency for this package.
class CustomCSVLoader(BaseLoader):
    def __init__(
        self,
        file_path: str,
        content_columns: Optional[list[str]] = None,
    ):
        self.file_path = file_path
        self.content_columns = content_columns

    def lazy_load(self) -> Iterator[Document]:
        with open(self.file_path, "r", encoding="utf-8") as file:
            csv_reader = csv.DictReader(file)
            for row in csv_reader:
                if self.content_columns is not None:
                    content = "\n".join(
                        f"{key}: {row[key]}"
                        for key in self.content_columns
                        if key in row
                    )
                else:
                    content = "\n".join(f"{key}: {value}" for key, value in row.items())
                yield Document(
                    page_content=content, metadata={"source": self.file_path}
                )


def get_first_column_csv_loader(file_path: str) -> CustomCSVLoader:
    return CustomCSVLoader(
        file_path=file_path,
        content_columns=["col1"],
    )


def get_expected_documents(
    blobs: list[dict[str, Any]], account_url: str, container_name: str
) -> list[Document]:
    expected_documents_list = []
    for blob in blobs:
        expected_documents_list.append(
            Document(
                page_content=blob["blob_content"],
                metadata={
                    "source": f"{account_url}/{container_name}/{blob['blob_name']}"
                },
            )
        )
    return expected_documents_list


def get_test_blobs(
    blob_names: Optional[Union[str, Iterable[str]]] = None, prefix: Optional[str] = None
) -> list[dict[str, str]]:
    return _get_test_blobs(_TEST_BLOBS, blob_names, prefix)


def get_datalake_test_blobs(
    blob_names: Optional[Union[str, Iterable[str]]] = None,
    prefix: Optional[str] = None,
    include_directories: Optional[bool] = False,
) -> list[dict[str, Any]]:
    if not include_directories:
        return get_test_blobs(blob_names, prefix)
    return _get_test_blobs(_TEST_DATALAKE_BLOBS, blob_names, prefix)


def get_test_mock_blobs(blob_list: list[dict[str, Any]]) -> list[MagicMock]:
    mock_blobs = []
    for blob in blob_list:
        mock_blob = MagicMock(spec=BlobProperties)
        mock_blob.name = blob["blob_name"]
        mock_blob.size = len(blob["blob_content"])
        mock_blob.metadata = blob.get("metadata", None)
        mock_blobs.append(mock_blob)

    return mock_blobs


def _get_test_blobs(
    blob_list: list[dict[str, Any]],
    blob_names: Optional[Union[str, Iterable[str]]] = None,
    prefix: Optional[str] = None,
) -> list[dict[str, Any]]:
    if blob_names is not None:
        if isinstance(blob_names, str):
            blob_names = [blob_names]
        updated_list = []
        for name in blob_names:
            for blob in blob_list:
                if blob["blob_name"] == name:
                    updated_list.append(
                        {
                            **blob,
                            "size": len(blob["blob_content"]),
                            "metadata": blob.get("metadata", None),
                        }
                    )
                    break
        return updated_list

    prefix_blob_list = (
        [blob for blob in blob_list if blob["blob_name"].startswith(prefix)]
        if prefix
        else blob_list
    )
    return [
        {
            **blob,
            "size": len(blob["blob_content"]),
            "metadata": blob.get("metadata", None),
        }
        for blob in prefix_blob_list
    ]
     


# Azure Files test utilities
def get_expected_file_documents(
    files: list[dict[str, Any]], account_url: str, share_name: str
) -> list[Document]:
    expected_documents_list = []
    for file in files:
        expected_documents_list.append(
            Document(
                page_content=file["file_content"],
                metadata={
                    "source": f"{account_url}/{share_name}/{file['file_path']}",
                    "share_name": share_name,
                    "file_path": file["file_path"],
                },
            )
        )
    return expected_documents_list


def get_test_files(
    file_paths: Optional[Union[str, Iterable[str]]] = None,
    directory_path: Optional[str] = None,
) -> list[dict[str, str]]:
    return _get_test_files(_TEST_FILES, file_paths, directory_path)


def get_test_mock_files(file_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mock_files = []
    for file in file_list:
        # Azure Files SDK returns dictionaries, not FileProperties objects
        mock_file = {
            "name": file["file_path"],
            "is_directory": False,
            "size": len(file["file_content"]),
        }
        mock_files.append(mock_file)

    return mock_files


def _get_test_files(
    file_list: list[dict[str, Any]],
    file_paths: Optional[Union[str, Iterable[str]]] = None,
    directory_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    if file_paths is not None:
        if isinstance(file_paths, str):
            file_paths = [file_paths]
        updated_list = []
        for path in file_paths:
            for file in file_list:
                if file["file_path"] == path:
                    updated_list.append(
                        {
                            **file,
                            "size": len(file["file_content"]),
                        }
                    )
                    break
        return updated_list

    directory_file_list = (
        [
            file
            for file in file_list
            if file["file_path"].startswith(directory_path + "/")
        ]
        if directory_path
        else file_list
    )
    return [
        {
            **file,
            "size": len(file["file_content"]),
        }
        for file in directory_file_list
    ]
