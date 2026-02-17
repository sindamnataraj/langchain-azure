import os
from typing import Any, Callable, Iterator, Optional, Union

import pytest
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContainerClient
from azure.storage.fileshare import ShareServiceClient
from langchain_core.documents.base import Document

from langchain_azure_storage.document_loaders import (
    AzureBlobStorageLoader,
    AzureFilesLoader,
)
from tests.utils import (
    CustomCSVLoader,
    get_datalake_test_blobs,
    get_expected_documents,
    get_expected_file_documents,
    get_first_column_csv_loader,
    get_test_blobs,
    get_test_files,
)


@pytest.fixture(scope="session")
def account_url() -> str:
    account_url = os.getenv("AZURE_STORAGE_ACCOUNT_URL")
    if account_url is None:
        raise ValueError(
            "AZURE_STORAGE_ACCOUNT_URL environment variable must be set for "
            "integration tests."
        )
    return account_url


@pytest.fixture(scope="session")
def container_name() -> str:
    return "document-loader-tests"


@pytest.fixture(scope="session")
def blob_service_client(account_url: str) -> BlobServiceClient:
    return BlobServiceClient(
        account_url=account_url, credential=DefaultAzureCredential()
    )


@pytest.fixture(scope="session", autouse=True)
def container_client(
    blob_service_client: BlobServiceClient, container_name: str
) -> Iterator[ContainerClient]:
    container_client = blob_service_client.get_container_client(container_name)
    container_client.create_container()
    yield container_client
    container_client.delete_container()


@pytest.fixture(scope="session", autouse=True)
def upload_blobs_to_container(
    container_client: ContainerClient,
) -> None:
    for blob in get_test_blobs():
        blob_client = container_client.get_blob_client(blob["blob_name"])
        blob_client.upload_blob(blob["blob_content"], overwrite=True)


@pytest.mark.parametrize(
    "blob_names,prefix",
    [
        ([], None),
        (None, None),
        (None, "text"),
        ("directory/test_file.txt", None),
        (["directory/test_file.txt", "json_file.json", "csv_file.csv"], None),
    ],
)
def test_lazy_load(
    blob_names: Optional[Union[str, list[str]]],
    prefix: Optional[str],
    account_url: str,
    container_name: str,
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
) -> None:
    loader = create_azure_blob_storage_loader(blob_names=blob_names, prefix=prefix)
    expected_documents_list = get_expected_documents(
        get_test_blobs(blob_names, prefix), account_url, container_name
    )
    assert list(loader.lazy_load()) == expected_documents_list


def test_lazy_load_with_loader_factory(
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
    expected_custom_csv_documents: list[Document],
) -> None:
    loader = create_azure_blob_storage_loader(
        blob_names="csv_file.csv",
        loader_factory=CustomCSVLoader,
    )
    assert list(loader.lazy_load()) == expected_custom_csv_documents


def test_lazy_load_with_loader_factory_configurations(
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
    expected_custom_csv_documents_with_columns: list[Document],
) -> None:
    loader = create_azure_blob_storage_loader(
        blob_names="csv_file.csv",
        loader_factory=get_first_column_csv_loader,
    )
    assert list(loader.lazy_load()) == expected_custom_csv_documents_with_columns


@pytest.mark.parametrize(
    "blob_names,prefix",
    [
        ([], None),
        (None, None),
        (None, "text"),
        ("directory/test_file.txt", None),
        (["directory/test_file.txt", "json_file.json", "csv_file.csv"], None),
    ],
)
async def test_alazy_load(
    blob_names: Optional[Union[str, list[str]]],
    prefix: Optional[str],
    account_url: str,
    container_name: str,
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
) -> None:
    loader = create_azure_blob_storage_loader(blob_names=blob_names, prefix=prefix)
    expected_documents_list = get_expected_documents(
        get_test_blobs(blob_names, prefix), account_url, container_name
    )
    assert [doc async for doc in loader.alazy_load()] == expected_documents_list


async def test_alazy_load_with_loader_factory(
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
    expected_custom_csv_documents: list[Document],
) -> None:
    loader = create_azure_blob_storage_loader(
        blob_names="csv_file.csv",
        loader_factory=CustomCSVLoader,
    )
    assert [doc async for doc in loader.alazy_load()] == expected_custom_csv_documents


async def test_alazy_load_with_loader_factory_configurations(
    create_azure_blob_storage_loader: Callable[..., AzureBlobStorageLoader],
    expected_custom_csv_documents_with_columns: list[Document],
) -> None:
    loader = create_azure_blob_storage_loader(
        blob_names="csv_file.csv",
        loader_factory=get_first_column_csv_loader,
    )
    assert [
        doc async for doc in loader.alazy_load()
    ] == expected_custom_csv_documents_with_columns


class TestDataLakeDirectoryFiltering:
    @pytest.fixture(scope="class")
    def datalake_account_url(self) -> str:
        datalake_account_url = os.getenv("AZURE_DATALAKE_ACCOUNT_URL")
        if datalake_account_url is None:
            raise ValueError(
                "AZURE_DATALAKE_ACCOUNT_URL environment variable must be set for "
                "this test."
            )
        return datalake_account_url

    @pytest.fixture(scope="class")
    def datalake_container_name(self) -> str:
        return "document-loader-tests"

    @pytest.fixture(scope="class")
    def datalake_blob_service_client(
        self, datalake_account_url: str
    ) -> BlobServiceClient:
        return BlobServiceClient(
            account_url=datalake_account_url, credential=DefaultAzureCredential()
        )

    @pytest.fixture(scope="class")
    def datalake_container_setup(
        self,
        datalake_blob_service_client: BlobServiceClient,
    ) -> Iterator[None]:
        container_client = datalake_blob_service_client.get_container_client(
            "document-loader-tests"
        )
        container_client.create_container()
        for blob in get_datalake_test_blobs():
            blob_client = container_client.get_blob_client(blob["blob_name"])
            blob_client.upload_blob(blob["blob_content"], overwrite=True)

        yield
        container_client.delete_container()

    def test_datalake_excludes_directories(
        self,
        container_name: str,
        datalake_account_url: str,
        datalake_container_setup: Iterator[None],
    ) -> None:
        loader = AzureBlobStorageLoader(
            account_url=datalake_account_url,
            container_name=container_name,
        )
        expected_documents_list = get_expected_documents(
            get_datalake_test_blobs(), datalake_account_url, container_name
        )
        assert list(loader.lazy_load()) == expected_documents_list

    async def test_async_datalake_excludes_directories(
        self,
        container_name: str,
        datalake_account_url: str,
        datalake_container_setup: Iterator[None],
    ) -> None:
        loader = AzureBlobStorageLoader(
            account_url=datalake_account_url,
            container_name=container_name,
        )
        expected_documents_list = get_expected_documents(
            get_datalake_test_blobs(), datalake_account_url, container_name
        )
        assert [doc async for doc in loader.alazy_load()] == expected_documents_list


# ============================================================================
# Azure Files Loader Integration Tests
# ============================================================================


@pytest.fixture(scope="session")
def files_account_url() -> str:
    account_url = os.getenv("AZURE_FILES_ACCOUNT_URL")
    if account_url is None:
        raise ValueError(
            "AZURE_FILES_ACCOUNT_URL environment variable must be set for "
            "integration tests."
        )
    return account_url


@pytest.fixture(scope="session")
def files_share_name() -> str:
    return "document-loader-tests"


@pytest.fixture(scope="session")
def share_service_client(files_account_url: str) -> ShareServiceClient:
    return ShareServiceClient(
        account_url=files_account_url, credential=DefaultAzureCredential()
    )


@pytest.fixture(scope="session", autouse=True)
def share_client(
    share_service_client: ShareServiceClient, files_share_name: str
) -> Iterator[ShareServiceClient]:
    share_client = share_service_client.get_share_client(files_share_name)
    share_client.create_share()
    yield share_client
    share_client.delete_share()


@pytest.fixture(scope="session", autouse=True)
def upload_files_to_share(
    share_service_client: ShareServiceClient,
    files_share_name: str,
) -> None:
    share_client = share_service_client.get_share_client(files_share_name)
    for file in get_test_files():
        # Create directory if needed
        file_path = file["file_path"]
        if "/" in file_path:
            directory_path = file_path.rsplit("/", 1)[0]
            directory_client = share_client.get_directory_client(directory_path)
            if not directory_client.exists():
                directory_client.create_directory()

        file_client = share_client.get_file_client(file_path)
        file_client.upload_file(file["file_content"])


@pytest.fixture
def create_azure_files_loader_integration(
    files_account_url: str, files_share_name: str
) -> Callable[..., AzureFilesLoader]:
    def _create_azure_files_loader(**kwargs: Any) -> AzureFilesLoader:
        return AzureFilesLoader(
            files_account_url,
            files_share_name,
            **kwargs,
        )

    return _create_azure_files_loader


@pytest.mark.parametrize(
    "file_paths,directory_path",
    [
        ([], None),
        (None, None),
        (None, "directory"),
        ("directory/test_file.txt", None),
        (["directory/test_file.txt", "json_file.json", "csv_file.csv"], None),
    ],
)
def test_files_lazy_load(
    file_paths: Optional[Union[str, list[str]]],
    directory_path: Optional[str],
    files_account_url: str,
    files_share_name: str,
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths=file_paths, directory_path=directory_path
    )
    expected_documents_list = get_expected_file_documents(
        get_test_files(file_paths, directory_path), files_account_url, files_share_name
    )
    assert list(loader.lazy_load()) == expected_documents_list


def test_files_lazy_load_with_loader_factory(
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
    expected_custom_csv_file_documents: list[Document],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths="csv_file.csv",
        loader_factory=CustomCSVLoader,
    )
    assert list(loader.lazy_load()) == expected_custom_csv_file_documents


def test_files_lazy_load_with_loader_factory_configurations(
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
    expected_custom_csv_file_documents_with_columns: list[Document],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths="csv_file.csv",
        loader_factory=get_first_column_csv_loader,
    )
    assert list(loader.lazy_load()) == expected_custom_csv_file_documents_with_columns


@pytest.mark.parametrize(
    "file_paths,directory_path",
    [
        ([], None),
        (None, None),
        (None, "directory"),
        ("directory/test_file.txt", None),
        (["directory/test_file.txt", "json_file.json", "csv_file.csv"], None),
    ],
)
async def test_files_alazy_load(
    file_paths: Optional[Union[str, list[str]]],
    directory_path: Optional[str],
    files_account_url: str,
    files_share_name: str,
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths=file_paths, directory_path=directory_path
    )
    expected_documents_list = get_expected_file_documents(
        get_test_files(file_paths, directory_path), files_account_url, files_share_name
    )
    assert [doc async for doc in loader.alazy_load()] == expected_documents_list


async def test_files_alazy_load_with_loader_factory(
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
    expected_custom_csv_file_documents: list[Document],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths="csv_file.csv",
        loader_factory=CustomCSVLoader,
    )
    assert [
        doc async for doc in loader.alazy_load()
    ] == expected_custom_csv_file_documents


async def test_files_alazy_load_with_loader_factory_configurations(
    create_azure_files_loader_integration: Callable[..., AzureFilesLoader],
    expected_custom_csv_file_documents_with_columns: list[Document],
) -> None:
    loader = create_azure_files_loader_integration(
        file_paths="csv_file.csv",
        loader_factory=get_first_column_csv_loader,
    )
    assert [
        doc async for doc in loader.alazy_load()
    ] == expected_custom_csv_file_documents_with_columns

