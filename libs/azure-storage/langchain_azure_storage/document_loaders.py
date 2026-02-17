"""Azure Storage document loaders for Blob Storage and File Storage."""

import os
import tempfile
from contextlib import asynccontextmanager
from importlib import metadata
from typing import (
    AsyncIterator,
    Callable,
    Iterable,
    Iterator,
    Optional,
    Union,
    get_args,
)

import azure.core.credentials
import azure.core.credentials_async
import azure.identity
import azure.identity.aio
from azure.storage.blob import BlobClient, BlobProperties, ContainerClient
from azure.storage.blob.aio import BlobClient as AsyncBlobClient
from azure.storage.blob.aio import ContainerClient as AsyncContainerClient
from azure.storage.fileshare import ShareFileClient, ShareDirectoryClient, ShareServiceClient
from azure.storage.fileshare.aio import ShareFileClient as AsyncShareFileClient
from azure.storage.fileshare.aio import ShareDirectoryClient as AsyncShareDirectoryClient
from azure.storage.fileshare.aio import ShareServiceClient as AsyncShareServiceClient
from langchain_core._api import beta
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents.base import Document
from langchain_core.runnables.config import run_in_executor

try:
    __version__ = metadata.version("langchain-azure-storage")
except metadata.PackageNotFoundError:
    __version__ = ""

_SDK_CREDENTIAL_TYPE = Optional[
    Union[
        azure.core.credentials.AzureSasCredential,
        azure.core.credentials.AzureNamedKeyCredential,
        azure.core.credentials.TokenCredential,
        azure.core.credentials_async.AsyncTokenCredential,
    ]
]


@beta(
    message=(
        "`AzureBlobStorageLoader` is in public preview. "
        "Its API is not stable and may change in future versions."
    )
)
class AzureBlobStorageLoader(BaseLoader):
    """Document loader for LangChain Document objects from Azure Blob Storage."""

    _CONNECTION_DATA_BLOCK_SIZE = 256 * 1024
    _MAX_CONCURRENCY = 10

    def __init__(
        self,
        account_url: str,
        container_name: str,
        blob_names: Optional[Union[str, Iterable[str]]] = None,
        *,
        prefix: Optional[str] = None,
        credential: _SDK_CREDENTIAL_TYPE = None,
        loader_factory: Optional[Callable[[str], BaseLoader]] = None,
    ):
        """Initialize `AzureBlobStorageLoader`.

        Args:
            account_url: URL to the Azure Storage account, e.g.
                `https://<account_name>.blob.core.windows.net`
            container_name: Name of the container to retrieve blobs from in the
                storage account
            blob_names: List of blob names to load. If `None`, all blobs will be loaded.
            prefix: Prefix to filter blobs when listing from the container.
                Cannot be used with `blob_names`.
            credential: Credential to authenticate with the Azure Storage account.
                If `None`, `DefaultAzureCredential` will be used.
            loader_factory: Optional callable that returns a custom document loader
                (e.g. `UnstructuredLoader`) for parsing downloaded blobs. If provided,
                the blob contents will be downloaded to a temporary file whose name
                gets passed to the callable. If `None`, content will be returned as a
                single `Document` with UTF-8 text.
        """
        self._account_url = account_url
        self._container_name = container_name

        if blob_names is not None and prefix is not None:
            raise ValueError("Cannot specify both blob_names and prefix.")
        self._blob_names = [blob_names] if isinstance(blob_names, str) else blob_names
        self._prefix = prefix

        if credential is None or isinstance(credential, get_args(_SDK_CREDENTIAL_TYPE)):
            self._provided_credential = credential
        else:
            raise TypeError("Invalid credential type provided.")

        self._loader_factory = loader_factory

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load documents from Azure Blob Storage.

        Yields:
            The `Document` objects.
        """
        credential = self._get_sync_credential(self._provided_credential)
        container_client = ContainerClient(**self._get_client_kwargs(credential))
        for blob_name in self._yield_blob_names(container_client):
            blob_client = container_client.get_blob_client(blob_name)
            yield from self._lazy_load_documents_from_blob(blob_client)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Asynchronously lazily loads documents from Azure Blob Storage.

        Yields:
            The `Document` objects.
        """
        async with self._get_async_credential(self._provided_credential) as credential:
            async_container_client = AsyncContainerClient(
                **self._get_client_kwargs(credential)
            )
            async with async_container_client:
                async for blob_name in self._ayield_blob_names(async_container_client):
                    async_blob_client = async_container_client.get_blob_client(
                        blob_name
                    )
                    async for doc in self._alazy_load_documents_from_blob(
                        async_blob_client
                    ):
                        yield doc

    def _get_client_kwargs(self, credential: _SDK_CREDENTIAL_TYPE = None) -> dict:
        return {
            "account_url": self._account_url,
            "container_name": self._container_name,
            "credential": credential,
            "connection_data_block_size": self._CONNECTION_DATA_BLOCK_SIZE,
            "user_agent": f"azpartner-langchain/{__version__}",
        }

    def _lazy_load_documents_from_blob(
        self, blob_client: BlobClient
    ) -> Iterator[Document]:
        blob_data = blob_client.download_blob(max_concurrency=self._MAX_CONCURRENCY)
        blob_content = blob_data.readall()
        if self._loader_factory is None:
            yield self._get_default_document(blob_content, blob_client)
        else:
            yield from self._yield_documents_from_custom_loader(
                blob_content, blob_client
            )

    def _yield_documents_from_custom_loader(
        self, blob_content: bytes, blob_client: BlobClient
    ) -> Iterator[Document]:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file_path = self._write_to_temp_file(
                blob_content,
                blob_client,
                temp_dir,
            )

            if self._loader_factory is not None:
                loader = self._loader_factory(temp_file_path)
                for doc in loader.lazy_load():
                    doc.metadata["source"] = blob_client.url
                    yield doc

    async def _alazy_load_documents_from_blob(
        self, async_blob_client: AsyncBlobClient
    ) -> AsyncIterator[Document]:
        blob_data = await async_blob_client.download_blob(
            max_concurrency=self._MAX_CONCURRENCY
        )
        blob_content = await blob_data.readall()
        if self._loader_factory is None:
            yield self._get_default_document(blob_content, async_blob_client)
        else:
            async for doc in self._ayield_documents_from_custom_loader(
                blob_content, async_blob_client
            ):
                yield doc

    async def _ayield_documents_from_custom_loader(
        self, blob_content: bytes, async_blob_client: AsyncBlobClient
    ) -> AsyncIterator[Document]:
        async with self._blob_content_as_temp_file(
            blob_content, async_blob_client
        ) as temp_file_path:
            if self._loader_factory is not None:
                loader = self._loader_factory(temp_file_path)
                async for doc in loader.alazy_load():
                    doc.metadata["source"] = async_blob_client.url
                    yield doc

    @asynccontextmanager
    async def _blob_content_as_temp_file(
        self, blob_content: bytes, async_blob_client: AsyncBlobClient
    ) -> AsyncIterator[str]:
        temp_dir = await run_in_executor(None, tempfile.TemporaryDirectory)
        try:
            temp_file_path = await run_in_executor(
                None,
                self._write_to_temp_file,
                blob_content,
                async_blob_client,
                temp_dir.name,
            )
            yield temp_file_path
        finally:
            await run_in_executor(None, temp_dir.cleanup)

    def _write_to_temp_file(
        self,
        blob_content: bytes,
        blob_client: Union[BlobClient, AsyncBlobClient],
        temp_dir_name: str,
    ) -> str:
        blob_name = os.path.basename(blob_client.blob_name)  # type: ignore[union-attr]
        temp_file_path = os.path.join(temp_dir_name, blob_name)
        with open(temp_file_path, "wb") as file:
            file.write(blob_content)
        return temp_file_path

    def _get_sync_credential(
        self, provided_credential: _SDK_CREDENTIAL_TYPE
    ) -> _SDK_CREDENTIAL_TYPE:
        if provided_credential is None:
            return azure.identity.DefaultAzureCredential()
        if isinstance(
            provided_credential, azure.core.credentials_async.AsyncTokenCredential
        ):
            raise ValueError(
                "Cannot use synchronous load methods when AzureBlobStorageLoader is "
                "instantiated using an AsyncTokenCredential. Use its asynchronous load "
                "method instead or supply a synchronous TokenCredential to its "
                "credential parameter."
            )
        return provided_credential

    @asynccontextmanager
    async def _get_async_credential(
        self, provided_credential: _SDK_CREDENTIAL_TYPE
    ) -> AsyncIterator[_SDK_CREDENTIAL_TYPE]:
        if provided_credential is None:
            cred = azure.identity.aio.DefaultAzureCredential()
            async with cred:
                yield cred

        # Checks if the provided credential works for async methods. Cannot directly
        # check if it's an instance of TokenCredential since it is true for both
        # sync and async credentials.
        elif not isinstance(
            provided_credential,
            (
                azure.core.credentials_async.AsyncTokenCredential,
                azure.core.credentials.AzureSasCredential,
            ),
        ):
            raise ValueError(
                "Cannot use asynchronous load methods when AzureBlobStorageLoader is "
                "instantiated using a synchronous TokenCredential. Use its "
                "synchronous load method instead or supply an AsyncTokenCredential "
                "to its credential parameter."
            )
        else:
            yield provided_credential

    def _yield_blob_names(self, container_client: ContainerClient) -> Iterator[str]:
        if self._blob_names is not None:
            yield from self._blob_names
        else:
            for blob in container_client.list_blobs(
                name_starts_with=self._prefix, include="metadata"
            ):
                if not self._is_adls_directory(blob):
                    yield blob.name

    async def _ayield_blob_names(
        self, async_container_client: AsyncContainerClient
    ) -> AsyncIterator[str]:
        if self._blob_names is not None:
            for blob_name in self._blob_names:
                yield blob_name
        else:
            async for blob in async_container_client.list_blobs(
                name_starts_with=self._prefix, include="metadata"
            ):
                if not self._is_adls_directory(blob):
                    yield blob.name

    def _get_default_document(
        self, blob_content: bytes, blob_client: Union[BlobClient, AsyncBlobClient]
    ) -> Document:
        return Document(
            blob_content.decode("utf-8"), metadata={"source": blob_client.url}
        )

    def _is_adls_directory(self, blob: BlobProperties) -> bool:
        return (
            blob.size == 0
            and blob.metadata is not None
            and blob.metadata.get("hdi_isfolder") == "true"
        )


@beta(
    message=(
        "`AzureFilesLoader` is in public preview. "
        "Its API is not stable and may change in future versions."
    )
)
class AzureFilesLoader(BaseLoader):
    """Document loader for LangChain Document objects from Azure Files (SMB/REST).
    
    Azure Files provides fully managed file shares in the cloud that are accessible
    via SMB and REST protocols, making it ideal for team collaboration and hybrid
    cloud scenarios.
    """

    _CONNECTION_DATA_BLOCK_SIZE = 256 * 1024
    _MAX_CONCURRENCY = 10

    def __init__(
        self,
        account_url: str,
        share_name: str,
        file_paths: Optional[Union[str, Iterable[str]]] = None,
        *,
        directory_path: Optional[str] = None,
        recursive: bool = True,
        file_extensions: Optional[Iterable[str]] = None,
        credential: _SDK_CREDENTIAL_TYPE = None,
        loader_factory: Optional[Callable[[str], BaseLoader]] = None,
    ):
        """Initialize `AzureFilesLoader`.

        Args:
            account_url: URL to the Azure Storage account, e.g.
                `https://<account_name>.file.core.windows.net`
            share_name: Name of the file share to retrieve files from
            file_paths: List of file paths to load. If `None`, all files in the
                directory will be loaded.
            directory_path: Path to directory within the share. If `None`, loads from
                root. Cannot be used with `file_paths`.
            recursive: Whether to recursively load files from subdirectories.
                Only applies when loading from a directory. Default is `True`.
            file_extensions: List of file extensions to filter (e.g., [".pdf", ".docx"]).
                If `None`, all files will be loaded.
            credential: Credential to authenticate with the Azure Storage account.
                If `None`, `DefaultAzureCredential` will be used.
            loader_factory: Optional callable that returns a custom document loader
                (e.g. `UnstructuredLoader`) for parsing downloaded files. If provided,
                the file contents will be downloaded to a temporary file whose name
                gets passed to the callable. If `None`, content will be returned as a
                single `Document` with UTF-8 text.
        """
        self._account_url = account_url
        self._share_name = share_name

        if file_paths is not None and directory_path is not None:
            raise ValueError("Cannot specify both file_paths and directory_path.")
        self._file_paths = (
            [file_paths] if isinstance(file_paths, str) else file_paths
        )
        self._directory_path = directory_path or ""
        self._recursive = recursive
        self._file_extensions = (
            list(file_extensions) if file_extensions is not None else None
        )

        if credential is None or isinstance(credential, get_args(_SDK_CREDENTIAL_TYPE)):
            self._provided_credential = credential
        else:
            raise TypeError("Invalid credential type provided.")

        self._loader_factory = loader_factory

    def lazy_load(self) -> Iterator[Document]:
        """Lazily load documents from Azure Files.

        Yields:
            The `Document` objects.
        """
        credential = self._get_sync_credential(self._provided_credential)
        service_client = ShareServiceClient(**self._get_service_client_kwargs(credential))
        share_client = service_client.get_share_client(self._share_name)
        
        for file_path in self._yield_file_paths(share_client):
            file_client = share_client.get_file_client(file_path)
            yield from self._lazy_load_documents_from_file(file_client, file_path)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Asynchronously lazily loads documents from Azure Files.

        Yields:
            The `Document` objects.
        """
        async with self._get_async_credential(self._provided_credential) as credential:
            async_service_client = AsyncShareServiceClient(
                **self._get_service_client_kwargs(credential)
            )
            async with async_service_client:
                async_share_client = async_service_client.get_share_client(
                    self._share_name
                )
                async with async_share_client:
                    async for file_path in self._ayield_file_paths(async_share_client):
                        async_file_client = async_share_client.get_file_client(
                            file_path
                        )
                        async for doc in self._alazy_load_documents_from_file(
                            async_file_client, file_path
                        ):
                            yield doc

    def _get_service_client_kwargs(
        self, credential: _SDK_CREDENTIAL_TYPE = None
    ) -> dict:
        kwargs = {
            "account_url": self._account_url,
            "credential": credential,
            "user_agent": f"azpartner-langchain/{__version__}",
        }
        
        # Azure Files requires token_intent when using TokenCredential
        if credential is not None and hasattr(credential, "get_token"):
            kwargs["token_intent"] = "backup"
        
        return kwargs

    def _lazy_load_documents_from_file(
        self, file_client: ShareFileClient, file_path: str
    ) -> Iterator[Document]:
        file_data = file_client.download_file(max_concurrency=self._MAX_CONCURRENCY)
        file_content = file_data.readall()
        if self._loader_factory is None:
            yield self._get_default_document(file_content, file_client, file_path)
        else:
            yield from self._yield_documents_from_custom_loader(
                file_content, file_client, file_path
            )

    def _yield_documents_from_custom_loader(
        self, file_content: bytes, file_client: ShareFileClient, file_path: str
    ) -> Iterator[Document]:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file_path = self._write_to_temp_file(
                file_content,
                file_path,
                temp_dir,
            )

            if self._loader_factory is not None:
                loader = self._loader_factory(temp_file_path)
                for doc in loader.lazy_load():
                    doc.metadata["source"] = self._get_file_url(file_path)
                    doc.metadata["share_name"] = self._share_name
                    doc.metadata["file_path"] = file_path
                    yield doc

    async def _alazy_load_documents_from_file(
        self, async_file_client: AsyncShareFileClient, file_path: str
    ) -> AsyncIterator[Document]:
        file_data = await async_file_client.download_file(
            max_concurrency=self._MAX_CONCURRENCY
        )
        file_content = await file_data.readall()
        if self._loader_factory is None:
            yield self._get_default_document(
                file_content, async_file_client, file_path
            )
        else:
            async for doc in self._ayield_documents_from_custom_loader(
                file_content, async_file_client, file_path
            ):
                yield doc

    async def _ayield_documents_from_custom_loader(
        self,
        file_content: bytes,
        async_file_client: AsyncShareFileClient,
        file_path: str,
    ) -> AsyncIterator[Document]:
        async with self._file_content_as_temp_file(
            file_content, file_path
        ) as temp_file_path:
            if self._loader_factory is not None:
                loader = self._loader_factory(temp_file_path)
                async for doc in loader.alazy_load():
                    doc.metadata["source"] = self._get_file_url(file_path)
                    doc.metadata["share_name"] = self._share_name
                    doc.metadata["file_path"] = file_path
                    yield doc

    @asynccontextmanager
    async def _file_content_as_temp_file(
        self, file_content: bytes, file_path: str
    ) -> AsyncIterator[str]:
        temp_dir = await run_in_executor(None, tempfile.TemporaryDirectory)
        try:
            temp_file_path = await run_in_executor(
                None,
                self._write_to_temp_file,
                file_content,
                file_path,
                temp_dir.name,
            )
            yield temp_file_path
        finally:
            await run_in_executor(None, temp_dir.cleanup)

    def _write_to_temp_file(
        self,
        file_content: bytes,
        file_path: str,
        temp_dir_name: str,
    ) -> str:
        file_name = os.path.basename(file_path)
        temp_file_path = os.path.join(temp_dir_name, file_name)
        with open(temp_file_path, "wb") as file:
            file.write(file_content)
        return temp_file_path

    def _get_sync_credential(
        self, provided_credential: _SDK_CREDENTIAL_TYPE
    ) -> _SDK_CREDENTIAL_TYPE:
        if provided_credential is None:
            return azure.identity.DefaultAzureCredential()
        if isinstance(
            provided_credential, azure.core.credentials_async.AsyncTokenCredential
        ):
            raise ValueError(
                "Cannot use synchronous load methods when AzureFilesLoader is "
                "instantiated using an AsyncTokenCredential. Use its asynchronous load "
                "method instead or supply a synchronous TokenCredential to its "
                "credential parameter."
            )
        return provided_credential

    @asynccontextmanager
    async def _get_async_credential(
        self, provided_credential: _SDK_CREDENTIAL_TYPE
    ) -> AsyncIterator[_SDK_CREDENTIAL_TYPE]:
        if provided_credential is None:
            cred = azure.identity.aio.DefaultAzureCredential()
            async with cred:
                yield cred
        elif not isinstance(
            provided_credential,
            (
                azure.core.credentials_async.AsyncTokenCredential,
                azure.core.credentials.AzureSasCredential,
            ),
        ):
            raise ValueError(
                "Cannot use asynchronous load methods when AzureFilesLoader is "
                "instantiated using a synchronous TokenCredential. Use its "
                "synchronous load method instead or supply an AsyncTokenCredential "
                "to its credential parameter."
            )
        else:
            yield provided_credential

    def _yield_file_paths(
        self, share_client: "ShareServiceClient.get_share_client"  # type: ignore
    ) -> Iterator[str]:
        if self._file_paths is not None:
            yield from self._file_paths
        else:
            directory_client = share_client.get_directory_client(self._directory_path)
            yield from self._list_files_in_directory(directory_client, self._directory_path)

    async def _ayield_file_paths(
        self, async_share_client: "AsyncShareServiceClient.get_share_client"  # type: ignore
    ) -> AsyncIterator[str]:
        if self._file_paths is not None:
            for file_path in self._file_paths:
                yield file_path
        else:
            async_directory_client = async_share_client.get_directory_client(
                self._directory_path
            )
            async for file_path in self._alist_files_in_directory(
                async_directory_client, self._directory_path
            ):
                yield file_path

    def _list_files_in_directory(
        self, directory_client: ShareDirectoryClient, current_path: str
    ) -> Iterator[str]:
        """Recursively list files in a directory."""
        for item in directory_client.list_directories_and_files():
            item_name = item["name"]
            item_path = f"{current_path}/{item_name}" if current_path else item_name
            
            if item["is_directory"]:
                if self._recursive:
                    subdir_client = directory_client.get_subdirectory_client(item_name)
                    yield from self._list_files_in_directory(subdir_client, item_path)
            else:
                if self._should_include_file(item_name):
                    yield item_path

    async def _alist_files_in_directory(
        self, async_directory_client: AsyncShareDirectoryClient, current_path: str
    ) -> AsyncIterator[str]:
        """Asynchronously recursively list files in a directory."""
        async for item in async_directory_client.list_directories_and_files():
            item_name = item["name"]
            item_path = f"{current_path}/{item_name}" if current_path else item_name
            
            if item["is_directory"]:
                if self._recursive:
                    async_subdir_client = async_directory_client.get_subdirectory_client(
                        item_name
                    )
                    async for file_path in self._alist_files_in_directory(
                        async_subdir_client, item_path
                    ):
                        yield file_path
            else:
                if self._should_include_file(item_name):
                    yield item_path

    def _should_include_file(self, file_name: str) -> bool:
        """Check if file should be included based on extension filter."""
        if self._file_extensions is None:
            return True
        return any(file_name.endswith(ext) for ext in self._file_extensions)

    def _get_default_document(
        self,
        file_content: bytes,
        file_client: Union[ShareFileClient, AsyncShareFileClient],
        file_path: str,
    ) -> Document:
        return Document(
            file_content.decode("utf-8"),
            metadata={
                "source": self._get_file_url(file_path),
                "share_name": self._share_name,
                "file_path": file_path,
            },
        )

    def _get_file_url(self, file_path: str) -> str:
        """Construct the URL for a file in Azure Files."""
        base_url = self._account_url.rstrip("/")
        return f"{base_url}/{self._share_name}/{file_path}"
