"""LangChain integrations for Azure Storage."""

from importlib import metadata

from langchain_azure_storage.document_loaders import (
    AzureBlobStorageLoader,
    AzureFilesLoader,
)

__all__ = ["AzureBlobStorageLoader", "AzureFilesLoader"]

try:
    __version__ = metadata.version(__package__)
except metadata.PackageNotFoundError:
    # Case where package metadata is not available
    __version__ = ""
del metadata  # optional, avoids polluting the results of dir(__package__)
