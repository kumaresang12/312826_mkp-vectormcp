#!/usr/bin/env python3
"""
Unified FastMCP-based MCP server for Milvus.

Supports:
1. Environment-based Milvus configuration (default mode)
2. Dynamic credentials passed via tool calls (multi-tenant safe)

If credentials are provided in a tool call → they are used.
If not provided → environment variables are used as fallback.
"""

import os
import hashlib
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP
from openai import AzureOpenAI
from pymilvus import (
    connections,
    utility,
    FieldSchema,
    CollectionSchema,
    DataType,
    Collection,
)

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

EMBEDDING_DIM = 1536

DEFAULT_HOST = os.getenv("MILVUS_HOST", "localhost")
DEFAULT_PORT = int(os.getenv("MILVUS_PORT", "19530"))
DEFAULT_USER = os.getenv("MILVUS_USER", "root")
DEFAULT_PASSWORD = os.getenv("MILVUS_PASSWORD", "Milvus")

mcp = FastMCP("custom-milvus-mcp")

# --------------------------------------------------------
# Connection Handling
# --------------------------------------------------------

def _create_alias(host: str, port: int, username: str, password: str) -> str:
    """
    Deterministic alias generation per credential set.
    Ensures multi-tenant safety.
    """
    raw = f"{host}:{port}:{username}:{password}"
    return "alias_" + hashlib.md5(raw.encode()).hexdigest()


def ensure_milvus_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Ensures a Milvus connection exists.

    Priority:
    1. Tool-provided credentials
    2. Environment defaults
    """

    host = host or DEFAULT_HOST
    port = port or DEFAULT_PORT
    username = username or DEFAULT_USER
    password = password or DEFAULT_PASSWORD

    alias = _create_alias(host, port, username, password)

    if connections.has_connection(alias):
        return alias

    try:
        connections.connect(
            alias=alias,
            host=host,
            port=port,
            user=username,
            password=password,
        )
        return alias

    except Exception as exc:
        raise RuntimeError(f"Milvus connection failed: {str(exc)}")


# --------------------------------------------------------
# Azure Embedding Utilities
# --------------------------------------------------------

def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _azure_client() -> AzureOpenAI:
    return AzureOpenAI(
        api_key=_require_env("AZURE_OPENAI_API_KEY"),
        api_version=_require_env("AZURE_OPENAI_API_VERSION"),
        azure_endpoint=_require_env("AZURE_OPENAI_ENDPOINT"),
    )


def _embed_text(value: str) -> List[float]:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Value must be a non-empty string")

    deployment = _require_env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    client = _azure_client()

    try:
        response = client.embeddings.create(
            model=deployment,
            input=[value],
        )
        embedding = response.data[0].embedding

        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Embedding dimension mismatch. "
                f"Expected {EMBEDDING_DIM}, got {len(embedding)}"
            )

        return [float(x) for x in embedding]

    except Exception as exc:
        raise RuntimeError(f"Embedding generation failed: {str(exc)}")


# --------------------------------------------------------
# Collection Helpers
# --------------------------------------------------------

def _get_loaded_collection(collection_name: str, alias: str) -> Collection:
    if not utility.has_collection(collection_name, using=alias):
        raise ValueError(f"Collection '{collection_name}' does not exist")

    collection = Collection(collection_name, using=alias)
    collection.load()
    return collection


# --------------------------------------------------------
# MCP Tools
# --------------------------------------------------------

@mcp.tool
async def milvus_validate_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Validates Milvus connection.
    """
    alias = ensure_milvus_connection(host, port, username, password)

    try:
        utility.list_collections(using=alias)
        return "Connection successful"
    except Exception as exc:
        raise RuntimeError(f"Connection validation failed: {str(exc)}")


@mcp.tool
async def milvus_list_collections(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> List[str]:
    alias = ensure_milvus_connection(host, port, username, password)

    try:
        return utility.list_collections(using=alias)
    except Exception as exc:
        raise RuntimeError(f"Failed to list collections: {str(exc)}")


@mcp.tool
async def milvus_create_collection(
    name: str,
    dimension: int = EMBEDDING_DIM,
    description: str = "",
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    alias = ensure_milvus_connection(host, port, username, password)

    try:
        if utility.has_collection(name, using=alias):
            return f"Collection '{name}' already exists."

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535),
        ]

        schema = CollectionSchema(fields=fields, description=description)
        collection = Collection(name=name, schema=schema, using=alias)

        index_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {"M": 16, "efConstruction": 200},
        }

        collection.create_index(field_name="vector", index_params=index_params)
        collection.load()

        return f"Successfully created collection '{name}'"

    except Exception as exc:
        raise RuntimeError(f"Collection creation failed: {str(exc)}")


@mcp.tool
async def milvus_drop_collection(
    name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    alias = ensure_milvus_connection(host, port, username, password)

    try:
        if not utility.has_collection(name, using=alias):
            return f"Collection '{name}' does not exist."

        utility.drop_collection(name, using=alias)
        return f"Successfully dropped collection '{name}'"

    except Exception as exc:
        raise RuntimeError(f"Failed to drop collection: {str(exc)}")


@mcp.tool
async def milvus_insert_value(
    collection_name: str,
    value: str,
    metadata: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    alias = ensure_milvus_connection(host, port, username, password)

    try:
        collection = _get_loaded_collection(collection_name, alias)
        embedding = _embed_text(value)

        if metadata is None:
            metadata = (
                f"value={value}; "
                f"ingested_at={datetime.utcnow().isoformat()}Z"
            )

        result = collection.insert([[embedding], [metadata]])
        collection.flush()

        ids = getattr(result, "primary_keys", []) or []

        return {
            "status": "ok",
            "inserted_count": 1,
            "ids": [str(x) for x in ids],
        }

    except Exception as exc:
        raise RuntimeError(f"Insert operation failed: {str(exc)}")


# --------------------------------------------------------
# Server Entry
# --------------------------------------------------------

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8000,
        path="/messages/",
    )
 
