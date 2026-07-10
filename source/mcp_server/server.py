#!/usr/bin/env python3
"""
Unified FastMCP-based MCP server for Milvus.

Supports:
1. Environment-based Milvus configuration
2. Dynamic credentials passed through tool calls

If credentials are provided in a tool call, they are used.
Otherwise, environment variables are used as fallback.

No hardcoded Milvus host, port, username, password, or LiteLLM
configuration defaults are used.
"""

import hashlib
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP
from litellm import embedding
from pymilvus import (
    Collection,
    CollectionSchema,
    DataType,
    FieldSchema,
    connections,
    utility,
)

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

EMBEDDING_DIM = 1536

MILVUS_HOST = os.getenv("MILVUS_HOST")
MILVUS_PORT = os.getenv("MILVUS_PORT")
MILVUS_USER = os.getenv("MILVUS_USER")
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD")

mcp = FastMCP("custom-milvus-mcp")


# --------------------------------------------------------
# Environment Helpers
# --------------------------------------------------------

def _require_env(name: str) -> str:
    """
    Return a required environment variable.

    Raises an explicit error when the variable is missing
    or contains only whitespace.
    """
    value = os.getenv(name)

    if value is None or not value.strip():
        raise RuntimeError(
            f"Missing required environment variable: {name}"
        )

    return value.strip()


def _resolve_milvus_port(port: Optional[int]) -> int:
    """
    Resolve the Milvus port from the tool parameter or environment.

    No hardcoded port fallback is used.
    """
    if port is not None:
        resolved_port = port
    else:
        environment_port = MILVUS_PORT

        if environment_port is None or not environment_port.strip():
            raise RuntimeError(
                "Milvus port is required. Provide 'port' in the tool call "
                "or configure the MILVUS_PORT environment variable."
            )

        try:
            resolved_port = int(environment_port)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "MILVUS_PORT must be a valid integer."
            ) from exc

    if resolved_port <= 0 or resolved_port > 65535:
        raise RuntimeError(
            "Milvus port must be between 1 and 65535."
        )

    return resolved_port


def _resolve_required_value(
    provided_value: Optional[str],
    environment_value: Optional[str],
    parameter_name: str,
    environment_name: str,
) -> str:
    """
    Resolve a required string value from a tool parameter or environment.

    Tool-provided values have priority over environment values.
    """
    if provided_value is not None and provided_value.strip():
        return provided_value.strip()

    if environment_value is not None and environment_value.strip():
        return environment_value.strip()

    raise RuntimeError(
        f"Milvus {parameter_name} is required. "
        f"Provide '{parameter_name}' in the tool call or configure "
        f"the {environment_name} environment variable."
    )


# --------------------------------------------------------
# Connection Handling
# --------------------------------------------------------

def _create_alias(
    host: str,
    port: int,
    username: str,
    password: str,
) -> str:
    """
    Generate a deterministic alias for each Milvus credential set.

    This prevents different credential sets from sharing the same
    Milvus connection alias.
    """
    raw = f"{host}:{port}:{username}:{password}"

    return (
        "alias_"
        + hashlib.md5(
            raw.encode("utf-8"),
            usedforsecurity=False,
        ).hexdigest()
    )


def ensure_milvus_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Ensure that a Milvus connection exists.

    Resolution priority:
    1. Tool-provided connection values
    2. Environment variables

    No hardcoded connection defaults are used.
    """
    resolved_host = _resolve_required_value(
        provided_value=host,
        environment_value=MILVUS_HOST,
        parameter_name="host",
        environment_name="MILVUS_HOST",
    )

    resolved_port = _resolve_milvus_port(port)

    resolved_username = _resolve_required_value(
        provided_value=username,
        environment_value=MILVUS_USER,
        parameter_name="username",
        environment_name="MILVUS_USER",
    )

    resolved_password = _resolve_required_value(
        provided_value=password,
        environment_value=MILVUS_PASSWORD,
        parameter_name="password",
        environment_name="MILVUS_PASSWORD",
    )

    alias = _create_alias(
        host=resolved_host,
        port=resolved_port,
        username=resolved_username,
        password=resolved_password,
    )

    if connections.has_connection(alias):
        return alias

    try:
        connections.connect(
            alias=alias,
            host=resolved_host,
            port=resolved_port,
            user=resolved_username,
            password=resolved_password,
        )

        return alias

    except Exception as exc:
        raise RuntimeError(
            f"Milvus connection failed: {str(exc)}"
        ) from exc


# --------------------------------------------------------
# LiteLLM Embedding Utilities
# --------------------------------------------------------

def _embed_text(value: str) -> List[float]:
    """
    Generate an embedding by calling the configured LiteLLM endpoint.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Value must be a non-empty string")

    endpoint = _require_env("LITELLM_ENDPOINT")
    api_key = _require_env("LITELLM_API_KEY")
    model = _require_env("LITELLM_EMBEDDING_MODEL")

    try:
        response = embedding(
            model=model,
            input=[value.strip()],
            api_base=endpoint,
            api_key=api_key,
        )

        if not response.data:
            raise RuntimeError(
                "LiteLLM returned an empty embedding response."
            )

        generated_embedding = response.data[0]["embedding"]

        if len(generated_embedding) != EMBEDDING_DIM:
            raise ValueError(
                "Embedding dimension mismatch. "
                f"Expected {EMBEDDING_DIM}, "
                f"got {len(generated_embedding)}"
            )

        return [
            float(item)
            for item in generated_embedding
        ]

    except Exception as exc:
        raise RuntimeError(
            f"Embedding generation failed: {str(exc)}"
        ) from exc


# --------------------------------------------------------
# Collection Helpers
# --------------------------------------------------------

def _get_loaded_collection(
    collection_name: str,
    alias: str,
) -> Collection:
    """
    Return an existing and loaded Milvus collection.
    """
    if not utility.has_collection(
        collection_name,
        using=alias,
    ):
        raise ValueError(
            f"Collection '{collection_name}' does not exist"
        )

    collection = Collection(
        collection_name,
        using=alias,
    )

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
    Validate a Milvus connection.

    Connection values can be supplied through the tool call or through
    the MILVUS_HOST, MILVUS_PORT, MILVUS_USER, and MILVUS_PASSWORD
    environment variables.
    """
    alias = ensure_milvus_connection(
        host=host,
        port=port,
        username=username,
        password=password,
    )

    try:
        utility.list_collections(using=alias)

        return "Connection successful"

    except Exception as exc:
        raise RuntimeError(
            f"Connection validation failed: {str(exc)}"
        ) from exc


@mcp.tool
async def milvus_list_collections(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> List[str]:
    """
    List all collections available through the Milvus connection.
    """
    alias = ensure_milvus_connection(
        host=host,
        port=port,
        username=username,
        password=password,
    )

    try:
        return utility.list_collections(using=alias)

    except Exception as exc:
        raise RuntimeError(
            f"Failed to list collections: {str(exc)}"
        ) from exc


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
    """
    Create and load a Milvus collection.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "Collection name must be a non-empty string"
        )

    if dimension <= 0:
        raise ValueError(
            "Collection dimension must be greater than zero"
        )

    collection_name = name.strip()

    alias = ensure_milvus_connection(
        host=host,
        port=port,
        username=username,
        password=password,
    )

    try:
        if utility.has_collection(
            collection_name,
            using=alias,
        ):
            return (
                f"Collection '{collection_name}' already exists."
            )

        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
            ),
            FieldSchema(
                name="vector",
                dtype=DataType.FLOAT_VECTOR,
                dim=dimension,
            ),
            FieldSchema(
                name="metadata",
                dtype=DataType.VARCHAR,
                max_length=65535,
            ),
        ]

        schema = CollectionSchema(
            fields=fields,
            description=description,
        )

        collection = Collection(
            name=collection_name,
            schema=schema,
            using=alias,
        )

        index_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {
                "M": 16,
                "efConstruction": 200,
            },
        }

        collection.create_index(
            field_name="vector",
            index_params=index_params,
        )

        collection.load()

        return (
            f"Successfully created collection "
            f"'{collection_name}'"
        )

    except Exception as exc:
        raise RuntimeError(
            f"Collection creation failed: {str(exc)}"
        ) from exc


@mcp.tool
async def milvus_drop_collection(
    name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Drop an existing Milvus collection.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "Collection name must be a non-empty string"
        )

    collection_name = name.strip()

    alias = ensure_milvus_connection(
        host=host,
        port=port,
        username=username,
        password=password,
    )

    try:
        if not utility.has_collection(
            collection_name,
            using=alias,
        ):
            return (
                f"Collection '{collection_name}' does not exist."
            )

        utility.drop_collection(
            collection_name,
            using=alias,
        )

        return (
            f"Successfully dropped collection "
            f"'{collection_name}'"
        )

    except Exception as exc:
        raise RuntimeError(
            f"Failed to drop collection: {str(exc)}"
        ) from exc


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
    """
    Generate an embedding with LiteLLM and insert it into Milvus.
    """
    if (
        not isinstance(collection_name, str)
        or not collection_name.strip()
    ):
        raise ValueError(
            "Collection name must be a non-empty string"
        )

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            "Value must be a non-empty string"
        )

    alias = ensure_milvus_connection(
        host=host,
        port=port,
        username=username,
        password=password,
    )

    try:
        collection = _get_loaded_collection(
            collection_name=collection_name.strip(),
            alias=alias,
        )

        generated_embedding = _embed_text(value)

        resolved_metadata = metadata

        if resolved_metadata is None:
            resolved_metadata = (
                f"value={value}; "
                f"ingested_at={datetime.utcnow().isoformat()}Z"
            )

        result = collection.insert(
            [
                [generated_embedding],
                [resolved_metadata],
            ]
        )

        collection.flush()

        inserted_ids = (
            getattr(result, "primary_keys", [])
            or []
        )

        return {
            "status": "ok",
            "inserted_count": 1,
            "ids": [
                str(inserted_id)
                for inserted_id in inserted_ids
            ],
        }

    except Exception as exc:
        raise RuntimeError(
            f"Insert operation failed: {str(exc)}"
        ) from exc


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
