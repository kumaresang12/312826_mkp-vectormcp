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
import secrets
import string
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastmcp import FastMCP
from openai import AzureOpenAI
from pymilvus import (
    connections,
    utility,
    db,
    Role,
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

# Stateless HTTP mode so plain HTTP/JSON clients (GraphQL resolver, Postman,
# curl, etc.) can POST to /messages/ without performing the MCP session
# handshake or sending an SSE Accept header. JSON responses are returned
# instead of text/event-stream so a standard HTTP client can parse them.
#
# NOTE: In fastmcp >= 2.x, `stateless_http` and `json_response` are no longer
# accepted by the FastMCP() constructor. They must be passed to `run()` /
# `run_http_async()` / `http_app()`, or set via the FASTMCP_STATELESS_HTTP
# and FASTMCP_JSON_RESPONSE environment variables.
mcp = FastMCP("custom-milvus-mcp")

# --------------------------------------------------------
# Connection Handling
# --------------------------------------------------------

def _create_alias(host: str, port: int, username: str, password: str, db_name: str = "default") -> str:
    """
    Deterministic alias generation per credential set (and database / memory-space).
    Ensures multi-tenant safety.
    """
    raw = f"{host}:{port}:{username}:{password}:{db_name}"
    return "alias_" + hashlib.md5(raw.encode()).hexdigest()


def ensure_milvus_connection(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    db_name: Optional[str] = None,
) -> str:
    """
    Ensures a Milvus connection exists, optionally bound to a specific
    database (a.k.a. "memory space").

    Priority:
    1. Tool-provided credentials
    2. Environment defaults
    """

    host = host or DEFAULT_HOST
    port = port or DEFAULT_PORT
    username = username or DEFAULT_USER
    password = password or DEFAULT_PASSWORD
    db_name = db_name or "default"

    alias = _create_alias(host, port, username, password, db_name)

    if connections.has_connection(alias):
        return alias

    try:
        connections.connect(
            alias=alias,
            host=host,
            port=port,
            user=username,
            password=password,
            db_name=db_name,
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
    space_name: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Validates Milvus connection. Optionally scoped to a memory space
    (Milvus database) so the check confirms the space is reachable.
    """
    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

    try:
        utility.list_collections(using=alias)
        return "Connection successful"
    except Exception as exc:
        raise RuntimeError(f"Connection validation failed: {str(exc)}")


@mcp.tool
async def milvus_list_collections(
    space_name: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> List[str]:
    """
    Lists collections inside the given memory space (Milvus database).
    Defaults to the 'default' database when no space_name is provided.
    """
    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

    try:
        return utility.list_collections(using=alias)
    except Exception as exc:
        raise RuntimeError(f"Failed to list collections: {str(exc)}")


@mcp.tool
async def milvus_create_collection(
    name: str,
    space_name: str,
    dimension: int = EMBEDDING_DIM,
    description: str = "",
    metric_type: str = "COSINE",
    index_type: str = "HNSW",
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Creates a collection INSIDE the given memory space (Milvus database).

    In Milvus, every collection must reside under a database, so
    'space_name' is required. It must refer to a memory space that was
    created via 'milvus_create_memory_space'.

    The vector index is built using the supplied 'index_type' (defaults to
    'HNSW') and 'metric_type' (defaults to 'COSINE'). HNSW-specific tuning
    parameters are applied automatically when 'index_type' is 'HNSW'.
    """
    if not space_name or not space_name.strip():
        raise ValueError("space_name is required - collections must live inside a memory space")

    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

    try:
        if utility.has_collection(name, using=alias):
            return f"Collection '{name}' already exists in memory space '{space_name}'."

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dimension),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=65535),
        ]

        schema = CollectionSchema(fields=fields, description=description)
        collection = Collection(name=name, schema=schema, using=alias)

        normalized_index_type = (index_type or "HNSW").strip().upper()
        normalized_metric_type = (metric_type or "COSINE").strip().upper()

        index_params: Dict[str, Any] = {
            "index_type": normalized_index_type,
            "metric_type": normalized_metric_type,
        }
        if normalized_index_type == "HNSW":
            index_params["params"] = {"M": 16, "efConstruction": 200}

        collection.create_index(field_name="vector", index_params=index_params)
        collection.load()

        return f"Successfully created collection '{name}' in memory space '{space_name}'"

    except Exception as exc:
        raise RuntimeError(f"Collection creation failed: {str(exc)}")


@mcp.tool
async def milvus_drop_collection(
    name: str,
    space_name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Drops a collection from the given memory space (Milvus database).
    """
    if not space_name or not space_name.strip():
        raise ValueError("space_name is required - collections live inside a memory space")

    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

    try:
        if not utility.has_collection(name, using=alias):
            return f"Collection '{name}' does not exist in memory space '{space_name}'."

        utility.drop_collection(name, using=alias)
        return f"Successfully dropped collection '{name}' from memory space '{space_name}'"

    except Exception as exc:
        raise RuntimeError(f"Failed to drop collection: {str(exc)}")


@mcp.tool
async def milvus_insert_value(
    collection_name: str,
    space_name: str,
    value: str,
    metadata: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Inserts an embedded value into a collection inside the given memory
    space (Milvus database).
    """
    if not space_name or not space_name.strip():
        raise ValueError("space_name is required - collections live inside a memory space")

    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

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
# Memory Space (Database) + RBAC Tools
# --------------------------------------------------------

@mcp.tool
async def milvus_list_memory_spaces(
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> List[str]:
    """
    Lists all enterprise memory spaces (Milvus databases) on the cluster.
    Requires an admin-capable user (e.g. root).
    """
    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        return db.list_database(using=alias)
    except Exception as exc:
        raise RuntimeError(f"Failed to list memory spaces: {str(exc)}")


@mcp.tool
async def milvus_create_memory_space(
    memory_space: Optional[str] = None,
    space_name: Optional[str] = None,
    collection_name: Optional[str] = None,
    description: str = "",
    dimension: int = EMBEDDING_DIM,
    metric_type: str = "COSINE",
    index_type: str = "AUTOINDEX",
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Creates a dedicated enterprise memory space (Milvus database) with a
    unique name so it stays dedicated to a single project or team.

    Either 'memory_space' or its alias 'space_name' must be provided. The
    name MUST be unique across the cluster - if a space with the same name
    already exists, the call is idempotent.

    If 'collection_name' is provided, a bootstrap collection is also created
    inside the new memory space using the supplied 'dimension',
    'metric_type' and 'index_type' (the same parameters surfaced by the
    GraphQL 'milvusCreateMemorySpace' mutation).
    """
    resolved_space = (memory_space or space_name or "").strip()
    if not resolved_space:
        raise ValueError("memory_space must be a non-empty string")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        existing = db.list_database(using=alias)
        if resolved_space in existing:
            space_msg = f"Memory space '{resolved_space}' already exists."
            space_created = False
        else:
            db.create_database(db_name=resolved_space, using=alias)
            space_msg = f"Successfully created memory space '{resolved_space}'"
            space_created = True

        collection_msg: Optional[str] = None
        normalized_collection_name = (collection_name or "").strip()
        if normalized_collection_name:
            collection_msg = await milvus_create_collection(
                name=normalized_collection_name,
                space_name=resolved_space,
                dimension=dimension,
                description=description or f"Default collection for memory space '{resolved_space}'",
                metric_type=metric_type,
                index_type=index_type,
                host=host,
                port=port,
                username=username,
                password=password,
            )

        return {
            "status": "ok",
            "memory_space": resolved_space,
            "space_created": space_created,
            "collection_name": normalized_collection_name or None,
            "dimension": dimension,
            "metric_type": metric_type,
            "index_type": index_type,
            "message": space_msg,
            "collection_message": collection_msg,
        }

    except Exception as exc:
        raise RuntimeError(f"Memory space creation failed: {str(exc)}")


@mcp.tool
async def milvus_drop_memory_space(
    space_name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Drops an enterprise memory space (Milvus database). The space must be
    empty (no collections) before it can be dropped.
    """
    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        existing = db.list_database(using=alias)
        if space_name not in existing:
            return f"Memory space '{space_name}' does not exist."

        db.drop_database(db_name=space_name, using=alias)
        return f"Successfully dropped memory space '{space_name}'"

    except Exception as exc:
        raise RuntimeError(f"Memory space drop failed: {str(exc)}")


@mcp.tool
async def milvus_create_user(
    new_username: str,
    new_password: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Creates a Milvus user. Idempotent: if the user already exists, no error
    is raised.
    """
    if not new_username or not new_password:
        raise ValueError("new_username and new_password are required")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        existing = utility.list_usernames(using=alias)
        if new_username in existing:
            return f"User '{new_username}' already exists."

        utility.create_user(user=new_username, password=new_password, using=alias)
        return f"Successfully created user '{new_username}'"

    except Exception as exc:
        raise RuntimeError(f"User creation failed: {str(exc)}")


@mcp.tool
async def milvus_create_role(
    role_name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Creates an RBAC role. Idempotent.
    """
    if not role_name:
        raise ValueError("role_name is required")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        existing = [r.role_name for r in utility.list_roles(include_user_info=False, using=alias).groups]
        if role_name in existing:
            return f"Role '{role_name}' already exists."

        role = Role(name=role_name, using=alias)
        role.create()
        return f"Successfully created role '{role_name}'"

    except Exception as exc:
        raise RuntimeError(f"Role creation failed: {str(exc)}")


@mcp.tool
async def milvus_grant_role_privileges(
    role_name: str,
    space_name: str,
    role_tier: str = "owner",
    privileges: Optional[List[Dict[str, str]]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Grants RBAC privileges to a role, scoped to a single memory space
    (Milvus database) via db_name.

    Two ways to specify what to grant:

    1. role_tier (recommended) - one of:

         * "owner"  : full control INSIDE the memory space:
                      - DB-level: ShowCollections, DescribeDatabase,
                        CreateCollection, DropCollection, RenameCollection,
                        FlushAll
                      - Collection-level on '*': read + write + load +
                        index + partition + alias
                      Owner is NOT given cluster-admin rights (no
                      CreateDatabase / DropDatabase, no user/role
                      management, no resource-group control).

         * "writer" : read + write inside the space, but cannot create or
                      drop collections / indexes / partitions / aliases.

         * "reader" : read-only inside the space (Search/Query/Describe/
                      HasCollection/ShowCollections/Show/HasPartition/
                      DescribeAlias/ListAliases/IndexDetail).

    2. privileges - explicit list of {"object_type", "object_name",
       "privilege"} dicts that overrides role_tier. Use this only when
       you need something custom; object_name="*" means "all objects of
       that type inside the memory space".
    """
    if not role_name or not space_name:
        raise ValueError("role_name and space_name are required")

    tier = (role_tier or "owner").lower()

    OWNER_DB_PRIVS = [
        "ShowCollections", "DescribeDatabase",
        "CreateCollection", "DropCollection", "RenameCollection",
        "FlushAll",
    ]
    OWNER_COLL_PRIVS = [
        # read
        "DescribeCollection", "HasCollection", "Search", "Query",
        "GetLoadingProgress", "GetLoadState", "GetFlushState",
        "ShowPartitions", "HasPartition", "IndexDetail",
        "DescribeAlias", "ListAliases",
        # write
        "Insert", "Delete", "Upsert", "Import", "BulkInsert",
        # load / IO
        "Load", "Release", "Flush", "Compaction",
        # index
        "CreateIndex", "DropIndex",
        # partition
        "CreatePartition", "DropPartition",
        # alias
        "CreateAlias", "DropAlias",
    ]
    WRITER_DB_PRIVS = ["ShowCollections", "DescribeDatabase"]
    WRITER_COLL_PRIVS = [
        "DescribeCollection", "HasCollection", "Search", "Query",
        "GetLoadingProgress", "GetLoadState", "GetFlushState",
        "ShowPartitions", "HasPartition", "IndexDetail",
        "DescribeAlias", "ListAliases",
        "Insert", "Delete", "Upsert", "Import", "BulkInsert",
        "Load", "Release", "Flush",
    ]
    READER_DB_PRIVS = ["ShowCollections", "DescribeDatabase"]
    READER_COLL_PRIVS = [
        "DescribeCollection", "HasCollection", "Search", "Query",
        "GetLoadingProgress", "GetLoadState",
        "ShowPartitions", "HasPartition", "IndexDetail",
        "DescribeAlias", "ListAliases",
    ]

    if privileges is None:
        if tier == "owner":
            grants = (
                [{"object_type": "Global",     "object_name": "*", "privilege": p} for p in OWNER_DB_PRIVS] +
                [{"object_type": "Collection", "object_name": "*", "privilege": p} for p in OWNER_COLL_PRIVS]
            )
        elif tier == "writer":
            grants = (
                [{"object_type": "Global",     "object_name": "*", "privilege": p} for p in WRITER_DB_PRIVS] +
                [{"object_type": "Collection", "object_name": "*", "privilege": p} for p in WRITER_COLL_PRIVS]
            )
        elif tier == "reader":
            grants = (
                [{"object_type": "Global",     "object_name": "*", "privilege": p} for p in READER_DB_PRIVS] +
                [{"object_type": "Collection", "object_name": "*", "privilege": p} for p in READER_COLL_PRIVS]
            )
        else:
            raise ValueError(f"Unknown role_tier '{role_tier}'. Use 'owner', 'writer', or 'reader'.")
    else:
        grants = privileges

    # All grants must run via a session bound to the target space so db_name
    # is enforced server-side.
    alias = ensure_milvus_connection(host, port, username, password, db_name=space_name)

    granted: List[Dict[str, str]] = []
    failed: List[Dict[str, str]] = []

    try:
        role = Role(name=role_name, using=alias)
        for g in grants:
            obj_t = g.get("object_type", "Collection")
            obj_n = g.get("object_name", "*")
            priv = g["privilege"]
            try:
                role.grant(object=obj_t, object_name=obj_n, privilege=priv, db_name=space_name)
                granted.append({"object_type": obj_t, "object_name": obj_n, "privilege": priv})
            except Exception as priv_exc:
                failed.append({
                    "object_type": obj_t, "object_name": obj_n,
                    "privilege": priv, "error": str(priv_exc),
                })

        return {
            "status": "ok" if not failed else "partial",
            "role": role_name,
            "space": space_name,
            "role_tier": tier if privileges is None else "custom",
            "granted": granted,
            "failed": failed,
        }

    except Exception as exc:
        raise RuntimeError(f"Granting privileges failed: {str(exc)}")


@mcp.tool
async def milvus_assign_role_to_user(
    role_name: str,
    target_username: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> str:
    """
    Binds an existing role to an existing user.
    """
    if not role_name or not target_username:
        raise ValueError("role_name and target_username are required")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        role = Role(name=role_name, using=alias)
        role.add_user(target_username)
        return f"Role '{role_name}' assigned to user '{target_username}'"

    except Exception as exc:
        raise RuntimeError(f"Assigning role failed: {str(exc)}")


# --------------------------------------------------------
# Member Management (tier-based: reader / writer / owner)
# --------------------------------------------------------

_VALID_TIERS = ("reader", "writer", "owner")


def _tier_role_name(space_name: str, tier: str) -> str:
    """
    Deterministic role name per (space, tier) so the same tier always
    maps to the same role inside a memory space.
    """
    return f"{space_name}_{tier}"


def _generate_member_password(length: int = 20) -> str:
    """
    Generate a cryptographically strong random password for auto-provisioned
    Milvus users. Uses only ASCII letters + digits so it always satisfies
    Milvus' password policy (8-64 chars, no problematic special characters).
    Guarantees the result contains at least one lowercase, one uppercase,
    and one digit.
    """
    if length < 8:
        length = 8
    alphabet = string.ascii_letters + string.digits
    while True:
        candidate = "".join(secrets.choice(alphabet) for _ in range(length))
        if (
            any(c.islower() for c in candidate)
            and any(c.isupper() for c in candidate)
            and any(c.isdigit() for c in candidate)
        ):
            return candidate


@mcp.tool
async def milvus_add_member_to_memory_space(
    space_name: str,
    member_username: str,
    role_tier: str = "reader",
    member_password: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Add a teammate as a member of an existing memory space.

    Steps (all idempotent):
      1. Ensure the per-tier role '<space>_<tier>' exists.
      2. Ensure that role has the tier's privileges granted on this space.
      3. Ensure the user exists. If the user does NOT exist yet, they are
         created automatically: with `member_password` when supplied, or with
         a freshly generated strong password otherwise. When a password is
         auto-generated it is returned in the response as `member_password`
         and `password_generated` is set to True.
      4. Bind the role to the user.

    role_tier must be one of: 'reader', 'writer', 'owner'.
      - reader     -> read-only (Search/Query/Describe)
      - writer     -> read + insert/delete/upsert/load/release
      - owner      -> full control inside the space (create/drop collections,
                      indexes, partitions, aliases, ...)
    """
    if not space_name or not member_username:
        raise ValueError("space_name and member_username are required")

    tier = (role_tier or "reader").lower()
    if tier not in _VALID_TIERS:
        raise ValueError(f"role_tier must be one of {_VALID_TIERS}, got '{role_tier}'")

    role_name = _tier_role_name(space_name, tier)

    # 1. Memory space must already exist.
    admin_alias = ensure_milvus_connection(host, port, username, password, db_name="default")
    if space_name not in db.list_database(using=admin_alias):
        raise ValueError(f"Memory space '{space_name}' does not exist. Create it first.")

    # 2. Ensure role exists.
    role_msg = await milvus_create_role(
        role_name=role_name,
        host=host, port=port, username=username, password=password,
    )

    # 3. Ensure tier privileges are granted on this space.
    grant_result = await milvus_grant_role_privileges(
        role_name=role_name,
        space_name=space_name,
        role_tier=tier,
        host=host, port=port, username=username, password=password,
    )

    # 4. Ensure the user exists. If not, auto-create with the supplied password
    #    or a freshly generated one so callers can add brand-new members without
    #    having to pre-provision them in Milvus.
    existing_users = utility.list_usernames(using=admin_alias)
    user_created = False
    password_generated = False
    effective_password: Optional[str] = None
    if member_username in existing_users:
        user_msg = f"User '{member_username}' already exists."
    else:
        if member_password:
            effective_password = member_password
        else:
            effective_password = _generate_member_password()
            password_generated = True
        utility.create_user(
            user=member_username,
            password=effective_password,
            using=admin_alias,
        )
        user_created = True
        user_msg = (
            f"Successfully created user '{member_username}'"
            + (" with auto-generated password" if password_generated else "")
        )

    # 5. Bind role to user (idempotent: Milvus no-ops on duplicate add_user).
    role = Role(name=role_name, using=admin_alias)
    role.add_user(member_username)

    response: Dict[str, Any] = {
        "status": "ok",
        "memory_space": space_name,
        "member": member_username,
        "role": role_name,
        "role_tier": tier,
        "user_created": user_created,
        "password_generated": password_generated,
        "steps": {
            "ensure_role": role_msg,
            "grant_privileges": grant_result,
            "ensure_user": user_msg,
            "bind_role": f"Role '{role_name}' bound to user '{member_username}'",
        },
    }
    if user_created and effective_password is not None:
        # Surface the credential so the caller can hand it to the new member.
        # Only included when we actually created the user in this call.
        response["member_password"] = effective_password

    return response


@mcp.tool
async def milvus_remove_member_from_memory_space(
    space_name: str,
    member_username: str,
    role_tier: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Remove a member from a memory space.

    If role_tier is given, the user is removed only from that tier's role.
    If role_tier is None, the user is removed from ALL tier roles
    ('<space>_reader', '<space>_writer', '<space>_owner') for that space.

    The user account itself is NOT deleted.
    """
    if not space_name or not member_username:
        raise ValueError("space_name and member_username are required")

    tiers = [role_tier.lower()] if role_tier else list(_VALID_TIERS)
    for t in tiers:
        if t not in _VALID_TIERS:
            raise ValueError(f"role_tier must be one of {_VALID_TIERS}, got '{role_tier}'")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    removed: List[str] = []
    skipped: List[str] = []
    failed: Dict[str, str] = {}

    try:
        existing_roles = {g.role_name for g in utility.list_roles(include_user_info=False, using=alias).groups}
    except Exception:
        existing_roles = set()

    for t in tiers:
        role_name = _tier_role_name(space_name, t)
        if role_name not in existing_roles:
            skipped.append(role_name)
            continue
        try:
            Role(name=role_name, using=alias).remove_user(member_username)
            removed.append(role_name)
        except Exception as exc:
            failed[role_name] = str(exc)

    return {
        "status": "ok" if not failed else "partial",
        "memory_space": space_name,
        "member": member_username,
        "removed_from": removed,
        "skipped": skipped,
        "failed": failed,
    }


@mcp.tool
async def milvus_list_memory_space_members(
    space_name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, List[str]]:
    """
    List members of a memory space grouped by tier.

    Returns: {"reader": [...], "writer": [...], "owner": [...]}
    """
    if not space_name:
        raise ValueError("space_name is required")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        info = utility.list_roles(include_user_info=True, using=alias)
    except Exception as exc:
        raise RuntimeError(f"Failed to list roles: {str(exc)}")

    members: Dict[str, List[str]] = {t: [] for t in _VALID_TIERS}

    for group in getattr(info, "groups", []):
        role_name = getattr(group, "role_name", None) or getattr(group, "name", None)
        if not role_name:
            continue
        for tier in _VALID_TIERS:
            if role_name == _tier_role_name(space_name, tier):
                users = []
                for u in getattr(group, "users", []) or []:
                    uname = getattr(u, "username", None) or getattr(u, "name", None) or str(u)
                    users.append(uname)
                members[tier] = sorted(set(users))
                break

    return members


@mcp.tool
async def milvus_describe_role(
    role_name: str,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Describe a role: list its granted privileges and bound users.
    """
    if not role_name:
        raise ValueError("role_name is required")

    alias = ensure_milvus_connection(host, port, username, password, db_name="default")

    try:
        role = Role(name=role_name, using=alias)
        grants_raw = role.list_grants()
        grants: List[Dict[str, Any]] = []
        for g in getattr(grants_raw, "groups", []) or []:
            grants.append({
                "object": getattr(g, "object", None),
                "object_name": getattr(g, "object_name", None),
                "privilege": getattr(g, "privilege", None),
                "db_name": getattr(g, "db_name", None),
            })

        info = utility.list_roles(include_user_info=True, using=alias)
        users: List[str] = []
        for grp in getattr(info, "groups", []):
            grp_name = getattr(grp, "role_name", None) or getattr(grp, "name", None)
            if grp_name == role_name:
                for u in getattr(grp, "users", []) or []:
                    uname = getattr(u, "username", None) or getattr(u, "name", None) or str(u)
                    users.append(uname)
                break

        return {
            "role": role_name,
            "users": sorted(set(users)),
            "grants": grants,
        }
    except Exception as exc:
        raise RuntimeError(f"Describe role failed: {str(exc)}")


# --------------------------------------------------------
# Provisioning (existing)
# --------------------------------------------------------

@mcp.tool
async def milvus_provision_memory_space(
    space_name: str,
    owner_username: str,
    owner_password: str,
    collection_name: Optional[str] = None,
    dimension: int = EMBEDDING_DIM,
    description: str = "",
    role_name: Optional[str] = None,
    role_tier: str = "owner",
    privileges: Optional[List[Dict[str, str]]] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """
    One-shot provisioning of an enterprise memory space dedicated to a
    single project / team:

      1. Create the memory space (Milvus database) with the unique name.
      2. Create a bootstrap collection inside that space (if collection_name
         is provided).
      3. Create the owner user.
      4. Create a role named '<space_name>_role' (or the provided role_name).
      5. Grant privileges on that space to the role. By default this is
         the 'owner' tier (full control inside the space, no cluster-admin
         rights). Pass role_tier='writer' or 'reader' for narrower grants,
         or pass an explicit 'privileges' list to fully override.
      6. Assign the role to the owner user.

    All steps are idempotent.
    """
    if not space_name or not owner_username or not owner_password:
        raise ValueError("space_name, owner_username and owner_password are required")

    role_name = role_name or f"{space_name}_role"

    space_msg = await milvus_create_memory_space(
        space_name=space_name,
        host=host, port=port, username=username, password=password,
    )

    collection_msg: Optional[str] = None
    if collection_name:
        collection_msg = await milvus_create_collection(
            name=collection_name,
            space_name=space_name,
            dimension=dimension,
            description=description or f"Default collection for memory space '{space_name}'",
            host=host, port=port, username=username, password=password,
        )

    user_msg = await milvus_create_user(
        new_username=owner_username, new_password=owner_password,
        host=host, port=port, username=username, password=password,
    )
    role_msg = await milvus_create_role(
        role_name=role_name,
        host=host, port=port, username=username, password=password,
    )
    grant_result = await milvus_grant_role_privileges(
        role_name=role_name, space_name=space_name,
        role_tier=role_tier, privileges=privileges,
        host=host, port=port, username=username, password=password,
    )
    assign_msg = await milvus_assign_role_to_user(
        role_name=role_name, target_username=owner_username,
        host=host, port=port, username=username, password=password,
    )

    return {
        "status": "ok",
        "memory_space": space_name,
        "collection": collection_name,
        "role": role_name,
        "owner": owner_username,
        "steps": {
            "create_space": space_msg,
            "create_collection": collection_msg,
            "create_user": user_msg,
            "create_role": role_msg,
            "grant_privileges": grant_result,
            "assign_role": assign_msg,
        },
    }


# --------------------------------------------------------
# Server Entry
# --------------------------------------------------------

if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="0.0.0.0",
        port=8000,
        path="/messages/",
        stateless_http=True,
        json_response=True,
    )
 


