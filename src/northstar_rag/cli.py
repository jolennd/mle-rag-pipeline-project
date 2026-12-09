"""Thin command line for the Northstar RAG assistant. The work happens in the modules."""

import json
from collections.abc import Callable
from pathlib import Path

import click
from dotenv import find_dotenv, load_dotenv

from northstar_rag import config, index, ingestion

FORMATS = ("text", "json")
format_option = click.option(
    "--format",
    "output_format",
    type=click.Choice(FORMATS),
    default="text",
    show_default=True,
    help="Output format. In json mode stdout holds only the JSON.",
)


def _emit(data: dict, output_format: str, lines: list[str]) -> None:
    """Print the result as JSON, or as the given text lines."""
    click.echo(
        json.dumps(data, indent=2) if output_format == "json" else "\n".join(lines)
    )


@click.group()
@click.pass_context
def main(ctx: click.Context) -> None:
    """Northstar RAG assistant."""
    # .env is read from the working directory only, and never overrides the environment.
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path, override=False)
    ctx.ensure_object(dict)


@main.command()
@format_option
@click.pass_context
def rebuild(ctx: click.Context, output_format: str) -> None:
    """Rebuild the vector index from the knowledge base."""
    kb_dir = Path(
        config.env_or_default("KNOWLEDGE_BASE_DIR", config.DEFAULT_KNOWLEDGE_BASE_DIR)
    )
    manifest = Path(
        config.env_or_default(
            "SOURCE_MANIFEST_PATH", config.DEFAULT_SOURCE_MANIFEST_PATH
        )
    )
    collection = config.env_or_default(
        "INDEX_COLLECTION", config.DEFAULT_INDEX_COLLECTION
    )
    try:
        from northstar_rag import (
            embedding,
        )  # lazy: importing it loads sentence-transformers

        mode = ingestion.chunk_mode_from_env()
        ingestion.verify_sources(kb_dir, manifest)
        chunks = ingestion.chunk_documents(ingestion.load_documents(kb_dir), mode)
        model_name, revision = embedding.resolve_model_and_revision()
        factory: Callable = ctx.obj.get("embedder_factory", embedding.load_embedder)
        built = index.build_index(
            chunks,
            factory(),
            collection_name=collection,
            embedding_model=model_name,
            embedding_revision=revision,
            chunk_mode=mode,
        )
        try:
            ids = index.point_ids(built.client, collection)
            index_config = index.read_config(built.client, collection)
        finally:
            built.close()
    except (ValueError, OSError, ingestion.SourceMismatchError) as error:
        raise click.ClickException(str(error)) from error

    result = {
        "collection": collection,
        "chunk_mode": mode,
        "point_count": len(ids),
        "point_ids": ids,
        "config": index_config,
    }
    _emit(
        result,
        output_format,
        [
            f"Index rebuilt: {collection}",
            f"Chunk mode: {mode}",
            f"Points: {len(ids)}",
            f"Embedding model: {index_config['embedding_model']}",
            f"Embedding revision: {index_config['embedding_revision']}",
            f"Vector size: {index_config['vector_size']}",
            f"Distance: {index_config['distance']}",
        ],
    )


@main.command()
@format_option
def summary(output_format: str) -> None:
    """Show document and chunk counts and one sample chunk with its metadata."""
    kb_dir = Path(
        config.env_or_default("KNOWLEDGE_BASE_DIR", config.DEFAULT_KNOWLEDGE_BASE_DIR)
    )
    try:
        mode = ingestion.chunk_mode_from_env()
        documents = ingestion.load_documents(kb_dir)
        counts = {
            m: len(ingestion.chunk_documents(documents, m))
            for m in ingestion.CHUNK_MODES
        }
        sample = ingestion.chunk_documents(documents, mode)[0]
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error

    sample_chunk = {
        "document_id": sample.document_id,
        "title": sample.title,
        "chunk_index": sample.chunk_index,
        "source_hash": sample.source_hash,
        "text": sample.text,
    }
    result = {
        "document_count": len(documents),
        "chunk_mode": mode,
        "chunk_counts": counts,
        "sample_chunk": sample_chunk,
    }
    _emit(
        result,
        output_format,
        [
            f"Documents: {len(documents)}",
            "Chunks per mode:",
            *[f"  {name}: {count}" for name, count in counts.items()],
            f"Current mode: {mode}",
            "Sample chunk:",
            *[f"  {key}: {value}" for key, value in sample_chunk.items()],
        ],
    )
