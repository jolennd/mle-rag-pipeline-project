"""Thin command line for the Northstar RAG assistant. The work happens in the modules."""

import json
from collections.abc import Callable
from pathlib import Path

import click
from dotenv import find_dotenv, load_dotenv

from northstar_rag import (
    calibration,
    config,
    evaluation,
    frozen,
    generation,
    index,
    ingestion,
    pipeline,
)

FORMATS = ("text", "json")
YES_NO = {True: "yes", False: "no", None: "n/a"}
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


def _fmt(value: float | None) -> str:
    return "none" if value is None else f"{value:.4f}"


@main.command("calibrate")
@format_option
@click.pass_context
def calibrate_command(ctx: click.Context, output_format: str) -> None:
    """Score every calibration case in both chunking modes. Chooses no threshold."""
    kb_dir = Path(
        config.env_or_default("KNOWLEDGE_BASE_DIR", config.DEFAULT_KNOWLEDGE_BASE_DIR)
    )
    manifest = Path(
        config.env_or_default(
            "SOURCE_MANIFEST_PATH", config.DEFAULT_SOURCE_MANIFEST_PATH
        )
    )
    cases_path = Path(
        config.env_or_default("CALIBRATION_PATH", config.DEFAULT_CALIBRATION_PATH)
    )
    collection = config.env_or_default(
        "INDEX_COLLECTION", config.DEFAULT_INDEX_COLLECTION
    )
    try:
        from northstar_rag import (
            embedding,
        )  # lazy: importing it loads sentence-transformers

        top_k = config.top_k_from_env()
        cases = calibration.load_cases(
            cases_path
        )  # refuses questions.json before opening it
        ingestion.verify_sources(kb_dir, manifest)
        documents = ingestion.load_documents(kb_dir)
        model_name, revision = embedding.resolve_model_and_revision()
        factory: Callable = ctx.obj.get("embedder_factory", embedding.load_embedder)
        result = calibration.calibrate(
            cases,
            documents,
            factory(),
            top_k=top_k,
            collection_prefix=collection,
            embedding_model=model_name,
            embedding_revision=revision,
        )
    except (ValueError, OSError, ingestion.SourceMismatchError) as error:
        raise click.ClickException(str(error)) from error

    lines = [f"Top-k: {top_k}"]
    for mode, report in result["modes"].items():
        lines += ["", f"Mode: {mode}"]
        for case in report["cases"]:
            top = case["top_k_chunks"][0]
            hit = YES_NO[case["expected_in_top_k"]]
            terms_flag = YES_NO[case["terms_in_top_k_context"]]
            lines.append(
                f"  {case['id']}: top-1 {case['top1_score']:.4f} ({top['document_id']}), "
                f"expected in top-k: {hit}, first correct rank: {case['first_correct_rank'] or 'n/a'}, "
                f"first term rank: {case['first_term_rank'] or 'n/a'}, "
                f"terms in top-k: {terms_flag}"
            )
        lines += [
            f"  Lowest supported top-1: {_fmt(report['lowest_supported_top1'])}",
            f"  Highest unsupported top-1: {_fmt(report['highest_unsupported_top1'])}",
        ]
    _emit(result, output_format, lines)


def _ref_lines(items) -> list[str]:
    return [f"  {i['document_id']}#{i['chunk_index']} {i['score']:.4f}" for i in items]


@main.command("ask")
@click.argument("question")
@format_option
@click.pass_context
def ask_command(ctx: click.Context, question: str, output_format: str) -> None:
    """Answer one question from the knowledge base with citations, or abstain."""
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

        settings = pipeline.settings_from_env()
        generator = generation.generator_from_env()
        model_name, revision = embedding.resolve_model_and_revision()
        factory: Callable = ctx.obj.get("embedder_factory", embedding.load_embedder)
        with pipeline.Pipeline.build(
            settings,
            factory(),
            kb_dir=kb_dir,
            manifest_path=manifest,
            collection_name=collection,
            embedding_model=model_name,
            embedding_revision=revision,
            generator=generator,
        ) as built:
            answer = built.ask(question)
    except (
        ValueError,
        OSError,
        ingestion.SourceMismatchError,
        generation.GenerationError,
    ) as error:
        raise click.ClickException(str(error)) from error

    data = answer.to_dict()
    generator_name = (
        "extractive"
        if isinstance(generator, generation.ExtractiveGenerator)
        else "live"
    )
    data["settings"] = {
        "chunk_mode": settings.chunk_mode,
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "min_coverage": settings.min_coverage,
        "generator": generator_name,
    }
    decision = f"abstained ({answer.reason})" if answer.abstained else "answered"
    lines = [f"Question: {answer.question}", f"Decision: {decision}"]
    if not answer.abstained:
        lines += [
            f"Answer: {answer.answer}",
            f"Citations: {', '.join(answer.citations)}",
        ]
    lines += [
        f"Top score: {_fmt(answer.top_score)}",
        f"Coverage: {_fmt(answer.coverage)}",
        "Retrieved:",
        *_ref_lines(data["retrieved"]),
        "Evidence:",
        *_ref_lines(data["evidence"]),
        f"Safety events: {len(answer.safety_events)}",
    ]
    _emit(data, output_format, lines)


DEFAULT_FINAL_CASES = "data/evaluation/questions.json"


def _load_embedder_offline(
    ctx: click.Context, embedding, model_name: str, revision: str
):
    """Load the embedder in offline mode. A missing cache is a clear error, never a download."""
    factory = ctx.obj.get("embedder_factory")
    try:
        with embedding.offline_mode():
            return factory() if factory else embedding.load_embedder(offline=True)
    except Exception as error:  # noqa: BLE001 - any load failure means the cache is unusable
        raise click.ClickException(
            f"The embedding model {model_name} (revision {revision}) could not be loaded from "
            "the local cache, and evaluate never downloads it. Run `uv run northstar-rag rebuild` "
            f"once first to download it into the cache. ({type(error).__name__})"
        ) from None


def _check_frozen_hash(settings_path: Path, record_path: Path) -> dict:
    """Load the frozen settings and refuse when they differ from the stored calibration record."""
    settings = frozen.load_frozen_settings(settings_path)
    if not record_path.is_file():
        raise click.ClickException(f"Calibration record not found: {record_path}")
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        stored = record["settings_hash"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise click.ClickException(
            f"{record_path} holds no settings_hash: {error}"
        ) from error
    current = frozen.settings_hash(settings)
    if stored != current:
        raise click.ClickException(
            f"The settings hash of {settings_path} ({current[:12]}) differs from the one in "
            f"{record_path} ({str(stored)[:12]}). Refusing to evaluate with settings that were not "
            "calibrated."
        )
    return settings


@main.command("evaluate")
@click.option(
    "--cases",
    "cases",
    type=str,
    default=DEFAULT_FINAL_CASES,
    show_default=True,
    help="Case file (the final question set by default).",
)
@click.option(
    "--output",
    "output",
    type=str,
    required=True,
    help="Json results file. A markdown table is written next to it. Never overwritten.",
)
@format_option
@click.pass_context
def evaluate_command(
    ctx: click.Context, cases: str, output: str, output_format: str
) -> None:
    """Evaluate both chunk modes at the frozen settings. Refuses a changed hash or an existing output."""
    json_path = Path(output)
    markdown_path = json_path.with_suffix(".md")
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
    settings_path = config.frozen_settings_path_from_env() or Path(
        config.DEFAULT_FROZEN_SETTINGS_PATH
    )
    try:
        from northstar_rag import (
            embedding,
        )  # lazy: importing it loads sentence-transformers

        settings = _check_frozen_hash(
            settings_path, config.frozen_record_path_from_env()
        )
        for target in (json_path, markdown_path):
            if target.exists():
                raise click.ClickException(
                    f"{target} already exists. The final run happens once, so it is not overwritten."
                )
        loaded = calibration.load_cases(Path(cases), allow_final_questions=True)
        ingestion.verify_sources(kb_dir, manifest)
        documents = ingestion.load_documents(kb_dir)
        top_k = config.top_k_from_env()
        generator = generation.generator_from_env()
        generator_kind = (
            "extractive"
            if isinstance(generator, generation.ExtractiveGenerator)
            else "live"
        )
        model_name, revision = embedding.resolve_model_and_revision()
        embedder = _load_embedder_offline(ctx, embedding, model_name, revision)
        modes = {}
        for mode in settings["chunk_modes"]:
            mode_settings = pipeline.PipelineSettings(
                mode,
                top_k,
                float(settings["min_score"][mode]),
                float(settings["min_term_coverage"]),
            )
            with pipeline.Pipeline.build(
                mode_settings,
                embedder,
                kb_dir=kb_dir,
                manifest_path=manifest,
                collection_name=f"{collection}_evaluate_{mode}",
                embedding_model=model_name,
                embedding_revision=revision,
                generator=generator,
            ) as built:
                modes[mode] = evaluation.evaluate_mode(
                    loaded, built.ask, documents, generator_kind=generator_kind
                )
    except (
        ValueError,
        OSError,
        ingestion.SourceMismatchError,
        generation.GenerationError,
    ) as error:
        raise click.ClickException(str(error)) from error

    result = {
        "settings_hash": frozen.settings_hash(settings),
        "top_k": top_k,
        "generator": generator_kind,
        "settings": {
            mode: {
                "min_score": float(settings["min_score"][mode]),
                "min_coverage": float(settings["min_term_coverage"]),
            }
            for mode in settings["chunk_modes"]
        },
        "notes": evaluation.METRIC_NOTES,
        "modes": modes,
    }
    try:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(result, indent=2) + "\n")
        with markdown_path.open("x", encoding="utf-8") as handle:
            handle.write(evaluation.render_markdown(result))
    except OSError as error:
        raise click.ClickException(str(error)) from error

    lines = [f"Results: {json_path}", f"Table: {markdown_path}"]
    for mode, report in modes.items():
        agg = report["aggregates"]
        lines += [
            "",
            f"Mode: {mode}",
            f"  Cases: {agg['cases']} ({agg['supported']} supported, {agg['unsupported']} unsupported)",
            f"  Decision accuracy: {_fmt(agg['decision_accuracy'])}",
            f"  Wrong answers: {agg['wrong_answers']}, wrong abstentions: {agg['wrong_abstentions']}",
            f"  Recall@k: {_fmt(agg['recall_at_k'])}, MRR: {_fmt(agg['mrr'])}",
            f"  Citation validity: {_fmt(agg['citation_validity_rate'])}",
            f"  Faithfulness (rule proxy): {_fmt(agg['faithfulness_rate'])}",
            f"  Relevance (rule proxy): {_fmt(agg['relevance_rate'])}",
        ]
    _emit(result, output_format, lines)
