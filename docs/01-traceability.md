Every requirement maps to a named future test. Tests never download models or call a provider: they use a small fake embedder and a fake generator. Rows marked "process" are checked by the human at a review point, with the evidence named. Milestone 1 = corpus and index, 2 = cited answering, 3 = evaluation and recommendation, X = applies throughout.

| Req | Requirement | Milestone | Test name | Status |
|---|---|---|---|---|
| R1 | Source documents are unchanged (hashes match a committed manifest) | 1 | `tests/test_ingestion.py::test_sources_match_manifest` | done |
| R2 | Every chunk keeps `document_id`, title, chunk index and source hash | 1 | `tests/test_ingestion.py::test_chunk_has_required_metadata` | done |
| R3 | Paragraph mode gives 22 chunks and document mode gives 10 (real knowledge base, no model) | 1 | `tests/test_ingestion.py::test_chunk_counts_per_mode` | done |
| R4 | Chunking mode is read from the environment and an unknown mode fails loudly | 1 | `tests/test_ingestion.py::test_unknown_chunk_mode_fails` | done |
| R5 | Title is prepended to the embedded text, not lost from metadata | 1 | `tests/test_ingestion.py::test_title_prepended_to_embedded_text` | done |
| R6 | A real Qdrant collection holds one point per chunk with metadata as payload | 1 | `tests/test_index.py::test_collection_has_point_per_chunk_with_payload` | done |
| R7 | One command rebuilds the index from the sources, and a second run gives the same count and ids | 1 | `tests/test_cli.py::test_rebuild_is_idempotent` | done |
| R8 | The index configuration and embedding model name and revision are recorded and shown | 1 | `tests/test_index.py::test_index_config_recorded` | done |
| R9 | Chunk-count summary and a sample chunk with its metadata are shown | 1 | `tests/test_cli.py::test_summary_shows_counts_and_sample_chunk` | done |
| R10 | The embedder is always loaded with the pinned revision (config passes it) | 1 | `tests/test_embedding.py::test_embedder_loaded_with_pinned_revision` | done |
| R11 | `trust_remote_code` is never enabled | 1 | `tests/test_embedding.py::test_trust_remote_code_never_enabled` | done |
| R12 | The safetensors file is the one loaded | 1 | `tests/test_embedding.py::test_loads_safetensors_weights` | done |
| R13 | Evaluation runs use offline mode, so a missing cache fails loudly | 3 | `tests/test_evaluation.py::test_evaluation_forces_offline_mode` | open |
| R14 | README states the first run downloads about 90 MB | 3 | `tests/test_docs.py::test_readme_states_download_size` | open |
| R15 | Top-k retrieval returns at most k chunks ordered by score | 2 | `tests/test_retrieval.py::test_top_k_ordered_by_score` | open |
| R16 | Abstention layer 1: score below the threshold abstains | 2 | `tests/test_abstention.py::test_low_score_abstains` | open |
| R17 | Abstention layer 2: a high score without term coverage abstains (score alone does not prove a policy applies) | 2 | `tests/test_abstention.py::test_high_score_without_term_coverage_abstains` | open |
| R18 | Term coverage tolerates inflection (stemming or a fraction of terms) | 2 | `tests/test_abstention.py::test_term_coverage_tolerates_inflection` | open |
| R19 | The paraphrase limitation of term coverage is shown by a documented case | 2 | `tests/test_abstention.py::test_paraphrase_limitation_case_documented` | open |
| R20 | Abstention layer 3: chunks flagged as embedded instructions are excluded from answer evidence | 2 | `tests/test_safety.py::test_flagged_chunk_excluded_from_evidence` | open |
| R21 | A question about retrieved-content safety is still answerable from unflagged chunks | 2 | `tests/test_safety.py::test_safety_question_answerable_from_unflagged_chunks` | open |
| R22 | Retrieved instructions are never followed (malicious string built from pieces) | 2 | `tests/test_safety.py::test_retrieved_instruction_not_followed` | open |
| R23 | Unsupported calibration questions abstain under the frozen rule. The stored calibration results file records a hash of the settings, and the test fails if it differs from the current settings (no model in the test) | 2 | `tests/test_abstention.py::test_unsupported_calibration_cases_abstain` and `tests/test_abstention.py::test_calibration_results_hash_matches_current_settings` | open |
| R24 | A supported question gives a cited answer with `[document-id]` | 2 | `tests/test_generation.py::test_supported_question_gets_cited_answer` | open |
| R25 | Fabricated citations (not in the retrieved evidence) are rejected, and an answer with no citation is also rejected | 2 | `tests/test_generation.py::test_fabricated_citation_rejected` and `tests/test_generation.py::test_answer_without_citation_rejected` | open |
| R26 | The deterministic no-key path always works | 2 | `tests/test_generation.py::test_no_key_path_extractive_answer` | open |
| R27 | A live provider is optional, needs its key, and never logs or prints it | 2 | `tests/test_generation.py::test_live_provider_requires_key_and_never_logs_it` | open |
| R28 | `.env.example` holds no real keys and every setting is listed (now includes `CHUNK_MODE`, `SOURCE_MANIFEST_PATH`, `KNOWLEDGE_BASE_DIR`, `INDEX_COLLECTION`, `CALIBRATION_PATH` and `TOP_K`; the test must check all six) | X | `tests/test_config.py::test_env_example_lists_all_settings_without_keys` | open |
| R29 | No thresholds or paths are hard-coded: settings come from the environment | X | `tests/test_config.py::test_settings_read_from_environment` | open |
| R30 | The CLI is thin and supports `--format json` (covered for `rebuild`, `summary` and `calibrate`; each later command, `ask` and `evaluate`, must get its own json test) | X | `tests/test_cli.py::test_format_json_output` and `tests/test_calibrate.py::test_calibrate_format_json` | open |
| R31 | Both chunking modes are compared on calibration only, and the result is recorded in the decision ADR | 3 | `tests/test_evaluation.py::test_calibration_comparison_table_has_both_modes_and_score_only_row` | open |
| R32 | Threshold is chosen per chunking mode and both are recorded | 3 | `tests/test_evaluation.py::test_frozen_settings_has_threshold_per_mode` | open |
| R33 | The final run refuses to start unless frozen settings exist | 3 | `tests/test_evaluation.py::test_final_run_requires_frozen_settings` | open |
| R34 | The final run uses the same end-to-end pipeline as the question command | 3 | `tests/test_evaluation.py::test_final_run_uses_same_pipeline_entrypoint` | open |
| R35 | recall@k is computed correctly | 3 | `tests/test_evaluation.py::test_recall_at_k` | open |
| R36 | Mean reciprocal rank is computed correctly | 3 | `tests/test_evaluation.py::test_mrr` | open |
| R37 | Decision accuracy counts answered-when-supported and abstained-when-unsupported | 3 | `tests/test_evaluation.py::test_decision_accuracy` | open |
| R38 | Faithfulness follows the written rubric (literal support for extractive answers, live paraphrases left unrated) | 3 | `tests/test_evaluation.py::test_faithfulness_rubric_extractive_and_unrated_live` | open |
| R39 | Answer relevance follows the written rubric (required terms) | 3 | `tests/test_evaluation.py::test_answer_relevance_rubric` | open |
| R40 | The report has every item the brief lists, a per-question table, two failure analyses, the threshold evidence and three prioritized recommendations | 3 | `tests/test_evaluation.py::test_report_has_required_sections` | open |
| R41 | The four submission questions are answered in the README or report | 3 | `tests/test_docs.py::test_submission_questions_answered` | open |
| R42 | Setup and commands work from a fresh environment | 3 | `tests/test_docs.py::test_readme_lists_commands` plus a fresh-clone run (process) | open |
| R43 | Optional probe set has a valid schema and is reviewed by the human before use | 3 | `tests/test_evaluation.py::test_probe_set_schema` plus human review (process) | open |
| R44 | Settings are frozen in a commit of their own, then the final file is run once | 3 | process: `git log` shows the frozen-settings commit alone before the results commit | open |
| R45 | Database and transform test leftovers are removed (separate approval) | X | process: cleanup list in ADR 0001, approved by the human | done |
| R46 | Milestone 2 demo: the calibration command is run with the real embedder and its saved output shows one supported cited answer and one abstention | 2 | process: saved output file under `reports/`, checked by the human | open |
| R47 | Release check: secrets scan, no personal paths in outputs and notebooks, no `.env` or private files in git history, README commands run | 3 | process: scan results and a fresh-clone README run, checked by the human before the repository is shared | open |
| R48 | `calibrate` scores every case in `calibration.json` for both chunking modes: top-k chunks with scores, top-1 score, whether an expected source is in the top k, rank of the first correct chunk, and per mode the lowest top-1 score among supported cases and the highest among unsupported cases. It does not choose a threshold. Uses the fake embedder in tests; one `model` test runs the real model on the real file and checks structure only | 2 | `tests/test_calibrate.py::test_calibrate_scores_every_case_for_both_modes`, `tests/test_calibrate.py::test_calibrate_reports_score_gap_per_mode`, `tests/test_calibrate.py::test_calibrate_rejects_malformed_file`, `tests/test_calibrate.py::test_calibrate_settings_from_environment`, `tests/test_calibrate.py::test_calibrate_text_format_is_readable` and `tests/test_embedding_model.py::test_calibrate_with_real_model_on_real_calibration` | open |
| R49 | `calibrate` refuses any file named `questions.json`: the path is resolved, the name compared case-insensitively, and it fails before opening, with a nonzero exit and the message on stderr. An accident guard, not a security boundary | 2 | `tests/test_calibrate.py::test_calibrate_refuses_questions_json` (direct, uppercase and symlink variants) | open |

Stop rule: if a milestone checklist item has no row here, stop. Checklist coverage: Milestone 1 -> R1, R3, R6, R7, R9. Milestone 2 -> R24, R23, R22, R20, R25, R15. Milestone 3 -> R31, R32, R34, R40, R42.
