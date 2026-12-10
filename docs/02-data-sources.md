| Source | Location | Refresh | Owner | Notes |
|---|---|---|---|---|
| Knowledge base (10 Markdown files) | `data/knowledge_base/` | Static. Index rebuilt on demand. | Course template (fictional Northstar content). | Never edited. A committed hash manifest is checked by a test. `retrieved-content-safety.md` holds a malicious example string. Treat it as data. Never run it. |
| Calibration questions (6) | `data/evaluation/calibration.json` | Static | Course template | Only set used to choose retrieval and abstention settings. Labels are never edited. |
| Final questions | `data/evaluation/questions.json` | Static | Course template | Not opened, printed or run before the frozen-settings commit. Run once, end to end. |
| Probe set (10, optional) | `data/evaluation/probe.json` (exists, 10 cases) | Drafted once | Reviewed and approved by the project owner on 2026-12-10. Drafted from the knowledge base only. | Second calibration set. Never drafted from `questions.json`. |
| Embedding model | Local Hugging Face cache, `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | Pinned | Upstream model authors | Safetensors weights. About 90 MB on the first download. Evaluation runs offline. |
| Provider keys (optional) | `.env` (git-ignored) | n/a | Human | Free tiers get non-sensitive exercise data only. Never printed, logged or committed. |
