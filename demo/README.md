# Hosted demo

A read-only version of the dashboard that needs no MySQL, Neo4j, Ollama or embedding model, so it can run on
Streamlit Community Cloud.

```bash
.venv/bin/streamlit run dashboard/demo.py --server.address localhost
```

**Streamlit Community Cloud:** main file `dashboard/demo.py`, Python 3.13, no secrets. It installs
`dashboard/requirements.txt`, not the full `requirements.txt`. The first start downloads the Qwen tokenizer
from Hugging Face.

| File | Contents |
|---|---|
| `memcomp_demo.db` | Copy of `data/dashboard_dev.db`: RMB dev seeds 3 and 4 (synthetic), real Qwen extraction, prebuilt M-II, M-IV and M-IV′ versions |
| `results/` | `config.json` and summary CSVs of the P6, P7a and P7b runs, plus the study manifests |

Differences from the full dashboard:

* The research agent page explains that live chat needs the local model, and shows a screenshot.
* New compaction runs are off; the prebuilt versions can be inspected and compared.
* Void and pilot runs, and the per-question outputs, are not included.
* The app works on a temporary copy of the database, so the file here never changes.
