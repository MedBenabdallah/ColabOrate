# AGENTS.md — `ml-colab-agent`

## Project Overview
`ml-colab-agent` is a stateful, hybrid multi-agent ML/DL training system built with **LangGraph** (`StateGraph` + `MemorySaver`). It profiles a local dataset, proposes candidate models, pauses for Human-in-the-Loop (HITL) selection, generates self-contained training and inference scripts, runs training headlessly on a remote **Google Colab T4 GPU** via `google-colab-cli`, self-heals runtime tracebacks automatically, and downloads trained weights locally.

- **Supported Modalities & Tasks:**
  - Tabular (`classification`, `regression`, `recommendation`)
  - Image Classification (`image_classification`)
  - Image Segmentation (`image_segmentation`, binary and multi-class)
- **Architecture Scope Freeze:** Keep the existing 5-node workflow intact:
  `profiler -> architect -> [HITL interrupt_before="engineer"] -> engineer -> executor <-> debugger`
  Do **not** add new agents (e.g., Critic/Reflection loops) or refactor `agents/` and `sandbox/` unless explicitly requested.

---

## Repository Structure
- `main.py` — CLI entry point (`run_autonomous_trainer`) and HITL terminal prompt.
- `state.py` — `AgentState` TypedDict and Pydantic schemas (`ArchitectureProposalList`, etc.).
- `graph.py` — Compiled LangGraph (`MemorySaver`, `interrupt_before=["engineer"]`, conditional retry edge `executor <-> debugger`).
- `config.py` — LLM factory (`get_llm`, configured for Gemini `gemini-3.5-flash-lite` via `langchain_google_genai`).
- `agents/profiler.py` — Agent 1: cleans `./workspace/extracted_data`, detects tabular vs. image classification vs. image segmentation, extracts schema/classes/mask metadata.
- `agents/architect.py` — Agent 2: generates 3 modality-appropriate tiers (`Option_A`, `Option_B`, `Option_C`) and selects `recommended_option_id` (`is_recommended=True`).
- `agents/engineer.py` — Agent 3: synthesizes `workspace/train.py` (with Colab pip bootstrapper) and `predict.py`.
- `agents/debugger.py` — Agent 4: self-healing agent that patches `train.py` from Colab tracebacks (bounded by `MAX_RETRIES`).
- `sandbox/colab_mcp_client.py` — Agent 5: manages Colab T4 session, dataset upload or Google Drive symlink, live-streamed execution, and artifact download.
- `workspace/` — Ephemeral per-run directory (`extracted_data/`, `prepared_dataset.csv`, `train.py`).
- `saved_models/` — Verified output artifacts (`verified_train.py`, `predict.py`, `model_weights.safetensors` or `model_weights.joblib`, `config.json`).

---

## Environment & Commands (Windows PowerShell)
- **Host OS / Python:** Windows, Python 3.13 inside `.venv`.
- **Activate venv:**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Gemini configuration:** Copy `.env.example` to `.env` and set `GOOGLE_API_KEY`. Override `GEMINI_MODEL` only when needed. The Colab adapter sets the OAuth environment option on each child process.
- **Run CLI Pipeline:**
  ```powershell
  python -u main.py
  ```
- **Syntax Check (run after edits):**
  ```powershell
  Get-ChildItem -Recurse -Filter *.py |
    Where-Object { $_.FullName -notmatch '\\(\.venv|workspace|saved_models)\\' } |
    ForEach-Object { python -m py_compile $_.FullName }
  ```

---

## Non-Obvious Constraints & Solved Bugs (DO NOT REGRESS)

### 1. `google-colab-cli` Execution Rules
- **Session Name:** Hardcoded T4 session is `ml-agent-session` (`colab new -s ml-agent-session --gpu T4`).
- **OAuth Scope:** Every `colab` subprocess **must** run with `OAUTHLIB_RELAX_TOKEN_SCOPE=1` in `env`.
- **No Inline Code Arguments:** `colab exec` does **not** accept a Python string as a positional CLI argument. Always pass scripts via `-f <file_path>` or via `stdin`.
- **Unlimited Timeout & Real-Time Streaming:**
  - `colab exec` defaults to a **30-second silence timeout**, which disconnects locally while leaving the Colab GPU kernel stuck running in the background.
  - Always pass `--timeout 0` for training execution and run via `subprocess.Popen` (`PYTHONUNBUFFERED=1`, line-buffered stdout) instead of `subprocess.run(capture_output=True)` so epochs stream live with no artificial timeout cap.
- **Interactive Drive Mount:** `colab drivemount -s ml-agent-session` is interactive on every fresh VM (prints an OAuth URL and waits for an authorization code). Always check whether `/content/drive/MyDrive` already exists before calling `drivemount`, and never hide its prompt with `capture_output=True`. Note: Drive mount persists for the life of the VM; users should pre-mount in terminal before running a web UI if using a fresh VM.

### 2. Dataset Routing & Disk Hygiene
- **Hybrid Transfer Policy:**
  - Small tabular CSVs (<= 15 MB) upload via `colab upload` to `/content/dataset.csv`.
  - Vision `.zip` archives and prepared CSVs over 15 MiB use a Google Drive symlink at `/content/dataset.zip` or `/content/dataset.csv`, respectively.
- **Case-Sensitive Drive Folder:** Remote datasets live in `/content/drive/MyDrive/ML_DATA/<filename>` (`ML_DATA` is strictly uppercase).
- **Prevent Stale Dataset Leakage:**
  - Locally, start each extraction with a clean `workspace/extracted_data`. Validate archive paths and available disk space before extraction.
  - Remotely on Colab, be mindful of stale `/content/dataset` when switching between different `.zip` datasets (e.g., classification vs. segmentation) on the same `ml-agent-session`.

### 3. Gemini 3.5 SDK Quirk
- `gemini-3.5-flash-lite` uses fixed sampling defaults (the `temperature` `UserWarning` is expected and harmless).
- During `.astream()`, `chunk.content` can arrive as a **`list` of content blocks** rather than a plain `str`. Always normalize chunks through a text extractor helper (`_extract_text`) in both `agents/engineer.py` and `agents/debugger.py`.

### 4. Colab Dependency Bootstrapper (`agents/engineer.py`)
- `BUILTIN_OR_COLAB` **must** include `set(sys.stdlib_module_names)` so Python standard-library modules (like `zipfile`) are never passed to `pip install`.
- Keep PyPI package name mappings intact (including `segmentation_models_pytorch` -> `segmentation-models-pytorch` and `albumentations` -> `albumentations`).

### 5. Vision & Segmentation Specifics
- Segmentation datasets (such as BRISC 2025) often store images as `.jpg` and masks as `.png`. Generated scripts must pair images and masks by **filename stem** (`Path(f).stem`), resize masks with `NEAREST` interpolation, and binarize binary masks cleanly.
- Every `print(...)` inside generated `train.py` scripts must use `flush=True` so logs stream immediately.

### 6. Execution & Artifact Contracts
- **Success Signal:** `Executor` marks a run successful only when exit code is `0`, `TRAINING_STATUS: SUCCESS` appears in output, and no uncaught traceback is present.
- **Metric Marker:** Training scripts print `FINAL_VAL_METRIC: <metric_name>=<value>`.
- **Downloaded Artifacts (`./saved_models/`):**
  - DL / Image models: `model_weights.safetensors`, `config.json`, `verified_train.py`, `predict.py`.
  - Classical ML models: `model_weights.joblib`, `verified_train.py`, `predict.py`.

---

## Streamlit interface
`streamlit_app.py` wraps the existing LangGraph pipeline. Keep the CLI entry point working and limit changes to the agent logic to those needed by both interfaces.

### UI Functional Requirements
1. **Dataset Input & Colab Status:**
   - Allow uploading a `.csv` / `.zip` file (saved into `./workspace/uploads/`) or entering an existing local dataset path.
   - Show active Colab session status (`colab sessions`) and remind the user if a `.zip` file must also exist in Google Drive `MyDrive/ML_DATA/`.
2. **Phase 1 — Profile & Model Selection (HITL):**
   - Store the compiled graph and `thread_id` in `st.session_state` so LangGraph's `MemorySaver` checkpoint persists across Streamlit reruns.
   - Run `graph.ainvoke(initial_state, config)` up to `interrupt_before=["engineer"]`.
   - Display detected modality, task type, dataset profile summary, and the 3 proposed architectures (`Option_A`, `Option_B`, `Option_C`) highlighting `is_recommended` (`★ RECOMMENDED`) and `recommendation_reason`.
   - Provide a selector for `user_choice`, an optional text box for `user_feedback` (hyperparameter overrides), and a **Start Training** button.
3. **Phase 2 — Live Code, Training Logs & Self-Healing View:**
   - Resume the graph with `graph.aupdate_state(...)` and `graph.ainvoke(None, config)`.
   - Stream generated `train.py` code, live Colab epoch logs, and any Agent 4 (`Debugger`) retry patches in real time into UI containers without blocking or timing out.
4. **Results & Artifact Downloads:**
   - Parse and display `FINAL_VAL_METRIC` clearly (e.g., `st.metric`).
   - Provide download buttons for all generated artifacts in `./saved_models/` (`model_weights.*`, `config.json`, `verified_train.py`, `predict.py`).