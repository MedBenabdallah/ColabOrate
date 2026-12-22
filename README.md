# ColabOrate · ml-colab-agent

ColabOrate profiles a local dataset, proposes three model architectures and lets you choose one before training on Google Colab. Follow training from Streamlit or the terminal, then retrieve the weights and scripts locally.

<!-- Add a short recording of model selection and training with the synthetic dataset. -->

## Workflow

```mermaid
flowchart LR
    P[Profiler] --> A[Architect]
    A --> H{Choose a model}
    H --> E[Engineer]
    E --> X[Colab executor]
    X -->|Training error| D[Debugger]
    D -->|Up to 3 retries| X
    X -->|Success| W[Local artifacts]
```

- **Datasets** support tabular classification, regression and recommendation, plus image classification and binary or multiclass segmentation.
- **Training** uses a five-node LangGraph workflow with an in-memory checkpoint at model selection. The Engineer generates training and inference scripts. The Debugger can retry training errors up to three times.
- **Runtime** uses the Google Colab CLI. The executor requests a T4 for deep learning when creating a session. It can reuse an existing `ml-agent-session`.
- **Artifacts** include the trained weights, `verified_train.py` and generated `predict.py` in `saved_models/`. Deep learning runs also download `config.json`. Streamlit shows the final metric when the training script emits `FINAL_VAL_METRIC`.

**Stack** · Python 3.13, LangGraph, Gemini via LangChain, Streamlit, pandas, NumPy, Pillow and Google Colab CLI.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and create a [Gemini API key](https://aistudio.google.com/api-keys). From the repository root, use the commands for your shell.

**PowerShell**

```powershell
uv venv --python 3.13
uv pip sync --require-hashes requirements.txt
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
notepad .env
```

**Bash**

```bash
uv venv --python 3.13
uv pip sync --require-hashes requirements.txt
source .venv/bin/activate
cp .env.example .env
```

Set `GOOGLE_API_KEY` in `.env`. The default model is `gemini-3.5-flash-lite`. Run `colab sessions` in a terminal and complete Google authentication if prompted. The Colab CLI publishes Linux and macOS as its supported platforms. The Python and Streamlit checks for this copy ran on Windows with Colab simulated. [Colab CLI documentation](https://pypi.org/project/google-colab-cli/0.8.0/)

**Start a CLI run with a generated CSV**

```text
python -u main.py
```

To use your own file, run `python -u main.py path/to/dataset.csv`. Use `--target churn` or `--task classification` to override the inferred settings. The CLI prints the proposals and pauses for your choice.

**Start the Streamlit interface**

```text
python -m streamlit run streamlit_app.py
```

Open [127.0.0.1:8501](http://127.0.0.1:8501). Upload a file or enter a local path, click **Profile Dataset & Generate Proposals**, select one of the three proposals and start training. Use one active run per checkout and Colab session.

### Datasets routed through Drive

Prepared CSVs up to 15 MiB upload directly. Vision ZIPs and larger prepared CSVs use a matching file under `MyDrive/ML_DATA/`. For a large tabular input, copy the generated `workspace/prepared_dataset.csv` after profiling. Before starting a Drive-backed run in Streamlit, mount Drive in the terminal. Create a T4 session first if it does not exist.

```text
colab new -s ml-agent-session --gpu T4
colab drivemount -s ml-agent-session
```

## Data and execution

Use synthetic data or files you are authorized to share. Gemini receives a preview of tabular input, dataset metadata and debugging logs. Colab receives the training dataset and runs generated Python after model selection. Run the app locally and keep sensitive files out of the mounted Drive used for training. Load `.joblib` artifacts only from runs you trust.

The local environment is locked in `requirements.txt` with package hashes. An audit flags [CVE-2026-137940](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) in Pillow 13.0.0. The project does not use the affected ImageMath operations. The announced 13.1.0 fix was unavailable on PyPI at verification time.

## Project layout

```text
main.py                     Terminal entry point and demo dataset
streamlit_app.py            Local UI and live training logs
graph.py / state.py         Five-node workflow and shared state
agents/                     Profiling, model proposals, code generation, debugging
sandbox/                    Colab CLI adapter
```
