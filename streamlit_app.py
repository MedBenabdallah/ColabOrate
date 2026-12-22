import asyncio
import concurrent.futures
import io
import queue
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
import streamlit as st

from graph import build_training_graph
from sandbox.colab_mcp_client import _run_colab, SESSION_NAME


# ==============================================================================
# Helper Utilities: Isolated Async Runner & Real-Time Stream Capture
# ==============================================================================
def run_async(coro):
    """Executes an async coroutine in an isolated thread with its own clean event loop.

    Avoids nest_asyncio or modifying Streamlit/Tornado event loops.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(asyncio.run, coro)
        return future.result()


class QueueStdoutWriter:
    """Thread-safe stdout wrapper that forwards output to a Queue and the original stdout."""

    def __init__(self, log_queue: queue.Queue, orig_stdout):
        self.log_queue = log_queue
        self.orig_stdout = orig_stdout

    def write(self, text: str):
        if text:
            self.log_queue.put(text)
            if self.orig_stdout:
                self.orig_stdout.write(text)

    def flush(self):
        if self.orig_stdout:
            self.orig_stdout.flush()


class RealTimeStreamManager:
    """Processes queued stdout chunks on the main Streamlit thread to update UI live."""

    def __init__(
        self,
        log_placeholder,
        progress_bar=None,
        status_placeholder=None,
        metric_col1=None,
        metric_col2=None,
        code_placeholder=None,
    ):
        self.log_placeholder = log_placeholder
        self.progress_bar = progress_bar
        self.status_placeholder = status_placeholder
        self.metric_col1 = metric_col1
        self.metric_col2 = metric_col2
        self.code_placeholder = code_placeholder
        self.buffer = io.StringIO()
        self.current_epoch = 0
        self.total_epochs = 0
        self.last_loss = None
        self.last_val = None
        self.last_code_mtime = 0.0

    def process_chunk(self, text: str):
        if not text:
            return
        self.buffer.write(text)

        # 1. Update live terminal code block (last 4000 chars)
        all_text = self.buffer.getvalue()
        self.log_placeholder.code(all_text[-4000:], language="plaintext")

        # 2. Check for step transitions and status updates
        if self.status_placeholder:
            if "Uploading dataset" in text:
                self.status_placeholder.markdown("📦 **Status:** Uploading dataset to Colab VM...")
            elif "Mounting Google Drive" in text:
                self.status_placeholder.markdown("📂 **Status:** Mounting Google Drive on Colab VM...")
            elif "Executing" in text and "Google Colab" in text:
                self.status_placeholder.markdown("⚡ **Status:** Remote GPU Execution in progress...")
            elif "Downloading weights" in text:
                self.status_placeholder.markdown("📥 **Status:** Training succeeded! Downloading model weights...")
            elif "Self-Healing Debugger" in text:
                self.status_placeholder.markdown("🩹 **Status:** Agent 4 Debugger analyzing traceback & patching code...")

        # 3. Parse real-time Epoch progress: "Epoch 3/10" or "Epoch [3/10]"
        epoch_match = re.search(r"Epoch\s*\[?(\d+)[/\s]+(\d+)\]?", text, re.IGNORECASE)
        if epoch_match and self.progress_bar:
            cur, tot = int(epoch_match.group(1)), int(epoch_match.group(2))
            if tot > 0:
                self.current_epoch = cur
                self.total_epochs = tot
                self.progress_bar.progress(min(cur / tot, 1.0), text=f"Training Epoch {cur}/{tot}")

        # 4. Parse real-time Loss & Validation Metric
        loss_match = re.search(r"(?:train_loss|loss)[:=]\s*([0-9\.]+)", text, re.IGNORECASE)
        if loss_match and self.metric_col1:
            self.last_loss = loss_match.group(1)
            self.metric_col1.metric("Train Loss", self.last_loss)

        val_match = re.search(r"(?:val_loss|val_metric|accuracy|dice|iou)[:=]\s*([0-9\.]+)", text, re.IGNORECASE)
        if val_match and self.metric_col2:
            self.last_val = val_match.group(1)
            self.metric_col2.metric("Validation Metric", self.last_val)

        # 5. Live-update generated train.py if modified on disk
        if self.code_placeholder:
            train_path = Path("./workspace/train.py")
            if train_path.exists():
                mtime = train_path.stat().st_mtime
                if mtime > self.last_code_mtime:
                    self.last_code_mtime = mtime
                    self.code_placeholder.code(train_path.read_text(encoding="utf-8"), language="python")

    def getvalue(self) -> str:
        return self.buffer.getvalue()


@st.cache_data(ttl=60)
def get_colab_status() -> tuple[bool, str]:
    """Queries active Colab session status (cached to avoid blocking every rerun)."""
    try:
        res = _run_colab(["sessions"], timeout=4)
        if res.returncode == 0:
            if SESSION_NAME in res.stdout:
                return True, f"Active session `{SESSION_NAME}` connected."
            return False, f"Session `{SESSION_NAME}` not detected. It will be auto-provisioned upon training."
        return False, "Colab status unavailable. Run `colab sessions` in a terminal to check authentication."
    except FileNotFoundError:
        return False, "Install google-colab-cli and activate the project environment."
    except (OSError, subprocess.TimeoutExpired):
        return False, "Could not check Colab status. Run `colab sessions` in a terminal."


def parse_final_metric(log_text: str) -> tuple[str, str] | None:
    """Extracts FINAL_VAL_METRIC: <name>=<value> from execution logs."""
    matches = re.findall(
        r"(?m)^\s*FINAL_VAL_METRIC:\s*([\w-]+)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$",
        log_text,
    )
    return matches[-1] if matches else None


# ==============================================================================
# Streamlit App UI Configuration
# ==============================================================================
st.set_page_config(
    page_title="Autonomous ML/DL Colab Trainer",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Autonomous ML/DL Trainer")
st.caption("Stateful Multi-Agent LangGraph Pipeline with Real-Time Google Colab T4 Streaming")

# Initialize Session State
if "graph" not in st.session_state:
    st.session_state.graph = build_training_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"colab-run-{uuid.uuid4().hex[:8]}"
if "phase" not in st.session_state:
    st.session_state.phase = "setup"  # "setup" -> "proposals" -> "training" -> "completed"
if "snapshot_values" not in st.session_state:
    st.session_state.snapshot_values = {}
if "selected_dataset_path" not in st.session_state:
    st.session_state.selected_dataset_path = ""
if "selected_choice" not in st.session_state:
    st.session_state.selected_choice = ""
if "user_feedback" not in st.session_state:
    st.session_state.user_feedback = ""

thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

# ------------------------------------------------------------------------------
# Sidebar: Colab Status & Session Controls
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("🖥️ Google Colab Runtime")
    is_colab_ready, colab_msg = get_colab_status()
    if is_colab_ready:
        st.success(colab_msg)
    else:
        st.info(colab_msg)

    if st.button("🔄 Refresh Colab Status"):
        get_colab_status.clear()
        st.rerun()

    st.divider()
    st.caption(f"Session Thread ID: `{st.session_state.thread_id}`")
    if st.button("🔁 Reset Pipeline / New Run", width="stretch"):
        st.session_state.graph = build_training_graph()
        st.session_state.thread_id = f"colab-run-{uuid.uuid4().hex[:8]}"
        st.session_state.phase = "setup"
        st.session_state.snapshot_values = {}
        st.session_state.selected_dataset_path = ""
        st.session_state.selected_choice = ""
        st.session_state.user_feedback = ""
        st.rerun()

# ------------------------------------------------------------------------------
# Step 1: Dataset Selection & Colab Setup
# ------------------------------------------------------------------------------
st.subheader("1. Dataset Ingestion")
st.caption("Gemini receives a tabular preview and dataset metadata. Colab receives the dataset for training. Use data you are allowed to share.")

input_mode = st.radio("Dataset Input Mode", ["Upload Dataset (.csv / .zip)", "Local Absolute Path"], horizontal=True)
dataset_path_to_use = None

if input_mode == "Upload Dataset (.csv / .zip)":
    uploaded_file = st.file_uploader("Upload dataset file", type=["csv", "zip", "tsv", "data"])
    if uploaded_file is not None:
        upload_dir = Path("workspace/uploads") / st.session_state.thread_id
        filename = Path(uploaded_file.name).name
        if filename != uploaded_file.name or Path(filename).suffix.lower() not in {".csv", ".zip", ".tsv", ".data"}:
            st.error("Choose a CSV, ZIP, TSV or DATA file with a plain filename.")
            st.stop()
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest_path = upload_dir / filename
        with open(dest_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        dataset_path_to_use = str(dest_path.resolve())
        st.session_state.selected_dataset_path = dataset_path_to_use
        st.success(f"File staged: `{dataset_path_to_use}`")
    elif st.session_state.selected_dataset_path:
        dataset_path_to_use = st.session_state.selected_dataset_path
else:
    manual_path = st.text_input(
        "Enter dataset path on Windows:",
        value=st.session_state.selected_dataset_path,
        placeholder="workspace/demo_churn.csv",
    )
    if manual_path and Path(manual_path).expanduser().is_file():
        dataset_path_to_use = str(Path(manual_path).expanduser().resolve())
        st.session_state.selected_dataset_path = dataset_path_to_use
        st.success(f"Dataset verified: `{dataset_path_to_use}`")
    elif manual_path:
        st.error(f"Dataset file not found: `{manual_path}`")

# Colab Drive Mount Advisory
if dataset_path_to_use:
    p = Path(dataset_path_to_use)
    is_zip = p.suffix.lower() == ".zip"
    size_mb = p.stat().st_size / (1024 * 1024) if p.exists() else 0
    if is_zip or size_mb > 15:
        st.warning(
            f"⚠️ **Google Drive Advisory:** This dataset is a `.zip` archive or > 15 MB ({size_mb:.1f} MB). "
            f"Please verify that an identical copy exists in Google Drive at: `MyDrive/ML_DATA/{p.name}` (folder is case-sensitive)."
        )

col_opt1, col_opt2 = st.columns(2)
with col_opt1:
    user_target = st.text_input("Target Column (optional override):", value="")
with col_opt2:
    user_task = st.selectbox(
        "Task Type (optional override):",
        ["Auto-Detect", "classification", "regression", "recommendation", "image_classification", "image_segmentation"],
    )

if st.session_state.phase == "setup":
    if st.button("🔍 Profile Dataset & Generate Proposals", type="primary", disabled=not dataset_path_to_use):
        st.session_state.selected_dataset_path = dataset_path_to_use
        initial_state = {
            "dataset_path": dataset_path_to_use,
            "target_column": user_target.strip(),
            "task_type": "" if user_task == "Auto-Detect" else user_task,
            "dataset_profile": {},
            "proposals": [],
            "user_choice": "",
            "user_feedback": "",
            "training_code": "",
            "inference_code": "",
            "execution_logs": "",
            "is_trained": False,
            "retry_count": 0,
            "local_weights_path": None,
        }

        try:
            with st.spinner("Agent 1 (Profiler) & Agent 2 (Architect) running..."):
                run_async(st.session_state.graph.ainvoke(initial_state, config=thread_config))
                snapshot = st.session_state.graph.get_state(thread_config)
                st.session_state.snapshot_values = snapshot.values
                st.session_state.phase = "proposals"
                st.rerun()
        except Exception as e:
            st.error(f"Error during dataset profiling & architecture proposal: {e}")

# ------------------------------------------------------------------------------
# Step 2: HITL Architecture Review & Selection
# ------------------------------------------------------------------------------
if st.session_state.phase in ["proposals", "training", "completed"]:
    st.divider()
    st.subheader("2. Human-in-the-Loop Model Selection")

    values = st.session_state.snapshot_values
    profile = values.get("dataset_profile") or {}
    proposals = values.get("proposals") or []

    # Display dataset profile summary
    with st.expander("📊 Inferred Dataset Profile", expanded=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Modality", str(profile.get("modality", "N/A")).upper())
        m2.metric("Task Type", str(values.get("task_type", "N/A")))
        m3.metric("Target Column", str(values.get("target_column") or "(Vision/Mask)"))
        samples = profile.get("num_rows") or profile.get("total_images") or profile.get("row_count") or "N/A"
        m4.metric("Samples / Files", str(samples))

        feature_cols = profile.get("columns") or profile.get("feature_names") or []
        if feature_cols:
            st.caption(f"**Features ({len(feature_cols)}):** {', '.join(str(c) for c in feature_cols[:15])}")
        classes = profile.get("classes") or []
        if classes:
            st.caption(f"**Classes ({len(classes)}):** {', '.join(str(c) for c in classes[:10])}")
        if profile.get("segmentation_type"):
            st.caption(f"**Segmentation Type:** {profile.get('segmentation_type')} ({profile.get('num_classes', 'N/A')} classes)")

    # Display 3 Candidate Proposals
    if proposals:
        cols = st.columns(min(len(proposals), 3))
        recommended_option = None
        for idx, prop in enumerate(proposals):
            col = cols[idx % len(cols)]
            is_rec = prop.get("is_recommended", False)
            if is_rec:
                recommended_option = prop["option_id"]

            with col:
                title_prefix = "★ RECOMMENDED: " if is_rec else ""
                st.markdown(f"### {title_prefix}`{prop['option_id']}`")
                st.markdown(f"**{prop.get('name', 'Model')}**")
                st.caption(f"Category: `{prop.get('category')}` | Accelerator: `{prop.get('accelerator')}`")
                st.info(f"**Rationale:** {prop.get('rationale', 'N/A')}")
                if is_rec and prop.get("recommendation_reason"):
                    st.success(f"**Why Recommended:** {prop['recommendation_reason']}")
                st.caption(f"Format: `{prop.get('serialization_format')}` | Est. Time: `{prop.get('estimated_time', 'N/A')}`")

        if st.session_state.phase == "proposals":
            st.markdown("#### Choose Architecture & Hyperparameters")
            option_choices = [p["option_id"] for p in proposals]
            default_index = option_choices.index(recommended_option) if recommended_option in option_choices else 0

            selected_choice = st.radio(
                "Select Architecture to Train on Colab GPU:",
                options=option_choices,
                index=default_index,
                format_func=lambda opt: f"{opt} — {next((p.get('name', '') for p in proposals if p['option_id'] == opt), '')}",
            )

            user_feedback = st.text_input(
                "Optional Hyperparameter Overrides / Instructions:",
                placeholder="e.g., Use batch_size=16, lr=3e-4, 10 epochs",
            )

            if st.button("🚀 Start Training on Colab GPU", type="primary"):
                st.session_state.phase = "training"
                st.session_state.selected_choice = selected_choice
                st.session_state.user_feedback = user_feedback
                st.rerun()
    else:
        st.warning("No candidate architecture proposals found in current state.")

# ------------------------------------------------------------------------------
# Step 3: Real-Time Colab Training Logs & Metrics Stream
# ------------------------------------------------------------------------------
if st.session_state.phase in ["training", "completed"]:
    st.divider()
    st.subheader("3. Real-Time Remote Training & Live Logs")

    # Real-Time Status & Metric Row
    status_box = st.empty()
    progress_bar = st.progress(0, text="Initializing Remote GPU Training...")
    metric_c1, metric_c2 = st.columns(2)
    metric_p1 = metric_c1.empty()
    metric_p2 = metric_c2.empty()

    code_expander = st.expander("📝 Generated Scripts (`train.py` & `predict.py`)", expanded=False)
    code_placeholder = code_expander.empty()

    log_expander = st.expander("⚡ Real-Time Colab T4 Execution Stream", expanded=True)
    log_placeholder = log_expander.empty()

    if st.session_state.phase == "training":
        status_box.markdown("🚀 **Status:** Agent 3 (Engineer) synthesizing training script and dispatching to Colab...")

        # Capture session_state values on the main thread before spawning worker thread
        active_graph = st.session_state.graph
        chosen_option = st.session_state.selected_choice
        feedback_text = st.session_state.user_feedback or "Use optimal defaults"

        async def resume_workflow():
            await active_graph.aupdate_state(
                thread_config,
                {
                    "user_choice": chosen_option,
                    "user_feedback": feedback_text,
                },
            )
            return await active_graph.ainvoke(None, config=thread_config)

        stream_mgr = RealTimeStreamManager(
            log_placeholder=log_placeholder,
            progress_bar=progress_bar,
            status_placeholder=status_box,
            metric_col1=metric_p1,
            metric_col2=metric_p2,
            code_placeholder=code_placeholder,
        )
        log_queue: queue.Queue = queue.Queue()
        old_stdout = sys.stdout
        sys.stdout = QueueStdoutWriter(log_queue, old_stdout)

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(asyncio.run, resume_workflow())
                while not future.done():
                    drained = []
                    while not log_queue.empty():
                        try:
                            drained.append(log_queue.get_nowait())
                        except queue.Empty:
                            break
                    if drained:
                        stream_mgr.process_chunk("".join(drained))
                    time.sleep(0.1)

                # Drain remaining buffered logs after completion
                remaining = []
                while not log_queue.empty():
                    try:
                        remaining.append(log_queue.get_nowait())
                    except queue.Empty:
                        break
                if remaining:
                    stream_mgr.process_chunk("".join(remaining))

                final_state = future.result()

            st.session_state.snapshot_values = final_state
            st.session_state.phase = "completed"
            progress_bar.progress(1.0, text="Execution Finished!")
            st.rerun()
        except Exception as e:
            st.error(f"Error during Colab training execution: {e}")
        finally:
            sys.stdout = old_stdout

    # In completed phase, ensure code and final logs are displayed
    train_code = st.session_state.snapshot_values.get("training_code", "")
    predict_code = st.session_state.snapshot_values.get("inference_code", "")
    if train_code:
        code_placeholder.code(train_code, language="python")
    if predict_code:
        code_expander.markdown("**Standalone Local Inference Script (`predict.py`):**")
        code_expander.code(predict_code, language="python")

    exec_logs = st.session_state.snapshot_values.get("execution_logs", "")
    if exec_logs:
        log_placeholder.code(exec_logs[-4000:], language="plaintext")

# ------------------------------------------------------------------------------
# Step 4: Results & Downloadable Artifacts
# ------------------------------------------------------------------------------
if st.session_state.phase == "completed":
    st.divider()
    st.subheader("4. Results & Downloadable Artifacts")

    is_trained = st.session_state.snapshot_values.get("is_trained", False)
    exec_logs = st.session_state.snapshot_values.get("execution_logs", "")
    retries = st.session_state.snapshot_values.get("retry_count", 0)

    if is_trained:
        st.success("🎉 **Pipeline Complete!** Model trained successfully on Google Colab T4 GPU and weights are saved locally.")

        metric_info = parse_final_metric(exec_logs)
        if metric_info:
            metric_name, metric_val = metric_info
            st.metric(label=f"Final Validation Metric ({metric_name})", value=metric_val)

        # Download buttons for all generated artifacts
        save_dir = Path(st.session_state.snapshot_values["local_weights_path"])
        artifact_names = st.session_state.snapshot_values.get("downloaded_artifacts", [])
        if save_dir.is_dir():
            st.markdown("### Download Artifacts (`./saved_models/`)")
            d_cols = st.columns(4)

            # 1. Weights
            weight_files = [save_dir / name for name in artifact_names if name.startswith("model_weights.")]
            if weight_files and weight_files[0].is_file():
                wf = weight_files[0]
                with open(wf, "rb") as f:
                    d_cols[0].download_button(
                        f"⬇️ {wf.name}",
                        data=f.read(),
                        file_name=wf.name,
                        width="stretch",
                    )

            # 2. Config JSON
            cfg_file = save_dir / "config.json"
            if "config.json" in artifact_names and cfg_file.is_file():
                with open(cfg_file, "rb") as f:
                    d_cols[1].download_button(
                        "⬇️ config.json",
                        data=f.read(),
                        file_name="config.json",
                        mime="application/json",
                        width="stretch",
                    )

            # 3. Verified Train Script
            vt_file = save_dir / "verified_train.py"
            if "verified_train.py" in artifact_names and vt_file.is_file():
                with open(vt_file, "rb") as f:
                    d_cols[2].download_button(
                        "⬇️ verified_train.py",
                        data=f.read(),
                        file_name="verified_train.py",
                        mime="text/x-python",
                        width="stretch",
                    )

            # 4. Predict Script
            pred_file = save_dir / "predict.py"
            if "predict.py" in artifact_names and pred_file.is_file():
                with open(pred_file, "rb") as f:
                    d_cols[3].download_button(
                        "⬇️ predict.py",
                        data=f.read(),
                        file_name="predict.py",
                        mime="text/x-python",
                        width="stretch",
                    )
    else:
        st.error(f"❌ Training finished with errors after {retries}/3 self-healing retry attempts.")
        st.info("Check the Colab Execution Stream above to inspect the exception and self-healing log.")
