import os
import sys
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from state import AgentState

SESSION_NAME = "ml-agent-session"


def _colab_environment() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("GOOGLE_API_KEY", None)
    env.pop("GEMINI_API_KEY", None)
    env["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _infrastructure_failure(message: str) -> dict:
    return {
        "execution_logs": message,
        "is_trained": False,
        "retryable": False,
        "local_weights_path": None,
        "downloaded_artifacts": [],
    }


def _run_colab(
    args: list[str],
    timeout: int = 600,
    stdin_text: str | None = None,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Run a Colab CLI command with OAuth scope relaxation enabled."""
    return subprocess.run(
        ["colab"] + args,
        input=stdin_text,
        capture_output=capture_output,
        encoding="utf-8",
        errors="replace",
        env=_colab_environment(),
        timeout=timeout,
    )


def _run_colab_streaming(
    args: list[str],
    timeout: int = 1800,
) -> tuple[int, str]:
    """Runs a google-colab-cli command and streams stdout line-by-line in real time."""
    env = _colab_environment()
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        ["colab"] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    collected_lines = []
    try:
        for line in iter(proc.stdout.readline, ""):
            collected_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.stdout.close()
        returncode = proc.wait(timeout=timeout)
    except Exception as e:
        proc.kill()
        error_msg = f"\n[Colab Stream Exception]: {e}\n"
        collected_lines.append(error_msg)
        sys.stdout.write(error_msg)
        sys.stdout.flush()
        returncode = 1

    return returncode, "".join(collected_lines)


def make_colab_executor_node():
    """Agent 5: Uploads dataset, runs train.py on Colab, and downloads weights."""

    async def colab_cli_executor_node(state: AgentState) -> dict:
        t0 = time.time()
        print("\n" + "─" * 70, flush=True)
        print("[Agent 5: Colab CLI Executor] Preparing remote Colab runtime...", flush=True)

        # 1. Check if session exists; if not, create one (use --gpu T4 for DL, CPU for ML)
        chosen = next(
            (p for p in state["proposals"] if p["option_id"] == state["user_choice"]),
            state["proposals"][0],
        )
        try:
            sessions_res = _run_colab(["sessions"], timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return _infrastructure_failure("Colab CLI unavailable. Run 'colab sessions' in a terminal.")
        if sessions_res.returncode != 0:
            return _infrastructure_failure("Could not list Colab sessions. Check 'colab sessions' in a terminal.")
        if SESSION_NAME not in sessions_res.stdout:
            new_cmd = ["new", "-s", SESSION_NAME]
            if chosen.get("category") == "DL" or "GPU" in str(chosen.get("accelerator", "")).upper():
                new_cmd += ["--gpu", "T4"]
            print(f"  -> Provisioning Colab session: `colab {' '.join(new_cmd)}`", flush=True)
            prov = _run_colab(new_cmd, timeout=180)
            if prov.returncode != 0:
                return _infrastructure_failure("Colab session creation failed. Check your quota and authentication.")

        # 2. Provide dataset: use Google Drive mount for .zip / large files (>15 MB), direct upload for small CSVs
        local_data = Path(state["dataset_path"]).resolve()
        is_zip = local_data.suffix.lower() == ".zip"
        remote_target = "/content/dataset.zip" if is_zip else "/content/dataset.csv"
        size_mb = local_data.stat().st_size / (1024 * 1024)

        if is_zip or size_mb > 15:
            drive_check = _run_colab(
                ["exec", "-s", SESSION_NAME],
                timeout=60,
                stdin_text=(
                    "from pathlib import Path\n"
                    "print('DRIVE_READY' if Path('/content/drive/MyDrive').is_dir() else 'DRIVE_UNMOUNTED')\n"
                ),
            )
            if drive_check.returncode != 0:
                return _infrastructure_failure("Could not check the Colab Drive mount.")
            if "DRIVE_READY" not in drive_check.stdout.splitlines():
                mount_command = ["drivemount", "-s", SESSION_NAME]
                if not sys.stdin.isatty():
                    return _infrastructure_failure(f"Mount Drive in a terminal with: colab {' '.join(mount_command)}")
                print("  -> Mounting Google Drive. Complete authentication in the terminal.", flush=True)
                dm = _run_colab(mount_command, timeout=600, capture_output=False)
                if dm.returncode != 0:
                    return _infrastructure_failure("Google Drive mount failed. Check the terminal output.")

            drive_path = f"/content/drive/MyDrive/ML_DATA/{local_data.name}"
            print(f"  -> Linking Drive file: {drive_path} -> {remote_target}", flush=True)
            link_script = (
                "import os, pathlib\n"
                f"src = pathlib.Path({drive_path!r})\n"
                "assert src.exists(), f'Not found on Google Drive: {src}'\n"
                f"dst = pathlib.Path({remote_target!r})\n"
                "if dst.exists() or dst.is_symlink(): dst.unlink()\n"
                "os.symlink(src, dst)\n"
                "print('LINK_OK:', dst)\n"
            )
            link_res = _run_colab(["exec", "-s", SESSION_NAME], timeout=60, stdin_text=link_script)
            if link_res.returncode != 0 or "LINK_OK:" not in link_res.stdout:
                return _infrastructure_failure(f"Colab could not link {local_data.name}. Verify the copy in MyDrive/ML_DATA.")
        else:
            print(f"  -> Uploading dataset ({size_mb:.1f} MB): {local_data} -> {remote_target}", flush=True)
            clear_link = _run_colab(
                ["exec", "-s", SESSION_NAME],
                timeout=60,
                stdin_text=(
                    "from pathlib import Path\n"
                    f"target = Path({remote_target!r})\n"
                    "if target.is_symlink():\n"
                    "    target.unlink()\n"
                ),
            )
            if clear_link.returncode != 0:
                return _infrastructure_failure("Could not prepare the Colab dataset path.")
            up = _run_colab(["upload", "-s", SESSION_NAME, str(local_data), remote_target], timeout=300)
            if up.returncode != 0:
                return _infrastructure_failure("Dataset upload failed. Check Colab connectivity and retry.")

        # 3. Always sync state['training_code'] to disk so Debugger patches are executed
        train_script_path = Path("./workspace/train.py").resolve()
        train_script_path.write_text(state["training_code"], encoding="utf-8")

        print(f"  -> Executing {train_script_path} on Google Colab (streaming live)...", flush=True)
        print("  ┌─── COLAB LIVE EXECUTION STREAM " + "─" * 38, flush=True)
        returncode, combined_logs = _run_colab_streaming(
            ["exec", "-s", SESSION_NAME, "--timeout", "0", "-f", str(train_script_path)],
            timeout=1800,
        )
        print("  └" + "─" * 67 + "\n", flush=True)

        is_success = (
            returncode == 0
            and "TRAINING_STATUS: SUCCESS" in combined_logs
            and "Traceback (most recent call last)" not in combined_logs
            and "TimeoutError:" not in combined_logs
        )

        saved_artifact_path = None
        downloaded_artifacts = []
        if is_success:
            save_dir = Path("saved_models").resolve()
            save_dir.mkdir(exist_ok=True)
            is_dl = (
                str(chosen.get("category", "")).upper() == "DL"
                or state.get("dataset_profile", {}).get("modality") == "image"
            )
            weights = "model_weights.safetensors" if is_dl else "model_weights.joblib"
            remote_files = [weights, "config.json"] if is_dl else [weights]

            with TemporaryDirectory(dir=save_dir) as staging_dir:
                staging = Path(staging_dir)
                for name in remote_files:
                    local_file = staging / name
                    print(f"  -> Downloading Colab artifact: {name}", flush=True)
                    result = _run_colab(
                        ["download", "-s", SESSION_NAME, f"/content/artifacts/{name}", str(local_file)]
                    )
                    if result.returncode != 0 or not local_file.is_file() or not local_file.stat().st_size:
                        return _infrastructure_failure(f"Training finished, but Colab could not deliver {name}.")

                (staging / "verified_train.py").write_text(state["training_code"], encoding="utf-8")
                if state.get("inference_code"):
                    (staging / "predict.py").write_text(state["inference_code"], encoding="utf-8")
                for artifact in staging.iterdir():
                    artifact.replace(save_dir / artifact.name)
                    downloaded_artifacts.append(artifact.name)

            saved_artifact_path = str(save_dir)
            print(f"[Agent 5] Completed in {time.time() - t0:.1f}s.", flush=True)
        else:
            print("[Agent 5] Error detected in Colab execution. Routing traceback to Debugger...", flush=True)

        return {
            "execution_logs": combined_logs,
            "is_trained": is_success,
            "local_weights_path": saved_artifact_path,
            "downloaded_artifacts": downloaded_artifacts,
        }

    return colab_cli_executor_node