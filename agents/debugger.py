import sys
from pathlib import Path
from config import get_llm
from state import AgentState


def debugger_node(state: AgentState) -> dict:
    attempt = state["retry_count"] + 1
    print("\n" + "─" * 70, flush=True)
    print(f"[Agent 4: Self-Healing Debugger] Analyzing Colab failure (Attempt {attempt}/3)...", flush=True)
    print(f"[Agent 4: Self-Healing Debugger] Error Snippet:\n{state['execution_logs'][-600:]}\n", flush=True)

    llm = get_llm(temperature=0.1)

    prompt = f"""
    You are an Autonomous ML Debugging Agent.
    The following Python training script failed during execution inside a Google Colab runtime.

    1. Diagnose the exact exception in the COLAB EXECUTION LOG.
    2. Fix the bug directly in the Python script. If CUDA OOM occurred, halve the batch_size and enable mixed precision.
    3. Ensure the script still saves the final weights file and prints `TRAINING_STATUS: SUCCESS` at the end.
    4. Return ONLY the complete, corrected raw Python script without markdown backticks.

    --- BROKEN PYTHON SCRIPT ---
    {state['training_code']}

    --- COLAB EXECUTION LOG & TRACEBACK ---
    {state['execution_logs']}
    """

    print("[Agent 4: Self-Healing Debugger] Streaming patched script:", flush=True)
    chunks = []
    for chunk in llm.stream(prompt):
        txt = chunk.content if isinstance(chunk.content, str) else "".join(
            p.get("text", "") for p in chunk.content if isinstance(p, dict)
        )
        if txt:
            sys.stdout.write(txt)
            sys.stdout.flush()
            chunks.append(txt)
    print("\n[Agent 4: Self-Healing Debugger] Patch complete! Re-submitting to Colab...", flush=True)

    fixed_code = "".join(chunks).replace("```python", "").replace("```", "").strip()
    Path("./workspace/train.py").write_text(fixed_code, encoding="utf-8")

    return {
        "training_code": fixed_code,
        "retry_count": attempt,
    }