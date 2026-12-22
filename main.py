import argparse
import asyncio
from pathlib import Path

from graph import build_training_graph


def ensure_demo_dataset(csv_path: Path) -> Path:
    """Creates a small synthetic churn dataset if the specified CSV does not exist."""
    if csv_path.exists():
        return csv_path

    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 72, size=n),
            "monthly_bill": rng.uniform(20.0, 120.0, size=n),
            "total_support_calls": rng.integers(0, 6, size=n),
            "contract_type": rng.choice(["month-to-month", "one-year", "two-year"], size=n),
            "churn": rng.integers(0, 2, size=n),
        }
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[Setup] Generated demo dataset -> {csv_path.resolve()}", flush=True)
    return csv_path


async def run_autonomous_trainer(
    dataset_path: str,
    target_column: str | None = None,
    task_type: str | None = None,
):
    print("=" * 70, flush=True)
    print("Starting Multi-Agent ML/DL Trainer with Google Colab CLI (Windows)", flush=True)
    print("=" * 70, flush=True)

    input_file = Path(dataset_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_file}")

    graph = build_training_graph()
    thread_config = {"configurable": {"thread_id": "colab-cli-run-1"}}

    initial_state = {
        "dataset_path": str(input_file.resolve()),
        "target_column": target_column or "",
        "task_type": task_type or "",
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

    # Phase 1: Auto-profile dataset & propose architectures
    await graph.ainvoke(initial_state, config=thread_config)

    snapshot = graph.get_state(thread_config)
    proposals = snapshot.values.get("proposals", [])

    print("\n" + "=" * 70, flush=True)
    print(
        f"AUTO-DETECTED -> Target: `{snapshot.values.get('target_column')}` | "
        f"Task: `{snapshot.values.get('task_type')}`",
        flush=True,
    )
    print("HUMAN-IN-THE-LOOP: Select a Model Architecture to Train on Colab", flush=True)
    print("=" * 70, flush=True)
    if not proposals:
        raise RuntimeError("Gemini returned no architecture proposals.")
    recommended_id = next(
        (p["option_id"] for p in proposals if p.get("is_recommended")),
        proposals[0]["option_id"],
    )

    for p in proposals:
        badge = "  ★ RECOMMENDED" if p.get("is_recommended") else ""
        print(
            f"  [{p['option_id']}] {p['name']} ({p['category']} | {p['accelerator']}){badge}\n"
            f"      Rationale: {p.get('rationale', 'N/A')}",
            flush=True,
        )
        if p.get("is_recommended") and p.get("recommendation_reason"):
            print(f"      Why Best : {p['recommendation_reason']}", flush=True)
        print("", flush=True)

    valid_ids = [str(p["option_id"]) for p in proposals]
    choice = input(f"Enter Option ID ({'/'.join(valid_ids)}) [default: {recommended_id}]: ").strip()
    if choice not in valid_ids:
        choice = recommended_id

    feedback = input("Optional hyperparameter overrides or instructions (press Enter to skip): ").strip()

    # Inject human decision into graph state and resume through Engineer -> Executor <-> Debugger
    await graph.aupdate_state(
        thread_config,
        {
            "user_choice": choice,
            "user_feedback": feedback or "Use optimal defaults",
        },
    )

    final_state = await graph.ainvoke(None, config=thread_config)

    print("\n" + "=" * 70, flush=True)
    if final_state.get("is_trained"):
        print("PIPELINE COMPLETE: Model trained & weights retrieved from Colab!", flush=True)
        print(f"Saved Artifacts Directory: {final_state.get('local_weights_path')}", flush=True)
    else:
        print("PIPELINE FINISHED WITH ERRORS. Review Colab execution logs above.", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile a dataset and train a selected model on Google Colab.")
    parser.add_argument("dataset", nargs="?", type=Path, help="Local dataset path. Defaults to a synthetic churn CSV.")
    parser.add_argument("--target", help="Optional target column override.")
    parser.add_argument(
        "--task",
        choices=("classification", "regression", "recommendation", "image_classification", "image_segmentation"),
        help="Optional task override.",
    )
    args = parser.parse_args()

    dataset = args.dataset or ensure_demo_dataset(Path("workspace/demo_churn.csv"))
    asyncio.run(
        run_autonomous_trainer(
            dataset_path=str(dataset.expanduser()),
            target_column=args.target or ("churn" if args.dataset is None else None),
            task_type=args.task or ("classification" if args.dataset is None else None),
        )
    )
