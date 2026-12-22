from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import AgentState
from agents.profiler import data_profiler_node
from agents.architect import architect_node
from agents.engineer import code_generator_node
from agents.debugger import debugger_node
from sandbox.colab_mcp_client import make_colab_executor_node

MAX_RETRIES = 3


def should_continue_after_execution(state: AgentState) -> str:
    """Routes to END on success or max retries, otherwise routes traceback to Debugger."""
    if state.get("is_trained") or not state.get("retryable", True):
        return "done"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        print(f"\n[Graph] Reached maximum debug retries ({MAX_RETRIES}). Stopping.", flush=True)
        return "done"
    return "debug"


def build_training_graph():
    """Builds the 5-agent LangGraph workflow backed by google-colab-cli."""
    workflow = StateGraph(AgentState)

    # Register all 5 agent nodes
    workflow.add_node("profiler", data_profiler_node)
    workflow.add_node("architect", architect_node)
    workflow.add_node("engineer", code_generator_node)
    workflow.add_node("executor", make_colab_executor_node())
    workflow.add_node("debugger", debugger_node)

    # Linear flow: Profiler -> Architect -> (HITL Pause) -> Engineer -> Executor
    workflow.set_entry_point("profiler")
    workflow.add_edge("profiler", "architect")
    workflow.add_edge("architect", "engineer")
    workflow.add_edge("engineer", "executor")

    # Self-healing feedback loop: Executor <-> Debugger
    workflow.add_conditional_edges(
        "executor",
        should_continue_after_execution,
        {
            "done": END,
            "debug": "debugger",
        },
    )
    workflow.add_edge("debugger", "executor")

    memory = MemorySaver()
    return workflow.compile(
        checkpointer=memory,
        interrupt_before=["engineer"],  # Human-in-the-loop proposal approval breakpoint
    )