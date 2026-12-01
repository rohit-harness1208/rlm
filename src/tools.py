"""
RLM Tools
=========
Core tools available to the LLM agent:
  1. python_repl    — run Python code to inspect/slice context strings.
  2. delegate_subtask — spawn a child agent at depth+1.
"""

import io
import time
import contextlib

from langchain_core.tools import tool
from src.logger import log

# ---------------------------------------------------------------------------
# Graph accessor (breaks circular import between tools ↔ graph)
# ---------------------------------------------------------------------------

_graph_factory = None
_llm = None              # set by graph.py after LLM is initialised
_current_depth = 0
_current_max_depth = 3


def set_graph_factory(factory_fn):
    global _graph_factory
    _graph_factory = factory_fn


def set_llm(llm_instance):
    """Register the shared LLM instance (called from graph.py)."""
    global _llm
    _llm = llm_instance


def get_app():
    if _graph_factory is None:
        return None
    return _graph_factory()


def set_depth_context(depth: int, max_depth: int):
    global _current_depth, _current_max_depth
    _current_depth = depth
    _current_max_depth = max_depth


# ---------------------------------------------------------------------------
# Tool: Python REPL
# ---------------------------------------------------------------------------

@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return the printed output.
    Use this to inspect, slice, or compute things about the context.

    Args:
        code: Python source code to execute.

    Returns:
        The stdout output from the code execution, or an error message.
    """
    depth = _current_depth
    code_preview = code[:120].replace("\n", " ")
    log.info(f"[depth={depth}] python_repl  code_preview=\"{code_preview}\"")

    stdout = io.StringIO()
    t0 = time.perf_counter()
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code, {"__builtins__": __builtins__})
        output = stdout.getvalue()
        elapsed = time.perf_counter() - t0
        result = output if output else "(No output)"
        log.info(
            f"[depth={depth}] python_repl done  elapsed={elapsed:.3f}s  "
            f"output_chars={len(result)}  preview=\"{result[:120].replace(chr(10), ' ')}\""
        )
        return result
    except Exception as e:
        elapsed = time.perf_counter() - t0
        msg = f"Error: {type(e).__name__}: {e}"
        log.warning(f"[depth={depth}] python_repl FAILED  elapsed={elapsed:.3f}s  error={msg}")
        return msg


# ---------------------------------------------------------------------------
# Tool: delegate_subtask
# ---------------------------------------------------------------------------

@tool
def delegate_subtask(sub_query: str, sub_context: str) -> str:
    """
    Delegate a sub-query to a child agent at the next recursion depth.
    Use this ONLY when the context is too large to process directly.

    Args:
        sub_query:   The refined question for the child agent.
        sub_context: The text chunk the child agent should analyze.

    Returns:
        The child agent's answer as a string.
    """
    depth = _current_depth
    max_depth = _current_max_depth
    child_depth = depth + 1

    sub_query_preview = sub_query[:120].replace("\n", " ")
    log.info(
        f"[depth={depth}] delegate_subtask → spawning child agent  "
        f"child_depth={child_depth}/{max_depth}  "
        f"sub_context_chars={len(sub_context):,}  "
        f'sub_query="{sub_query_preview}{"…" if len(sub_query) > 120 else ""}"'
    )

    if depth >= max_depth:
        log.warning(
            f"[depth={depth}] delegate_subtask depth cap hit — "
            f"falling back to direct LLM call on full context  "
            f"sub_context_chars={len(sub_context):,}"
        )
        # Answer directly with the full context — no truncation, no recursion
        from langchain_core.messages import HumanMessage
        if _llm is None:
            log.error(f"[depth={depth}] Depth-cap fallback: LLM not registered — returning raw context")
            return sub_context
        prompt = (
            f"Answer the following query using only the provided context.\n\n"
            f"QUERY: {sub_query}\n\nCONTEXT:\n{sub_context}"
        )
        response = _llm.invoke([HumanMessage(content=prompt)])
        log.info(
            f"[depth={depth}] Depth-cap direct answer  "
            f"answer_chars={len(response.content)}"
        )
        return response.content

    app = get_app()
    if app is None:
        log.error(f"[depth={depth}] delegate_subtask FAILED — graph factory not registered")
        return "Graph factory not registered — cannot recurse."

    child_state = {
        "query": sub_query,
        "context": sub_context,
        "depth": child_depth,
        "max_depth": max_depth,
        "answer": {"content": "", "ready": False},
        "messages": [],
    }

    t0 = time.perf_counter()
    log.info(f"[depth={depth}] Child agent [depth={child_depth}] starting…")
    result = app.invoke(child_state)
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", {}).get("content", "[No answer from child agent]")
    answer_preview = answer[:200].replace("\n", " ")
    log.info(
        f"[depth={depth}] Child agent [depth={child_depth}] finished  "
        f"elapsed={elapsed:.2f}s  answer_chars={len(answer)}  "
        f'answer_preview="{answer_preview}{"…" if len(answer) > 200 else ""}"'
    )
    return answer


# ---------------------------------------------------------------------------
# Exported tool list
# ---------------------------------------------------------------------------

tools = [python_repl, delegate_subtask]
