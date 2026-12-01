"""
RLM Chainlit UI — Parallel Fan-Out "Glass Box"
===============================================
Entry point for the recursive agent visualization.
Run with:  chainlit run ui/app.py -w

VVPM Parallel Mode
------------------
When the VVPM corpus is loaded, each PDF is processed by its own
independent child agent running concurrently via asyncio.gather.
Results are merged by a final synthesis LLM call.

Context resolution priority per message:
  1. File attachment
  2. "Context:" separator in text
  3. Pre-loaded VVPM corpus → parallel fan-out
  4. Raw message (fallback → single-agent)
"""

import sys
import os
import time
import asyncio
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import chainlit as cl
from src.graph import compile_graph, synthesize_answers_stream
from src.state import RLMState
from src.utils import split_by_source
from src.logger import log

# ---------------------------------------------------------------------------
# Pre-ingested VVPM corpus
# ---------------------------------------------------------------------------

VVPM_CONTEXT_PATH = Path(PROJECT_ROOT) / "data" / "vvpm_context.txt"


def load_vvpm_context() -> str | None:
    if VVPM_CONTEXT_PATH.exists():
        text = VVPM_CONTEXT_PATH.read_text(encoding="utf-8")
        return text if text.strip() else None
    return None


VVPM_CONTEXT = load_vvpm_context()
VVPM_CHUNKS: list[dict] = split_by_source(VVPM_CONTEXT) if VVPM_CONTEXT else []

# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------

@cl.on_chat_start
async def on_chat_start():
    session_id = cl.context.session.id if hasattr(cl.context, "session") else "unknown"
    log.info(f"New session started  session_id={session_id}")

    app = compile_graph()
    cl.user_session.set("app", app)

    if VVPM_CHUNKS:
        log.info(
            f"VVPM corpus ready  docs={len(VVPM_CHUNKS)}  chars={len(VVPM_CONTEXT):,}  "
            + "  ".join(f"{c['name'][:35]}={len(c['text']):,}chars" for c in VVPM_CHUNKS)
        )
        await cl.Message(
            content=(
                f"**VVPM Document Corpus loaded** — {len(VVPM_CHUNKS)} PDFs, "
                f"{len(VVPM_CONTEXT):,} characters.\n\n"
                f"Each query fans out to **{len(VVPM_CHUNKS)} parallel agents** "
                f"(one per document), then synthesizes into one answer.\n\n"
                "Ask me anything about TNKase, Lytics, dosing, billing, pricing, or AIS."
            ),
        ).send()
    else:
        await cl.Message(
            content=(
                "**Recursive Language Model** ready.\n\n"
                "Send a question with context, and I'll recursively break it down.\n\n"
                "_Tip: run `python scripts/ingest_pdfs.py` to pre-load the VVPM corpus._"
            ),
        ).send()


# ---------------------------------------------------------------------------
# Single-agent run (used for non-VVPM queries or individual chunks)
# ---------------------------------------------------------------------------

async def run_single_agent(
    app,
    query: str,
    context: str,
    depth: int = 0,
    max_depth: int = 3,
    step_name: str = "Thinking…",
    parent_step: cl.Step | None = None,
) -> str:
    """
    Run one graph invocation and stream its LLM tokens into a Chainlit Step.
    Returns the final answer string.
    """
    initial_state: RLMState = {
        "query": query,
        "context": context,
        "depth": depth,
        "max_depth": max_depth,
        "answer": {"content": "", "ready": False},
        "messages": [],
    }

    final_answer = ""
    active_steps: dict[str, cl.Step] = {}

    async for event in app.astream_events(initial_state, version="v2"):
        kind = event.get("event", "")
        name = event.get("name", "")
        data = event.get("data", {})
        run_id = event.get("run_id", "")

        log.debug(f"[{step_name}] Event  kind={kind}  name={name}  run_id={run_id[:8]}")

        if kind == "on_chat_model_stream":
            chunk = data.get("chunk")
            if chunk and hasattr(chunk, "content") and chunk.content:
                step_key = f"thinking_{run_id}"
                if step_key not in active_steps:
                    log.info(f"[{step_name}] LLM stream started  run_id={run_id[:8]}")
                    step = cl.Step(name=step_name, type="llm", parent_id=parent_step.id if parent_step else None)
                    active_steps[step_key] = step
                    await step.send()
                active_steps[step_key].output = (
                    (active_steps[step_key].output or "") + chunk.content
                )
                await active_steps[step_key].update()

        elif kind == "on_chat_model_end":
            step_key = f"thinking_{run_id}"
            if step_key in active_steps:
                log.info(
                    f"[{step_name}] LLM stream ended  run_id={run_id[:8]}  "
                    f"streamed_chars={len(active_steps[step_key].output or '')}"
                )
                await active_steps[step_key].update()

        elif kind == "on_tool_start":
            tool_input = data.get("input", {})
            log.info(f"[{step_name}] Tool starting  name={name}  run_id={run_id[:8]}")

            if name == "delegate_subtask":
                sub_q = tool_input.get("sub_query", "")
                sub_c = tool_input.get("sub_context", "")
                log.info(f"[{step_name}] delegate_subtask  sub_context_chars={len(sub_c):,}")
                step = cl.Step(
                    name="Sub-Agent",
                    type="tool",
                    parent_id=parent_step.id if parent_step else None,
                )
                step.input = f"**Query:** {sub_q}\n\n**Context:** {str(sub_c)[:300]}…"
                active_steps[f"tool_{run_id}"] = step
                await step.send()
            elif "python" in name.lower() or "repl" in name.lower():
                step = cl.Step(name="Python REPL", type="tool", parent_id=parent_step.id if parent_step else None)
                step.input = str(tool_input)
                active_steps[f"tool_{run_id}"] = step
                await step.send()
            else:
                step = cl.Step(name=name, type="tool", parent_id=parent_step.id if parent_step else None)
                step.input = str(tool_input)
                active_steps[f"tool_{run_id}"] = step
                await step.send()

        elif kind == "on_tool_end":
            step_key = f"tool_{run_id}"
            if step_key in active_steps:
                output = data.get("output", "")
                if hasattr(output, "content"):
                    output = output.content
                out_str = str(output)
                log.info(
                    f"[{step_name}] Tool finished  name={name}  "
                    f"output_chars={len(out_str)}"
                )
                active_steps[step_key].output = out_str[:1000]
                await active_steps[step_key].update()

        elif kind == "on_chain_end" and name == "reason":
            output = data.get("output", {})
            if isinstance(output, dict):
                answer = output.get("answer", {})
                if isinstance(answer, dict) and answer.get("ready"):
                    final_answer = answer.get("content", "")
                    log.info(
                        f"[{step_name}] Answer ready  chars={len(final_answer)}"
                    )

    return final_answer


# ---------------------------------------------------------------------------
# Parallel fan-out runner
# ---------------------------------------------------------------------------

async def run_parallel_fanout(app, query: str, chunks: list[dict]) -> str:
    """
    Spin up one agent per document chunk concurrently.

    Steps are created lazily inside each coroutine (not all upfront) to avoid
    flooding the socket with too many packets at once. The LLM calls themselves
    still run in parallel via asyncio.gather — only the Step.send() calls are
    serialised per-agent internally.
    """
    log.info(
        f"Parallel fan-out starting  query=\"{query[:80]}\"  "
        f"num_chunks={len(chunks)}"
    )

    t0 = time.perf_counter()

    async def run_one(chunk: dict, idx: int) -> dict:
        short = chunk["name"].replace(".pdf", "")[:40]
        label = short.replace("_", " ")[:50]

        log.info(f"Agent [{idx+1}/{len(chunks)}] starting  doc={short}  chars={len(chunk['text']):,}")

        # Create the parent step for this agent lazily, just before it starts
        parent_step = cl.Step(name=f"Agent [{idx+1}]: {label}", type="tool")
        parent_step.input = (
            f"**Query:** {query}\n\n"
            f"**Document:** {chunk['name']}\n"
            f"**Size:** {len(chunk['text']):,} chars"
        )
        await parent_step.send()

        t_start = time.perf_counter()
        answer = await run_single_agent(
            app=app,
            query=query,
            context=chunk["text"],
            depth=1,
            max_depth=3,
            step_name=f"Reading: {short[:35]}",
            parent_step=parent_step,
        )
        elapsed = time.perf_counter() - t_start

        log.info(
            f"Agent [{idx+1}/{len(chunks)}] done  doc={short}  "
            f"elapsed={elapsed:.2f}s  answer_chars={len(answer)}"
        )

        parent_step.output = answer[:800] if answer else "_(No relevant information found)_"
        await parent_step.update()

        return {"doc": chunk["name"], "answer": answer}

    # All LLM calls fire in parallel; Step creation is per-coroutine so no flood
    results = await asyncio.gather(
        *[run_one(chunk, i) for i, chunk in enumerate(chunks)]
    )

    wall_time = time.perf_counter() - t0
    log.info(
        f"All agents completed  wall_time={wall_time:.2f}s  "
        f"answered={sum(1 for r in results if r['answer'].strip())}/{len(results)}"
    )

    # Synthesize — stream tokens directly so user sees output immediately
    answered_count = sum(1 for r in results if r.get("answer", "").strip())
    synth_step = cl.Step(name=f"Synthesizing ({answered_count}/{len(results)} agents answered)…", type="llm")
    synth_step.input = f"Merging answers for: {query}"
    await synth_step.send()

    t_synth = time.perf_counter()
    final_parts: list[str] = []

    # Stream into a Chainlit Message so the user sees tokens as they arrive
    msg = cl.Message(content="")
    await msg.send()

    async for token in synthesize_answers_stream(query, list(results)):
        final_parts.append(token)
        await msg.stream_token(token)

    await msg.update()

    final = "".join(final_parts)
    synth_elapsed = time.perf_counter() - t_synth
    log.info(f"Synthesis done  elapsed={synth_elapsed:.2f}s  answer_chars={len(final)}")

    synth_step.output = final[:500] + ("…" if len(final) > 500 else "")
    await synth_step.update()

    return final


# ---------------------------------------------------------------------------
# Message handler
# ---------------------------------------------------------------------------

@cl.on_message
async def on_message(message: cl.Message):
    app = cl.user_session.get("app")
    if app is None:
        await cl.Message(content="Graph not initialised. Please refresh.").send()
        return

    raw = message.content
    context = None
    query = None
    use_parallel = False

    log.info(
        f"Message received  chars={len(raw)}  attachments={len(message.elements)}  "
        f'preview="{raw[:100].replace(chr(10), " ")}{"…" if len(raw) > 100 else ""}"'
    )

    # ── 1. File attachment ───────────────────────────────────────────────
    if message.elements:
        for elem in message.elements:
            if hasattr(elem, "path") and elem.path:
                try:
                    with open(elem.path, "r", encoding="utf-8") as f:
                        context = f.read()
                    log.info(f"Context source: file attachment  name={elem.name}  chars={len(context):,}")
                    await cl.Message(content=f"Loaded: **{elem.name}** ({len(context):,} chars)").send()
                except Exception as e:
                    log.warning(f"Could not read attachment {elem.name}: {e}")
                    await cl.Message(content=f"Could not read file: {e}").send()
                break

    # ── 2. "Context:" separator ──────────────────────────────────────────
    if context is None and "Context:" in raw:
        parts = raw.split("Context:", 1)
        query = parts[0].strip()
        context = parts[1].strip()
        log.info(f"Context source: inline separator  query_chars={len(query)}  context_chars={len(context):,}")

    # ── 3. VVPM corpus → parallel fan-out ───────────────────────────────
    if context is None and VVPM_CHUNKS:
        query = raw.strip() or "Summarize the key information in these documents."
        use_parallel = True
        log.info(f"Context source: VVPM parallel fan-out  chunks={len(VVPM_CHUNKS)}  query=\"{query[:80]}\"")

    # ── 4. Fallback ──────────────────────────────────────────────────────
    if context is None and not use_parallel:
        query = raw
        context = raw
        log.info(f"Context source: raw message fallback  chars={len(context):,}")

    if query is None:
        query = raw if raw.strip() else "Analyze this document."

    t_start = time.perf_counter()

    # ── Parallel fan-out path ────────────────────────────────────────────
    if use_parallel:
        final_answer = await run_parallel_fanout(app, query, VVPM_CHUNKS)

    # ── Single-agent path ────────────────────────────────────────────────
    else:
        log.info(f"Single-agent run  context_chars={len(context):,}")
        final_answer = await run_single_agent(
            app=app,
            query=query,
            context=context,
            step_name="Thinking…",
        )

    elapsed = time.perf_counter() - t_start
    log.info(
        f"Request complete  elapsed={elapsed:.2f}s  "
        f"mode={'parallel' if use_parallel else 'single'}  "
        f"answer_chars={len(final_answer)}"
    )

    # Parallel mode streams its answer inline via msg.stream_token — no extra send needed
    if not use_parallel:
        if final_answer:
            await cl.Message(content=final_answer).send()
        else:
            log.warning("No final answer produced")
            await cl.Message(
                content="The agent did not produce a final answer. Check the steps above."
            ).send()
    elif not final_answer:
        log.warning("No final answer produced in parallel mode")
        await cl.Message(
            content="The agents did not produce a final answer. Check the steps above."
        ).send()
