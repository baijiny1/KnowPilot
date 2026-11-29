"""Serve unchanged KnowPilot on a separate port with local evaluation tracing."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from dotenv import dotenv_values

for key, value in dotenv_values(ROOT.parent / ".env").items():
    if key.startswith("LANGSMITH_") and value:
        os.environ[key] = value
if not os.environ.get("LANGSMITH_API_KEY"):
    os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = os.environ.get("LANGSMITH_TRACING", "false")

from langchain_core.callbacks import BaseCallbackHandler
from backend.app.db.database import engine
engine.echo = False
from backend.app.main import app


def serializable(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, BaseException):
        return {"type": type(value).__name__, "message": str(value)[:1000]}
    return str(value)


class LocalTrace(BaseCallbackHandler):
    def __init__(self, thread_id):
        self.thread_id = thread_id
        self.lock = threading.Lock()
        self.path = ROOT / "results" / "traces" / (thread_id.replace(":", "_").replace("/", "_") + ".jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event, **data):
        with self.lock, self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps({"time": time.time(), "event": event, **data}, ensure_ascii=False, default=serializable) + "\n")

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.write("model_start", run_id=str(run_id), messages=messages)

    def on_llm_end(self, response, *, run_id, **kwargs):
        messages = []
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is not None:
                    messages.append(message)
        self.write("model_end", run_id=str(run_id), messages=messages, llm_output=response.llm_output)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.write("model_error", run_id=str(run_id), error=error)

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.write("tool_start", run_id=str(run_id), name=(serialized or {}).get("name"), input=input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self.write("tool_end", run_id=str(run_id), output=output)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.write("tool_error", run_id=str(run_id), error=error)


class TracedGraph:
    def __init__(self, graph):
        self.graph = graph

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def configure(self, config):
        config = dict(config or {})
        thread_id = str(config.get("configurable", {}).get("thread_id", "unknown"))
        handler = LocalTrace(thread_id)
        config["callbacks"] = [*(config.get("callbacks") or []), handler]
        config["tags"] = [*(config.get("tags") or []), "knowpilot-evaluation"]
        return config, handler

    async def ainvoke(self, *args, config=None, **kwargs):
        config, handler = self.configure(config)
        handler.write("graph_start")
        try:
            result = await self.graph.ainvoke(*args, config=config, **kwargs)
            handler.write("graph_end", result=result)
            return result
        except Exception as error:
            handler.write("graph_error", error=error)
            raise

    async def astream(self, *args, config=None, **kwargs):
        config, handler = self.configure(config)
        handler.write("stream_start")
        async for part in self.graph.astream(*args, config=config, **kwargs):
            handler.write("stream_part", part=part)
            yield part
        handler.write("stream_end")


original_lifespan = app.router.lifespan_context


@asynccontextmanager
async def evaluation_lifespan(application):
    async with original_lifespan(application):
        application.state.agent_graph = TracedGraph(application.state.agent_graph)
        yield


app.router.lifespan_context = evaluation_lifespan

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=18000,
                loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "asyncio")
