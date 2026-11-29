"""Run the local API with the event loop required by psycopg on Windows."""

import asyncio
import sys

import uvicorn


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "asyncio",
    )
