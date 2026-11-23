"""The WebSocket feed: one background poller, broadcast to every open browser tab.

Polling happens once per interval no matter how many tabs are open, and the polls themselves
run in worker threads (`asyncio.to_thread`), because reading a quota shells out to the Kaggle
CLI and reading job state calls the Hub.
"""
import asyncio
import contextlib

from fastapi import WebSocket, WebSocketDisconnect

from . import jobs as jobs_api
from .compute import compute_status

JOBS_EVERY_S = 15
COMPUTE_EVERY_S = 60  # a quota check shells out to the Kaggle CLI, so do it far less often


class LiveFeed:
    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()
        self._latest: dict[str, dict] = {}

    # ---------------------------------------------------------------- broadcasting

    async def _publish(self, message: dict) -> None:
        self._latest[message["type"]] = message
        for ws in list(self._clients):
            try:
                await ws.send_json(message)
            except Exception:  # a closed socket we have not noticed yet
                self._clients.discard(ws)

    async def serve(self, ws: WebSocket) -> None:
        """Accept a tab, send it whatever we last polled, then hold the socket open."""
        await ws.accept()
        self._clients.add(ws)
        try:
            for message in self._latest.values():
                await ws.send_json(message)
            while True:  # we send, the client only keeps the socket alive
                await ws.receive_text()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            self._clients.discard(ws)

    # ---------------------------------------------------------------- polling

    async def _poll_jobs(self) -> None:
        await asyncio.to_thread(jobs_api.refresh_jobs)
        listing = await asyncio.to_thread(jobs_api.list_jobs)
        await self._publish({"type": "jobs", **listing.model_dump(mode="json")})

    async def _poll_compute(self) -> None:
        status = await asyncio.to_thread(compute_status)
        await self._publish({"type": "compute", **status.model_dump(mode="json")})

    async def run(self) -> None:
        """Poll both on their own cadence until cancelled."""
        async def every(seconds: int, poll) -> None:
            while True:
                try:
                    await poll()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass  # keep the feed alive through a bad poll
                await asyncio.sleep(seconds)

        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(every(JOBS_EVERY_S, self._poll_jobs),
                                 every(COMPUTE_EVERY_S, self._poll_compute))
