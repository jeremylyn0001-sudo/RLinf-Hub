# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve Retail episodes over RLinf's stateful tool channel."""

from __future__ import annotations

import asyncio
from typing import Any

from rlinf.agents.tool_call.schema import ToolChannelRequest, ToolChannelResponse
from rlinf.workers.agent.tool_worker import ToolWorker, ToolWorkerInfo

from .session import RetailSession

RETAIL_TOOL = "tau2_retail"


def tool_worker_info() -> ToolWorkerInfo:
    """Describe the multiplexed Retail endpoint to AgentRunner."""
    return ToolWorkerInfo(tool_names=[RETAIL_TOOL], has_session=True)


class RetailToolWorker(ToolWorker):
    """Own Retail sessions and dispatch typed assistant turns to them."""

    def __init__(
        self,
        user_model: str,
        user_model_args: dict[str, Any] | None = None,
        *,
        max_steps: int = 100,
        max_inflight: int = 1,
    ) -> None:
        super().__init__()
        self._user_model = user_model
        self._user_model_args = dict(user_model_args or {})
        self._max_steps = max_steps
        if max_inflight < 1:
            raise ValueError("Retail max_inflight must be positive")
        self._max_inflight = max_inflight
        self._sessions: dict[str, RetailSession] = {}
        self._server: asyncio.Task | None = None

    def start_server(self) -> None:
        """Start the asynchronous request loop on this worker."""
        if self._server is None or self._server.done():
            self._server = asyncio.create_task(self._serve())

    async def stop_server(self) -> None:
        """Stop accepting requests and release all live session objects."""
        if self._server is not None:
            self._server.cancel()
            await asyncio.gather(self._server, return_exceptions=True)
            self._server = None
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()

    def _dispatch(self, request: ToolChannelRequest) -> ToolChannelResponse:
        key = request.session_id
        if request.tool_name != RETAIL_TOOL or not key:
            raise ValueError(
                "Expected the tau2_retail endpoint and a nonempty session ID"
            )
        args = request.tool_args or {}
        if request.request_type == "session_start":
            if key in self._sessions:
                raise ValueError(f"Retail session already exists: {key}")
            session = RetailSession(
                language=args["language"],
                task_id=args["task_id"],
                seed=args["seed"],
                user_model=self._user_model,
                user_model_args=self._user_model_args,
                max_steps=self._max_steps,
            )
            try:
                result = session.start()
            except Exception:
                session.close()
                raise
            self._sessions[key] = session
        elif request.request_type == "execute":
            session = self._sessions[key]
            try:
                result = session.step(args["assistant"])
            except Exception:
                self._sessions.pop(key).close()
                raise
        elif request.request_type == "session_end":
            session = self._sessions.pop(key, None)
            if session is not None:
                session.close()
            result = {"closed": True}
        else:
            raise ValueError(f"Unknown Retail request type: {request.request_type!r}")
        return ToolChannelResponse(success=True, result=result)

    async def _respond(self, request: ToolChannelRequest) -> None:
        try:
            response = await asyncio.to_thread(self._dispatch, request)
        except Exception as exc:  # noqa: BLE001
            response = ToolChannelResponse(success=False, result=str(exc))
        await self.output_channel.put(
            response, key=request.session_id, async_op=True
        ).async_wait()

    async def _serve(self) -> None:
        pending: dict[str, asyncio.Task] = {}
        try:
            while True:
                if len(pending) >= self._max_inflight:
                    await asyncio.wait(
                        pending.values(), return_when=asyncio.FIRST_COMPLETED
                    )
                for key, task in list(pending.items()):
                    if task.done():
                        task.result()
                        del pending[key]
                request = await self.input_channel.get(async_op=True).async_wait()
                # A session has one request in flight, including its response.
                # Preserve ordering even if a caller pipelines requests for one key.
                key = request.session_id
                if key in pending:
                    await asyncio.shield(pending[key])
                pending[key] = asyncio.create_task(self._respond(request))
        finally:
            # Drain threads before stop_server closes their sessions.
            await asyncio.gather(*pending.values())
