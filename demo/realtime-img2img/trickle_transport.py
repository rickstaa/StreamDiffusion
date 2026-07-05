"""Trickle transport for realtime-img2img — the Livepeer A/B counterpart to the WS path.

Goal: keep *the thing running* identical to the WebSocket path (same
`app_instance.pipeline.predict(...)` on the same pipeline), and change ONLY the
wire. So this is not a refactor of the server — it's a second, self-contained
entrypoint that reads frames from a Livepeer **trickle** `in` channel, runs the
exact same predict, and writes to a trickle `out` channel.

Registration is **static** (runners.json): the orchestrator reverse-proxies the
client's `POST /trickle/start` here, injecting the session-control headers, so
`create_trickle_channels(request, ...)` opens channels off the request alone —
no `register_runner`, no SDK on the "app identity" side. (Confirmed: trickle
channel creation rides the `Livepeer-Session-Control` header, not a registration
handle.)

The only representational difference from WS is the codec: trickle carries
MPEG-TS (decoded to `av.VideoFrame`), where WS carried JPEG bytes. That is the
transport under test — the pipeline is unchanged.

Enabled only when `livepeer_gateway` is importable (the trickle image); the WS
image never imports this, so it's non-breaking.
"""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import suppress
from types import SimpleNamespace

import numpy as np
import torch
from av import VideoFrame
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from img2img import Pipeline
from routes.common.dependencies import get_app_instance

from livepeer_gateway.live_runner import create_trickle_channels
from livepeer_gateway.media_output import MediaOutput
from livepeer_gateway.media_publish import MediaPublish

logger = logging.getLogger("realtime_img2img.trickle")

router = APIRouter(prefix="/trickle", tags=["trickle"])

STALE_INPUT_SEC = 3.0  # stop the pump if no new input frame for this long

# One active session at a time (mirrors the demo's single-user model + capacity 1).
_session: "TrickleSession | None" = None


def _frame_to_tensor(frame: VideoFrame) -> torch.Tensor:
    """av.VideoFrame -> (C,H,W) float tensor in [0,1] — the shape predict() expects."""
    rgb = frame.to_ndarray(format="rgb24")
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0


def _tensor_to_frame(tensor: torch.Tensor, pts: int, time_base) -> VideoFrame:
    """predict() output tensor ([1,]C,H,W in [0,1]) -> av.VideoFrame for trickle out."""
    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = (tensor.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    out = VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
    out.pts = pts
    out.time_base = time_base
    return out


def _build_params(app_instance, tensor: torch.Tensor) -> SimpleNamespace:
    """Construct predict() params exactly like the WS handler does (websocket.py)."""
    res = app_instance.app_state.current_resolution
    base = Pipeline.InputParams(width=res["width"], height=res["height"])
    params = SimpleNamespace(**base.dict())
    params.image = tensor
    params.input_manager = getattr(app_instance, "input_source_manager", None)
    return params


class TrickleSession:
    def __init__(self, app_instance, out_channel: dict):
        self.app = app_instance
        self.publisher = MediaPublish(out_channel["internal_url"])
        self.latest: "torch.Tensor | None" = None
        self.pump_task: "asyncio.Task | None" = None
        self.output: "MediaOutput | None" = None
        self._logged_in = False
        self.last_input = 0.0  # wall time of the most recent input frame

    async def on_frame(self, decoded) -> None:
        # Fast path only: keep the latest decoded frame (drop-to-latest, like the
        # WS client's latest-frame behavior). Predict runs in the pump, not here.
        try:
            if getattr(decoded, "kind", None) == "video":
                self.latest = _frame_to_tensor(decoded.frame)
                self.last_input = time.time()
                if not self._logged_in:
                    self._logged_in = True
                    logger.info("trickle: first input frame decoded, shape=%s", tuple(self.latest.shape))
        except Exception:
            logger.exception("trickle: on_frame decode failed")

    async def pump(self) -> None:
        # Mirror the WS pump: take the latest input, run the SAME predict, emit.
        # predict() is run inline (blocking), matching inference.py's generate_frames
        # (also inline) so the two transports differ only in the wire, not scheduling.
        from fractions import Fraction
        idx = 0
        time_base = Fraction(1, 30)
        while True:
            try:
                tensor = self.latest
                if tensor is None:
                    await asyncio.sleep(0.003)
                    continue
                # Stop the pump once input dries up (client gone / hard-killed), so
                # we don't loop forever re-diffusing a stale frame and holding the GPU.
                if self.last_input and time.time() - self.last_input > STALE_INPUT_SEC:
                    logger.info("trickle: input stale for >%ss, stopping pump", STALE_INPUT_SEC)
                    with suppress(Exception):
                        await self.publisher.close()
                    with suppress(Exception):
                        if self.output:
                            await self.output.close()
                    return
                if self.app.pipeline is None:
                    self.app.pipeline = self.app._create_pipeline()
                # Offload predict to a worker thread so the event loop stays free to
                # answer the orchestrator's health check (GET /api/queue). A static
                # runner that fails a health check has ALL its sessions released,
                # which deletes the trickle channels — so a blocked loop kills the
                # stream. (The WS path yields by awaiting client frames; the push-
                # based trickle pump doesn't, so it must offload.)
                image = await asyncio.to_thread(self.app.pipeline.predict, _build_params(self.app, tensor))
                if image is None:
                    logger.warning("trickle: predict returned None")
                    continue
                if idx == 0:
                    logger.info("trickle: first predict OK, out type=%s", type(image).__name__)
                now = time.time()
                if hasattr(self.app, "last_frame_time"):
                    self.app.fps_counter.append(now - self.app.last_frame_time)
                    if len(self.app.fps_counter) > 30:
                        self.app.fps_counter.pop(0)
                self.app.last_frame_time = now
                await self.publisher.write_frame(_tensor_to_frame(image, idx, time_base))
                idx += 1
                if idx == 1 or idx % 30 == 0:
                    logger.info("trickle: published %d output frames", idx)
            except asyncio.CancelledError:
                logger.info("trickle: pump cancelled after %d frames", idx)
                raise
            except Exception:
                logger.exception("trickle: pump iteration failed (idx=%d)", idx)
                await asyncio.sleep(0.05)

    async def close(self) -> None:
        logger.info("trickle: session.close() called")
        if self.pump_task:
            self.pump_task.cancel()
            # NB: suppress(Exception) does NOT catch CancelledError (it's a
            # BaseException), so it must be listed explicitly or it propagates.
            with suppress(asyncio.CancelledError, Exception):
                await self.pump_task
        for obj in (self.output, self.publisher):
            with suppress(asyncio.CancelledError, Exception):
                if obj:
                    await obj.close()


@router.post("/start")
async def trickle_start(request: Request, app_instance=Depends(get_app_instance)):
    """Open trickle in/out channels off the proxied session and start the pump.

    Called by the client through the orchestrator (static reverse-proxy), so the
    request carries the Livepeer session-control headers create_trickle_channels
    needs. Returns the public in/out URLs for the client to publish/read.
    """
    global _session
    if _session is not None:
        # A previous session may be in a broken state (client killed, orchestrator
        # restarted). Never let its cleanup fail the new request.
        with suppress(asyncio.CancelledError, Exception):
            await _session.close()
        _session = None

    # Ensure the pipeline exists (same lazy-create the WS /stream route does).
    # Build it OFF the event loop: a cold start loads TensorRT engines (seconds),
    # and blocking the loop fails the /api/queue health check, which releases the
    # session mid-request. to_thread keeps the loop responsive during warm-up.
    if app_instance.pipeline is None:
        app_instance.app_state.pipeline_lifecycle = "starting"
        app_instance.pipeline = await asyncio.to_thread(app_instance._create_pipeline)
        app_instance.app_state.pipeline_lifecycle = "running"

    channels = await create_trickle_channels(  # static: rides the request's session-control header
        request,
        [
            {"name": "in", "mime_type": "video/mp2t"},
            {"name": "out", "mime_type": "video/mp2t"},
        ],
    )
    by_name = {c["name"]: c for c in channels}
    if "in" not in by_name or "out" not in by_name:
        return JSONResponse({"error": "orchestrator did not return in/out channels"}, status_code=500)

    session = TrickleSession(app_instance, by_name["out"])
    session.output = MediaOutput(by_name["in"]["internal_url"], on_frame=session.on_frame)
    session.pump_task = asyncio.create_task(session.pump())
    _session = session
    logger.info("trickle session started")
    return JSONResponse({"in": by_name["in"]["url"], "out": by_name["out"]["url"]})
