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

    async def on_frame(self, decoded) -> None:
        # Fast path only: keep the latest decoded frame (drop-to-latest, like the
        # WS client's latest-frame behavior). Predict runs in the pump, not here.
        if getattr(decoded, "kind", None) == "video":
            self.latest = _frame_to_tensor(decoded.frame)

    async def pump(self) -> None:
        # Mirror the WS pump: take the latest input, run the SAME predict, emit.
        # predict() is run inline (blocking), matching inference.py's generate_frames
        # (also inline) so the two transports differ only in the wire, not scheduling.
        idx = 0
        time_base = None
        while True:
            tensor = self.latest
            if tensor is None:
                await asyncio.sleep(0.003)
                continue
            if self.app.pipeline is None:
                self.app.pipeline = self.app._create_pipeline()
            image = self.app.pipeline.predict(_build_params(self.app, tensor))
            if image is None:
                continue
            # FPS counter — same bookkeeping the WS stream route keeps.
            now = time.time()
            if hasattr(self.app, "last_frame_time"):
                self.app.fps_counter.append(now - self.app.last_frame_time)
                if len(self.app.fps_counter) > 30:
                    self.app.fps_counter.pop(0)
            self.app.last_frame_time = now
            from fractions import Fraction
            time_base = time_base or Fraction(1, 30)
            await self.publisher.write_frame(_tensor_to_frame(image, idx, time_base))
            idx += 1

    async def close(self) -> None:
        if self.pump_task:
            self.pump_task.cancel()
            with __import__("contextlib").suppress(Exception):
                await self.pump_task
        for obj in (self.output, self.publisher):
            with __import__("contextlib").suppress(Exception):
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
        await _session.close()
        _session = None

    # Ensure the pipeline exists (same lazy-create the WS /stream route does).
    if app_instance.pipeline is None:
        app_instance.app_state.pipeline_lifecycle = "starting"
        app_instance.pipeline = app_instance._create_pipeline()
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
