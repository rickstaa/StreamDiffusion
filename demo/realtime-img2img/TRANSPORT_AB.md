# Transport A/B: WebSocket vs Trickle (same pipeline, different wire)

Goal: measure **only** the communication channel — WebSocket vs Livepeer trickle —
with everything else held identical, so the fps/latency delta is attributable to
the wire, not to two different server implementations.

## What is identical (by construction)

Both paths call the **same object**: `app_instance.pipeline.predict(params)` on the
same lazily-created pipeline, with `params` built the same way (`Pipeline.InputParams`
+ image tensor + `input_manager`). No fork of the inference code — the trickle path
([`trickle_transport.py`](trickle_transport.py)) is a second entrypoint over that
same `predict`. Predict runs **inline** in both (the WS `/api/stream` generator and
the trickle pump), so scheduling matches too.

Hold these constant across runs: model + compiled engines (warm — pre-bake TensorRT),
resolution, `t_index_list` / `num_inference_steps`, `guidance_scale`, `delta`, seed,
`acceleration=tensorrt`, same GPU, same input source.

## What differs (the variable under test)

Only the wire, and its inherent codec:

| | WebSocket path | Trickle path |
|---|---|---|
| Entry | `WS /api/ws/{uuid}` + `GET /api/stream/{uuid}` | `POST /trickle/start` (then SDK trickle `in`/`out`) |
| On-the-wire frame | JPEG bytes | MPEG-TS (muxed video) |
| Registration | static (`runners.json`) | static (`runners.trickle.json`) |
| Drop-to-latest | client keeps latest input | `on_frame` keeps latest tensor |

The **MPEG-TS muxing/segmentation is part of the trickle transport**, not a bug —
that is exactly the overhead you're measuring. Expect a structural latency floor WS
doesn't have; sweep the SDK's segment duration / buffer depth to find how far it
tunes down.

## Run the trickle side

1. Build the image with the SDK installed (see the example-apps `streamdiffusion-ws`
   Dockerfile; add `livepeer-gateway` to the pip step). The server auto-enables the
   trickle route when `livepeer_gateway` imports (logged at startup).
2. Register statically with `runners.trickle.json` (`-liveRunnerConfig`), like the
   WS variant's `runners.json`.
3. Client (echo/segmentation-shaped): `reserve_session` → `POST {app_url}/trickle/start`
   → publish the source video into the returned `in` url (`MediaPublish`) and read the
   diffused video from `out` (`MediaOutput`) → `stop_runner_session`.

## Measurement

- **Glass-to-glass latency**: stamp capture time → measure at display; instrument both
  transports identically.
- **fps**: read `/api/fps` (shared counter, updated by both pumps) and/or count output
  frames at the client.
- Warm the engines first (one throwaway run) so compile time doesn't pollute numbers.

## Results (RTX 3090, 512x512, synthetic 30fps input, same pipeline)

Measured end-to-end through the orchestrator, same daydream StreamDiffusion pipeline:

| Metric | WebSocket | Trickle |
|---|---|---|
| Throughput | **~32.5 fps** | **~33.3 fps** |
| Latency | per-frame (JPEG, ~tens of ms + inference) | **per-segment (~1.83s)** |
| GPU | 81% / 7 GB | 84% / 7 GB |

**Findings:**
1. **Throughput is transport-independent.** With the *same* pipeline, trickle matches WS fps (~33). The engineer's original "WS 15-20 fps vs trickle shaky/low fps" gap was the two *different* implementations, not the wire.
2. **Latency is where trickle pays, and it's structural + tunable.** Each trickle `in` segment is a full MPEG-TS chunk (~1.83s here, = the client encoder's GOP/keyframe interval). The whole segment must buffer before it flows → ~1.8s floor, matching the observed "trickle ~2s". Shrink it by lowering the publisher's keyframe interval (e.g. ffmpeg `-g 6` → ~200ms at 30fps); WS has no such floor because it ships per-frame.

**Critical gotcha (was the bug):** a static runner that fails the orchestrator's
`/api/queue` health check (3s timeout, every 5s) has **all its sessions released**,
which **deletes the trickle channels**. So the pump must **never block the event
loop** — run `predict()` via `asyncio.to_thread` (done in `trickle_transport.py`).
Inline predict starves `/api/queue`, the health check fails at ~5s, and the stream
dies with "Stream not found" on publish.

## Verify on GPU (couldn't be tested here)

- `_frame_to_tensor` / `_tensor_to_frame` orientation + color (rgb24) round-trip.
- `predict()` accepts the trickle-built `params` (same shape as the WS path).
- Trickle `in` decode cadence vs inline predict — confirm drop-to-latest holds under load.
- pts/time_base on the output frames produce smooth playback (adjust `Fraction(1,30)`
  to the real input rate if needed).
