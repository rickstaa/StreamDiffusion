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

## Verify on GPU (couldn't be tested here)

- `_frame_to_tensor` / `_tensor_to_frame` orientation + color (rgb24) round-trip.
- `predict()` accepts the trickle-built `params` (same shape as the WS path).
- Trickle `in` decode cadence vs inline predict — confirm drop-to-latest holds under load.
- pts/time_base on the output frames produce smooth playback (adjust `Fraction(1,30)`
  to the real input rate if needed).
