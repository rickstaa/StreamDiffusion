"""Trickle-enabled entrypoint: the unmodified WS app + the trickle transport router.

Adds the Livepeer trickle router to the FastAPI app built by main.py, WITHOUT
modifying main.py — so the inference server is byte-identical to the WS image and
only the wire differs. Used by the trickle A/B image; the WS image runs main.py.
"""
from main import app  # App(config).app — CLI args parsed in config.py at import
from trickle_transport import router as trickle_router

app.include_router(trickle_router)

if __name__ == "__main__":
    import uvicorn
    from config import config

    uvicorn.run(app, host=config.host, port=config.port)
