import os
from pathlib import Path

import modal

APP_NAME = "moonhwa-manga-translator-mn"
PUBLIC_URL = (
    "https://baldanpurev1457--moonhwa-manga-translator-mn-web.us-east.modal.run"
)

image = (
    modal.Image.from_dockerfile("Dockerfile.modal", context_dir=".")
    .add_local_dir(".", remote_path="/app", copy=True)
    .env({"MOONHWA_ROOT_PATH": PUBLIC_URL})
)

cache = modal.Volume.from_name("moonhwa-model-cache", create_if_missing=True)
web_auth = modal.Secret.from_name("moonhwa-web-auth")
app = modal.App(APP_NAME)


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=60 * 60,
    scaledown_window=300,
    max_containers=1,
    volumes={"/cache": cache},
    secrets=[web_auth],
    region="us-west",
    routing_region="us-east",
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web():
    import gradio as gr
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse

    from app import create_application

    blocks, launch_kwargs, favicon = create_application(
        models_dir="/cache/models",
        fonts_dir="/app/fonts",
        use_hf_cache=True,
    )

    username = os.environ.get("MOONHWA_USERNAME", "").strip()
    password = os.environ.get("MOONHWA_PASSWORD", "").strip()
    auth = (username, password) if username and password else None

    api = FastAPI()
    download_root = Path("/cache/moonhwa-downloads").resolve()

    @api.get("/moonhwa-download/{filename}")
    def download_archive(filename: str):
        candidate = (download_root / Path(filename).name).resolve()
        if candidate.parent != download_root or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Download not found")
        return FileResponse(
            candidate,
            media_type="application/zip",
            filename=candidate.name,
        )

    return gr.mount_gradio_app(
        api,
        blocks,
        path="/",
        auth=auth,
        root_path=PUBLIC_URL,
        favicon_path=favicon,
        show_error=True,
        **launch_kwargs,
    )
