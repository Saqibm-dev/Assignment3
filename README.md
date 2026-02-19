Deployment instructions

Build Docker image:

```bash
docker build -t ahne-pipeline:latest .
```

Run container (interactive, shows plots in logs or saves files if project.py does so):

```bash
docker run --rm -it --name ahne-run ahne-pipeline:latest
```

Run locally (recommended for development):

1. Create and activate virtualenv, then install:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Run the script:

```bash
python project.py
```

Notes:
- TensorFlow is large; building the Docker image may take several minutes.
- On macOS Apple Silicon, prefer `tensorflow-macos` + `tensorflow-metal` instead of `tensorflow` inside a native environment (not in this Linux-based container).
- If you want a web API instead of running the full pipeline on container start, I can add a small Flask wrapper that runs the pipeline on demand and returns JSON results.
