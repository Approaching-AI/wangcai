# RedRSI-Serve Project Website (`site/`)

Static, zero-framework, bilingual (`EN / 中文`) project showcase, hands-on onboarding tutorial, open-source engine hub, and live optimization observatory for **RedRSI-Serve** ([arXiv:2612.18163](https://arxiv.org/abs/2612.18163)).

## 1. Local Preview (Zero Dependencies)

Run from the repository root:

```bash
python3 -m http.server 8917 --bind 127.0.0.1
# Open http://127.0.0.1:8917/site/ in your browser
```

## 2. Publishing New Results or Streaming a Live Optimization Session

Whenever you start or finish a RedRSI-Serve run on a GPU/NPU cluster, export `./runs/latest/shared_board.json` directly to [`site/data/live_runs.json`](./data/live_runs.json) using [`site/publish_run.py`](./publish_run.py):

```bash
# Snapshot a completed or active run once:
python3 site/publish_run.py \
  --run-dir ./runs/latest \
  --run-id h800-qwen-live \
  --title "8× NVIDIA H800 · Qwen-Next Live RSI"

# Continuously stream an active optimization run every 15s and push updates to GitHub Pages:
python3 site/publish_run.py \
  --run-dir ./runs/latest \
  --run-id h800-qwen-live \
  --watch 15 --git-push
```

You can also pass `?feed=https://your-host/live_runs.json` in the webpage URL to stream from any external JSON endpoint in real time.
