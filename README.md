# Hair scan API (Vercel)
Put `model.onnx` and `config.json` (from the Kaggle notebook) inside the `api/` folder, next to `index.py`.
Deploy: push to GitHub, import the repo in Vercel. Optional env var `API_KEY` locks `/api/predict` (send it as header `X-API-Key`).
Endpoints: `GET /api/health`, `POST /api/predict` (multipart field `file`, JPG/PNG/WEBP, max 4 MB).
The test page is `/` (public/index.html).
