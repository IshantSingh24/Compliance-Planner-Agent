# Compliance Planner Agent Web UI

React + Vite + Tailwind web interface served at `/` by FastAPI once built into `frontend/dist`.

```bash
npm ci
npm run build   # builds frontend/dist for the backend static mount
npm run dev     # starts Vite dev server on http://localhost:5173 (proxies /v1 and /health to :8000)
npm test        # runs Vitest unit tests
```
