# Compliance Planner Web Workbench

React 19 + TypeScript + Tailwind CSS UI served at `/` by FastAPI once built into `frontend/dist`.

```bash
npm ci
npm run lint    # run oxlint checks
npm test        # run Vitest unit tests
npm run build   # type-check and build frontend/dist
npm run dev     # Vite dev server on :5173 (proxies /v1 and /health to :8000)
```
