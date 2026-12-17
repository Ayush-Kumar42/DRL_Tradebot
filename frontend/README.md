# Frontend

React + Vite + Tailwind site for the trading bot (originally exported from Figma
Make and built on shadcn/ui components). The **Backtest** page
(`src/components/PortfolioPage.tsx`) talks to the Flask API in `../backend`;
the other pages are static.

```bash
npm install
npm run dev        # http://localhost:3000
npm run build      # production bundle in build/
```

The backend URL defaults to `http://localhost:5000`. To change it, copy
`.env.example` to `.env` and set `VITE_API_URL`.

See the [project README](../README.md) for the full setup.
