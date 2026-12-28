# AI-Assisted Portfolio Optimization with Baseline Dominance

An interactive research prototype for studying how large-language-model proposals can be integrated safely into a three-asset portfolio optimization loop.

At every iteration, the platform produces two candidates:

- **Baseline proposal** `b_k`: a deterministic projected-gradient step.
- **AI proposal** `a_k`: a portfolio suggested by DeepSeek and projected onto the feasible simplex.

In the default **hybrid** mode, the AI candidate is accepted only when its objective value is no worse than the baseline candidate: `F(a_k) ≤ F(b_k)`. The baseline therefore acts as a safeguard: an inaccurate suggestion is rejected instead of being allowed to destabilize the optimizer.

> Research and visualization prototype only. It is not investment advice, and the controlled three-asset experiments do not establish out-of-sample investment performance.

## Features

- Three-asset mean-variance portfolio model with optional turnover penalty
- Simplex projection and a closed-form three-asset QP reference solver for `F*`
- Three run modes:
  - `baseline` — projected-gradient optimization only, no API calls
  - `hybrid` — baseline-dominance acceptance rule; the recommended mode
  - `pure_ai` — accept AI proposals without the baseline safeguard, for comparison
- Live parameter panel for returns, covariance, risk aversion, turnover penalty, bounds, step size, certificate level, and model settings
- Step-by-step comparison of the current weights, baseline proposal, AI proposal, objective values, acceptance decision, and model explanation
- Certificate score `S_k` for accepted AI proposals
- Interactive visualizations:
  - three-asset simplex trajectory
  - relative objective-gap plot on a logarithmic scale with `q^k` and `q_A^k` reference curves
  - certificate-score chart with the `β` threshold
  - detailed iteration table and auto-generated conclusion panel
- Static verification report and reproducible figures for the underlying numerical study
- Research design notes in [`platform_design.md`](platform_design.md)

## Optimization model

For portfolio weights `x` on the long-only, fully invested three-asset simplex, the objective is

```text
F(x) = 1/2 · xᵀ Q x − cᵀ x
Q = γΣ + λI
c = r + λ x_old
```

where `γ` is risk aversion, `λ` is the turnover penalty, `r` is the expected-return vector, and `Σ` is the covariance matrix.

The baseline step is

```text
b_k = Π_C(x_k − η ∇F(x_k))
```

and the AI candidate is projected onto the same simplex before evaluation. The default hybrid acceptance rule compares `F(a_k)` with `F(b_k)` and falls back to `b_k` whenever the AI candidate is invalid or worse.

## Quick start

Requirements: **Node.js 18+** (uses the built-in `fetch` and `AbortSignal.timeout`). There are no npm dependencies.

1. Set a DeepSeek API key in the environment:

   PowerShell:

   ```powershell
   $env:DEEPSEEK_API_KEY = "your-key-here"
   node server.js
   ```

   macOS/Linux:

   ```bash
   export DEEPSEEK_API_KEY="your-key-here"
   node server.js
   ```

   Alternatively, create a local `api_key.txt` containing the key. The environment variable takes precedence. This file is gitignored and must never be committed.

2. Open http://127.0.0.1:8123/.

3. Use **Load paper benchmark** ("加载论文基准") to populate the three-asset example, select a mode, and run.

Without an API key, `baseline` mode works offline. The AI modes require a valid key and call the DeepSeek API once per LLM-enabled iteration. The server reports `keyLoaded` on `/api/health` and in `/api/run` responses.

### Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `PORT` | `8123` | Local HTTP port |
| `DEEPSEEK_API_KEY` | — | API key for LLM proposals |

The server reads the API key only on the backend; it is never returned to the browser.

### API

| Endpoint | Description |
|---|---|
| `GET /api/health` | Status, port, and whether an API key was loaded |
| `POST /api/run` | Run the selected optimization mode with a JSON parameter object |
| `GET /` | Interactive workbench |

## Static verification artefacts

- `portfolio_verification.html` — standalone report with the verification tables and inline charts. Open it directly in a browser.
- `verification_data.json` — numerical series behind the charts.
- `make_figs.py` — regenerates the four PNG figures from the JSON data using Pillow.
- `fig_convergence.png`, `fig_preconditioning.png`, `fig_randomized.png`, `fig_hitting.png` — rendered figures.

To regenerate the figures:

```bash
python -m pip install -r requirements.txt
python make_figs.py
```

## Project layout

```text
.
├── index.html                  # single-page interactive workbench
├── server.js                   # optimization engine, LLM proxy, local HTTP server
├── platform_design.md          # design notes and conceptual framework
├── portfolio_verification.html # static numerical verification report
├── verification_data.json      # data for verification and figures
├── make_figs.py                # figure generation script
├── fig_*.png                   # generated figures
├── requirements.txt            # optional Python dependency for make_figs.py
└── .gitignore
```

## Security and scope

- The server is a local research prototype: it enables permissive CORS and has no user authentication. Do not expose it directly to the public internet.
- LLM proposals are constrained to the simplex and, in hybrid mode, can only be accepted when they are no worse than the baseline proposal.
- Generated diagnostics are for studying the optimization dynamics. This repository does not contain a trained trading model or a claim of market outperformance.
- The companion manuscript, extracted manuscript text, and API keys are intentionally not distributed with this repository.
