# Quant lab — virtual spot research only

Windows / Python 3.11. All scripts resolve paths from their own `Path(__file__)`.
Every Python invocation must have `PYTHONUTF8=1` in its environment.
No exchange credentials are required. The strategy refuses real trading mode.

## Data and experiment

`download_data.py` downloads Binance public monthly/daily 5-minute ZIPs and validates
continuous coverage over two calendar years. Binance's 2025 timestamp-unit change
is handled explicitly. Exact 15m/1h/4h bars are aggregated from 5m bars. Missing
bars cause failure; they are not forward-filled. The final day is the latest
complete UTC day, not an unfinished live candle.

`research.py` compares LightGBM and a CPU/CUDA PyTorch MLP using identical inputs,
45-day rolling windows, deployment every 8 hours, and purging of labels whose
end timestamp reaches the deployment boundary. The downloaded two years remain
available for further studies; the initial experiment evaluates the last 60 days:
30 days development and a separate 30-day holdout. This is NOT a two-year backtest.
Each subsequent holdout window can train on earlier, already observed holdout
bars: this is walk-forward evaluation, not a permanently frozen model.

Features are dimensionless momentum, ATR, Bollinger width/position, an OHLCV
signed-volume proxy, relative volume, relative strength to BTC, and cyclic time.
The volume proxy is NOT real bid/ask or order-book imbalance. Features lag an
extra source candle. Higher-timeframe features are joined using their actual
closing timestamp. Scaling, including target scaling, is fitted only on the
current training window. `test_pipeline.py` checks prefix invariance, deliberately
detects a leaking positive control, and compares the features with FreqAI's real
informative merge implementation.

Development results can trigger iteration 2: remove the 16 least important
training-gain features and tune entry thresholds / stops. These development
scores are tuning scores, not independently unbiased estimates. The final
holdout is not used to choose features, thresholds, or the winning model.
Model selection uses development performance even if the holdout ranking differs.
No positive-return guarantee is made; negative test performance must be reported.

The custom event-driven backtest is NOT a claim of running the Freqtrade
backtesting CLI. It permits explicit adverse slippage and conservative OHLC stop
execution. Five independently compounding 2,000-USDT sleeves, one position per
pair, no leverage. Entry is the next bar's open; horizon is 12 bars. Fees are
0.1% PER SIDE plus 0.05% adverse slippage PER SIDE. Stops use the worse of stop
level and opening gap price; a same-bar stop is allowed. Equity is marked to
market every five minutes including liquidation costs. Drawdown is sampled at
five-minute closes, not an intrabar or tick-level guarantee. Profit factor uses
net trade profits after costs; the last open position is liquidated at test end.

## Running

```powershell
$env:PYTHONUTF8='1'
C:\quant-lab\.venv\Scripts\python.exe C:\quant-lab\download_data.py
C:\quant-lab\.venv\Scripts\python.exe C:\quant-lab\verify.py code
C:\quant-lab\.venv\Scripts\python.exe C:\quant-lab\research.py
C:\quant-lab\.venv\Scripts\python.exe C:\quant-lab\prepare.py
C:\quant-lab\.venv\Scripts\python.exe -m freqtrade download-data --config C:\quant-lab\config.json --days 60 --timeframes 5m 15m 1h 4h
C:\quant-lab\.venv\Scripts\python.exe C:\quant-lab\start_dryrun.py
C:\quant-lab\status.bat
```

The second download only updates the archive's final boundary up to current
exchange time, so the dry-run can train on recent closed candles. The selected
research estimator is integrated with FreqAI through `LabRegressor`; it uses
the same model/scaler implementation, not a different untested built-in MLP.
FreqAI stores its models and schedules independent 45-day retraining every eight
hours. Research weights are under `user_data/models/research/`; current live
exports are under `user_data/models/live_export/`; FreqAI lifecycle artifacts are
under its identifier folder. Joblib files are executable pickle data: load only
locally produced trusted files.

The paper engine uses Freqtrade's live public order book and fill simulator.
The research slippage assumption is not a promise of matching dry-run fills.
The process needs Windows, power, network, and this user session to remain active;
it is detached, not installed as a Windows boot service. It does not place real
orders. To stop, use `Stop-Process -Id <PID shown by status.bat>`; then rerun
`start_dryrun.py` to resume the same SQLite database and FreqAI identifier.

`status.bat` uses a stdlib-only local heartbeat and read-only SQLite query.
It reports realized virtual capital (not marked-to-market equity), free USDT,
open trades, training time, and actual weight paths. It makes no network or ML
imports. A stale heartbeat is displayed explicitly. A disabled network or closed
Windows session can interrupt any detached process; inspect the logs, do not
interpret an existing PID file as proof of trading health.

Acceptance checks: `verify.py data`, `models`, `backtest`, `live`, `code`.
Reports and per-trade/equity records are in `reports/`.

## Entry frequency revision (v2)

`calibrate_entries.py` reuses the saved purged walk-forward predictions, archives
the previous reports under `reports/before-entry-v2/`, and compares a fixed
threshold/stop grid on development. The requested acceptance is 30–80 trades
with net Profit Factor >1.15. The selector explicitly records feasibility and
does not describe a no-trade/no-loss strategy as feasible. If no development
candidate qualifies, a disclosed experimental fallback is ranked; it is not a
validated profitable winner. `verify.py frequency` fails unless BOTH reported
models really satisfy the requested historical acceptance.

The 22 November–22 December 2026 interval has now also been inspected across
multiple threshold/stop combinations. It must therefore be called a
**retrospective test**, not a new independent holdout. Even the development-only
selector cannot undo knowledge gained from viewing that interval. Future
paper results are the next genuinely unseen validation, not an assurance that
either past frequency or Profit Factor will persist. 30–80 trades per month
also does not guarantee a statistically reliable two-week demo.

`status.bat` distinguishes the config-selected model from the running model and
reports the active threshold/stop from the process heartbeat. Export metadata
is filtered by selected model so old exports cannot masquerade as the current
model. The refreshed strategy still refuses non-dry-run execution.

## Original cyberjunky FreqUI (primary interface)

Open **http://127.0.0.1:8080** for the original
[cyberjunky/frequi](https://github.com/cyberjunky/frequi), built without source
changes from commit `793f888f84471a2430d468e1e8d6285f1d81435f`.
Dependencies were installed with `pnpm@10.33.2 install --frozen-lockfile` and
the upstream `pnpm run build` was used. All 105 files from `dist/` were copied
to `.venv/Lib/site-packages/freqtrade/rpc/api_server/ui/installed/` as instructed
in the upstream README. Served HTML/JS/CSS hashes matched the build; the temporary
clone was removed. No worker restart or model changes were needed.

On first use, click **Login** and connect to `http://127.0.0.1:8080` using the
`api_server.username` and `api_server.password` in local `user_data/config.json`.
Credentials are not committed. Freqtrade's `.uiversion` marker identifies this
installation as `cyberjunky`; the UI also displays its source commit.
This installation lives in the local virtual environment, not in this Git repo;
recreating `.venv` requires reinstalling the upstream UI. Upstream notes that
chart timeframe aggregation requires backend extensions; stock 1h views use
the existing API. The original UI does not include the additional FreqAI monitor.

## Additional local paper CRM

Open **http://127.0.0.1:3000**. Run `start-crm.bat` to install locked npm
dependencies if needed, build the frontend and serve it. Python must be installed
in `.venv`, and Node/npm must be on PATH. Stop the CRM with Ctrl+C; it does not
stop or change the trading worker.

Initial API setup: `.venv\Scripts\python.exe configure_crm.py`, then restart
the paper worker using `hourly_live.py stop` (refuses open positions) and
`start_dryrun.py`. The launcher layers `user_data/config.json` over the tracked
root config. This local file contains **only** the authenticated `api_server`
settings, binds to `127.0.0.1:8080`, allows CORS from localhost:3000, and is
gitignored. Do not publish it or expose either service to your LAN/Internet.
API credentials are generated locally and never sent to frontend JavaScript.

The read-only CRM uses real Freqtrade REST balance, positions, paginated trade
history and analyzed 1h candles. Hourly model metadata supplies training times,
row counts and the estimate `trained_at + 8h` for the next queue eligibility;
this is not an exact scheduler promise. Regime and probability validity are
read from the strategy output, never simulated. `invalid` means FreqAI
`do_predict != 1`; it is not an eligible signal. Equity is explicitly **realized**
starting wallet plus closed profit, not mark-to-market equity. No fabricated
trades, historical OOS performance or demo data are shown. Refresh is 15 seconds;
API failures display a visible warning. Charts support zoom/pan; the pair
selector switches between all five pairs. See `crm/REFERENCES.md` for the
reviewed UI sources and license decisions.

Checks: `npm --prefix crm run build`, `.venv\Scripts\python.exe test_crm.py`,
and `.venv\Scripts\python.exe test_crm.py live` with both services running.
The last check also compares model-export hashes saved before this task's
restart in `runtime/crm_model_hashes.json` and checks unauthenticated API denial.

## Frozen 1h regime/meta experiment

`hourly.py development` uses only `[2026-09-10, 2026-11-01)` and then writes
`reports/hourly/freeze.json`. It cannot recalibrate after that file exists.
The model uses 1h signals with 4h and daily context, a closed-candle regime
gate (ADX and a trailing 30-day ATR floor), cost-aware triple barriers, a
primary LightGBM probability followed by a temporally separated meta LightGBM,
and ATR sizing capped at 1% planned account risk. Labels are purged through
their full 19-hour horizon. Same-bar barrier ties use stop-first.

`hourly.py final` is deliberately one-shot (`final_once.json`) and evaluates
`[2026-11-01, 2026-12-22)` only as a retrospective OOS test because its latter
part overlaps the previously viewed interval. It does not alter the freeze.
The result was 76 primary-only trades (PF 0.327), 42 after regime filtering
(PF 0.257), and 2 after regime plus meta filtering (PF 1.680, +0.153%). This
is not evidence of deployable profitability. The live process is a separate
forward paper observation with all thresholds frozen; its future results must
not be fed back into this experiment.
