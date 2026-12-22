# Gates: Windows quant research

OWNS: **

Scope: Install dependencies, download two years of candles, compare purged walk-forward models, and run a virtual FreqAI trader.

- [x] G1: Real historical candles exceed 10 MB and cover every requested pair and timeframe.
  CHECK: .venv\Scripts\python.exe verify.py data
  EXPECT: DATA_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=1ce1c1644bb77d5f6f37d30beecce1da53ba9e8bb20acbd595d0ae209380a09f; exit=0; EXPECT=matched; output-sha256=fe3ced3769da5aa55c826d82b6effd35923be932a79c3ff2193e9d819c6f8acc; output-bytes=103; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries
- [x] G2: Both trained models have readable saved weights.
  CHECK: .venv\Scripts\python.exe verify.py models
  EXPECT: MODELS_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=90676d51bf2020b287c2c4027241bacb6db10c410d48fb9e6def52a9ad418aef; exit=0; EXPECT=matched; output-sha256=8274301b357b55a6f67481ee6dfb8508551592673bd7509af9bdcb1d065d4e80; output-bytes=62; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries
- [x] G3: Retrospective walk-forward results contain all five requested metrics for both models, recomputed with costs.
  CHECK: .venv\Scripts\python.exe verify.py backtest
  EXPECT: BACKTEST_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=8dffd0a201d7e6a264f535745a7354d746b67916facf25b8144ea389d17fbb1a; exit=0; EXPECT=matched; output-sha256=7156d8a59bd57a2fa7a74cdfa3d15d0a347030d99c7daac79a66c07cf7be24a8; output-bytes=292; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries
- [x] G4: Dry-run process is alive, reports a heartbeat and has no traceback.
  CHECK: .venv\Scripts\python.exe verify.py live
  EXPECT: LIVE_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=aa974574c0f3420c4ed62d3b6e362a45a99f94f26a0b7d68f7e8a113436075fc; exit=0; EXPECT=matched; output-sha256=cb5570c86344c95bf4854b359eef455ced79555bc61a66f2f627191e6b331620; output-bytes=671; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries
- [x] G5: Dependencies import and all Python files compile; causality tests pass.
  CHECK: .venv\Scripts\python.exe verify.py code
  EXPECT: CODE_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=238bba7948fcb84f3736842f48a087c612ad84ebf702cb7250b4f24dc60876d1; exit=0; EXPECT=matched; output-sha256=34da90e77acbaf10be385635f321635c7519abea0c06369d7d318a9bf184f823; output-bytes=703; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries
- [x] G6: The actual status.bat reports a healthy process in under one second.
  CHECK: .venv\Scripts\python.exe verify.py status
  EXPECT: STATUS_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=002eaced887f9c38e18168677d264f31568f9ad5ffc83cd2666063b89433a27e; exit=0; EXPECT=matched; output-sha256=3dcaf7326818839b7ff5161b18e364df1eb67c25365646b87b7e8fdc7a4b8cf4; output-bytes=25; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=02bbbc46bdc1/13 entries

- [ ] G7: Both refreshed models produce 30–80 holdout trades and Profit Factor above 1.15.
  CHECK: .venv\Scripts\python.exe verify.py frequency
  EXPECT: FREQUENCY_OK
  EVIDENCE: pending

- [ ] G8: The restarted dry-run uses the development-selected experimental candidate and its refreshed threshold/stop.
  CHECK: .venv\Scripts\python.exe verify.py winner
  EXPECT: WINNER_OK
  EVIDENCE: pending

- [ ] G9: GitHub repository is private, local identity is configured, excluded files are untracked, and HEAD is pushed.
  CHECK: .venv\Scripts\python.exe verify.py repository
  EXPECT: REPOSITORY_OK
  EVIDENCE: pending
