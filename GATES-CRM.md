# Gates: local paper bot CRM

OWNS: crm/**, crm_server.py, configure_crm.py, test_crm.py, start-crm.bat, start_dryrun.py, .gitignore, README.md, GATES-CRM.md

Scope: Public main branch, authenticated loopback Freqtrade API, read-only dashboard with real trading and model data, preserved paper models.

- [x] G1: API adapter correctness and credential isolation
  CHECK: .\.venv\Scripts\python.exe test_crm.py
  EXPECT: CRM_TESTS_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=02e1e3264dde5e356090a0367dabfe6deae4a20c1176c26ee387d5f2ba3615c0; exit=0; EXPECT=matched; output-sha256=53392389860825fe7d7c98ce2ea4f4baeadb801c1ddae8b4e68797317657d140; output-bytes=14; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=037bf99d1551/13 entries
- [x] G2: Production frontend builds
  CHECK: npm run build --prefix crm
  EXPECT: built in
  EVIDENCE: automatic-evidence=v1; definition-sha256=cc3f7e3fb55151163ee0e429cd3ce0941f3da965fe98d6f04b246257c2bf74bb; exit=0; EXPECT=matched; output-sha256=353232a46f44c4bb8c4825e4a0e73011e4162c62c504169d3d64ac0687792dcd; output-bytes=12702; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=037bf99d1551/13 entries
- [x] G3: Running UI, authenticated bot API, five model exports and public GitHub main
  CHECK: .\.venv\Scripts\python.exe test_crm.py live
  EXPECT: CRM_LIVE_OK
  EVIDENCE: automatic-evidence=v1; definition-sha256=efe41addccf8b09ce62571ca28c4c2280de54101582e06215270615f4c2f4a47; exit=0; EXPECT=matched; output-sha256=2fb89b748d7c6b0343672a636ac261e57ae86e5c06d03f2dbc5462efe6ce0ee0; output-bytes=27; shell=C:\Windows\system32\cmd.exe; cwd=C:\quant-lab; path=037bf99d1551/13 entries
- [x] G4: Browser renders actual balances, model table and chart without console errors
  EVIDENCE: Browser tab tab_5a5796ca-27b9-40ec-ade7-ab6cbcfe377a at http://127.0.0.1:3000 rendered 10,000.00 USDT, five model rows, equity and candle canvases. Journal tab clicked successfully; browser console error list empty. Screenshot captured 2026-12-22.
