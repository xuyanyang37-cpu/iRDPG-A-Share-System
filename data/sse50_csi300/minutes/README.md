# iRDPG A-share 60-minute panel v1 (SSE50 + CSI300, qfq)

- Universe: 291 symbols (current SSE50 + CSI300 constituents union), same set as daily `data-v1`.
- Period: 60-minute bars; adjust: qfq (forward-adjusted).
- Source: Sina `stock_zh_a_hist_min_sina` via AkShare.
- Total bars: 567458; features per bar: 7 (ret1, ret5, intrabar, bar_range, ma5_gap, ma20_gap, volume_ratio).
- Overall range: 2024-11-08 14:00:00 ~ 2026-12-25 15:00:00.
- Per-symbol: 285 symbols at the 1970-bar source cap; 6 later listings carry fewer bars with their true listing-start recorded in `minute_manifest.json`.
- Volume unit: shares; amount unit: CNY (cross-checked against the daily panel, rounding only).

## Archive (split into two <25MB chunks)
- `minutes_60min_qfq_v1.tar.gz.part_00` (20 MB) and `minutes_60min_qfq_v1.tar.gz.part_01` (13 MB).
- Reassemble before extracting:

```bash
cat minutes_60min_qfq_v1.tar.gz.part_00 minutes_60min_qfq_v1.tar.gz.part_01 > minutes_60min_qfq_v1.tar.gz
```

- Reassembled archive sha256: `e2589f5ab7ea474f06e2d33690f23de71e609a324e7591281a2b2373b2c03bd8`
- Archive contents: 291 `<symbol>_60min.npz` + `minute_manifest.json` + `SHA256SUMS.txt` + `RELEASE_NOTES.md`.
- Per-file hashes: extract the archive, then verify with `sha256sum --check SHA256SUMS.txt`.

## Known limitations
- Free minute history is range-limited (~2 years for 60m); the 2020-2026 long window exists only in the daily panel `data-v1`. This minute set is reserved for intraday / multi-timeframe experiments and is NOT part of the current daily OOS comparison.
- The minute feed does not provide suspension / limit-up-down lock masks; these must be derived separately before any intraday environment uses them.
- Universe is today's index constituents backfilled historically: survivorship / look-ahead bias applies, same as the daily panel.
- No missing bars are fabricated; per-symbol actual range is in `minute_manifest.json`.
