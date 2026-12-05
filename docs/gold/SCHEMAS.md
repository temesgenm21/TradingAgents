# Input and output contracts

## Canonical ticks

CSV columns: `timestamp,bid,ask`. Timestamps must include an offset. Source and units are explicit CLI arguments. Positive, finite prices and `ask >= bid` are required. HistData's separate no-header importer accepts its documented `DateTime,Bid,Ask,Volume` tick format and fixed UTC-5 clock.

## Snapshots

CSV columns: `date,cutoff,price,status,quote_time,source,quote,unit`.

The generated unit is `usd_per_gram`. `status` is `ok`, `missing` or `stale`. Only `ok` observations receive labels. `quote_time` cannot follow `cutoff`. Keep missing eligible rows in the table. Explicit holidays belong in the run configuration rather than silently filled prices.

## Evidence JSONL

One JSON object per line:

```json
{"source":"publisher","kind":"news","text":"A gold-market headline","url":"https://example.org/article","published_at":"2025-06-02T09:00:00Z","available_at":"2025-06-02T09:01:00Z","author":null}
```

Kinds: `price`, `macro`, `flows`, `news`, `social`. IDs are content-derived. Both publication and availability must precede the decision cutoff. Identical text is deduplicated. Future social engagement fields are not supplied to an agent. The selected canonical evidence is embedded in each report so narrative inputs can be inspected.

`available_at` is the earliest justified time that **this version** was accessible. Live collectors use their capture time. A historical archive can supply its recorded availability, with provenance. Publication timestamps alone cannot prove that an edited article's current text existed then.

## Numerical feature JSONL

```json
{"name":"macro_real_yield","value":1.75,"observation_date":"2025-05-30","available_at":"2025-05-30T20:30:00Z","source":"example-release-archive"}
```

Names must begin `macro_`, `flow_`, `news_` or `social_`. Store revisions as new records with their actual availability. The join selects the latest known observation and its latest known revision; a revision to an older month cannot replace a newer observation. Missing values stay missing. Release surprise features additionally require an archived pre-release expectation.

The sentiment command emits a JSON report with `features`, annotations and model provenance. Copy its feature objects into the feature JSONL when building a dataset, preserving reconstruction metadata. Prospective extraction uses completion time as feature availability. Explicit `--replay` reconstruction uses the historical cutoff and must be tracked separately because pretrained knowledge remains a confounder.

## Forecast records

Reports include the locked numeric curve, both gain-reference interpretations, break-even probability, explicit expected-gain model, purchasing arithmetic, policy threshold, agent reports/citations, provider/model, usage, evidence hash and manifest. Reports are create-only. Archive directories are ignored by Git.

`score` accepts CSV columns `date,model,gain,probability,outcome`. It rejects mismatched dates/thresholds/labels and duplicate rows; this supports independently frozen prediction archives under the same metric contract.
