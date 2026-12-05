# Initial validation

Local verification on 2026-12-05, Python 3.13:

- `python -m pytest gold_tests -q`: **39 passed**. Network access is blocked by the test fixtures. One local joblib warning reported unavailable physical-core detection and fallback to logical cores; tests completed successfully.
- `ruff check tradingagents/gold gold_tests`: passed.
- Business arithmetic smoke test: passed.
- Synthetic CLI demo: completed, comparing four numerical models on nine common decision dates. These are plumbing checks, not market-performance results.
- CLI replay: verified D..D+29, an exact custom $3.17 threshold, break-even at premium plus expenses, and exclusion of immature training labels.
- OpenRouter: provider routing and response normalization tested with a fake transport. No API key was available for authenticated live inference.
- Codex subscription: the supplied existing login successfully retrieved its live account model catalog. Inference smoke requests through the new adapter failed to complete because of local network/connection timeouts. Payload construction, OAuth-header use, SSE completion/error handling, deadline checks and credential redaction passed offline tests. **Live subscription inference remains unverified.**

No real gold-history backtest has been run. Source collectors have fixture-based normalization tests; access to every live data service has not been established. No automation or production forecast service was started.

The full upstream stock-trading test suite was not run: the change uses a separate gold package and minimal dependency installation. A dedicated gold CI workflow is included for Python 3.11 and 3.13; consult the fork's Actions results before treating those environments as verified.
