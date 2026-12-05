# Gold-specific architecture

```mermaid
flowchart TD
    A[Spot quotes and timestamped source archives] --> B[14:00 snapshots and as-of evidence]
    B --> C[Past-only features and numerical probability models]
    B --> D[Gold price analyst]
    B --> E[USD, rates and Fed analyst]
    B --> F[Gold flows and positioning analyst]
    B --> G[Gold news and events analyst]
    B --> H[Optional social sentiment analyst]
    C --> I[Locked probability curve and purchasing arithmetic]
    D --> J[Evidence reviewer]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J
    J --> K[Purchase adviser]
    I --> K
    K --> L[Human decision about a new lot]
```

The five analysts run independently in a LangGraph fan-out. They share the same cutoff, price calculation and evidence contract. The reviewer sees their reports and resolves contradictions once; the adviser explains probabilities, premium recovery and cash needs. There is no unbounded bull/bear debate. Missing source families are recorded as unavailable, rather than filled with model memory.

The numerical forecast is computed before collaboration. LLM output has a strict schema with source IDs, claims, direction and uncertainty. Reports containing unknown citations or extra probability fields are rejected. Source text is untrusted input. No browser, order-execution or shell tools are attached to the graph. OpenRouter and Codex subscription providers implement the same small `invoke(instructions, prompt)` interface.

## Which components own which decisions?

| Component | Owns | Does not own |
|---|---|---|
| Data and label code | Clock conversion, snapshot selection, missingness, D..D+29 labels | A preferred market story |
| Numerical models | Gain probabilities, calibration, full-distribution empirical gain estimate | Source credibility judgments |
| Price analyst | Gold trend and volatility interpretation | Invented intraday highs or labels |
| Macro analyst | USD, real yields, Fed, inflation and employment evidence | Future releases or today's revised history in replay |
| Flows analyst | ETF flows, CFTC positioning, physical and central-bank demand | Treating Tuesday positioning as public on Tuesday |
| News analyst | Gold-relevant event evidence and scenarios | Generic corporate filings or equity fundamentals |
| Optional sentiment analyst | Gold-metal narratives, source bias and disagreement | A calibrated probability from subjective confidence |
| Reviewer | Contradictions, missing evidence and unsupported claims | Overriding numerical probabilities |
| Purchase adviser | Explain a new purchase, supplier premium and uncertainty | Selling or reversing a delivered lot |
| Human | Whether, when and how much to acquire | — |

Code calculates the policy recommendation only when a probability threshold is supplied. Otherwise it returns REVIEW. Agent narratives can identify concerns for the human, but cannot secretly change the configured rule or numerical output.

## Social evidence can affect a model, after testing

The optional sentiment extractor classifies approved X/Reddit text for relevance to the metal price, expressed direction and promotional content. It caps posts per author, deduplicates text, discards future engagement metrics and computes 1/3/7-day sentiment, disagreement, post-count and author-count features. Those features are candidates for the combined numerical model. Missing coverage is missing, not neutral.

A social narrative alone does not change a probability. Train and compare `combined` with `no_social` on the same dates to establish incremental value. The text classifier is not a reliable bot detector; coordinated accounts and source-selection bias require audit. Gold-specific media can enter the news archive through permitted RSS or licensed exports; original publisher timestamps and revisions matter.

## Existing lots

`Lot` retains purchase and delivery dates, B, premium, quantity and costs. Observations can only raise its recorded peak within the original buying-date window. A fall cannot remove an earned uplift. There is no reset to another 30 days and no sell method. Modeled final receipts apply the uplift to the whole quantity.

The initial CLI forecasts **new** buying-date windows. It does not yet estimate conditional remaining-window probabilities for an existing lot, persist an operational portfolio ledger, or model a delivery-date window if delivery differs from purchase. Those additions must retain each original deadline. The class exposes both dates to keep that distinction visible.

## Replay and modes

`numeric`, `single`, `multi`, `no_review`, `no_news`, and `no_social` select explanation architectures. Every run saves the selected evidence and its hash, provider/model identity, usage and latency. A single analyst gets the same eligible evidence as the full graph. Removing news/social from the agent graph does not automatically remove corresponding numerical features: use `--feature-set no_news` or `no_social` for that distinct experiment.

There is no cross-run conversational memory. If memory is introduced later, only notes written before the decision cutoff may be retrieved. Archived evidence cannot erase knowledge encoded in a pretrained LLM; historical LLM comparisons must be confirmed with prospective forecasts.
