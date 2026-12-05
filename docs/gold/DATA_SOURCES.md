# Data sourcing

Reviewed against primary provider documentation on 2026-12-05. Access conditions can change. Start with prices and official macro data; add other families only when their timestamps and incremental value are measurable.

| Data need | Recommended source | Free access? | Implementation status |
|---|---|---|---|
| Historical XAU/USD quotes | HistData tick exports | Free downloads; audit coverage and gaps | Tick CSV importer implemented |
| Alternative historical quotes | Dukascopy exports | Access route matters; S3 is Requester Pays | Canonical CSV import; no unverified binary decoder |
| Stable live spot snapshots | Selected professional XAU/USD feed; evaluate LSEG or a provider with suitable tick coverage | Usually paid for reliable licensed production service | Provider choice and live scheduler pending; canonical quote contract ready |
| Rates, real yields, dollar proxies, CPI, employment | FRED/ALFRED and original release agencies | Free API key; series rights still apply | Explicit-vintage collector and as-of feature join implemented |
| Fed releases and speeches | Federal Reserve RSS | Public feeds | RSS collector implemented |
| Positioning | CFTC gold COT | Public historical reports | Canonical feature/evidence import; dedicated normalizer pending |
| ETF flows and gold demand | World Gold Council | Public material; download/account and reuse conditions vary | Canonical import; dedicated normalizer pending |
| News discovery | GDELT; official releases | Open discovery metadata | Recent DOC collector implemented; historical bulk ingestion pending |
| Gold-specific journalism | Kitco and other selected bullion-market publishers | Reading a page does not imply free bulk/API rights | Permitted RSS or licensed/exported evidence; no paywall bypass |
| X gold sentiment | Official X API | Paid usage-based access | Optional bounded recent-search collector implemented |
| Reddit gold discussions | Approved Reddit Data API | Business use requires permission/agreement | Optional OAuth listing collector implemented |

## Spot prices first

[HistData's FAQ](https://www.histdata.com/f-a-q/) lists XAU/USD, tick and M1 formats, and a fixed EST clock without daylight saving changes. Use tick bid/ask quotes to construct the cutoff snapshot. Check the archive's gap information and independently compare a sample with a second provider. Its quote stream is a provider-specific price reference, not a universal consolidated spot tape.

[Dukascopy's data-export documentation](https://wiki.dukascopy.com/en/development/data-export/) describes newer daily data and legacy formats, including S3 Requester Pays. Do not assume every access route is free or that FX and gold binary price scales are identical. For a paid historical candidate, investigate [LSEG Tick History](https://www.lseg.com/en/data-analytics/market-data/data-feeds/tick-history) against the exact XAU/USD instrument, timestamps and license needed. Request sample data before subscribing.

A minute bar labeled 11:00 may contain trades after 11:00. Its close cannot be used for the 11:00 snapshot. A futures continuous contract such as GC is a different instrument; rolling-futures jumps must not become spot labels.

[Twelve Data lists XAU/USD](https://twelvedata.com/exchanges/commodity?group=reference) as another API candidate. Its [historical-data guide](https://support.twelvedata.com/en/articles/5214728-getting-historical-data) explains date-range queries. Check `earliest_timestamp` for the exact instrument and interval, as well as quote/bar semantics and plan access. Advertised daily history is not proof of adequate intraday history. A dedicated connector is not included yet.

## Macro availability, not observation dates

[ALFRED vintage queries](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) reconstruct values known in a historical period. Candidate series include real and nominal yields, broad dollar indices, CPI and employment. The collector requires an explicit vintage and conservatively delays it by two calendar days because vintage dates alone do not establish intraday availability. It supports pagination. Run multiple historical vintages to build a useful feature archive; one contemporary download cannot substitute for them.

Use [Federal Reserve RSS](https://www.federalreserve.gov/feeds/feeds.htm) for official statements. [CFTC COT](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm) describes Tuesday positions, normally published later in the week. Use actual publication dates, including holiday delays. [WGC ETF data](https://www.gold.org/goldhub/data/gold-etfs-holdings-and-flows) also needs release-aware timestamps. Historical consensus expectations and surprise data need a genuine as-of archive; ordinary final-value economic calendars are insufficient.

[Trading Economics' calendar API](https://tradingeconomics.com/api/calendar.aspx) documents point-in-time data and consensus figures. It is a candidate for a later calendar connector; verify plan entitlement and whether the returned historical consensus was known before the exact 11:00 UTC cutoff.

## News and social collection

[GDELT DOC](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/) is useful for recent article discovery. Its discovery timestamp is labeled as such; a title is not an article's full text. The rolling search API is not a complete multi-year replay archive. Older research needs bulk archives or licensed historical news, for example [LSEG machine-readable news](https://www.lseg.com/en/data-analytics/financial-news-service/machine-readable-news).

[RavenPack News Analytics](https://www.ravenpack.com/products/edge/data/news-analytics) is another commercial historical/news feature candidate. Verify gold coverage, first-seen timestamps, historical revisions and rights to underlying text separately from derived sentiment scores. It is not connected by this initial implementation.

[X pricing](https://docs.x.com/x-api/getting-started/pricing) is usage-based. The collector calls [recent search](https://docs.x.com/x-api/posts/search-recent-posts) with an explicit bearer token, at most 100 posts per invocation; it is not a historical full-archive downloader. Queries focus on XAUUSD, bullion and gold prices.

[Reddit's data-access guidance](https://support.reddithelp.com/hc/en-us/articles/14945211791892-Developer-Platform-Accessing-Reddit-Data) distinguishes approved API access, commercial agreements and research access. Obtain the appropriate permission for this business application and any downstream model use. The connector requires an approved OAuth token and identifiable user agent; it does not fall back to anonymous scraping. One bounded listing is a sample, not complete community history.

All collectors record the current capture time. Downloading an old post today does not make that exact version available to an earlier replay. Use a genuine historical archive with justified availability timestamps; never backdate capture times just to populate a backtest. Local archives may contain licensed/user content and are ignored by Git.

```bash
python -m tradingagents.gold.cli collect gdelt --out gold-data/news-capture.jsonl
python -m tradingagents.gold.cli collect fred --series DFII10 --vintage 2024-01-15 --out gold-data/real-yield-vintage.jsonl
python -m tradingagents.gold.cli collect x --out gold-data/x-capture.jsonl
python -m tradingagents.gold.cli collect reddit --subreddit Gold --out gold-data/reddit-capture.jsonl
```

These commands are opt-in; configuring a key does not start collection. They preserve canonical evidence/feature records, not complete provider-response backups. No subscription has been purchased and no collector is scheduled by this repository.
