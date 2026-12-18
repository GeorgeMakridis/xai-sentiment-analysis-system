# Contextual XAI dashboard review

Base commit 94e0445 on ui/xai-dashboard-polish. The browser uses the existing dataset detector to select a heading, charts and explanation panel. Overview prioritises two available charts. Explore data reuses the same chart elements and offers only populated topics, with a picker for individual charts. Dataset details retains the technical statistics.

| Data | Overview priorities | Further exploration |
|---|---|---|
| News | Sentiment distribution, sentiment by asset | Language, sentiment and data quality |
| Unlabelled text | Keywords and text length | Only charts supported by the columns |
| Vision | Class distribution and image samples | Dataset quality, visual similarity and object annotations |
| MNIST | Class distribution and image samples | Dataset quality and visual similarity |
| Telecom | Allocation KPIs and both baselines | Nearest server and greedy allocation separately |

If a preferred plot is absent, the next available chart fills its place. The backend still computes and stores its usual outputs. No backend change is required for visibility. A future reduction in generation cost would need a separate server-side change. New model-specific chart types need a category in the routing table.

## Feature checks

The checks below use local Flask and Chrome with synthetic API responses. They verify the interface and request flow. The original backend and model results are outside the scope of these fixtures.

- [x] Sign in locally, open and close the assistant, send a suggestion and retry the same request after a simulated failure.
- [x] Select text, plain text, image folder, MNIST and telecom datasets. Check headings, overview, technical details and dataset changes.
- [x] Inject unrelated plots. Show six matching news plots, two plain-text plots, no image plots in text, no sentiment plots in vision and no object annotations in MNIST.
- [x] Choose categories, isolate one chart, return to Overview and switch datasets. Check that older sentiment KPIs disappear.
- [x] Retry a simulated plot-image 502, open the chart and close it with Escape.
- [x] Select the 62nd image, request detection, select a row, request saliency, display simulated storage confirmation and invoke whole-image evidence.
- [x] Change digit ID, invoke evidence and toggle the advanced BCPNN panel.
- [x] Select article 500, verify the last boundary, navigate with previous and next, set the zero-based index and use the slider. Run prediction, LIME and occlusion. Compare both sets of signed word scores without another model run. Display the separate risk window and two VaR values.
- [x] Open both telecom baselines, request overview and instance analysis, open and close a chart, filter users and request an explanation.
- [x] Check viewport width on desktop and phone. Run the three plot-routing tests, syntax checks, Docker rebuild and 11 existing Python tests.
- [ ] Real uploads, CSV writes, RustFS saves, external model calls, authentication providers, advanced method permutations, downloads and an exhaustive accessibility audit remain unverified. No data updater or training job was run.

The new Explore and Compare views link to the previous combined displays for comparison. The older review is retained in the base branch.

## Changed files

- UI_BASELINE.md
- UI_CHANGES.md
- dashboard/static/css/dashboard.css
- dashboard/static/js/dashboard.js
- dashboard/static/js/per-sample.js
- dashboard/static/js/plot-routing.js
- dashboard/templates/index.html
- docs/ui/contextual/after/Edge allocation-overview-1440.jpg
- docs/ui/contextual/after/Edge allocation-overview-375.jpg
- docs/ui/contextual/after/Images-overview-1440.jpg
- docs/ui/contextual/after/Images-overview-375.jpg
- docs/ui/contextual/after/MNIST-overview-1440.jpg
- docs/ui/contextual/after/MNIST-overview-375.jpg
- docs/ui/contextual/after/News-overview-1440.jpg
- docs/ui/contextual/after/News-overview-375.jpg
- docs/ui/contextual/after/Plain-overview-1440.jpg
- docs/ui/contextual/after/Plain-overview-375.jpg
- docs/ui/contextual/after/article-1440.jpg
- docs/ui/contextual/after/article-375.jpg
- docs/ui/contextual/after/chat-1440.jpg
- docs/ui/contextual/after/chat-375.jpg
- docs/ui/contextual/after/compare-1440.jpg
- docs/ui/contextual/after/compare-375.jpg
- docs/ui/contextual/after/digits-1440.jpg
- docs/ui/contextual/after/digits-375.jpg
- docs/ui/contextual/after/explore-1440.jpg
- docs/ui/contextual/after/explore-375.jpg
- docs/ui/contextual/after/language-1440.jpg
- docs/ui/contextual/after/language-375.jpg
- docs/ui/contextual/after/login-1440.jpg
- docs/ui/contextual/after/login-375.jpg
- docs/ui/contextual/after/overview-1440.jpg
- docs/ui/contextual/after/overview-375.jpg
- docs/ui/contextual/after/risk-1440.jpg
- docs/ui/contextual/after/risk-375.jpg
- docs/ui/contextual/after/sentiment-1440.jpg
- docs/ui/contextual/after/sentiment-375.jpg
- docs/ui/contextual/after/start-1440.jpg
- docs/ui/contextual/after/start-375.jpg
- docs/ui/contextual/after/telecom-1440.jpg
- docs/ui/contextual/after/telecom-375.jpg
- docs/ui/contextual/after/vision-1440.jpg
- docs/ui/contextual/after/vision-375.jpg
- docs/ui/contextual/before/Edge allocation-overview-1440.jpg
- docs/ui/contextual/before/Edge allocation-overview-375.jpg
- docs/ui/contextual/before/Images-overview-1440.jpg
- docs/ui/contextual/before/Images-overview-375.jpg
- docs/ui/contextual/before/MNIST-overview-1440.jpg
- docs/ui/contextual/before/MNIST-overview-375.jpg
- docs/ui/contextual/before/News-overview-1440.jpg
- docs/ui/contextual/before/News-overview-375.jpg
- docs/ui/contextual/before/Plain-overview-1440.jpg
- docs/ui/contextual/before/Plain-overview-375.jpg
- docs/ui/contextual/before/article-1440.jpg
- docs/ui/contextual/before/article-375.jpg
- docs/ui/contextual/before/chat-1440.jpg
- docs/ui/contextual/before/chat-375.jpg
- docs/ui/contextual/before/digits-1440.jpg
- docs/ui/contextual/before/digits-375.jpg
- docs/ui/contextual/before/login-1440.jpg
- docs/ui/contextual/before/login-375.jpg
- docs/ui/contextual/before/overview-1440.jpg
- docs/ui/contextual/before/overview-375.jpg
- docs/ui/contextual/before/risk-1440.jpg
- docs/ui/contextual/before/risk-375.jpg
- docs/ui/contextual/before/sentiment-1440.jpg
- docs/ui/contextual/before/sentiment-375.jpg
- docs/ui/contextual/before/start-1440.jpg
- docs/ui/contextual/before/start-375.jpg
- docs/ui/contextual/before/telecom-1440.jpg
- docs/ui/contextual/before/telecom-375.jpg
- docs/ui/contextual/before/vision-1440.jpg
- docs/ui/contextual/before/vision-375.jpg
- tests/plot-routing.test.cjs

## Screenshots

The browser fixtures use schematic bars and placeholder images to test routing. They do not represent measured results.

| View | Desktop 1440 | Phone 375 |
|---|---|---|
| Edge allocation-overview | [before](docs/ui/contextual/before/Edge%20allocation-overview-1440.jpg) · [after](docs/ui/contextual/after/Edge%20allocation-overview-1440.jpg) | [before](docs/ui/contextual/before/Edge%20allocation-overview-375.jpg) · [after](docs/ui/contextual/after/Edge%20allocation-overview-375.jpg) |
| Images-overview | [before](docs/ui/contextual/before/Images-overview-1440.jpg) · [after](docs/ui/contextual/after/Images-overview-1440.jpg) | [before](docs/ui/contextual/before/Images-overview-375.jpg) · [after](docs/ui/contextual/after/Images-overview-375.jpg) |
| MNIST-overview | [before](docs/ui/contextual/before/MNIST-overview-1440.jpg) · [after](docs/ui/contextual/after/MNIST-overview-1440.jpg) | [before](docs/ui/contextual/before/MNIST-overview-375.jpg) · [after](docs/ui/contextual/after/MNIST-overview-375.jpg) |
| News-overview | [before](docs/ui/contextual/before/News-overview-1440.jpg) · [after](docs/ui/contextual/after/News-overview-1440.jpg) | [before](docs/ui/contextual/before/News-overview-375.jpg) · [after](docs/ui/contextual/after/News-overview-375.jpg) |
| Plain-overview | [before](docs/ui/contextual/before/Plain-overview-1440.jpg) · [after](docs/ui/contextual/after/Plain-overview-1440.jpg) | [before](docs/ui/contextual/before/Plain-overview-375.jpg) · [after](docs/ui/contextual/after/Plain-overview-375.jpg) |
| article | [before](docs/ui/contextual/before/article-1440.jpg) · [after](docs/ui/contextual/after/article-1440.jpg) | [before](docs/ui/contextual/before/article-375.jpg) · [after](docs/ui/contextual/after/article-375.jpg) |
| chat | [before](docs/ui/contextual/before/chat-1440.jpg) · [after](docs/ui/contextual/after/chat-1440.jpg) | [before](docs/ui/contextual/before/chat-375.jpg) · [after](docs/ui/contextual/after/chat-375.jpg) |
| compare | [before](docs/ui/contextual/before/sentiment-1440.jpg) · [after](docs/ui/contextual/after/compare-1440.jpg) | [before](docs/ui/contextual/before/sentiment-375.jpg) · [after](docs/ui/contextual/after/compare-375.jpg) |
| digits | [before](docs/ui/contextual/before/digits-1440.jpg) · [after](docs/ui/contextual/after/digits-1440.jpg) | [before](docs/ui/contextual/before/digits-375.jpg) · [after](docs/ui/contextual/after/digits-375.jpg) |
| explore | [before](docs/ui/contextual/before/News-overview-1440.jpg) · [after](docs/ui/contextual/after/explore-1440.jpg) | [before](docs/ui/contextual/before/News-overview-375.jpg) · [after](docs/ui/contextual/after/explore-375.jpg) |
| language | [before](docs/ui/contextual/before/News-overview-1440.jpg) · [after](docs/ui/contextual/after/language-1440.jpg) | [before](docs/ui/contextual/before/News-overview-375.jpg) · [after](docs/ui/contextual/after/language-375.jpg) |
| login | [before](docs/ui/contextual/before/login-1440.jpg) · [after](docs/ui/contextual/after/login-1440.jpg) | [before](docs/ui/contextual/before/login-375.jpg) · [after](docs/ui/contextual/after/login-375.jpg) |
| overview | [before](docs/ui/contextual/before/overview-1440.jpg) · [after](docs/ui/contextual/after/overview-1440.jpg) | [before](docs/ui/contextual/before/overview-375.jpg) · [after](docs/ui/contextual/after/overview-375.jpg) |
| risk | [before](docs/ui/contextual/before/risk-1440.jpg) · [after](docs/ui/contextual/after/risk-1440.jpg) | [before](docs/ui/contextual/before/risk-375.jpg) · [after](docs/ui/contextual/after/risk-375.jpg) |
| sentiment | [before](docs/ui/contextual/before/sentiment-1440.jpg) · [after](docs/ui/contextual/after/sentiment-1440.jpg) | [before](docs/ui/contextual/before/sentiment-375.jpg) · [after](docs/ui/contextual/after/sentiment-375.jpg) |
| start | [before](docs/ui/contextual/before/start-1440.jpg) · [after](docs/ui/contextual/after/start-1440.jpg) | [before](docs/ui/contextual/before/start-375.jpg) · [after](docs/ui/contextual/after/start-375.jpg) |
| telecom | [before](docs/ui/contextual/before/telecom-1440.jpg) · [after](docs/ui/contextual/after/telecom-1440.jpg) | [before](docs/ui/contextual/before/telecom-375.jpg) · [after](docs/ui/contextual/after/telecom-375.jpg) |
| vision | [before](docs/ui/contextual/before/vision-1440.jpg) · [after](docs/ui/contextual/after/vision-1440.jpg) | [before](docs/ui/contextual/before/vision-375.jpg) · [after](docs/ui/contextual/after/vision-375.jpg) |

## Separate sentiment and risk tabs · 18 Dec 2026

The news workspace has Overview, Explore data, Explain sentiment and Explain market risk. The two explanations share an article picker. An article change clears its previous predictions and risk results. Opening risk first skips the CSV export. Reopening sentiment for the same selection reuses the export. Other use cases retain Explain prediction.

### Local verification

- [x] Both changed scripts pass Node syntax checks. Five Node tests cover plot filtering, navigation, export reuse, unsupported stocks and date limits. All 11 Flask proxy tests pass in the isolated dashboard build.
- [x] The preview reads the six saved charts from 4 Dec 2026 and 500 matching headlines from the 24,030-article news dataset. The test fixture obtains dates from the original JSON and checks the text and scores against the existing export.
- [x] ACN, article 3 (index 2), 1 Feb 2025. The dashboard exported the sample CSV to temporary memory-backed storage. FinBERT returned neutral at 88.6%. The XAI service handlers returned 10 LIME and 12 occlusion word scores. Stored scores matched both responses.
- [x] The isolated BCPNN service used a read-only model mount and a separate RAM cache. The dashboard received HTTP 202, polled until HTTP 200 and returned a 31 Jan 2025 window end and a 3 Feb forecast. The 95% VaR was 2.2% with evidence and 2.9% without. The evidence, forecast and receptive field figures all returned valid PNGs.
- [x] The unsupported WTW ticker requires an explicit choice. The date control reports unavailable dates and adjusts dates beyond market coverage. Changing inputs invalidates previous results.

### Scope and remaining integration work

The test used the dashboard Flask test client, the local FinBERT service and the real XAI handlers with an in-memory object store. No shared RustFS writes, chat indexing, live sign-in, plot regeneration or production deployment were exercised. Existing services and their persistent caches were left in place. The normal JSON loader in `xai_service/app.py` drops the date before the samples endpoint reads it. Preserve the original date in a separately reviewed backend change to enable automatic article-date selection there. Until then, the UI labels its fallback date and lets users change it.

### Four-tab browser checks

Headless Chrome completed the protected workflow twice at each width without script errors or page overflow. On each pass, risk opened on WTW with the run action disabled. Choosing ACN populated the ticker and date. Switching back through Overview retained both sets of results with just one export. Moving to the next article removed the old risk output. The earlier [baseline](UI_BASELINE.md) links the combined view.

| View | Desktop | Phone |
|---|---|---|
| overview | [1440](docs/ui/news-tabs/overview-1440.jpg) | [375](docs/ui/news-tabs/overview-375.jpg) |
| explore | [1440](docs/ui/news-tabs/explore-1440.jpg) | [375](docs/ui/news-tabs/explore-375.jpg) |
| sentiment | [1440](docs/ui/news-tabs/sentiment-1440.jpg) | [375](docs/ui/news-tabs/sentiment-375.jpg) |
| risk | [1440](docs/ui/news-tabs/risk-1440.jpg) | [375](docs/ui/news-tabs/risk-375.jpg) |

Desktop result details include [word rankings](docs/ui/news-tabs/sentiment-results.jpg) and [risk figures](docs/ui/news-tabs/risk-results.jpg).
