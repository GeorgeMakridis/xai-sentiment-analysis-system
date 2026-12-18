# XAI dashboard UI review

The sidebar groups images, text and telecom. The article view links sample selection, metadata, FinBERT confidence, word explanations and intrinsic market risk. The sample’s asset and date remain editable in the risk controls. The comparison uses the model’s var95 and var95_no_evidence fields.

## Checks

Checked boxes describe observed UI behaviour in local Chrome at 1440 and 375 px. Login used the local legacy service. API responses were simulated, including storage acknowledgements, to avoid writing datasets or exports. The test article, scores and risk estimates are examples.

- [x] Sign in, open and close the assistant, send a suggested question, simulate an error and retry with the same payload.
- [x] Select each dataset group and switch between overview and per-sample views. Recover a failed chart after a simulated HTTP 502, enlarge it and dismiss it with Escape.
- [x] Vision picker offered 62 images plus its prompt. Select image 62, detect, pick a row, request saliency, display storage acknowledgement and invoke whole-image evidence.
- [x] Select MNIST, edit the digit, invoke evidence, expand and collapse advanced controls.
- [x] Select text, enter index 499, return to 0 by keyboard, load the article and automatic export, run prediction, occlusion and LIME, display eight ranked scores across the two cards.
- [x] Run the stock window explanation, inspect the two risk estimates and original summary. The sign of a word weight refers to the winning class. Negative targets reverse the tint direction, and neutral uses support versus opposition.
- [x] Telecom overview, dataset analysis, instance analysis, chart lightbox and close, served-user filter and user explanation.
- [x] Both JavaScript syntax checks, Docker rebuild and 11 unit tests passed after implementation commits. The browser reported no document overflow at either width.
- [ ] Real uploads, export, storage writes, live inference, figure downloads, model-specific advanced forms and service timing were not exercised end to end.
- [ ] Keycloak, failed login, sign-out, remembered dataset actions, every alternate picker value and a full accessibility audit remain unverified.

The baseline sentiment result includes the risk section. The additional risk capture shows that section in isolation. The screenshots use fixtures for UI testing, including placeholder image responses. No backend change is required for the comparison or retry.

## Changed files

- UI_BASELINE.md
- UI_CHANGES.md
- dashboard/static/css/dashboard.css
- dashboard/static/js/dashboard.js
- dashboard/static/js/per-sample.js
- dashboard/templates/index.html
- docs/ui/after/article-1440.jpg
- docs/ui/after/article-375.jpg
- docs/ui/after/chat-1440.jpg
- docs/ui/after/chat-375.jpg
- docs/ui/after/digits-1440.jpg
- docs/ui/after/digits-375.jpg
- docs/ui/after/login-1440.jpg
- docs/ui/after/login-375.jpg
- docs/ui/after/overview-1440.jpg
- docs/ui/after/overview-375.jpg
- docs/ui/after/risk-1440.jpg
- docs/ui/after/risk-375.jpg
- docs/ui/after/sentiment-1440.jpg
- docs/ui/after/sentiment-375.jpg
- docs/ui/after/start-1440.jpg
- docs/ui/after/start-375.jpg
- docs/ui/after/telecom-1440.jpg
- docs/ui/after/telecom-375.jpg
- docs/ui/after/vision-1440.jpg
- docs/ui/after/vision-375.jpg
- docs/ui/before/article-1440.jpg
- docs/ui/before/article-375.jpg
- docs/ui/before/chat-1440.jpg
- docs/ui/before/chat-375.jpg
- docs/ui/before/digits-1440.jpg
- docs/ui/before/digits-375.jpg
- docs/ui/before/login-1440.jpg
- docs/ui/before/login-375.jpg
- docs/ui/before/overview-1440.jpg
- docs/ui/before/overview-375.jpg
- docs/ui/before/sentiment-1440.jpg
- docs/ui/before/sentiment-375.jpg
- docs/ui/before/start-1440.jpg
- docs/ui/before/start-375.jpg
- docs/ui/before/telecom-1440.jpg
- docs/ui/before/telecom-375.jpg
- docs/ui/before/vision-1440.jpg
- docs/ui/before/vision-375.jpg

## Screenshots

| View | Desktop 1440 | Phone 375 |
|---|---|---|
| article | [before](docs/ui/before/article-1440.jpg) · [after](docs/ui/after/article-1440.jpg) | [before](docs/ui/before/article-375.jpg) · [after](docs/ui/after/article-375.jpg) |
| chat | [before](docs/ui/before/chat-1440.jpg) · [after](docs/ui/after/chat-1440.jpg) | [before](docs/ui/before/chat-375.jpg) · [after](docs/ui/after/chat-375.jpg) |
| digits | [before](docs/ui/before/digits-1440.jpg) · [after](docs/ui/after/digits-1440.jpg) | [before](docs/ui/before/digits-375.jpg) · [after](docs/ui/after/digits-375.jpg) |
| login | [before](docs/ui/before/login-1440.jpg) · [after](docs/ui/after/login-1440.jpg) | [before](docs/ui/before/login-375.jpg) · [after](docs/ui/after/login-375.jpg) |
| overview | [before](docs/ui/before/overview-1440.jpg) · [after](docs/ui/after/overview-1440.jpg) | [before](docs/ui/before/overview-375.jpg) · [after](docs/ui/after/overview-375.jpg) |
| risk | [before](docs/ui/before/sentiment-1440.jpg) · [after](docs/ui/after/risk-1440.jpg) | [before](docs/ui/before/sentiment-375.jpg) · [after](docs/ui/after/risk-375.jpg) |
| sentiment | [before](docs/ui/before/sentiment-1440.jpg) · [after](docs/ui/after/sentiment-1440.jpg) | [before](docs/ui/before/sentiment-375.jpg) · [after](docs/ui/after/sentiment-375.jpg) |
| start | [before](docs/ui/before/start-1440.jpg) · [after](docs/ui/after/start-1440.jpg) | [before](docs/ui/before/start-375.jpg) · [after](docs/ui/after/start-375.jpg) |
| telecom | [before](docs/ui/before/telecom-1440.jpg) · [after](docs/ui/after/telecom-1440.jpg) | [before](docs/ui/before/telecom-375.jpg) · [after](docs/ui/after/telecom-375.jpg) |
| vision | [before](docs/ui/before/vision-1440.jpg) · [after](docs/ui/after/vision-1440.jpg) | [before](docs/ui/before/vision-375.jpg) · [after](docs/ui/after/vision-375.jpg) |
