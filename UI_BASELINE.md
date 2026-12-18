# XAI contextual navigation baseline · 94e0445

Local Flask, legacy login. Browser fixtures replace /api requests to avoid creating exports, storage objects or cache entries. Values are illustrative.

## Views and controls

- Login and shell — enter credentials, submit, see errors, sign out, collapse sidebar groups, dismiss notices.
- Dataset analysis — choose text/images, drop or browse CSV/JSON/TXT, select folder or ZIP, refresh, load or dismiss remembered dataset, select file/folder or telecom, inspect counts, summaries and plots, enlarge and close plots. Switch between analysis and per-sample views.
- Assistant — open, choose any of three suggested questions, type and send by button or Enter, scroll, close.
- Vision — select any image, preview, detect objects, choose detection index, patch/stride and IoU, explain detection, inspect saliency and automatic RustFS save confirmation. Explain whole image.
- Digits — choose digit ID, preview, explain evidence.
- Sentiment — slide or type index, inspect article and label, predict, compare scores and agreement, run occlusion, edit feature and sample counts, run LIME, inspect words, scores and tooltips. Review the confidence bar and compare VaR with and without evidence. Retry failed charts, uploads, chat, export and analysis requests. Sample loading triggers CSV export. Choose stock and window end, explain risk.
- Intrinsic panel in Vision, Digits and Sentiment — expand advanced controls, choose model, method, showcase, edit inputs and parameters, preview, explain, wait for polling, inspect summary and checks, open figures.
- Telecom — choose dataset, review overview KPIs and charts, select instance, analyse, request global overview, filter and select user, explain user, open and close plot lightbox.

## Browser requests

Paths below /api unless indicated. GET /, GET and POST /login (username, password), GET /logout at site root. Template CSS and scripts use v.

| Method | Path | Fields or query |
|---|---|---|
| GET | datasets, xai/models, xai/uc3/datasets | none |
| POST | upload-data | multipart file, data_type |
| POST | upload-image-dataset | multipart zip_file or files and paths |
| POST | select-dataset | filename, source, data_type, dataset_type |
| POST | data-statistics | user_id=admin |
| GET | plot-image/{plot_id} | — |
| POST | chat | question |
| GET | xai/uc1/images-from-current | filename |
| GET | xai/uc1/uploaded-image/{path}, xai/uc1/image/{path} | primary and fallback |
| POST | xai/uc1/predict | image_ref |
| POST | xai/uc1/saliency | image_ref, detection_index, patch_size, stride, iou_thres |
| GET | xai/persample/samples | n=500 |
| POST | xai/persample/export-csv | {} |
| POST | xai/uc2/predict | text |
| POST | xai/uc2/occlusion | text_ref, sample_index |
| POST | xai/uc2/lime | text_ref, sample_index, num_features, num_samples |
| GET | xai/uc3/datasets/{dataset}/instances | — |
| GET | xai/uc3/plot | ref |
| POST | xai/uc3/global, xai/uc3/instance, xai/uc3/ue | dataset_ref for global, instance_ref for instance and UE, plus ue_id for UE |
| GET | xai/intrinsic/status, xai/intrinsic/{model}/methods, xai/intrinsic/{model}/showcase | — |
| GET | xai/intrinsic/uc2/inputs | limit=500 |
| GET | xai/intrinsic/{model}/inputs/{kind}/{id}/png | — |
| POST | xai/intrinsic/{model}/{method} | schema params and optional input. Quick actions use empty params and input png_base64 (whole_image), id (class_evidence), ticker and optional end (explain_window) |
| GET | returned poll and figure URLs | as supplied |


## Screenshots

The browser fixtures use schematic bars and placeholder images to test routing. They do not represent measured results.

| View | Desktop 1440 | Phone 375 |
|---|---|---|
| Edge allocation-overview | [before](docs/ui/contextual/before/Edge%20allocation-overview-1440.jpg) | [before](docs/ui/contextual/before/Edge%20allocation-overview-375.jpg) |
| Images-overview | [before](docs/ui/contextual/before/Images-overview-1440.jpg) | [before](docs/ui/contextual/before/Images-overview-375.jpg) |
| MNIST-overview | [before](docs/ui/contextual/before/MNIST-overview-1440.jpg) | [before](docs/ui/contextual/before/MNIST-overview-375.jpg) |
| News-overview | [before](docs/ui/contextual/before/News-overview-1440.jpg) | [before](docs/ui/contextual/before/News-overview-375.jpg) |
| Plain-overview | [before](docs/ui/contextual/before/Plain-overview-1440.jpg) | [before](docs/ui/contextual/before/Plain-overview-375.jpg) |
| article | [before](docs/ui/contextual/before/article-1440.jpg) | [before](docs/ui/contextual/before/article-375.jpg) |
| chat | [before](docs/ui/contextual/before/chat-1440.jpg) | [before](docs/ui/contextual/before/chat-375.jpg) |
| digits | [before](docs/ui/contextual/before/digits-1440.jpg) | [before](docs/ui/contextual/before/digits-375.jpg) |
| login | [before](docs/ui/contextual/before/login-1440.jpg) | [before](docs/ui/contextual/before/login-375.jpg) |
| overview | [before](docs/ui/contextual/before/overview-1440.jpg) | [before](docs/ui/contextual/before/overview-375.jpg) |
| risk | [before](docs/ui/contextual/before/risk-1440.jpg) | [before](docs/ui/contextual/before/risk-375.jpg) |
| sentiment | [before](docs/ui/contextual/before/sentiment-1440.jpg) | [before](docs/ui/contextual/before/sentiment-375.jpg) |
| start | [before](docs/ui/contextual/before/start-1440.jpg) | [before](docs/ui/contextual/before/start-375.jpg) |
| telecom | [before](docs/ui/contextual/before/telecom-1440.jpg) | [before](docs/ui/contextual/before/telecom-375.jpg) |
| vision | [before](docs/ui/contextual/before/vision-1440.jpg) | [before](docs/ui/contextual/before/vision-375.jpg) |

## News tabs baseline · 1c85198

The existing action and endpoint inventories above still apply. News has Overview, Explore data and Explain prediction. The last view combines the article picker, prediction, LIME / occlusion comparison and BCPNN window controls. Reopening the view resets the article and exports again. Other dataset types keep their existing navigation.

| View | Desktop | Phone |
|---|---|---|
| News-overview | [1440](docs/ui/contextual/after/News-overview-1440.jpg) | [375](docs/ui/contextual/after/News-overview-375.jpg) |
| explore | [1440](docs/ui/contextual/after/explore-1440.jpg) | [375](docs/ui/contextual/after/explore-375.jpg) |
| compare | [1440](docs/ui/contextual/after/compare-1440.jpg) | [375](docs/ui/contextual/after/compare-375.jpg) |
| risk | [1440](docs/ui/contextual/after/risk-1440.jpg) | [375](docs/ui/contextual/after/risk-375.jpg) |
