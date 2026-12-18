/* EXTRA-BRAIN XAI dashboard: per-sample.js (moved out of index.html) */
        // ═══════════════════════════════════════════════════════════════
        // Per-Sample XAI JavaScript (uses uploadedData from main dashboard script below)
        // ═══════════════════════════════════════════════════════════════

        let xaiSamples = [];
        var xaiTextRef = '';
        const PSX_DATASETS_BUCKET = window.XAI_CONFIG.datasetsBucket;
        const PSX_USER_ID = window.XAI_CONFIG.username;

        function getCurrentDatasetFilename() {
            if (typeof uploadedData === 'undefined' || !uploadedData || !uploadedData.file_path) return '';
            const fp = uploadedData.file_path;
            return fp.split(/[/\\\\]/).pop() || '';
        }

        function getCurrentDatasetType() {
            if (uploadedData && uploadedData.dataset_type) return uploadedData.dataset_type;
            if (uploadedData && uploadedData.data_summary && uploadedData.data_summary.preprocessing_info) {
                const fmt = uploadedData.data_summary.preprocessing_info.dataset_format;
                if (fmt === 'yolo' || fmt === 'image_folder') return 'folder';
            }
            return 'file';
        }

        function getUC2TextRef() {
            const fn = getCurrentDatasetFilename();
            if (!fn) return '';
            return 'minio://' + PSX_DATASETS_BUCKET + '/' + PSX_USER_ID + '/' + fn;
        }

        function hideXAISubTabs() {
            const tabRow = document.getElementById('xaiSubTabRow');
            if (tabRow) tabRow.style.display = 'none';
        }

        function showXAISubTabs() {
            const tabRow = document.getElementById('xaiSubTabRow');
            if (tabRow) tabRow.style.display = 'inline-flex';
        }

        function showPerSampleMessage(msg) {
            const p1 = document.getElementById('panelUC1');
            const p2 = document.getElementById('panelUC2');
            const p3 = document.getElementById('panelUC3');
            if (p1) p1.style.display = 'none';
            if (p2) p2.style.display = 'none';
            if (p3) p3.style.display = 'none';
            const pb = document.getElementById('panelBCPNN');
            if (pb) pb.style.display = 'none';
            let msgDiv = document.getElementById('xaiNoDataMsg');
            if (!msgDiv) {
                msgDiv = document.createElement('div');
                msgDiv.id = 'xaiNoDataMsg';
                msgDiv.className = 'empty-state';
                const panel = document.getElementById('panelPerSample');
                if (panel) panel.prepend(msgDiv);
            }
            msgDiv.innerHTML = '<div class="empty-state-title">Per-sample explanations</div><p class="empty-state-description">' + xaiEsc(msg) + '</p>'
                + '<p class="empty-state-description">Image datasets open the Vision view, text and news datasets the Sentiment view, and <strong>Telecom</strong> datasets the allocation view.</p>';
            const ctx = document.getElementById('ucContext');
            if (ctx) ctx.style.display = 'none';
            const badge = document.getElementById('xaiModelBadge');
            if (badge) badge.textContent = '';
            msgDiv.style.display = 'block';
            showXAISubTabs();
        }

        let articleSelection = null;
        let exportStarted = false;

        function resetExplanationTabs() {
            const sentiment = detectUseCase().uc === 'sentiment';
            document.getElementById('mainTabRisk').hidden = !sentiment;
            document.getElementById('mainTabPerSample').textContent = sentiment ? 'Explain sentiment' : 'Explain prediction';
            articleSelection = null;
            sampleRequest++;
            if (riskOpen()) switchMainTab('bulk');
        }

        function riskOpen() {
            return document.getElementById('mainTabRisk').classList.contains('active');
        }

        function switchMainTab(tab) {
            const explaining = tab === 'persample' || tab === 'risk';
            const bulk = document.getElementById('panelBulk');
            const ps = document.getElementById('panelPerSample');
            if (bulk) bulk.style.display = explaining ? 'none' : 'block';
            if (ps) ps.style.display = explaining ? 'block' : 'none';
            const tb = document.getElementById('mainTabBulk');
            const tp = document.getElementById('mainTabPerSample');
            [[tb, 'bulk'], [document.getElementById('mainTabExplore'), 'explore'], [tp, 'persample'], [document.getElementById('mainTabRisk'), 'risk']].forEach(([btn, name]) => {
                if (!btn) return;
                btn.classList.toggle('active', tab === name);
                btn.setAttribute('aria-selected', tab === name ? 'true' : 'false');
            });
            updatePlotVisibility();
            if (explaining) {
                loadXAIModels();
                applyUseCaseView();
            }
        }

        // ── Shared UI helpers ────────────────────────────────────────────────
        function xaiEsc(v) {
            return String(v == null ? '' : v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
        }

        /** Non-blocking notification (replaces window.alert). type: error|warning|success|info */
        function toast(message, type) {
            type = type || 'info';
            let host = document.getElementById('toastHost');
            if (!host) {
                host = document.createElement('div');
                host.id = 'toastHost';
                host.setAttribute('aria-live', 'polite');
                document.body.appendChild(host);
            }
            const el = document.createElement('div');
            el.className = 'toast ' + type;
            el.setAttribute('role', type === 'error' ? 'alert' : 'status');
            el.innerHTML = '<span class="toast-dot" aria-hidden="true"></span><span>' + xaiEsc(message) + '</span><button aria-label="Dismiss">×</button>';
            el.querySelector('button').onclick = () => el.remove();
            host.appendChild(el);
            setTimeout(() => el.remove(), type === 'error' ? 9000 : 5000);
        }

        /** Turn backend/HTTP errors into a sentence a user can act on. */
        function friendlyError(raw, context) {
            const s = String(raw || '');
            if (/422|Unprocessable/i.test(s) && context === 'saliency') return 'Nothing to explain: the detector found no object at that index in this image. Run "Detect objects" first, then pick a detection that exists.';
            if (/rustfs|unparallel|minio|MaxRetryError|ConnectTimeout|S3Error|Connection refused/i.test(s))
                return 'The shared EXTRA-BRAIN storage (RustFS) is not reachable right now, so this data cannot be read or saved. Please try again later.';
            if (/401|Not authenticated/i.test(s)) return 'Your session has expired. Please sign in again.';
            if (/timed? ?out|504/i.test(s)) return 'This took too long to finish. Please try again (or use a smaller setting).';
            if (/Failed to fetch|NetworkError|503|unavailable/i.test(s)) return 'The analysis service is not reachable right now. Please try again in a moment.';
            if (/traceback|[{}<>]|\n\s*at |unexpected token|\[object Object\]/i.test(s) || s.length > 300)
                return 'The service returned an unreadable response. Please try again.';
            return s.replace(/^Error:\s*/, '') || 'Something went wrong.';
        }

        /** Dataset sentiment label → {cls, text}; numbers are FinBERT-style scores (−1 … +1). */
        function parseSentimentLabel(label) {
            if (label === null || label === undefined || label === '') return null;
            const n = Number(label);
            if (!Number.isNaN(n)) {
                const cls = n > 0.05 ? 'positive' : n < -0.05 ? 'negative' : 'neutral';
                return { cls, text: cls.charAt(0).toUpperCase() + cls.slice(1) + ' · ' + (n >= 0 ? '+' : '−') + Math.abs(n).toFixed(2) };
            }
            const t = String(label).toLowerCase();
            const cls = /pos/.test(t) ? 'positive' : /neg/.test(t) ? 'negative' : /neu/.test(t) ? 'neutral' : null;
            return { cls, text: String(label) };
        }

        // ── BCPNN intrinsic XAI (NERION methods via /api/xai/intrinsic → bxai) ──
        const BX = { status: null, methods: [], showcase: [], loaded: false, busy: false };
        const BX_SKIP_INPUTS = ['png_base64', 'log_returns', 'dates'];
        // Preview image kind per integer input field
        const BX_PREVIEW_KIND = { patch: 'patch', image: 'image', id: 'image' };

        function bxEsc(v) {
            return String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
        }

        function bxTypes(prop) {
            if (!prop) return [];
            if (prop.type) return [prop.type];
            return (prop.anyOf || []).map(p => p.type).filter(Boolean);
        }

        function bxRange(prop) {
            const src = (prop.anyOf || [prop]).find(p => p.type === 'integer' || p.type === 'number') || prop;
            return { min: src.minimum, max: src.maximum };
        }

        function bxErr(body, fallback) {
            if (body && body.error) return body.error.message || body.error.code || JSON.stringify(body.error);
            return fallback;
        }

        function bxInit() {
            if (BX.loaded) return;
            const key = BX.allowedKey;
            if (BX.pending === key) return;
            BX.pending = key;
            const st = document.getElementById('bxStatus');
            st.textContent = 'Connecting to the explanation service…';
            document.getElementById('bxControls').style.display = 'none';
            document.getElementById('bxQuick').replaceChildren();
            fetch('/api/xai/intrinsic/status').then(r => r.json()).then(s => {
                if (key !== BX.allowedKey) return;
                BX.status = s;
                if (!s.configured) {
                    st.innerHTML = '<span class="dot"></span>Not configured. Start the <code>bxai</code> service (<code>docker compose --profile intrinsic up -d bxai</code>) and set <code>BXAI_API_URL=http://bxai:8000</code>.';
                    return;
                }
                if (!s.available) {
                    showRetry('bxStatus', 'The BCPNN service is unavailable.', bxInit);
                    return;
                }
                const enabled = (s.models || []).filter(m => m.enabled && (!BX.allowed || BX.allowed.includes(m.id)));
                const off = (s.models || []).filter(m => !m.enabled).map(m => m.id);
                st.innerHTML = '<span class="dot dot-ok"></span>bxai ' + bxEsc(s.version || '') + ' · model volume ' + bxEsc(s.volume_version || '—')
                    + (off.length ? ' · switched off here: ' + bxEsc(off.join(', ')) : '');
                const sel = document.getElementById('bxModel');
                sel.innerHTML = enabled.map(m => '<option value="' + bxEsc(m.id) + '">' + bxEsc(m.title || m.id) + '</option>').join('');
                // One model per use case: show its name instead of a one-item picker
                const single = enabled.length === 1;
                sel.style.display = single ? 'none' : '';
                document.getElementById('bxModelLabel').textContent = single ? 'Model: ' + (enabled[0].title || enabled[0].id) : 'Model';
                BX.enabled = enabled.map(m => m.id);
                bxRenderQuick();
                document.getElementById('bxControls').style.display = enabled.length ? 'block' : 'none';
                if (!enabled.length) st.innerHTML += ' · the model for this use case is not enabled';
                BX.loaded = true;
                if (enabled.length) bxLoadMethods();
            }).catch(() => {
                if (key === BX.allowedKey) showRetry('bxStatus', 'Could not reach the dashboard API.', bxInit);
            }).finally(() => {
                if (key === BX.pending) BX.pending = null;
            });
        }

        function bxLoadMethods() {
            const model = document.getElementById('bxModel').value;
            document.getElementById('bxResult').innerHTML = '';
            Promise.all([
                fetch('/api/xai/intrinsic/' + model + '/methods').then(r => r.json()),
                fetch('/api/xai/intrinsic/' + model + '/showcase').then(r => r.json()).catch(() => [])
            ]).then(([methods, showcase]) => {
                if (model !== BX.allowedKey) return;
                BX.methods = Array.isArray(methods) ? methods : [];
                BX.showcase = Array.isArray(showcase) ? showcase : [];
                document.getElementById('bxMethod').innerHTML = BX.methods
                    .map(m => '<option value="' + bxEsc(m.id) + '">' + bxEsc(m.title || m.id) + '</option>').join('');
                bxRenderForm();
            });
        }

        function bxCurrentMethod() {
            const id = document.getElementById('bxMethod').value;
            return BX.methods.find(m => m.id === id);
        }

        function bxField(name, prop, value, prefix) {
            const types = bxTypes(prop);
            const id = prefix + '_' + name;
            const label = '<label style="font-size:0.8rem; font-weight:600;" title="' + bxEsc(prop.description || '') + '">'
                + bxEsc(prop.title || name) + '</label>';
            const base = 'width:100%; padding:6px; border-radius:4px; border:1px solid var(--border);';
            const enumVals = prop.enum || ((prop.anyOf || []).find(p => p.enum) || {}).enum;
            let ctl;
            if (enumVals) {
                ctl = '<select id="' + id + '" style="' + base + '">' + enumVals.map(v =>
                    '<option' + (v === value ? ' selected' : '') + '>' + bxEsc(v) + '</option>').join('') + '</select>';
            } else if (types.includes('boolean')) {
                ctl = '<div><input type="checkbox" id="' + id + '"' + (value ? ' checked' : '') + '></div>';
            } else if (types.includes('integer') || types.includes('number')) {
                const rg = bxRange(prop);
                ctl = '<input type="number" id="' + id + '" value="' + (value ?? '') + '"'
                    + (rg.min !== undefined ? ' min="' + rg.min + '"' : '') + (rg.max !== undefined ? ' max="' + rg.max + '"' : '')
                    + ' placeholder="' + (rg.max !== undefined ? rg.min + '–' + rg.max : '') + '" style="' + base + '"'
                    + (prefix === 'bxIn' && BX_PREVIEW_KIND[name] ? ' oninput="bxPreview()"' : '') + '>';
            } else {
                const isDate = /date|end/i.test(name);
                ctl = '<input type="' + (isDate ? 'date' : 'text') + '" id="' + id + '" value="' + bxEsc(value ?? '') + '" style="' + base + '">';
            }
            return '<div>' + label + ctl + '</div>';
        }

        function bxRenderForm(fill) {
            const m = bxCurrentMethod();
            const inBox = document.getElementById('bxInputFields');
            const pBox = document.getElementById('bxParamFields');
            inBox.innerHTML = ''; pBox.innerHTML = '';
            document.getElementById('bxResult').innerHTML = '';
            if (!m) return;
            document.getElementById('bxMethodSummary').textContent = (m.scope === 'model' ? 'Model-level · ' : 'Per input · ') + (m.summary || '');
            const inProps = (m.input_schema && m.input_schema.properties) || {};
            const inVals = (fill && fill.input) || {};
            Object.entries(inProps).forEach(([name, prop]) => {
                if (BX_SKIP_INPUTS.includes(name)) return;
                const t = bxTypes(prop);
                if (!(t.includes('integer') || t.includes('string'))) return;   // skip raw arrays
                inBox.insertAdjacentHTML('beforeend', bxField(name, prop, inVals[name], 'bxIn'));
            });
            const pProps = (m.params_schema && m.params_schema.properties) || {};
            const pVals = (fill && fill.params) || {};
            Object.entries(pProps).forEach(([name, prop]) => {
                pBox.insertAdjacentHTML('beforeend', bxField(name, prop, pVals[name] ?? prop.default, 'bxP'));
            });
            if (!inBox.innerHTML && !pBox.innerHTML) {
                inBox.innerHTML = '<span style="font-size:0.8rem; color:var(--text-muted);">No input needed: this explains the model itself.</span>';
            }
            const cases = BX.showcase.filter(c => c.method === m.id);
            document.getElementById('bxShowcase').innerHTML = '<option value="">' + (cases.length ? '— choose (' + cases.length + ') —' : '— none —') + '</option>'
                + cases.map((c, i) => '<option value="' + i + '">' + bxEsc(c.label || ('case ' + (i + 1))) + '</option>').join('');
            bxPreview();
        }

        function bxApplyShowcase() {
            const m = bxCurrentMethod();
            const idx = document.getElementById('bxShowcase').value;
            if (!m || idx === '') return;
            const c = BX.showcase.filter(x => x.method === m.id)[Number(idx)];
            if (!c) return;
            const keep = idx;
            bxRenderForm({ input: c.input || {}, params: c.params || {} });
            document.getElementById('bxShowcase').value = keep;
        }

        function bxCollect(prefix, schema) {
            const out = {};
            Object.entries((schema && schema.properties) || {}).forEach(([name, prop]) => {
                const el = document.getElementById(prefix + '_' + name);
                if (!el) return;
                const t = bxTypes(prop);
                if (el.type === 'checkbox') { out[name] = el.checked; return; }
                if (el.value === '') return;
                out[name] = (t.includes('integer')) ? parseInt(el.value, 10) : (t.includes('number') ? parseFloat(el.value) : el.value);
            });
            return out;
        }

        function bxPreview() {
            const box = document.getElementById('bxPreview');
            const model = document.getElementById('bxModel').value;
            const m = bxCurrentMethod();
            const inputs = m ? bxCollect('bxIn', m.input_schema) : {};
            const name = Object.keys(BX_PREVIEW_KIND).find(k => inputs[k] !== undefined);
            if (!name) { box.innerHTML = 'No input preview'; return; }
            const url = '/api/xai/intrinsic/' + model + '/inputs/' + BX_PREVIEW_KIND[name] + '/' + inputs[name] + '/png';
            box.innerHTML = '<img src="' + url + '" alt="input" style="max-width:100%; max-height:200px; image-rendering:pixelated;" onerror="this.parentNode.textContent=\'No preview for this id\'">';
        }

        function bxRun() {
            const model = document.getElementById('bxModel').value;
            const m = bxCurrentMethod();
            if (!m) return;
            const body = { params: bxCollect('bxP', m.params_schema) };
            const input = bxCollect('bxIn', m.input_schema);
            if (Object.keys(input).length) body.input = input;
            bxRequest(model, m.id, body, document.getElementById('bxRunBtn'), document.getElementById('bxRunState'));
        }

        /** POST one explanation to bxai (via the dashboard proxy), poll if it is still computing. */
        function bxRequest(model, method, body, btn, state) {
            if (BX.busy) return;
            BX.busy = true;
            if (btn) btn.disabled = true;
            const t0 = Date.now();
            const say = m => {
                if (!state) return;
                state.textContent = m;
                state.classList.toggle('computing', Boolean(m));
            };
            const selection = window.currentSelection;
            const sample = document.getElementById('uc2SampleIdx').value;
            const quickRisk = model === 'uc2';
            const riskFields = quickRisk ? [...document.querySelectorAll('#bxVarLink select, #bxVarLink input')] : [];
            riskFields.forEach(field => field.disabled = true);
            const riskPicker = document.getElementById('bxVarTicker');
            BX.isCurrent = () => selection === window.currentSelection &&
                (!quickRisk || riskPicker === document.getElementById('bxVarTicker')) &&
                (model !== 'uc2' || sample === document.getElementById('uc2SampleIdx').value);
            BX.retry = () => document.getElementById(btn.id)?.click();
            const waiting = method === 'explain_window' ? 'Estimating risk. The first run can take ~45 s. ' : 'Computing… ';
            if (state) state.setAttribute('role', 'status');
            const tick = setInterval(() => say(waiting + Math.round((Date.now() - t0) / 1000) + 's'), 500);
            say(waiting);
            const done = (msg) => {
                clearInterval(tick);
                BX.busy = false;
                riskFields.forEach(field => field.disabled = false);
                if (btn) btn.disabled = false;
                const ticker = document.getElementById('bxVarTicker');
                if (ticker) document.getElementById('bxQuickBtn').disabled = !ticker.value;
                say(msg || '');
            };
            fetch('/api/xai/intrinsic/' + encodeURIComponent(model) + '/' + encodeURIComponent(method), {
                method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
            }).then(r => r.json().then(j => [r.status, j])).then(([code, j]) => {
                if (code === 200) { done(); if (BX.isCurrent()) bxRender(j); return; }
                if (code === 202 && j.poll) { bxPoll(j.poll, t0, done); return; }
                done(); bxShowError(bxErr(j, 'Request failed (' + code + ')'));
            }).catch(e => { done(); bxShowError(friendlyError(String(e))); });
        }

        function bxPoll(url, t0, done) {
            fetch(url).then(r => r.json().then(j => [r.status, j])).then(([code, j]) => {
                if (code === 200) { done(); if (BX.isCurrent()) bxRender(j); return; }
                if ((code === 202 || code === 404) && Date.now() - t0 < 180000) { setTimeout(() => bxPoll(url, t0, done), 2000); return; }
                done(); bxShowError(bxErr(j, 'Timed out waiting for the explanation'));
            }).catch(e => { done(); bxShowError(String(e)); });
        }

        function bxShowError(msg) {
            if (BX.isCurrent()) showRetry('bxResult', friendlyError(msg), BX.retry);
        }

        function bxFmt(v) {
            if (v === null || v === undefined) return '—';
            if (typeof v === 'number') return Number.isInteger(v) ? String(v) : (Math.abs(v) < 0.01 || Math.abs(v) >= 1e4 ? v.toExponential(3) : v.toFixed(4));
            if (Array.isArray(v)) return v.length > 12 ? '[' + v.slice(0, 12).map(bxFmt).join(', ') + ', … (' + v.length + ')]' : '[' + v.map(bxFmt).join(', ') + ']';
            if (typeof v === 'object') return Object.entries(v).map(([k, x]) => k + ': ' + bxFmt(x)).join(' · ');
            return String(v);
        }

        function bxRender(e) {
            const srcColor = { precomputed: '#2E75B6', cached: '#5b8c3a', memory: '#5b8c3a', computed: '#a15c00' }[e.source] || '#666';
            const rows = Object.entries(e.summary || {}).map(([k, v]) =>
                '<tr><td style="padding:4px 8px; color:var(--text-muted); white-space:nowrap; vertical-align:top;">' + bxEsc(k.replace(/_/g, ' ')) + '</td>'
                + '<td style="padding:4px 8px; font-family:monospace; font-size:0.8rem; word-break:break-word;">' + bxEsc(bxFmt(v)) + '</td></tr>').join('');
            const checks = e.checks && typeof e.checks === 'object' ? Object.entries(e.checks) : [];
            // Checks are identities the service verified on this explanation: booleans, or
            // numeric residuals (≈ 0 means the decomposition reproduces the model exactly).
            const checkHtml = checks.length ? '<details style="margin-top:8px; font-size:0.75rem; color:var(--text-muted);"><summary style="cursor:pointer;">Checks (' + checks.length + ')</summary>'
                + '<table style="margin-top:4px; border-collapse:collapse;">' + checks.map(([k, v]) => {
                    const ok = (v === true) || (v && v.ok === true) || (v && v.pass === true);
                    const bad = (v === false) || (v && (v.ok === false || v.pass === false));
                    const val = (typeof v === 'boolean') ? (ok ? '✓ yes' : '✗ no') : bxFmt(v && typeof v === 'object' && 'value' in v ? v.value : v);
                    return '<tr><td style="padding:1px 8px 1px 0;">' + bxEsc(k.replace(/_/g, ' ')) + '</td><td style="font-family:monospace;">' + (bad ? '✗ ' : '') + bxEsc(val) + '</td></tr>';
                }).join('') + '</table></details>' : '';
            const figs = Object.entries(e.figures || {}).map(([name, url]) =>
                '<figure style="margin:0;"><figcaption style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.04em; color:var(--text-muted); margin-bottom:4px;">' + bxEsc(name.replace(/_/g, ' ')) + '</figcaption>'
                + '<a href="' + url + '" target="_blank" rel="noopener"><img src="' + url + '" alt="' + bxEsc(name) + '" style="width:100%; border:1px solid var(--border); border-radius:6px; background:#fff;"></a></figure>').join('');
            const summary = e.summary || {};
            const windowLabel = summary.ticker && Array.isArray(summary.window)
                ? '<p class="risk-window"><strong>' + bxEsc(summary.ticker) + '</strong> · ' +
                    bxEsc(summary.window.join(' – ')) + (summary.forecast_day ? ' · Forecast for ' +
                    bxEsc(summary.forecast_day) : '') + '</p>' : '';
            const comparison = [summary.var95, summary.var95_no_evidence].every(Number.isFinite)
                ? '<div class="risk-pair">' + [summary.var95, summary.var95_no_evidence].map((v, i) =>
                    '<div>95% VaR · ' + (i ? 'Without evidence' : 'With evidence') +
                    '<strong>' + (v * 100).toFixed(1) + '%</strong></div>').join('') + '</div>' : '';
            document.getElementById('bxResult').innerHTML = windowLabel + comparison +
                '<div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:8px; font-size:0.8rem;">'
                + '<span style="padding:2px 8px; border-radius:10px; color:#fff; background:' + srcColor + ';">' + bxEsc(e.source || '') + '</span>'
                + '<span style="color:var(--text-muted);">' + bxEsc(e.model + ' · ' + e.method) + (e.elapsed_s != null ? ' · ' + Number(e.elapsed_s).toFixed(2) + ' s' : '') + '</span>'
                + '<span style="color:var(--text-subtle); font-family:monospace;" title="Content key: same model, method, input and params give the same key">' + bxEsc(String(e.key || '').slice(0, 12)) + '…</span></div>'
                + '<div class="bx-result-grid">'
                + '<div><h4 style="margin:0 0 6px 0;">Summary</h4><table style="width:100%; border-collapse:collapse; font-size:0.85rem;">' + rows + '</table>' + checkHtml + '</div>'
                + '<div class="bx-figs">' + (figs || '<span style="color:var(--text-subtle);">No figures</span>') + '</div>'
                + '</div>';
        }

        function switchXAITab(tab) {
            const msgDiv = document.getElementById('xaiNoDataMsg');
            if (msgDiv && tab !== 'uc3') msgDiv.style.display = 'none';
            if (tab === 'uc3' && msgDiv) msgDiv.style.display = 'none';
            document.getElementById('panelUC1').style.display = tab === 'uc1' ? 'block' : 'none';
            document.getElementById('panelUC2').style.display = tab === 'uc2' ? 'block' : 'none';
            const p3 = document.getElementById('panelUC3');
            if (p3) p3.style.display = tab === 'uc3' ? 'block' : 'none';
            if (msgDiv) msgDiv.style.display = 'none';
            const badge = document.getElementById('xaiModelBadge');
            if (badge) {
                badge.textContent = 'Model: ' + ({
                    uc1: 'YOLO object detector',
                    uc2: 'FinBERT sentiment classifier',
                    uc3: 'Edge user allocation solver (optimisation, no ML model)',
                    bcpnn: 'BCPNN brain-like models (served by bxai)',
                }[tab] || '—');
            }
            if (tab === 'uc1') loadUC1Images();
            if (tab === 'uc2') {
                document.getElementById('sentimentAnalysis').hidden = riskOpen();
                document.getElementById('uc2TrueLabel').hidden = riskOpen();
                document.getElementById('riskAnalysis').hidden = !riskOpen();
                if (articleSelection !== window.currentSelection) loadUC2Samples();
                else prepareWordExplanations();
            }
            if (tab === 'uc3' && !(window.currentSelection && window.currentSelection.kind === 'telecom')) loadUC3Instances();
        }

        function loadXAIModels() {
            fetch('/api/xai/models').then(r => r.json()).then(data => {
                const sel = document.getElementById('xaiModelSelect');
                sel.innerHTML = '';
                (data.models || []).forEach(m => {
                    const opt = document.createElement('option');
                    opt.value = m.id;
                    opt.textContent = m.name + ' (' + m.use_case.toUpperCase() + ')';
                    sel.appendChild(opt);
                });
                if (!data.models || data.models.length === 0) sel.innerHTML = '<option>No models available</option>';
            }).catch(() => {
                document.getElementById('xaiModelSelect').innerHTML = '<option>Model service unavailable</option>';
            });
        }

        // Floating progress pill (always visible, with elapsed time) for long XAI runs
        let _xaiSpinTimer = null;
        function showXAISpinner(msg) {
            document.querySelectorAll('#panelPerSample button[onclick^="runUC"]:enabled').forEach(button => {
                button.dataset.running = 'true';
                button.disabled = true;
            });
            const el = document.getElementById('xaiSpinner');
            const label = (msg || 'Working…').replace(/\.\.\.$/, '…');
            const t0 = Date.now();
            const render = () => {
                const s = Math.round((Date.now() - t0) / 1000);
                document.getElementById('xaiSpinnerText').textContent = label + (s >= 2 ? ' ' + s + 's' : '');
            };
            render();
            clearInterval(_xaiSpinTimer);
            _xaiSpinTimer = setInterval(render, 1000);
            el.classList.add('floating');
            el.style.display = 'flex';
        }
        function hideXAISpinner() {
            document.querySelectorAll('button[data-running]').forEach(button => {
                delete button.dataset.running;
                button.disabled = false;
            });
            clearInterval(_xaiSpinTimer);
            document.getElementById('xaiSpinner').style.display = 'none';
        }

        // ── One use case per dataset ─────────────────────────────────────
        // vision: image folders / YOLO sets → YOLO saliency + BCPNN terrain (uc1)
        // digits: MNIST → BCPNN digits (mnist)
        // sentiment: text / news → FinBERT occlusion + LIME + BCPNN VaR (uc2)
        // telecom: a uc3-telecom dataset picked in the sidebar → allocation explanations
        const UC_VIEWS = {
            vision:    { panel: 'uc1', title: 'Vision · objects', sub: 'YOLO saliency + brain-like terrain model (BCPNN)', badge: 'YOLO object detector · BCPNN terrain', bx: ['uc1'] },
            digits:    { panel: 'uc1', title: 'Vision · digits', sub: 'Brain-like digit model (BCPNN)', badge: 'BCPNN MNIST digits', bx: ['mnist'] },
            sentiment: { panel: 'uc2', title: 'Headline sentiment', sub: 'Compare how LIME and occlusion explain the same prediction.', badge: 'FinBERT', bx: ['uc2'] },
            telecom:   { panel: 'uc3', title: 'Telecom · allocation', sub: 'Edge user allocation: solution vs. nearest-server and greedy baselines', badge: 'Edge user allocation solver (optimisation)', bx: null },
        };

        function detectUseCase() {
            const sel = window.currentSelection || null;
            if (sel && sel.kind === 'telecom') return { uc: 'telecom', why: 'Telecom dataset ' + sel.name };
            if (typeof uploadedData === 'undefined' || !uploadedData) return { uc: null, why: '' };
            const fn = (getCurrentDatasetFilename() || (sel && sel.name) || '').toLowerCase();
            const ds = uploadedData.data_summary || {};
            const dataType = ds.data_type || uploadedData.data_type || '';
            const cols = (ds.columns || []).map(c => String(c).toLowerCase());
            if (/mnist/.test(fn) || (cols.includes('digit') && cols.includes('image_data'))) return { uc: 'digits', why: 'MNIST digits' };
            if (getCurrentDatasetType() === 'folder') return { uc: 'vision', why: 'image folder' };
            if (dataType === 'image') return { uc: 'vision', why: 'image data' };
            if (dataType === 'text' || dataType === 'sentiment') return { uc: 'sentiment', why: 'text / news data' };
            if (cols.some(c => /text|title|headline|content|sentence|review/.test(c))) return { uc: 'sentiment', why: 'a text column' };
            return { uc: null, why: dataType || 'table' };
        }

        function applyUseCaseView() {
            const d = detectUseCase();
            if (!d.uc) {
                showPerSampleMessage(d.why
                    ? 'This dataset (' + d.why + ') has no per-sample explainer. Pick an image, text or telecom dataset.'
                    : 'Pick a dataset in the sidebar: image, text/news or telecom.');
                return;
            }
            const v = riskOpen() ? {
                ...UC_VIEWS.sentiment, title: 'Market risk', badge: 'BCPNN',
                sub: 'See how daily returns contribute to the next trading day’s 95% Value-at-Risk.'
            } : UC_VIEWS[d.uc];
            const ctx = document.getElementById('ucContext');
            ctx.style.display = 'flex';
            document.getElementById('ucContextTitle').textContent = v.title;
            document.getElementById('ucContextSub').textContent = v.sub;
            document.getElementById('ucContextWhy').textContent = 'Chosen for: ' + d.why;
            document.getElementById('uc1YoloBlock').style.display = d.uc === 'digits' ? 'none' : '';
            switchXAITab(v.panel);
            const badge = document.getElementById('xaiModelBadge');
            if (badge) badge.textContent = 'Model: ' + v.badge;
            if (v.bx && (v.panel !== 'uc2' || riskOpen())) bxMount(v.panel === 'uc1' ? 'uc1IntrinsicSlot' : 'uc2IntrinsicSlot', v.bx);
            if (d.uc === 'telecom') uc3UseSidebarDataset(window.currentSelection.name);
        }

        /** Place the BCPNN section inside the use-case panel and limit it to that use case's models. */
        function bxMount(slotId, allowed) {
            const sec = document.getElementById('panelBCPNN');
            const slot = document.getElementById(slotId);
            if (!sec || !slot) return;
            if (sec.parentNode !== slot) slot.appendChild(sec);
            sec.style.display = 'block';
            const key = allowed.join(',');
            if (BX.allowedKey !== key) {
                BX.allowed = allowed;
                BX.allowedKey = key;
                BX.loaded = false;
                document.getElementById('bxResult').innerHTML = '';
            }
            if (!BX.loaded) bxInit();
            else if (key !== 'uc2' || !document.getElementById('bxVarLink')) bxRenderQuick();
        }

        /** The one-click explanation that ties BCPNN to what is selected in this use case. */
        function bxRenderQuick() {
            const host = document.getElementById('bxQuick');
            if (!host) return;
            const ok = BX.status && BX.status.available && (BX.enabled || []).length;
            const has = (id) => (BX.enabled || []).includes(id);
            if (!ok) { host.innerHTML = ''; return; }
            if (has('uc1')) {
                host.innerHTML = '<button class="btn btn-primary" id="bxQuickBtn" onclick="runUC1Brainlike()">Explain the selected image with BCPNN</button>'
                    + '<span id="bxQuickState" class="bx-quick-state"></span>'
                    + '<p class="bx-quick-note">Splits the image into 64 × 64 tiles and reads the terrain model\'s own evidence for each tile.</p>';
            } else if (has('mnist')) {
                host.innerHTML = '<label class="field-label" for="bxDigitId">Test digit</label>'
                    + '<div class="bx-quick-row"><input type="number" id="bxDigitId" class="form-control" min="0" value="0" style="width:110px;" oninput="bxDigitPreview()">'
                    + '<button class="btn btn-primary" id="bxQuickBtn" onclick="runDigitEvidence()">Explain this digit</button>'
                    + '<span id="bxQuickState" class="bx-quick-state"></span></div>'
                    + '<div id="bxDigitPreview" class="bx-digit-preview"></div>'
                    + '<p class="bx-quick-note">Shows which pixels the BCPNN digit model counted as evidence for each class.</p>';
                bxDigitPreview();
            } else if (has('uc2')) {
                host.innerHTML = '<div id="bxVarLink"></div>';
                bxUpdateVarLink();
            } else host.innerHTML = '';
        }

        function bxQuickTarget() {
            return [document.getElementById('bxQuickBtn'), document.getElementById('bxQuickState')];
        }

        /** UC1: send the image shown above to the BCPNN terrain model (whole_image). */
        function runUC1Brainlike() {
            const img = document.querySelector('#uc1ImageBox img');
            if (!img || !img.complete || !img.naturalWidth) { toast('Select an image first.', 'warning'); return; }
            const c = document.createElement('canvas');
            c.width = img.naturalWidth; c.height = img.naturalHeight;
            c.getContext('2d').drawImage(img, 0, 0);
            const b64 = c.toDataURL('image/png').split(',')[1];
            const [btn, st] = bxQuickTarget();
            document.getElementById('panelBCPNN').scrollIntoView({ behavior: 'smooth', block: 'start' });
            bxRequest('uc1', 'whole_image', { input: { png_base64: b64 }, params: {} }, btn, st);
        }

        function bxDigitPreview() {
            const id = parseInt((document.getElementById('bxDigitId') || {}).value, 10);
            const box = document.getElementById('bxDigitPreview');
            if (!box) return;
            box.innerHTML = isNaN(id) ? '' : '<img src="/api/xai/intrinsic/mnist/inputs/image/' + id + '/png" alt="digit ' + id + '" onerror="this.remove()">';
        }

        function runDigitEvidence() {
            const id = parseInt(document.getElementById('bxDigitId').value, 10);
            if (isNaN(id)) return;
            const [btn, st] = bxQuickTarget();
            bxRequest('mnist', 'class_evidence', { input: { id: id }, params: {} }, btn, st);
        }

        /** UC2: link the headline's stock and day to the BCPNN Value-at-Risk model. */
        const BX_TICKERS = { list: null, loading: false };
        function bxUpdateVarLink() {
            const host = document.getElementById('bxVarLink');
            if (!host) return;
            if (!BX_TICKERS.list || !BX_TICKERS.list.length) {
                host.innerHTML = '<p class="bx-quick-note" style="margin-top:0;">Loading the stocks the model knows…</p>';
                if (BX_TICKERS.loading) return;
                BX_TICKERS.loading = true;
                fetch('/api/xai/intrinsic/uc2/inputs?limit=500').then(r => r.json()).then(j => {
                    BX_TICKERS.list = (j.items || []).map(i => i.ticker);
                    BX_TICKERS.first = (j.dates || [])[0] || '';
                    BX_TICKERS.last = (j.dates || [])[1] || '';
                }).catch(() => {}).finally(() => {
                    BX_TICKERS.loading = false;
                    if (BX_TICKERS.list && BX_TICKERS.list.length) bxUpdateVarLink();
                    else if (document.getElementById('bxVarLink')) showRetry('bxVarLink', 'Could not load the BCPNN stock list.', bxUpdateVarLink);
                });
                return;
            }
            const idx = parseInt((document.getElementById('uc2SampleIdx') || {}).value, 10) || 0;
            const s = xaiSamples[idx] || {};
            const asset = String(s.asset || '').toUpperCase().trim();
            const known = asset && BX_TICKERS.list.includes(asset);
            const opts = (known ? '' : '<option value="">Choose a stock</option>') +
                BX_TICKERS.list.map(t => '<option' + (t === asset ? ' selected' : '') + '>' + xaiEsc(t) + '</option>').join('');
            const { first, last } = BX_TICKERS;
            const tooLate = last && s.date > last;
            const tooEarly = first && s.date < first;
            const day = tooEarly ? '' : tooLate ? last : (s.date || last);
            let note = '';
            if (!s.date) note = last
                ? 'Article date unavailable. The window defaults to the latest market date, ' + last + '.'
                : 'Article date unavailable. Choose a window end date.';
            if (tooLate) note = 'Market data ends on ' + last + '. The window uses that date.';
            if (tooEarly) note = 'Market data starts on ' + first + '. Choose a later date with 252 trading days of history.';
            host.innerHTML = '<div class="story-meta">' + [asset, s.date].filter(Boolean).map(v =>
                '<span class="chip">' + xaiEsc(v) + '</span>').join('') + '</div><p class="bx-quick-note">'
                + (known ? 'This headline is about <strong>' + xaiEsc(asset) + '</strong>. ' : (asset ? '<strong>' + xaiEsc(asset) + '</strong> is not among the model\'s ' + BX_TICKERS.list.length + ' stocks; pick one. ' : 'Pick a stock. '))
                + 'BCPNN uses 252 trading days of returns to estimate next-day 95% VaR. The window ends on or before the chosen date.</p>'
                + '<div class="bx-quick-row"><div><label class="field-label" for="bxVarTicker">Stock</label><select id="bxVarTicker" class="form-control">' + opts + '</select></div>'
                + '<div><label class="field-label" for="bxVarEnd">Window ends</label><input type="date" id="bxVarEnd" class="form-control" value="' + xaiEsc(day) + '"' + (BX_TICKERS.last ? ' max="' + xaiEsc(BX_TICKERS.last) + '"' : '') + '></div>'
                + '<button class="btn btn-primary" id="bxQuickBtn" onclick="runVarWindow()">Explain market risk</button><span id="bxQuickState" class="bx-quick-state"></span></div>'
                + (note ? '<p class="xai-notice warning">' + xaiEsc(note) + '</p>' : '');
            const ticker = document.getElementById('bxVarTicker');
            const end = document.getElementById('bxVarEnd');
            end.min = BX_TICKERS.first;
            end.required = true;
            const update = () => {
                document.getElementById('bxResult').replaceChildren();
                document.getElementById('bxQuickBtn').disabled = !ticker.value || BX.busy;
            };
            ticker.onchange = end.oninput = update;
            update();
        }

        function runVarWindow() {
            const tsel = document.getElementById('bxVarTicker');
            const ticker = tsel && tsel.value;
            if (!ticker) { toast('Pick a stock first.', 'warning'); return; }
            const date = document.getElementById('bxVarEnd');
            if (!date.reportValidity()) return;
            const end = date.value;
            const input = { ticker: ticker };
            if (end) input.end = end;
            const [btn, st] = bxQuickTarget();
            bxRequest('uc2', 'explain_window', { input: input, params: {} }, btn, st);
        }

        // ── Telecom picked in the sidebar ──
        function uc3UseSidebarDataset(name) {
            const sel = document.getElementById('uc3DatasetSelect');
            const field = sel.closest('div');
            if (field) field.style.display = 'none';   // chosen in the sidebar
            if (sel.value === name && document.getElementById('uc3InstanceSelect').options.length > 1) return;
            sel.innerHTML = '<option value="' + xaiEsc(name) + '">' + xaiEsc(name) + '</option>';
            sel.value = name;
            document.getElementById('uc3Results').innerHTML = '';
            document.getElementById('uc3Text').innerHTML = '';
            document.getElementById('uc3Metrics').style.display = 'none';
            document.getElementById('uc3UeSection').style.display = 'none';
            document.getElementById('uc3Meta').textContent = '';
            onUC3DatasetChange();
        }

        /** Dataset analysis tab for a telecom dataset: the across-instance overview. */
        function loadTelecomOverview(name) {
            const selection = window.currentSelection;
            const container = document.getElementById('resultsContainer');
            container.innerHTML = '<div class="loading-row" role="status" style="grid-column:1/-1;"><span class="spinner" aria-hidden="true"></span>Analysing every instance of ' + xaiEsc(name) + '…</div>'
                + Array.from({ length: 2 }, () => '<div class="skeleton-card"><div class="skeleton skeleton-image"></div><div class="skeleton skeleton-title"></div></div>').join('');
            fetch('/api/xai/uc3/global', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ dataset_ref: uc3DatasetRef(name) }) })
                .then(r => r.json().then(j => [r.ok, j]))
                .then(([ok, j]) => {
                    if (selection !== window.currentSelection) return;
                    if (!ok || j.error) throw new Error(j.error || j.detail || 'Analysis failed');
                    const r = j.result || {};
                    const n = (r.nearest_stat && r.nearest_stat.average) || {};
                    const g = (r.greedy_stat && r.greedy_stat.average) || {};
                    const pct = (v) => v != null ? v.toFixed(1) + '%' : '—';
                    const stats = document.getElementById('summaryStats');
                    if (stats) stats.style.display = 'none';
                    container.innerHTML = '<div class="telecom-kpis" style="grid-column:1/-1;">' + [
                        ['Instances', r.n_instances], ['Users served (avg)', pct(n.pct_served)], ['On nearest server (avg)', pct(n.pct_nearest)],
                        ['Critical (avg)', pct(n.pct_critical)], ['Greedy match (avg)', pct(g.pct_matching)]
                    ].map(([k, v]) => '<div class="stat-card"><h4>' + xaiEsc(k) + '</h4><div class="stat-value">' + xaiEsc(v == null ? '—' : v) + '</div></div>').join('') + '</div>';
                    const plots = r.plots || {};
                    const take = {
                        nearest_stat: 'How many users each instance serves, and how many sit on their nearest server.',
                        greedy_stat: 'How often a simple greedy assignment would have picked the same server.',
                    };
                    [['nearest_stat', 'Compared with the nearest-server baseline'], ['greedy_stat', 'Compared with the greedy baseline']].forEach(([k, title]) => {
                        if (!plots[k]) return;
                        const card = document.createElement('div');
                        card.className = 'result-card';
                        card.dataset.group = Object.keys(plotViews.telecom.groups).find(group => plotViews.telecom.groups[group].includes(k));
                        card.style.gridColumn = '1 / -1';
                        card.innerHTML = '<div class="loading-row">Loading chart…</div><h4>' + xaiEsc(title) + '</h4><p class="plot-takeaway">' + xaiEsc(take[k]) + '</p>';
                        container.appendChild(card);
                        fetch('/api/xai/uc3/plot?ref=' + encodeURIComponent(plots[k])).then(x => x.json()).then(p => {
                            const slot = card.querySelector('.loading-row');
                            if (p.error) { slot.outerHTML = '<div class="xai-notice error">' + xaiEsc(friendlyError(p.error)) + '</div>'; return; }
                            const src = 'data:image/png;base64,' + p.image;
                            const img = document.createElement('img');
                            img.src = src; img.alt = title; img.tabIndex = 0; img.style.cursor = 'zoom-in'; img.title = 'Click to enlarge';
                            img.onclick = () => openUC3Lightbox(src, title);
                            img.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openUC3Lightbox(src, title); } };
                            slot.replaceWith(img);
                        });
                    });
                    const tip = document.createElement('div');
                    tip.className = 'xai-notice info';
                    tip.style.gridColumn = '1 / -1';
                    tip.innerHTML = 'To see why single users went to their server, open <strong>Explain prediction</strong>.';
                    container.appendChild(tip);
                    setupPlotBrowser();
                })
                .catch(e => {
                    if (selection === window.currentSelection) showRetry('resultsContainer', friendlyError(e.message), () => loadTelecomOverview(name));
                });
        }

        // ── UC1 ──
        function loadUC1Images() {
            const currentFile = getCurrentDatasetFilename();
            if (!currentFile) {
                const sel = document.getElementById('uc1ImageSelect');
                sel.innerHTML = '<option value="">No dataset filename — select a dataset first</option>';
                return;
            }
            const url = '/api/xai/uc1/images-from-current?filename=' + encodeURIComponent(currentFile);
            fetch(url).then(r => r.json()).then(data => {
                const sel = document.getElementById('uc1ImageSelect');
                const keep = sel.value;  // keep the user's choice when the tab is re-opened
                const count = (data.images || []).length;
                sel.innerHTML = '<option value="">— choose an image (' + count + ' in this dataset) —</option>';
                (data.images || []).forEach(function(img) {
                    const opt = document.createElement('option');
                    opt.value = img.path;
                    const file = String(img.path || '').split('/').pop();
                    const label = img.label && img.label !== 'unknown' ? ' · ' + img.label : '';
                    opt.textContent = '#' + img.index + ' · ' + file + label;
                    opt.dataset.source = 'uploaded';
                    sel.appendChild(opt);
                });
                if (!data.images || data.images.length === 0) {
                    sel.innerHTML = '<option value="">No images found in this dataset</option>';
                } else if (keep && [...sel.options].some(o => o.value === keep)) {
                    sel.value = keep;
                }
            }).catch(function() {
                document.getElementById('uc1ImageSelect').innerHTML = '<option value="">Failed to load images</option>';
            });
        }

        function loadUC1Image() {
            const sel = document.getElementById('uc1ImageSelect');
            if (!sel.value) return;
            const path = sel.value.split('/').map(function(p) { return encodeURIComponent(p); }).join('/');
            const primary = '/api/xai/uc1/uploaded-image/' + path;
            const fallbackPath = '/api/xai/uc1/image/' + path;
            const box = document.getElementById('uc1ImageBox');
            box.innerHTML = '';
            const img = document.createElement('img');
            img.style.maxWidth = '100%';
            img.style.maxHeight = '400px';
            img.onerror = function() {
                img.onerror = null;
                img.src = fallbackPath;
            };
            img.src = primary;
            box.appendChild(img);
        }

        function getUC1ImageRef() {
            const sel = document.getElementById('uc1ImageSelect');
            const v = sel && sel.value;
            if (!v) return '';
            if (v.startsWith('train/')) {
                return 'minio://uc1-robotics/' + v;
            }
            if (v.includes('/') || getCurrentDatasetType() === 'folder') {
                return 'local://uploads/' + v;
            }
            return 'minio://uc1-robotics/' + PSX_USER_ID + '/' + v;
        }

        function runUC1Predict() {
            const ref = getUC1ImageRef();
            if (!ref) return toast('Select an image first', 'warning');
            const selection = window.currentSelection;
            showXAISpinner('Running object detection...');
            fetch('/api/xai/uc1/predict', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({image_ref: ref}) })
                .then(r => r.json()).then(data => {
                    hideXAISpinner();
                if (selection !== window.currentSelection) return;
                    if (data.error) throw new Error(data.error);
                    const dets = (data.detections || [[]])[0];
                    if (!dets.length) {
                        document.getElementById('uc1DetTable').innerHTML = '<div class="xai-notice warning">No objects detected in this image, so there is nothing to explain. Try another image.</div>';
                        return;
                    }
                    const cur = parseInt(document.getElementById('uc1DetIdx').value) || 0;
                    let html = '<div style="font-size:0.75rem; color:var(--text-muted); margin-bottom:4px;">Click a detection to explain it.</div>'
                        + '<table style="width:100%; border-collapse:collapse; font-size:0.8rem;">'
                        + '<tr style="background:#f0f0f0;"><th style="padding:4px;">#</th><th>Object</th><th>Confidence</th><th title="x1, y1, x2, y2 as a fraction of the image">Box</th></tr>';
                    dets.forEach((d, i) => {
                        html += '<tr class="det-row' + (i === cur ? ' selected' : '') + '" data-idx="' + i + '" tabindex="0">'
                            + '<td style="padding:4px; text-align:center;">' + i + '</td><td>' + xaiEsc(d.class_name) + '</td>'
                            + '<td>' + (d.confidence * 100).toFixed(1) + '%</td>'
                            + '<td style="color:var(--text-muted);">' + d.bbox.map(v => v.toFixed(2)).join(', ') + '</td></tr>';
                    });
                    html += '</table>';
                    const box = document.getElementById('uc1DetTable');
                    box.innerHTML = html;
                    box.querySelectorAll('.det-row').forEach(row => {
                        const pick = () => {
                            document.getElementById('uc1DetIdx').value = row.dataset.idx;
                            box.querySelectorAll('.det-row').forEach(r => r.classList.toggle('selected', r === row));
                        };
                        row.onclick = pick;
                        row.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } };
                    });
                }).catch(e => {
                hideXAISpinner();
                if (selection === window.currentSelection) showRetry('uc1DetTable', friendlyError(e.message, ''), runUC1Predict);
            });
        }

        function runUC1Saliency() {
            const ref = getUC1ImageRef();
            if (!ref) return toast('Select an image first', 'warning');
            const ps = document.getElementById('uc1PatchStride').value.split(',');
            const selection = window.currentSelection;
            showXAISpinner('Computing saliency (may take 30s+)...');
            fetch('/api/xai/uc1/saliency', {
                method:'POST', headers:{'Content-Type':'application/json'},
                body: JSON.stringify({
                    image_ref: ref,
                    detection_index: parseInt(document.getElementById('uc1DetIdx').value),
                    patch_size: parseInt(ps[0]),
                    stride: parseInt(ps[1]),
                    iou_thres: parseFloat(document.getElementById('uc1IoU').value)
                })
            }).then(r => r.json()).then(data => {
                hideXAISpinner();
                if (selection !== window.currentSelection) return;
                if (data.error) throw new Error(data.error);
                document.getElementById('uc1SaliencyBox').innerHTML = '<img src="data:image/png;base64,' + data.result + '" style="max-width:100%; max-height:400px;">';
                const refEl = document.getElementById('uc1StorageRef');
                refEl.textContent = data.storage_ref ? '✓ Saved to the shared EXTRA-BRAIN storage' : '';
                refEl.title = data.storage_ref || '';
            }).catch(e => {
                hideXAISpinner();
                if (selection === window.currentSelection) showRetry('uc1SaliencyBox', friendlyError(e.message, 'saliency'), runUC1Saliency);
            });
        }

        // ── UC2 ──
        function showMethod(method) {
            for (const button of document.querySelectorAll('#methodSwitch button')) {
                button.setAttribute('aria-pressed', button.dataset.method === method);
            }
            document.getElementById('limeMethod').hidden = method === 'occlusion';
            document.getElementById('occlusionMethod').hidden = method === 'lime';
            document.getElementById('compareHint').hidden = method !== 'both';
            document.getElementById('wordMethods').classList.toggle('compare', method === 'both');
        }

        function stepArticle(delta) {
            loadUC2Sample(Number(document.getElementById('uc2SampleIdx').value) + delta);
        }

        let sampleRequest = 0;
        function loadUC2Samples() {
            articleSelection = window.currentSelection;
            exportStarted = false;
            const request = ++sampleRequest;
            xaiTextRef = '';
            xaiSamples = [];
            const picker = document.getElementById('articlePicker');
            picker.disabled = true;
            picker.replaceChildren();
            loadUC2Sample(0);
            for (const id of ['uc2Meta', 'uc2TrueLabel', 'exportState']) document.getElementById(id).replaceChildren();
            document.getElementById('uc2TextBox').innerHTML = '<span class="spinner spinner-inline"></span>Loading articles…';
            fetch('/api/xai/persample/samples?n=500')
                .then(function(r) { return r.json(); })
                .then(function(data) {
                    if (request !== sampleRequest) return;
                    if (data.error) throw new Error(data.error);
                    xaiSamples = data.samples || [];
                    const choices = xaiSamples.map((sample, index) => {
                        const excerpt = String(sample.text || '').trim().replace(/\s+/g, ' ');
                        const title = excerpt.length > 84 ? excerpt.slice(0, 84) + '…' : excerpt;
                        return new Option([index + 1, sample.asset, sample.date, title || '(empty)'].filter(Boolean).join(' · '), index);
                    });
                    picker.replaceChildren(...choices);
                    picker.disabled = !choices.length;
                    var maxIdx = Math.max(0, xaiSamples.length - 1);
                    document.getElementById('uc2MaxLabel').textContent = maxIdx;
                    document.getElementById('uc2SampleIdx').max = maxIdx;
                    if (xaiSamples.length > 0) {
                        loadUC2Sample(0);
                        prepareWordExplanations();
                    } else {
                        document.getElementById('uc2TextBox').textContent = 'No text samples found in this dataset.';
                    }
                })
                .catch(function(err) {
                    if (request === sampleRequest) showRetry('uc2TextBox', 'Failed to load samples. ' + friendlyError(err.message), loadUC2Samples);
                });
        }

        function prepareWordExplanations() {
            if (document.getElementById('mainTabPerSample').classList.contains('active') &&
                xaiSamples.length && !exportStarted) exportForXAI();
        }

        function exportForXAI() {
            exportStarted = true;
            const request = sampleRequest;
            const state = document.getElementById('exportState');
            state.innerHTML = '<span class="spinner spinner-inline"></span>Preparing the CSV for word explanations…';
            fetch('/api/xai/persample/export-csv', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}' })
                .then(function(r) { return r.json(); })
                .then(function(data) {
                    if (request !== sampleRequest) return;
                    if (!data.text_ref) throw new Error('Export failed');
                    xaiTextRef = data.text_ref;
                    state.replaceChildren();
                })
                .catch(function(err) { if (request === sampleRequest) showRetry('exportState', 'CSV export failed. Word explanations need the export.', exportForXAI); });
        }

        function loadUC2Sample(idx) {
            idx = Math.max(0, Math.min(parseInt(idx) || 0, Math.max(0, xaiSamples.length - 1)));
            const count = xaiSamples.length;
            document.getElementById('articlePicker').value = String(idx);
            document.getElementById('articlePrevious').disabled = idx === 0;
            document.getElementById('articleNext').disabled = idx >= count - 1;
            document.getElementById('articleCount').textContent = count ? (idx + 1) + ' of ' + count : '';
            document.getElementById('uc2IdxInput').value = idx;
            document.getElementById('uc2IdxInput').max = Math.max(0, xaiSamples.length - 1);
            document.getElementById('uc2SampleIdx').value = idx;
            if (idx < xaiSamples.length) {
                var s = xaiSamples[idx];
                document.getElementById('uc2TextBox').textContent = s.text || '(empty)';
                var parsed = parseSentimentLabel(s.sentiment);
                document.getElementById('uc2Meta').innerHTML = [s.asset, s.date, s.source].filter(Boolean)
                    .map(v => '<span class="chip">' + xaiEsc(v) + '</span>').join('');
                document.getElementById('uc2TrueLabel').innerHTML = '<strong>Dataset label:</strong> '
                    + (parsed ? xaiEsc(parsed.text) : '<em>none</em>');
            }
            document.getElementById('uc2OcclusionResult').innerHTML = '';
            document.getElementById('uc2LimeResult').innerHTML = '';
            document.getElementById('uc2PredBar').style.display = 'none';
            document.getElementById('uc2PredictionError').replaceChildren();
            document.getElementById('bxResult').replaceChildren();
            bxUpdateVarLink();
        }

        function showRetry(id, message, retry) {
            const notice = document.createElement('div');
            notice.className = 'xai-notice error';
            notice.setAttribute('role', 'alert');
            notice.textContent = message + ' ';
            const button = document.createElement('button');
            button.className = 'btn btn-secondary btn-sm';
            button.textContent = 'Retry';
            button.onclick = retry;
            notice.append(button);
            document.getElementById(id).replaceChildren(notice);
        }

        function runUC2Predict() {
            const idx = parseInt(document.getElementById('uc2SampleIdx').value);
            if (idx >= xaiSamples.length) return;
            const text = xaiSamples[idx].text;
            const sample = xaiSamples[idx];
            document.getElementById('uc2PredictionError').replaceChildren();
            showXAISpinner('Running FinBERT prediction...');
            fetch('/api/xai/uc2/predict', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({text}) })
                .then(r => r.json()).then(data => {
                    hideXAISpinner();
                    if (sample !== xaiSamples[document.getElementById('uc2SampleIdx').value]) return;
                    const p = data.predictions?.[0];
                    if (!p || data.error) throw new Error('Missing prediction');
                    document.getElementById('uc2PosScore').textContent = ((p.positive || 0) * 100).toFixed(1) + '%';
                    document.getElementById('uc2NegScore').textContent = ((p.negative || 0) * 100).toFixed(1) + '%';
                    document.getElementById('uc2NeuScore').textContent = ((p.neutral || 0) * 100).toFixed(1) + '%';
                    // Compare the model's top class with the dataset label
                    const scores = { positive: p.positive || 0, negative: p.negative || 0, neutral: p.neutral || 0 };
                    const predCls = Object.keys(scores).reduce((a, b) => scores[a] >= scores[b] ? a : b);
                    const label = parseSentimentLabel(xaiSamples[idx].sentiment);
                    const bar = document.getElementById('uc2PredBar');
                    const confidence = document.getElementById('uc2Confidence');
                    confidence.value = scores[predCls];
                    confidence.className = predCls;
                    document.getElementById('uc2ConfidenceLabel').textContent = 'Confidence · ' + predCls + ' · ' + (scores[predCls] * 100).toFixed(1) + '%';
                    let badge = document.getElementById('uc2AgreeBadge');
                    if (!badge) {
                        badge = document.createElement('div');
                        badge.id = 'uc2AgreeBadge';
                        bar.appendChild(badge);
                    }
                    if (label && label.cls) {
                        const agree = label.cls === predCls;
                        badge.innerHTML = 'FinBERT predicts <strong>' + predCls + '</strong> (' + (scores[predCls] * 100).toFixed(1) + '%)'
                            + '<span class="agree-badge ' + (agree ? 'ok' : 'bad') + '">'
                            + (agree ? '✓ agrees with label' : '✗ disagrees with label (' + label.cls + ')') + '</span>'
                            + (agree ? '' : '<div style="margin-top:4px; color:var(--text-muted);">Worth explaining: occlusion and LIME below show which words pushed the model away from the label.</div>');
                    } else {
                        badge.innerHTML = 'FinBERT predicts <strong>' + predCls + '</strong> (' + (scores[predCls] * 100).toFixed(1) + '%)';
                    }
                    bar.style.display = 'block';
                }).catch(() => {
                hideXAISpinner();
                if (sample === xaiSamples[document.getElementById('uc2SampleIdx').value])
                    showRetry('uc2PredictionError', 'Prediction is unavailable for this sample. Please try again.', runUC2Predict);
            });
        }

        function renderWordScores(container, wordScores, title, text) {
            // Theme colours (chart_theme.POSITIVE / NEGATIVE); text stays in ink colours.
            // The API returns contributions to the winning class, not polarity.
            const negative = /negative$/i.test(title);
            const neutral = /neutral$/i.test(title);
            const POS = neutral ? 'var(--neutral)' : 'var(--positive)', NEG = neutral ? 'var(--primary-rgb)' : 'var(--negative)';
            const direction = score => negative ? -score : score;
            const maxScore = Math.max(...wordScores.map(w => Math.abs(w.importance)), 0.001);
            const wordMap = Object.create(null);
            wordScores.forEach(w => { wordMap[w.word] = w.importance; });
            const words = wordScores[0] && wordScores[0].index !== undefined
                ? wordScores.slice().sort((a, b) => a.index - b.index).map(w => w.word)
                : text.split(' ');
            const spans = words.map(word => {
                const score = direction(wordMap[word] || 0);
                // Capped at 0.35 so dark text stays readable on the strongest tint
                const a = (0.08 + 0.27 * Math.min(1, Math.abs(score) / maxScore)).toFixed(2);
                const bg = score > 0 ? 'rgba(' + POS + ',' + a + ')' : score < 0 ? 'rgba(' + NEG + ',' + a + ')' : 'transparent';
                return '<span class="xai-word" style="background:' + bg + ';" title="' + direction(score).toFixed(4) + '">' + xaiEsc(word) + '</span>';
            }).join(' ');

            const top15 = wordScores.slice().sort((a, b) => Math.abs(b.importance) - Math.abs(a.importance)).slice(0, 15);
            const bars = top15.map(w => {
                const pct = (Math.abs(w.importance) / maxScore * 100).toFixed(1);
                const cls = direction(w.importance) >= 0 ? 'pos' : 'neg';
                return '<div class="ws-row"><span class="ws-word" title="' + xaiEsc(w.word) + '">' + xaiEsc(w.word) + '</span>'
                    + '<div class="ws-track"><div class="ws-bar ' + cls + '" style="width:' + pct + '%;"></div></div>'
                    + '<span class="ws-val">' + (w.importance >= 0 ? '+' : '') + w.importance.toFixed(3) + '</span></div>';
            }).join('');

            container.classList.toggle('neutral-target', neutral);
            container.innerHTML = '<h4 class="subhead">' + xaiEsc(title) + '</h4>'
                + '<div class="ws-text">' + spans + '</div>'
                + '<div class="ws-legend"><span><i class="ws-swatch pos"></i>' + (neutral ? '+ Toward neutral' : 'Green toward positive') +
                  '</span><span><i class="ws-swatch neg"></i>' + (neutral ? '− Away from neutral' : 'Red toward negative') + '</span></div>'
                + '<h4 class="subhead">Top words</h4><p>+ supports the predicted class. − weakens it.</p>'
                + bars;
        }

        function runUC2Occlusion() {
            var idx = parseInt(document.getElementById('uc2SampleIdx').value);
            if (idx >= xaiSamples.length) return toast('No sample selected', 'warning');
            if (!xaiTextRef) return toast('Dataset not exported yet. Please wait or reload the tab.', 'warning');

            const sample = xaiSamples[idx];
            document.getElementById('uc2OcclusionResult').replaceChildren();
            showXAISpinner('Computing occlusion importance...');
            fetch('/api/xai/uc2/occlusion', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ text_ref: xaiTextRef, sample_index: idx })
            })
            .then(function(r) { return r.json(); })
            .then(function(data) {
                hideXAISpinner();
                if (sample !== xaiSamples[document.getElementById('uc2SampleIdx').value]) return;
                if (data.error || !data.result) throw new Error('Missing explanation');
                var res = data.result || {};
                var text = xaiSamples[idx] ? xaiSamples[idx].text : '';
                renderWordScores(document.getElementById('uc2OcclusionResult'), res.word_scores || [], 'Occlusion — ' + (res.target_class || ''), text);
            })
            .catch(() => {
                hideXAISpinner();
                if (sample === xaiSamples[document.getElementById('uc2SampleIdx').value])
                    showRetry('uc2OcclusionResult', 'Occlusion is unavailable for this sample. Please try again.', runUC2Occlusion);
            });
        }

        function runUC2Lime() {
            var idx = parseInt(document.getElementById('uc2SampleIdx').value);
            if (idx >= xaiSamples.length) return toast('No sample selected', 'warning');
            if (!xaiTextRef) return toast('Dataset not exported yet. Please wait or reload the tab.', 'warning');
            var numF = parseInt(document.getElementById('uc2LimeFeatures').value);
            var numS = parseInt(document.getElementById('uc2LimeSamples').value);

            const sample = xaiSamples[idx];
            document.getElementById('uc2LimeResult').replaceChildren();
            showXAISpinner('Computing LIME (may take 20s)...');
            fetch('/api/xai/uc2/lime', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ text_ref: xaiTextRef, sample_index: idx, num_features: numF, num_samples: numS })
            })
            .then(function(r) { return r.json(); })
            .then(function(data) {
                hideXAISpinner();
                if (sample !== xaiSamples[document.getElementById('uc2SampleIdx').value]) return;
                if (data.error || !data.result) throw new Error('Missing explanation');
                var res = data.result || {};
                var text = xaiSamples[idx] ? xaiSamples[idx].text : '';
                renderWordScores(document.getElementById('uc2LimeResult'), res.word_scores || [], 'LIME — ' + (res.target_class || ''), text);
            })
            .catch(() => {
                hideXAISpinner();
                if (sample === xaiSamples[document.getElementById('uc2SampleIdx').value])
                    showRetry('uc2LimeResult', 'LIME is unavailable for this sample. Please try again.', runUC2Lime);
            });
        }

        // ── UC3 ──
        const UC3_BUCKET = 'uc3-telecom';
        let uc3LastInstanceResult = null;

        function uc3DatasetRef(dataset) {
            return 'minio://' + UC3_BUCKET + '/datasets/' + dataset;
        }
        function uc3InstanceRef(dataset, instance) {
            return 'minio://' + UC3_BUCKET + '/datasets/' + dataset + '/' + instance;
        }

        function loadUC3Instances() {
            loadUC3Datasets();
        }

        function loadUC3Datasets() {
            const sel = document.getElementById('uc3DatasetSelect');
            if (!sel) return;
            sel.innerHTML = '<option value="">Loading...</option>';
            fetch('/api/xai/uc3/datasets')
                .then(function(r) { return r.json(); })
                .then(function(data) {
                    const datasets = data.datasets || [];
                    sel.innerHTML = '';
                    if (!datasets.length) {
                        sel.innerHTML = '<option value="">No datasets — seed uc3-telecom/datasets/…</option>';
                        document.getElementById('uc3Meta').innerHTML = '<div class="xai-notice warning">' + xaiEsc(data.error ? friendlyError(data.error) : 'No telecom instances found in storage yet.') + '</div>';
                        return;
                    }
                    datasets.forEach(function(id) {
                        const opt = document.createElement('option');
                        opt.value = id;
                        opt.textContent = id;
                        sel.appendChild(opt);
                    });
                    document.getElementById('uc3Meta').textContent = '';
                    onUC3DatasetChange();
                })
                .catch(function(e) {
                    sel.innerHTML = '<option value="">Failed to load</option>';
                    document.getElementById('uc3Meta').textContent = friendlyError(e.message);
                });
        }

        function onUC3DatasetChange() {
            const dataset = document.getElementById('uc3DatasetSelect').value;
            const sel = document.getElementById('uc3InstanceSelect');
            if (!dataset) {
                sel.innerHTML = '<option value="">-- select dataset first --</option>';
                return;
            }
            sel.innerHTML = '<option value="">Loading...</option>';
            fetch('/api/xai/uc3/datasets/' + encodeURIComponent(dataset) + '/instances')
                .then(function(r) { return r.json(); })
                .then(function(data) {
                    const instances = data.instances || [];
                    sel.innerHTML = '';
                    if (!instances.length) {
                        sel.innerHTML = '<option value="">No instances in this dataset</option>';
                        return;
                    }
                    instances.forEach(function(id) {
                        const opt = document.createElement('option');
                        opt.value = id;
                        opt.textContent = id;
                        sel.appendChild(opt);
                    });
                })
                .catch(function(e) {
                    sel.innerHTML = '<option value="">Failed</option>';
                    document.getElementById('uc3Meta').textContent = friendlyError(e.message);
                });
        }

        function showUC3PlotCard(box, title, ref) {
            const card = document.createElement('div');
            card.className = 'uc3-plot-card';
            card.innerHTML = '<div class="uc3-plot-head"><h4 class="subhead">' + xaiEsc(title) + '</h4>'
                + '<span class="uc3-plot-hint">Click the chart to enlarge</span></div><div class="uc3-img loading-row">Loading chart…</div>';
            box.appendChild(card);
            const imgHost = card.querySelector('.uc3-img');
            fetch('/api/xai/uc3/plot?ref=' + encodeURIComponent(ref))
                .then(function(r) { return r.json(); })
                .then(function(j) {
                    if (j.error) {
                        imgHost.innerHTML = '<div class="xai-notice error">' + xaiEsc(friendlyError(j.error)) + '</div>';
                        return;
                    }
                    imgHost.classList.remove('loading-row');
                    imgHost.innerHTML = '';
                    const img = document.createElement('img');
                    img.src = 'data:image/png;base64,' + j.image;
                    img.alt = title;
                    img.tabIndex = 0;
                    img.className = 'uc3-plot-img';
                    img.onclick = function() { openUC3Lightbox(img.src, title); };
                    img.onkeydown = function(ev) { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); openUC3Lightbox(img.src, title); } };
                    imgHost.appendChild(img);
                })
                .catch(function(e) {
                    imgHost.innerHTML = '<div class="xai-notice error">' + xaiEsc(friendlyError(e.message)) + '</div>';
                });
        }

        function openUC3Lightbox(src, title) {
            let lb = document.getElementById('uc3Lightbox');
            if (!lb) {
                lb = document.createElement('div');
                lb.id = 'uc3Lightbox';
                lb.className = 'lightbox';
                lb.setAttribute('role', 'dialog');
                lb.setAttribute('aria-modal', 'true');
                lb.innerHTML = '<div class="lightbox-bar"><span class="lightbox-title"></span>'
                    + '<button type="button" class="btn btn-secondary lightbox-close">Close</button></div>'
                    + '<div class="lightbox-body"><img alt=""></div>';
                document.body.appendChild(lb);
                const close = function() { lb.style.display = 'none'; document.removeEventListener('keydown', lb._esc); };
                lb._close = close;
                lb._esc = function(ev) { if (ev.key === 'Escape') close(); };
                lb.querySelector('.lightbox-close').onclick = close;
                lb.onclick = function(ev) { if (ev.target === lb || ev.target.classList.contains('lightbox-body')) close(); };
            }
            lb.querySelector('.lightbox-title').textContent = title;
            lb.querySelector('img').src = src;
            lb.querySelector('img').alt = title;
            lb.style.display = 'flex';
            document.addEventListener('keydown', lb._esc);
            lb.querySelector('.lightbox-close').focus();
        }

        function setUC3Metrics(items) {
            const el = document.getElementById('uc3Metrics');
            el.style.display = 'grid';
            el.innerHTML = items.map(function(it) {
                return '<div style="background:var(--surface-muted); border-radius:8px; padding:10px; text-align:center;">'
                    + '<div style="font-size:0.7rem; color:var(--text-muted);">' + it.label + '</div>'
                    + '<div style="font-size:1.1rem; font-weight:700; color:var(--primary);">' + it.value + '</div></div>';
            }).join('');
        }

        function renderUC3TextBlocks(textObj) {
            const host = document.getElementById('uc3Text');
            if (!textObj || typeof textObj !== 'object') {
                host.innerHTML = '';
                return;
            }
            const titles = {
                summary: 'Summary',
                overview: 'Overview',
                nearest_stat: 'Compared with the nearest-server baseline',
                greedy_stat: 'Compared with the greedy baseline',
            };
            const order = ['summary', 'overview', 'nearest_stat', 'greedy_stat'];
            const keys = Object.keys(textObj).sort(function(a, b) {
                const ia = order.indexOf(a), ib = order.indexOf(b);
                return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
            });
            host.innerHTML = keys.map(function(k) {
                const title = titles[k] || k.replace(/_/g, ' ').replace(/^./, function(c) { return c.toUpperCase(); });
                return '<details class="uc3-text"' + (k === 'summary' ? ' open' : '') + '><summary>' + xaiEsc(title) + '</summary>'
                    + '<pre>' + xaiEsc(textObj[k] || '') + '</pre></details>';
            }).join('');
        }

        function fillUC3UeSelect() {
            if (!uc3LastInstanceResult || !uc3LastInstanceResult.summary) return;
            const ues = uc3LastInstanceResult.summary.ues || [];
            const filter = document.getElementById('uc3UeFilter').value || 'All';
            const groups = {
                'All': ues,
                'Served': ues.filter(function(u) { return u.served; }),
                'Unserved': ues.filter(function(u) { return !u.served; }),
                'Not on nearest': ues.filter(function(u) { return u.served && !u.is_nearest; }),
                'Critical': ues.filter(function(u) { return u.served && u.fragility_level === 'CRITICAL'; }),
            };
            const list = groups[filter] || ues;
            const sel = document.getElementById('uc3UeSelect');
            sel.innerHTML = '';
            list.forEach(function(u) {
                const opt = document.createElement('option');
                opt.value = u.ue_id;
                opt.textContent = u.served
                    ? ('UE ' + u.ue_id + ' — S' + u.server + ' · ' + u.fragility_level)
                    : ('UE ' + u.ue_id + ' — unserved · ' + (u.reason || ''));
                sel.appendChild(opt);
            });
        }

        function setupUC3UePicker(result) {
            uc3LastInstanceResult = result;
            const section = document.getElementById('uc3UeSection');
            section.style.display = 'block';
            const filter = document.getElementById('uc3UeFilter');
            filter.innerHTML = ['All','Served','Unserved','Not on nearest','Critical']
                .map(function(g) { return '<option value="' + g + '">' + g + '</option>'; }).join('');
            fillUC3UeSelect();
        }

        function runUC3Global() {
            const dataset = document.getElementById('uc3DatasetSelect').value;
            if (!dataset) return toast('Select a dataset first.', 'warning');
            document.getElementById('uc3UeSection').style.display = 'none';
            const selection = window.currentSelection;
            showXAISpinner('Analysing every instance of the dataset…');
            fetch('/api/xai/uc3/global', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ dataset_ref: uc3DatasetRef(dataset) })
            })
            .then(function(r) { return r.json().then(function(j) { return { ok: r.ok, body: j }; }); })
            .then(function(res) {
                hideXAISpinner();
                if (selection !== window.currentSelection) return;
                if (!res.ok || res.body.error) throw new Error(res.body.error || res.body.detail || 'Analysis failed');
                const result = res.body.result || {};
                const n = result.nearest_stat && result.nearest_stat.average || {};
                const g = result.greedy_stat && result.greedy_stat.average || {};
                setUC3Metrics([
                    { label: 'Instances', value: result.n_instances },
                    { label: 'UEs served (avg)', value: (n.pct_served != null ? n.pct_served.toFixed(1) : '-') + '%' },
                    { label: 'On nearest (avg)', value: (n.pct_nearest != null ? n.pct_nearest.toFixed(1) : '-') + '%' },
                    { label: 'Critical (avg)', value: (n.pct_critical != null ? n.pct_critical.toFixed(1) : '-') + '%' },
                    { label: 'Greedy match (avg)', value: (g.pct_matching != null ? g.pct_matching.toFixed(1) : '-') + '%' },
                ]);
                const box = document.getElementById('uc3Results');
                box.innerHTML = '';
                const plots = (result.plots) || {};
                if (plots.nearest_stat) showUC3PlotCard(box, 'Nearest-stat', plots.nearest_stat);
                if (plots.greedy_stat) showUC3PlotCard(box, 'Greedy-stat', plots.greedy_stat);
                renderUC3TextBlocks(result.text);
                document.getElementById('uc3Meta').textContent = res.body.storage_ref ? '✓ Saved to the shared EXTRA-BRAIN storage' : '';
            })
            .catch(e => {
                hideXAISpinner();
                if (selection === window.currentSelection) showRetry('uc3Results', friendlyError(e.message, ''), runUC3Global);
            });
        }

        function runUC3Instance() {
            const dataset = document.getElementById('uc3DatasetSelect').value;
            const instance = document.getElementById('uc3InstanceSelect').value;
            if (!dataset || !instance) return toast('Select a dataset and instance.', 'warning');
            const selection = window.currentSelection;
            showXAISpinner('Analysing instance…');
            fetch('/api/xai/uc3/instance', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ instance_ref: uc3InstanceRef(dataset, instance) })
            })
            .then(function(r) { return r.json().then(function(j) { return { ok: r.ok, body: j }; }); })
            .then(function(res) {
                hideXAISpinner();
                if (selection !== window.currentSelection) return;
                if (!res.ok || res.body.error) throw new Error(res.body.error || res.body.detail || 'Analysis failed');
                const result = res.body.result || {};
                const summary = result.summary || {};
                const solution = (result.overview && result.overview.solution) || {};
                const nServers = (result.overview && result.overview.input && result.overview.input.n_servers) || '?';
                const nearest = result.nearest_stat || {};
                const greedy = result.greedy_stat || {};
                setUC3Metrics([
                    { label: 'UEs served', value: (summary.n_served || 0) + ' / ' + (summary.n_ues || 0) },
                    { label: 'Active servers', value: (solution.n_active_servers || 0) + ' / ' + nServers },
                    { label: 'On nearest', value: (nearest.pct_nearest != null ? nearest.pct_nearest.toFixed(1) : '-') + '%' },
                    { label: 'Critical', value: (nearest.pct_critical != null ? nearest.pct_critical.toFixed(1) : '-') + '%' },
                    { label: 'Greedy match', value: (greedy.pct_matching != null ? greedy.pct_matching.toFixed(1) : '-') + '%' },
                ]);
                const box = document.getElementById('uc3Results');
                box.innerHTML = '';
                const plots = result.plots || {};
                if (plots.solution) showUC3PlotCard(box, 'Solution', plots.solution);
                if (plots.input) showUC3PlotCard(box, 'Problem input', plots.input);
                renderUC3TextBlocks(result.text);
                document.getElementById('uc3Meta').textContent = res.body.storage_ref ? '✓ Saved to the shared EXTRA-BRAIN storage' : '';
                setupUC3UePicker(result);
            })
            .catch(e => {
                hideXAISpinner();
                if (selection === window.currentSelection) showRetry('uc3Results', friendlyError(e.message, ''), runUC3Instance);
            });
        }

        function runUC3Ue() {
            const dataset = document.getElementById('uc3DatasetSelect').value;
            const instance = document.getElementById('uc3InstanceSelect').value;
            const ueId = parseInt(document.getElementById('uc3UeSelect').value, 10);
            if (!dataset || !instance || isNaN(ueId)) return toast('Select dataset, instance and UE.', 'warning');
            const selection = window.currentSelection;
            showXAISpinner('Explaining UE ' + ueId + '…');
            fetch('/api/xai/uc3/ue', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({ instance_ref: uc3InstanceRef(dataset, instance), ue_id: ueId })
            })
            .then(function(r) { return r.json().then(function(j) { return { ok: r.ok, body: j }; }); })
            .then(function(res) {
                hideXAISpinner();
                if (selection !== window.currentSelection) return;
                const host = document.getElementById('uc3UeResult');
                if (!res.ok || res.body.error) throw new Error(res.body.error || res.body.detail || 'Analysis failed');
                const result = res.body.result || {};
                const text = result.text || {};
                if (result.served) {
                    const a = result.assignment || {};
                    const f = result.fragility || {};
                    const lvl = String(f.fragility_level || '');
                    host.innerHTML = '<div class="uc3-ue-card">'
                        + '<div class="uc3-ue-head">UE ' + xaiEsc(result.ue_id) + ' → S' + xaiEsc(a.assigned_server)
                        + (lvl ? '<span class="agree-badge ' + (lvl === 'CRITICAL' ? 'bad' : 'ok') + '">fragility ' + xaiEsc(lvl) + '</span>' : '') + '</div>'
                        + '<h5 class="subhead">Why this server?</h5><pre>' + xaiEsc(text.assignment || '') + '</pre>'
                        + '<h5 class="subhead">How fragile?</h5><pre>' + xaiEsc(text.fragility || '') + '</pre>'
                        + '</div>';
                } else {
                    host.innerHTML = '<div class="uc3-ue-card unserved">'
                        + '<div class="uc3-ue-head">UE ' + xaiEsc(result.ue_id) + '<span class="agree-badge bad">unserved</span></div>'
                        + '<pre>' + xaiEsc(text.rejection || '') + '</pre></div>';
                }
            })
            .catch(e => {
                hideXAISpinner();
                if (selection === window.currentSelection) showRetry('uc3UeResult', friendlyError(e.message, ''), runUC3Ue);
            });
        }
