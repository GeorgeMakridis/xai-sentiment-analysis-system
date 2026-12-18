/* EXTRA-BRAIN XAI dashboard: dashboard.js (moved out of index.html) */
        const currentUsername = window.XAI_CONFIG.username;
        document.addEventListener('DOMContentLoaded', function() {
            const usernameElement = document.getElementById('username');
            const userAvatar = document.getElementById('userAvatar');
            if (usernameElement) usernameElement.textContent = currentUsername;
            if (userAvatar) userAvatar.textContent = currentUsername.charAt(0).toUpperCase();
            // Keep datasets first. The type override is an advanced control.
            document.querySelectorAll('.sidebar-section').forEach(sec => {
                if (sec.querySelector('#dataTypeText') ||
                    (sec.querySelector('#dataFile') && window.matchMedia('(max-width: 768px)').matches)) {
                    toggleSection(sec.querySelector('h3'));
                }
            });
            offerLastDataset();
        });
        
        let uploadedData = null;
        let selectionRequest = 0;
        
        function setupFileUpload(inputId, uploadAreaId, statusId, endpoint) {
            const input = document.getElementById(inputId);
            const area = document.getElementById(uploadAreaId);
            const status = document.getElementById(statusId);
            input.addEventListener('change', (e) => { if (e.target.files[0]) uploadFile(e.target.files[0], endpoint, status); });
            area.addEventListener('dragover', (e) => { e.preventDefault(); area.classList.add('dragover'); });
            area.addEventListener('dragleave', () => area.classList.remove('dragover'));
            area.addEventListener('drop', (e) => {
                e.preventDefault();
                area.classList.remove('dragover');
                if (e.dataTransfer.files[0]) { input.files = e.dataTransfer.files; uploadFile(e.dataTransfer.files[0], endpoint, status); }
            });
            area.addEventListener('click', () => input.click());
            area.addEventListener('keydown', event => {
                if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
            });
        }
        
        function uploadImageFolder(files, zipFile, statusElement) {
            const controls = statusElement.closest('.sidebar-section').querySelectorAll('button, input');
            const formData = new FormData();
            if (zipFile) {
                formData.append('zip_file', zipFile);
            } else if (files && files.length) {
                const paths = [];
                for (let i = 0; i < files.length; i++) {
                    formData.append('files', files[i], files[i].webkitRelativePath || files[i].name);
                    paths.push(files[i].webkitRelativePath || files[i].name);
                }
                formData.append('paths', paths.join('\n'));
            } else {
                statusElement.innerHTML = '<div class="status error">No folder files selected</div>';
                return;
            }
            statusElement.innerHTML = '<div class="status loading"><span class="spinner spinner-inline" aria-hidden="true"></span>Uploading image folder...</div>';
            controls.forEach(el => el.disabled = true);
            fetch('/api/upload-image-dataset', { method: 'POST', body: formData })
                .then(r => r.json())
                .then(data => {
                    if (data.error) throw new Error(data.error);
                    else {
                        statusElement.innerHTML = `<div class="status success">${data.message}</div>`;
                        useUploadedDataset(data);
                        if (data.data_summary) {
                            const ds = data.data_summary;
                            if (ds.shape && Array.isArray(ds.shape) && ds.shape.length >= 2)
                                document.getElementById('dataShape').textContent = `${ds.shape[0].toLocaleString()} × ${ds.shape[1]}`;
                            if (ds.columns && Array.isArray(ds.columns)) document.getElementById('totalColumns').textContent = ds.columns.length;
                            document.getElementById('summaryStats').style.display = 'block';
                            updateUIForDataType(ds.data_type || 'image');
                            loadDataStatistics();
                        }
                        refreshDatasets();
                    }
                })
                .catch(err => showRetry(statusElement.id, 'Upload failed. ' + friendlyError(err.message), () => uploadImageFolder(files, zipFile, statusElement)))
                .finally(() => controls.forEach(el => el.disabled = false));
        }

        function uploadFile(file, endpoint, statusElement) {
            const controls = statusElement.closest('.sidebar-section').querySelectorAll('button, input');
            const formData = new FormData();
            formData.append('file', file);
            formData.append('data_type', getSelectedDataType());
            statusElement.innerHTML = '<div class="status loading"><span class="spinner spinner-inline" aria-hidden="true"></span>Uploading and processing...</div>';
            controls.forEach(el => el.disabled = true);
            fetch(endpoint, { method: 'POST', body: formData })
                .then(r => r.json())
                .then(data => {
                    if (data.error) throw new Error(data.error);
                    else {
                        statusElement.innerHTML = `<div class="status success">${data.message}</div>`;
                        useUploadedDataset(data);
                        if (data.data_summary) {
                            const ds = data.data_summary;
                            if (ds.shape && Array.isArray(ds.shape) && ds.shape.length >= 2)
                                document.getElementById('dataShape').textContent = `${ds.shape[0].toLocaleString()} × ${ds.shape[1]}`;
                            if (ds.columns && Array.isArray(ds.columns)) document.getElementById('totalColumns').textContent = ds.columns.length;
                            if (ds.numeric_columns) { document.getElementById('numericColumns').textContent = ds.numeric_columns.length; document.getElementById('numericColumnsCard').style.display = 'block'; }
                            if (ds.categorical_columns) { document.getElementById('categoricalColumns').textContent = ds.categorical_columns.length; document.getElementById('categoricalColumnsCard').style.display = 'block'; }
                            if (ds.missing_values) {
                                const total = Object.values(ds.missing_values).reduce((s,v) => s + (parseInt(v)||0), 0);
                                document.getElementById('missingValues').textContent = total.toLocaleString();
                                document.getElementById('missingValuesCard').style.display = 'block';
                            }
                            document.getElementById('summaryStats').style.display = 'block';
                            updateUIForDataType(ds.data_type || 'tabular');
                            loadDataStatistics();
                        }
                    }
                })
                .catch(err => showRetry(statusElement.id, 'Upload failed. ' + friendlyError(err.message), () => uploadFile(file, endpoint, statusElement)))
                .finally(() => controls.forEach(el => el.disabled = false));
        }
        
        // The Text/Images toggle counts only when the user set it; otherwise each file is judged
        // on its own (the toggle also mirrors the previous dataset, which must not leak into the next).
        let userPickedDataType = false;
        document.querySelectorAll('input[name="dataType"]').forEach(r => r.addEventListener('change', () => { userPickedDataType = true; }));

        function guessDataType(filename) {
            if (userPickedDataType) return getSelectedDataType();
            const n = String(filename || '').toLowerCase();
            if (/mnist|_manifest\.csv$|\.(zip)$/.test(n)) return 'image';
            return 'text';
        }

        function getSelectedDataType() {
            return document.getElementById('dataTypeImage')?.checked ? 'image' : 'text';
        }
        
        // Reuse the same chart nodes when browsing. Changing a category must
        // never rerun analysis or generate a second set of stored plots.
        function resetWorkspace() {
            resetExplanationTabs();
            document.getElementById('workspaceTitle').textContent =
                plotViews[detectUseCase().uc]?.title || 'Dataset analysis';
            document.getElementById('datasetName').textContent = window.currentSelection.name;
            document.querySelectorAll('#summaryStats .stat-value').forEach(el => el.textContent = '—');
            document.getElementById('summaryStats').style.display = 'none';
            document.getElementById('datasetDetails').open = false;
            document.getElementById('resultsContainer').replaceChildren();
            document.getElementById('plotCount').hidden = true;
            document.getElementById('plotFilters').replaceChildren();
            document.getElementById('plotPicker').replaceChildren();
            document.getElementById('mainTabExplore').disabled = true;
            if (!perSampleOpen()) switchMainTab('bulk');
            else applyUseCaseView();
        }

        function setupPlotBrowser() {
            const cards = [...document.querySelectorAll('#resultsContainer .result-card')];
            const filters = document.getElementById('plotFilters');
            const picker = document.getElementById('plotPicker');
            filters.replaceChildren();
            picker.replaceChildren();
            document.getElementById('mainTabExplore').disabled = !cards.length;
            for (const group of new Set(cards.map(card => card.dataset.group))) {
                const button = document.createElement('button');
                button.className = 'btn btn-sm';
                button.textContent = group;
                button.onclick = () => {
                    for (const item of filters.children) item.setAttribute('aria-pressed', item === button);
                    picker.replaceChildren(new Option('All charts in this group', ''));
                    cards.forEach((card, index) => {
                        if (card.dataset.group === group) {
                            picker.add(new Option(card.querySelector('h4').textContent, String(index)));
                        }
                    });
                    picker.disabled = picker.options.length < 3;
                    if (picker.disabled && picker.options.length === 2) picker.selectedIndex = 1;
                    updatePlotVisibility();
                };
                filters.append(button);
            }
            if (filters.firstElementChild) filters.firstElementChild.click();
            else updatePlotVisibility();
        }

        function updatePlotVisibility() {
            const explore = document.getElementById('mainTabExplore').classList.contains('active');
            const group = document.querySelector('#plotFilters [aria-pressed="true"]')?.textContent;
            const selected = document.getElementById('plotPicker').value;
            document.getElementById('plotBrowser').hidden = !explore;
            document.getElementById('panelBulk').classList.toggle('exploring', explore);
            const cards = document.querySelectorAll('#resultsContainer .result-card');
            cards.forEach((card, i) => {
                card.hidden = explore
                    ? card.dataset.group !== group || (selected !== '' && i !== Number(selected))
                    : i >= 2;
            });
            const count = document.getElementById('plotCount');
            count.textContent = cards.length > 2 ? 'Showing 2 of ' + cards.length + ' charts' : '';
            count.hidden = explore || cards.length <= 2;
        }

        function useUploadedDataset(data) {
            selectionRequest++;
            // Upload is an overview action. Entering UC2 would export a CSV.
            switchMainTab('bulk');
            uploadedData = data;
            window.currentSelection = { kind: 'file', name: getCurrentDatasetFilename() };
            markSelectedDataset();
            resetWorkspace();
        }

        function loadDataStatistics() {
            const request = selectionRequest;
            const container = document.getElementById('resultsContainer');
            container.innerHTML = '<div class="loading-row" role="status"><span class="spinner" aria-hidden="true"></span>Building the analysis…</div>'
                + Array.from({ length: 3 }, () => '<div class="skeleton-card"><div class="skeleton skeleton-image"></div><div class="skeleton skeleton-title"></div><div class="skeleton skeleton-text"></div><div class="skeleton skeleton-text short"></div></div>').join('');
            fetch('/api/data-statistics', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ user_id: 'admin' }) })
                .then(r => r.json())
                .then(data => {
                    if (request !== selectionRequest) return;
                    if (data.error) throw new Error(data.error);
                    else { if (data.data_type) updateUIForDataType(data.data_type); displayDataStatistics(data); }
                })
                .catch(err => {
                    if (request === selectionRequest) showRetry(container.id, friendlyError(err.message), loadDataStatistics);
                });
        }

        function displayDataStatistics(data) {
            const container = document.getElementById('resultsContainer');
            container.innerHTML = '';
            const uc = detectUseCase().uc;
            const entries = routePlots(uc, data.images || [], uploadedData?.data_summary?.columns, data.overview_stats);
            updateSummaryStats({ ...data, images: entries });
            const vizTitles = { overview: 'Data Overview', sentiment_distribution: 'Sentiment Distribution', per_asset_sentiment: 'Per Asset Sentiment', keyword_insights: 'Keyword Insights', word_sentiment_associations: 'Word Sentiment Associations', asset_distribution: 'Asset Distribution', data_quality: 'Data Quality - Text Length Distribution', image_classification: 'Image Classification Distribution', image_grid: 'Sample Images by Class', image_overview: 'Image Data Overview', image_statistics: 'Image Statistics', embedding_visualization: 'Image Embedding Visualization', class_separability: 'Class Separability Analysis', class_similarity_matrix: 'Inter-Class Similarity Matrix (ResNet18)', nearest_neighbors: 'Nearest Neighbors Analysis (ResNet18)', duplicate_detection: 'Duplicate Detection', anomaly_detection: 'Anomaly Detection', dataset_overview: 'Dataset Overview', train_test_distribution: 'Train / Valid / Test Split', objects_per_image: 'Objects per Image' };
            if (entries.length) {
                entries.forEach(({ group, image: item }, i) => {
                    const slug = String(item.title || item.type || '');
                    const title = vizTitles[item.type] || (slug && !/^[a-z0-9_]+$/.test(slug) ? slug : '')
                        || slug.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase()) || `Visualization ${i+1}`;
                    const takeaway = (item.summary || '').trim();
                    let imgSrc = item.plot_id ? `/api/plot-image/${item.plot_id}` : (item.image ? `data:image/png;base64,${item.image}` : '');
                    const card = document.createElement('div');
                    card.className = 'result-card';
                    card.dataset.group = group;
                    const safeTitle = xaiEsc(title);
                    const body = `<h4>${safeTitle}</h4>`
                        + (takeaway ? `<p class="plot-takeaway">${xaiEsc(takeaway)}</p>` : `<p class="plot-takeaway muted">Click the chart to view it full size.</p>`);
                    if (imgSrc) {
                        card.innerHTML = `<img src="${imgSrc}" alt="${safeTitle}" title="Click to enlarge" role="button" tabindex="0" style="cursor: zoom-in;">` + body;
                        const img = card.querySelector('img');
                        const open = () => openImageModal(imgSrc, safeTitle);
                        img.onclick = open;
                        img.onerror = () => {
                            if (!card.isConnected) return;
                            img.hidden = true;
                            const notice = document.createElement('div');
                            notice.className = 'xai-notice warning';
                            notice.setAttribute('role', 'alert');
                            notice.textContent = 'This chart could not load. ';
                            const retry = document.createElement('button');
                            retry.className = 'btn btn-secondary btn-sm';
                            retry.textContent = 'Retry chart';
                            retry.onclick = () => {
                                notice.remove();
                                img.hidden = false;
                                img.src = imgSrc;
                            };
                            notice.append(retry);
                            card.prepend(notice);
                        };
                        img.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } };
                    }
                    else card.innerHTML = body + `<p class="plot-takeaway" style="color:#b91c1c;">Chart image unavailable.</p>`;
                    container.appendChild(card);
                });
                setupPlotBrowser();
            } else container.innerHTML = '<div class="empty-state" style="grid-column:1 / -1;"><div class="empty-state-title">No charts yet</div><p class="empty-state-description">This dataset produced no overview charts.</p></div>';
        }
        
        function updateSummaryStats(data) {
            document.getElementById('summaryStats').style.display = 'block';
            document.getElementById('totalViz').textContent = data.images ? data.images.length : 0;
            if (data.data_shape) {
                const shp = Array.isArray(data.data_shape) ? data.data_shape : String(data.data_shape).split(/[,x×]/).map(s => s.trim());
                document.getElementById('dataShape').textContent = shp.length >= 2
                    ? Number(shp[0]).toLocaleString() + ' × ' + shp[1] : String(data.data_shape);
            }
            if (data.columns_count) document.getElementById('totalColumns').textContent = data.columns_count;
            if (data.overview_stats?.memory_usage_mb != null)
                document.getElementById('memoryUsage').textContent = data.overview_stats.memory_usage_mb + ' MB';
            if (data.overview_stats && detectUseCase().uc === 'sentiment') {
                const s = data.overview_stats;

                if (s.avg_text_length !== undefined) { document.getElementById('avgTextLength').textContent = s.avg_text_length; document.getElementById('avgTextLengthCard').style.display = 'block'; }
                if (Number.isFinite(s.sentiment_avg)) {
                    document.getElementById('sentimentAvg').textContent =
                        (s.sentiment_avg > 0 ? '+' : '') + s.sentiment_avg.toFixed(3);
                    document.getElementById('sentimentRange').textContent =
                        [s.sentiment_min, s.sentiment_max].every(Number.isFinite)
                            ? s.sentiment_min.toFixed(2) + ' to ' + s.sentiment_max.toFixed(2) : 'Mean score';
                }
                if (s.unique_assets !== undefined) { document.getElementById('uniqueAssets').textContent = s.unique_assets; document.getElementById('uniqueAssetsCard').style.display = 'block'; }
            }
            if (uploadedData?.data_summary) {
                const ds = uploadedData.data_summary;
                if (ds.columns) document.getElementById('totalColumns').textContent = ds.columns.length;
                if (ds.numeric_columns) { document.getElementById('numericColumns').textContent = ds.numeric_columns.length; document.getElementById('numericColumnsCard').style.display = 'block'; }
                if (ds.categorical_columns) { document.getElementById('categoricalColumns').textContent = ds.categorical_columns.length; document.getElementById('categoricalColumnsCard').style.display = 'block'; }
                if (ds.missing_values) { const t = Object.values(ds.missing_values).reduce((a,v)=>a+(parseInt(v)||0),0); document.getElementById('missingValues').textContent = t.toLocaleString(); document.getElementById('missingValuesCard').style.display = 'block'; }
            }
            if (data.data_type) updateUIForDataType(data.data_type);
            document.getElementById('datasetDetails').hidden = ![...document.querySelectorAll('#datasetDetails .stat-value')]
                .some(v => !['-', '', '—'].includes(v.textContent.trim()));
            // Hide KPI cards that have nothing to show for this kind of data
            document.querySelectorAll('#summaryStats .stat-card').forEach(card => {
                const v = card.querySelector('.stat-value');
                if (v) card.style.display = ['-', '', '—'].includes(v.textContent.trim()) ? 'none' : '';
            });
        }
        
        function updateUIForDataType(dataType) {
            const badge = document.getElementById('dataTypeBadge'), desc = document.getElementById('contentDescription');
            const labels = {
                image: ['Image dataset', 'Overview of your image dataset.'],
                text: ['Text dataset', 'Overview of your text and sentiment data.'],
                sentiment: ['Text dataset', 'Overview of your text and sentiment data.'],
                timeseries: ['Time series', 'Overview of your time-series data.'],
                tabular: ['Table', 'Overview of your tabular data.'],
            };
            const l = labels[dataType] || labels.tabular;
            if (badge) badge.textContent = l[0];
            const radio = document.getElementById(dataType === 'image' ? 'dataTypeImage' : 'dataTypeText');
            if (radio && (dataType === 'image' || dataType === 'text' || dataType === 'sentiment')) radio.checked = true;
            if (desc) desc.textContent = l[1];
        }

        function openImageModal(imageSrc, title) {
            const opener = document.activeElement;
            const modal = document.createElement('div');
            modal.setAttribute('role', 'dialog');
            modal.setAttribute('aria-modal', 'true');
            modal.setAttribute('aria-label', title);
            modal.style.cssText = 'position: fixed; inset: 0; background: rgba(15,23,42,0.8); display: flex; justify-content: center; align-items: center; z-index: 10000; padding: 16px;';
            modal.innerHTML = '<div style="position:relative; background:white; padding:20px; border-radius:10px; max-width:min(1100px, 100%); max-height:92vh; overflow:auto;">'
                + '<button type="button" aria-label="Close" style="position:absolute; top:10px; right:12px; border:none; background:#f1f5f9; width:32px; height:32px; border-radius:50%; font-size:1.1rem; cursor:pointer;">×</button>'
                + '<h3 style="margin:0 40px 14px 0;">' + title + '</h3>'
                + '<img src="' + imageSrc + '" style="max-width:100%; height:auto; display:block;" alt="' + title + '"></div>';
            const close = () => {
                document.removeEventListener('keydown', onKey);
                modal.remove();
                if (opener && opener.focus) opener.focus();
            };
            const onKey = e => { if (e.key === 'Escape') close(); };
            modal.addEventListener('click', e => { if (e.target === modal) close(); });
            modal.querySelector('button').onclick = close;
            document.addEventListener('keydown', onKey);
            document.body.appendChild(modal);
            modal.querySelector('button').focus();
        }
        
        async function sendChatMessage(retryMessage) {
            const input = document.getElementById('chatInput');
            const msg = retryMessage || input.value.trim();
            const indicator = document.getElementById('typingIndicator');
            if (!msg || indicator.classList.contains('show')) return;
            if (!retryMessage) {
                addMessage(msg, 'user');
                input.value = '';
            }
            const buttons = document.querySelectorAll('#chatPanel button:not(.chat-close-btn)');
            buttons.forEach(button => button.disabled = true);
            indicator.classList.add('show');
            scrollToBottom();
            try {
                const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: msg }) });
                const data = await response.json();
                if (!response.ok || data.error) throw new Error(data.error || 'The assistant could not respond.');
                addMessage(data.answer, 'bot');
            } catch (error) {
                addMessage(friendlyError(error.message) + ' The first question after a restart can be slower. Please try again.', 'bot', true);
                const retry = document.createElement('button');
                retry.className = 'btn btn-secondary btn-sm';
                retry.textContent = 'Retry';
                retry.onclick = () => { retry.remove(); sendChatMessage(msg); };
                document.querySelector('#chatMessages .message-wrapper:last-child .message').append(retry);
                scrollToBottom();
            } finally {
                buttons.forEach(button => button.disabled = false);
                indicator.classList.remove('show');
            }
        }

        function askQuestion(q) { document.getElementById('chatInput').value = q; sendChatMessage(); }
        function handleChatKeyPress(e) { if (e.key === 'Enter') sendChatMessage(); }
        
        /** Safe, minimal Markdown for chat answers: escape first, then headings, bold, bullets. */
        function renderChatMarkdown(text) {
            const lines = xaiEsc(text || '').split('\n');
            let html = '', inList = false;
            const inline = s => s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>').replace(/`([^`]+)`/g, '<code>$1</code>');
            lines.forEach(raw => {
                const line = raw.trim();
                const bullet = line.match(/^[-*•]\s+(.*)$/) || line.match(/^\d+[.)]\s+(.*)$/);
                if (bullet) {
                    if (!inList) { html += '<ul style="margin:4px 0 4px 18px; padding:0;">'; inList = true; }
                    html += '<li>' + inline(bullet[1]) + '</li>';
                    return;
                }
                if (inList) { html += '</ul>'; inList = false; }
                if (!line) { html += '<div style="height:6px;"></div>'; return; }
                const h = line.match(/^#{1,6}\s+(.*)$/);
                html += h ? '<div style="font-weight:600; margin-top:4px;">' + inline(h[1]) + '</div>' : '<div>' + inline(line) + '</div>';
            });
            if (inList) html += '</ul>';
            return html;
        }

        function addMessage(text, sender, isError) {
            const container = document.getElementById('chatMessages');
            const htmlText = sender === 'bot' && !isError ? renderChatMarkdown(text) : xaiEsc(text).replace(/\n/g, '<br>');
            const av = sender === 'user' ? currentUsername.charAt(0).toUpperCase() : 'AI';
            const tm = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            const w = document.createElement('div');
            w.className = `message-wrapper ${sender}`;
            w.innerHTML = `<div class="message-avatar">${av}</div><div class="message ${sender}"><div>${htmlText}</div><div class="message-time">${tm}</div></div>`;
            container.appendChild(w);
            scrollToBottom();
            if (sender === 'bot' && !document.getElementById('chatPanel').classList.contains('open'))
                document.getElementById('chatUnread').style.display = 'block';
        }
        
        function toggleChat() {
            const panel = document.getElementById('chatPanel');
            const unread = document.getElementById('chatUnread');
            panel.classList.toggle('open');
            if (panel.classList.contains('open')) { unread.style.display = 'none'; document.getElementById('chatInput').focus(); }
        }
        
        function stripMarkdown(text) {
            if (!text) return text;
            text = text.replace(/\*\*(.*?)\*\*/g, '$1').replace(/__(.*?)__/g, '$1');
            text = text.replace(/(?<!\*)\*(?!\*)(.*?)(?<!\*)\*(?!\*)/g, '$1');
            text = text.replace(/^#{1,6}\s+/gm, '');
            text = text.replace(/```[\s\S]*?```/g, m => m.replace(/```\w*\n?/g, '').trim());
            text = text.replace(/`([^`]+)`/g, '$1');
            text = text.replace(/^[\*\-]\s+/gm, '- ');
            text = text.replace(/^---+$/gm, '');
            return text.replace(/\n{3,}/g, '\n\n').trim();
        }
        
        function scrollToBottom() { document.getElementById('chatMessages').scrollTop = document.getElementById('chatMessages').scrollHeight; }
        
        function refreshDatasets() {
            const list = document.getElementById('datasetList');
            list.innerHTML = '<div class="list-empty">Loading…</div>';
            // Files/folders and the telecom datasets in RustFS load side by side; telecom never blocks the list
            const files = fetch('/api/datasets').then(r => r.json());
            const telecom = fetch('/api/xai/uc3/datasets').then(r => r.json()).then(j => j.datasets || []).catch(() => []);
            Promise.all([files, telecom]).then(([data, tel]) => {
                const ds = data.datasets || [];
                if (ds.length === 0 && tel.length === 0) { list.innerHTML = '<div class="list-empty">No datasets yet. Upload one above.</div>'; return; }
                list.innerHTML = '';
                const group = title => {
                    const heading = document.createElement('h4');
                    heading.className = 'dataset-group';
                    heading.textContent = title === 'Text' ? 'Text & sentiment' : title;
                    list.appendChild(heading);
                };
                const image = d => d.dataset_type === 'folder' || /mnist|_manifest\.csv$|\.zip$/i.test(d.filename);
                for (const title of ['Images', 'Text']) {
                    const items = ds.filter(d => image(d) === (title === 'Images'));
                    if (!items.length) continue;
                    group(title);
                    items.forEach(d => {
                        const dsType = d.dataset_type || 'file';
                        const kind = dsType === 'folder' ? 'Images' : (String(d.filename).split('.').pop() || 'file').toUpperCase();
                        addDatasetItem(list, d.filename, kind + ' · ' + formatBytes(d.size), () => selectDataset(d.filename, d.source, dsType));
                    });
                }
                if (tel.length) group('Telecom');
                tel.forEach(name => addDatasetItem(list, name, 'Telecom · edge allocation', () => selectTelecomDataset(name), 'telecom'));
                markSelectedDataset();
            }).catch(() => { list.innerHTML = '<div class="list-empty error">Could not load datasets. Try Refresh.</div>'; });
        }

        function addDatasetItem(list, name, meta, onSelect, kind) {
            const el = document.createElement('div');
            el.className = 'dataset-item' + (kind ? ' ds-' + kind : '');
            el.dataset.name = name;
            el.dataset.kind = kind || 'file';
            el.onclick = () => { document.querySelectorAll('.dataset-item').forEach(x => x.classList.remove('selected')); el.classList.add('selected'); onSelect(); };
            el.setAttribute('role', 'button');
            el.tabIndex = 0;
            el.onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.click(); } };
            el.innerHTML = '<div class="ds-main"><div class="ds-name" title="' + xaiEsc(name) + '">' + xaiEsc(name) + '</div>'
                + '<div class="ds-meta">' + xaiEsc(meta) + '</div></div>';
            list.appendChild(el);
        }

        function markSelectedDataset() {
            const sel = window.currentSelection;
            document.querySelectorAll('.dataset-item').forEach(x => x.classList.toggle('selected',
                !!sel && x.dataset.name === sel.name && (x.dataset.kind === 'telecom') === (sel.kind === 'telecom')));
        }

        function perSampleOpen() {
            const ps = document.getElementById('panelPerSample');
            return ps && ps.style.display !== 'none';
        }

        /** A telecom dataset lives in RustFS (uc3-telecom); nothing to ingest. */
        function selectTelecomDataset(name) {
            selectionRequest++;
            document.getElementById('datasetSelectStatus').replaceChildren();
            window.currentSelection = { kind: 'telecom', name: name };
            uploadedData = null;
            markSelectedDataset();
            resetWorkspace();
            rememberDataset({ filename: name, source: 'telecom', datasetType: 'telecom' });
            document.getElementById('datasetSelectStatus').innerHTML = '<div class="status success">Telecom dataset "' + xaiEsc(name) + '" selected</div>';
            const badge = document.getElementById('dataTypeBadge'), desc = document.getElementById('contentDescription');
            if (badge) badge.textContent = 'Telecom dataset';
            if (desc) desc.textContent = 'Edge user allocation across every instance of ' + name + '.';
            loadTelecomOverview(name);
        }

        function formatBytes(n) {
            if (!n && n !== 0) return '—';
            const u = ['B', 'KB', 'MB', 'GB'];
            let i = 0;
            while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
            return (i === 0 ? n : n.toFixed(n < 10 ? 1 : 0)) + ' ' + u[i];
        }
        
        function selectDataset(filename, source, datasetType) {
            const request = ++selectionRequest;
            const retry = () => selectDataset(filename, source, datasetType);
            const status = document.getElementById('datasetSelectStatus');
            const inferredType = datasetType || 'file';
            const dataType = inferredType === 'folder' ? 'image' : guessDataType(filename);
            status.innerHTML = '<div class="status loading">Loading ' + xaiEsc(filename) + '...</div>';
            fetch('/api/select-dataset', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ filename, source, data_type: dataType, dataset_type: inferredType }) })
                .then(r => r.json())
                .then(data => {
                    if (request !== selectionRequest) return;
                    if (data.error) showRetry(status.id, friendlyError(data.error), retry);
                    else {
                        status.innerHTML = '<div class="status success">' + data.message + '</div>';
                        uploadedData = data;
                        userPickedDataType = false;
                        window.currentSelection = { kind: 'file', name: filename };
                        markSelectedDataset();
                        rememberDataset({ filename, source, datasetType: inferredType });
                        resetWorkspace();
                        if (data.data_summary) {
                            const ds = data.data_summary;
                            if (ds.shape && Array.isArray(ds.shape) && ds.shape.length >= 2) document.getElementById('dataShape').textContent = ds.shape[0].toLocaleString() + ' × ' + ds.shape[1];
                            if (ds.columns) document.getElementById('totalColumns').textContent = ds.columns.length;
                            document.getElementById('summaryStats').style.display = 'block';
                            updateUIForDataType(ds.data_type || (inferredType === 'folder' ? 'image' : 'tabular'));
                        }
                        loadDataStatistics();
                    }
                })
                .catch(err => {
                    if (request === selectionRequest) showRetry(status.id, friendlyError(err.message), retry);
                });
        }

        // ── Remember the last dataset per user (browser only), offer to continue ──
        function lastDatasetKey() { return 'xai.lastDataset.' + currentUsername; }

        function rememberDataset(info) {
            try { localStorage.setItem(lastDatasetKey(), JSON.stringify(Object.assign({ at: Date.now() }, info))); } catch (e) {}
        }

        function offerLastDataset() {
            let info = null;
            try { info = JSON.parse(localStorage.getItem(lastDatasetKey()) || 'null'); } catch (e) {}
            if (!info || !info.filename || uploadedData) return;
            const host = document.getElementById('resultsContainer');
            if (!host) return;
            const when = info.at ? new Date(info.at).toLocaleString() : '';
            const bar = document.createElement('div');
            bar.id = 'resumeDatasetBar';
            bar.className = 'xai-notice info';
            bar.style.cssText += 'display:flex; align-items:center; gap:12px; flex-wrap:wrap; grid-column:1 / -1;';
            bar.innerHTML = '<span>Continue where you left off with <strong>' + xaiEsc(info.filename) + '</strong>'
                + (when ? ' <span class="muted">(' + xaiEsc(when) + ')</span>' : '') + '?</span>'
                + '<span class="btn-row"><button type="button" class="btn btn-primary btn-sm">Load it</button>'
                + '<button type="button" class="btn btn-ghost btn-sm">Dismiss</button></span>';
            const [load, dismiss] = bar.querySelectorAll('button');
            load.onclick = () => { bar.remove(); info.datasetType === 'telecom' ? selectTelecomDataset(info.filename) : selectDataset(info.filename, info.source, info.datasetType); };
            dismiss.onclick = () => bar.remove();
            host.prepend(bar);
        }
        
        function toggleSection(el) {
            el.setAttribute('aria-expanded', !el.closest('.sidebar-section').classList.toggle('collapsed'));
        }
        document.querySelectorAll('.sidebar-section h3[onclick]').forEach(el => {
            el.tabIndex = 0;
            el.setAttribute('role', 'button');
            el.setAttribute('aria-expanded', !el.closest('.sidebar-section').classList.contains('collapsed'));
            el.onkeydown = event => {
                if (event.key === 'Enter' || event.key === ' ') {
                    event.preventDefault();
                    el.click();
                }
            };
        });
        
        setupFileUpload('dataFile', 'dataUploadArea', 'dataStatus', '/api/upload-data');
        document.getElementById('imageFolderFiles').addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length) {
                uploadImageFolder(e.target.files, null, document.getElementById('dataStatus'));
                e.target.value = '';
            }
        });
        document.getElementById('imageFolderZip').addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                uploadImageFolder(null, e.target.files[0], document.getElementById('dataStatus'));
                e.target.value = '';
            }
        });
        addMessage('Hello! I am your AI assistant. Ask me questions about your data analysis and visualizations.', 'bot');
        setTimeout(refreshDatasets, 500);
