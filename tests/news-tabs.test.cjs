const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const path = require('node:path');

function dashboard() {
    const elements = new Map();
    function element(id) {
        if (!elements.has(id)) elements.set(id, {
            style: {}, setAttribute() {}, replaceChildren() {},
            classList: {
                toggle(name, active) { this[name] = active; },
                contains(name) { return !!this[name]; },
            },
        });
        return elements.get(id);
    }
    const ctx = vm.createContext({
        window: { XAI_CONFIG: {}, currentSelection: { name: 'news.json' } },
        uploadedData: { data_summary: { data_type: 'text' } },
        document: { getElementById: element },
        updatePlotVisibility() {},
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../dashboard/static/js/per-sample.js'), 'utf8'), ctx);
    ctx.loadXAIModels = ctx.bxMount = () => {};
    return { ctx, element, run: code => vm.runInContext(code, ctx) };
}

test('Risk first does not export. Sentiment prepares one export and keeps the selected article.', () => {
    const { ctx, element, run } = dashboard();
    let loads = 0, exports = 0;
    ctx.loadUC2Samples = () => {
        loads++;
        run('articleSelection = window.currentSelection; xaiSamples = [{}, {}]');
        element('uc2SampleIdx').value = '1';
    };
    ctx.exportForXAI = () => { exports++; run('exportStarted = true'); };
    ctx.resetExplanationTabs();
    assert.equal(element('mainTabRisk').hidden, false);
    ctx.switchMainTab('risk');
    ctx.prepareWordExplanations();
    assert.equal(element('sentimentAnalysis').hidden, true);
    assert.equal(exports, 0);
    for (const name of ['persample', 'bulk', 'risk', 'persample']) ctx.switchMainTab(name);
    assert.equal(element('uc2SampleIdx').value, '1');
    assert.equal(element('riskAnalysis').hidden, true);
    assert.equal(loads, 1);
    assert.equal(exports, 1);
    ctx.switchMainTab('risk');
    ctx.window.currentSelection = { kind: 'telecom', name: 'edge' };
    ctx.resetExplanationTabs();
    assert.equal(element('mainTabRisk').hidden, true);
    assert.equal(element('mainTabPerSample').textContent, 'Explain prediction');
    assert.equal(element('mainTabBulk').classList.active, true);
});

test('Unsupported stocks require a choice and missing or out-of-range dates are disclosed', () => {
    const { ctx, element, run } = dashboard();
    run("Object.assign(BX_TICKERS, {list:['ACN'],first:'2000-01-03',last:'2025-02-24'})");
    const render = sample => {
        ctx.sample = sample;
        run('xaiSamples = [sample]; bxUpdateVarLink()');
        return element('bxVarLink').innerHTML;
    };
    assert.match(render({asset:'WTW'}), /Choose a stock/);
    assert.equal(element('bxQuickBtn').disabled, true);
    assert.match(render({asset:'ACN'}), /Article date unavailable/);
    assert.match(render({asset:'ACN', date:'2025-04-01'}), /value="2025-02-24"/);
    assert.match(render({asset:'ACN', date:'1998-01-01'}), /Choose a later date/);
    assert.match(render({asset:'ACN', date:'2025-02-01'}), /value="2025-02-01"/);
});
