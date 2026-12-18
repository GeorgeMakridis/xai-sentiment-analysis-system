const test = require('node:test');
const assert = require('node:assert/strict');
const { routePlots, plotViews } = require('../dashboard/static/js/plot-routing.js');

const types = [...new Set(Object.values(plotViews).flatMap(v => Object.values(v.groups).flat()))];
const mixed = types.map(type => ({ type }));
const plots = (uc, columns, stats) => routePlots(uc, mixed, columns, stats).map(p => p.image.type);

test('overview prioritises the two core charts, regardless of service order', () => {
    assert.deepEqual(plots('sentiment').slice(0, 2), ['sentiment_distribution', 'per_asset_sentiment']);
    assert.deepEqual(plots('vision').slice(0, 2), ['image_classification', 'image_grid']);
    assert.deepEqual(plots('telecom'), ['nearest_stat', 'greedy_stat']);
    assert.deepEqual(routePlots('vision', [{ type: 'image_statistics' }]).map(p => p.image.type), ['image_statistics']);
});

test('mixed responses never leak cross-use-case charts', () => {
    assert.equal(plots('sentiment').length, 6);
    assert(!plots('vision').includes('keyword_insights'));
    assert(!plots('digits').includes('objects_per_image'));
    assert(plots('vision').includes('objects_per_image'));
    assert.deepEqual(plots(null), []);
    assert.deepEqual(routePlots('sentiment', []), []);
});

test('plain text, partial metadata and alternative column names', () => {
    assert.deepEqual(plots('sentiment', ['text']), ['keyword_insights', 'data_quality']);
    for (const asset of ['asset', 'Ticker', 'SYMBOL']) {
        assert.equal(plots('sentiment', ['text', asset, 'sentiment_score']).length, 6);
    }
    assert.equal(plots('sentiment', ['text'], { total_columns: 24 }).length, 6);
    assert(!plots('sentiment', ['headline', 'sentiment']).includes('asset_distribution'));
    assert(!plots('sentiment', ['headline', 'asset']).includes('per_asset_sentiment'));
});
