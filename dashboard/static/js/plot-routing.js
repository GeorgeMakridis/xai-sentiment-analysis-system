/* Plot types returned by the statistics and allocation services. The picker
   only offers groups for which this particular response contains charts. */
const imageGroups = {
    'Classes & samples': ['image_classification', 'image_grid'],
    'Dataset quality': ['dataset_overview', 'image_overview', 'image_statistics',
        'train_test_distribution', 'duplicate_detection', 'anomaly_detection'],
    'Visual similarity': ['embedding_visualization', 'class_separability',
        'class_similarity_matrix', 'nearest_neighbors'],
};

const plotViews = {
    vision: {
        title: 'Vision · UC1',
        groups: { ...imageGroups, 'Object annotations': ['objects_per_image'] },
    },
    digits: { title: 'Digit recognition · UC1', groups: imageGroups },
    sentiment: {
        title: 'Sentiment analysis · UC2',
        groups: {
            'Sentiment patterns': ['sentiment_distribution', 'per_asset_sentiment'],
            'Language insights': ['keyword_insights', 'word_sentiment_associations'],
            'Dataset quality': ['data_quality', 'asset_distribution'],
        },
    },
    telecom: {
        title: 'Telecom allocation · UC3',
        groups: { 'Nearest server': ['nearest_stat'], 'Greedy allocation': ['greedy_stat'] },
    },
};

function routePlots(uc, images, columns, stats = {}) {
    const groups = plotViews[uc]?.groups;
    // Some responses omit columns or report only the first 20. In that case
    // trust the generator, which checks the full frame before returning a plot.
    const complete = Array.isArray(columns) && columns.length > 0 &&
        (!stats.total_columns || columns.length >= stats.total_columns);
    const assets = !complete || columns.some(c => /asset|ticker|symbol/i.test(c)) || stats.unique_assets != null;
    const sentiment = !complete || columns.some(c => /sentiment/i.test(c)) || stats.sentiment_avg != null;
    const entries = [];
    for (const [group, types] of Object.entries(groups || {})) {
        for (const type of types) {
            if (!assets && ['asset_distribution', 'per_asset_sentiment'].includes(type)) continue;
            if (!sentiment && ['sentiment_distribution', 'per_asset_sentiment', 'word_sentiment_associations'].includes(type)) continue;
            for (const image of images.filter(item => item.type === type)) entries.push({ group, image });
        }
    }
    // Preserve uncategorised plots on general tables. Never guess a use case
    // for a chart whose type belongs to a different model.
    if (!groups) {
        const known = Object.values(plotViews).flatMap(view => Object.values(view.groups).flat());
        for (const image of images) {
            if (image.type !== 'overview' && !known.includes(image.type)) entries.push({ group: 'Dataset', image });
        }
    }
    return entries;
}

if (typeof module !== 'undefined') module.exports = { routePlots, plotViews };
