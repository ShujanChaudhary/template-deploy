async function loadDashboard() {
    try {
        const params = new URLSearchParams(window.location.search);
        const stockSymbol = params.get('stock') || 'HFIN';
        const response = await fetch('/api/predict?stock=' + encodeURIComponent(stockSymbol));
        const data = await response.json();

        const candlestickData = data.candlestick.map(function (item) {
            return {
                x: item.Date,
                open: item.Open,
                high: item.High,
                low: item.Low,
                close: item.Close,
            };
        });

        Plotly.newPlot('candlestick', [{
            type: 'candlestick',
            x: candlestickData.map(function (d) { return d.x; }),
            open: candlestickData.map(function (d) { return d.open; }),
            high: candlestickData.map(function (d) { return d.high; }),
            low: candlestickData.map(function (d) { return d.low; }),
            close: candlestickData.map(function (d) { return d.close; }),
            increasing: { line: { color: '#22c55e' } },
            decreasing: { line: { color: '#ef4444' } },
        }], {
            title: data.symbol + ' Candlestick Chart',
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            font: { color: '#ffffff' },
            xaxis: { rangeslider: { visible: false } },
        });

        Plotly.newPlot('closingChart', [{
            type: 'scatter',
            mode: 'lines',
            x: data.closing.map(function (d) { return d.Date; }),
            y: data.closing.map(function (d) { return d.Close; }),
            line: { color: '#60a5fa', width: 2 },
        }], {
            title: 'Historical Closing Price',
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            font: { color: '#ffffff' },
        });

        Plotly.newPlot('predictionChart', [{
            type: 'scatter',
            mode: 'lines',
            name: 'Actual',
            x: data.actual_predicted.actual.map(function (_, i) { return i + 1; }),
            y: data.actual_predicted.actual,
            line: { color: '#f59e0b', width: 2 },
        }, {
            type: 'scatter',
            mode: 'lines',
            name: 'Predicted',
            x: data.actual_predicted.predicted.map(function (_, i) { return i + 1; }),
            y: data.actual_predicted.predicted,
            line: { color: '#3b82f6', width: 2 },
        }], {
            title: 'Actual vs Predicted Closing Price',
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            font: { color: '#ffffff' },
        });

        Plotly.newPlot('forecastChart', [{
            type: 'scatter',
            mode: 'lines+markers',
            x: data.forecast.map(function (d) { return d.Date; }),
            y: data.forecast.map(function (d) { return d['Predicted Close']; }),
            line: { color: '#22c55e', width: 3 },
            marker: { size: 8 },
        }], {
            title: 'Next 5-Day Forecast',
            paper_bgcolor: '#1e293b',
            plot_bgcolor: '#1e293b',
            font: { color: '#ffffff' },
        });

        const tableBody = document.querySelector('#recommendationTable tbody');
        tableBody.innerHTML = '';

        data.recommendations.forEach(function (item) {
            const row = document.createElement('tr');
            const badgeClass = item.Recommendation === 'BUY'
                ? 'bg-success'
                : item.Recommendation === 'SELL'
                    ? 'bg-danger'
                    : 'bg-warning';
            const changeText = (item.Change > 0 ? '+' : '') + item.Change + '%';
            row.innerHTML = '<td>' + item.Date + '</td>' +
                '<td>' + item['Predicted Close'] + '</td>' +
                '<td>' + changeText + '</td>' +
                '<td><span class="badge ' + badgeClass + '">' + item.Recommendation + '</span></td>' +
                '<td>' + item.Confidence + '</td>';
            tableBody.appendChild(row);
        });

        const sourceBadge = document.querySelector('#dataSourceBadge');
        if (sourceBadge) {
            sourceBadge.textContent = data.source_label;
            sourceBadge.className = 'badge data-badge ' + (data.source === 'yfinance' ? 'bg-success' : 'bg-warning text-dark');
        }

        const globalCard = document.querySelector('#globalDataCard');
        const localCard = document.querySelector('#localDataCard');
        if (globalCard && localCard) {
            globalCard.classList.toggle('active-source', data.source === 'yfinance');
            localCard.classList.toggle('active-source', data.source === 'csv_fallback');
        }

        document.querySelector('#metricRMSE').textContent = data.metrics.rmse;
        document.querySelector('#metricMAE').textContent = data.metrics.mae;
        document.querySelector('#metricR2').textContent = data.metrics.r2;
        document.querySelector('#trendLabel').textContent = data.metrics.trend;
        document.querySelector('#trendText').textContent = data.metrics.trend;
        document.title = 'Stock Prediction Dashboard - ' + data.symbol;

        const confidencePct = Math.round(Math.max(60, Math.min(99, data.metrics.r2 * 100)));
        const confidenceBar = document.querySelector('#confidenceBar');
        confidenceBar.style.width = confidencePct + '%';
        confidenceBar.textContent = confidencePct + '%';
    } catch (error) {
        console.error('Dashboard load failed:', error);
    }
}

window.loadDashboard = loadDashboard;
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () {
        loadDashboard();
    });
} else {
    loadDashboard();
}
