// diff-qwen frontend
"use strict";

const PLOTLY_DARK = {
    paper_bgcolor: "#161b22",
    plot_bgcolor: "#161b22",
    font: { color: "#c9d1d9", size: 11 },
    margin: { t: 30, r: 20, b: 40, l: 50 },
    xaxis: { gridcolor: "#21262d", zerolinecolor: "#30363d" },
    yaxis: { gridcolor: "#21262d", zerolinecolor: "#30363d" },
    colorway: ["#58a6ff", "#f78166", "#3fb950", "#d2a8ff", "#79c0ff"],
};

let allLayers = [];
let overviewData = {};
let currentLayer = null;
let currentTab = "a";

// ── Init ─────────────────────────────────────────────────────────────────────

async function init() {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    document.getElementById("model-a-name").textContent = data.model_a.name;
    document.getElementById("model-b-name").textContent = data.model_b.name;
    allLayers = data.layers;
    renderLayerList(allLayers);
    document.getElementById("filter-input").addEventListener("input", onFilter);
    startOverview();
}

// ── Layer List ───────────────────────────────────────────────────────────────

function renderLayerList(layers) {
    const container = document.getElementById("layer-list");
    container.innerHTML = "";
    layers.forEach((layer) => {
        const el = document.createElement("div");
        el.className = "layer-item";
        el.dataset.name = layer.name;

        const cosBar = document.createElement("div");
        cosBar.className = "cos-bar";
        cosBar.id = `cos-${layer.name}`;
        const ov = overviewData[layer.name];
        if (ov) {
            cosBar.style.backgroundColor = cosColor(ov.cosine_similarity);
        } else {
            cosBar.style.backgroundColor = "#30363d";
        }

        const nameEl = document.createElement("div");
        nameEl.className = "name";
        nameEl.textContent = layer.name;
        nameEl.title = layer.name;

        const shapeEl = document.createElement("div");
        shapeEl.className = "shape";
        const shape = layer.shape_a || layer.shape_b || [];
        shapeEl.textContent = `[${shape.join("x")}]`;

        el.appendChild(cosBar);
        el.appendChild(nameEl);
        el.appendChild(shapeEl);
        el.addEventListener("click", () => selectLayer(layer));
        if (currentLayer && currentLayer.name === layer.name) el.classList.add("active");
        container.appendChild(el);
    });
}

function onFilter() {
    const q = document.getElementById("filter-input").value.toLowerCase();
    const filtered = allLayers.filter((l) => l.name.toLowerCase().includes(q));
    renderLayerList(filtered);
}

function cosColor(cos) {
    if (cos === undefined || cos === null) return "#30363d";
    // green (1.0) to yellow (0.99) to red (< 0.9)
    const t = Math.max(0, Math.min(1, (cos - 0.9) / 0.1));
    const r = Math.round(255 * (1 - t));
    const g = Math.round(255 * t);
    return `rgb(${r},${g},40)`;
}

// ── Overview SSE ─────────────────────────────────────────────────────────────

function startOverview() {
    const bar = document.getElementById("overview-bar");
    const source = new EventSource("/api/overview");
    source.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.done) {
            bar.textContent = "Overview: complete";
            source.close();
            return;
        }
        overviewData[data.name] = data;
        bar.textContent = `Overview: ${data.index + 1}/${data.total} layers`;
        // Update cos bar if visible
        const cosEl = document.getElementById(`cos-${data.name}`);
        if (cosEl) cosEl.style.backgroundColor = cosColor(data.cosine_similarity);
    };
    source.onerror = () => {
        bar.textContent = "Overview: error";
        source.close();
    };
}

// ── Layer Selection ──────────────────────────────────────────────────────────

async function selectLayer(layer) {
    currentLayer = layer;
    currentTab = "a";

    // Highlight active
    document.querySelectorAll(".layer-item").forEach((el) => {
        el.classList.toggle("active", el.dataset.name === layer.name);
    });

    renderRightPanel(layer);
    loadTabData(layer, "a");
}

function renderRightPanel(layer) {
    const panel = document.getElementById("right-panel");
    panel.innerHTML = `
        <div class="tabs">
            <div class="tab ${layer.in_a ? "" : "disabled"} ${currentTab === "a" ? "active" : ""}" data-tab="a">Model A</div>
            <div class="tab ${layer.in_b ? "" : "disabled"} ${currentTab === "b" ? "active" : ""}" data-tab="b">Model B</div>
            <div class="tab ${layer.in_a && layer.in_b ? "" : "disabled"} ${currentTab === "compare" ? "active" : ""}" data-tab="compare">Compare</div>
        </div>
        <div id="tab-content">
            <div class="loading"><div class="spinner"></div>Loading stats...</div>
        </div>
    `;
    panel.querySelectorAll(".tab:not(.disabled)").forEach((tab) => {
        tab.addEventListener("click", () => {
            currentTab = tab.dataset.tab;
            panel.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === currentTab));
            document.getElementById("tab-content").innerHTML = '<div class="loading"><div class="spinner"></div>Loading stats...</div>';
            loadTabData(currentLayer, currentTab);
        });
    });
}

// ── Data Loading ─────────────────────────────────────────────────────────────

async function loadTabData(layer, tab) {
    const content = document.getElementById("tab-content");
    try {
        if (tab === "compare") {
            const resp = await fetch(`/api/layer/${encodeURIComponent(layer.name)}/diff`);
            if (!resp.ok) throw new Error(await resp.text());
            const data = await resp.json();
            renderCompareView(content, data, layer);
        } else {
            const resp = await fetch(`/api/layer/${encodeURIComponent(layer.name)}/stats?model=${tab}`);
            if (!resp.ok) throw new Error(await resp.text());
            const data = await resp.json();
            renderStatsView(content, data, tab);
        }
    } catch (e) {
        content.innerHTML = `<div class="placeholder">Error: ${e.message}</div>`;
    }
}

// ── Stats View (Model A or B) ────────────────────────────────────────────────

function renderStatsView(container, data, model) {
    container.innerHTML = "";

    // Stats cards
    const statsGrid = el("div", "stats-table");
    const cards = [
        ["Shape", data.shape.join(" x ")],
        ["Dtype", data.dtype],
        ["Min", fmt(data.min)],
        ["Max", fmt(data.max)],
        ["Mean", fmt(data.mean)],
        ["Std", fmt(data.std)],
        ["Norm", fmt(data.norm)],
        ["Zeros", `${data.num_zeros} (${((data.num_zeros / data.num_elements) * 100).toFixed(1)}%)`],
        ["Elements", data.num_elements.toLocaleString()],
    ];
    cards.forEach(([label, value]) => {
        const card = el("div", "stat-card");
        card.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
        statsGrid.appendChild(card);
    });
    container.appendChild(statsGrid);

    // Charts row 1: Histogram + Box plot
    const row1 = el("div", "chart-row");
    const histBox = chartBox("Value Distribution");
    const boxBox = chartBox("Box Plot");
    row1.appendChild(histBox);
    row1.appendChild(boxBox);
    container.appendChild(row1);
    plotHistogram(histBox.querySelector(".plot"), data.histogram, model === "a" ? "#58a6ff" : "#f78166");
    plotBoxPlot(boxBox.querySelector(".plot"), data.boxplot, model === "a" ? "#58a6ff" : "#f78166");

    // Heatmap
    if (data.heatmap_sample) {
        const row2 = el("div", "chart-row");
        const heatBox = chartBox("Weight Heatmap (subsampled)", true);
        row2.appendChild(heatBox);
        container.appendChild(row2);
        plotHeatmap(heatBox.querySelector(".plot"), data.heatmap_sample, "RdBu", data.heatmap_shape);

        // Sparsity
        if (data.sparsity_sample) {
            const sparseRow = el("div", "chart-row");
            const sparseBox = chartBox("Sparsity Pattern (white=zero)", true);
            sparseRow.appendChild(sparseBox);
            container.appendChild(sparseRow);
            plotHeatmap(sparseBox.querySelector(".plot"), data.sparsity_sample, "Greys", data.heatmap_shape);
        }
    }

    // Row/Col stats
    if (data.row_stats) {
        const row3 = el("div", "chart-row");
        const rowBox = chartBox(`Row Stats (${data.row_stats.count} rows)`);
        const colBox = chartBox(`Col Stats (${data.col_stats.count} cols)`);
        row3.appendChild(rowBox);
        row3.appendChild(colBox);
        container.appendChild(row3);
        plotDimStats(rowBox.querySelector(".plot"), data.row_stats, "Row");
        plotDimStats(colBox.querySelector(".plot"), data.col_stats, "Col");
    }
}

// ── Compare View ─────────────────────────────────────────────────────────────

function renderCompareView(container, data, layer) {
    container.innerHTML = "";

    // Summary cards
    const statsGrid = el("div", "stats-table");
    const cards = [
        ["Cosine Similarity", fmt(data.cosine_similarity, 8)],
        ["Max Abs Diff", fmt(data.max_abs_diff)],
        ["Mean Abs Diff", fmt(data.mean_abs_diff)],
        ["Norm Ratio (B/A)", fmt(data.norm_ratio, 6)],
    ];
    cards.forEach(([label, value]) => {
        const card = el("div", "stat-card");
        card.innerHTML = `<div class="label">${label}</div><div class="value">${value}</div>`;
        statsGrid.appendChild(card);
    });
    container.appendChild(statsGrid);

    // Overlaid histogram + Q-Q plot
    const row1 = el("div", "chart-row");
    const overlayBox = chartBox("Overlaid Distributions");
    const qqBox = chartBox("Q-Q Plot (A vs B)");
    row1.appendChild(overlayBox);
    row1.appendChild(qqBox);
    container.appendChild(row1);
    plotOverlaidHistogram(overlayBox.querySelector(".plot"), data.overlay_histogram);
    plotQQ(qqBox.querySelector(".plot"), data.quantiles_a, data.quantiles_b);

    // Diff histogram
    const row2 = el("div", "chart-row");
    const diffHistBox = chartBox("Difference Distribution (A - B)", true);
    row2.appendChild(diffHistBox);
    container.appendChild(row2);
    plotHistogram(diffHistBox.querySelector(".plot"), data.diff_histogram, "#d2a8ff");

    // Diff heatmap
    if (data.diff_heatmap_sample) {
        const row3 = el("div", "chart-row");
        const diffHeatBox = chartBox("Abs Difference Heatmap (subsampled)", true);
        row3.appendChild(diffHeatBox);
        container.appendChild(row3);
        plotHeatmap(diffHeatBox.querySelector(".plot"), data.diff_heatmap_sample, "Hot", data.diff_heatmap_shape);
    }

    // Per-row cosine similarity
    if (data.per_row_cosine) {
        const row4 = el("div", "chart-row");
        const cosBox = chartBox("Per-Row Cosine Similarity", true);
        row4.appendChild(cosBox);
        container.appendChild(row4);
        plotLine(cosBox.querySelector(".plot"), data.per_row_cosine, "Cosine Similarity", "#3fb950");
    }

    // Overlaid row/col norms
    if (data.row_norms_a) {
        const row5 = el("div", "chart-row");
        const rnBox = chartBox("Row Norms (A vs B)");
        const cnBox = chartBox("Col Norms (A vs B)");
        row5.appendChild(rnBox);
        row5.appendChild(cnBox);
        container.appendChild(row5);
        plotOverlaidLines(rnBox.querySelector(".plot"), data.row_norms_a, data.row_norms_b, "Row Norm");
        plotOverlaidLines(cnBox.querySelector(".plot"), data.col_norms_a, data.col_norms_b, "Col Norm");
    }
}

// ── Plotly Chart Functions ───────────────────────────────────────────────────

function plotHistogram(div, hist, color) {
    const x = hist.bin_edges.slice(0, -1).map((v, i) => (v + hist.bin_edges[i + 1]) / 2);
    Plotly.newPlot(div, [{
        x, y: hist.counts, type: "bar",
        marker: { color, opacity: 0.8 },
    }], { ...PLOTLY_DARK, bargap: 0.05 }, { responsive: true, displayModeBar: false });
}

function plotBoxPlot(div, bp, color) {
    Plotly.newPlot(div, [{
        type: "box", y: [bp.min, bp.whisker_lo, bp.q1, bp.median, bp.q3, bp.whisker_hi, bp.max],
        boxpoints: false, marker: { color }, line: { color },
        q1: [bp.q1], median: [bp.median], q3: [bp.q3],
        lowerfence: [bp.whisker_lo], upperfence: [bp.whisker_hi],
    }], { ...PLOTLY_DARK }, { responsive: true, displayModeBar: false });
}

function plotHeatmap(div, data, colorscale, originalShape) {
    const title = originalShape ? `Original: ${originalShape.join(" x ")}` : "";
    Plotly.newPlot(div, [{
        z: data, type: "heatmap", colorscale,
        colorbar: { tickfont: { color: "#8b949e" } },
    }], {
        ...PLOTLY_DARK,
        title: { text: title, font: { size: 10, color: "#8b949e" } },
    }, { responsive: true, displayModeBar: false });
}

function plotDimStats(div, stats, label) {
    const x = Array.from({ length: stats.means.length }, (_, i) => i);
    Plotly.newPlot(div, [
        { x, y: stats.norms, name: "Norm", type: "scatter", mode: "lines", line: { color: "#58a6ff", width: 1 } },
        { x, y: stats.means, name: "Mean", type: "scatter", mode: "lines", line: { color: "#3fb950", width: 1 } },
        { x, y: stats.stds, name: "Std", type: "scatter", mode: "lines", line: { color: "#f78166", width: 1 } },
    ], {
        ...PLOTLY_DARK,
        xaxis: { ...PLOTLY_DARK.xaxis, title: `${label} Index` },
        showlegend: true,
        legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
    }, { responsive: true, displayModeBar: false });
}

function plotOverlaidHistogram(div, hist) {
    const x = hist.bin_edges.slice(0, -1).map((v, i) => (v + hist.bin_edges[i + 1]) / 2);
    Plotly.newPlot(div, [
        { x, y: hist.counts_a, type: "bar", name: "Model A", marker: { color: "#58a6ff", opacity: 0.6 } },
        { x, y: hist.counts_b, type: "bar", name: "Model B", marker: { color: "#f78166", opacity: 0.6 } },
    ], {
        ...PLOTLY_DARK, barmode: "overlay", bargap: 0.05,
        showlegend: true,
        legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
    }, { responsive: true, displayModeBar: false });
}

function plotQQ(div, qa, qb) {
    const lo = Math.min(Math.min(...qa), Math.min(...qb));
    const hi = Math.max(Math.max(...qa), Math.max(...qb));
    Plotly.newPlot(div, [
        { x: qa, y: qb, type: "scatter", mode: "markers", name: "Q-Q",
          marker: { color: "#d2a8ff", size: 4 } },
        { x: [lo, hi], y: [lo, hi], type: "scatter", mode: "lines", name: "y=x",
          line: { color: "#484f58", dash: "dash" } },
    ], {
        ...PLOTLY_DARK,
        xaxis: { ...PLOTLY_DARK.xaxis, title: "Model A Quantiles" },
        yaxis: { ...PLOTLY_DARK.yaxis, title: "Model B Quantiles" },
        showlegend: false,
    }, { responsive: true, displayModeBar: false });
}

function plotLine(div, data, label, color) {
    const x = Array.from({ length: data.length }, (_, i) => i);
    Plotly.newPlot(div, [{
        x, y: data, type: "scatter", mode: "lines",
        line: { color, width: 1 },
    }], {
        ...PLOTLY_DARK,
        xaxis: { ...PLOTLY_DARK.xaxis, title: "Row Index" },
        yaxis: { ...PLOTLY_DARK.yaxis, title: label },
    }, { responsive: true, displayModeBar: false });
}

function plotOverlaidLines(div, dataA, dataB, label) {
    const x = Array.from({ length: Math.max(dataA.length, dataB.length) }, (_, i) => i);
    Plotly.newPlot(div, [
        { x, y: dataA, name: "Model A", type: "scatter", mode: "lines", line: { color: "#58a6ff", width: 1 } },
        { x, y: dataB, name: "Model B", type: "scatter", mode: "lines", line: { color: "#f78166", width: 1 } },
    ], {
        ...PLOTLY_DARK,
        yaxis: { ...PLOTLY_DARK.yaxis, title: label },
        showlegend: true,
        legend: { x: 0, y: 1, bgcolor: "rgba(0,0,0,0)", font: { size: 10 } },
    }, { responsive: true, displayModeBar: false });
}

// ── Helpers ──────────────────────────────────────────────────────────────────

function el(tag, className) {
    const e = document.createElement(tag);
    if (className) e.className = className;
    return e;
}

function chartBox(title, full) {
    const box = el("div", `chart-box${full ? " full" : ""}`);
    box.innerHTML = `<h3>${title}</h3><div class="plot" style="width:100%;height:220px;"></div>`;
    return box;
}

function fmt(v, decimals = 4) {
    if (v === undefined || v === null) return "N/A";
    if (Math.abs(v) < 0.001 || Math.abs(v) > 1e6) return v.toExponential(decimals);
    return v.toFixed(decimals);
}

// ── Boot ─────────────────────────────────────────────────────────────────────
init();
