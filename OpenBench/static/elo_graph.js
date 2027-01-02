(function () {
    'use strict';

    const SVG_NS = 'http://www.w3.org/2000/svg';

    function svgEl(tag, attrs) {
        const el = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            for (const [k, v] of Object.entries(attrs)) {
                el.setAttribute(k, String(v));
            }
        }
        return el;
    }

    function niceStep(range, targetTicks) {
        if (range <= 0) return 1;
        const rough = range / Math.max(1, targetTicks);
        const pow10 = Math.pow(10, Math.floor(Math.log10(rough)));
        const frac = rough / pow10;
        let nice;
        if (frac <= 1.2) nice = 1;
        else if (frac <= 2.5) nice = 2;
        else if (frac <= 6.0) nice = 5;
        else nice = 10;
        return nice * pow10;
    }

    function niceTicks(minVal, maxVal, targetTicks) {
        const step = niceStep(maxVal - minVal, targetTicks);
        const start = Math.floor(minVal / step) * step;
        const end = Math.ceil(maxVal / step) * step;
        const ticks = [];
        const count = Math.min(20, Math.round((end - start) / step));
        for (let i = 0; i <= count; i++) {
            ticks.push(Number((start + i * step).toPrecision(10)));
        }
        return { min: start, max: end, step, ticks };
    }

    function formatGames(n) {
        if (n >= 1000000) {
            const v = n / 1000000;
            return (Number.isInteger(v) ? v.toFixed(0) : v.toFixed(1)) + 'M';
        }
        if (n >= 1000) {
            const v = n / 1000;
            return (Number.isInteger(v) ? v.toFixed(0) : v.toFixed(1)) + 'k';
        }
        return String(Math.round(n));
    }

    function formatSigned(v) {
        const num = Number(v);
        return (num >= 0 ? '+' : '') + num.toFixed(2);
    }

    function computeYBounds(points, elolower, eloupper) {
        let yMin = 0;
        let yMax = 0;

        for (const p of points) {
            yMin = Math.min(yMin, p[2]);
            yMax = Math.max(yMax, p[2]);
        }

        if (typeof elolower === 'number' && Number.isFinite(elolower)) {
            yMin = Math.min(yMin, elolower);
            yMax = Math.max(yMax, elolower);
        }
        if (typeof eloupper === 'number' && Number.isFinite(eloupper)) {
            yMin = Math.min(yMin, eloupper);
            yMax = Math.max(yMax, eloupper);
        }

        // Include 95% CI bounds, but avoid letting huge early-game uncertainty
        // squash the rest of the chart (the CI polygon is clipped to plot bounds).
        const last = points[points.length - 1];
        const finalHalf = Math.abs(last[3] - last[1]) / 2;
        const maxHalfToFit = Math.max(40, finalHalf * 3.5);

        let usedCI = false;
        for (const p of points) {
            const half = Math.abs(p[3] - p[1]) / 2;
            if (half <= maxHalfToFit) {
                yMin = Math.min(yMin, p[1]);
                yMax = Math.max(yMax, p[3]);
                usedCI = true;
            }
        }
        if (!usedCI) {
            for (const p of points) {
                yMin = Math.min(yMin, p[1]);
                yMax = Math.max(yMax, p[3]);
            }
        }

        const span = Math.max(2, yMax - yMin);
        const pad = span * 0.1;
        return niceTicks(yMin - pad, yMax + pad, 5);
    }

    function render_elo_graph(data) {
        const container = document.getElementById('elo-graph');
        if (!container) return;

        if (!data || !Array.isArray(data.points) || data.points.length === 0) {
            container.style.display = 'none';
            return;
        }

        const points = data.points;
        container.style.display = 'block';
        container.innerHTML = '';

        // Match OpenBench's result palette
        let lineColor = '#8BBAD6';
        let fillColor = 'rgba(139, 186, 214, 0.22)';
        if (data.passed) {
            lineColor = '#76D576';
            fillColor = 'rgba(118, 213, 118, 0.22)';
        } else if (data.failed) {
            lineColor = '#FA9696';
            fillColor = 'rgba(250, 150, 150, 0.22)';
        }

        const hasSprtBounds =
            data.test_mode === 'SPRT' &&
            typeof data.elolower === 'number' &&
            typeof data.eloupper === 'number';

        // Header + Legend
        const header = document.createElement('div');
        header.className = 'elo-graph-header';

        const title = document.createElement('span');
        title.textContent = 'Elo vs Games';
        header.appendChild(title);

        const legend = document.createElement('div');
        legend.className = 'elo-graph-legend';
        legend.innerHTML = `
            <span class="elo-graph-legend-item">
                <span class="elo-graph-swatch-line" style="background:${lineColor}"></span>Elo
            </span>
            <span class="elo-graph-legend-item">
                <span class="elo-graph-swatch-band" style="background:${fillColor}; border:1px solid ${lineColor}55"></span>95% CI
            </span>
            ${hasSprtBounds ? `
            <span class="elo-graph-legend-item">
                <span class="elo-graph-swatch-sprt"></span>SPRT [${data.elolower}, ${data.eloupper}]
            </span>` : ''}
        `;
        header.appendChild(legend);
        container.appendChild(header);

        // SVG geometry
        const W = 960;
        const H = 260;
        const margin = { top: 14, right: 20, bottom: 36, left: 56 };
        const plotW = W - margin.left - margin.right;
        const plotH = H - margin.top - margin.bottom;

        const maxGames = Math.max(1, points[points.length - 1][0]);
        const xAxis = niceTicks(0, maxGames, 6);
        const xMax = Math.max(maxGames, xAxis.max);
        const yAxis = computeYBounds(points, data.elolower, data.eloupper);

        const xScale = (g) => margin.left + (g / xMax) * plotW;
        const yScale = (e) => margin.top + (1 - (e - yAxis.min) / (yAxis.max - yAxis.min)) * plotH;

        const wrap = document.createElement('div');
        wrap.className = 'elo-graph-wrap';

        const svg = svgEl('svg', {
            class: 'elo-graph-svg',
            viewBox: `0 0 ${W} ${H}`,
            role: 'img',
            'aria-label': 'Elo and 95% confidence interval per number of games',
        });

        // Clip path so extreme early CIs never spill outside the plot area
        const defs = svgEl('defs');
        const clip = svgEl('clipPath', { id: 'elo-plot-clip' });
        clip.appendChild(svgEl('rect', { x: margin.left, y: margin.top, width: plotW, height: plotH }));
        defs.appendChild(clip);
        svg.appendChild(defs);

        // Plot background
        svg.appendChild(svgEl('rect', {
            x: margin.left,
            y: margin.top,
            width: plotW,
            height: plotH,
            fill: '#222222',
            stroke: '#3B3B3B',
            'stroke-width': 1,
        }));

        // Horizontal gridlines & Y ticks
        for (const t of yAxis.ticks) {
            if (t < yAxis.min - 1e-9 || t > yAxis.max + 1e-9) continue;
            const y = yScale(t);
            const isZero = Math.abs(t) < 1e-9;

            svg.appendChild(svgEl('line', {
                x1: margin.left,
                x2: margin.left + plotW,
                y1: y,
                y2: y,
                stroke: isZero ? 'rgba(219, 222, 225, 0.35)' : 'rgba(255, 255, 255, 0.07)',
                'stroke-width': isZero ? 1.2 : 1,
                ...(isZero ? { 'stroke-dasharray': '4 4' } : {}),
            }));

            const label = svgEl('text', {
                x: margin.left - 8,
                y: y + 4,
                'text-anchor': 'end',
                fill: '#949BA4',
                'font-size': 11,
            });
            label.textContent = Number.isInteger(t) ? String(t) : t.toFixed(1);
            svg.appendChild(label);
        }

        // Vertical gridlines & X ticks
        for (const t of xAxis.ticks) {
            if (t < 0 || t > xMax + 1e-9) continue;
            const x = xScale(t);

            svg.appendChild(svgEl('line', {
                x1: x,
                x2: x,
                y1: margin.top,
                y2: margin.top + plotH,
                stroke: 'rgba(255, 255, 255, 0.07)',
                'stroke-width': 1,
            }));

            const label = svgEl('text', {
                x: x,
                y: margin.top + plotH + 16,
                'text-anchor': 'middle',
                fill: '#949BA4',
                'font-size': 11,
            });
            label.textContent = formatGames(t);
            svg.appendChild(label);
        }

        // Axis labels
        const xTitle = svgEl('text', {
            x: margin.left + plotW / 2,
            y: H - 4,
            'text-anchor': 'middle',
            fill: '#949BA4',
            'font-size': 11,
        });
        xTitle.textContent = 'Games';
        svg.appendChild(xTitle);

        const yTitle = svgEl('text', {
            x: 14,
            y: margin.top + plotH / 2,
            'text-anchor': 'middle',
            fill: '#949BA4',
            'font-size': 11,
            transform: `rotate(-90 14 ${margin.top + plotH / 2})`,
        });
        yTitle.textContent = 'Elo';
        svg.appendChild(yTitle);

        // Clipped data layer
        const dataGroup = svgEl('g', { 'clip-path': 'url(#elo-plot-clip)' });

        // Optional SPRT H0 / H1 bounds
        if (hasSprtBounds) {
            const bounds = [
                { val: data.elolower, color: 'rgba(250, 150, 150, 0.45)' },
                { val: data.eloupper, color: 'rgba(118, 213, 118, 0.45)' },
            ];
            for (const b of bounds) {
                if (b.val >= yAxis.min && b.val <= yAxis.max) {
                    const y = yScale(b.val);
                    dataGroup.appendChild(svgEl('line', {
                        x1: margin.left,
                        x2: margin.left + plotW,
                        y1: y,
                        y2: y,
                        stroke: b.color,
                        'stroke-width': 1,
                        'stroke-dasharray': '3 4',
                    }));
                }
            }
        }

        if (points.length === 1) {
            const [g, lo, elo, hi] = points[0];
            const x = xScale(g);
            const yLo = yScale(lo);
            const yHi = yScale(hi);
            const yElo = yScale(elo);

            dataGroup.appendChild(svgEl('line', {
                x1: x, x2: x, y1: yHi, y2: yLo,
                stroke: lineColor, 'stroke-width': 2, 'stroke-opacity': 0.55,
            }));
            dataGroup.appendChild(svgEl('circle', {
                cx: x, cy: yElo, r: 3.5, fill: lineColor,
            }));
        } else {
            // 95% CI semitransparent fill polygon
            const upperCoords = points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[3]).toFixed(1)}`);
            const lowerCoords = points.slice().reverse().map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`);
            const areaD = `M ${upperCoords.join(' L ')} L ${lowerCoords.join(' L ')} Z`;

            dataGroup.appendChild(svgEl('path', {
                d: areaD,
                fill: fillColor,
                stroke: 'none',
            }));

            // Subtle CI boundary strokes
            dataGroup.appendChild(svgEl('path', {
                d: `M ${upperCoords.join(' L ')}`,
                fill: 'none',
                stroke: lineColor,
                'stroke-opacity': 0.35,
                'stroke-width': 1,
            }));
            dataGroup.appendChild(svgEl('path', {
                d: `M ${points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`).join(' L ')}`,
                fill: 'none',
                stroke: lineColor,
                'stroke-opacity': 0.35,
                'stroke-width': 1,
            }));

            // Elo curve
            const eloD = 'M ' + points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[2]).toFixed(1)}`).join(' L ');
            dataGroup.appendChild(svgEl('path', {
                d: eloD,
                fill: 'none',
                stroke: lineColor,
                'stroke-width': 2,
                'stroke-linejoin': 'round',
                'stroke-linecap': 'round',
            }));
        }

        svg.appendChild(dataGroup);

        // Hover crosshair elements
        const hoverGroup = svgEl('g', { style: 'display: none;' });
        const hoverLine = svgEl('line', {
            y1: margin.top,
            y2: margin.top + plotH,
            stroke: 'rgba(219, 222, 225, 0.4)',
            'stroke-width': 1,
            'stroke-dasharray': '3 3',
        });
        const hoverDot = svgEl('circle', {
            r: 4,
            fill: lineColor,
            stroke: '#222222',
            'stroke-width': 1.5,
        });
        hoverGroup.appendChild(hoverLine);
        hoverGroup.appendChild(hoverDot);
        svg.appendChild(hoverGroup);

        // Tooltip
        const tooltip = document.createElement('div');
        tooltip.className = 'elo-graph-tooltip';

        // Interactive overlay
        const overlay = svgEl('rect', {
            x: margin.left,
            y: margin.top,
            width: plotW,
            height: plotH,
            fill: 'transparent',
            style: 'cursor: crosshair;',
        });

        function findNearest(gamesVal) {
            let best = points[0];
            let bestDist = Math.abs(points[0][0] - gamesVal);
            for (let i = 1; i < points.length; i++) {
                const dist = Math.abs(points[i][0] - gamesVal);
                if (dist < bestDist) {
                    bestDist = dist;
                    best = points[i];
                }
            }
            return best;
        }

        function updateHover(clientX) {
            const rect = svg.getBoundingClientRect();
            const svgX = ((clientX - rect.left) / rect.width) * W;
            const gamesVal = Math.max(0, Math.min(xMax, ((svgX - margin.left) / plotW) * xMax));
            const pt = findNearest(gamesVal);

            const px = xScale(pt[0]);
            const py = Math.max(margin.top, Math.min(margin.top + plotH, yScale(pt[2])));

            hoverLine.setAttribute('x1', px);
            hoverLine.setAttribute('x2', px);
            hoverDot.setAttribute('cx', px);
            hoverDot.setAttribute('cy', py);
            hoverGroup.style.display = '';

            const halfErr = ((pt[3] - pt[1]) / 2).toFixed(2);
            tooltip.innerHTML = `
                <div><span class="elo-graph-tooltip-muted">Games:</span> ${pt[0].toLocaleString()}</div>
                <div><span class="elo-graph-tooltip-muted">Elo:</span> ${formatSigned(pt[2])} &plusmn; ${halfErr}</div>
                <div><span class="elo-graph-tooltip-muted">95% CI:</span> [${formatSigned(pt[1])}, ${formatSigned(pt[3])}]</div>
            `;
            tooltip.style.display = 'block';

            const relX = (px / W) * rect.width;
            const relY = (py / H) * rect.height;
            const tipW = tooltip.offsetWidth;
            const tipH = tooltip.offsetHeight;

            let left = relX + 12;
            if (left + tipW > rect.width - 6) {
                left = Math.max(6, relX - tipW - 12);
            }
            let top = Math.max(6, Math.min(rect.height - tipH - 6, relY - tipH / 2));

            tooltip.style.left = `${left}px`;
            tooltip.style.top = `${top}px`;
        }

        function hideHover() {
            hoverGroup.style.display = 'none';
            tooltip.style.display = 'none';
        }

        overlay.addEventListener('mousemove', (e) => updateHover(e.clientX));
        overlay.addEventListener('mouseleave', hideHover);
        overlay.addEventListener('touchmove', (e) => {
            if (e.touches.length > 0) updateHover(e.touches[0].clientX);
        }, { passive: true });
        overlay.addEventListener('touchend', hideHover);

        svg.appendChild(overlay);
        wrap.appendChild(svg);
        wrap.appendChild(tooltip);
        container.appendChild(wrap);
    }

    // Colorblind-friendly palette (Okabe-Ito + extended distinct hues)
    const GAUNTLET_PALETTE = [
        '#56B4E9',
        '#E69F00',
        '#009E73',
        '#CC79A7',
        '#F0E442',
        '#D55E00',
        '#60A5FA',
        '#A78BFA',
        '#34D399',
        '#FB7185',
        '#FBBF24',
        '#2DD4BF',
        '#F472B6',
        '#818CF8',
        '#A3E635',
        '#38BDF8',
    ];

    function hexToRgba(hex, alpha) {
        const clean = hex.replace('#', '');
        const r = parseInt(clean.slice(0, 2), 16);
        const g = parseInt(clean.slice(2, 4), 16);
        const b = parseInt(clean.slice(4, 6), 16);
        return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }

    function computeMultiArmYBounds(arms, elolower, eloupper, includeAllCI) {
        let yMin = 0;
        let yMax = 0;

        for (const arm of arms) {
            for (const p of arm.points) {
                yMin = Math.min(yMin, p[2]);
                yMax = Math.max(yMax, p[2]);
            }
        }

        if (typeof elolower === 'number' && Number.isFinite(elolower)) {
            yMin = Math.min(yMin, elolower);
            yMax = Math.max(yMax, elolower);
        }
        if (typeof eloupper === 'number' && Number.isFinite(eloupper)) {
            yMin = Math.min(yMin, eloupper);
            yMax = Math.max(yMax, eloupper);
        }

        // Fit 95% CI bounds for arms without letting extreme early-pair CIs squash the plot.
        for (const arm of arms) {
            const pts = arm.points;
            if (!pts || pts.length === 0) continue;
            if (!includeAllCI && arms.length > 1 && pts.length > 1) {
                const last = pts[pts.length - 1];
                const finalHalf = Math.abs(last[3] - last[1]) / 2;
                const cap = Math.max(25, finalHalf * 2.5);
                if (finalHalf <= cap) {
                    yMin = Math.min(yMin, last[1]);
                    yMax = Math.max(yMax, last[3]);
                }
                continue;
            }
            const last = pts[pts.length - 1];
            const finalHalf = Math.abs(last[3] - last[1]) / 2;
            const maxHalfToFit = Math.max(40, finalHalf * 3.5);
            let usedCI = false;
            for (const p of pts) {
                const half = Math.abs(p[3] - p[1]) / 2;
                if (half <= maxHalfToFit) {
                    yMin = Math.min(yMin, p[1]);
                    yMax = Math.max(yMax, p[3]);
                    usedCI = true;
                }
            }
            if (!usedCI) {
                for (const p of pts) {
                    yMin = Math.min(yMin, p[1]);
                    yMax = Math.max(yMax, p[3]);
                }
            }
        }

        const span = Math.max(2, yMax - yMin);
        const pad = span * 0.1;
        return niceTicks(yMin - pad, yMax + pad, 5);
    }

    function render_gauntlet_elo_graph(data) {
        const container = document.getElementById('gauntlet-elo-graph');
        if (!container) return;

        if (!data || !Array.isArray(data.arms) || data.arms.length === 0) {
            container.style.display = 'none';
            return;
        }

        const arms = data.arms.map((arm, idx) => ({
            id: arm.id,
            index: arm.index,
            name: String(arm.name || `Candidate ${arm.index}`),
            status: String(arm.status || 'ACTIVE'),
            points: Array.isArray(arm.points) ? arm.points : [],
            color: GAUNTLET_PALETTE[idx % GAUNTLET_PALETTE.length],
        }));

        container.style.display = 'block';
        container.innerHTML = '';

        const hasSprtBounds =
            data.stopping_mode === 'SPRT' &&
            typeof data.elolower === 'number' &&
            typeof data.eloupper === 'number';

        const visibleIds = new Set(arms.map((a) => a.id));
        let hoveredArmId = null;
        let showAllCI = false;

        // Header
        const header = document.createElement('div');
        header.className = 'elo-graph-header';

        const title = document.createElement('span');
        title.textContent = 'Paired \u0394Elo vs Opening Pairs';
        header.appendChild(title);

        const controls = document.createElement('div');
        controls.className = 'gauntlet-elo-controls';

        if (hasSprtBounds) {
            const sprtLegend = document.createElement('span');
            sprtLegend.className = 'elo-graph-legend-item';
            const swatch = document.createElement('span');
            swatch.className = 'elo-graph-swatch-sprt';
            sprtLegend.appendChild(swatch);
            sprtLegend.appendChild(document.createTextNode(`SPRT [${data.elolower}, ${data.eloupper}]`));
            controls.appendChild(sprtLegend);
        }

        const ciToggle = document.createElement('button');
        ciToggle.type = 'button';
        ciToggle.className = 'gauntlet-elo-ci-toggle';
        ciToggle.textContent = '95% CI Bands';
        ciToggle.title = 'Toggle 95% confidence bands for all visible arms (single or hovered arm always shows CI)';
        ciToggle.addEventListener('click', () => {
            showAllCI = !showAllCI;
            ciToggle.classList.toggle('is-active', showAllCI);
            renderPlot();
        });
        controls.appendChild(ciToggle);

        header.appendChild(controls);
        container.appendChild(header);

        // Interactive clickable legend pills
        const legend = document.createElement('div');
        legend.className = 'gauntlet-elo-legend';
        const pillById = new Map();

        function syncPills() {
            for (const arm of arms) {
                const pill = pillById.get(arm.id);
                if (pill) {
                    pill.classList.toggle('is-hidden', !visibleIds.has(arm.id));
                }
            }
        }

        for (const arm of arms) {
            const pill = document.createElement('button');
            pill.type = 'button';
            pill.className = 'gauntlet-elo-pill';
            pill.title = 'Click to toggle visibility, double-click to focus only this arm, hover to inspect 95% CI';

            const swatch = document.createElement('span');
            swatch.className = 'gauntlet-elo-swatch';
            swatch.style.backgroundColor = arm.color;
            pill.appendChild(swatch);

            const label = document.createElement('span');
            label.textContent = `A${arm.index} ${arm.name}`;
            pill.appendChild(label);

            const statusBadge = document.createElement('span');
            statusBadge.className = `gauntlet-elo-status gauntlet-elo-status-${arm.status}`;
            statusBadge.textContent = arm.status;
            pill.appendChild(statusBadge);

            pill.addEventListener('click', () => {
                if (visibleIds.has(arm.id)) {
                    visibleIds.delete(arm.id);
                } else {
                    visibleIds.add(arm.id);
                }
                syncPills();
                renderPlot();
            });

            pill.addEventListener('dblclick', (e) => {
                e.preventDefault();
                if (visibleIds.size === 1 && visibleIds.has(arm.id)) {
                    for (const a of arms) visibleIds.add(a.id);
                } else {
                    visibleIds.clear();
                    visibleIds.add(arm.id);
                }
                syncPills();
                renderPlot();
            });

            pill.addEventListener('mouseenter', () => {
                if (!visibleIds.has(arm.id)) return;
                hoveredArmId = arm.id;
                renderPlot();
            });

            pill.addEventListener('mouseleave', () => {
                if (hoveredArmId === arm.id) {
                    hoveredArmId = null;
                    renderPlot();
                }
            });

            pillById.set(arm.id, pill);
            legend.appendChild(pill);
        }
        container.appendChild(legend);

        // Plot host
        const wrap = document.createElement('div');
        wrap.className = 'elo-graph-wrap';
        container.appendChild(wrap);

        const anyArmHasPoints = arms.some((a) => a.points.length > 0);

        function renderPlot() {
            wrap.innerHTML = '';

            if (!anyArmHasPoints) {
                const empty = document.createElement('div');
                empty.className = 'gauntlet-elo-empty';
                empty.textContent = 'Elo progression graph will appear after 2+ opening pairs are reported.';
                wrap.appendChild(empty);
                return;
            }

            const visibleArms = arms.filter((a) => visibleIds.has(a.id) && a.points.length > 0);
            if (visibleArms.length === 0) {
                const empty = document.createElement('div');
                empty.className = 'gauntlet-elo-empty';
                empty.textContent = 'Select at least one candidate arm with reported pairs to display.';
                wrap.appendChild(empty);
                return;
            }

            const W = 960;
            const H = 280;
            const margin = { top: 14, right: 20, bottom: 36, left: 62 };
            const plotW = W - margin.left - margin.right;
            const plotH = H - margin.top - margin.bottom;

            let maxPairs = 1;
            for (const arm of visibleArms) {
                const lastPt = arm.points[arm.points.length - 1];
                if (lastPt[0] > maxPairs) maxPairs = lastPt[0];
            }

            const xAxis = niceTicks(0, maxPairs, 6);
            const xMax = Math.max(maxPairs, xAxis.max);
            const yAxis = computeMultiArmYBounds(
                visibleArms,
                hasSprtBounds ? data.elolower : null,
                hasSprtBounds ? data.eloupper : null,
                showAllCI || visibleArms.length === 1
            );

            const xScale = (p) => margin.left + (p / xMax) * plotW;
            const yScale = (e) => margin.top + (1 - (e - yAxis.min) / (yAxis.max - yAxis.min)) * plotH;

            const svg = svgEl('svg', {
                class: 'elo-graph-svg',
                viewBox: `0 0 ${W} ${H}`,
                role: 'img',
                'aria-label': 'Paired Delta Elo vs Opening Pairs per gauntlet candidate',
            });

            const defs = svgEl('defs');
            const clip = svgEl('clipPath', { id: 'gauntlet-elo-plot-clip' });
            clip.appendChild(svgEl('rect', { x: margin.left, y: margin.top, width: plotW, height: plotH }));
            defs.appendChild(clip);
            svg.appendChild(defs);

            // Plot background
            svg.appendChild(svgEl('rect', {
                x: margin.left,
                y: margin.top,
                width: plotW,
                height: plotH,
                fill: 'var(--color1)',
                stroke: 'var(--color3)',
                'stroke-width': 1,
            }));

            // Horizontal gridlines & Y ticks
            for (const t of yAxis.ticks) {
                if (t < yAxis.min - 1e-9 || t > yAxis.max + 1e-9) continue;
                const y = yScale(t);
                const isZero = Math.abs(t) < 1e-9;

                svg.appendChild(svgEl('line', {
                    x1: margin.left,
                    x2: margin.left + plotW,
                    y1: y,
                    y2: y,
                    stroke: isZero ? 'rgba(219, 222, 225, 0.35)' : 'rgba(255, 255, 255, 0.07)',
                    'stroke-width': isZero ? 1.2 : 1,
                    ...(isZero ? { 'stroke-dasharray': '4 4' } : {}),
                }));

                const label = svgEl('text', {
                    x: margin.left - 8,
                    y: y + 4,
                    'text-anchor': 'end',
                    fill: '#949BA4',
                    'font-size': 11,
                });
                label.textContent = Number.isInteger(t) ? String(t) : t.toFixed(1);
                svg.appendChild(label);
            }

            // Vertical gridlines & X ticks
            for (const t of xAxis.ticks) {
                if (t < 0 || t > xMax + 1e-9) continue;
                const x = xScale(t);

                svg.appendChild(svgEl('line', {
                    x1: x,
                    x2: x,
                    y1: margin.top,
                    y2: margin.top + plotH,
                    stroke: 'rgba(255, 255, 255, 0.07)',
                    'stroke-width': 1,
                }));

                const label = svgEl('text', {
                    x: x,
                    y: margin.top + plotH + 16,
                    'text-anchor': 'middle',
                    fill: '#949BA4',
                    'font-size': 11,
                });
                label.textContent = formatGames(t);
                svg.appendChild(label);
            }

            // Axis titles
            const xTitle = svgEl('text', {
                x: margin.left + plotW / 2,
                y: H - 4,
                'text-anchor': 'middle',
                fill: '#949BA4',
                'font-size': 11,
            });
            xTitle.textContent = 'Opening Pairs';
            svg.appendChild(xTitle);

            const yTitle = svgEl('text', {
                x: 15,
                y: margin.top + plotH / 2,
                'text-anchor': 'middle',
                fill: '#949BA4',
                'font-size': 11,
                transform: `rotate(-90 15 ${margin.top + plotH / 2})`,
            });
            yTitle.textContent = 'Paired \u0394Elo vs Baseline';
            svg.appendChild(yTitle);

            const dataGroup = svgEl('g', { 'clip-path': 'url(#gauntlet-elo-plot-clip)' });

            // SPRT reference lines
            if (hasSprtBounds) {
                const bounds = [
                    { val: data.elolower, color: 'rgba(250, 150, 150, 0.48)' },
                    { val: data.eloupper, color: 'rgba(118, 213, 118, 0.48)' },
                ];
                for (const b of bounds) {
                    if (b.val >= yAxis.min && b.val <= yAxis.max) {
                        const y = yScale(b.val);
                        dataGroup.appendChild(svgEl('line', {
                            x1: margin.left,
                            x2: margin.left + plotW,
                            y1: y,
                            y2: y,
                            stroke: b.color,
                            'stroke-width': 1.1,
                            'stroke-dasharray': '3 4',
                        }));
                    }
                }
            }

            // Draw CI bands first so progression lines always stay crisp on top
            for (const arm of visibleArms) {
                const showCI =
                    showAllCI ||
                    visibleArms.length === 1 ||
                    hoveredArmId === arm.id;
                if (!showCI) continue;

                const pts = arm.points;
                if (pts.length === 1) {
                    const [pr, lo, , hi] = pts[0];
                    const x = xScale(pr);
                    dataGroup.appendChild(svgEl('line', {
                        x1: x,
                        x2: x,
                        y1: yScale(hi),
                        y2: yScale(lo),
                        stroke: arm.color,
                        'stroke-width': 2,
                        'stroke-opacity': 0.55,
                    }));
                } else {
                    const upperCoords = pts.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[3]).toFixed(1)}`);
                    const lowerCoords = pts.slice().reverse().map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`);
                    const areaD = `M ${upperCoords.join(' L ')} L ${lowerCoords.join(' L ')} Z`;
                    const bandAlpha = (hoveredArmId === arm.id || visibleArms.length === 1) ? 0.22 : 0.13;

                    dataGroup.appendChild(svgEl('path', {
                        d: areaD,
                        fill: hexToRgba(arm.color, bandAlpha),
                        stroke: 'none',
                    }));
                    dataGroup.appendChild(svgEl('path', {
                        d: `M ${upperCoords.join(' L ')}`,
                        fill: 'none',
                        stroke: arm.color,
                        'stroke-opacity': 0.35,
                        'stroke-width': 1,
                    }));
                    dataGroup.appendChild(svgEl('path', {
                        d: `M ${pts.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`).join(' L ')}`,
                        fill: 'none',
                        stroke: arm.color,
                        'stroke-opacity': 0.35,
                        'stroke-width': 1,
                    }));
                }
            }

            // Draw progression lines (or single-point markers)
            for (const arm of visibleArms) {
                const pts = arm.points;
                const isFocused = hoveredArmId === null || hoveredArmId === arm.id;
                const strokeOpacity = isFocused ? 1.0 : 0.3;
                const strokeWidth = (hoveredArmId === arm.id) ? 2.6 : 2;

                if (pts.length === 1) {
                    const [pr, lo, elo, hi] = pts[0];
                    const x = xScale(pr);
                    dataGroup.appendChild(svgEl('line', {
                        x1: x,
                        x2: x,
                        y1: yScale(hi),
                        y2: yScale(lo),
                        stroke: arm.color,
                        'stroke-width': 2,
                        'stroke-opacity': isFocused ? 0.55 : 0.2,
                    }));
                    dataGroup.appendChild(svgEl('circle', {
                        cx: x,
                        cy: yScale(elo),
                        r: 4,
                        fill: arm.color,
                        'fill-opacity': strokeOpacity,
                    }));
                } else {
                    const eloD = 'M ' + pts.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[2]).toFixed(1)}`).join(' L ');
                    dataGroup.appendChild(svgEl('path', {
                        d: eloD,
                        fill: 'none',
                        stroke: arm.color,
                        'stroke-width': strokeWidth,
                        'stroke-opacity': strokeOpacity,
                        'stroke-linejoin': 'round',
                        'stroke-linecap': 'round',
                    }));
                }
            }

            svg.appendChild(dataGroup);

            // Hover crosshair + per-arm dots
            const hoverGroup = svgEl('g', { style: 'display: none;' });
            const hoverLine = svgEl('line', {
                y1: margin.top,
                y2: margin.top + plotH,
                stroke: 'rgba(219, 222, 225, 0.4)',
                'stroke-width': 1,
                'stroke-dasharray': '3 3',
            });
            hoverGroup.appendChild(hoverLine);

            const hoverDots = new Map();
            for (const arm of visibleArms) {
                const dot = svgEl('circle', {
                    r: 4,
                    fill: arm.color,
                    stroke: '#222222',
                    'stroke-width': 1.5,
                });
                hoverDots.set(arm.id, dot);
                hoverGroup.appendChild(dot);
            }
            svg.appendChild(hoverGroup);

            const tooltip = document.createElement('div');
            tooltip.className = 'elo-graph-tooltip';

            const overlay = svgEl('rect', {
                x: margin.left,
                y: margin.top,
                width: plotW,
                height: plotH,
                fill: 'transparent',
                style: 'cursor: crosshair;',
            });

            function findNearestPoint(pts, pairsVal) {
                let best = pts[0];
                let bestDist = Math.abs(pts[0][0] - pairsVal);
                for (let i = 1; i < pts.length; i++) {
                    const dist = Math.abs(pts[i][0] - pairsVal);
                    if (dist < bestDist) {
                        bestDist = dist;
                        best = pts[i];
                    }
                }
                return best;
            }

            function updateHover(clientX) {
                const rect = svg.getBoundingClientRect();
                if (rect.width <= 0) return;
                const svgX = ((clientX - rect.left) / rect.width) * W;
                const pairsVal = Math.max(0, Math.min(xMax, ((svgX - margin.left) / plotW) * xMax));

                const hits = [];
                let anchorPairs = null;
                let anchorDist = Infinity;

                for (const arm of visibleArms) {
                    const pt = findNearestPoint(arm.points, pairsVal);
                    hits.push({ arm, pt });
                    const d = Math.abs(pt[0] - pairsVal);
                    if (d < anchorDist) {
                        anchorDist = d;
                        anchorPairs = pt[0];
                    }
                }

                const px = xScale(anchorPairs);
                hoverLine.setAttribute('x1', px);
                hoverLine.setAttribute('x2', px);

                let avgPy = 0;
                for (const { arm, pt } of hits) {
                    const dot = hoverDots.get(arm.id);
                    const dx = xScale(pt[0]);
                    const dy = Math.max(margin.top, Math.min(margin.top + plotH, yScale(pt[2])));
                    dot.setAttribute('cx', dx);
                    dot.setAttribute('cy', dy);
                    avgPy += dy;
                }
                avgPy = hits.length > 0 ? avgPy / hits.length : margin.top + plotH / 2;
                hoverGroup.style.display = '';

                // Build tooltip safely with DOM nodes (no unescaped HTML)
                tooltip.innerHTML = '';
                const hdr = document.createElement('div');
                hdr.className = 'gauntlet-elo-tooltip-hdr';
                const hdrLabel = document.createElement('span');
                hdrLabel.className = 'elo-graph-tooltip-muted';
                hdrLabel.textContent = 'Opening Pairs: ';
                hdr.appendChild(hdrLabel);
                hdr.appendChild(document.createTextNode(anchorPairs.toLocaleString()));
                tooltip.appendChild(hdr);

                for (const { arm, pt } of hits) {
                    const row = document.createElement('div');
                    row.className = 'gauntlet-elo-tooltip-row';

                    const armSpan = document.createElement('span');
                    armSpan.className = 'gauntlet-elo-tooltip-arm';
                    const dotSpan = document.createElement('span');
                    dotSpan.className = 'gauntlet-elo-swatch';
                    dotSpan.style.backgroundColor = arm.color;
                    armSpan.appendChild(dotSpan);
                    armSpan.appendChild(document.createTextNode(`A${arm.index} ${arm.name}`));
                    row.appendChild(armSpan);

                    const halfErr = ((pt[3] - pt[1]) / 2).toFixed(2);
                    const valSpan = document.createElement('span');
                    valSpan.className = 'gauntlet-elo-tooltip-val';
                    let valText = `${formatSigned(pt[2])} \u00b1 ${halfErr}`;
                    if (pt[0] !== anchorPairs) {
                        valText += ` (${pt[0].toLocaleString()}p)`;
                    }
                    valSpan.textContent = valText;
                    row.appendChild(valSpan);

                    tooltip.appendChild(row);
                }

                tooltip.style.display = 'block';

                const relX = (px / W) * rect.width;
                const relY = (avgPy / H) * rect.height;
                const tipW = tooltip.offsetWidth;
                const tipH = tooltip.offsetHeight;

                let left = relX + 12;
                if (left + tipW > rect.width - 6) {
                    left = Math.max(6, relX - tipW - 12);
                }
                let top = Math.max(6, Math.min(rect.height - tipH - 6, relY - tipH / 2));

                tooltip.style.left = `${left}px`;
                tooltip.style.top = `${top}px`;
            }

            function hideHover() {
                hoverGroup.style.display = 'none';
                tooltip.style.display = 'none';
            }

            overlay.addEventListener('mousemove', (e) => updateHover(e.clientX));
            overlay.addEventListener('mouseleave', hideHover);
            overlay.addEventListener('touchmove', (e) => {
                if (e.touches.length > 0) updateHover(e.touches[0].clientX);
            }, { passive: true });
            overlay.addEventListener('touchend', hideHover);

            svg.appendChild(overlay);
            wrap.appendChild(svg);
            wrap.appendChild(tooltip);
        }

        renderPlot();
    }

    let cachedGauntletGraphData = undefined;

    function getGauntletGraphData() {
        if (cachedGauntletGraphData !== undefined) return cachedGauntletGraphData;
        const el = document.getElementById('gauntlet-elo-graph-data');
        if (!el) {
            cachedGauntletGraphData = null;
            return null;
        }
        try {
            cachedGauntletGraphData = JSON.parse(el.textContent);
        } catch (_err) {
            cachedGauntletGraphData = null;
        }
        return cachedGauntletGraphData;
    }

    function render_gauntlet_arm_elo_graph(entryId) {
        const container = document.getElementById('gauntlet-arm-graph-' + entryId);
        if (!container) return;
        if (container.dataset.rendered === '1') return;

        const data = getGauntletGraphData();
        const arms = (data && Array.isArray(data.arms)) ? data.arms : [];
        const arm = arms.find((a) => String(a.id) === String(entryId));

        container.dataset.rendered = '1';
        container.innerHTML = '';

        const status = arm ? String(arm.status || 'ACTIVE') : 'ACTIVE';
        let lineColor = '#8BBAD6';
        let fillColor = 'rgba(139, 186, 214, 0.22)';
        if (status === 'PASSED') {
            lineColor = '#76D576';
            fillColor = 'rgba(118, 213, 118, 0.22)';
        } else if (status === 'FAILED') {
            lineColor = '#FA9696';
            fillColor = 'rgba(250, 150, 150, 0.22)';
        }

        const hasSprtBounds =
            data &&
            data.stopping_mode === 'SPRT' &&
            typeof data.elolower === 'number' &&
            typeof data.eloupper === 'number';

        // Header + compact legend
        const header = document.createElement('div');
        header.className = 'elo-graph-header gauntlet-arm-graph-header';

        const title = document.createElement('span');
        title.textContent = 'Paired \u0394Elo vs Opening Pairs';
        header.appendChild(title);

        const legend = document.createElement('div');
        legend.className = 'elo-graph-legend';

        const eloItem = document.createElement('span');
        eloItem.className = 'elo-graph-legend-item';
        const eloSwatch = document.createElement('span');
        eloSwatch.className = 'elo-graph-swatch-line';
        eloSwatch.style.background = lineColor;
        eloItem.appendChild(eloSwatch);
        eloItem.appendChild(document.createTextNode('\u0394Elo'));
        legend.appendChild(eloItem);

        const ciItem = document.createElement('span');
        ciItem.className = 'elo-graph-legend-item';
        const ciSwatch = document.createElement('span');
        ciSwatch.className = 'elo-graph-swatch-band';
        ciSwatch.style.background = fillColor;
        ciSwatch.style.border = `1px solid ${lineColor}55`;
        ciItem.appendChild(ciSwatch);
        ciItem.appendChild(document.createTextNode('95% CI'));
        legend.appendChild(ciItem);

        if (hasSprtBounds) {
            const sprtItem = document.createElement('span');
            sprtItem.className = 'elo-graph-legend-item';
            const sprtSwatch = document.createElement('span');
            sprtSwatch.className = 'elo-graph-swatch-sprt';
            sprtItem.appendChild(sprtSwatch);
            sprtItem.appendChild(document.createTextNode(`SPRT [${data.elolower}, ${data.eloupper}]`));
            legend.appendChild(sprtItem);
        }

        header.appendChild(legend);
        container.appendChild(header);

        const points = (arm && Array.isArray(arm.points)) ? arm.points : [];
        if (points.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'gauntlet-elo-empty';
            empty.textContent = 'Elo progression graph will appear after 2+ opening pairs are reported.';
            container.appendChild(empty);
            return;
        }

        const W = 540;
        const H = 215;
        const margin = { top: 12, right: 16, bottom: 32, left: 48 };
        const plotW = W - margin.left - margin.right;
        const plotH = H - margin.top - margin.bottom;

        const maxPairs = Math.max(1, points[points.length - 1][0]);
        const xAxis = niceTicks(0, maxPairs, 5);
        const xMax = Math.max(maxPairs, xAxis.max);
        const yAxis = computeYBounds(
            points,
            hasSprtBounds ? data.elolower : null,
            hasSprtBounds ? data.eloupper : null
        );

        const xScale = (p) => margin.left + (p / xMax) * plotW;
        const yScale = (e) => margin.top + (1 - (e - yAxis.min) / (yAxis.max - yAxis.min)) * plotH;

        const wrap = document.createElement('div');
        wrap.className = 'elo-graph-wrap';

        const clipId = `gauntlet-arm-plot-clip-${entryId}`;
        const svg = svgEl('svg', {
            class: 'elo-graph-svg',
            viewBox: `0 0 ${W} ${H}`,
            role: 'img',
            'aria-label': 'Paired Delta Elo and 95% confidence interval per opening pairs',
        });

        const defs = svgEl('defs');
        const clip = svgEl('clipPath', { id: clipId });
        clip.appendChild(svgEl('rect', { x: margin.left, y: margin.top, width: plotW, height: plotH }));
        defs.appendChild(clip);
        svg.appendChild(defs);

        // Plot background
        svg.appendChild(svgEl('rect', {
            x: margin.left,
            y: margin.top,
            width: plotW,
            height: plotH,
            fill: '#222222',
            stroke: '#3B3B3B',
            'stroke-width': 1,
        }));

        // Horizontal gridlines & Y ticks
        for (const t of yAxis.ticks) {
            if (t < yAxis.min - 1e-9 || t > yAxis.max + 1e-9) continue;
            const y = yScale(t);
            const isZero = Math.abs(t) < 1e-9;

            svg.appendChild(svgEl('line', {
                x1: margin.left,
                x2: margin.left + plotW,
                y1: y,
                y2: y,
                stroke: isZero ? 'rgba(219, 222, 225, 0.35)' : 'rgba(255, 255, 255, 0.07)',
                'stroke-width': isZero ? 1.2 : 1,
                ...(isZero ? { 'stroke-dasharray': '4 4' } : {}),
            }));

            const label = svgEl('text', {
                x: margin.left - 7,
                y: y + 3.5,
                'text-anchor': 'end',
                fill: '#949BA4',
                'font-size': 10.5,
            });
            label.textContent = Number.isInteger(t) ? String(t) : t.toFixed(1);
            svg.appendChild(label);
        }

        // Vertical gridlines & X ticks
        for (const t of xAxis.ticks) {
            if (t < 0 || t > xMax + 1e-9) continue;
            const x = xScale(t);

            svg.appendChild(svgEl('line', {
                x1: x,
                x2: x,
                y1: margin.top,
                y2: margin.top + plotH,
                stroke: 'rgba(255, 255, 255, 0.07)',
                'stroke-width': 1,
            }));

            const label = svgEl('text', {
                x: x,
                y: margin.top + plotH + 14,
                'text-anchor': 'middle',
                fill: '#949BA4',
                'font-size': 10.5,
            });
            label.textContent = formatGames(t);
            svg.appendChild(label);
        }

        // Axis titles
        const xTitle = svgEl('text', {
            x: margin.left + plotW / 2,
            y: H - 3,
            'text-anchor': 'middle',
            fill: '#949BA4',
            'font-size': 10.5,
        });
        xTitle.textContent = 'Opening Pairs';
        svg.appendChild(xTitle);

        const yTitle = svgEl('text', {
            x: 13,
            y: margin.top + plotH / 2,
            'text-anchor': 'middle',
            fill: '#949BA4',
            'font-size': 10.5,
            transform: `rotate(-90 13 ${margin.top + plotH / 2})`,
        });
        yTitle.textContent = '\u0394Elo';
        svg.appendChild(yTitle);

        // Clipped data layer
        const dataGroup = svgEl('g', { 'clip-path': `url(#${clipId})` });

        // SPRT bounds reference lines
        if (hasSprtBounds) {
            const bounds = [
                { val: data.elolower, color: 'rgba(250, 150, 150, 0.48)' },
                { val: data.eloupper, color: 'rgba(118, 213, 118, 0.48)' },
            ];
            for (const b of bounds) {
                if (b.val >= yAxis.min && b.val <= yAxis.max) {
                    const y = yScale(b.val);
                    dataGroup.appendChild(svgEl('line', {
                        x1: margin.left,
                        x2: margin.left + plotW,
                        y1: y,
                        y2: y,
                        stroke: b.color,
                        'stroke-width': 1,
                        'stroke-dasharray': '3 4',
                    }));
                }
            }
        }

        if (points.length === 1) {
            const [pr, lo, elo, hi] = points[0];
            const x = xScale(pr);
            dataGroup.appendChild(svgEl('line', {
                x1: x,
                x2: x,
                y1: yScale(hi),
                y2: yScale(lo),
                stroke: lineColor,
                'stroke-width': 2,
                'stroke-opacity': 0.55,
            }));
            dataGroup.appendChild(svgEl('circle', {
                cx: x,
                cy: yScale(elo),
                r: 3.5,
                fill: lineColor,
            }));
        } else {
            const upperCoords = points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[3]).toFixed(1)}`);
            const lowerCoords = points.slice().reverse().map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`);
            const areaD = `M ${upperCoords.join(' L ')} L ${lowerCoords.join(' L ')} Z`;

            dataGroup.appendChild(svgEl('path', {
                d: areaD,
                fill: fillColor,
                stroke: 'none',
            }));
            dataGroup.appendChild(svgEl('path', {
                d: `M ${upperCoords.join(' L ')}`,
                fill: 'none',
                stroke: lineColor,
                'stroke-opacity': 0.35,
                'stroke-width': 1,
            }));
            dataGroup.appendChild(svgEl('path', {
                d: `M ${points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[1]).toFixed(1)}`).join(' L ')}`,
                fill: 'none',
                stroke: lineColor,
                'stroke-opacity': 0.35,
                'stroke-width': 1,
            }));

            const eloD = 'M ' + points.map((p) => `${xScale(p[0]).toFixed(1)},${yScale(p[2]).toFixed(1)}`).join(' L ');
            dataGroup.appendChild(svgEl('path', {
                d: eloD,
                fill: 'none',
                stroke: lineColor,
                'stroke-width': 2,
                'stroke-linejoin': 'round',
                'stroke-linecap': 'round',
            }));
        }

        svg.appendChild(dataGroup);

        // Hover crosshair + tooltip
        const hoverGroup = svgEl('g', { style: 'display: none;' });
        const hoverLine = svgEl('line', {
            y1: margin.top,
            y2: margin.top + plotH,
            stroke: 'rgba(219, 222, 225, 0.4)',
            'stroke-width': 1,
            'stroke-dasharray': '3 3',
        });
        const hoverDot = svgEl('circle', {
            r: 4,
            fill: lineColor,
            stroke: '#222222',
            'stroke-width': 1.5,
        });
        hoverGroup.appendChild(hoverLine);
        hoverGroup.appendChild(hoverDot);
        svg.appendChild(hoverGroup);

        const tooltip = document.createElement('div');
        tooltip.className = 'elo-graph-tooltip';

        const overlay = svgEl('rect', {
            x: margin.left,
            y: margin.top,
            width: plotW,
            height: plotH,
            fill: 'transparent',
            style: 'cursor: crosshair;',
        });

        function findNearest(pairsVal) {
            let best = points[0];
            let bestDist = Math.abs(points[0][0] - pairsVal);
            for (let i = 1; i < points.length; i++) {
                const dist = Math.abs(points[i][0] - pairsVal);
                if (dist < bestDist) {
                    bestDist = dist;
                    best = points[i];
                }
            }
            return best;
        }

        function updateHover(clientX) {
            const rect = svg.getBoundingClientRect();
            if (rect.width <= 0) return;
            const svgX = ((clientX - rect.left) / rect.width) * W;
            const pairsVal = Math.max(0, Math.min(xMax, ((svgX - margin.left) / plotW) * xMax));
            const pt = findNearest(pairsVal);

            const px = xScale(pt[0]);
            const py = Math.max(margin.top, Math.min(margin.top + plotH, yScale(pt[2])));

            hoverLine.setAttribute('x1', px);
            hoverLine.setAttribute('x2', px);
            hoverDot.setAttribute('cx', px);
            hoverDot.setAttribute('cy', py);
            hoverGroup.style.display = '';

            const halfErr = ((pt[3] - pt[1]) / 2).toFixed(2);
            tooltip.innerHTML = '';

            const rows = [
                ['Pairs: ', pt[0].toLocaleString()],
                ['\u0394Elo: ', `${formatSigned(pt[2])} \u00b1 ${halfErr}`],
                ['95% CI: ', `[${formatSigned(pt[1])}, ${formatSigned(pt[3])}]`],
            ];
            for (const [lbl, val] of rows) {
                const rowDiv = document.createElement('div');
                const lblSpan = document.createElement('span');
                lblSpan.className = 'elo-graph-tooltip-muted';
                lblSpan.textContent = lbl;
                rowDiv.appendChild(lblSpan);
                rowDiv.appendChild(document.createTextNode(val));
                tooltip.appendChild(rowDiv);
            }
            tooltip.style.display = 'block';

            const relX = (px / W) * rect.width;
            const relY = (py / H) * rect.height;
            const tipW = tooltip.offsetWidth;
            const tipH = tooltip.offsetHeight;

            let left = relX + 12;
            if (left + tipW > rect.width - 6) {
                left = Math.max(6, relX - tipW - 12);
            }
            const top = Math.max(6, Math.min(rect.height - tipH - 6, relY - tipH / 2));

            tooltip.style.left = `${left}px`;
            tooltip.style.top = `${top}px`;
        }

        function hideHover() {
            hoverGroup.style.display = 'none';
            tooltip.style.display = 'none';
        }

        overlay.addEventListener('mousemove', (e) => updateHover(e.clientX));
        overlay.addEventListener('mouseleave', hideHover);
        overlay.addEventListener('touchmove', (e) => {
            if (e.touches.length > 0) updateHover(e.touches[0].clientX);
        }, { passive: true });
        overlay.addEventListener('touchend', hideHover);

        svg.appendChild(overlay);
        wrap.appendChild(svg);
        wrap.appendChild(tooltip);
        container.appendChild(wrap);
    }

    window.render_elo_graph = render_elo_graph;
    window.render_gauntlet_elo_graph = render_gauntlet_elo_graph;
    window.render_gauntlet_arm_elo_graph = render_gauntlet_arm_elo_graph;
})();
