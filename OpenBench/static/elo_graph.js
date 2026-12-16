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

    window.render_elo_graph = render_elo_graph;
})();
