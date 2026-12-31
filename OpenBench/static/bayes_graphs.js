(function () {
    'use strict';

    const SVG_NS = 'http://www.w3.org/2000/svg';

    // Viridis colormap stops (kiudee / matplotlib aesthetic)
    const VIRIDIS = [
        [68, 1, 84],
        [72, 40, 120],
        [62, 74, 137],
        [49, 104, 142],
        [38, 130, 142],
        [31, 158, 137],
        [53, 183, 121],
        [109, 205, 89],
        [180, 222, 44],
        [253, 231, 37],
    ];

    let _plotData = null;
    let _summaryPayload = null;
    let _activeTab = 'matrix';

    function viridisRGB(t) {
        const clamped = Math.max(0, Math.min(1, t));
        const pos = clamped * (VIRIDIS.length - 1);
        const idx = Math.floor(pos);
        const frac = pos - idx;
        const c0 = VIRIDIS[idx];
        const c1 = VIRIDIS[Math.min(idx + 1, VIRIDIS.length - 1)];
        return [
            Math.round(c0[0] + (c1[0] - c0[0]) * frac),
            Math.round(c0[1] + (c1[1] - c0[1]) * frac),
            Math.round(c0[2] + (c1[2] - c0[2]) * frac),
        ];
    }

    function svgEl(tag, attrs, text) {
        const el = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            for (const [k, v] of Object.entries(attrs)) {
                el.setAttribute(k, String(v));
            }
        }
        if (text !== undefined) el.textContent = String(text);
        return el;
    }

    function fmtNum(v) {
        if (typeof v !== 'number' || !isFinite(v)) return String(v);
        if (Math.abs(v) >= 100 || Number.isInteger(v)) return String(Math.round(v * 100) / 100);
        if (Math.abs(v) >= 1) return v.toFixed(3).replace(/\.?0+$/, '');
        return v.toPrecision(3);
    }

    function fmtElo(v) {
        return (v >= 0 ? '+' : '') + Number(v).toFixed(1);
    }

    function mapAxis(val, spec) {
        const lo = Number(spec.min_value !== undefined ? spec.min_value : spec.min);
        const hi = Number(spec.max_value !== undefined ? spec.max_value : spec.max);
        if (hi <= lo) return 0.5;
        if (spec.prior === 'log-uniform' && lo > 0 && val > 0) {
            return (Math.log(val) - Math.log(lo)) / (Math.log(hi) - Math.log(lo));
        }
        return (val - lo) / (hi - lo);
    }

    function showTooltip(evt, html) {
        const tip = document.getElementById('bayes-tooltip');
        if (!tip) return;
        tip.innerHTML = html;
        tip.style.display = 'block';
        const pad = 14;
        let left = evt.clientX + pad;
        let top = evt.clientY + pad;
        if (left + tip.offsetWidth > window.innerWidth - 10) {
            left = evt.clientX - tip.offsetWidth - pad;
        }
        if (top + tip.offsetHeight > window.innerHeight - 10) {
            top = evt.clientY - tip.offsetHeight - pad;
        }
        tip.style.left = left + 'px';
        tip.style.top = top + 'px';
    }

    function hideTooltip() {
        const tip = document.getElementById('bayes-tooltip');
        if (tip) tip.style.display = 'none';
    }

    function pointTooltipHtml(pt) {
        const pLines = Object.entries(pt.params || {})
            .map(([k, v]) => `<div><span style="color:#9aa3b2">${k}:</span> ${v}</div>`)
            .join('');
        const ci = (1.96 * (pt.elo_std || 0)).toFixed(1);
        const hexa = pt.hexa ? `[${pt.hexa.join(', ')}]` : '';
        return (
            `<div><strong>Eval #${pt.iter}</strong> — <strong>${fmtElo(pt.elo)} ± ${ci} Elo</strong> (${pt.games} games)</div>` +
            (hexa ? `<div style="color:#9aa3b2">Hexa (LL,LD,DD,WL,DW,WW): ${hexa}</div>` : '') +
            `<div style="margin-top:4px; border-top:1px solid #333; padding-top:3px;">${pLines}</div>`
        );
    }

    // ------------------------------------------------------------------
    // 2D Heatmap Canvas + SVG Overlay
    // ------------------------------------------------------------------
    function render2DHeatmapCell(grid, data, cellW, cellH, showXAxis, showYAxis) {
        const padL = showYAxis ? 44 : 8;
        const padR = 8;
        const padT = 8;
        const padB = showXAxis ? 32 : 8;
        const plotW = cellW - padL - padR;
        const plotH = cellH - padT - padB;

        const wrap = document.createElement('div');
        wrap.className = 'bayes-cell';
        wrap.style.width = cellW + 'px';
        wrap.style.height = cellH + 'px';

        // Bilinear Viridis Canvas for the interior plot region
        const canvas = document.createElement('canvas');
        canvas.width = plotW;
        canvas.height = plotH;
        canvas.style.position = 'absolute';
        canvas.style.left = padL + 'px';
        canvas.style.top = padT + 'px';

        const ctx = canvas.getContext('2d');
        const img = ctx.createImageData(plotW, plotH);
        const z = grid.z;
        const ny = z.length;
        const nx = z[0].length;
        const zMin = data._zMin !== undefined ? data._zMin : grid.z_min;
        const zMax = data._zMax !== undefined ? data._zMax : grid.z_max;
        const zSpan = Math.max(zMax - zMin, 1e-6);

        for (let py = 0; py < plotH; py++) {
            // y=0 at bottom, y=ny-1 at top
            const fy = (1 - py / Math.max(1, plotH - 1)) * (ny - 1);
            const y0 = Math.floor(fy);
            const y1 = Math.min(ny - 1, y0 + 1);
            const ty = fy - y0;
            for (let px = 0; px < plotW; px++) {
                const fx = (px / Math.max(1, plotW - 1)) * (nx - 1);
                const x0 = Math.floor(fx);
                const x1 = Math.min(nx - 1, x0 + 1);
                const tx = fx - x0;
                const val =
                    z[y0][x0] * (1 - tx) * (1 - ty) +
                    z[y0][x1] * tx * (1 - ty) +
                    z[y1][x0] * (1 - tx) * ty +
                    z[y1][x1] * tx * ty;
                const [r, g, b] = viridisRGB((val - zMin) / zSpan);
                const off = (py * plotW + px) * 4;
                img.data[off] = r;
                img.data[off + 1] = g;
                img.data[off + 2] = b;
                img.data[off + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
        wrap.appendChild(canvas);

        // SVG overlay for axes, scatter points, and optimum star
        const svg = svgEl('svg', { width: cellW, height: cellH, style: 'position:absolute;left:0;top:0;' });
        svg.appendChild(svgEl('rect', {
            x: padL, y: padT, width: plotW, height: plotH,
            fill: 'none', stroke: 'rgba(255,255,255,0.2)', 'stroke-width': 1,
        }));

        const specX = data.params[grid.x_index];
        const specY = data.params[grid.y_index];

        // Evaluated points (skip out-of-bounds historical points after bounds shrinking)
        for (const pt of (data.points || [])) {
            const ux = mapAxis(pt.params[specX.name], specX);
            const uy = mapAxis(pt.params[specY.name], specY);
            if (ux < 0 || ux > 1 || uy < 0 || uy > 1) continue;
            const cx = padL + ux * plotW;
            const cy = padT + (1 - uy) * plotH;
            const dot = svgEl('circle', {
                cx: cx.toFixed(1), cy: cy.toFixed(1), r: 3.3,
                fill: '#111', stroke: '#fff', 'stroke-width': 1.1, opacity: 0.85,
                style: 'cursor:pointer;',
            });
            dot.addEventListener('mousemove', (e) => showTooltip(e, pointTooltipHtml(pt)));
            dot.addEventListener('mouseleave', hideTooltip);
            svg.appendChild(dot);
        }

        // GP optimum star
        if (data.best_params) {
            const bx = padL + mapAxis(data.best_params[specX.name], specX) * plotW;
            const by = padT + (1 - mapAxis(data.best_params[specY.name], specY)) * plotH;
            const star = svgEl('text', {
                x: bx.toFixed(1), y: (by + 5).toFixed(1),
                'text-anchor': 'middle', 'font-size': 15,
                fill: '#ff4d4f', stroke: '#fff', 'stroke-width': 0.5,
                style: 'cursor:pointer;',
            }, '★');
            star.addEventListener('mousemove', (e) => showTooltip(
                e,
                `<div><strong>GP Optimum</strong>: ${fmtElo(data.best_elo)} ± ${(1.96 * data.best_elo_std).toFixed(1)} Elo</div>` +
                `<div>${specX.name} = ${data.best_params[specX.name]}</div>` +
                `<div>${specY.name} = ${data.best_params[specY.name]}</div>`
            ));
            star.addEventListener('mouseleave', hideTooltip);
            svg.appendChild(star);
        }

        // Axis labels & ticks
        if (showXAxis) {
            svg.appendChild(svgEl('text', {
                x: padL, y: padT + plotH + 12, fill: '#9aa3b2', 'font-size': 9,
            }, fmtNum(specX.min_value)));
            svg.appendChild(svgEl('text', {
                x: padL + plotW, y: padT + plotH + 12, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 9,
            }, fmtNum(specX.max_value)));
            svg.appendChild(svgEl('text', {
                x: padL + plotW / 2, y: cellH - 4, 'text-anchor': 'middle', fill: '#dbdee1', 'font-size': 10,
            }, specX.name));
        }
        if (showYAxis) {
            svg.appendChild(svgEl('text', {
                x: padL - 4, y: padT + 9, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 9,
            }, fmtNum(specY.max_value)));
            svg.appendChild(svgEl('text', {
                x: padL - 4, y: padT + plotH, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 9,
            }, fmtNum(specY.min_value)));
            svg.appendChild(svgEl('text', {
                x: 11, y: padT + plotH / 2, 'text-anchor': 'middle', fill: '#dbdee1', 'font-size': 10,
                transform: `rotate(-90 11 ${padT + plotH / 2})`,
            }, specY.name));
        }

        wrap.appendChild(svg);
        return wrap;
    }

    // ------------------------------------------------------------------
    // 1D Slice SVG (used both on matrix diagonal and in 1D Slices tab)
    // ------------------------------------------------------------------
    function render1DSliceSVG(slice, data, width, height, compact) {
        const padL = compact ? 36 : 48;
        const padR = compact ? 10 : 16;
        const padT = compact ? 18 : 26;
        const padB = compact ? 26 : 36;
        const plotW = width - padL - padR;
        const plotH = height - padT - padB;

        const svg = svgEl('svg', { viewBox: `0 0 ${width} ${height}`, class: 'bayes-svg' });

        // Title
        svg.appendChild(svgEl('text', {
            x: padL + plotW / 2, y: compact ? 13 : 16,
            'text-anchor': 'middle', fill: '#dbdee1', 'font-size': compact ? 10.5 : 12, 'font-weight': 600,
        }, slice.name + (slice.prior === 'log-uniform' ? ' (log)' : '')));

        const means = slice.mean || [];
        const stds = slice.std || [];
        if (!means.length) return svg;

        let yMin = Infinity, yMax = -Infinity;
        for (let i = 0; i < means.length; i++) {
            yMin = Math.min(yMin, means[i] - 1.96 * stds[i]);
            yMax = Math.max(yMax, means[i] + 1.96 * stds[i]);
        }
        if (!compact) {
            for (const pt of (data.points || [])) {
                yMin = Math.min(yMin, pt.elo);
                yMax = Math.max(yMax, pt.elo);
            }
        }
        const yPad = Math.max(3, (yMax - yMin) * 0.12);
        yMin -= yPad;
        yMax += yPad;

        const toY = (v) => padT + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

        // Zero-Elo reference line
        if (yMin < 0 && yMax > 0) {
            const y0 = toY(0);
            svg.appendChild(svgEl('line', {
                x1: padL, y1: y0, x2: padL + plotW, y2: y0,
                stroke: 'rgba(255,255,255,0.2)', 'stroke-dasharray': '4,4',
            }));
        }

        // Frame & Y ticks
        svg.appendChild(svgEl('rect', {
            x: padL, y: padT, width: plotW, height: plotH,
            fill: 'rgba(0,0,0,0.16)', stroke: 'rgba(255,255,255,0.16)',
        }));
        for (const frac of [0, 0.5, 1]) {
            const val = yMin + frac * (yMax - yMin);
            const y = toY(val);
            svg.appendChild(svgEl('text', {
                x: padL - 5, y: y + 3, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 9.5,
            }, fmtElo(val)));
        }

        if (slice.type === 'categorical') {
            const cats = slice.categories || [];
            const step = plotW / Math.max(1, cats.length);
            cats.forEach((cat, i) => {
                const cx = padL + (i + 0.5) * step;
                const yHi = toY(means[i] + 1.96 * stds[i]);
                const yLo = toY(means[i] - 1.96 * stds[i]);
                const yM = toY(means[i]);
                const isBest = String(slice.best_val) === String(cat);
                svg.appendChild(svgEl('line', {
                    x1: cx, y1: yHi, x2: cx, y2: yLo,
                    stroke: isBest ? '#ff6b6b' : '#4da3ff', 'stroke-width': 2.2,
                }));
                const dot = svgEl('circle', {
                    cx, cy: yM, r: isBest ? 5 : 4,
                    fill: isBest ? '#ff6b6b' : '#4da3ff', stroke: '#fff', 'stroke-width': 1,
                    style: 'cursor:pointer;',
                });
                dot.addEventListener('mousemove', (e) => showTooltip(
                    e, `<strong>${slice.name} = ${cat}</strong><br>GP Elo: ${fmtElo(means[i])} ± ${(1.96 * stds[i]).toFixed(1)}`
                ));
                dot.addEventListener('mouseleave', hideTooltip);
                svg.appendChild(dot);
                svg.appendChild(svgEl('text', {
                    x: cx, y: padT + plotH + 14, 'text-anchor': 'middle', fill: '#dbdee1', 'font-size': 9.5,
                }, cat));
            });
            return svg;
        }

        // Numeric 1D slice
        const xs = slice.x;
        const spec = { min: slice.min, max: slice.max, prior: slice.prior };
        const toX = (v) => padL + mapAxis(v, spec) * plotW;

        // 95% CI polygon
        const upper95 = xs.map((x, i) => `${toX(x).toFixed(1)},${toY(means[i] + 1.96 * stds[i]).toFixed(1)}`);
        const lower95 = xs.map((x, i) => `${toX(x).toFixed(1)},${toY(means[i] - 1.96 * stds[i]).toFixed(1)}`).reverse();
        svg.appendChild(svgEl('polygon', {
            points: upper95.concat(lower95).join(' '),
            fill: 'rgba(77, 163, 255, 0.16)',
        }));

        // 1-sigma band
        const upper1 = xs.map((x, i) => `${toX(x).toFixed(1)},${toY(means[i] + stds[i]).toFixed(1)}`);
        const lower1 = xs.map((x, i) => `${toX(x).toFixed(1)},${toY(means[i] - stds[i]).toFixed(1)}`).reverse();
        svg.appendChild(svgEl('polygon', {
            points: upper1.concat(lower1).join(' '),
            fill: 'rgba(77, 163, 255, 0.28)',
        }));

        // Mean curve
        const linePts = xs.map((x, i) => `${toX(x).toFixed(1)},${toY(means[i]).toFixed(1)}`).join(' ');
        svg.appendChild(svgEl('polyline', {
            points: linePts, fill: 'none', stroke: '#4da3ff', 'stroke-width': 2,
        }));

        // Optimum vertical line
        if (slice.best_val !== undefined) {
            const bx = toX(slice.best_val);
            svg.appendChild(svgEl('line', {
                x1: bx, y1: padT, x2: bx, y2: padT + plotH,
                stroke: '#ff6b6b', 'stroke-width': 1.5, 'stroke-dasharray': '4,3',
            }));
        }

        // Scatter evaluated points (non-compact view; skip out-of-bounds historical points)
        if (!compact) {
            for (const pt of (data.points || [])) {
                const u = mapAxis(pt.params[slice.name], spec);
                if (u < 0 || u > 1) continue;
                const cx = padL + u * plotW;
                const cy = toY(pt.elo);
                const dot = svgEl('circle', {
                    cx: cx.toFixed(1), cy: cy.toFixed(1), r: 3.5,
                    fill: '#f5c542', stroke: '#111', 'stroke-width': 0.9, opacity: 0.85,
                    style: 'cursor:pointer;',
                });
                dot.addEventListener('mousemove', (e) => showTooltip(e, pointTooltipHtml(pt)));
                dot.addEventListener('mouseleave', hideTooltip);
                svg.appendChild(dot);
            }
        }

        // X ticks
        svg.appendChild(svgEl('text', {
            x: padL, y: padT + plotH + 14, fill: '#9aa3b2', 'font-size': 9.5,
        }, fmtNum(slice.min)));
        svg.appendChild(svgEl('text', {
            x: padL + plotW, y: padT + plotH + 14, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 9.5,
        }, fmtNum(slice.max)));

        return svg;
    }

    // ------------------------------------------------------------------
    // Corner Matrix (kiudee 2D + 1D layout)
    // ------------------------------------------------------------------
    function renderMatrix(data) {
        const wrap = document.getElementById('bayes-matrix-wrap');
        if (!wrap) return;
        wrap.innerHTML = '';

        const topIdx = data.top_2d_indices || [];
        if (topIdx.length === 0) {
            wrap.innerHTML = '<div class="bayes-empty">No numeric parameters for 2D matrix (see 1D Parameter Slices tab).</div>';
            return;
        }
        if (topIdx.length === 1) {
            const slice = (data.slices_1d || []).find((s) => s.param_index === topIdx[0]);
            if (slice) wrap.appendChild(render1DSliceSVG(slice, data, 640, 280, false));
            return;
        }

        // Shared color scale across all 2D panels
        let zMin = Infinity, zMax = -Infinity;
        for (const g of (data.grids_2d || [])) {
            zMin = Math.min(zMin, g.z_min);
            zMax = Math.max(zMax, g.z_max);
        }
        data._zMin = zMin;
        data._zMax = zMax;

        const gridMap = {};
        for (const g of (data.grids_2d || [])) {
            gridMap[`${g.x_index},${g.y_index}`] = g;
        }
        const sliceMap = {};
        for (const s of (data.slices_1d || [])) {
            sliceMap[s.param_index] = s;
        }

        const n = topIdx.length;
        const cellSize = n <= 3 ? 220 : (n <= 4 ? 190 : 160);
        const gridEl = document.createElement('div');
        gridEl.className = 'bayes-matrix-grid';
        gridEl.style.gridTemplateColumns = `repeat(${n}, ${cellSize}px)`;

        for (let r = 0; r < n; r++) {
            for (let c = 0; c < n; c++) {
                if (c > r) {
                    const empty = document.createElement('div');
                    empty.className = 'bayes-cell bayes-cell-empty';
                    empty.style.width = cellSize + 'px';
                    empty.style.height = cellSize + 'px';
                    gridEl.appendChild(empty);
                } else if (c === r) {
                    const cell = document.createElement('div');
                    cell.className = 'bayes-cell';
                    cell.style.width = cellSize + 'px';
                    cell.style.height = cellSize + 'px';
                    const sl = sliceMap[topIdx[r]];
                    if (sl) cell.appendChild(render1DSliceSVG(sl, data, cellSize, cellSize, true));
                    gridEl.appendChild(cell);
                } else {
                    const g = gridMap[`${topIdx[c]},${topIdx[r]}`];
                    if (g) {
                        gridEl.appendChild(
                            render2DHeatmapCell(g, data, cellSize, cellSize, r === n - 1, c === 0)
                        );
                    }
                }
            }
        }
        wrap.appendChild(gridEl);

        // Viridis Colorbar Legend
        if (isFinite(zMin) && isFinite(zMax)) {
            const cbWrap = document.createElement('div');
            cbWrap.className = 'bayes-colorbar';
            const topLbl = document.createElement('div');
            topLbl.textContent = fmtElo(zMax) + ' Elo';
            const cb = document.createElement('canvas');
            cb.width = 18;
            cb.height = Math.min(360, n * cellSize - 40);
            const cctx = cb.getContext('2d');
            for (let y = 0; y < cb.height; y++) {
                const [r, g, b] = viridisRGB(1 - y / Math.max(1, cb.height - 1));
                cctx.fillStyle = `rgb(${r},${g},${b})`;
                cctx.fillRect(0, y, cb.width, 1);
            }
            cb.style.border = '1px solid var(--color3)';
            const botLbl = document.createElement('div');
            botLbl.textContent = fmtElo(zMin) + ' Elo';
            cbWrap.appendChild(topLbl);
            cbWrap.appendChild(cb);
            cbWrap.appendChild(botLbl);
            wrap.appendChild(cbWrap);
        }

        // Populate custom pair picker when >2 numeric params
        const numParams = (data.params || []).filter((p) => p.param_type !== 'categorical');
        const picker = document.getElementById('bayes-pair-picker');
        if (picker && numParams.length > 2) {
            picker.style.display = 'flex';
            const selX = document.getElementById('bayes-pair-x');
            const selY = document.getElementById('bayes-pair-y');
            if (selX && selY && selX.options.length === 0) {
                numParams.forEach((p) => {
                    selX.add(new Option(p.name, p.index));
                    selY.add(new Option(p.name, p.index));
                });
                if (selY.options.length > 1) selY.selectedIndex = 1;
            }
        }
    }

    // ------------------------------------------------------------------
    // 1D Slices Tab
    // ------------------------------------------------------------------
    function renderSlicesTab(data) {
        const container = document.getElementById('bayes-slices-grid');
        if (!container) return;
        container.innerHTML = '';
        for (const slice of (data.slices_1d || [])) {
            const card = document.createElement('div');
            card.className = 'bayes-slice-card';
            card.appendChild(render1DSliceSVG(slice, data, 380, 230, false));
            container.appendChild(card);
        }
    }

    // ------------------------------------------------------------------
    // Convergence Tab
    // ------------------------------------------------------------------
    function renderConvergenceTab(data) {
        const wrap = document.getElementById('bayes-convergence-wrap');
        if (!wrap) return;
        wrap.innerHTML = '';

        const conv = data.convergence || [];
        if (!conv.length) {
            wrap.innerHTML = '<div class="bayes-empty">No completed evaluations yet.</div>';
            return;
        }

        const W = 820, H = 290;
        const padL = 54, padR = 20, padT = 22, padB = 38;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        let yMin = Infinity, yMax = -Infinity;
        for (const c of conv) {
            yMin = Math.min(yMin, c.elo - c.ci95);
            yMax = Math.max(yMax, c.elo + c.ci95);
            if (c.gp_best_elo !== undefined) {
                yMin = Math.min(yMin, c.gp_best_elo - (c.gp_best_ci95 || 0));
                yMax = Math.max(yMax, c.gp_best_elo + (c.gp_best_ci95 || 0));
            }
        }
        const yPad = Math.max(5, (yMax - yMin) * 0.1);
        yMin -= yPad;
        yMax += yPad;

        const maxIter = Math.max(2, conv[conv.length - 1].iter);
        const toX = (it) => padL + ((it - 1) / Math.max(1, maxIter - 1)) * plotW;
        const toY = (v) => padT + (1 - (v - yMin) / Math.max(yMax - yMin, 1e-6)) * plotH;

        const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, class: 'bayes-svg' });
        svg.appendChild(svgEl('rect', {
            x: padL, y: padT, width: plotW, height: plotH,
            fill: 'rgba(0,0,0,0.16)', stroke: 'rgba(255,255,255,0.16)',
        }));

        if (yMin < 0 && yMax > 0) {
            svg.appendChild(svgEl('line', {
                x1: padL, y1: toY(0), x2: padL + plotW, y2: toY(0),
                stroke: 'rgba(255,255,255,0.2)', 'stroke-dasharray': '4,4',
            }));
        }

        // Y ticks
        for (let k = 0; k <= 4; k++) {
            const val = yMin + (k / 4) * (yMax - yMin);
            const y = toY(val);
            svg.appendChild(svgEl('text', {
                x: padL - 6, y: y + 3, 'text-anchor': 'end', fill: '#9aa3b2', 'font-size': 10,
            }, fmtElo(val)));
        }

        // GP best 95% CI band + curve
        if (conv[0].gp_best_elo !== undefined) {
            const up = conv.map((c) => `${toX(c.iter).toFixed(1)},${toY(c.gp_best_elo + (c.gp_best_ci95 || 0)).toFixed(1)}`);
            const lo = conv.map((c) => `${toX(c.iter).toFixed(1)},${toY(c.gp_best_elo - (c.gp_best_ci95 || 0)).toFixed(1)}`).reverse();
            svg.appendChild(svgEl('polygon', {
                points: up.concat(lo).join(' '), fill: 'rgba(77, 163, 255, 0.2)',
            }));
            svg.appendChild(svgEl('polyline', {
                points: conv.map((c) => `${toX(c.iter).toFixed(1)},${toY(c.gp_best_elo).toFixed(1)}`).join(' '),
                fill: 'none', stroke: '#4da3ff', 'stroke-width': 2.2,
            }));
        }

        // Individual evaluations with error bars
        conv.forEach((c, idx) => {
            const cx = toX(c.iter);
            svg.appendChild(svgEl('line', {
                x1: cx, y1: toY(c.elo - c.ci95), x2: cx, y2: toY(c.elo + c.ci95),
                stroke: 'rgba(245, 197, 66, 0.45)', 'stroke-width': 1.2,
            }));
            const dot = svgEl('circle', {
                cx: cx.toFixed(1), cy: toY(c.elo).toFixed(1), r: 3.5,
                fill: '#f5c542', stroke: '#111', 'stroke-width': 0.9, style: 'cursor:pointer;',
            });
            const pt = (data.points || [])[idx];
            dot.addEventListener('mousemove', (e) => showTooltip(
                e, pt ? pointTooltipHtml(pt) : `Eval #${c.iter}: ${fmtElo(c.elo)} ± ${c.ci95} Elo`
            ));
            dot.addEventListener('mouseleave', hideTooltip);
            svg.appendChild(dot);
        });

        svg.appendChild(svgEl('text', {
            x: padL + plotW / 2, y: H - 8, 'text-anchor': 'middle', fill: '#dbdee1', 'font-size': 11,
        }, 'Evaluation #'));
        svg.appendChild(svgEl('text', {
            x: 14, y: padT + plotH / 2, 'text-anchor': 'middle', fill: '#dbdee1', 'font-size': 11,
            transform: `rotate(-90 14 ${padT + plotH / 2})`,
        }, 'Elo vs Base'));

        wrap.appendChild(svg);
    }

    // ------------------------------------------------------------------
    // Summary Table & Initialization
    // ------------------------------------------------------------------
    function renderSummaryTable(payload) {
        _summaryPayload = payload;
        const body = document.getElementById('bayes-params-body');
        const pill = document.getElementById('bayes-status-pill');
        if (!body) return;

        const counts = payload.counts || {};
        const summary = payload.summary || {};
        const bestGP = summary.best_gp;
        const bestObs = summary.best_observed;

        if (pill) {
            let txt = `${counts.completed || 0}/${counts.iterations || 0} completed`;
            if (counts.assigned) txt += ` · ${counts.assigned} active`;
            if (bestGP) txt += ` · GP Best: ${fmtElo(bestGP.elo)} ± ${(1.96 * bestGP.elo_std).toFixed(1)} Elo`;
            pill.textContent = txt;
        }

        const rhoPill = document.getElementById('bayes-rho-pill');
        if (rhoPill) {
            if (payload.pairing_mode === 'PAIRED_4GAME' && payload.mean_rho !== null && payload.mean_rho !== undefined) {
                const rho = Number(payload.mean_rho);
                const nPairs = payload.n_pairs_with_rho || 0;
                const factor = (1 - rho).toFixed(2);
                rhoPill.textContent = `mean ρ = ${rho.toFixed(2)}`;
                rhoPill.title = `Mean paired opening correlation across ${nPairs} completed pair${nPairs === 1 ? '' : 's'}. Contrast variance reduction factor: 1 − ρ = ${factor}x.`;
                rhoPill.style.display = '';
            } else {
                rhoPill.style.display = 'none';
            }
        }

        body.innerHTML = '';
        for (const p of (payload.params || [])) {
            const tr = document.createElement('tr');
            const bounds = p.param_type === 'categorical'
                ? (p.categories || []).join(' | ')
                : `[${p.min_value}, ${p.max_value}]` + (p.prior === 'log-uniform' ? ' (log)' : '');
            const gpVal = bestGP && bestGP.params ? bestGP.params[p.name] : '—';
            const obsVal = bestObs && bestObs.params ? bestObs.params[p.name] : '—';
            tr.innerHTML =
                `<td><strong>${p.name}</strong></td>` +
                `<td>${p.param_type}</td>` +
                `<td>${bounds}</td>` +
                `<td>${p.default_value || '—'}</td>` +
                `<td style="color:#4da3ff; font-weight:600;">${gpVal}</td>` +
                `<td>${obsVal}</td>`;
            body.appendChild(tr);
        }
    }

    window.bayes_switch_tab = function (tab) {
        _activeTab = tab;
        document.querySelectorAll('.bayes-tab').forEach((b) => {
            b.classList.toggle('active', b.dataset.tab === tab);
        });
        ['matrix', 'slices', 'convergence'].forEach((t) => {
            const el = document.getElementById('bayes-tab-' + t);
            if (el) el.style.display = t === tab ? '' : 'none';
        });
    };

    window.bayes_fetch_custom_pair = function (workloadId) {
        const ix = document.getElementById('bayes-pair-x').value;
        const iy = document.getElementById('bayes-pair-y').value;
        if (ix === iy) return;
        const cont = document.getElementById('bayes-custom-pair-container');
        cont.style.display = 'block';
        cont.innerHTML = '<div style="color:var(--color-font2); font-size:0.82rem;">Computing 2D slice...</div>';
        fetch(`/api/bayes/${workloadId}/plots/?pair=${ix},${iy}`)
            .then((r) => r.json())
            .then((res) => {
                cont.innerHTML = '';
                if (res.grid && _plotData) {
                    const copy = Object.assign({}, _plotData, { _zMin: res.grid.z_min, _zMax: res.grid.z_max });
                    cont.appendChild(render2DHeatmapCell(res.grid, copy, 320, 290, true, true));
                }
            });
    };

    window.bayes_download_png = function () {
        const panel = document.getElementById('bayes-tab-' + _activeTab);
        if (!panel) return;
        const rect = panel.getBoundingClientRect();
        const scale = 2;
        const out = document.createElement('canvas');
        out.width = Math.max(400, Math.round(rect.width * scale));
        out.height = Math.max(240, Math.round(rect.height * scale));
        const ctx = out.getContext('2d');
        ctx.scale(scale, scale);
        ctx.fillStyle = '#1e2024';
        ctx.fillRect(0, 0, rect.width, rect.height);

        const drawPromises = [];
        panel.querySelectorAll('canvas').forEach((c) => {
            const cr = c.getBoundingClientRect();
            ctx.drawImage(c, cr.left - rect.left, cr.top - rect.top, cr.width, cr.height);
        });
        panel.querySelectorAll('svg').forEach((s) => {
            const sr = s.getBoundingClientRect();
            const xml = new XMLSerializer().serializeToString(s);
            const blob = new Blob([xml], { type: 'image/svg+xml;charset=utf-8' });
            const url = URL.createObjectURL(blob);
            drawPromises.push(new Promise((resolve) => {
                const img = new Image();
                img.onload = () => {
                    ctx.drawImage(img, sr.left - rect.left, sr.top - rect.top, sr.width, sr.height);
                    URL.revokeObjectURL(url);
                    resolve();
                };
                img.onerror = () => { URL.revokeObjectURL(url); resolve(); };
                img.src = url;
            }));
        });
        Promise.all(drawPromises).then(() => {
            const a = document.createElement('a');
            a.download = `bayes_${_activeTab}.png`;
            a.href = out.toDataURL('image/png');
            a.click();
        });
    };

    window.copy_bayes_inputs = function (workloadId) {
        fetch(`/api/bayes/${workloadId}/inputs/`)
            .then((r) => r.text())
            .then((txt) => navigator.clipboard.writeText(txt));
    };

    window.copy_bayes_outputs = function (workloadId) {
        fetch(`/api/bayes/${workloadId}/outputs/`)
            .then((r) => r.text())
            .then((txt) => navigator.clipboard.writeText(txt));
    };

    const PENTA_LABELS = ['LL', 'LD', 'M', 'DW', 'WW'];

    function buildJointMatrixDetailRow(ev0, ev1, colSpan) {
        const detailTr = document.createElement('tr');
        detailTr.className = 'bayes-jm-detail-row';
        detailTr.style.display = 'none';

        const td = document.createElement('td');
        td.colSpan = colSpan;
        td.className = 'bayes-jm-detail-cell';

        const m = ev0.joint_counts;
        const rowTotals = m.map((row) => row.reduce((a, b) => a + b, 0));
        const colTotals = [0, 1, 2, 3, 4].map((c) => m.reduce((a, row) => a + (row[c] || 0), 0));
        const grandTotal = rowTotals.reduce((a, b) => a + b, 0);
        let maxCount = 0;
        for (let r = 0; r < 5; r++) {
            for (let c = 0; c < 5; c++) {
                if (m[r][c] > maxCount) maxCount = m[r][c];
            }
        }

        const sibId = ev1 ? `#${ev1.id}` : '—';
        const rhoStr = ev0.elo_rho !== null && ev0.elo_rho !== undefined ? Number(ev0.elo_rho).toFixed(3) : '—';
        const covStr = ev0.elo_cov !== null && ev0.elo_cov !== undefined ? Number(ev0.elo_cov).toFixed(2) : '—';

        const wrap = document.createElement('div');
        wrap.className = 'bayes-jm-wrap';

        const caption = document.createElement('div');
        caption.className = 'bayes-jm-caption';
        caption.textContent = `Pair #${ev0.pair_group} · Cand A (#${ev0.id}) vs Cand B (${sibId}) · ρ = ${rhoStr} · Cov = ${covStr} Elo²`;
        wrap.appendChild(caption);

        const table = document.createElement('table');
        table.className = 'bayes-jm-table';

        let html = '<thead><tr><th class="bayes-jm-corner">A \\ B</th>';
        for (const lbl of PENTA_LABELS) html += `<th>${lbl}</th>`;
        html += '<th class="bayes-jm-total-hdr">Total</th></tr></thead><tbody>';

        for (let r = 0; r < 5; r++) {
            html += `<tr><th class="bayes-jm-row-hdr">${PENTA_LABELS[r]}</th>`;
            for (let c = 0; c < 5; c++) {
                const val = m[r][c] || 0;
                const isDiag = r === c;
                const classes = ['bayes-jm-cell'];
                if (isDiag) classes.push('bayes-jm-diag');
                if (val === 0) classes.push('bayes-jm-zero');
                let style = '';
                if (val > 0 && maxCount > 0) {
                    const ratio = val / maxCount;
                    style = isDiag
                        ? `background: rgba(77, 163, 255, ${(0.12 + 0.36 * ratio).toFixed(3)});`
                        : `background: rgba(255, 255, 255, ${(0.04 + 0.16 * ratio).toFixed(3)});`;
                }
                html += `<td class="${classes.join(' ')}" style="${style}">${val}</td>`;
            }
            html += `<td class="bayes-jm-total">${rowTotals[r]}</td></tr>`;
        }

        html += '<tr class="bayes-jm-footer"><th class="bayes-jm-total-hdr">Total</th>';
        for (let c = 0; c < 5; c++) {
            html += `<td class="bayes-jm-total">${colTotals[c]}</td>`;
        }
        html += `<td class="bayes-jm-grand">${grandTotal}</td></tr></tbody>`;
        table.innerHTML = html;

        wrap.appendChild(table);
        td.appendChild(wrap);
        detailTr.appendChild(td);
        return detailTr;
    }

    window.fetch_bayes_evaluations = function (workloadId) {
        const wrap = document.getElementById('bayes-evals-wrap');
        const head = document.getElementById('bayes-evals-head');
        const body = document.getElementById('bayes-evals-body');
        if (!wrap || !head || !body) return;
        wrap.style.display = 'block';
        body.innerHTML = '<tr><td colspan="7" style="text-align:center;">Loading...</td></tr>';
        fetch(`/api/bayes/${workloadId}/evaluations/`)
            .then((r) => r.json())
            .then((res) => {
                const pNames = res.params || [];
                const isPaired = res.pairing_mode === 'PAIRED_4GAME';
                const evals = res.evaluations || [];

                if (isPaired) {
                    head.innerHTML = '<tr class="table-header"><th>#</th><th>Pair / ρ</th><th>Status</th><th>Games</th><th>Hexa (LL,LD,DD,WL,DW,WW)</th><th>Elo ± 95%</th>' +
                        pNames.map((n) => `<th>${n}</th>`).join('') + '</tr>';
                } else {
                    head.innerHTML = '<tr class="table-header"><th>#</th><th>Status</th><th>Games</th><th>Hexa (LL,LD,DD,WL,DW,WW)</th><th>Elo ± 95%</th>' +
                        pNames.map((n) => `<th>${n}</th>`).join('') + '</tr>';
                }

                // Map pair_group -> {0: ev0, 1: ev1} for paired captions
                const pairSiblings = {};
                if (isPaired) {
                    for (const ev of evals) {
                        if (ev.pair_group !== null && ev.pair_group !== undefined && (ev.pair_slot === 0 || ev.pair_slot === 1)) {
                            if (!pairSiblings[ev.pair_group]) pairSiblings[ev.pair_group] = {};
                            pairSiblings[ev.pair_group][ev.pair_slot] = ev;
                        }
                    }
                }

                body.innerHTML = '';
                const totalCols = (isPaired ? 6 : 5) + pNames.length;
                for (const ev of evals) {
                    const tr = document.createElement('tr');
                    const eloStr = ev.elo !== null ? `${fmtElo(ev.elo)} ± ${ev.ci95}` : '—';
                    let pairCellHtml = '';
                    let hasMatrix = false;
                    if (isPaired) {
                        const slotLbl = ev.pair_slot === 0 ? 'A' : (ev.pair_slot === 1 ? 'B' : '?');
                        const pairTag = ev.pair_group !== null && ev.pair_group !== undefined
                            ? `<span class="bayes-pair-tag">P${ev.pair_group}·${slotLbl}</span>`
                            : '—';
                        const rhoTag = ev.elo_rho !== null && ev.elo_rho !== undefined
                            ? ` <span class="bayes-rho-tag">ρ = ${Number(ev.elo_rho).toFixed(2)}</span>`
                            : '';
                        hasMatrix = ev.pair_slot === 0 && Array.isArray(ev.joint_counts) && ev.joint_counts.length === 5;
                        const btnHtml = hasMatrix
                            ? ' <button type="button" class="bayes-matrix-toggle">5×5</button>'
                            : '';
                        pairCellHtml = `<td class="bayes-pair-cell">${pairTag}${rhoTag}${btnHtml}</td>`;
                    }

                    tr.innerHTML =
                        `<td>${ev.id}</td>` +
                        pairCellHtml +
                        `<td>${ev.status}</td>` +
                        `<td>${ev.games}</td>` +
                        `<td>(${ev.hexa.join(', ')})</td>` +
                        `<td>${eloStr}</td>` +
                        pNames.map((n) => `<td>${ev.params[n] !== undefined ? ev.params[n] : ''}</td>`).join('');
                    body.appendChild(tr);

                    if (hasMatrix) {
                        const sib = (pairSiblings[ev.pair_group] || {})[1] || null;
                        const detailTr = buildJointMatrixDetailRow(ev, sib, totalCols);
                        body.appendChild(detailTr);
                        const btn = tr.querySelector('.bayes-matrix-toggle');
                        if (btn) {
                            btn.addEventListener('click', () => {
                                const open = detailTr.style.display === 'none';
                                detailTr.style.display = open ? '' : 'none';
                                btn.classList.toggle('active', open);
                            });
                        }
                    }
                }
            });
    };

    window.bayes_toggle_edit_panel = function () {
        const panel = document.getElementById('bayes-edit-panel');
        if (!panel) return;
        const opening = panel.style.display === 'none';
        panel.style.display = opening ? 'block' : 'none';
        if (!opening || !_summaryPayload) return;

        const iterInput = document.getElementById('bayes-edit-iterations');
        if (iterInput && _summaryPayload.counts) {
            iterInput.value = _summaryPayload.counts.iterations;
        }
        const container = document.getElementById('bayes-edit-params');
        if (!container) return;
        container.innerHTML = '';
        for (const p of (_summaryPayload.params || [])) {
            const row = document.createElement('div');
            row.className = 'bayes-edit-row';
            row.dataset.paramName = p.name;
            row.dataset.paramType = p.param_type;
            if (p.param_type === 'categorical') {
                row.innerHTML =
                    `<label>${p.name} (categorical):</label>` +
                    `<input type="text" class="bayes-edit-cats" value="${(p.categories || []).join(' | ')}">`;
            } else {
                const step = p.param_type === 'int' ? '1' : 'any';
                row.innerHTML =
                    `<label>${p.name} (${p.param_type}${p.prior === 'log-uniform' ? ', log' : ''}):</label>` +
                    `<span>min</span><input type="number" step="${step}" class="bayes-edit-min" value="${p.min_value}">` +
                    `<span>max</span><input type="number" step="${step}" class="bayes-edit-max" value="${p.max_value}">`;
            }
            container.appendChild(row);
        }
        const msg = document.getElementById('bayes-edit-msg');
        if (msg) msg.textContent = '';
    };

    window.bayes_save_edits = function (workloadId) {
        const panel = document.getElementById('bayes-edit-panel');
        const msg = document.getElementById('bayes-edit-msg');
        if (!panel) return;

        const csrfEl = panel.querySelector('input[name="csrfmiddlewaretoken"]');
        const csrf = csrfEl ? csrfEl.value : '';
        const iterInput = document.getElementById('bayes-edit-iterations');
        const params = {};
        panel.querySelectorAll('#bayes-edit-params .bayes-edit-row').forEach((row) => {
            const name = row.dataset.paramName;
            const ptype = row.dataset.paramType;
            if (ptype === 'categorical') {
                params[name] = { categories: row.querySelector('.bayes-edit-cats').value };
            } else {
                params[name] = {
                    min_value: row.querySelector('.bayes-edit-min').value,
                    max_value: row.querySelector('.bayes-edit-max').value,
                };
            }
        });

        if (msg) {
            msg.style.color = 'var(--color-font2)';
            msg.textContent = 'Saving...';
        }
        fetch(`/api/bayes/${workloadId}/edit/`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-CSRFToken': csrf,
            },
            body: JSON.stringify({
                iterations: iterInput ? iterInput.value : null,
                params: params,
            }),
        })
            .then((r) => r.json().then((body) => ({ ok: r.ok, body })))
            .then(({ ok, body }) => {
                if (!ok) {
                    if (msg) {
                        msg.style.color = '#e06c75';
                        msg.textContent = body.error || 'Failed to save changes';
                    }
                    return;
                }
                if (msg) {
                    msg.style.color = '#98c379';
                    msg.textContent = 'Saved! Refitting GP & refreshing...';
                }
                setTimeout(() => window.location.reload(), 600);
            });
    };

    window.init_bayes_dashboard = function (workloadId) {
        fetch(`/api/bayes/${workloadId}/summary/`)
            .then((r) => r.json())
            .then(renderSummaryTable);

        fetch(`/api/bayes/${workloadId}/plots/`)
            .then((r) => r.json())
            .then((data) => {
                _plotData = data;
                const empty = document.getElementById('bayes-empty-msg');
                if (!data.gp_ready) {
                    if (empty) {
                        empty.style.display = 'block';
                        empty.textContent = `Waiting for at least 3 completed evaluations to fit the Gaussian Process (${(data.points || []).length} completed so far).`;
                    }
                    renderConvergenceTab(data);
                    return;
                }
                if (empty) empty.style.display = 'none';
                renderMatrix(data);
                renderSlicesTab(data);
                renderConvergenceTab(data);
            });
    };
})();
