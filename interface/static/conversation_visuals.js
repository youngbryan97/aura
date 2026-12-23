/* Native views of reply data. The source stays available beside each view. */
(() => {
    'use strict';
    const svgNS = 'http://www.w3.org/2000/svg';
    let sequence = 0;
    const element = (tag, className, text) => {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined) node.textContent = text;
        return node;
    };
    const svg = (tag, attributes, text) => {
        const node = document.createElementNS(svgNS, tag);
        for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
        if (text !== undefined) node.textContent = text;
        return node;
    };

    function numberOf(text) {
        // Missing, approximate, ranged, and ratio values keep their table.
        const match = String(text).trim().match(/^([−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(%|ms|s|px|GB|MB|KB|tok\/s)?$/);
        if (!match) return null;
        const value = Number(match[1].replaceAll(',', '').replace('−', '-'));
        return Number.isFinite(value) && Math.abs(value) <= Number.MAX_SAFE_INTEGER
            ? { value, unit: match[2] || '', label: text } : null;
    }

    function sourceView(source, label) {
        const details = element('details', 'conversation-visual-source');
        details.append(element('summary', '', label));
        source.replaceWith(details);
        details.append(source);
        return details;
    }

    function chartTable(table) {
        if (table.closest('.conversation-visual-source')) return;
        const rows = [...table.rows].map(row => [...row.cells].map(cell => cell.textContent.trim()));
        const headers = rows.shift();
        if (!headers || headers.length < 2 || headers.length > 4 || !rows.length || rows.length > 12) return;
        if (rows.some(row => row.length !== headers.length || !row[0] || row[0].length > 100)) return;
        // Identifiers such as years and account numbers are not measurements.
        if (rows.every(row => numberOf(row[0]))) return;
        const columns = headers.slice(1).map((title, index) => ({
            title, values: rows.map(row => numberOf(row[index + 1])),
        }));
        if (columns.some(col => !col.title || col.values.some(value => value === null)
            || new Set(col.values.map(value => value.unit)).size !== 1)) return;

        const figure = element('figure', 'conversation-visual');
        figure.append(element('figcaption', '', rows.length === 1 ? 'At a glance' : 'By the numbers'));
        const metrics = element('div', 'conversation-metrics');
        for (const col of columns) {
            if (rows.length === 1) {
                const metric = element('div', 'conversation-metric');
                metric.append(element('strong', '', col.values[0].label), element('span', '', col.title));
                metrics.append(metric);
                continue;
            }
            const group = element('div', 'conversation-chart');
            group.append(element('h4', '', col.title));
            const low = Math.min(0, ...col.values.map(value => value.value));
            const high = Math.max(0, ...col.values.map(value => value.value));
            const span = high - low || 1;
            const origin = -low / span * 100;
            for (let i = 0; i < rows.length; i++) {
                const value = col.values[i];
                const row = element('div', 'conversation-chart-row');
                row.append(element('span', 'conversation-chart-label', rows[i][0]));
                const track = element('div', 'conversation-chart-track');
                track.setAttribute('aria-hidden', 'true');
                const bar = element('span', 'conversation-chart-bar');
                bar.style.left = `${Math.min(origin, (value.value - low) / span * 100)}%`;
                bar.style.width = `${Math.abs(value.value) / span * 100}%`;
                bar.dataset.negative = String(value.value < 0);
                const baseline = element('span', 'conversation-chart-zero');
                baseline.style.left = `${origin}%`;
                track.append(bar, baseline);
                row.append(track, element('strong', 'conversation-chart-value', value.label));
                group.append(row);
            }
            figure.append(group);
        }
        if (rows.length === 1) {
            figure.append(element('p', 'conversation-metric-label', rows[0][0]), metrics);
        }
        const details = sourceView(table.closest('.msg-table-scroll') || table, 'View data table');
        details.before(figure);
        figure.append(details);
    }

    function flowOf(text) {
        const lines = text.trim().split(/\n|;\s*(?=[A-Za-z])/).map(line => line.trim()).filter(line => line && !line.startsWith('%%'));
        const header = lines.shift()?.match(/^(?:flowchart|graph)\s+(LR|TD|TB)$/);
        if (!header || !lines.length || lines.length > 40) return null;
        const nodes = new Map();
        const edges = [];
        const nodeOf = text => {
            const match = text.trim().match(/^([A-Za-z][\w-]*)(?:\[([^\]\n]+)\]|\{([^}\n]+)\}|\(([^)\n]+)\))?$/);
            if (!match) return null;
            const id = match[1];
            const label = (match[2] || match[3] || match[4] || '').replace(/^"(.*)"$/, '$1');
            if (label.length > 60) return null;
            if (!nodes.has(id)) nodes.set(id, { id, label: label || id });
            else if (label) nodes.get(id).label = label;
            return id;
        };
        for (const line of lines) {
            const parts = line.split(/\s*(-->(?:\|[^|\n]+\|)?)\s*/);
            let from = nodeOf(parts[0]);
            if (!from) return null;
            for (let i = 1; i < parts.length; i += 2) {
                const to = nodeOf(parts[i + 1] || '');
                if (!to) return null;
                edges.push({ from, to, label: parts[i].match(/\|([^|]+)\|/)?.[1] || '' });
                from = to;
            }
        }
        if (nodes.size < 2 || nodes.size > 12 || !edges.length || edges.length > 24) return null;
        const levels = new Map();
        let pending = [...nodes.keys()];
        for (let pass = 0; pending.length && pass < nodes.size; pass++) {
            const ready = pending.filter(id => edges.filter(edge => edge.to === id).every(edge => levels.has(edge.from)));
            if (!ready.length) return null; // Cycles retain their source.
            for (const id of ready) {
                levels.set(id, Math.max(0, ...edges.filter(edge => edge.to === id).map(edge => levels.get(edge.from) + 1)));
            }
            pending = pending.filter(id => !levels.has(id));
        }
        return { nodes, edges, levels, horizontal: header[1] === 'LR' };
    }

    const messagePane = node => node.closest('.msg-content, .message-reading');
    const paneWidth = node => messagePane(node)?.clientWidth ?? window.innerWidth;

    function diagram(code, expanded = false) {
        const source = code.closest('.code-block-wrap');
        const language = source?.querySelector('.code-lang-label')?.textContent;
        if (!source || source.closest('.conversation-visual-source') || !['mermaid', 'aura-policy'].includes(language)) return;
        const flow = flowOf(code.textContent);
        if (!flow) return;
        const { nodes, edges, levels } = flow;
        const horizontal = flow.horizontal && paneWidth(source) >= 700;
        const counts = new Map();
        const places = new Map();
        for (const node of nodes.values()) {
            const level = levels.get(node.id);
            const slot = counts.get(level) || 0;
            counts.set(level, slot + 1);
            places.set(node.id, horizontal ? [24 + level * 232, 24 + slot * 120] : [24 + slot * 244, 24 + level * 132]);
        }
        const width = Math.max(...[...places.values()].map(([x]) => x)) + 224;
        const height = Math.max(...[...places.values()].map(([, y]) => y)) + 96;
        const figure = element('figure', 'conversation-visual conversation-flow');
        figure.append(element('figcaption', '', 'How it connects'));
        const picture = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img' });
        const titleId = `conversation-flow-${++sequence}`;
        picture.setAttribute('aria-labelledby', titleId);
        picture.append(svg('title', { id: titleId }, edges.map(edge => `${nodes.get(edge.from).label} → ${nodes.get(edge.to).label}${edge.label ? ` (${edge.label})` : ''}`).join('. ')));
        const defs = svg('defs', {});
        const marker = svg('marker', { id: `${titleId}-arrow`, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
        marker.append(svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: 'currentColor' }));
        defs.append(marker);
        picture.append(defs);
        for (const edge of edges) {
            const [x, y] = places.get(edge.from);
            const [tx, ty] = places.get(edge.to);
            const start = horizontal ? [x + 200, y + 36] : [x + 100, y + 72];
            const end = horizontal ? [tx - 4, ty + 36] : [tx + 100, ty - 4];
            picture.append(svg('line', { x1: start[0], y1: start[1], x2: end[0], y2: end[1], 'marker-end': `url(#${titleId}-arrow)` }));
            if (edge.label) picture.append(svg('text', { x: (start[0] + end[0]) / 2 + 8, y: (start[1] + end[1]) / 2 - 8, class: 'flow-edge-label' }, edge.label));
        }
        for (const node of nodes.values()) {
            const [x, y] = places.get(node.id);
            picture.append(svg('rect', { x, y, width: 200, height: 72, rx: 16 }));
            const label = svg('text', { x: x + 100, y: y + 30, 'text-anchor': 'middle' });
            const words = node.label.match(/.{1,22}(?:\s|$)|.{1,22}/g) || [node.label];
            words.slice(0, 3).forEach((word, index) => label.append(svg('tspan', { x: x + 100, dy: index ? 17 : 0 }, word.trim())));
            picture.append(label);
        }
        const canvas = element('div', 'conversation-flow-canvas');
        const singleColumn = !horizontal && [...places.values()].every(([x]) => x === 24);
        picture.style.minWidth = singleColumn ? '0' : width + 'px';
        canvas.setAttribute('role', 'region');
        canvas.setAttribute('aria-label', 'Diagram');
        canvas.tabIndex = 0;
        canvas.addEventListener('keydown', event => globalThis.AuraChatReading?.scrollRegion(event));
        canvas.append(picture);
        figure.append(canvas);
        const details = sourceView(source, 'View diagram source');
        details.open = expanded;
        details.before(figure);
        figure.append(details);
        if (typeof ResizeObserver !== 'undefined' && flow.horizontal) {
            const observer = new ResizeObserver(() => {
                if (!figure.isConnected) { observer.disconnect(); return; }
                const nowHorizontal = paneWidth(figure) >= 700;
                if (nowHorizontal === horizontal) return;
                observer.disconnect();
                const open = details.open;
                figure.replaceWith(source);
                diagram(code, open);
            });
            observer.observe(messagePane(figure) || figure);
        }
    }

    function readPlot(text) {
        if (text.length > 32000) return null;
        let plot;
        try { plot = JSON.parse(text); } catch (_) { return null; }
        const hasOnly = (value, keys) => value && typeof value === 'object' && !Array.isArray(value)
            && Object.keys(value).every(key => keys.includes(key));
        const label = (value, limit = 100) => typeof value === 'string' && value.trim() && value.length <= limit;
        if (!hasOnly(plot, ['title', 'caption', 'axes', 'series', 'interactive', 'basis', 'scale'])
            || !label(plot.title) || !label(plot.caption, 400)
            || !['computed', 'observed', 'illustrative'].includes(plot.basis)
            || !Array.isArray(plot.axes) || ![2, 3].includes(plot.axes.length)
            || !plot.axes.every(axis => label(axis, 40))
            || (plot.scale !== undefined && plot.scale !== (plot.axes.length === 3 ? 'axis' : 'equal'))
            || typeof plot.interactive !== 'boolean'
            || !Array.isArray(plot.series) || !plot.series.length || plot.series.length > 6) return null;
        for (const series of plot.series) {
            if (!hasOnly(series, ['label', 'points', 'mode', 'labels', 'faces', 'radius']) || !label(series.label)
                || !['line', 'points', 'surface', 'circle'].includes(series.mode)
                || !Array.isArray(series.points) || !series.points.length || series.points.length > 128
                || series.points.some(point => !Array.isArray(point) || point.length !== plot.axes.length
                    || point.some(value => !Number.isFinite(value) || Math.abs(value) > Number.MAX_SAFE_INTEGER))
                || (series.labels !== undefined && (!Array.isArray(series.labels)
                    || series.labels.length !== series.points.length || !series.labels.every(value => label(value))))) return null;
            if (series.mode === 'circle') {
                if (plot.scale !== 'equal' || series.points.length !== 1
                    || !Number.isFinite(series.radius) || series.radius <= 0
                    || series.radius > Number.MAX_SAFE_INTEGER) return null;
            } else if (series.radius !== undefined) return null;
            if (series.mode === 'surface') {
                if (plot.axes.length !== 3 || !Array.isArray(series.faces) || !series.faces.length || series.faces.length > 192
                    || series.faces.some(face => !Array.isArray(face) || face.length !== 3 || new Set(face).size !== 3
                        || face.some(index => !Number.isInteger(index) || index < 0 || index >= series.points.length))) return null;
            } else if (series.faces !== undefined) return null;
        }
        return plot;
    }

    function plotTicks(low, high) {
        if (low === high) return [low];
        const span = high - low;
        if (Number.isInteger(low) && Number.isInteger(high) && span <= 4) {
            return Array.from({ length: span + 1 }, (_, offset) => low + offset);
        }
        return [low, low + span / 4, low + span / 2, high - span / 4, high];
    }

    // A dimensioned pair has one physical scale and no independent y
    // variable. Read the measurements in HTML so they remain legible when
    // the pane narrows. Spacing in a size-only view is purely illustrative.
    function pairedDimensions(plot) {
        if (plot.scale !== 'equal' || plot.interactive || plot.axes[0] !== plot.axes[1]
            || ![2, 3].includes(plot.series.length)) return null;
        const unit = /^Distance \(([a-zA-Zµμ]+)\)$/.exec(plot.axes[0])?.[1];
        const [left, right, gap] = plot.series;
        if (!unit || left.mode !== 'circle' || right.mode !== 'circle') return null;
        const [[a, y]] = left.points, [[b, v]] = right.points;
        if (y !== v || b <= a) return null;
        const numbers = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 12 });
        const measurement = value => numbers.format(value) + ' ' + unit;
        const sizes = [left, right].map(disc => measurement(2 * disc.radius) + ' across');
        if (gap) {
            if (gap.mode !== 'line' || gap.points.length !== 2) return null;
            const [[start, y1], [end, y2]] = gap.points;
            const tolerance = 4 * Number.EPSILON * Math.max(Math.abs(a), Math.abs(b));
            if (y1 !== y || y2 !== y || start > end
                || Math.abs(start - (a + left.radius)) > tolerance
                || Math.abs(end - (b - right.radius)) > tolerance) return null;
            sizes.push(measurement(end - start));
        }
        return sizes;
    }

    function fitPlotLabels(picture) {
        // A final tick can be much wider than half the edge padding. Use
        // rendered glyph widths, including locale-specific digit grouping.
        const bounds = picture.getBBox();
        const left = Math.min(0, bounds.x - 8), top = Math.min(0, bounds.y - 8);
        const right = Math.max(540, bounds.x + bounds.width + 8);
        const bottom = Math.max(300, bounds.y + bounds.height + 8);
        picture.setAttribute('viewBox', [left, top, right - left, bottom - top].join(' '));
    }

    function makePlot(code) {
        const source = code.closest('.code-block-wrap');
        if (!source || source.closest('.conversation-visual-source')
            || source.querySelector('.code-lang-label')?.textContent !== 'aura-plot') return;
        const plot = readPlot(code.textContent);
        if (!plot) return;
        const spatial = plot.axes.length === 3;
        const figure = element('figure', 'conversation-visual conversation-plot');
        figure.append(element('h4', 'conversation-plot-title', plot.title));
        const picture = svg('svg', { viewBox: spatial ? '0 0 440 316' : '0 0 540 300', role: 'img' });
        picture.setAttribute('aria-label', plot.title + '. ' + plot.caption);
        figure.append(picture);
        const dimensions = pairedDimensions(plot);
        if (dimensions) figure.classList.add('conversation-plot-dimensions');
        const equalScale = plot.scale === 'equal';
        const bounds = plot.axes.map((_, axis) => [
            Math.min(...plot.series.flatMap(series => series.points.map(point => point[axis] - (series.radius ?? 0)))),
            Math.max(...plot.series.flatMap(series => series.points.map(point => point[axis] + (series.radius ?? 0)))),
        ]);
        const pixels = [450, 211];
        const unitsPerPixel = equalScale ? Math.max(...bounds.map(([lo, hi], axis) => (hi - lo) / pixels[axis])) || 1 : 0;
        if (equalScale) for (const [axis, [lo, hi]] of bounds.entries()) {
            const middle = (lo + hi) / 2;
            const half = unitsPerPixel * pixels[axis] / 2;
            bounds[axis] = [middle - half, middle + half];
        }
        const halves = bounds.map(([low, high]) => (high - low) / 2);
        const radius = Math.hypot(...halves) || 1;
        const scales = plot.scale === 'axis' ? halves.map(half => (half || 1) * Math.sqrt(3)) : halves.map(() => radius);
        const xFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 6 });
        const format = value => xFormat.format(value);
        const axisTicks = bounds.map(([low, high]) => {
            const values = plotTicks(low, high);
            const labels = values.map(format);
            if (new Set(labels).size !== values.length) return values.map(value => [value, String(value)]);
            return values.map((value, index) => [value, labels[index]]);
        });
        const samples = plot.series.flatMap((series, index) => series.points.map((_, point) => [index, point]));
        let angle = Math.PI / 4;
        let elevation = 26 * Math.PI / 180;
        let sample = 0;

        function draw() {
            picture.replaceChildren();
            const c = Math.cos(angle), s = Math.sin(angle);
            const up = Math.cos(elevation), tilt = Math.sin(elevation);
            const project = point => {
                if (spatial) {
                    const [x, y, z] = point.map((value, index) =>
                        (value - bounds[index][0] - halves[index]) / scales[index]);
                    const forward = x * s + y * c;
                    return [220 + 135 * (x * c - y * s), 158 - 135 * (z * up + forward * tilt),
                        forward * up - z * tilt];
                }
                const normalized = point.map((value, axis) => {
                    const [lo, hi] = bounds[axis];
                    return lo === hi ? .5 : (value - lo) / (hi - lo);
                });
                return [71 + 450 * normalized[0], 234 - 211 * normalized[1]];
            };
            if (spatial) {
                const origin = bounds.map(pair => pair[0]);
                const [x, y] = project(origin);
                plot.axes.forEach((label, axis) => {
                    const end = [...origin];
                    end[axis] = bounds[axis][1];
                    if (end[axis] === origin[axis]) return;
                    const [tx, ty] = project(end);
                    picture.append(svg('line', { x1: x, y1: y, x2: tx, y2: ty, class: 'conversation-plot-axis' }));
                    const anchor = tx > 220 ? 'end' : 'start';
                    const labelX = tx + (anchor === 'end' ? -5 : 5);
                    picture.append(svg('text', { x: labelX, y: ty - 7, 'text-anchor': anchor }, label));
                });
            } else if (dimensions) {
                const outer = Math.max(plot.series[0].radius, plot.series[1].radius) / unitsPerPixel;
                const halfHeight = Math.max(38, outer + 10);
                picture.setAttribute('viewBox', [61, 128.5 - halfHeight, 470, 2 * halfHeight].join(' '));
            } else {
                for (const [value, label] of axisTicks[0]) {
                    const [x] = project([value, bounds[1][0]]);
                    picture.append(svg('path', { d: `M${x} 23 V234`, class: 'conversation-plot-axis' }));
                    const anchor = x > 500 ? 'end' : x < 90 ? 'start' : 'middle';
                    picture.append(svg('text', { x, y: 253, 'text-anchor': anchor }, label));
                }
                for (const [value, label] of axisTicks[1]) {
                    const [, y] = project([bounds[0][0], value]);
                    picture.append(svg('path', { d: `M71 ${y} H521`, class: 'conversation-plot-axis' }));
                    picture.append(svg('text', { x: 61, y: y + 4, 'text-anchor': 'end' }, label));
                }
                picture.append(svg('text', { x: 296, y: 284, 'text-anchor': 'middle' }, plot.axes[0]));
                const yWidth = Math.max(...axisTicks[1].map(([, label]) => label.length)) * 8;
                const axisX = Math.min(13, 50 - yWidth);
                picture.append(svg('text', { transform: `translate(${axisX} 128) rotate(-90)`, 'text-anchor': 'middle' }, plot.axes[1]));
            }
            for (const [index, series] of plot.series.entries()) {
                const group = svg('g', { class: 'conversation-plot-series', 'data-series': index });
                const projected = series.points.map(project);
                const xy = vertices => vertices.map(([x, y]) => `${x},${y}`).join(' ');
                if (series.mode === 'line') group.append(svg('polyline', { points: xy(projected) }));
                if (series.mode === 'surface') {
                    const faces = series.faces.map(face => face.map(vertex => projected[vertex]));
                    const depth = face => face.reduce((total, vertex) => total + vertex[2], 0);
                    faces.sort((a, b) => depth(a) - depth(b));
                    for (const face of faces) group.append(svg('polygon', { points: xy(face), 'aria-hidden': 'true' }));
                }
                if (series.mode === 'circle') {
                    const [[cx, cy]] = projected;
                    const shape = svg('circle', { cx, cy, r: series.radius / unitsPerPixel });
                    shape.append(svg('title', {}, series.label + ' · radius ' + format(series.radius)));
                    group.append(shape);
                }
                if (series.mode !== 'circle' && !(equalScale && series.mode === 'line')) projected.forEach(([cx, cy], pointIndex) => {
                    const selected = plot.interactive && index === samples[sample][0] && pointIndex === samples[sample][1];
                    const point = svg('circle', { cx, cy, r: selected ? 6 : 3 });
                    point.append(svg('title', {}, series.labels?.[pointIndex] || series.points[pointIndex].join(', ')));
                    group.append(point);
                });
                picture.append(group);
            }
            if (plot.interactive && samples.length > 1) {
                const [group, point] = samples[sample];
                const [cx, cy] = project(plot.series[group].points[point]);
                picture.append(svg('circle', {
                    cx, cy, r: 7, class: 'conversation-plot-selection', 'data-series': group, 'aria-hidden': 'true',
                }));
            }
        }
        draw();

        const key = element('ul', 'conversation-plot-key');
        plot.series.forEach((series, index) => {
            const item = element('li', '', series.label);
            if (dimensions) item.append(element('span', 'conversation-plot-measure', dimensions[index]));
            item.dataset.series = index;
            key.append(item);
        });
        figure.append(key);

        const addSlider = (name, min, max, value, update) => {
            const label = element('label', 'conversation-plot-control');
            const input = element('input');
            Object.assign(input, { type: 'range', min, max, value });
            label.append(element('span', '', name), input);
            input.addEventListener('input', () => { update(Number(input.value)); draw(); });
            figure.append(label);
        };
        if (plot.interactive && spatial) {
            addSlider('Rotate view', 0, 360, 45, value => { angle = value * Math.PI / 180; });
            addSlider('Tilt view', -90, 90, 26, value => { elevation = value * Math.PI / 180; });
        }
        if (plot.interactive && samples.length > 1) {
            const reading = element('output', 'conversation-plot-reading');
            reading.setAttribute('aria-live', 'polite');
            const read = index => {
                const [group, point] = samples[index];
                const series = plot.series[group];
                const coordinates = series.points[point].map((value, axis) => `${plot.axes[axis]} ${value}`).join(' · ');
                return [plot.series.length > 1 ? series.label : '', series.labels?.[point], coordinates].filter(Boolean).join(' · ');
            };
            reading.textContent = read(0);
            addSlider('Inspect point', 0, samples.length - 1, 0, value => {
                sample = value;
                reading.textContent = read(value);
            });
            figure.append(reading);
        }
        const evidence = {computed: 'Computed from the supplied inputs', observed: 'Data as reported', illustrative: 'Conceptual illustration'};
        figure.append(element('figcaption', 'conversation-plot-caption', `${evidence[plot.basis]}. ${plot.caption}`));
        const specification = sourceView(source, 'View plot specification');
        const coordinates = element('details', 'conversation-visual-source');
        coordinates.append(element('summary', '', 'View coordinates'));
        specification.before(figure);
        if (!dimensions && !spatial) fitPlotLabels(picture);
        figure.append(coordinates);
        coordinates.addEventListener('toggle', () => {
            if (!coordinates.open || coordinates.querySelector('table')) return;
            const region = element('div', 'msg-table-scroll conversation-plot-data');
            region.tabIndex = 0;
            region.setAttribute('role', 'region');
            region.setAttribute('aria-label', 'Plot coordinates');
            const table = element('table');
            const header = table.createTHead().insertRow();
            for (const column of ['Series', 'Point', ...plot.axes]) {
                const cell = element('th', '', column);
                cell.scope = 'col';
                header.append(cell);
            }
            const rows = table.createTBody();
            for (const series of plot.series) {
                for (const [index, point] of series.points.entries()) {
                    const row = rows.insertRow();
                    row.append(element('td', '', series.label));
                    const name = element('th', '', series.labels?.[index] ?? String(index + 1));
                    name.scope = 'row';
                    row.append(name, ...point.map(value => element('td', '', String(value))));
                }
            }
            region.append(table);
            coordinates.insertBefore(region, specification);
        });
        coordinates.append(specification);
    }

    function enhance(root) {
        if (!root) return;
        for (const table of root.querySelectorAll('table')) chartTable(table);
        for (const code of root.querySelectorAll('.code-block-wrap code')) {
            makePlot(code);
            diagram(code);
        }
    }

    // Older shells can still call this entry point while their assets update.
    function activity() {
        const stale = document.getElementById?.('aura-browser-activity');
        if (stale) {
            clearTimeout(stale.expiry);
            stale.remove();
        }
    }
    activity();

    window.AuraConversationVisuals = Object.freeze({ enhance, activity, numberOf, flowOf, readPlot, plotTicks });
})();
