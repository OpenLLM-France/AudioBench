// Chart under the first table of each tab: the column the table is sorted by (an aggregate or a
// score) vs the model size, for the models shown. Redrawn by table_engine.js (drawSizeChart) when
// the sort, the filters or the selected datasets change. Like the "WER vs RTFx" chart of the
// Linagora ASR leaderboard: the models of the best trade-off (no other model is both smaller and
// better) in the accent color, joined by a line; the better scores at the top.
(function () {
  var SVG = 'http://www.w3.org/2000/svg';
  var W = 820, H = 420, M = { left: 64, right: 170, top: 16, bottom: 52 };

  function el(name, attrs, parent) {
    var e = document.createElementNS(SVG, name);
    Object.keys(attrs || {}).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(e);
    return e;
  }

  function niceTicks(lo, hi, n) {
    var span = hi - lo || Math.abs(hi) || 1, step = Math.pow(10, Math.floor(Math.log10(span / n)));
    [1, 2, 2.5, 5, 10].some(function (f) { if (span / (step * f) <= n) { step *= f; return true; } return false; });
    var ticks = [];
    for (var v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
    return ticks;
  }

  function sizeText(n) { return n >= 1e9 ? +(n / 1e9).toFixed(n < 1e10 ? 1 : 0) + 'B' : Math.round(n / 1e6) + 'M'; }

  function fmt(v) { return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2); }

  // Models with no other model both smaller (or as small) and better (or as good, with one of the two strictly)
  function front(points, lowerBetter) {
    var better = function (a, b) { return lowerBetter ? a.y < b.y : a.y > b.y; };
    return points.filter(function (p) {
      return !points.some(function (q) {
        return q !== p && q.size <= p.size && !better(p, q) && (q.size < p.size || better(q, p));
      });
    });
  }

  window.drawSizeChart = function (tableId, data) {
    var box = document.querySelector('.size-chart[data-table="' + tableId + '"]');
    if (!box) return;
    var pts = data.points.filter(function (p) { return p.size > 0 && isFinite(p.y); });
    box.hidden = pts.length < 2;
    if (box.hidden) return;
    box.innerHTML = '';
    var title = document.createElement('h3');
    title.className = 'chart-title';
    title.textContent = data.label + ' vs model size';
    box.appendChild(title);
    var card = document.createElement('div');
    card.className = 'chart';
    box.appendChild(card);
    var svg = el('svg', { viewBox: '0 0 ' + W + ' ' + H, role: 'img',
                          'aria-label': data.label + ' vs model size' }, card);

    // Axes: size on a log scale; the better scores at the top
    var xs = pts.map(function (p) { return Math.log10(p.size); });
    var x0 = Math.min.apply(null, xs) - 0.08, x1 = Math.max.apply(null, xs) + 0.08;
    var ys = pts.map(function (p) { return p.y; });
    var y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys), pad = (y1 - y0) * 0.08 || 1;
    y0 -= pad; y1 += pad;
    var px = function (s) { return M.left + (Math.log10(s) - x0) / (x1 - x0) * (W - M.left - M.right); };
    var py = function (v) {
      var r = (v - y0) / (y1 - y0);
      return data.lowerBetter ? M.top + r * (H - M.top - M.bottom) : H - M.bottom - r * (H - M.top - M.bottom);
    };
    var axis = el('g', { 'class': 'axis' }, svg);
    niceTicks(y0, y1, 6).forEach(function (v) {
      el('line', { 'class': 'grid', x1: M.left, x2: W - M.right, y1: py(v), y2: py(v) }, axis);
      el('text', { x: M.left - 8, y: py(v) + 4, 'text-anchor': 'end' }, axis).textContent = fmt(v);
    });
    [1e8, 2e8, 5e8, 1e9, 2e9, 5e9, 1e10, 2e10, 5e10, 1e11].forEach(function (s) {
      var l = Math.log10(s);
      if (l < x0 || l > x1) return;
      el('line', { 'class': 'grid', x1: px(s), x2: px(s), y1: M.top, y2: H - M.bottom }, axis);
      el('text', { x: px(s), y: H - M.bottom + 18, 'text-anchor': 'middle' }, axis).textContent = sizeText(s);
    });
    el('text', { 'class': 'axis-title', x: (M.left + W - M.right) / 2, y: H - 10, 'text-anchor': 'middle' }, axis)
      .textContent = 'Model size (parameters, log scale)';
    el('text', { 'class': 'axis-title', transform: 'translate(16,' + (M.top + H - M.bottom) / 2 + ') rotate(-90)',
                 'text-anchor': 'middle' }, axis)
      .textContent = data.label + (data.lowerBetter ? ' (lower is better)' : ' (higher is better)');

    // Best trade-off line, then the dots and their names (moved apart vertically when too close)
    var best = front(pts, data.lowerBetter);
    var line = best.slice().sort(function (a, b) { return a.size - b.size; });
    el('polyline', { 'class': 'front-line', points: line.map(function (p) { return px(p.size) + ',' + py(p.y); }).join(' ') }, svg);
    // Names: next to their dot, on the first side (right, left, above, below) where they overlap no
    // other name nor dot; on the right otherwise. Widths estimated from the number of characters.
    var placed = [], dots = pts.map(function (p) { return { x: px(p.size), y: py(p.y) }; });
    var hits = function (b) {
      return b.x0 < 2 || b.x1 > W - 2 || b.y0 < 0 || b.y1 > H - M.bottom + 6 || placed.some(function (o) { return b.x0 < o.x1 && o.x0 < b.x1 && b.y0 < o.y1 && o.y0 < b.y1; })
        || dots.some(function (d) { return d.x > b.x0 - 6 && d.x < b.x1 + 6 && d.y > b.y0 - 6 && d.y < b.y1 + 6; });
    };
    var labels = pts.map(function (p) {
      var x = px(p.size), y = py(p.y), w = p.name.length * 6.6 + 4, box = null, anchor = 'start';
      [[10, 4, 'start'], [-10, 4, 'end'], [10, -12, 'start'], [10, 18, 'start'], [-10, -12, 'end'], [-10, 18, 'end']]
        .some(function (c) {
          var x0 = c[2] === 'start' ? x + c[0] : x + c[0] - w;
          var b = { x0: x0, x1: x0 + w, y0: y + c[1] - 11, y1: y + c[1] + 2, tx: x + c[0], ty: y + c[1] };
          if (hits(b)) return false;
          box = b; anchor = c[2];
          return true;
        });
      box = box || { x0: x + 10, x1: x + 10 + w, y0: y - 7, y1: y + 6, tx: x + 10, ty: y + 4 };
      placed.push(box);
      return { p: p, x: box.tx, y: box.ty, anchor: anchor };
    });
    labels.forEach(function (l) {
      var p = l.p, onFront = best.indexOf(p) !== -1;
      var dot = el('circle', { 'class': 'dot ' + (onFront ? 'front' : 'other'), cx: px(p.size), cy: py(p.y), r: 6 }, svg);
      el('title', {}, dot).textContent = p.model + '\n' + sizeText(p.size) + ' parameters\n' + data.label + ': ' + fmt(p.y);
      el('text', { 'class': 'label' + (onFront ? '' : ' muted'), x: l.x, y: l.y, 'text-anchor': l.anchor }, svg).textContent = p.name;
    });

    var legend = document.createElement('div');
    legend.className = 'legend';
    legend.innerHTML = '<span><span class="swatch front"></span>Best trade-off: no other model is both smaller and better</span>' +
      '<span><span class="swatch other"></span>Other models</span>';
    box.appendChild(legend);
  };
})();
