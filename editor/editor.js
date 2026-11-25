// Leonida map editor: trace the poster into vector features.
//
// The drawing is one GeoJSON FeatureCollection in data/leonida.geojson,
// read from and written back to server.py. Every feature carries an `id` and a
// `class`; the class decides geometry type, colour and stacking order here,
// and layer and style in the vector tiles later. The list below is that
// schema. Renaming a class orphans every feature already drawn with it, so add
// classes freely and rename them only together with a migration of the data.
//
// Everything is drawn into ONE canvas renderer. Leaflet gives each map pane its
// own canvas, and the topmost canvas swallows every click, so a road pane
// above an area pane would make areas unselectable. One canvas with an explicit
// draw order (see `restack`) avoids that and stays fast with thousands of
// features, which SVG does not.

const CLASSES = {
  // id:        geometry, group,      label,                         key, colour,   z,  extra style
  land:        ['area',  'Land',      'Land / island (coastline)',   'a', '#d8c79a', 10],
  wood:        ['area',  'Areas',     'Forest / woodland',           'f', '#2f8f46', 20],
  wetland:     ['area',  'Areas',     'Swamp / wetland',             'g', '#5f9e8f', 21],
  park:        ['area',  'Areas',     'Park / golf course',          'k', '#7ccf62', 22],
  beach:       ['area',  'Areas',     'Beach / sand',                'b', '#f2d16b', 23],
  residential: ['area',  'Areas',     'Residential',                 'u', '#a7a1b8', 24],
  commercial:  ['area',  'Areas',     'Commercial / downtown',       'c', '#c58aa0', 25],
  industrial:  ['area',  'Areas',     'Industrial / port',           'i', '#8a7f9e', 26],
  airport:     ['area',  'Areas',     'Airport grounds',             'h', '#b9bfd0', 27],
  water:       ['area',  'Water',     'Lake / lagoon / river area',  'w', '#1c74d9', 30],
  river:       ['line',  'Water',     'River / canal (line)',        'v', '#1c74d9', 31, { weight: 4 }],
  building:    ['area',  'Buildings', 'Building / landmark outline', 'o', '#6b5a50', 40],
  track:       ['line',  'Roads',     'Track / dirt road',           't', '#8b5a2b', 50, { weight: 3, dashArray: '7 5' }],
  path:        ['line',  'Roads',     'Path / boardwalk',            'y', '#b0723c', 50, { weight: 2, dashArray: '3 4' }],
  street:      ['line',  'Roads',     'Street',                      'r', '#ffffff', 51, { weight: 3 }],
  secondary:   ['line',  'Roads',     'Secondary road',              's', '#ffd400', 52, { weight: 4 }],
  primary:     ['line',  'Roads',     'Primary road',                'p', '#ff7a00', 53, { weight: 5 }],
  motorway:    ['line',  'Roads',     'Motorway / interstate',       'm', '#e4002b', 54, { weight: 6 }],
  runway:      ['line',  'Roads',     'Runway / taxiway',            'j', '#5b5f6e', 55, { weight: 7 }],
  rail:        ['line',  'Roads',     'Railway',                     'l', '#111111', 56, { weight: 3, dashArray: '10 6' }],
  place:       ['point', 'Labels',    'Place name',                  'n', '#111111', 90],
  poi:         ['point', 'Labels',    'Point of interest',           'x', '#d4148c', 91],
};
const GROUPS = ['Land', 'Areas', 'Water', 'Buildings', 'Roads', 'Labels'];
const cls = id => { const c = CLASSES[id]; return c && { id, geom: c[0], group: c[1], label: c[2], key: c[3], color: c[4], z: c[5], extra: c[6] || {} }; };
const ROAD_CLASSES = Object.keys(CLASSES).filter(k => CLASSES[k][0] === 'line');

// ---------------------------------------------------------------- map

// The map's default renderer is the same canvas, so Geoman's previews go there
// too instead of into a second canvas that would sit on top and eat clicks.
const renderer = L.canvas({ tolerance: 6 });   // thin lines need a fat click target
const map = L.map('map', {
  renderer, zoomSnap: 0.25, zoomDelta: 0.5, wheelPxPerZoomLevel: 90,
  minZoom: 11, maxZoom: 21, doubleClickZoom: false, boxZoom: false, attributionControl: true,
});
const drawn = L.featureGroup().addTo(map);           // what is visible and snappable
const all = new Set();                                // every feature, visible or not
const byId = new Map();                               // feature id -> layer, for undo
const hiddenGroups = new Set();
let posterLayer, posterLayers = {}, vectorOpacity = 1, selected = null, tool = null, crs = null;

map.pm.setGlobalOptions({
  layerGroup: drawn, snappable: true, snapDistance: 16, allowSelfIntersection: true,
  continueDrawing: true, finishOn: 'contextmenu', markerStyle: { draggable: true },
});
map.pm.setLang('en');

// ---------------------------------------------------------------- styling

function styleFor(p, isSelected) {
  const c = cls(p.class) || cls('street');
  const o = vectorOpacity;
  if (c.geom === 'point') {
    return { renderer, radius: isSelected ? 7 : 5, color: isSelected ? '#00e5ff' : '#fff', weight: 2,
             fillColor: c.color, fillOpacity: o, opacity: o };
  }
  if (c.geom === 'area') {
    return { renderer, color: isSelected ? '#00e5ff' : c.color, weight: isSelected ? 3 : 1.5, opacity: o,
             fillColor: c.color, fillOpacity: (isSelected ? 0.5 : 0.35) * o, dashArray: null };
  }
  const w = (c.extra.weight || 3) + (p.bridge ? 3 : 0);
  return { renderer, color: isSelected ? '#00e5ff' : c.color, weight: isSelected ? w + 3 : w,
           opacity: (p.tunnel ? 0.45 : 0.95) * o, dashArray: p.tunnel ? '4 6' : (c.extra.dashArray || null),
           lineCap: p.bridge ? 'butt' : 'round', lineJoin: 'round', fill: false };
}

function labelFor(layer) {
  const p = layer.feature.properties;
  layer.unbindTooltip();
  if (!p.name || cls(p.class).geom !== 'point') return;
  const k = p.class === 'poi' ? 'poi' : (p.rank || 'district');
  layer.bindTooltip(p.name, { permanent: true, direction: 'right', offset: [7, 0], className: `lbl ${k}` });
}

function restyle(layer) {
  layer.setStyle(styleFor(layer.feature.properties, layer === selected));
  labelFor(layer);
}

// Canvas paints in insertion order; bringToFront in ascending z rebuilds it.
let restackQueued = false;
function restack() {
  if (restackQueued) return;
  restackQueued = true;
  requestAnimationFrame(() => {
    restackQueued = false;
    [...drawn.getLayers()].sort((a, b) => cls(a.feature.properties.class).z - cls(b.feature.properties.class).z)
      .forEach(l => l.bringToFront());
    if (selected) selected.bringToFront();
  });
}

// ---------------------------------------------------------------- features

const newId = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 6);

function wire(layer) {
  all.add(layer); byId.set(layer.feature.properties.id, layer);
  layer.on('click', e => {
    if (map.pm.globalDrawModeEnabled()) return;  // the click is a vertex for the line being drawn
    L.DomEvent.stop(e);
    select(layer);
  });
  layer.on('pm:edit', () => { if (layer === selected) edited('geometry'); });
  restyle(layer);
  if (!hiddenGroups.has(cls(layer.feature.properties.class).group)) drawn.addLayer(layer);
  restack();
}

function layerFromFeature(f) {
  const c = cls(f.properties.class);
  if (!c) { console.warn('unknown class, kept as street', f); f.properties.class = 'street'; }
  const layer = L.GeoJSON.geometryToLayer(f, {
    pointToLayer: (_, ll) => L.circleMarker(ll, styleFor(f.properties)),
    style: () => styleFor(f.properties),
  });
  layer.feature = { type: 'Feature', properties: f.properties };
  return layer;
}

function featureOf(l) {
  const props = { ...l.feature.properties };
  for (const k of Object.keys(props)) if (props[k] === '' || props[k] === false || props[k] == null) delete props[k];
  return { type: 'Feature', properties: props, geometry: l.toGeoJSON(7).geometry };
}

function toFeatureCollection() {
  const features = [...all].map(featureOf);
  features.sort((a, b) => cls(a.properties.class).z - cls(b.properties.class).z || (a.properties.id < b.properties.id ? -1 : 1));
  return { type: 'FeatureCollection', features };
}

function loadFeatureCollection(fc) {
  select(null);
  drawn.clearLayers(); all.clear(); byId.clear();
  for (const f of fc.features || []) {
    if (!f.geometry) continue;
    if (!f.properties) f.properties = {};
    if (!f.properties.id) f.properties.id = newId();
    wire(layerFromFeature(f));
  }
  updateStats();
}

map.on('pm:create', e => {
  const c = cls(tool);
  const layer = e.layer;
  layer.feature = { type: 'Feature', properties: { id: newId(), class: tool } };
  if (c.id === 'place') layer.feature.properties.rank = lastRank;
  if (c.id === 'poi') layer.feature.properties.category = 'landmark';
  // Geoman's own path options are only for the preview; ours go on now.
  if (layer instanceof L.Path) layer.options.renderer = renderer;
  drawn.removeLayer(layer);
  wire(layer);
  const op = [{ id: layer.feature.properties.id, before: null, after: featureOf(layer) }];
  if (c.geom === 'line') op.push(...joinNodes(layer));
  record(op);
  changed();
  if (c.geom === 'line' && lineMode !== 'straight') refineLine(layer, op[0]);
  if (c.geom === 'point') {           // a label is useless without its text: ask for it right away
    stopTool();
    select(layer);
    $('f-name').focus();
  }
});

// ---------------------------------------------------------------- line modes
//
// Follow poster: the clicks only say which road is meant; the server
// (trace.py) runs the line along it on the poster, centred and smoothed, with
// the clicked end points kept exactly so snaps stay. Smooth curve: a
// Catmull-Rom curve through the clicks, for roads the poster does not show.
// Straight: the clicks as drawn.

// 'follow' (trace.py) still reads the poster in its old coordinates; it is
// off until it reads the official map instead.
const LINE_MODES = { smooth: 'Smooth curve', straight: 'Straight' };
let lineMode = localStorage.getItem('leonida-editor-linemode') || 'smooth';
if (!(lineMode in { smooth: 1, straight: 1 })) lineMode = 'smooth';

function setLineMode(m) {
  lineMode = m; localStorage.setItem('leonida-editor-linemode', m);
  $('line-mode').value = m;
  if (tool && cls(tool).geom === 'line') startTool(tool);
}

function catmullRom(lls, perSegment = 10) {
  // centripetal Catmull-Rom; at the equator lng/lat are near enough metric
  if (lls.length < 3) return lls;
  const P = lls.map(l => [l.lng, l.lat]);
  const pts = [P[0], ...P, P[P.length - 1]];
  const out = [lls[0]];
  for (let i = 1; i < pts.length - 2; i++) {
    const [p0, p1, p2, p3] = [pts[i - 1], pts[i], pts[i + 1], pts[i + 2]];
    const d = (a, b) => Math.max(1e-12, Math.hypot(a[0] - b[0], a[1] - b[1]) ** 0.5);
    const t0 = 0, t1 = t0 + d(p0, p1), t2 = t1 + d(p1, p2), t3 = t2 + d(p2, p3);
    for (let k = 1; k <= perSegment; k++) {
      const t = t1 + (t2 - t1) * k / perSegment;
      const lerp = (a, b, ta, tb) => a.map((_, j) => (tb - t) / (tb - ta) * a[j] + (t - ta) / (tb - ta) * b[j]);
      const A1 = lerp(p0, p1, t0, t1), A2 = lerp(p1, p2, t1, t2), A3 = lerp(p2, p3, t2, t3);
      const B1 = lerp(A1, A2, t0, t2), B2 = lerp(A2, A3, t1, t3);
      const C = lerp(B1, B2, t1, t2);
      out.push(L.latLng(C[1], C[0]));
    }
  }
  out[out.length - 1] = lls[lls.length - 1];
  return out;
}

// Intersections, the OpenStreetMap way: two roads meet where they share a
// node. Snapping puts a click exactly onto another road, but only the new road
// has a vertex there; this inserts the same point into the other road, so the
// two share it. A click on an existing vertex needs nothing. Roads that cross
// without a shared node do not meet (a bridge, in OSM terms), so to make a
// junction, click on the road you cross. Returns undo items for every road it
// changed.
const JOIN_TOL = 0.03 / 111320;          // 3 cm in degrees: what a snap lands within
function joinNodes(layer) {
  const items = [];
  const clicks = layer.getLatLngs();
  for (const other of drawn.getLayers()) {
    if (other === layer || !(other instanceof L.Polyline) || other instanceof L.Polygon) continue;
    const ob = other.getBounds().pad(0.001);
    const hits = clicks.filter(p => ob.contains(p));
    if (!hits.length) continue;
    let lls = other.getLatLngs(), before = null;
    for (const p of hits) {
      if (lls.some(q => Math.hypot(q.lng - p.lng, q.lat - p.lat) < JOIN_TOL)) continue;
      for (let i = 1; i < lls.length; i++) {
        const a = lls[i - 1], b = lls[i];
        const dx = b.lng - a.lng, dy = b.lat - a.lat, L2 = dx * dx + dy * dy;
        if (!L2) continue;
        const t = Math.max(0, Math.min(1, ((p.lng - a.lng) * dx + (p.lat - a.lat) * dy) / L2));
        if (Math.hypot(a.lng + t * dx - p.lng, a.lat + t * dy - p.lat) < JOIN_TOL) {
          if (!before) before = featureOf(other);
          lls = [...lls.slice(0, i), L.latLng(p.lat, p.lng), ...lls.slice(i)];
          break;
        }
      }
    }
    if (before) {
      other.setLatLngs(lls);
      delete other.feature.properties.auto;       // touched, so reviewed
      items.push({ id: other.feature.properties.id, before, after: featureOf(other) });
    }
  }
  return items;
}

async function refineLine(layer, opItem) {
  const clicks = layer.getLatLngs();
  if (clicks.length < 2) return;
  let result = null, note = null;
  if (lineMode === 'follow') {
    try {
      const r = await fetch('/api/trace', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                            body: JSON.stringify({ points: clicks.map(l => [l.lng, l.lat]) }) });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || r.status);
      if (j.offroad) note = 'No road on the poster between those clicks: drawn as a smooth curve instead.';
      else result = j.coordinates.map(([x, y]) => L.latLng(y, x));
    } catch (err) {
      note = `Follow poster unavailable (${err.message}): drawn as a smooth curve.`;
    }
  }
  if (!result) result = catmullRom(clicks);
  if (!all.has(layer)) return;                     // undone or deleted meanwhile
  layer.setLatLngs(result);
  opItem.after = featureOf(layer);
  if (note) flash(note);
  changed();
}

let flashTimer = null;
function flash(text) {
  hint(text); clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { if (!map.pm.globalDrawModeEnabled()) hint(null); }, 4000);
}

// ---------------------------------------------------------------- selection

const $ = id => document.getElementById(id);
let lastRank = 'district';

function select(layer) {
  if (selected === layer) return;
  if (selected) {
    selected.pm.disable();
    const prev = selected; selected = null;
    if (all.has(prev)) restyle(prev);
  }
  selected = layer;
  $('props').hidden = !layer;
  if (!layer) { restack(); return; }
  const p = layer.feature.properties, c = cls(p.class);
  $('props-id').textContent = p.id;
  $('f-class').innerHTML = Object.keys(CLASSES).filter(k => CLASSES[k][0] === c.geom)
    .map(k => `<option value="${k}">${CLASSES[k][2]}</option>`).join('');
  $('f-class').value = p.class;
  $('f-name').value = p.name || ''; $('f-ref').value = p.ref || ''; $('f-note').value = p.note || '';
  $('f-bridge').checked = !!p.bridge; $('f-tunnel').checked = !!p.tunnel; $('f-oneway').checked = !!p.oneway;
  $('f-rank').value = p.rank || 'district'; $('f-category').value = p.category || 'landmark';
  document.querySelectorAll('.line-only').forEach(el => el.hidden = c.geom !== 'line');
  document.querySelectorAll('.place-only').forEach(el => el.hidden = p.class !== 'place');
  document.querySelectorAll('.poi-only').forEach(el => el.hidden = p.class !== 'poi');
  $('draft-note').hidden = !p.auto;
  selectedBefore = featureOf(layer);
  restyle(layer);
  layer.bringToFront();
  limitSnapping();
  layer.pm.enable({ snappable: true, snapDistance: 16, allowSelfIntersection: true, draggable: c.geom === 'point' });
}

// Something about the selected feature changed: it is reviewed from now on,
// and the change goes on the undo stack. Typing a name fires once per key;
// those keystrokes fold into one step.
let selectedBefore = null;
function edited(kind) {
  if (!selected) return;
  delete selected.feature.properties.auto;
  $('draft-note').hidden = true;
  const id = selected.feature.properties.id, after = featureOf(selected);
  const top = undoStack[undoStack.length - 1];
  if (kind === 'props' && top && top.kind === 'props' && top.items.length === 1 && top.items[0].id === id && Date.now() - top.at < 1500) {
    top.items[0].after = after; top.at = Date.now();
  } else {
    record([{ id, before: selectedBefore, after }], kind);
  }
  selectedBefore = after;
  changed();
}

function confirmSelected() {
  if (!selected) return;
  if (selected.feature.properties.auto) edited('confirm');
  select(null);
}

function bindField(id, key, kind = 'value') {
  $(id).addEventListener(kind === 'checked' ? 'change' : 'input', () => {
    if (!selected) return;
    const p = selected.feature.properties;
    p[key] = $(id)[kind];
    if (key === 'rank') lastRank = p.rank;
    restyle(selected);
    edited('props');
    if (key === 'class') { const l = selected; select(null); select(l); restack(); }
  });
}
bindField('f-class', 'class'); bindField('f-name', 'name'); bindField('f-ref', 'ref'); bindField('f-note', 'note');
bindField('f-rank', 'rank'); bindField('f-category', 'category');
bindField('f-bridge', 'bridge', 'checked'); bindField('f-tunnel', 'tunnel', 'checked'); bindField('f-oneway', 'oneway', 'checked');
$('f-name').addEventListener('keydown', e => {
  // Enter on a fresh label goes straight to placing the next one.
  if (e.key === 'Enter' && selected && cls(selected.feature.properties.class).geom === 'point') {
    const t = selected.feature.properties.class; select(null); $('f-name').blur(); startTool(t);
  }
});
$('b-delete').onclick = () => deleteSelected();
$('b-confirm').onclick = () => confirmSelected();
map.on('click', () => { if (!map.pm.globalDrawModeEnabled()) select(null); });

function deleteSelected() {
  if (!selected) return;
  const l = selected; select(null);
  record([{ id: l.feature.properties.id, before: featureOf(l), after: null }]);
  drawn.removeLayer(l); all.delete(l); byId.delete(l.feature.properties.id);
  changed();
}

// ---------------------------------------------------------------- tools

function startTool(id) {
  const c = cls(id);
  select(null);
  map.pm.disableDraw();
  tool = id;
  const shape = c.geom === 'line' ? 'Line' : c.geom === 'area' ? 'Polygon' : 'CircleMarker';
  const s = styleFor({ class: id });
  map.pm.enableDraw(shape, {
    pathOptions: s, templineStyle: { color: c.color, weight: s.weight || 2 },
    hintlineStyle: { color: c.color, dashArray: [5, 5] },
    continueDrawing: c.geom !== 'point', snappable: true, snapDistance: 16, finishOn: 'contextmenu',
  });
  limitSnapping();
  document.querySelectorAll('.tool').forEach(b => b.classList.toggle('active', b.dataset.cls === id));
  hint(c.geom === 'point' ? `${c.label}: click where the label goes, then type its name. Enter places the next one.`
    : c.geom === 'line' ? `${c.label} · ${LINE_MODES[lineMode]} (D): ${lineMode === 'follow' ? 'click the start, a point where it could go either way, and the end' : 'click points'}. Finish on the last point, Enter or right-click. Esc stops.`
    : `${c.label}: click around the outline and close on the first point. Backspace undoes a point, Esc stops.`);
}

function stopTool() {
  map.pm.disableDraw(); tool = null;
  document.querySelectorAll('.tool').forEach(b => b.classList.remove('active'));
  hint(null);
}

// Snapping compares the cursor with every vertex of every snappable layer on
// each mouse move; with the whole state drawn that is ten thousand layers and
// the cursor lags. Only what is on screen can be snapped to anyway, so the
// rest is excluded, and the list is rebuilt whenever the view moves.
function limitSnapping() {
  const b = map.getBounds().pad(0.25);
  for (const l of drawn.getLayers()) {
    l.options.snapIgnore = !(l.getBounds ? b.intersects(l.getBounds()) : b.contains(l.getLatLng()));
  }
  for (const h of [drawHandler(), selected && selected.pm]) {
    if (h && h._createSnapList) { try { h._createSnapList(); } catch (err) { /* not snapping right now */ } }
  }
}
map.on('moveend', () => { if (map.pm.globalDrawModeEnabled() || selected) limitSnapping(); });

function hint(text) { $('hint').hidden = !text; $('hint').textContent = text || ''; }

function drawHandler() {
  const s = map.pm.Draw.getActiveShape && map.pm.Draw.getActiveShape();
  return s && map.pm.Draw[s];
}

function buildToolbar() {
  const byGroup = {};
  for (const id of Object.keys(CLASSES)) (byGroup[cls(id).group] ||= []).push(cls(id));
  $('tools').innerHTML = '<h2>Draw</h2>' + GROUPS.map(g => `<div class="group"><h3>${g}</h3><div class="tools">` +
    byGroup[g].map(c => `<button class="tool" data-cls="${c.id}" title="${c.label}">
      <span class="swatch ${c.geom}" style="background:${c.color}"></span>${c.label.split(' / ')[0].split(' (')[0]}<kbd>${c.key.toUpperCase()}</kbd></button>`).join('') +
    '</div></div>').join('');
  document.querySelectorAll('.tool').forEach(b => b.onclick = () => (tool === b.dataset.cls ? stopTool() : startTool(b.dataset.cls)));
  $('groups').innerHTML = GROUPS.map(g => `<label><input type="checkbox" data-group="${g}" checked> ${g}</label>`).join('');
  document.querySelectorAll('#groups input').forEach(cb => cb.onchange = () => {
    cb.checked ? hiddenGroups.delete(cb.dataset.group) : hiddenGroups.add(cb.dataset.group);
    if (selected && hiddenGroups.has(cls(selected.feature.properties.class).group)) select(null);
    for (const l of all) {
      const show = !hiddenGroups.has(cls(l.feature.properties.class).group);
      if (show && !drawn.hasLayer(l)) drawn.addLayer(l);
      if (!show && drawn.hasLayer(l)) drawn.removeLayer(l);
    }
    restack();
  });
}

// ---------------------------------------------------------------- keys

const KEYS = Object.fromEntries(Object.keys(CLASSES).map(k => [CLASSES[k][3], k]));
document.addEventListener('keydown', e => {
  const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && document.activeElement.type !== 'range';
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if (mod && e.key.toLowerCase() === 's') { e.preventDefault(); save(true); return; }
  if (e.key === 'Escape') {
    if (typing) document.activeElement.blur();
    if (map.pm.globalDrawModeEnabled()) stopTool(); else select(null);
    return;
  }
  if (typing || mod || e.altKey) return;
  if (map.pm.globalDrawModeEnabled()) {
    const h = drawHandler();
    if (e.key === 'Enter' && h && h._finishShape) { try { h._finishShape(); } catch (err) { console.warn(err); } return; }
    if (e.key === 'Backspace' && h && h._removeLastVertex) { e.preventDefault(); h._removeLastVertex(); return; }
  }
  if ((e.key === 'Delete' || e.key === 'Backspace') && selected) { e.preventDefault(); deleteSelected(); return; }
  if (e.key === 'Enter' && selected) { confirmSelected(); return; }
  if (e.key === 'd') { const ks = Object.keys(LINE_MODES); setLineMode(ks[(ks.indexOf(lineMode) + 1) % ks.length]); return; }
  if (e.key === 'q') { const r = $('poster-opacity'); r.value = +r.value > 0 ? 0 : 1; r.dispatchEvent(new Event('input')); return; }
  const id = KEYS[e.key.toLowerCase()];
  if (id) (tool === id && map.pm.globalDrawModeEnabled()) ? stopTool() : startTool(id);
});

// ---------------------------------------------------------------- history and saving

// Undo keeps what each step changed, feature by feature, not copies of the
// whole map: with the traced draft loaded, a copy is almost 4 MB.
const undoStack = [], redoStack = [];
let saveTimer = null, lastSaved = null;

function record(items, kind = 'edit') {
  undoStack.push({ items, kind, at: Date.now() });
  redoStack.length = 0;
  if (undoStack.length > 500) undoStack.shift();
}

function applyItems(items, side) {
  select(null);
  for (const it of items) {
    const old = byId.get(it.id);
    if (old) { drawn.removeLayer(old); all.delete(old); byId.delete(it.id); }
    const f = it[side];
    if (f) wire(layerFromFeature(JSON.parse(JSON.stringify(f))));
  }
  changed();
}

function changed() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 1200);
  setStatus('warn', 'Unsaved changes…');
  updateStatsSoon();
}

function undo() {
  const op = undoStack.pop(); if (!op) return;
  redoStack.push(op); applyItems(op.items, 'before');
}
function redo() {
  const op = redoStack.pop(); if (!op) return;
  undoStack.push(op); applyItems(op.items, 'after');
}

async function save(now) {
  clearTimeout(saveTimer);
  const body = JSON.stringify(toFeatureCollection());
  try { localStorage.setItem('leonida-editor-backup', JSON.stringify({ at: Date.now(), body })); }
  catch (err) { /* over the browser's quota: the server copy is the one that counts */ }
  if (body === lastSaved && !now) return;
  try {
    const r = await fetch('/api/data', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.status);
    lastSaved = body;
    setStatus('ok', `Saved ${j.at} · ${j.saved} features`);
  } catch (err) {
    setStatus('err', `Not saved (${err.message}). Kept in this browser; is server.py running?`);
  }
}
window.addEventListener('beforeunload', e => { if (lastSaved !== JSON.stringify(toFeatureCollection())) { save(true); e.preventDefault(); } });

function setStatus(kind, text) { const s = $('status'); s.className = kind; s.textContent = text; }

// ---------------------------------------------------------------- stats

let statsTimer = null;
function updateStatsSoon() { clearTimeout(statsTimer); statsTimer = setTimeout(updateStats, 400); }
function lengthKm(layer) {
  let m = 0;
  const walk = lls => { for (let i = 1; i < lls.length; i++) m += map.distance(lls[i - 1], lls[i]); };
  const ll = layer.getLatLngs(); Array.isArray(ll[0]) ? ll.forEach(walk) : walk(ll);
  return m / 1000;
}
function updateStats() {
  const n = {}, km = {}; let drafts = 0;
  for (const l of all) {
    const k = l.feature.properties.class; n[k] = (n[k] || 0) + 1;
    if (l.feature.properties.auto) drafts++;
    if (ROAD_CLASSES.includes(k)) km[k] = (km[k] || 0) + lengthKm(l);
  }
  const rows = Object.keys(CLASSES).filter(k => n[k]).map(k =>
    `<tr><td>${CLASSES[k][2].split(' / ')[0].split(' (')[0]}</td><td>${n[k]}</td><td>${km[k] != null ? km[k].toFixed(1) + ' km' : ''}</td></tr>`);
  if (drafts) rows.push(`<tr><td><b>Unreviewed drafts</b></td><td>${drafts}</td><td>${Math.round(100 * (1 - drafts / all.size))}% done</td></tr>`);
  $('stats').innerHTML = rows.join('') || '<tr><td class="muted">Nothing drawn yet.</td></tr>';
}

// ---------------------------------------------------------------- view controls and boot

$('poster-opacity').addEventListener('input', e => posterLayer && posterLayer.setOpacity(+e.target.value));
function setBackground(kind) {
  if (posterLayer) map.removeLayer(posterLayer);
  posterLayer = posterLayers[kind].setOpacity(+$('poster-opacity').value).addTo(map);
  posterLayer.bringToBack();
}
$('vector-opacity').addEventListener('input', e => { vectorOpacity = +e.target.value; for (const l of all) restyle(l); });

map.on('mousemove', e => {
  if (!crs) return;
  const M = crs.metres_per_degree;
  $('coords').textContent = `X ${(e.latlng.lng * M).toFixed(1)} m  Y ${(e.latlng.lat * M).toFixed(1)} m (in-game) · z${map.getZoom().toFixed(2)}`;
});

(async function boot() {
  buildToolbar();
  $('line-mode').innerHTML = Object.entries(LINE_MODES).map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
  $('line-mode').value = lineMode;
  $('line-mode').addEventListener('change', e => setLineMode(e.target.value));
  crs = await (await fetch('/api/crs')).json();
  const meta = await fetch('/tiles/tiles.json').then(r => r.ok ? r.json() : null).catch(() => null);
  if (!meta) setStatus('err', 'No map tiles: run python3 tools/gtadb_tiles.py');
  const b = meta ? meta.bounds : [-0.07, -0.095, 0.07, 0.095];
  const bounds = L.latLngBounds([b[1], b[0]], [b[3], b[2]]);
  const tileOpts = { minZoom: 11, maxZoom: 21, minNativeZoom: 11, maxNativeZoom: 18, bounds,
                    attribution: '<a href="https://map.gtadb.org" target="_blank">GTA VI Map Tiles</a> © GTADB.ORG and contributors, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank">CC BY 4.0</a>' };
  posterLayers.official = L.tileLayer('/tiles/{z}/{x}/{y}.jpg', tileOpts);
  setBackground('official');
  map.setMaxBounds(bounds.pad(0.15));
  map.fitBounds(bounds);

  let fc = null, fileTime = 0;
  try { const r = await fetch('/api/data'); fileTime = +r.headers.get('X-Modified') || 0; fc = await r.json(); } catch { /* handled below */ }
  const backup = JSON.parse(localStorage.getItem('leonida-editor-backup') || 'null');
  if (!fc) {
    fc = backup ? JSON.parse(backup.body) : { type: 'FeatureCollection', features: [] };
    setStatus('err', 'Server unreachable: showing the copy kept in this browser.');
  } else if (backup && backup.at > fileTime + 5000 && JSON.parse(backup.body).features.length > fc.features.length &&
             confirm(`This browser holds a newer-looking copy (${JSON.parse(backup.body).features.length} features, ` +
                     `${new Date(backup.at).toLocaleString()}) than the file (${fc.features.length}). Restore it?`)) {
    fc = JSON.parse(backup.body);
    setTimeout(() => save(true), 0);
  }
  loadFeatureCollection(fc);
  lastSaved = JSON.stringify(toFeatureCollection());
  if ($('status').className !== 'err') setStatus('ok', `Loaded ${fc.features.length} features`);
})();
