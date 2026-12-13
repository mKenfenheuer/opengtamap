// Starts iD against this server's OSM API, with the GTADB map as background,
// and adds two things iD lacks: the union of touching areas, and the review
// of what the OpenGTAMap models drew (tagged ogm:review=model until a mapper
// has checked it): a highlight, "Next unchecked" and "Checked".
(function () {
  'use strict';
  var origin = window.location.origin;
  var conn = { url: origin, apiUrl: origin, client_id: 'opengtamap-id', redirect_uri: origin + '/land.html' };

  // The page is only served to a logged-in user and carries an API token
  // for this browser session, so iD starts logged in as that user. (iD's own
  // login button still works: it runs OAuth 2 through /oauth2/authorize.)
  try {
    if (window.OGM && window.OGM.token) window.localStorage.setItem(origin + 'oauth2_access_token', window.OGM.token);
    else window.localStorage.removeItem(origin + 'oauth2_access_token');
  } catch (e) { /* private mode: iD asks to log in */ }

  // Everything the editor loads comes from this site (osm/fetch_id.sh puts iD's tag presets and the like
  // under /id/ext/), and the services that look at the real world are left out: search (Nominatim), tag
  // suggestions (taginfo), brand names (NSI), street-level photos, Wikidata and Wikipedia. Leonida has none
  // of them, and the editor contacts no one but this site.
  var files = iD.fileFetcher.fileMap();
  ['deprecated', 'discarded', 'preset_categories', 'preset_defaults'].forEach(function (k) { files[k] = 'ext/schema/dist/' + k + '.min.json'; });
  files.preset_fields = 'ext/schema/dist/fields.min.json';
  files.preset_presets = 'ext/schema/dist/presets.min.json';
  files.presets_package = 'ext/schema/package.json';
  files.locales_index_tagging = 'ext/schema/dist/translations/index.min.json';
  files.locale_tagging_en = 'ext/schema/dist/translations/en.min.json';
  files.oci_defaults = 'ext/oci/dist/json/defaults.min.json';
  files.oci_features = 'ext/oci/dist/json/featureCollection.min.json';
  files.oci_resources = 'ext/oci/dist/json/resources.min.json';
  files.wmf_sitematrix = 'ext/wmf/data/wikipedia.min.json';
  // the only background: the GTA VI map (iD's own list of real-world imagery would ask Bing for metadata)
  iD.fileFetcher.cache().imagery = [{ id: 'gtadb', name: 'GTA VI map (GTADB)', type: 'tms', default: true, best: true,
    template: origin + '/tiles/{zoom}/{x}/{y}.jpg', zoomExtent: [0, 22],
    attribution: { text: 'GTA VI Map Tiles (CC BY 4.0), map.gtadb.org', url: 'https://map.gtadb.org' } }];
  ['geocoder', 'taginfo', 'nsi', 'osmose', 'mapillary', 'kartaview', 'vegbilder', 'streetside', 'mapilio', 'panoramax',
   'wikidata', 'wikipedia', 'osmWikibase', 'maprules'].forEach(function (k) { delete iD.services[k]; });
  iD.localizer.preferredLocaleCodes('en');

  // Default view (downtown Vice City) and the background, unless the link says otherwise.
  var q = iD.utilStringQs(window.location.hash);
  if (!q.map) q.map = '17.00/-0.00135/-0.00572';
  if (!q.background || q.background.indexOf('custom:') === 0) q.background = 'gtadb';
  if (q.locale) delete q.locale;
  window.location.replace('#' + iD.utilQsString(q, true));

  var context = iD.coreContext()
    .assetPath('/id/')
    .containerNode(document.getElementById('id-container'));
  context.init();
  context.connection().apiConnections([conn]).switch(conn);
  window.lmContext = context;

  // ---------- Union of areas ----------
  var button = document.getElementById('lm-union');
  var msg = document.getElementById('lm-msg');
  var msgTimer;
  function say(text) {
    msg.textContent = text;
    clearTimeout(msgTimer);
    msgTimer = setTimeout(function () { msg.textContent = ''; }, 5000);
  }

  function selectedAreas() {
    var graph = context.graph();
    return context.selectedIDs()
      .filter(function (id) { return id[0] === 'w' && graph.hasEntity(id); })
      .map(function (id) { return graph.entity(id); })
      .filter(function (w) { return w.isClosed() && w.nodes.length >= 4; });
  }

  function updateButton() {
    button.disabled = !(context.mode() && context.mode().id === 'select' && selectedAreas().length >= 2);
  }
  context.on('enter.lmunion', updateButton);
  context.history().on('change.lmunion', updateButton);

  function key(loc) { return loc[0].toFixed(9) + ',' + loc[1].toFixed(9); }

  function unionAreas() {
    var ways = selectedAreas();
    if (ways.length < 2) { say('Select two or more touching areas first.'); return; }
    var graph = context.graph();
    var rings = ways.map(function (w) {
      return [w.nodes.map(function (n) { return graph.entity(n).loc.slice(); })];
    });
    var result;
    try {
      result = polygonClipping.union.apply(null, rings);
    } catch (e) {
      say('These areas could not be merged: ' + e.message); return;
    }
    if (result.length !== 1) { say('The selected areas do not touch, so they cannot become one area.'); return; }
    var outer = result[0][0];
    var dropped = result[0].length - 1;

    // the largest area keeps its id, tags win in order of area
    function area(w) { return Math.abs(d3area(w.nodes.map(function (n) { return graph.entity(n).loc; }))); }
    ways.sort(function (a, b) { return area(b) - area(a); });
    var keep = ways[0];
    var tags = {};
    ways.slice().reverse().forEach(function (w) { Object.assign(tags, w.tags); });

    var existing = new Map();
    ways.forEach(function (w) { w.nodes.forEach(function (n) { existing.set(key(graph.entity(n).loc), n); }); });

    context.perform(function (g) {
      var ids = [];
      outer.slice(0, -1).forEach(function (loc) {
        var id = existing.get(key(loc));
        if (!id) {
          var node = new iD.osmNode({ loc: loc });
          g = g.replace(node); id = node.id; existing.set(key(loc), id);
        }
        if (ids[ids.length - 1] !== id) ids.push(id);
      });
      ids.push(ids[0]);
      var oldNodes = keep.nodes;
      g = g.replace(keep.update({ nodes: ids, tags: tags }));
      ways.slice(1).forEach(function (w) { g = iD.actionDeleteWay(w.id)(g); });
      oldNodes.forEach(function (n) {
        if (ids.indexOf(n) === -1 && g.hasEntity(n) && !g.parentWays(g.entity(n)).length &&
            !g.parentRelations(g.entity(n)).length && !Object.keys(g.entity(n).tags).length) {
          g = g.remove(g.entity(n));
        }
      });
      return g;
    }, 'Merged ' + ways.length + ' areas into one.');
    context.enter(iD.modeSelect(context, [keep.id]));
    say('Merged ' + ways.length + ' areas.' + (dropped ? ' ' + dropped + ' hole(s) inside were filled.' : ''));
  }

  // planar area of a ring of [lon, lat] (only the ordering matters here)
  function d3area(locs) {
    var s = 0;
    for (var i = 0; i < locs.length - 1; i++) s += locs[i][0] * locs[i + 1][1] - locs[i + 1][0] * locs[i][1];
    return s / 2;
  }

  // ---------- Review of the models' data ----------
  var REVIEW = 'ogm:review';
  var reviewBtn = document.getElementById('lm-review');
  var nextBtn = document.getElementById('lm-next');
  var checkedBtn = document.getElementById('lm-checked');
  var doubtBtn = document.getElementById('lm-doubt');
  var sureBtn = document.getElementById('lm-sure');
  var checkedHere = [];                     // ids marked checked in this browser, not necessarily saved yet

  var highlight = true;
  try { highlight = localStorage.getItem('ogm-review-highlight') !== '0'; } catch (e) { /* private mode */ }
  // Marks the drawn paths of unchecked features. This walks every path on
  // screen, so it runs at most once per pause in drawing, never on each frame
  // of a pan or zoom, and only touches paths whose state changes (a class
  // change on thousands of SVG paths makes the browser restyle them all).
  var markTimer = null;
  function scheduleMark() {
    if (!highlight || markTimer) return;
    markTimer = setTimeout(function () { markTimer = null; if (highlight) markDrawn(); }, 150);
  }
  function markDrawn() {
    var g = context.graph();
    var paths = document.querySelectorAll('.layer-osm path.shadow');
    for (var i = 0; i < paths.length; i++) {
      var el = paths[i], d = el.__data__;
      var on = !!(d && d.tags && d.tags[REVIEW]);
      if (!on && d && d.type === 'way' && g.hasEntity(d.id)) {
        // an untagged ring of an unchecked multipolygon
        var tagged = false;
        for (var k in d.tags) { tagged = true; break; }
        on = !tagged && g.parentRelations(d).some(function (r) { return r.tags[REVIEW]; });
      }
      if (el.classList.contains('ogm-review') !== on) el.classList.toggle('ogm-review', on);
    }
  }
  function setHighlight(on) {
    highlight = on;
    document.body.classList.toggle('ogm-review-on', on);
    reviewBtn.classList.toggle('on', on);
    try { localStorage.setItem('ogm-review-highlight', on ? '1' : '0'); } catch (e) { /* private mode */ }
    if (on) markDrawn();
  }
  // iD reports every frame of a pan or zoom as a partial drawing ({full: false}); only whole redraws count here
  context.map().on('drawn.ogmreview', function (e) { if (!e || e.full !== false) scheduleMark(); });
  reviewBtn.addEventListener('click', function () { setHighlight(!highlight); });

  // the selected elements that still carry the tag, and their unchecked multipolygons
  function reviewTargets() {
    var graph = context.graph(), out = [];
    context.selectedIDs().forEach(function (id) {
      var e = graph.hasEntity(id);
      if (!e) return;
      if (e.tags[REVIEW] && out.indexOf(e.id) === -1) out.push(e.id);
      graph.parentRelations(e).forEach(function (r) {
        if (r.tags[REVIEW] && out.indexOf(r.id) === -1) out.push(r.id);
      });
    });
    return out;
  }
  function updateChecked() {
    checkedBtn.disabled = !(context.mode() && context.mode().id === 'select' && reviewTargets().length);
  }
  context.on('enter.lmreview', updateChecked);
  context.history().on('change.lmreview', function () { updateChecked(); scheduleMark(); });

  function markChecked() {
    var ids = reviewTargets();
    if (!ids.length) { say('Nothing selected that still needs checking.'); return; }
    context.perform(function (g) {
      ids.forEach(function (id) {
        var e = g.entity(id), t = Object.assign({}, e.tags);
        delete t[REVIEW];
        g = g.replace(e.update({ tags: t }));
      });
      return g;
    }, ids.length === 1 ? 'Marked a feature as checked.' : 'Marked ' + ids.length + ' features as checked.');
    ids.forEach(function (id) { if (checkedHere.indexOf(id) === -1) checkedHere.push(id); });
    say((ids.length === 1 ? 'Checked.' : ids.length + ' features checked.') + ' Save to keep it.');
    updateChecked();
  }

  var seenHere = [];                         // skipped with "Least sure": not offered again in this browser
  function nextUnchecked(order) {
    var c = context.map().center();            // [lon, lat]
    var btn = order === 'doubt' ? doubtBtn : nextBtn;
    var skip = checkedHere.concat(seenHere, context.selectedIDs().filter(function (id) { return id[0] === 'w' || id[0] === 'r'; }));
    // what is checked here but not saved yet still carries the tag on the server
    var url = '/review/next?lat=' + c[1].toFixed(7) + '&lon=' + c[0].toFixed(7) + (order === 'doubt' ? '&order=doubt' : '') +
      '&exclude=' + encodeURIComponent(skip.slice(-1500).join(','));
    btn.disabled = true;
    fetch(url).then(function (r) { return r.json(); }).then(function (res) {
      btn.disabled = false;
      if (!res.next) { say('Nothing left to check. Thank you.'); return; }
      nextBtn.textContent = 'Next unchecked (' + res.total.toLocaleString('en') + ')';
      if (!highlight) setHighlight(true);
      var id = res.next.type[0] + res.next.id;
      if (order === 'doubt') {
        seenHere.push(id);
        if (res.next.score !== null && res.next.score !== undefined)
          say('The game map agrees with this one to ' + Math.round(res.next.score * 100) + ' %.');
      }
      context.zoomToEntity(id);
    }).catch(function (e) { btn.disabled = false; say('Could not ask the server: ' + e.message); });
  }

  // what the game map confirms (ml/review_score.py: 0.9 or more): checked in one step, the mapper still saves
  function confirmSure() {
    if (context.map().zoom() < 16) { say('Zoom in to 16 or closer first: only what you can see is confirmed.'); return; }
    var e = context.map().extent();            // [[minlon, minlat], [maxlon, maxlat]]
    var box = [e[0][0], e[0][1], e[1][0], e[1][1]].map(function (v) { return v.toFixed(6); }).join(',');
    sureBtn.disabled = true;
    fetch('/review/sure?bbox=' + box).then(function (r) { return r.json(); }).then(function (res) {
      sureBtn.disabled = false;
      var g = context.graph();
      var ids = (res.sure || []).filter(function (id) { var x = g.hasEntity(id); return x && x.tags[REVIEW]; });
      if (!ids.length) { say('Nothing in view the game map confirms well enough.'); return; }
      if (!window.confirm('Mark ' + ids.length + ' features in view as checked? The game map agrees with each to ' +
          Math.round(res.min * 100) + ' % or more. Look over them before you save.')) return;
      context.perform(function (gr) {
        ids.forEach(function (id) {
          var x = gr.entity(id), t = Object.assign({}, x.tags);
          delete t[REVIEW];
          gr = gr.replace(x.update({ tags: t }));
        });
        return gr;
      }, 'Marked ' + ids.length + ' features the game map confirms as checked.');
      ids.forEach(function (id) { if (checkedHere.indexOf(id) === -1) checkedHere.push(id); });
      say(ids.length + ' features checked. Save to keep it (undo with Ctrl+Z).');
    }).catch(function (err) { sureBtn.disabled = false; say('Could not ask the server: ' + err.message); });
  }

  checkedBtn.addEventListener('click', markChecked);
  nextBtn.addEventListener('click', function () { nextUnchecked('near'); });
  doubtBtn.addEventListener('click', function () { nextUnchecked('doubt'); });
  sureBtn.addEventListener('click', confirmSure);
  setHighlight(highlight);
  updateChecked();

  button.addEventListener('click', unionAreas);
  document.addEventListener('keydown', function (e) {
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (!e.shiftKey || e.ctrlKey || e.metaKey || e.altKey) return;
    var k = (e.key || '').toUpperCase();
    if (k === 'U') { e.preventDefault(); unionAreas(); }
    else if (k === 'K') { e.preventDefault(); markChecked(); }
    else if (k === 'J') { e.preventDefault(); nextUnchecked('near'); }
    else if (k === 'L') { e.preventDefault(); nextUnchecked('doubt'); }
  });
  updateButton();
})();
