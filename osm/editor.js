// Starts iD against this server's OSM API, with the GTADB map as background,
// and adds one tool iD lacks: the union of touching areas.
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

  // Default view (downtown Vice City) and the background, unless the link says otherwise.
  var q = iD.utilStringQs(window.location.hash);
  if (!q.map) q.map = '17.00/-0.00135/-0.00572';
  if (!q.background) q.background = 'custom:' + origin + '/tiles/{zoom}/{x}/{y}.jpg';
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

  button.addEventListener('click', unionAreas);
  document.addEventListener('keydown', function (e) {
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    if (e.shiftKey && !e.ctrlKey && !e.metaKey && !e.altKey && (e.key === 'U' || e.key === 'u')) {
      e.preventDefault(); unionAreas();
    }
  });
  updateButton();
})();
