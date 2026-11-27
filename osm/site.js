// The map on the website pages, drawn with MapLibre from OpenGTAMap's own
// vector tiles (/vt/, see tiles.py), in colours close to openstreetmap.org's.
// The official map (GTADB tiles) can be switched on for comparison, and so
// can a magenta outline around everything the models drew that nobody has
// checked yet (review=1 in the tiles, ogm:review in the data). On the
// home page the "Edit" links follow the map; changeset and element pages
// outline what they show.
(function () {
  'use strict';
  var FONT = ['Noto Sans Regular'];
  var FONT_BOLD = ['Noto Sans Bold'];

  function zoomed(stops) { return ['interpolate', ['exponential', 1.6], ['zoom']].concat(stops); }

  var ROADS = [
    // class, fill, casing, widths at z10, z13, z16, z20 (fill)
    ['motorway', '#e892a2', '#dc2a67', [1.2, 2.5, 7, 22]],
    ['trunk', '#f9b29c', '#c84e2f', [1.1, 2.3, 7, 22]],
    ['primary', '#fcd6a4', '#a06b00', [1, 2.2, 6.5, 20]],
    ['secondary', '#f7fabf', '#707d05', [0.8, 2, 6, 18]],
    ['tertiary', '#ffffff', '#8f8f8f', [0.5, 1.6, 5.5, 16]],
    ['minor', '#ffffff', '#bbbbbb', [0.3, 1, 4.5, 14]],
    ['service', '#ffffff', '#bbbbbb', [0.2, 0.6, 2.5, 8]]
  ];

  function roadLayers(brunnel) {
    var out = [];
    var filterBrunnel = brunnel === 'bridge' ? ['==', ['get', 'brunnel'], 'bridge']
      : brunnel === 'tunnel' ? ['==', ['get', 'brunnel'], 'tunnel']
        : ['!', ['has', 'brunnel']];
    var rev = ROADS.slice().reverse();
    rev.forEach(function (r) {
      var w = r[3];
      out.push({
        id: 'road-' + (brunnel || 'ground') + '-casing-' + r[0], type: 'line', source: 'ogm', 'source-layer': 'road',
        filter: ['all', ['==', ['get', 'class'], r[0]], filterBrunnel],
        layout: { 'line-cap': brunnel ? 'butt' : 'round', 'line-join': 'round' },
        paint: {
          'line-color': brunnel === 'bridge' ? '#555555' : r[2],
          'line-width': zoomed([10, w[0] + 0.6, 13, w[1] + 1, 16, w[2] + 2, 20, w[3] + 4]),
          'line-dasharray': brunnel === 'tunnel' ? [1, 1] : [1, 0],
          'line-opacity': brunnel === 'tunnel' ? 0.6 : 1
        }
      });
    });
    rev.forEach(function (r) {
      var w = r[3];
      out.push({
        id: 'road-' + (brunnel || 'ground') + '-' + r[0], type: 'line', source: 'ogm', 'source-layer': 'road',
        filter: ['all', ['==', ['get', 'class'], r[0]], filterBrunnel],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': brunnel === 'tunnel' ? '#f3f3f3' : r[1],
          'line-width': zoomed([10, w[0], 13, w[1], 16, w[2], 20, w[3]])
        }
      });
    });
    return out;
  }

  // unchecked model data: outlines of areas and buildings, a glow along roads
  var REVIEW = '#d81bd0';
  function reviewLayers() {
    var hidden = { visibility: 'none' };
    var only = ['==', ['get', 'review'], 1];
    return ['landuse', 'water', 'building'].map(function (l) {
      return { id: 'review-' + l, type: 'line', source: 'ogm', 'source-layer': l, filter: only, layout: hidden,
        minzoom: l === 'building' ? 14 : 10,
        paint: { 'line-color': REVIEW, 'line-opacity': 0.8, 'line-width': zoomed([10, 0.6, 16, 1.5, 20, 3]) } };
    }).concat([{
      id: 'review-road', type: 'line', source: 'ogm', 'source-layer': 'road', filter: only,
      layout: { visibility: 'none', 'line-cap': 'round', 'line-join': 'round' },
      paint: { 'line-color': REVIEW, 'line-opacity': 0.45, 'line-width': zoomed([10, 2, 13, 4, 16, 9, 20, 26]) }
    }]);
  }

  function style(origin) {
    var landuse = [
      ['residential', '#e0dfdf'], ['commercial', '#f2dad9'], ['industrial', '#ebdbe8'], ['military', '#f3e3dd'],
      ['farmland', '#eef0d5'], ['grass', '#cdebb0'], ['scrub', '#c8d7ab'], ['wood', '#add19e'], ['wetland', '#d6e8d0'],
      ['park', '#c8facc'], ['golf', '#def6c0'], ['pitch', '#aae0cb'], ['cemetery', '#aacbaf'], ['sand', '#f5e9c6'],
      ['rock', '#eee5dc'], ['airport', '#e9e7e2'], ['parking', '#eeeeee'], ['pedestrian', '#dddde8'],
      ['school', '#ffffe5'], ['hospital', '#ffffe5']
    ];
    var color = ['match', ['get', 'class']];
    landuse.forEach(function (l) { color.push(l[0], l[1]); });
    color.push('#e8e4dc');
    return {
      version: 8,
      glyphs: 'https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf',
      sources: {
        ogm: { type: 'vector', tiles: [origin + '/vt/{z}/{x}/{y}.pbf'], minzoom: 10, maxzoom: 16,
          attribution: '© <a href="/copyright">OpenGTAMap contributors</a> (ODbL)' },
        // heights from GTADB's elevation grid, refined to 2 m (ml/height_publish.py)
        dem: { type: 'raster-dem', tiles: [origin + '/dem/{z}/{x}/{y}.png'], encoding: 'mapbox', tileSize: 256,
          minzoom: 10, maxzoom: 15, bounds: [-0.0967, -0.0828, 0.0368, 0.0967],
          attribution: 'Relief and depth: elevation grid of <a href="https://map.gtadb.org">GTADB</a>, Yanis GTA VI Community Map' },
        gtadb: { type: 'raster', tiles: [origin + '/tiles/{z}/{x}/{y}.jpg'], tileSize: 256, minzoom: 11, maxzoom: 18,
          attribution: 'Official map: GTA VI Map Tiles (CC BY 4.0) — <a href="https://map.gtadb.org">map.gtadb.org</a>' }
      },
      layers: [
        { id: 'sea', type: 'background', paint: { 'background-color': '#aad3df' } },
        // the sea floor: deeper is darker
        { id: 'depth', type: 'fill', source: 'ogm', 'source-layer': 'depth',
          paint: { 'fill-color': ['step', ['get', 'depth'], '#aad3df', 2, '#a2cddb', 5, '#97c5d6', 10, '#8bbcd0', 20, '#7cb0c8', 50, '#6aa1bd', 100, '#5891b2'] } },
        { id: 'land', type: 'fill', source: 'ogm', 'source-layer': 'land', paint: { 'fill-color': '#f2efe9' } },
        { id: 'landuse', type: 'fill', source: 'ogm', 'source-layer': 'landuse', paint: { 'fill-color': color } },
        { id: 'hillshade', type: 'hillshade', source: 'dem', minzoom: 10,
          paint: { 'hillshade-exaggeration': 0.35, 'hillshade-shadow-color': '#4a5a48', 'hillshade-highlight-color': '#ffffff',
            'hillshade-accent-color': '#5a6a58', 'hillshade-illumination-direction': 315 } },
        { id: 'contour', type: 'line', source: 'ogm', 'source-layer': 'contour',
          paint: { 'line-color': '#a8885e', 'line-opacity': ['case', ['has', 'index'], 0.55, 0.3],
            'line-width': ['interpolate', ['linear'], ['zoom'], 12, ['case', ['has', 'index'], 0.6, 0.3], 18, ['case', ['has', 'index'], 1.6, 1]] } },
        { id: 'water', type: 'fill', source: 'ogm', 'source-layer': 'water', paint: { 'fill-color': '#aad3df' } },
        { id: 'waterway', type: 'line', source: 'ogm', 'source-layer': 'waterway',
          paint: { 'line-color': '#aad3df', 'line-width': zoomed([10, 0.8, 16, 3, 20, 10]) } },
        { id: 'aeroway', type: 'line', source: 'ogm', 'source-layer': 'aeroway',
          paint: { 'line-color': '#bbbbcc', 'line-width': zoomed([12, ['match', ['get', 'class'], 'runway', 3, 1], 16, ['match', ['get', 'class'], 'runway', 30, 10], 20, ['match', ['get', 'class'], 'runway', 120, 40]]) } },
        { id: 'building', type: 'fill', source: 'ogm', 'source-layer': 'building', minzoom: 14,
          paint: { 'fill-color': '#d9d0c9', 'fill-outline-color': '#b9a99c', 'fill-opacity': ['interpolate', ['linear'], ['zoom'], 14, 0.4, 16, 1] } }
      ]
        .concat(roadLayers('tunnel'))
        .concat([
          { id: 'path', type: 'line', source: 'ogm', 'source-layer': 'road', filter: ['==', ['get', 'class'], 'path'],
            paint: { 'line-color': '#fa8072', 'line-width': zoomed([14, 0.8, 18, 2]), 'line-dasharray': [2, 1.5] } },
          { id: 'track', type: 'line', source: 'ogm', 'source-layer': 'road', filter: ['==', ['get', 'class'], 'track'],
            paint: { 'line-color': '#996600', 'line-width': zoomed([14, 0.8, 18, 2.5]), 'line-dasharray': [3, 2] } }
        ])
        .concat(roadLayers(null))
        .concat([
          { id: 'rail', type: 'line', source: 'ogm', 'source-layer': 'rail',
            paint: { 'line-color': '#707070', 'line-width': zoomed([11, 1, 16, 3, 20, 6]) } },
          { id: 'rail-dash', type: 'line', source: 'ogm', 'source-layer': 'rail', minzoom: 13,
            paint: { 'line-color': '#ffffff', 'line-width': zoomed([13, 0.5, 16, 1.5, 20, 3]), 'line-dasharray': [3, 3] } }
        ])
        .concat(roadLayers('bridge'))
        .concat(reviewLayers())
        .concat([
          // in 3D (the 3D button), buildings rise from zoom 15.5: their height, or a standard height by kind and size
          { id: 'building-3d', type: 'fill-extrusion', source: 'ogm', 'source-layer': 'building', minzoom: 15, layout: { visibility: 'none' },
          paint: { 'fill-extrusion-color': ['case', ['has', 'estimated'], '#d9d0c9', '#cfc3b8'],
            'fill-extrusion-height': ['interpolate', ['linear'], ['zoom'], 15, 0, 16, ['coalesce', ['get', 'render_height'], 8]],
            'fill-extrusion-base': ['coalesce', ['get', 'render_min_height'], 0], 'fill-extrusion-opacity': 0.92 } },
          { id: 'boundary', type: 'line', source: 'ogm', 'source-layer': 'boundary',
            paint: { 'line-color': '#9e7cb5', 'line-width': 1.5, 'line-dasharray': [4, 2] } },
          { id: 'gtadb', type: 'raster', source: 'gtadb', layout: { visibility: 'none' } },
          { id: 'road-label', type: 'symbol', source: 'ogm', 'source-layer': 'road', minzoom: 14,
            filter: ['has', 'name'],
            layout: { 'symbol-placement': 'line', 'text-field': ['get', 'name'], 'text-font': FONT, 'text-size': zoomed([14, 10, 18, 14]) },
            paint: { 'text-color': '#333333', 'text-halo-color': '#ffffff', 'text-halo-width': 1.5 } },
          // route numbers ("I 97", "US 1;SR 5"): in the colour of their shield, upright, along the road
          { id: 'road-ref', type: 'symbol', source: 'ogm', 'source-layer': 'road', minzoom: 11, filter: ['has', 'ref'],
            layout: { 'symbol-placement': 'line', 'symbol-spacing': 350, 'text-rotation-alignment': 'viewport', 'text-pitch-alignment': 'viewport',
              'text-field': ['get', 'ref'], 'text-font': FONT, 'text-size': 11, 'text-letter-spacing': 0.03 },
            paint: { 'text-color': '#ffffff', 'text-halo-width': 3,
              'text-halo-color': ['match', ['slice', ['get', 'ref'], 0, 2], 'I ', '#1f4e9c', 'US', '#333333', 'CR', '#2a5d8f', '#6b6b6b'] } },
          { id: 'water-label', type: 'symbol', source: 'ogm', 'source-layer': 'waterway', minzoom: 13, filter: ['has', 'name'],
            layout: { 'symbol-placement': 'line', 'text-field': ['get', 'name'], 'text-font': FONT, 'text-size': 12 },
            paint: { 'text-color': '#2a6f97', 'text-halo-color': '#ffffff', 'text-halo-width': 1 } },
          { id: 'contour-label', type: 'symbol', source: 'ogm', 'source-layer': 'contour', minzoom: 14, filter: ['has', 'index'],
            layout: { 'symbol-placement': 'line', 'text-field': ['concat', ['to-string', ['get', 'ele']], ' m'], 'text-font': FONT,
              'text-size': 10, 'symbol-spacing': 400 },
            paint: { 'text-color': '#8a6a40', 'text-halo-color': '#f2efe9', 'text-halo-width': 1.5 } },
          { id: 'poi', type: 'circle', source: 'ogm', 'source-layer': 'poi', minzoom: 15, filter: ['!', ['has', 'area']],
            paint: { 'circle-radius': 4, 'circle-color': '#8a5a2b', 'circle-stroke-color': '#ffffff', 'circle-stroke-width': 1.5 } },
          { id: 'poi-label', type: 'symbol', source: 'ogm', 'source-layer': 'poi', minzoom: 15, filter: ['has', 'name'],
            layout: { 'text-field': ['get', 'name'], 'text-font': FONT, 'text-size': 12, 'text-offset': [0, 1.1], 'text-anchor': 'top' },
            paint: { 'text-color': '#6b4a26', 'text-halo-color': '#ffffff', 'text-halo-width': 1.5 } },
          // summits: a small triangle, the name and the height
          { id: 'peak', type: 'symbol', source: 'ogm', 'source-layer': 'peak', minzoom: 12,
            layout: { 'text-field': ['concat', '▲ ', ['get', 'name'], ['case', ['has', 'ele'], ['concat', '\n', ['to-string', ['get', 'ele']], ' m'], '']],
              'text-font': FONT, 'text-size': zoomed([12, 11, 16, 13]), 'text-anchor': 'top', 'text-offset': [0, -0.4] },
            paint: { 'text-color': '#6b4a26', 'text-halo-color': '#ffffff', 'text-halo-width': 1.5 } },
          // counties and the state only in the overview, in grey; the places by rank, larger ones first
          { id: 'region-label', type: 'symbol', source: 'ogm', 'source-layer': 'place', maxzoom: 12,
            filter: ['in', ['get', 'class'], ['literal', ['county', 'state']]],
            layout: { 'text-field': ['get', 'name'], 'text-font': FONT_BOLD, 'symbol-sort-key': ['get', 'rank'],
              'text-size': ['match', ['get', 'class'], 'state', 20, 14], 'text-transform': 'uppercase', 'text-letter-spacing': 0.15 },
            paint: { 'text-color': '#8a7f8f', 'text-halo-color': '#ffffff', 'text-halo-width': 1.5 } },
          { id: 'place-label', type: 'symbol', source: 'ogm', 'source-layer': 'place',
            filter: ['!', ['in', ['get', 'class'], ['literal', ['county', 'state']]]],
            layout: { 'symbol-sort-key': ['get', 'rank'], 'text-field': ['get', 'name'], 'text-font': FONT_BOLD,
              'text-size': ['match', ['get', 'rank'], 0, 22, 1, 20, 2, 17, 3, 15, 4, 14, 13],
              'text-transform': ['case', ['<=', ['get', 'rank'], 2], 'uppercase', 'none'], 'text-letter-spacing': 0.05 },
            paint: { 'text-color': '#222222', 'text-halo-color': '#ffffff', 'text-halo-width': 2 } }
        ])
    };
  }

  function init() {
    var el = document.getElementById('map');
    if (!el || !window.maplibregl) return;
    var view = el.getAttribute('data-view');
    var bbox = el.getAttribute('data-bbox');
    var geom = el.getAttribute('data-geom');
    var center = [-0.00572, -0.00135], zoom = 14;
    if (view) {
      var v = view.split('/').map(Number); center = [v[2], v[1]]; zoom = v[0] - 1;
      try {
        var saved = JSON.parse(localStorage.getItem('ogm-view'));
        if (saved) { center = [saved[2], saved[1]]; zoom = saved[0]; }
      } catch (e) { /* none */ }
    }
    var map = new maplibregl.Map({
      container: el, style: style(window.location.origin), center: center, zoom: zoom,
      minZoom: 10, maxZoom: 20, maxPitch: 70, attributionControl: { compact: false }, dragRotate: false, pitchWithRotate: false,
      hash: view ? 'map' : false              // the home page keeps its place in the address, as on openstreetmap.org
    });
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');
    map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-left');

    // the official map, for comparison
    var toggle = document.createElement('button');
    toggle.type = 'button'; toggle.className = 'map-toggle'; toggle.textContent = 'Official map';
    toggle.title = 'Show the official GTA VI map (GTADB) instead of OpenGTAMap';
    el.appendChild(toggle);
    toggle.addEventListener('click', function () {
      var on = map.getLayoutProperty('gtadb', 'visibility') !== 'visible';
      map.setLayoutProperty('gtadb', 'visibility', on ? 'visible' : 'none');
      toggle.classList.toggle('on', on);
      toggle.textContent = on ? 'OpenGTAMap' : 'Official map';
    });

    // what the models drew and nobody has checked yet
    var review = document.createElement('button');
    review.type = 'button'; review.className = 'map-toggle map-toggle-review'; review.textContent = 'Unchecked';
    review.title = 'Outline the roads, areas and buildings the OpenGTAMap models drew that no mapper has checked yet';
    el.appendChild(review);
    var reviewOn = false;
    function showReview(on) {
      reviewOn = on;
      ['review-landuse', 'review-water', 'review-building', 'review-road'].forEach(function (id) {
        if (map.getLayer(id)) map.setLayoutProperty(id, 'visibility', on ? 'visible' : 'none');
      });
      review.classList.toggle('on', on);
      try { localStorage.setItem('ogm-review', on ? '1' : '0'); } catch (e) { /* private mode */ }
      if (on) {
        fetch('/review/count').then(function (r) { return r.json(); }).then(function (c) {
          review.textContent = 'Unchecked: ' + c.total.toLocaleString('en');
        }).catch(function () { /* the count is only a hint */ });
      } else review.textContent = 'Unchecked';
    }
    review.addEventListener('click', function () { showReview(!reviewOn); });

    // 3D: tilt the map and raise the buildings; right-drag (or two fingers) turns and tilts it then
    var threeD = document.createElement('button');
    threeD.type = 'button'; threeD.className = 'map-toggle map-toggle-3d'; threeD.textContent = '3D';
    threeD.title = 'Tilt the map and show buildings in 3D (heights are standard heights until mappers add real ones)';
    el.appendChild(threeD);
    function show3D(on) {
      if (map.getLayer('building-3d')) map.setLayoutProperty('building-3d', 'visibility', on ? 'visible' : 'none');
      threeD.classList.toggle('on', on);
      if (on) {
        map.dragRotate.enable(); map.touchZoomRotate.enableRotation(); map.touchPitch.enable();
        map.easeTo({ pitch: 55, zoom: Math.max(map.getZoom(), 16), duration: 800 });
      } else {
        map.dragRotate.disable(); map.touchZoomRotate.disableRotation();
        map.easeTo({ pitch: 0, bearing: 0, duration: 600 });
      }
      try { localStorage.setItem('ogm-3d', on ? '1' : '0'); } catch (e) { /* private mode */ }
    }
    threeD.addEventListener('click', function () { show3D(!threeD.classList.contains('on')); });

    map.on('load', function () {
      try { if (localStorage.getItem('ogm-review') === '1') showReview(true); } catch (e) { /* private mode */ }
      try { if (localStorage.getItem('ogm-3d') === '1') show3D(true); } catch (e) { /* private mode */ }
      var focus = null;
      if (geom && geom !== 'null') focus = { type: 'Feature', properties: {}, geometry: JSON.parse(geom) };
      else if (bbox && bbox !== 'null') {
        var c = JSON.parse(bbox);
        focus = { type: 'Feature', properties: {}, geometry: { type: 'Polygon', coordinates: [[[c[1], c[0]], [c[3], c[0]], [c[3], c[2]], [c[1], c[2]], [c[1], c[0]]]] } };
      }
      if (!focus) return;
      map.addSource('focus', { type: 'geojson', data: focus });
      map.addLayer({ id: 'focus-fill', type: 'fill', source: 'focus', filter: ['==', ['geometry-type'], 'Polygon'], paint: { 'fill-color': '#ff3b6b', 'fill-opacity': 0.12 } });
      map.addLayer({ id: 'focus-line', type: 'line', source: 'focus', filter: ['!=', ['geometry-type'], 'Point'], paint: { 'line-color': '#ff3b6b', 'line-width': 4 } });
      map.addLayer({ id: 'focus-point', type: 'circle', source: 'focus', filter: ['==', ['geometry-type'], 'Point'], paint: { 'circle-radius': 8, 'circle-color': 'rgba(255,59,107,0.25)', 'circle-stroke-color': '#ff3b6b', 'circle-stroke-width': 3 } });
      var b = new maplibregl.LngLatBounds();
      (function walk(x) { if (typeof x[0] === 'number') b.extend(x); else x.forEach(walk); })(focus.geometry.coordinates);
      map.fitBounds(b, { padding: 40, maxZoom: 17, duration: 0 });
    });

    // keep the Edit links at this place (iD counts zoom levels of 256 px tiles: one more)
    function sync() {
      var c = map.getCenter(), z = Math.max(16, Math.round(map.getZoom() + 1));
      var hash = '#map=' + z + '.00/' + c.lat.toFixed(5) + '/' + c.lng.toFixed(5);
      ['edit-here', 'nav-edit'].forEach(function (id) {
        var a = document.getElementById(id);
        if (a) a.href = '/edit' + hash;
      });
      if (view) {
        try { localStorage.setItem('ogm-view', JSON.stringify([map.getZoom(), c.lat, c.lng])); } catch (e) { /* private mode */ }
      }
    }
    map.on('moveend', sync);
    sync();
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
