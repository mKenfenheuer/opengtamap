// Maps on the website pages: the official map as background, plus whatever
// the page shows (a changeset's extent, an element's geometry). On the home
// page, the "Edit" links follow the map.
(function () {
  'use strict';
  function init() {
    var el = document.getElementById('map');
    if (!el || !window.L) return;
    var map = L.map(el, { minZoom: 11, maxZoom: 20, zoomControl: true, attributionControl: true });
    L.tileLayer('/tiles/{z}/{x}/{y}.jpg', {
      minZoom: 11, maxZoom: 20, maxNativeZoom: 20,
      attribution: 'Data © <a href="/copyright">OpenGTAMap contributors</a> (ODbL) · Background: GTA VI Map Tiles (CC BY 4.0) — <a href="https://map.gtadb.org">map.gtadb.org</a>'
    }).addTo(map);
    map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');

    var view = el.getAttribute('data-view');
    var bbox = el.getAttribute('data-bbox');
    var geom = el.getAttribute('data-geom');
    var style = { color: '#ff3b6b', weight: 4, opacity: 0.9, fillOpacity: 0.15 };
    if (geom && geom !== 'null') {
      var layer = L.geoJSON(JSON.parse(geom), {
        style: style,
        pointToLayer: function (f, ll) { return L.circleMarker(ll, { radius: 8, color: '#ff3b6b', weight: 3 }); }
      }).addTo(map);
      var b = layer.getBounds();
      if (b.isValid()) map.fitBounds(b, { maxZoom: 18, padding: [30, 30] });
    } else if (bbox && bbox !== 'null') {
      var c = JSON.parse(bbox);
      var r = L.rectangle([[c[0], c[1]], [c[2], c[3]]], style).addTo(map);
      map.fitBounds(r.getBounds(), { maxZoom: 18, padding: [30, 30] });
    } else {
      var saved = null;
      try { saved = JSON.parse(localStorage.getItem('ogm-view')); } catch (e) { /* none */ }
      var v = (view || '15/0/0').split('/').map(Number);
      if (saved) map.setView([saved[1], saved[2]], saved[0]); else map.setView([v[1], v[2]], v[0]);
    }

    // keep the Edit links at this place
    function sync() {
      var c = map.getCenter(), z = Math.max(16, Math.round(map.getZoom()));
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
