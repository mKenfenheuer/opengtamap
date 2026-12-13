#!/bin/sh
# Fetches the iD editor, polygon-clipping, aes-js, Leaflet and MapLibre into build/id,
# where osm/server.py serves them from. All come from the npm registry;
# iD is ISC-licensed, polygon-clipping and aes-js MIT, Leaflet BSD 2-Clause, MapLibre BSD 3-Clause.
set -eu
ID_VERSION=2.42.3
PC_VERSION=0.15.7
AES_VERSION=3.1.2
LEAFLET_VERSION=1.9.4
MAPLIBRE_VERSION=5.24.1
# iD's data, served by the site instead of from a CDN (the versions iD $ID_VERSION asks for)
SCHEMA_VERSION=7.4.0
OCI_VERSION=6.2.1
WMF_VERSION=0.2.0
DIR="$(cd "$(dirname "$0")/.." && pwd)/build/id"
mkdir -p "$DIR/pc"
cd "$DIR"
curl -sSL "https://registry.npmjs.org/@openstreetmap/id/-/id-$ID_VERSION.tgz" -o id.tgz
tar xzf id.tgz && rm id.tgz
cd pc
curl -sSL "https://registry.npmjs.org/polygon-clipping/-/polygon-clipping-$PC_VERSION.tgz" -o pc.tgz
tar xzf pc.tgz && rm pc.tgz
# aes-js (MIT): AES-CTR for browsers that withhold crypto.subtle on plain HTTP
mkdir -p "$DIR/aes" && cd "$DIR/aes"
curl -sSL "https://registry.npmjs.org/aes-js/-/aes-js-$AES_VERSION.tgz" -o aes.tgz
tar xzf aes.tgz && rm aes.tgz
# Leaflet (BSD 2-Clause): the maps on the website pages
mkdir -p "$DIR/leaflet" && cd "$DIR/leaflet"
curl -sSL "https://registry.npmjs.org/leaflet/-/leaflet-$LEAFLET_VERSION.tgz" -o leaflet.tgz
tar xzf leaflet.tgz && rm leaflet.tgz
# MapLibre GL JS (BSD 3-Clause): the map on the website, from OpenGTAMap's vector tiles
mkdir -p "$DIR/maplibre" && cd "$DIR/maplibre"
curl -sSL "https://registry.npmjs.org/maplibre-gl/-/maplibre-gl-$MAPLIBRE_VERSION.tgz" -o maplibre.tgz
tar xzf maplibre.tgz && rm maplibre.tgz
# iD's tag presets and fields (ISC), the OSM community index (ISC) and the Wikipedia site list (MIT), which iD
# would load from cdn.jsdelivr.net: inside iD's dist, English only (the editor runs in English)
EXT="$DIR/package/dist/ext"
mkdir -p "$EXT/schema" "$EXT/oci" "$EXT/wmf" && cd "$EXT"
curl -sSL "https://registry.npmjs.org/@openstreetmap/id-tagging-schema/-/id-tagging-schema-$SCHEMA_VERSION.tgz" | tar xz -C schema --strip-components=1 \
  package/package.json package/dist/presets.min.json package/dist/fields.min.json package/dist/preset_categories.min.json \
  package/dist/preset_defaults.min.json package/dist/deprecated.min.json package/dist/discarded.min.json \
  package/dist/translations/index.min.json package/dist/translations/en.min.json
curl -sSL "https://registry.npmjs.org/osm-community-index/-/osm-community-index-$OCI_VERSION.tgz" | tar xz -C oci --strip-components=1 \
  package/dist/json/defaults.min.json package/dist/json/featureCollection.min.json package/dist/json/resources.min.json
curl -sSL "https://registry.npmjs.org/wmf-sitematrix/-/wmf-sitematrix-$WMF_VERSION.tgz" | tar xz -C wmf --strip-components=1 package/data/wikipedia.min.json
[ -s schema/dist/presets.min.json ] && [ -s oci/dist/json/resources.min.json ] && [ -s wmf/data/wikipedia.min.json ] || { echo "iD data missing" >&2; exit 1; }
# the map's fonts (Noto Sans, SIL Open Font License), as glyph ranges for MapLibre: served by
# the site itself, so that looking at the map sends no request to a third party
mkdir -p "$DIR/fonts" && cd "$DIR/fonts"
: > urls.txt
for font in "Noto Sans Regular" "Noto Sans Bold"; do
  mkdir -p "$font"
  enc=$(printf '%s' "$font" | sed 's/ /%20/g')
  i=0
  while [ $i -lt 48 ]; do            # U+0000 to U+2FFF: Latin, Greek, Cyrillic, punctuation, symbols
    r="$((i * 256))-$((i * 256 + 255))"
    printf 'url = "https://demotiles.maplibre.org/font/%s/%s.pbf"\noutput = "%s/%s.pbf"\n' "$enc" "$r" "$font" "$r" >> urls.txt
    i=$((i + 1))
  done
done
curl -sS -Z --parallel-max 16 --fail-with-body -K urls.txt || true
find . -name '*.pbf' -size -100c -delete; rm -f urls.txt
[ "$(find . -name '*.pbf' | wc -l)" -ge 80 ] || { echo "map fonts missing" >&2; exit 1; }
echo "iD $ID_VERSION, polygon-clipping $PC_VERSION, aes-js $AES_VERSION, Leaflet $LEAFLET_VERSION and MapLibre $MAPLIBRE_VERSION in $DIR"
