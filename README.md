# OpenGTAMap

An open, community-edited map of Leonida, the state of GTA VI, at
**https://opengtamap.org**. It works like openstreetmap.org: people sign up,
edit the map in the browser with [iD](https://github.com/openstreetmap/iD),
and every change is kept with its author and its earlier versions. The data
is OpenStreetMap data (nodes, ways, relations, tags), so OSM tools read it.

The map started as a vectorisation of the official GTA VI map as published by
[GTADB](https://map.gtadb.org) (CC BY 4.0).

## Data and community

- **Download the map:** https://opengtamap.org/db/ (the whole map as OSM XML
  and GeoJSON, every changeset as osmChange, `index.json` for scripts), also
  on GitHub: https://github.com/mKenfenheuer/opengtamap-db. Map data under the
  ODbL 1.0, "© OpenGTAMap contributors".
- **Discord:** https://discord.gg/YQjquYuUHB
- **Bugs and ideas:** the issues of this repository.

## Layout

| Path | What |
| --- | --- |
| `osm/` | The site: website, iD editor, OSM API 0.6, accounts and history, the database export (`db_export.py`). See [osm/README.md](osm/README.md). |
| `ml/` | The models that read roads, buildings, areas, names and heights off the map. See [ml/README.md](ml/README.md). |
| `tools/` | The data pipeline: GTADB tiles → vector shapes → roads and buildings → OSM database |
| `data/crs.json` | The coordinate system (in-game metres as degrees around 0°/0°) |
| `Dockerfile`, `docker-compose.yml` | Image and service |
| `editor/`, `tools/poster_*.py`, `tools/autotrace.py`, `tools/clean_poster.py` | The earlier poster-tracing approach, kept for reference |
| `source/`, `build/` | Not in git: GTADB tiles, intermediate files, vendored libraries |

## Production

opengtamap.org runs the image from this repository behind a reverse proxy
and Cloudflare. Hosting, backups and deployment are run by the operator
and are not part of this repository. The database is exported every night
to https://opengtamap.org/db/ and https://github.com/mKenfenheuer/opengtamap-db.

## Development

```sh
osm/fetch_id.sh                     # iD, Leaflet and two small libraries into build/id
docker run -d --name ogm-db -e POSTGRES_USER=opengtamap -e POSTGRES_PASSWORD=dev \
  -e POSTGRES_DB=opengtamap -p 127.0.0.1:5432:5432 postgres:17
export OGM_DATABASE_URL=postgresql://opengtamap:dev@127.0.0.1:5432/opengtamap
python osm/pg_import.py path/to/leonida.db  # a SQLite map (merge_world.py or snapshot.py) into it
python osm/server.py --data build           # export, tile cache and terrain/ in build/
# or: docker compose build && OGM_IMAGE=opengtamap:local docker compose up
```

The database is PostgreSQL 17 (`osm/osmdb.py`). The server needs Python with
psycopg 3 and psycopg-pool, plus Shapely and mapbox-vector-tile for the map
tiles and OpenCV for background tiles beyond zoom 18. The scripts in `ml/`
read a SQLite copy of the map, which `python osm/snapshot.py leonida.db`
writes from the database (without e-mail addresses or passwords). The pipeline in `tools/` needs Python 3.13 with vtracer,
OpenCV, NumPy, SciPy, scikit-image, sknw, Shapely and NetworkX, and the GTADB
tiles in `source/gtadb` (`git sparse-checkout` of the GTADB repository, level
6 "day" tiles). Building the map from scratch:

```sh
python tools/gtadb_tiles.py                 # background tiles -> build/gtadb-tiles
python tools/build_world.py --workers 6     # vectorise every 512 m square, about an hour
python tools/merge_world.py --db new.db     # squares -> OSM database (SQLite)
python osm/pg_import.py new.db              # into an empty PostgreSQL database
python tools/coastline.py                   # coastline ways -> build/coastline.osc
python osm/admin.py apply build/coastline.osc --user "OpenGTAMap import" --comment "Coastline"
```

Never replace the production database with a fresh build: it holds everyone's
edits and history.

## Licences

- Code: GNU General Public License, version 2 ([LICENSE](LICENSE)), like the
  openstreetmap.org website.
- Map data: Open Database License 1.0 ([DATA_LICENSE.md](DATA_LICENSE.md)),
  like OpenStreetMap. Attribution: "© OpenGTAMap contributors".
- Background tiles and the original vectorisation source: GTA VI Map Tiles
  (CC BY 4.0) — https://map.gtadb.org.
- iD (ISC), MapLibre GL JS (BSD 3-Clause), Leaflet (BSD 2-Clause),
  polygon-clipping and aes-js (MIT) are fetched at build time and keep their
  own licences.

Grand Theft Auto and Leonida are trademarks of Take-Two Interactive and
Rockstar Games. OpenGTAMap is a fan project and not affiliated with them.
