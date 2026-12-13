# OpenGTAMap: the website, the iD editor and the OSM API in one small image.
# The database is PostgreSQL, a container of its own; the map tiles, the
# export and the tile cache are mounted at /data (see docker-compose.yml).

FROM python:3.13-slim AS vendor
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY osm/fetch_id.sh osm/
# iD, polygon-clipping, aes-js and Leaflet from the npm registry; of iD only
# its built files are kept
RUN sh osm/fetch_id.sh \
    && find build/id/package -mindepth 1 -maxdepth 1 ! -name dist -exec rm -rf {} + \
    && rm -f build/id/package/dist/*.map build/id/package/dist/iD.js \
    && find build/id/maplibre/package -mindepth 1 -maxdepth 1 ! -name dist -exec rm -rf {} + \
    && rm -f build/id/maplibre/package/dist/*.map build/id/maplibre/package/dist/*-dev.js

FROM python:3.13-slim
# OpenCV enlarges the background tiles beyond zoom 18; mapbox-vector-tile (with
# Shapely) encodes the map's own vector tiles; psycopg talks to PostgreSQL
RUN pip install --no-cache-dir opencv-python-headless==4.14.0.94 mapbox-vector-tile==2.2.0 \
    "psycopg[binary]==3.3.10" psycopg-pool==3.3.4
WORKDIR /app
COPY --from=vendor /app/build/id /app/build/id
COPY osm /app/osm
COPY data /app/data

ENV OGM_DATA=/data \
    OGM_TILES=/data/gtadb-tiles \
    OGM_PORT=8800 \
    PYTHONUNBUFFERED=1

EXPOSE 8800
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/healthz', timeout=4)"

CMD ["python", "-I", "osm/server.py"]
