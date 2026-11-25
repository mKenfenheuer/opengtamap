# Reading the map with a model

The roads traced by `tools/` from the GTA map are not good enough, and fixing
them by rules did not work. So a vision-language model learns to read the
road network off the map instead, from OpenStreetMap data drawn in the GTA
map's style: Leonida is modelled on Florida, so Miami's streets, interchanges
and canals are the closest real thing there is.

1. `osm_extract.py` pulls roads, railways, buildings, water, green, sand and
   coastline out of an OSM extract (Geofabrik's Florida) into local metres.
2. `make_tiles.py` draws 256 x 256 m tiles at 0.5 m per pixel (the scale of
   GTADB level 6) in the GTA style, and writes the road network each tile
   shows as its answer: `{"roads": [{"c": class, "p": [[x, y], ...]}]}`.
   "OpenGTAMap") as an image dataset and a chat dataset whose user turns show
   the tile, and Qwen3-VL-8B is fine-tuned on them (LoRA, 4-bit) on the RTX 3090.
4. `infer.py tiles` asks the trained model about every tile of the GTA map;
   `infer.py merge` joins the answers into one network.

```sh
python ml/osm_extract.py source/osm/florida-latest.osm.pbf build/ml/miami.pkl --bbox=-80.50,25.40,-80.05,26.40
python ml/make_tiles.py build/ml/miami.pkl build/ml/tiles --count 6000
python ml/infer.py tiles --model <run id> --area=-1500,-1500,2000,1500
python ml/infer.py merge --area=-1500,-1500,2000,1500
```

OpenStreetMap data © OpenStreetMap contributors, ODbL; it is used to train the
model and is not copied into the map.
