// Reads every text label on the Leonida poster with Apple Vision, tile by tile.
//
//     swift tools/ocr.swift source/Leonida_Map_Poster_Printable.jpg > build/ocr.jsonl
//
// One JSON object per line: {"text", "conf", "x", "y", "w", "h"} in poster
// pixels, top-left origin. Tiles overlap by 300 px so every label lies whole
// inside at least one tile; the same label therefore often appears twice, and
// consumers deduplicate. Takes about a minute on an M-series Mac.
import Foundation
import Vision
import CoreGraphics
import ImageIO
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let src = CGImageSourceCreateWithURL(url as CFURL, nil)!
let img = CGImageSourceCreateImageAtIndex(src, 0, nil)!
let W = img.width, H = img.height, tile = 1600, overlap = 300
var y = 0
while y < H {
  var x = 0
  while x < W {
    let r = CGRect(x: x, y: y, width: min(tile, W - x), height: min(tile, H - y))
    let crop = img.cropping(to: r)!
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate; req.usesLanguageCorrection = false; req.minimumTextHeight = 0.006
    try? VNImageRequestHandler(cgImage: crop, options: [:]).perform([req])
    for o in req.results ?? [] {
      guard let c = o.topCandidates(1).first else { continue }
      let b = o.boundingBox  // normalised, origin bottom-left
      let px = Double(x) + b.minX * r.width, py = Double(y) + (1 - b.maxY) * r.height
      let d: [String: Any] = ["text": c.string, "conf": c.confidence, "x": px, "y": py, "w": b.width * r.width, "h": b.height * r.height]
      print(String(data: try! JSONSerialization.data(withJSONObject: d), encoding: .utf8)!)
    }
    x += tile - overlap
  }
  y += tile - overlap
}
