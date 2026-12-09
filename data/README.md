# data/

Nothing in this folder is committed except this file and `anchors.example.csv`.

Layout created by the workbench:

```
data/
  anchors/            anchor images (GLDv2 CC0 / CC BY, or your own photos)
  anchors.csv         one row per anchor: id, path, source_url, license, author, title, building_id
  edits/              edited and null-edited images, masks
  pairs.jsonl         one JSON record per (anchor, edit) pair
```

Only put images on screen in a public demo when their license is CC0, CC BY, or your own.
Images made with commercial APIs (e.g. Nano Banana via OpenRouter) are marked
`usage_restriction: "eval_only"` and must not be used as encoder training data.
