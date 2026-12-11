# Look-alike feature sets v1 (2026-12-11)

Real photos from PD12M (CC0 / public-domain mark, originals on Wikimedia Commons); images are not
in the repo, `manifest.csv` gives their URLs and licences. Built in the ArchSim "Figure 1" work:

- queries: photos that show the feature, from a random 400-photo sample of 2,563 exterior photos
- cand: per query, the union of its DINOv2 top-15 and CLIP B/32 top-15 neighbours (look-alikes)
- labels: "1" shares the feature, "0" does not (uncertain ones left out). **One labeller (Claude),
  not yet checked by a person.**

Files: `set_F1.json` (upper mass visually separated from the lower mass), `set_F2.json` (ribbon
windows). Reference: DINOv2 / CLIP B/32 AUC within candidates F1 0.52 / 0.51, F2 0.44 / 0.46.
Used by `python -m archexsim.adapt.featset`. Candidates were chosen with DINOv2 and CLIP, so those
two methods are compared on a range-restricted pool.
