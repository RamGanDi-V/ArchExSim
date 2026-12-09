# Expert survey (2AFC, condition-aware)

Implements §4.1 of the survey design document: information and consent →
optional background questions → 2 practice screens → 46 screens per block
(40 triplets + 3 sentinels + 3 repeats) → thank-you page with completion code.

Each screen: **[A | reference | B]**, three condition sentences as rows, each
answered with **A / B / Can't tell**; *Next* only when all rows are answered;
no back; click to enlarge all three images.

> Status: demo. No real data collection is planned at the moment. Before any
> real use: ethics approval, final consent text, EU hosting, HTTPS.

## Try the demo (one command)

```bash
pip install -e '.[survey]'
python -m archexsim.survey.demo          # builds ./survey_demo and serves http://127.0.0.1:8000
```

The demo uses synthetic facade drawings and a short block (8 triplets + 3
sentinels + 3 repeats). To see results:
`ARCHEXSIM_SURVEY_ADMIN_PASSWORD=... python -m archexsim.survey.demo` then open
`/admin/status`, `/admin/judgments.csv`, `/admin/sessions.csv` (user `admin`).
To start over, delete `survey_demo/responses/` and clear the site's local storage.

### Offline single-file demo (shareable)

`docs/survey_demo.html` is the same demo as one HTML file with the images
embedded: no server, nothing is sent, answers are forgotten when the page is
closed. Rebuild it with `python -m archexsim.survey.static_demo --out docs/survey_demo.html`.

## Real setup

```
survey/
  config.json        (from config.example.json)
  consent.md         approved information text (version it via consent_version)
  practice.json      {"items": [... type "practice" ...]}
  blocks/B1.json ... one file per block (format: src/archexsim/survey/blocks.py)
  images/            WebP, long side 1024 px, metadata stripped:
                     python -m archexsim.survey.prepare_images RAW_DIR survey/images
```

```bash
python -m archexsim.survey.export --config survey/config.json validate      # check blocks + images
python -m archexsim.survey.serve  --config survey/config.json --port 8000   # behind an HTTPS proxy
python -m archexsim.survey.export --config survey/config.json backup --out backups/   # daily (cron)
python -m archexsim.survey.export --config survey/config.json export --out exports/
```

## What is stored (and not)

- sessions: random session id, block id/version, seed, consent, consent
  version, role and experience band (or empty), start/end time rounded to the
  minute, completed, window-size bucket.
- judgments: session id, screen order, item id, type, condition id, row
  position, left/right placement, choice as candidate index (0/1) or
  `cant_tell`, time on screen.
- Not stored: IP address (access logs are off), user agent, cookies, names,
  e-mail, free text. `expected` answers never leave the server; image URLs do
  not reveal file names or which candidate is which.

Block assignment: the block with the fewest completed sessions first.
Randomization per session (seeded by the session id, seed stored): screen
order, left/right placement, row order; repeats at least 15 screens after the
original with sides swapped.

`sessions.csv` adds quality flags: sentinel screens failed (exclude if > 0),
screens under 3 s (flag if >= 10), repeat agreement (report only).
