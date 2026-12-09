# Expert survey (2AFC)

Self-hosted survey for condition-aware similarity judgments: reference + A/B +
condition sentence → "A", "B" or "cannot judge".

- Consent page (text from a markdown file, versioned with `consent_version`)
- Random anonymous participant ID; resume after reload; withdraw (deletes all rows)
- Least-answered items first, shuffled order, A/B sides randomized per trial
- Attention-check items (known answer) and repeated items with swapped sides (consistency)
- No IP, user agent or cookie stored; access logs off; image URLs hide file names and A/B identity
- SQLite on the server; CSV export via CLI or token-protected endpoint

## Run

```bash
pip install -e '.[survey]'
cp survey/config.example.json survey/config.json      # edit; put items.jsonl and images/ next to it
python -m archexsim.survey.serve --config survey/config.json --port 8000
# export
python -m archexsim.survey.export --config survey/config.json --out responses.csv
# or: ARCHEXSIM_SURVEY_ADMIN_TOKEN=... then GET /api/admin/export.csv?token=...
```

`items.jsonl` format is documented in `src/archexsim/survey/items.py`.
For hosting (e.g. an LRZ VM), put it behind HTTPS with a reverse proxy whose
access log does not record IP addresses. Survey images, items and responses are
git-ignored.

Before real participants: replace `consent.example.md` with the approved text,
and fix the study parameters (items per participant, attention/repeat counts)
according to the survey design document.
