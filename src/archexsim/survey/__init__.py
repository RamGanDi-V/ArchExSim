"""Expert survey: condition-aware 2AFC judgments (spec: survey design doc §4.1).

Screen: [candidate A | reference | candidate B] with three condition sentences
as rows; each row asks which candidate is more similar to the reference in that
aspect: A, B, or "can't tell". One block (practice 2 + 46 screens) per session.

Self-hosted on an EU server (e.g. LRZ Compute Cloud). Never stores IP addresses,
user-agent strings, names, e-mails or free text. ``expected`` answers stay on
the server.

Run:  python -m archexsim.survey.serve --config survey/config.json
"""
