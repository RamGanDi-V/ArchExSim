"""ArchSim: condition-aware building facade similarity.

The package is split so the public demo can reuse the same parts as the
evaluation-set workbench:

- ``archexsim.editors``: image editing backends (API or open-weight), one interface.
- ``archexsim.scorers``: similarity scorers ``score(a, b, condition)``, one interface.
- ``archexsim.pairs``: the pair metadata record and its jsonl store.
- ``archexsim.anchors``: anchor images with source and license.
"""

__version__ = "0.1.0"
