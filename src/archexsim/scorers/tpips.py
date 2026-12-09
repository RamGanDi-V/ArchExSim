"""TPIPS adapter (optional, NOT bundled).

TPIPS code is under the Adobe Research License (non-commercial research only,
derivatives included), so this repository does not vendor or modify it. Install
it yourself from the authors' release and point ``ARCHEXSIM_TPIPS_IMPORT`` at a
callable ``f(a: PIL.Image, b: PIL.Image, condition: str) -> float``
(e.g. ``my_tpips_wrapper:score``). Do not enable it in a public hosted demo
before checking its license terms.
"""

from __future__ import annotations

import importlib
import os

from .base import ScoreResult, Scorer


class TpipsScorer(Scorer):
    name = "tpips"
    license_note = "Adobe Research License (non-commercial). External install only."

    def _fn(self):
        spec = os.environ.get("ARCHEXSIM_TPIPS_IMPORT", "")
        if ":" not in spec:
            return None
        mod, attr = spec.split(":", 1)
        return getattr(importlib.import_module(mod), attr)

    def available(self):
        try:
            fn = self._fn()
        except Exception as e:  # noqa: BLE001
            return False, f"TPIPS import failed: {e}"
        if fn is None:
            return False, "Not installed. Set ARCHEXSIM_TPIPS_IMPORT=module:function (see docs)."
        return True, ""

    def score(self, a, b, condition=None):
        fn = self._fn()
        if fn is None:
            raise RuntimeError("TPIPS is not configured")
        return ScoreResult(self.name, float(fn(a, b, condition or "")), uses_condition=True)
