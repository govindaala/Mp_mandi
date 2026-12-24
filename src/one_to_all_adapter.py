"""Retired adapter placeholder.

One-to-All depended on WAN 2.1 and is not part of the selected MP Mandi
pipeline. Keep this module import-safe so stale callers fail before downloading
or importing any model code.
"""


def validate_inputs(*args, **kwargs):
    raise RuntimeError(
        "One-to-All is retired. WAN 2.1/WAN 2.2 are not permitted in the selected pipeline; "
        "use the pinned MimicMotion candidate only after all preflight gates pass."
    )


def build_pipeline(*args, **kwargs):
    raise RuntimeError("One-to-All adapter has been retired; no model weights will be loaded.")
