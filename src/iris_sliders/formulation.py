"""Archived gmix stamp helpers. The default trainer uses the shared joint2 profile.

The routed native-engine-v1, HNDL and scoped lines and the legacy fixture are
admitted only on core 317e0c1c, where ``winning_formulation()`` was the gmix
stamp. Core 0.17.0 moved ``winning_formulation()`` to joint2, so those
archived lines name their gmix stamp explicitly.
"""


def archived_stamp():
    """The gmix stamp of the archived routed Iris lines, on any core that can load them."""
    try:
        from particle_sliders.formulation import gmix_formulation
    except ImportError:  # core 317e0c1c predates gmix_formulation(); its winner is gmix
        from particle_sliders import winning_formulation as gmix_formulation
    return gmix_formulation()


def load_stamp(*, batch=None, g_lr=None):
    stamp = archived_stamp()
    declared = stamp.as_dict()
    if batch is not None:
        if batch < 1:
            raise ValueError("batch must be positive")
        declared["adv_batch"] = int(batch)
    if g_lr is not None:
        if g_lr <= 0:
            raise ValueError("generator learning rate must be positive")
        declared["g_lr"] = float(g_lr)
    stamp.require(declared)
    return stamp, declared


def record(stamp, declared):
    return {
        "architecture_id": stamp.architecture_id,
        "formulation_id": stamp.formulation_id,
        "provisional": bool(stamp.formulation_provisional),
        "declared": declared,
    }
