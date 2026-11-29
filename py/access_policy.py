"""Shared-server deployment switch for the MM Nodepack file access policy.

``shared_server()`` reports whether the operator declared this ComfyUI
instance as used by more than one principal. In that case the file access
policy in :mod:`py.common` applies to queued (node) operations as well as to
every route request: reads only from the approved ComfyUI input/output roots,
writes only under the output root.

The policy is opt-in: only the environment variable
``MM_NODEPACK_SHARED_SERVER`` set to ``1/true/yes/on`` (case-insensitive)
turns it on. A ``--listen`` address alone does not: ``--listen`` is the
common way to reach a single-user machine from a phone or tablet, and treating
it as shared would refuse every save next to the source image. Requests from
other machines are restricted by the route handlers either way
(``image_io._restricted``).

Importable without ComfyUI (no ComfyUI imports at all).
"""
import os

_TRUE = frozenset(("1", "true", "yes", "on"))


def shared_server() -> bool:
    """True when the operator declared the server shared
    (MM_NODEPACK_SHARED_SERVER=1/true/yes/on) and the file access policy must
    apply to every operation."""
    env = os.environ.get("MM_NODEPACK_SHARED_SERVER")
    return env is not None and env.strip().lower() in _TRUE
