# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Optional role registration helpers for controller-side wiring."""

from argparse import Namespace

from relax.engine.sft.runtime import is_sft_mode


GENRM_ROLE = "genrm"
DRAFT_ROLE = "draft"


def is_draft_only(config: Namespace) -> bool:
    """Whether the resource configuration contains only the draft role."""
    resource = getattr(config, "resource", None)
    return isinstance(resource, dict) and set(resource) == {DRAFT_ROLE}


def register_genrm(config: Namespace, algo: dict) -> list[str]:
    """Conditionally register GenRM into the algo dict.

    Triggered by the normalized ``_genrm_instances_resolved`` (populated at
    arg-parse time from either --genrm-instances or the legacy
    --genrm-model-path), not directly by --genrm-model-path, so both single-
    and multi-instance configs go through the same gate.
    """
    if not getattr(config, "_genrm_instances_resolved", None):
        return []

    from relax.components.genrm import GenRM

    algo[GENRM_ROLE] = GenRM
    return [GENRM_ROLE]


def register_sft_rollout(config: Namespace, algo: dict) -> list:
    """Conditionally register Rollout into the SFT algo dict.

    Only ``loss_type == "sft"`` supports generation prediction; other offline
    objectives reuse the producer and actor roles without a Rollout service.

    Rollout is only spun up when ``--sft-predict-interval`` is set — that is
    the sole consumer of generative eval under SFT today.
    """
    if not is_sft_mode(config):
        return []
    if getattr(config, "sft_predict_interval", None) is None:
        return []

    from relax.components.rollout import Rollout
    from relax.core.registry import ROLES

    algo[ROLES.rollout] = Rollout
    return [ROLES.rollout]


def register_draft(config: Namespace, algo: dict) -> list[str]:
    """Conditionally register the draft-model trainer role.

    Gated on ``--draft-backend-factory-path``: the role is useless without a
    trainer backend, and the flag doubles as the opt-in switch so no existing
    run grows a draft role by accident.

    The missing-resource check is deliberate. The Controller only *warns* and
    skips a role absent from ``--resource``, so without this a user who sets the
    backend flag but forgets ``"draft"`` in ``--resource`` would get a full RL
    run with no draft training and one easily-missed warning line. Since the
    draft role is also non-fatal at runtime (see ``relax/components/draft.py``),
    startup is the only place a config mistake can still be made loud.
    """
    if is_draft_only(config) or getattr(config, "draft_backend_factory_path", None) is None:
        return []

    resource = getattr(config, "resource", None) or {}
    if DRAFT_ROLE not in resource:
        raise ValueError(
            f"--draft-backend-factory-path is set but '{DRAFT_ROLE}' is missing from --resource, so the "
            f"Controller would skip the role and train no draft model. Add it, e.g. "
            f'--resource \'{{"actor": [1, 8], "rollout": [1, 8], "{DRAFT_ROLE}": [1, 8]}}\'. '
            f"Current --resource keys: {sorted(resource.keys())}."
        )

    from relax.components.draft import Draft

    algo[DRAFT_ROLE] = Draft
    return [DRAFT_ROLE]


def register_extra_roles(config: Namespace, algo: dict) -> list:
    """Register optional roles and return them in controller iteration
    order."""
    extras = []
    if is_draft_only(config):
        return extras
    extras.extend(register_genrm(config, algo))
    extras.extend(register_sft_rollout(config, algo))
    extras.extend(register_draft(config, algo))
    return extras
