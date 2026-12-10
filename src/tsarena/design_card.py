"""Design card (`submission/design_card.yaml`, schema version 1).

Every submission declares its main design choices in a few common categories, so that teams (and the
leaderboard's design page) can compare approaches. The lists hold common choices only; anything else is
welcome as `other: <short text>` (inline) or as `other` with an entry in `notes`.

Example: see template/submission/design_card.yaml.
"""

from __future__ import annotations

from pathlib import Path

SCHEMA_VERSION = 1

AXES: dict[str, set[str]] = {
    # how the input becomes tokens: one per observation, patches of a grid, latent tokens that read the
    # input (Perceiver-style), grid bins, one token per channel, or no tokens
    "tokenizer": {"observation", "patch", "latent", "grid_bins", "channel", "none"},
    # how time enters the model
    "time_encoding": {"sinusoidal", "learned", "rotary", "relative_bias", "index", "none"},
    "backbone": {"transformer", "recurrent", "state_space", "convolutional", "mlp", "linear", "graph",
                 "neural_ode", "hybrid", "none"},
    # what the model outputs: quantiles directly, a mixture, samples from a generative head, or a point forecast
    "head": {"quantile", "mixture", "flow", "diffusion", "point"},
    "loss": {"pinball", "crps", "nll", "mse", "mae"},
    "normalization": {"global", "instance", "revin", "none"},
}
VIEWS = {"obs", "grid"}
REQUIRED = ("schema_version", "name", "view", "tokenizer", "time_encoding", "backbone", "head", "loss",
            "normalization", "params_declared")
OPTIONAL = ("synthetic", "notes", "inspired_by")
PARAM_TOLERANCE = 1.25


def load_card(path) -> dict:
    """Read a design card with yaml.safe_load. Raises ValueError if it is not a mapping."""
    import yaml

    card = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(card, dict):
        raise ValueError("design card must be a YAML mapping")
    return card


def _is_other(value) -> tuple[bool, str]:
    if isinstance(value, str) and value.strip().lower().startswith("other"):
        rest = value.strip()[5:].lstrip(" :").strip()
        return True, rest
    return False, ""


def _number(x) -> float | None:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        try:
            return float(x)
        except ValueError:
            return None
    return None


def validate_card(card: dict) -> list[str]:
    """Schema errors of a design card (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(card, dict):
        return ["design card must be a mapping"]
    for k in REQUIRED:
        if k not in card:
            errs.append(f"missing key '{k}'")
    unknown = set(card) - set(REQUIRED) - set(OPTIONAL)
    if unknown:
        errs.append(f"unknown keys {sorted(unknown)}")
    if card.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION}")
    name = card.get("name")
    if "name" in card and (not isinstance(name, str) or not name.strip() or len(name) > 60):
        errs.append("'name' must be a non-empty string of at most 60 characters")
    notes = card.get("notes") or {}
    if not isinstance(notes, dict):
        errs.append("'notes' must be a mapping from field to text")
        notes = {}
    for axis, allowed in AXES.items():
        if axis not in card:
            continue
        v = card[axis]
        other, text = _is_other(v)
        if other:
            if not text and not str(notes.get(axis, "")).strip():
                errs.append(f"'{axis}: other' needs a description: write 'other: <text>' or add notes.{axis}")
        elif not isinstance(v, str) or v not in allowed:
            errs.append(f"'{axis}' = {v!r} is not allowed; use one of {sorted(allowed)} or 'other: <text>'")
    view = card.get("view")
    if "view" in card:
        if isinstance(view, str):
            view = {"regular": view, "irregular": view}
        if not isinstance(view, dict) or set(view) != {"regular", "irregular"}:
            errs.append("'view' must be obs|grid or a mapping {regular: obs|grid, irregular: obs}")
        else:
            for regime, v in view.items():
                if v not in VIEWS:
                    errs.append(f"view.{regime} = {v!r}; use obs or grid")
            if view.get("irregular") == "grid":
                errs.append("view.irregular must be obs (irregular tasks have only the observation-set view)")
    pd = card.get("params_declared")
    if "params_declared" in card:
        if isinstance(pd, (int, float, str)) and not isinstance(pd, bool):
            pd = {"regular": pd, "irregular": pd}
        if not isinstance(pd, dict) or set(pd) - {"regular", "irregular"}:
            errs.append("'params_declared' must be a number or {regular: n, irregular: n}")
        else:
            for regime, n in pd.items():
                x = _number(n)
                if x is None or x < 0:
                    errs.append(f"params_declared.{regime} must be a non-negative number")
                elif x > 25e6:
                    errs.append(f"params_declared.{regime} = {x:.3g} is over the 25 M parameter cap")
    syn = card.get("synthetic", {"used": False})
    if not isinstance(syn, dict):
        errs.append("'synthetic' must be a mapping {used, family, ratio}")
    else:
        if not isinstance(syn.get("used", False), bool):
            errs.append("synthetic.used must be true or false")
        fam = syn.get("family", "none")
        if not isinstance(fam, str) or len(fam) > 80:
            errs.append("synthetic.family must be a short text (at most 80 characters), e.g. 'random sinusoids'")
        elif syn.get("used") and fam.strip().lower() in ("", "none"):
            errs.append("synthetic.used is true: describe the generator in synthetic.family (short text)")
        r = _number(syn.get("ratio", 0.0))
        if r is None or not 0.0 <= r <= 1.0:
            errs.append("synthetic.ratio must be a number in [0, 1]")
        if syn.get("used") and fam == "none":
            errs.append("synthetic.used is true but synthetic.family is none")
    ib = card.get("inspired_by", [])
    if not isinstance(ib, list) or not all(isinstance(x, str) for x in ib):
        errs.append("'inspired_by' must be a list of arXiv ids or URLs")
    return errs


def card_consistency(card: dict, views: dict[str, str] | None = None, has_synthetic: bool | None = None,
                     measured_params: dict[str, int] | None = None) -> list[str]:
    """Mismatches between the card and the code (warnings locally, errors on the VM).

    views: regime -> view returned by config(); has_synthetic: whether the hook exists;
    measured_params: regime -> max measured parameter count.
    """
    out = []
    cv = card.get("view")
    if isinstance(cv, str):
        cv = {"regular": cv, "irregular": cv}
    for regime, v in (views or {}).items():
        if isinstance(cv, dict) and cv.get(regime) not in (None, v):
            out.append(f"design card says view.{regime} = {cv.get(regime)}, config() returns {v}")
    syn = card.get("synthetic") or {}
    if has_synthetic is not None and bool(syn.get("used", False)) != has_synthetic:
        out.append(f"design card synthetic.used = {bool(syn.get('used', False))}, "
                   f"but synthetic_batches() is {'present' if has_synthetic else 'absent'}")
    pd = card.get("params_declared")
    if isinstance(pd, (int, float, str)) and not isinstance(pd, bool):
        pd = {"regular": pd, "irregular": pd}
    for regime, n in (measured_params or {}).items():
        d = _number((pd or {}).get(regime)) if isinstance(pd, dict) else None
        if d is None:
            continue
        lo, hi = min(d, n), max(d, n)
        if hi > 0 and (lo == 0 or hi / lo > PARAM_TOLERANCE):
            out.append(f"params_declared.{regime} = {d:.3g}, measured {n:.3g} (more than a factor {PARAM_TOLERANCE})")
    return out
