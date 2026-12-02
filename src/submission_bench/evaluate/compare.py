"""Field-level comparison of a prediction against ground truth.

Lists are aligned first with the Hungarian algorithm, then both sides are flattened to field
paths (e.g. `locations[2].building_value`, indexed by the *truth* position) and compared.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal, TypeVar

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linear_sum_assignment

from submission_bench.evaluate.normalise import (
    money_equal,
    normalise_code,
    parse_money,
    text_similarity,
)
from submission_bench.schema import PredictedSubmission, Submission

Outcome = Literal["correct", "wrong", "missing", "hallucinated"]
Scalar = str | int | bool | Decimal | dt.date | None
A = TypeVar("A")
B = TypeVar("B")

MONEY_FIELDS = frozenset(
    {
        "annual_revenue",
        "building_value",
        "contents_value",
        "business_interruption_value",
        "amount_paid",
        "limit",
        "deductible",
    }
)
FUZZY_FIELDS = frozenset(
    {
        "insured_name",
        "trade_description",
        "line1",
        "city",
        "country",
        "cause",
        "broker_contact_name",
    }
)
CODE_FIELDS = frozenset({"postcode", "sic_code", "broker_contact_email", "location_id"})
LIST_FIELDS = ("cover_requested", "locations", "loss_history")
LOSS_DATE_WINDOW_DAYS = 30  # loss dates further apart than this score 0 date similarity


@dataclass(frozen=True)
class CompareConfig:
    """Tolerances used when comparing values."""

    money_rel_tol: float = 0.005
    fuzzy_threshold: float = 0.9
    match_threshold: float = 0.5


@dataclass(frozen=True)
class FieldResult:
    """The outcome for one field path of one submission."""

    submission_id: str
    path: str  # e.g. locations[2].building_value
    field: str  # index-free, e.g. locations[].building_value
    outcome: Outcome
    truth: str | None
    pred: str | None


# --------------------------------------------------------------------------- list matching


def match_lists(
    truth: Sequence[A], pred: Sequence[B], similarity: Callable[[A, B], float], threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal one-to-one assignment maximising total similarity.

    Returns (matched (truth_idx, pred_idx) pairs, unmatched truth idx, unmatched pred idx).
    Pairs scoring below `threshold` are treated as unmatched.
    """
    if not truth or not pred:
        return [], list(range(len(truth))), list(range(len(pred)))
    sim = np.array([[similarity(t, p) for p in pred] for t in truth], dtype=float)
    rows, cols = linear_sum_assignment(sim, maximize=True)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if sim[r, c] >= threshold]
    matched_t = {r for r, _ in pairs}
    matched_p = {c for _, c in pairs}
    return (
        pairs,
        [i for i in range(len(truth)) if i not in matched_t],
        [j for j in range(len(pred)) if j not in matched_p],
    )


def _addr_text(addr: BaseModel | None) -> str:
    if addr is None:
        return ""
    return " ".join(str(getattr(addr, k) or "") for k in ("line1", "city", "postcode"))


def _location_sim(t: BaseModel, p: BaseModel) -> float:
    return text_similarity(
        _addr_text(getattr(t, "address", None)), _addr_text(getattr(p, "address", None))
    )


def _loss_sim_factory(rel_tol: float) -> Callable[[BaseModel, BaseModel], float]:
    def sim(t: BaseModel, p: BaseModel) -> float:
        td, pd_ = getattr(t, "date", None), getattr(p, "date", None)
        date_score = (
            max(0.0, 1 - abs((td - pd_).days) / LOSS_DATE_WINDOW_DAYS) if td and pd_ else 0.0
        )
        ta, pa = getattr(t, "amount_paid", None), getattr(p, "amount_paid", None)
        amount_score = float(ta is not None and pa is not None and money_equal(ta, pa, rel_tol))
        return (date_score + amount_score) / 2

    return sim


def _cover_sim(t: BaseModel, p: BaseModel) -> float:
    return float(getattr(t, "line", None) == getattr(p, "line", None))


# --------------------------------------------------------------------------- flattening


def flatten(obj: BaseModel | None, prefix: str = "") -> dict[str, Scalar]:
    """Flatten a model's scalar fields into `{path: value}`, skipping list fields."""
    if obj is None:
        return {}
    out: dict[str, Scalar] = {}
    for name in type(obj).model_fields:
        value = getattr(obj, name)
        path = f"{prefix}{name}"
        if isinstance(value, list):
            continue
        if isinstance(value, BaseModel):
            out.update(flatten(value, f"{path}."))
        else:
            out[path] = value
    return out


def _null_paths(model_type: type[BaseModel], prefix: str = "") -> dict[str, Scalar]:
    """All scalar paths of a model type, valued None (used when a nested object is absent)."""
    out: dict[str, Scalar] = {}
    for name, info in model_type.model_fields.items():
        ann = info.annotation
        nested = next(
            (
                a
                for a in getattr(ann, "__args__", (ann,))
                if isinstance(a, type) and issubclass(a, BaseModel)
            ),
            None,
        )
        if nested is not None:
            out.update(_null_paths(nested, f"{prefix}{name}."))
        else:
            out[f"{prefix}{name}"] = None
    return out


def _leaf(path: str) -> str:
    return path.rsplit(".", 1)[-1]


def _index_free(path: str) -> str:
    return re.sub(r"\[[^\]]*\]", "[]", path)


# --------------------------------------------------------------------------- comparison


def values_equal(path: str, truth: Scalar, pred: Scalar, cfg: CompareConfig) -> bool:
    """Type-aware equality for two non-null values at `path`."""
    leaf = _leaf(path)
    if leaf in MONEY_FIELDS:
        t = parse_money(truth if not isinstance(truth, bool | dt.date) else None)
        p = parse_money(pred if not isinstance(pred, bool | dt.date) else None)
        return t is not None and p is not None and money_equal(t, p, cfg.money_rel_tol)
    if leaf in FUZZY_FIELDS:
        return text_similarity(str(truth), str(pred)) >= cfg.fuzzy_threshold
    if leaf in CODE_FIELDS:
        return normalise_code(str(truth)) == normalise_code(str(pred))
    return truth == pred  # enums, ints, bools, dates: exact


def classify(path: str, truth: Scalar, pred: Scalar, cfg: CompareConfig) -> Outcome:
    """Outcome for one field. Both-null counts as correct (the model rightly abstained)."""
    if truth is None:
        return "correct" if pred is None else "hallucinated"
    if pred is None:
        return "missing"
    return "correct" if values_equal(path, truth, pred, cfg) else "wrong"


def _render(value: Scalar) -> str | None:
    return None if value is None else str(value)


def aligned_pairs(
    truth: Submission, pred: PredictedSubmission | None, cfg: CompareConfig
) -> list[tuple[str, Scalar, Scalar]]:
    """(path, truth_value, pred_value) for every compared field, lists aligned."""
    pred = pred or PredictedSubmission()
    t_flat, p_flat = flatten(truth), flatten(pred)
    p_flat = {**_null_paths(Submission), **p_flat}  # absent nested objects -> None leaves
    rows = [(k, v, p_flat.get(k)) for k, v in t_flat.items()]

    sims: dict[str, Callable[[BaseModel, BaseModel], float]] = {
        "cover_requested": _cover_sim,
        "locations": _location_sim,
        "loss_history": _loss_sim_factory(cfg.money_rel_tol),
    }
    for list_name in LIST_FIELDS:
        t_items: list[BaseModel] = list(getattr(truth, list_name))
        p_items: list[BaseModel] = list(getattr(pred, list_name))
        pairs, lone_t, lone_p = match_lists(t_items, p_items, sims[list_name], cfg.match_threshold)
        for ti, pi in pairs:
            tf = flatten(t_items[ti], f"{list_name}[{ti}].")
            pf = {
                **_null_paths(type(t_items[ti]), f"{list_name}[{ti}]."),
                **flatten(p_items[pi], f"{list_name}[{ti}]."),
            }
            rows += [(k, v, pf.get(k)) for k, v in tf.items()]
        for ti in lone_t:
            rows += [(k, v, None) for k, v in flatten(t_items[ti], f"{list_name}[{ti}].").items()]
        for n, pi in enumerate(lone_p):
            pf = flatten(p_items[pi], f"{list_name}[extra{n}].")
            rows += [(k, None, v) for k, v in pf.items() if v is not None]
    return rows


def compare_submission(
    submission_id: str, truth: Submission, pred: PredictedSubmission | None, cfg: CompareConfig
) -> list[FieldResult]:
    """Classify every field of one submission. A failed extraction (`pred=None`) is all-missing."""
    return [
        FieldResult(
            submission_id,
            path,
            _index_free(path),
            classify(path, t, p, cfg),
            _render(t),
            _render(p),
        )
        for path, t, p in aligned_pairs(truth, pred, cfg)
    ]
