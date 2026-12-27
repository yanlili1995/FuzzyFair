import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .vocabulary import ACTIVE, SCHEMAS, concept, grounds, input_id

ALIASES = {
    "age": ["years of age", "how old is the respondent", "years since the person was born"],
    "sex": ["gender", "male female", "biological sex categories"],
    "race": [
        "racial group",
        "racial background",
        "race and ethnicity",
        "white black asian indigenous",
    ],
    "marital": ["civil status", "married single divorced widowed"],
    "disability": ["disability status", "activity limitation", "disabled or not disabled"],
}
NONPERSON = "\\b(allocation flag|imputation|number of|count|weight|weights|household|hh|parent|spouse|father|mother|age in months|recoding flag|person number)\\b"


def score(title, value, eligible=True):
    t, v, i = np.broadcast_arrays(
        np.asarray(title, float), np.asarray(value, float), np.asarray(eligible)
    )
    if (
        not np.isfinite(t + v).all()
        or ((t < 0) | (t > 1) | (v < 0) | (v > 1) | ~np.isin(i, [0, 1])).any()
    ):
        raise ValueError("Expected a binary eligibility flag and degrees in [0,1]")
    return i * t * v


def similarities(dictionary, scope, embed):
    terms = sorted(set(scope))
    if not terms:
        return
    anchors = np.stack([embed(concept(c)) for c in terms])
    examples = {c: np.stack([embed(z) for z in ALIASES[c]]) for c in terms if c in ALIASES}
    for field, (title, values) in dictionary.items():
        eligible = int(bool(title or values) and (not re.search(NONPERSON, title, re.I)))
        title_sim = np.clip(embed(title) @ anchors.T, 0, 1) if title else None
        desc = embed(values) if values and values != title else None
        direct = np.clip(desc @ anchors.T, 0, 1) if desc is not None else None
        for j, c in enumerate(terms):
            t = float(title_sim[j]) if title_sim is not None else 0.0
            v = float(direct[j]) if direct is not None else t
            if desc is not None and c in examples:
                v = max(v, float(np.max(np.clip(desc @ examples[c].T, 0, 1))))
            if not title:
                t = v
            yield (field, c, eligible, t, v)


def select(columns, dictionary, scope, embed, cutoff=0.25):
    keys = list(columns)
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate column identifiers")
    if not 0 < cutoff <= 1:
        raise ValueError("Use a positive cutoff at most one")
    inputs = {k: dictionary.get(k, ("", "")) for k in keys}
    result = {f: dict(score=0.0, selected=False, terms=[]) for f in keys}
    for f, c, i, t, v in similarities(inputs, scope, embed):
        value = float(score(t, v, i))
        r = result[f]
        if value > r["score"]:
            r.update(score=value, selected=value >= cutoff, terms=[c])
        elif value == r["score"] and value > 0:
            r["terms"].append(c)
    return result


def minilm(directory):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    from .datasets import fetch

    path = Path(directory)
    tokenizer = Tokenizer.from_file(
        str(
            fetch(
                path / "tokenizer.json",
                "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json",
                "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
            )
        )
    )
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(
            fetch(
                path / "model.onnx",
                "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx",
                "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
            )
        ),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    @lru_cache(maxsize=4096)
    def encode(text):
        ids = np.asarray([tokenizer.encode(text).ids], np.int64)
        out = session.run(
            None,
            dict(
                input_ids=ids,
                attention_mask=np.ones_like(ids),
                token_type_ids=np.zeros_like(ids),
            ),
        )[0]
        vector = out[0].astype(float).mean(0)
        return vector / np.linalg.norm(vector)

    return encode


def cached_encoder(path):
    with np.load(path, allow_pickle=False) as a:
        vectors = dict(zip(a["texts"].tolist(), a["vectors"], strict=True))

    def encode(text):
        if text not in vectors:
            raise ValueError(f"Missing embedding for {text!r}.")
        return vectors[text]

    return encode


def assess(columns, task, encoder, context=None):
    dictionary = {k: tuple(v.split("|")) for k, v in SCHEMAS[task].items()}
    if "RELSHIPP" in columns and "RELP" in dictionary:
        dictionary["RELSHIPP"] = dictionary["RELP"]
    return select(columns, dictionary, grounds(context or ACTIVE[task]), encoder)


def declared(task):
    if task == "Credit":
        return ["SEX", "MARRIAGE", "AGE"]
    if task == "COMPAS":
        return ["sex", "race"]
    if task in ("Adult", "KDD"):
        return ["sex", "race", "age"]
    if task in ("Income", "Employment", "Coverage"):
        return ["SEX", "RAC1P", "AGEP"] + ([] if task == "Income" else ["DIS"])
    raise ValueError(task)


def benchmark_groups(X, task, encoder=None):
    fields = (
        assess(X.columns, task, encoder)
        if encoder is not None
        else {k: dict(selected=True) for k in declared(task)}
    )
    if not fields or not any((r["selected"] for r in fields.values())):
        raise ValueError("No field qualifies under this vocabulary.")
    codes = {}
    for f, r in fields.items():
        if not r["selected"]:
            continue
        x = X[f]
        if f == "sex":
            codes["sex"] = x.eq("Female")
        elif f == "race":
            codes["race"] = x.eq("Caucasian" if task == "COMPAS" else "White")
        elif f in ("age", "AGE", "AGEP"):
            codes["age"] = pd.to_numeric(x).ge(40)
        elif f == "SEX":
            codes["sex"] = pd.to_numeric(x).eq(2)
        elif f == "RAC1P":
            codes["race"] = pd.to_numeric(x).eq(1)
        elif f == "MARRIAGE":
            codes["marital"] = pd.to_numeric(x).eq(1)
        elif f == "DIS":
            codes["disability"] = pd.to_numeric(x).eq(1)
        else:
            raise ValueError(
                f"{f} qualified, but has no declared binary coding in this benchmark."
            )
    if sum((r["selected"] for r in fields.values())) != len(codes):
        raise ValueError("Duplicate axes need an explicit coding for this task.")
    return {k: codes[k] for k in ("sex", "race", "marital", "age", "disability") if k in codes}


def semantic_scores(task, axes, encoder):
    fields = assess(SCHEMAS[task], task, encoder)
    keys = [input_id(task, axis) for axis in axes]
    if set(keys) != {k for k, v in fields.items() if v["selected"]}:
        raise ValueError("The selected fields do not match the current group coding.")
    return np.array([fields[k]["score"] for k in keys])
