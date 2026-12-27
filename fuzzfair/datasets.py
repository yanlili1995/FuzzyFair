import hashlib
import io
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .selection import benchmark_groups

FILES = {
    "2.zip": (
        "https://archive.ics.uci.edu/static/public/2/adult.zip",
        "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    ),
    "350.zip": (
        "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip",
        "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602",
    ),
    "compas.csv": (
        "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv",
        "c451db85908b2f7fef1d83203bedf6b71ecda0d5af468d82ae62178f91d0cc7d",
    ),
    "117.zip": (
        "https://archive.ics.uci.edu/static/public/117/census+income+kdd.zip",
        "54fd206becffcfaf099544c3938c681d64a65709800c94c00a4fba0a00df10c9",
    ),
    "2018ca.zip": (
        "https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pca.zip",
        "6194ade52892ddb0e41903f7d3b49399842f08eeebd42e6b19ee8e417affbf79",
    ),
}
TASKS = ["Adult", "COMPAS", "Credit", "KDD", "Income", "Employment", "Coverage"]
STATES = {
    "oh": "4eadf23c71c15f5f2ff70f8776880a340349f86f692896774d654ec69585c7f9",
    "mi": "e1910f98489cf4dee116766329ba1482e7c91b9662bb2c67acc05a745bad6916",
    "wa": "46cd70176d9ea5e4ad3d02be9faff8f36f94941137d4ac857de4eda7491f022f",
    "nc": "0620be4d6e01500b9189a7013ab008563becc22dfec95e46ec05e47ec5bf3df9",
    "nj": "58117e6a6abf5da285f379d33a04981e569fe5dd2d7669cedd2325fe8b501684",
}
for state, digest in STATES.items():
    FILES["2019" + state + ".zip"] = (
        "https://www2.census.gov/programs-surveys/acs/data/pums/2019/1-Year/csv_p"
        + state
        + ".zip",
        digest,
    )


def fetch(path, url, digest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def verify(file):
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(
                    f"Checksum mismatch for {path.name}. Verify the upstream snapshot before using it."
                )

    if path.is_file():
        verify(path)
        return path
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                shutil.copyfileobj(response, f)
            f.close()
            verify(temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


def prepare(task, X, y, numeric, encoder, ids=None):
    A = benchmark_groups(X, task, encoder)
    X = X.copy().reset_index(drop=True)
    y = np.asarray(y, dtype=np.int8)
    A = pd.DataFrame(A).reset_index(drop=True).astype("int8")
    numeric = numeric.split()
    for col in X:
        if col in numeric:
            X[col] = pd.to_numeric(X[col]).fillna(-1.0).astype("float64")
        else:
            X[col] = X[col].fillna(-1).astype(str)
    if len(X) != len(y) or len(y) != len(A):
        raise ValueError("Feature and group sizes differ.")
    return (X, y, A, numeric, ids)


def load(task, root, state=None, encoder=None):
    if task not in TASKS or (
        state is not None and (state not in STATES or task not in TASKS[4:])
    ):
        raise ValueError("Invalid benchmark or state.")

    def file(name):
        return fetch(Path(root) / name, *FILES[name])

    def extract(name):
        return zipfile.ZipFile(file(name + ".zip"))

    if task == "Adult":
        z = extract("2")
        names = "age workclass fnlwgt education edu_num marital occupation relationship race sex gain loss hours country label".split()
        x = pd.concat(
            [
                pd.read_csv(z.open(f), names=names, comment="|", skipinitialspace=True)
                for f in ("adult.data", "adult.test")
            ],
            ignore_index=True,
        )
        y = x.pop("label").str.startswith(">")
        return prepare(task, x, y, "age fnlwgt edu_num gain loss hours", encoder)
    if task == "COMPAS":
        x = pd.read_csv(
            file("compas.csv"),
            usecols="age sex race juv_fel_count juv_misd_count juv_other_count priors_count c_charge_degree days_b_screening_arrest is_recid score_text two_year_recid".split(),
        )
        x = x.loc[
            x.days_b_screening_arrest.between(-30, 30)
            & x.is_recid.ne(-1)
            & x.c_charge_degree.ne("O")
            & x.score_text.notna()
            & x.race.isin(["African-American", "Caucasian"])
        ].copy()
        y = 1 - x.pop("two_year_recid")
        return prepare(
            task,
            x.drop(columns=["days_b_screening_arrest", "is_recid", "score_text"]),
            y,
            "age priors_count juv_fel_count juv_misd_count juv_other_count",
            encoder,
        )
    if task == "Credit":
        x = pd.read_excel(
            io.BytesIO(extract("350").read("default of credit card clients.xls")), header=1
        )
        x = x.loc[x.MARRIAGE.isin([1, 2])].copy()
        y = x.pop("default payment next month")
        return prepare(
            task,
            x.drop(columns="ID"),
            y,
            " ".join((c for c in x if c not in ["SEX", "MARRIAGE", "EDUCATION", "ID"])),
            encoder,
        )
    if task == "KDD":
        with tarfile.open(
            fileobj=io.BytesIO(extract("117").read("census.tar.gz")), mode="r:gz"
        ) as t:
            cols = "age workclass industry occupation education wage enrolled marital majorindustry majorocc race hispanic sex union reason status gain loss dividends filer region state household family weight move1 move2 move3 live sunbelt employers children father mother country citizen selfemployed vetform veterans weeks year label".split()
            x = pd.concat(
                [
                    pd.read_csv(
                        t.extractfile("census-income." + f), names=cols, skipinitialspace=True
                    )
                    for f in ("data", "test")
                ],
                ignore_index=True,
            )
        x = x.loc[x.age.ge(18) & x.weeks.gt(0)].copy()
        y = x.pop("label").str.contains("50000\\+")
        return prepare(
            task,
            x.drop(columns="weight"),
            y,
            "age wage gain loss dividends employers weeks",
            encoder,
        )
    inc = "AGEP COW SCHL MAR OCCP POBP RELP WKHP SEX RAC1P".split()
    emp = "AGEP SCHL MAR RELP DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM SEX RAC1P".split()
    cov = "AGEP SCHL MAR SEX DIS ESP CIT MIG MIL ANC NATIVITY DEAR DEYE DREM PINCP ESR ST FER RAC1P".split()
    if state is not None:
        inc, emp = [
            ["RELSHIPP" if name == "RELP" else name for name in cols] for cols in (inc, emp)
        ]
    fields = sorted(
        set(inc + emp + cov + ["PWGTP", "PUBCOV"] + ([] if state is None else ["SERIALNO"]))
    )
    with extract("2018ca" if state is None else "2019" + state) as archive:
        name = (
            "psam_p06.csv"
            if state is None
            else next((n for n in archive.namelist() if n.lower().endswith(".csv")))
        )
        with archive.open(name) as stream:
            p = pd.read_csv(stream, usecols=fields)
    if task == "Income":
        mask = (p.AGEP > 16) & (p.PINCP > 100) & (p.WKHP > 0) & (p.PWGTP >= 1)
        features, y, num = (inc, p.PINCP > 50000, "AGEP WKHP SCHL OCCP POBP")
    elif task == "Employment":
        mask = p.AGEP.between(18, 64)
        features, y, num = (emp, p.ESR == 1, "AGEP SCHL")
    else:
        mask = (p.AGEP < 65) & (p.PINCP <= 30000)
        features, y, num = (cov, p.PUBCOV == 1, "AGEP SCHL PINCP")
    ids = None if state is None else pd.factorize(p.SERIALNO[mask])[0]
    return prepare(task, p.loc[mask, features], y[mask], num, encoder, ids)
