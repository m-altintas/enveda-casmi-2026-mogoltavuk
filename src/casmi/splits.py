"""Leak-free validation splits that mimic the three test novelty classes.

A split picks query spectra (the "unknowns") from train.parquet. What a method may search
depends on the scenario:

- S1, in a public library: the query structure keeps independent spectra in the reference.
  Removed: the query spectra, every other spectrum of that structure from the query's own
  library (same lab, likely the same session), and cross-library copies of a query spectrum
  (same structure and adduct, same peak count, precursor within 0.001; plus `s1_copies`, the
  spectral near-duplicates found by casmi.dedup, since re-hosted spectra rarely keep identical
  metadata).
- S2, known structure without spectra: every spectrum of a query structure is removed, but the
  structure may still be retrieved from PubChem/COCONUT-style candidate databases.
- S3, novel: as S2, and `excluded_structures` must also be filtered out of every candidate
  database.

Structures are identified by KEY, the leaderboard's tautomer-canonical InChIKey14. The dataset's
own `inchikey14` is not used: about 1.5% of structures map to a different metric key, and a
tautomer filed under another dataset key would otherwise leak into the S2/S3 reference.

`meta` must carry a positional RangeIndex (row id in train.parquet); see `casmi.data`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

KEY = "ik14c"
NP_EXAMPLES = "enveda-np-examples"
SCENARIOS = ("S1", "S2", "S3")
DUPLICATE_MZ_TOL = 0.001
# Adducts present in the hidden test set (data page).
TEST_ADDUCTS = frozenset(
    {
        "[M+H]+",
        "[M+NH4]+",
        "[M-H2O+H]+",
        "[M-2H2O+H]+",
        "[M+Na]+",
        "[M+K]+",
        "[M-H]-",
        "[M-H2O-H]-",
        "[M+CH2O2-H]-",
        "[M+Cl]-",
    }
)
# Natural-product-heavy public libraries the holdout queries come from. pluskal_ms2, drug_plus
# and masaryk are screening/drug/standard collections: they stay in every reference but are
# never sampled as queries.
NP_LIBS = ("gnps", "riken", "massbank", "mona", "msdial", "spectraverse")


@dataclass(frozen=True, eq=False)
class Split:
    name: str
    query_rows: np.ndarray  # positional row ids into train.parquet, sorted
    truth: dict[str, str]  # metric key -> answer SMILES
    n_rows: int  # length of the train.parquet the row ids refer to
    # Spectral copies of the queries found by casmi.dedup (needs peaks, so computed outside).
    s1_copies: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int64))

    def __post_init__(self) -> None:
        self.query_rows.flags.writeable = False
        self.s1_copies.flags.writeable = False

    @property
    def query_keys(self) -> frozenset[str]:
        return frozenset(self.truth)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Split)
            and (self.name, self.n_rows, self.truth) == (other.name, other.n_rows, other.truth)
            and np.array_equal(self.query_rows, other.query_rows)
            and np.array_equal(self.s1_copies, other.s1_copies)
        )

    __hash__ = None  # type: ignore[assignment]

    def reference_rows(self, meta: pd.DataFrame, scenario: str) -> np.ndarray:
        """Row ids a method may search as its spectral library under `scenario`."""
        _check_scenario(scenario)
        _check_meta(meta)
        if len(meta) != self.n_rows:
            raise ValueError(f"Split built for {self.n_rows} rows, meta has {len(meta)}")
        if scenario == "S1":
            drop = self._s1_withheld(meta)
        else:
            drop = meta[KEY].isin(self.query_keys).to_numpy(copy=True)
        drop[self.query_rows] = True
        return np.flatnonzero(~drop)

    def _s1_withheld(self, meta: pd.DataFrame) -> np.ndarray:
        queries = meta.iloc[self.query_rows]
        own_lib = pd.MultiIndex.from_frame(meta[[KEY, "ingest_lib"]]).isin(
            pd.MultiIndex.from_frame(queries[[KEY, "ingest_lib"]].drop_duplicates())
        )
        cols = [KEY, "adduct", "num_peaks"]
        cand = meta.loc[meta[KEY].isin(self.query_keys), cols + ["precursor_mz"]].reset_index(names="row")
        pairs = cand.merge(queries[cols + ["precursor_mz"]], on=cols, suffixes=("", "_q"))
        copies = pairs.loc[(pairs["precursor_mz"] - pairs["precursor_mz_q"]).abs() <= DUPLICATE_MZ_TOL, "row"]
        drop = np.array(own_lib, dtype=bool)
        drop[copies.to_numpy()] = True
        drop[self.s1_copies] = True
        return drop

    def excluded_structures(self, scenario: str) -> frozenset[str]:
        """Metric keys that must be removed from candidate databases under `scenario`."""
        _check_scenario(scenario)
        return self.query_keys if scenario == "S3" else frozenset()

    def save(self, path: Path) -> None:
        """Write to .npz without pickled objects."""
        np.savez(
            path,
            name=np.array(self.name),
            n_rows=np.array(self.n_rows),
            query_rows=self.query_rows,
            s1_copies=self.s1_copies,
            keys=np.array(list(self.truth), dtype=str),
            smiles=np.array(list(self.truth.values()), dtype=str),
        )

    @classmethod
    def load(cls, path: Path) -> Split:
        """Read a split written by `save`."""
        with np.load(path, allow_pickle=False) as z:
            truth = dict(zip(z["keys"].tolist(), z["smiles"].tolist()))
            copies = z["s1_copies"].copy() if "s1_copies" in z.files else np.array([], dtype=np.int64)
            return cls(str(z["name"]), z["query_rows"].copy(), truth, int(z["n_rows"]), copies)


def _check_scenario(scenario: str) -> None:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")


def _check_meta(meta: pd.DataFrame) -> None:
    if not meta.index.equals(pd.RangeIndex(len(meta))):
        raise ValueError("meta must have a positional RangeIndex (row id in train.parquet)")
    if KEY not in meta.columns:
        raise ValueError(f"meta lacks the metric key column {KEY!r}; see casmi.data")


def _build(name: str, meta: pd.DataFrame, rows: np.ndarray) -> Split:
    """Split from query rows; the answer per key is its lexicographically first SMILES."""
    rows = np.sort(rows)
    truth = meta.iloc[rows].groupby(KEY)["normalized_smiles"].min().to_dict()
    return Split(name=name, query_rows=rows, truth=truth, n_rows=len(meta))


def make_np_split(meta: pd.DataFrame) -> Split:
    """Queries = every enveda-np-examples spectrum (same pipeline as the hidden test)."""
    _check_meta(meta)
    mask = meta["ingest_lib"].eq(NP_EXAMPLES) & meta[KEY].notna()
    return _build("np_examples", meta, np.flatnonzero(mask.to_numpy()))


def _eligible_keys(meta: pd.DataFrame, libs: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Query pool (test adducts, NP libs) and keys seen in >= 2 of `libs` (any adduct).

    Library count uses all adducts on purpose: the second library only has to supply S1
    reference spectra, which need not use a test adduct.
    """
    excluded = meta.loc[meta["ingest_lib"].isin([NP_EXAMPLES, "enveda-180"]), KEY]
    in_libs = meta[meta["ingest_lib"].isin(libs) & meta[KEY].notna() & ~meta[KEY].isin(excluded)]
    n_libs = in_libs.groupby(KEY)["ingest_lib"].nunique()
    pool = in_libs[in_libs["adduct"].isin(TEST_ADDUCTS)]
    eligible = np.sort(n_libs.index[n_libs >= 2].intersection(pool[KEY].unique()).to_numpy())
    return pool, eligible


def _pick_rows(pool: pd.DataFrame, chosen: np.ndarray, rng: np.random.Generator, cap: int) -> np.ndarray:
    """One library per structure, at most `cap` of its spectra."""
    rows = []
    for _, group in pool[pool[KEY].isin(chosen)].groupby(KEY, sort=True):
        lib = rng.choice(np.sort(group["ingest_lib"].unique()))
        lib_rows = group.index[group["ingest_lib"].eq(lib)].to_numpy()
        if len(lib_rows) > cap:
            lib_rows = rng.choice(lib_rows, size=cap, replace=False)
        rows.append(lib_rows)
    return np.concatenate(rows)


def make_holdout_split(
    meta: pd.DataFrame,
    n_molecules: int,
    seed: int,
    libs: Sequence[str] = NP_LIBS,
    max_spectra_per_mol: int = 16,
) -> Split:
    """Sample structures seen in >= 2 of `libs`; query them with one library's spectra.

    Structures in np-examples or enveda-180 are excluded, so this set never overlaps the np
    split and stays in natural-product chemical space. It is biased towards well-known,
    repeatedly measured compounds: use it to reduce variance, not as a test-class estimate.
    The saved .npz, not the seed, is the source of truth (numpy RNG streams may change).
    """
    _check_meta(meta)
    if n_molecules < 1 or max_spectra_per_mol < 1:
        raise ValueError("n_molecules and max_spectra_per_mol must be >= 1")
    pool, eligible = _eligible_keys(meta, libs)
    if len(eligible) < n_molecules:
        raise ValueError(f"Only {len(eligible)} eligible structures, asked for {n_molecules}")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible, size=n_molecules, replace=False)
    rows = _pick_rows(pool, chosen, rng, max_spectra_per_mol)
    return _build(f"holdout_{n_molecules}_s{seed}", meta, rows)
