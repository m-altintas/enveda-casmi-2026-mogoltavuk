import numpy as np
import pandas as pd
import pytest

from casmi.splits import KEY, Split, make_holdout_split, make_np_split

NP = "enveda-np-examples"
COLS = ["inchikey14", KEY, "ingest_lib", "adduct", "normalized_smiles", "precursor_mz", "num_peaks"]


def _frame(rows):
    return pd.DataFrame(rows, columns=COLS)


@pytest.fixture
def meta():
    # inchikey14 (dataset), ik14c (metric key), lib, adduct, smiles, precursor, peaks
    return _frame(
        [
            ("AAAA", "AAAA", NP, "[M+H]+", "CCO", 47.0, 10),  # 0
            ("AAAA", "AAAA", NP, "[M-H]-", "CCO", 45.0, 12),  # 1
            ("AAAA", "AAAA", "gnps", "[M+H]+", "CCO", 47.0, 20),  # 2
            ("AAAX", "AAAA", "mona", "[M+H]+", "OCC", 47.0, 21),  # 3 tautomer: other dataset key
            ("BBBB", "BBBB", NP, "[M+H]+", "CCC", 45.0, 8),  # 4
            ("BBBB", "BBBB", "riken", "[M+H]+", "CCC", 45.0, 9),  # 5
            ("CCCC", "CCCC", "gnps", "[M+H]+", "CCCC", 59.0, 30),  # 6
            ("CCCC", "CCCC", "riken", "[M+H]+", "CCCC", 59.0, 31),  # 7
            ("CCCC", "CCCC", "riken", "[2M+Na]+", "CCCC", 139.0, 5),  # 8
            ("DDDD", "DDDD", "gnps", "[M+H]+", "CCCCC", 73.0, 40),  # 9
            ("DDDD", "DDDD", "massbank", "[M+H]+", "CCCCC", 73.0, 41),  # 10
            ("EEEE", "EEEE", "gnps", "[M+H]+", "CCCCCC", 87.0, 3),  # 11 single library
            ("FFFF", "FFFF", "enveda-180", "[M+H]+", "c1ccccc1", 79.0, 7),  # 12
            ("FFFF", "FFFF", "gnps", "[M+H]+", "c1ccccc1", 79.0, 6),  # 13
        ]
    )


def _keys(meta, rows):
    return set(meta.loc[rows, KEY])


def test_np_split_queries_are_np_examples(meta):
    split = make_np_split(meta)
    assert set(meta.loc[split.query_rows, "ingest_lib"]) == {NP}
    assert split.query_keys == frozenset({"AAAA", "BBBB"})
    assert split.truth == {"AAAA": "CCO", "BBBB": "CCC"}


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3"])
def test_query_spectra_never_in_reference(meta, scenario):
    split = make_np_split(meta)
    assert not set(split.reference_rows(meta, scenario)) & set(split.query_rows)


def test_s1_keeps_independent_spectra_of_query_structures(meta):
    ref = make_np_split(meta).reference_rows(meta, "S1")
    assert {2, 3, 5} <= set(ref)


@pytest.mark.parametrize("scenario", ["S2", "S3"])
def test_s2_s3_remove_query_structures_by_metric_key(meta, scenario):
    ref = make_np_split(meta).reference_rows(meta, scenario)
    # row 3 has a different dataset key but the same metric key: it must go too
    assert 3 not in set(ref)
    assert _keys(meta, ref) == {"CCCC", "DDDD", "EEEE", "FFFF"}


def test_s1_drops_cross_library_copies_of_query_spectra(meta):
    copy = _frame([("BBBB", "BBBB", "gnps", "[M+H]+", "CCC", 45.0005, 8)])  # same as row 4
    big = pd.concat([meta, copy], ignore_index=True)
    ref = make_np_split(big).reference_rows(big, "S1")
    assert len(big) - 1 not in set(ref)
    assert 5 in set(ref)  # same structure, different peak count: independent measurement


def test_only_s3_excludes_structures_from_candidate_databases(meta):
    split = make_np_split(meta)
    assert split.excluded_structures("S1") == frozenset()
    assert split.excluded_structures("S2") == frozenset()
    assert split.excluded_structures("S3") == split.query_keys


def test_unknown_scenario_raises(meta):
    with pytest.raises(ValueError):
        make_np_split(meta).reference_rows(meta, "S4")


def test_non_positional_index_is_rejected(meta):
    with pytest.raises(ValueError):
        make_np_split(meta.set_index(meta.index + 5))


def test_unparseable_structures_are_never_queries(meta):
    bad = _frame([("ZZZZ", None, NP, "[M+H]+", "nonsense", 50.0, 5)])
    big = pd.concat([meta, bad], ignore_index=True)
    assert len(big) - 1 not in set(make_np_split(big).query_rows)


HOLDOUT_LIBS = ("gnps", "riken", "massbank")


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_holdout_split_is_seeded_and_leak_free(meta, seed):
    a = make_holdout_split(meta, n_molecules=2, seed=seed, libs=HOLDOUT_LIBS)
    b = make_holdout_split(meta, n_molecules=2, seed=seed, libs=HOLDOUT_LIBS)
    assert a == b
    assert a.query_keys == {"CCCC", "DDDD"}  # multi-library, not np-examples or enveda-180
    q = meta.loc[a.query_rows]
    assert (q.groupby(KEY).ingest_lib.nunique() == 1).all()
    assert "[2M+Na]+" not in set(q.adduct)
    s1 = set(a.reference_rows(meta, "S1"))
    # S1 keeps another library's spectra but none from the query's own library
    assert _keys(meta, list(s1)) >= a.query_keys
    for key, lib in q.groupby(KEY).ingest_lib.first().items():
        same = meta.index[(meta[KEY] == key) & (meta.ingest_lib == lib)]
        assert not set(same) & s1
    assert not _keys(meta, a.reference_rows(meta, "S2")) & a.query_keys


def test_holdout_caps_spectra_per_molecule(meta):
    extra = _frame([("DDDD", "DDDD", lib, "[M+H]+", "CCCCC", 73.0, i) for lib in HOLDOUT_LIBS for i in range(30)])
    big = pd.concat([meta, extra], ignore_index=True)
    for seed in range(4):
        split = make_holdout_split(big, n_molecules=2, seed=seed, libs=HOLDOUT_LIBS, max_spectra_per_mol=5)
        assert big.loc[split.query_rows].groupby(KEY).size().max() <= 5


def test_holdout_validates_inputs(meta):
    with pytest.raises(ValueError):
        make_holdout_split(meta, n_molecules=3, seed=0, libs=HOLDOUT_LIBS)  # only 2 eligible
    with pytest.raises(ValueError):
        make_holdout_split(meta, n_molecules=0, seed=0, libs=HOLDOUT_LIBS)
    with pytest.raises(ValueError):
        make_holdout_split(meta, n_molecules=1, seed=0, libs=HOLDOUT_LIBS, max_spectra_per_mol=0)


def test_np_and_holdout_splits_are_disjoint(meta):
    np_split = make_np_split(meta)
    holdout = make_holdout_split(meta, n_molecules=2, seed=0, libs=HOLDOUT_LIBS)
    assert not np_split.query_keys & holdout.query_keys


def test_split_roundtrip_and_dataset_check(tmp_path, meta):
    split = make_np_split(meta)
    path = tmp_path / "s.npz"
    split.save(path)
    loaded = Split.load(path)
    assert loaded == split
    with pytest.raises(ValueError):
        loaded.reference_rows(meta.iloc[:-1], "S1")  # different dataset length


def test_meta_without_metric_key_is_rejected(meta):
    with pytest.raises(ValueError):
        make_np_split(meta.drop(columns=[KEY]))
