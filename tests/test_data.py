import pandas as pd
import pytest

from casmi.data import META_COLUMNS, load_train_meta


def _write(tmp_path):
    train = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "AAAX", "BBBB"],
            "normalized_smiles": ["CCO", "OCC", "bad"],
            "ingest_lib": ["gnps", "riken", "gnps"],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
            "precursor_mz": [47.05, 47.05, 45.03],
            "precursor_error_ppm": [0.1, 0.2, 0.3],
            "num_peaks": [3, 4, 5],
            "ionization_mode": ["positive", "positive", "negative"],
            "ms2_mzs": [[1.0], [2.0], [3.0]],
        },
        index=[10, 11, 12],
    )
    keys = pd.DataFrame({"normalized_smiles": ["CCO", "OCC", "bad"], "ik14c": ["AAAA", "AAAA", None]})
    train.to_parquet(tmp_path / "train.parquet")
    keys.to_parquet(tmp_path / "keys.parquet", index=False)
    return tmp_path / "train.parquet", tmp_path / "keys.parquet"


def test_load_train_meta_adds_metric_key_and_positional_index(tmp_path):
    train, keys = _write(tmp_path)
    meta = load_train_meta(train, keys)
    assert meta.index.equals(pd.RangeIndex(3))
    assert meta["ik14c"].tolist()[:2] == ["AAAA", "AAAA"]
    assert pd.isna(meta["ik14c"].iloc[2])
    assert set(META_COLUMNS) < set(meta.columns) and "ms2_mzs" not in meta.columns
    assert isinstance(meta["adduct"].dtype, pd.CategoricalDtype)


def test_load_train_meta_requires_canonical_keys(tmp_path):
    train, _ = _write(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_train_meta(train, tmp_path / "missing.parquet")
