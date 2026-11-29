"""Kaggle inference v2: library cosine + PubChem documentation, ranked by the learned ranker.

Runs offline. Inputs: the competition data, the public dataset
dmitriigluzdov/casmi26-pubchem-popularity-prior (PubChem tier) and our private code dataset
(`src/casmi`, `structures.parquet`, `ranker.txt`, optional `fpmodel.pt`). With `fpmodel.pt`
present, candidates also get the fingerprint-model score (and the embedding score for a
dual-head checkpoint); RDKit is then installed offline from
the metric's wheel dataset (metric/rdkit-2026-3-3-wheel) when the image lacks it. Locally, set CASMI_COMP_DIR, CASMI_CODE_DIR,
CASMI_PUBCHEM_DIR and CASMI_OUT.
"""

import importlib
import logging
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd


def _find_dir(env: str, marker: str) -> Path:
    if os.environ.get(env):
        return Path(os.environ[env])
    hits = sorted({h.parent for h in Path("/kaggle/input").rglob(marker)})
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one directory with {marker} under /kaggle/input, found {hits}")
    return hits[0]


COMP = _find_dir("CASMI_COMP_DIR", "test.parquet")
CODE = _find_dir("CASMI_CODE_DIR", "structures.parquet")
PUBCHEM = _find_dir("CASMI_PUBCHEM_DIR", "pc_ik14.npy")
OUT = Path(os.environ.get("CASMI_OUT", "/kaggle/working/submission.csv"))
sys.path.insert(0, str(CODE / "src"))

import lightgbm as lgb  # noqa: E402

from casmi.candidates import CAP, PPM, merge_tables, pubchem_table  # noqa: E402
from casmi.chem import in_any_window, neutral_mass  # noqa: E402
from casmi.fusion import library_gate  # noqa: E402
from casmi.library_search import LibrarySearch  # noqa: E402
from casmi.peak_io import iter_top_k, read_top_k  # noqa: E402
from casmi.peaks import TOP_K  # noqa: E402
from casmi.pubchem import CandidateDB  # noqa: E402
from casmi.ranker import add_features  # noqa: E402
from casmi.scoring import MAX_RANK  # noqa: E402
from casmi.submission import fill_by_mass, to_frame  # noqa: E402

log = logging.getLogger("predict")


# Best library match goes to rank 1 when its cosine reaches this; >1 disables. Off by default:
# with analog features the ranker alone beat the gate in CV (mix 0.618 vs 0.585).
GATE_TAU = float(os.environ.get("CASMI_GATE_TAU", "2.0"))
# Ranker file in the code dataset; probes ship extra rankers next to the default one.
RANKER_FILE = os.environ.get("CASMI_RANKER", "ranker.txt")
FP_FILE = os.environ.get("CASMI_FPMODEL", "fpmodel.pt")  # spectrum model shipped in the code dataset
# Second spectrum model (casmi.abo FPNet bank, comma-separated checkpoints) -> tani2/emb2; empty disables.
FPNET_FILES = [f for f in os.environ.get("CASMI_FPNET", "").split(",") if f]
# Second stage: rerank each molecule's top candidates by fragment evidence (casmi.fragments); 0 disables.
USE_FRAGMENTS = os.environ.get("CASMI_FRAGMENTS", "1") != "0"
FRAG_BUDGET_S = int(os.environ.get("CASMI_FRAG_BUDGET_S", "5400"))  # notebook limit is 9 h; the rest takes ~15 min
FRAG_W = float(os.environ.get("CASMI_FRAG_W", "0.6"))  # fragment rerank weight (casmi.fragments.FRAG_WEIGHT)
# Best-documented PubChem structures kept per molecule window (probes widen it for low-documented answers).
PUBCHEM_CAP = int(os.environ.get("CASMI_CAP", str(CAP)))
# Diagnostic probe: rank by PubChem documentation alone (no spectrum evidence, no fragment stage).
POP_ONLY = os.environ.get("CASMI_POP_ONLY", "0") == "1"
LAYOUT = os.environ.get("CASMI_LAYOUT", "")  # "pool_first": casmi.layout, PubChem-only rows at CASMI_SLOTS
SLOTS = tuple(int(x) for x in os.environ.get("CASMI_SLOTS", "2,4,6,8,10").split(",") if x)
ANALOG_K, ANALOG_N = 20, 10  # analog spectra per query spectrum, analog structures per molecule
# Entropy stage (casmi.entropy): analog rows kept per query and method (CV keeps 500 of other structures; a
# larger k here covers the query's own structure too), analog structures per molecule (as in CV).
ENTROPY_K, ENTROPY_N = int(os.environ.get("CASMI_ENTROPY_K", "2000")), 20
# Engine 2 (casmi.engine2.runtime): rows file in the code dataset its rankers are fitted on, empty disables;
# fused with this ranker's order by 1/(k + r1) + w/(k + r2) on the metric key.
E2_ROWS = os.environ.get("CASMI_E2_ROWS", "")
E2_W, E2_K = float(os.environ.get("CASMI_E2_W", "0.5")), float(os.environ.get("CASMI_E2_K", "0.5"))  # fuse_engines.py
_TRAIN_PEAKS: dict = {}


def ensure_rdkit() -> None:
    try:
        import rdkit  # noqa: F401
    except ImportError:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(w for w in Path("/kaggle/input").rglob("rdkit-*.whl") if tag in w.name)
        if not wheels:
            raise
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheels[-1])])
        importlib.invalidate_caches()
        import rdkit  # noqa: F401  (fail here, not deep inside a worker)


def ensure_ms_entropy() -> None:
    """ms_entropy (Flash entropy search) from the wheel in the code dataset when the image lacks it."""
    try:
        import ms_entropy  # noqa: F401
    except ImportError:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(w for w in CODE.rglob("ms_entropy-*.whl") if tag in w.name)
        if not wheels:
            raise RuntimeError(f"ms_entropy is missing and there is no {tag} wheel under {CODE}") from None
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheels[-1])])
        importlib.invalidate_caches()
        import ms_entropy  # noqa: F401


def train_peaks(structures: pd.DataFrame):
    """Train rows with a metric key (frame with ik14c, mass, mode, precursor) and their top-k peaks, read once."""
    if not _TRAIN_PEAKS:
        train = pd.read_parquet(COMP / "train.parquet", columns=["normalized_smiles", "ionization_mode", "precursor_mz"])
        train = train.join(structures[["ik14c", "mass"]], on="normalized_smiles")
        keep = train["ik14c"].notna().to_numpy()
        slot = np.cumsum(keep) - 1
        ref_mz = np.zeros((int(keep.sum()), TOP_K), dtype=np.float32)
        ref_int = np.zeros_like(ref_mz)
        for i, (mz, inten) in enumerate(iter_top_k(COMP / "train.parquet")):
            if keep[i]:
                ref_mz[slot[i]], ref_int[slot[i]] = mz, inten
        _TRAIN_PEAKS.update(ref=train[keep], mz=ref_mz, it=ref_int)
    return _TRAIN_PEAKS["ref"], _TRAIN_PEAKS["mz"], _TRAIN_PEAKS["it"]


def entropy_features(t: pd.DataFrame, packed: np.ndarray, structures: pd.DataFrame, test: pd.DataFrame,
                     q_mz: np.ndarray, q_int: np.ndarray, masses: pd.Series, raw_key: pd.Series) -> pd.DataFrame:
    """Entropy library and analog features (casmi.entropy_features), same code as scripts/build_entropy_features.py."""
    ensure_ms_entropy()
    from casmi.entropy import EntropyIndex, search_records
    from casmi.entropy_features import ANA_COLS, LIB_COLS, candidate_features
    from casmi.fingerprints import N_BITS, morgan_packed

    start = time.time()
    ref, ref_mz, ref_int = train_peaks(structures)
    ref_rows = ref.index.to_numpy()  # positions in train.parquet (RangeIndex), the record labels
    ref_mode = ref["ionization_mode"].astype(str).to_numpy()
    q_mode = test["ionization_mode"].astype(str).to_numpy()
    q_mass = test["molecule_id"].map(masses).to_numpy(dtype=np.float64)
    q_prec = test["precursor_mz"].to_numpy(dtype=np.float64)
    parts = []
    for m in np.unique(q_mode):
        lib, q = np.flatnonzero(ref_mode == m), np.flatnonzero(q_mode == m)
        if len(lib) == 0:
            log.warning("entropy %s: no library spectra in this mode; its molecules get no entropy features", m)
            continue
        idx = EntropyIndex(ref_mz[lib], ref_int[lib], ref["precursor_mz"].to_numpy()[lib])
        allowed = np.ones(len(lib), dtype=bool)
        parts.append(search_records(idx, ref_rows[lib], ref["mass"].to_numpy()[lib], q, q_prec[q], q_mz[q], q_int[q],
                                    q_mass[q], allowed, {"test": allowed}, ENTROPY_K, PPM))
        log.info("entropy %s: %d library spectra, %d queries (%.0fs)", m, len(lib), len(q), time.time() - start)
        del idx
    rec = pd.concat(parts, ignore_index=True)
    used = np.unique(rec["ref_row"])
    ref_key = ref["ik14c"].reindex(used)
    smiles = ref.loc[used].groupby("ik14c")["normalized_smiles"].min()
    fps = dict(zip(smiles.index, morgan_packed(smiles.tolist(), n_jobs=os.cpu_count() or 1)))
    q_mol = pd.Series(test["molecule_id"].to_numpy(), index=np.arange(len(test)))
    feats = candidate_features(t["molecule_id"].to_numpy(), t["ik14"].to_numpy(), packed, rec[rec["kind"] == "win"],
                               rec[rec["kind"] == "test"], q_mol, ref_key, raw_key, pd.Index(list(fps)),
                               lambda ks: np.stack([fps[k] for k in ks]), ENTROPY_N, N_BITS)
    log.info("entropy features: %d records, %d analog structures, ent_max set on %d rows (%.0fs)", len(rec), len(fps),
             int(feats["ent_max"].notna().sum()), time.time() - start)
    return feats[list(LIB_COLS + ANA_COLS)]


def spectral_scores(t: pd.DataFrame, packed: np.ndarray, test: pd.DataFrame, q_mz: np.ndarray, q_int: np.ndarray) -> dict:
    """Per-candidate spectral-model scores: `tani` (continuous Tanimoto to the molecule's predicted
    fingerprint) and, for a dual-head checkpoint, `emb` (spectrum . structure embedding)."""
    import torch

    ensure_rdkit()
    from casmi.contrastive import embed_structures, load_dual, molecule_outputs
    from casmi.fingerprints import N_BITS, tanimoto_to_probs
    from casmi.fpmodel import adduct_index, featurize, load_model, molecule_probs

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = CODE / FP_FILE
    dual = "struct_state" in torch.load(path, map_location="cpu")
    adducts = test["adduct"].astype(str).to_numpy()
    prec = test["precursor_mz"].to_numpy(np.float64)
    mass = np.array([neutral_mass(p, a) for p, a in zip(prec, adducts)])
    ids = test["molecule_id"].to_numpy()
    if dual:
        model, senc = load_dual(path, dev)
        arrays = (q_mz, q_int, prec.astype(np.float32), adduct_index(adducts), mass.astype(np.float32))
        x = featurize(*(torch.from_numpy(np.ascontiguousarray(a)).to(dev) for a in arrays))
        mols, p, e = molecule_outputs(model, ids, x)
        probs, embs = pd.DataFrame(p, index=mols), pd.DataFrame(e, index=mols)
    else:
        probs, embs = molecule_probs(load_model(path, dev), ids, q_mz, q_int, prec, adducts, mass, dev), None
    n_bits = N_BITS
    if torch.load(path, map_location="cpu").get("fp_kind", "morgan") == "mfp":  # casmi.multifp target
        from casmi.multifp import selected_packed

        mfp_idx = np.load(CODE / "mfp_bits.npy")
        packed = selected_packed(t["smiles"].fillna("").tolist(), mfp_idx, n_jobs=os.cpu_count() or 1)
        n_bits = probs.shape[1]  # the padded packbits width the model was trained on (as in CV scoring)
        log.info("multifp candidate bits: %d rows x %d bits (%d selected)", len(packed), n_bits, len(mfp_idx))
    out = {"tani": np.zeros(len(t), dtype=np.float32)}
    if dual:
        out["emb"] = np.zeros(len(t), dtype=np.float32)
    for mol, idx in t.groupby("molecule_id", sort=False).indices.items():
        bits = np.unpackbits(packed[idx], axis=1)[:, :n_bits]
        out["tani"][idx] = tanimoto_to_probs(probs.loc[mol].to_numpy(np.float32), bits)
        if dual:
            out["emb"][idx] = embed_structures(senc, bits, dev) @ embs.loc[mol].to_numpy(np.float32)
    log.info("spectral scores (%s) for %d candidates", ", ".join(out), len(t))
    return out


def fpnet_scores(t: pd.DataFrame, test_path: Path) -> tuple[dict, dict]:
    """Second-model scores from the FPNet bank (casmi.abo): `tani2` (continuous Tanimoto to sigmoid of the
    molecule logits) and `emb2` (candidate bits . logits), as in scripts/score_candidates_fpnet.py."""
    import torch

    ensure_rdkit()
    from casmi.abo import fpnet
    from casmi.abo.fingerprints import selected_packed
    from casmi.abo.inference import molecule_logits, read_spectra
    from casmi.fingerprints import tanimoto_to_probs

    start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bank = fpnet.ModelBank([str(CODE / f) for f in FPNET_FILES], dev)
    spectra = read_spectra(test_path)
    ids = pd.read_parquet(test_path, columns=["molecule_id"])["molecule_id"].to_numpy()
    z = molecule_logits(bank, spectra, {m: np.flatnonzero(ids == m) for m in np.unique(ids)})
    log.info("fpnet logits for %d molecules (%s, %.0fs)", len(z), dev, time.time() - start)
    fp_bits = np.load(CODE / "fp_bits.npy")
    packed = selected_packed(t["smiles"].fillna("").tolist(), fp_bits, n_jobs=os.cpu_count() or 1)
    log.info("fpnet candidate bits: %d rows x %d bits (%.0fs)", len(packed), bank.nbits, time.time() - start)
    out = {"tani2": np.full(len(t), np.nan, np.float32), "emb2": np.full(len(t), np.nan, np.float32)}
    for mol, idx in t.groupby("molecule_id", sort=False).indices.items():
        if mol not in z:
            continue
        bits = np.unpackbits(packed[idx], axis=1)[:, : bank.nbits].astype(np.float32)
        zm = z[mol].astype(np.float32)
        out["tani2"][idx] = tanimoto_to_probs(1.0 / (1.0 + np.exp(-np.clip(zm, -30, 30))), bits)
        out["emb2"][idx] = bits @ zm
    return out, z


def analog_features(t: pd.DataFrame, packed: np.ndarray, structures: pd.DataFrame, test: pd.DataFrame,
                    q_mz: np.ndarray, q_int: np.ndarray) -> pd.DataFrame:
    """Analog support (casmi.analogs): each molecule's closest train spectra at any mass, and each
    candidate's Tanimoto to those analog structures. Same settings as scripts/build_analog_features.py."""
    from casmi.analogs import analog_table, candidate_features
    from casmi.fingerprints import N_BITS, morgan_packed

    ref, ref_mz, ref_int = train_peaks(structures)
    log.info("analog reference: %d spectra", len(ref))
    ana = analog_table(test["molecule_id"].to_numpy(), test["ionization_mode"].astype(str).to_numpy(), q_mz, q_int,
                       ref["ik14c"].to_numpy(), ref["ionization_mode"].astype(str).to_numpy(), ref_mz, ref_int,
                       k=ANALOG_K, n=ANALOG_N)
    smiles = ref[ref["ik14c"].isin(set(ana["key"]))].groupby("ik14c")["normalized_smiles"].min()
    fps = dict(zip(smiles.index, morgan_packed(smiles.tolist())))
    log.info("analogs: %d molecules, %d structures, median best cos %.3f", ana["molecule_id"].nunique(), len(fps),
             ana.groupby("molecule_id")["cos"].max().median() if len(ana) else float("nan"))
    return candidate_features(t["molecule_id"].to_numpy(), packed, ana, fps, N_BITS)


class _EmbRows:
    """Rows `pos` of the embedding memmap, read one dense_top chunk at a time."""

    def __init__(self, emb: np.ndarray, pos: np.ndarray):
        self.emb, self.pos = emb, pos

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, sl: slice) -> np.ndarray:
        return np.asarray(self.emb[self.pos[sl]])


def dreams_analog_features(t: pd.DataFrame, packed: np.ndarray, structures: pd.DataFrame, test: pd.DataFrame,
                           q_mz: np.ndarray, q_int: np.ndarray) -> pd.DataFrame:
    """Analog support by DreaMS embedding cosine (dana_*), positive mode only. Same settings as
    scripts/build_analog_features.py --sim dreams; train embeddings come from the DreaMS dataset."""
    import torch

    from casmi.analogs import candidate_features, dense_top, molecule_analogs
    from casmi.dreams import embed, load_model
    from casmi.fingerprints import N_BITS, morgan_packed

    start = time.time()
    ddir = _find_dir("CASMI_DREAMS_DIR", "train_pos_emb.npy")
    emb = np.load(ddir / "train_pos_emb.npy", mmap_mode="r")
    rows = np.load(ddir / "train_pos_rows.npy")
    ref = train_peaks(structures)[0]
    ref = ref[ref["ionization_mode"].astype(str).to_numpy() == "positive"]
    pos = np.minimum(np.searchsorted(rows, ref.index.to_numpy()), len(rows) - 1)
    has = rows[pos] == ref.index.to_numpy()
    ref, pos = ref[has], pos[has]
    qs = np.flatnonzero(test["ionization_mode"].astype(str).to_numpy() == "positive")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    q_emb = embed(load_model(ddir / "dreams_embedding.pt", dev), q_mz[qs], q_int[qs],
                  test["precursor_mz"].to_numpy(np.float64)[qs], dev, batch=64)
    log.info("dreams: %d query spectra embedded, %d references (%.0fs)", len(qs), len(ref), time.time() - start)
    idx, cos = dense_top(q_emb, _EmbRows(emb, pos), ANALOG_K)
    ana = molecule_analogs(test["molecule_id"].to_numpy()[qs], idx, cos, ref["ik14c"].to_numpy(), ANALOG_N)
    smiles = ref[ref["ik14c"].isin(set(ana["key"]))].groupby("ik14c")["normalized_smiles"].min()
    fps = dict(zip(smiles.index, morgan_packed(smiles.tolist())))
    log.info("dreams analogs: %d molecules, median best cos %.3f (%.0fs)", ana["molecule_id"].nunique(),
             ana.groupby("molecule_id")["cos"].max().median() if len(ana) else float("nan"), time.time() - start)
    feats = candidate_features(t["molecule_id"].to_numpy(), packed, ana, fps, N_BITS)
    return feats.rename(columns={"ana_max": "dana_max", "ana_w": "dana_w", "ana_cos": "dana_cos"})


def library_scores(structures: pd.DataFrame, queries: pd.DataFrame):
    """Library cosine table, plus the query peaks (q_mz, q_int) for later stages."""
    train = pd.read_parquet(COMP / "train.parquet", columns=["normalized_smiles", "ionization_mode"])
    train = train.join(structures, on="normalized_smiles")
    ref_rows = np.flatnonzero(in_any_window(train["mass"].to_numpy(), queries["mass"].to_numpy(), PPM))
    log.info("reference rows in mass windows: %d", len(ref_rows))
    ref_mz, ref_int = read_top_k(COMP / "train.parquet", ref_rows)
    q_peaks = list(iter_top_k(COMP / "test.parquet"))
    q_mz, q_int = np.stack([p[0] for p in q_peaks]), np.stack([p[1] for p in q_peaks])
    ref = pd.DataFrame(
        {
            "ik14c": train["ik14c"].to_numpy()[ref_rows],
            "smiles": train["normalized_smiles"].to_numpy()[ref_rows],
            "mass": train["mass"].to_numpy()[ref_rows],
            "ionization_mode": train["ionization_mode"].astype(str).to_numpy()[ref_rows],
        }
    )
    return LibrarySearch(ref, ref_mz, ref_int, ppm=PPM).score_table(queries, q_mz, q_int), q_mz, q_int


def fragment_stage(t: pd.DataFrame, score: np.ndarray, test: pd.DataFrame, q_mz: np.ndarray,
                   q_int: np.ndarray) -> np.ndarray:
    """Rerank each molecule's top candidates with the depth-weighted fragment score."""
    from multiprocessing import Pool

    ensure_rdkit()
    from casmi.fragments import rerank, smiles_fragw, top_mask

    start = time.time()
    spectra: dict[str, list] = {}
    for i, (mol, prec, mode) in enumerate(zip(test["molecule_id"], test["precursor_mz"], test["ionization_mode"].astype(str))):
        spectra.setdefault(mol, []).append((q_mz[i], q_int[i], float(prec), mode.lower().startswith("pos")))
    mask = top_mask(t["molecule_id"].to_numpy(), score)
    rows = t.loc[mask, ["molecule_id", "smiles"]]
    jobs = [(s, spectra.get(m, [])) for m, s in zip(rows["molecule_id"], rows["smiles"])]
    vals = np.full(len(jobs), np.nan)
    with Pool(len(os.sched_getaffinity(0))) as pool:
        for k, v in enumerate(pool.imap(smiles_fragw, jobs, chunksize=32)):
            vals[k] = v
            if time.time() - start > FRAG_BUDGET_S:  # the rest stays NaN (z = 0): ranker order
                log.warning("fragment stage hit its %ds budget after %d of %d candidates", FRAG_BUDGET_S, k + 1, len(jobs))
                pool.terminate()
                break
    fragw = np.full(len(t), np.nan)
    fragw[mask] = vals
    log.info("fragment stage: %d candidates scored, %d missing (%.0fs)", int(mask.sum()),
             int(np.isnan(fragw[mask]).sum()), time.time() - start)
    return rerank(t["molecule_id"].to_numpy(), score, fragw, FRAG_W)


def engine2_fused(t: pd.DataFrame, structures: pd.DataFrame, zlog: dict) -> pd.DataFrame:
    """Engine 2 candidates fused with this ranker's order; returns the fused table and its scores."""
    if not zlog:
        raise RuntimeError("Engine 2 rankers were fitted with FPNet logits: set CASMI_FPNET")
    sys.modules.setdefault("pv_fp", types.SimpleNamespace(molecule_logits=lambda *a, **k: None))
    from casmi.engine2 import runtime

    _TRAIN_PEAKS.clear()  # the engine loads its own raw-peak library (~3.5 GB)
    start = time.time()
    pool = runtime.PoolByKey(CODE / "abo-v2-pool")
    smi = pd.read_parquet(COMP / "train.parquet", columns=["normalized_smiles"])["normalized_smiles"]
    row_keys = smi.map(structures["ik14c"].groupby(level=0).first()).to_numpy(dtype=object)
    recs = runtime.channels(COMP / "test.parquet", COMP / "train.parquet", row_keys, pool)
    pvm, ours = runtime.fit_rankers(CODE / E2_ROWS)
    e2 = runtime.score(recs, pool, zlog, pvm, ours, os.cpu_count() or 1)
    e1 = t.rename(columns={"ik14": "key"})[["molecule_id", "key", "smiles", "score"]]
    if os.environ.get("CASMI_E2_DUMP"):  # local debugging: both engines' tables
        e1.to_parquet(os.environ["CASMI_E2_DUMP"] + "_e1.parquet"), e2.to_parquet(os.environ["CASMI_E2_DUMP"] + "_e2.parquet")
    f = runtime.fuse(e1, e2, E2_W, E2_K)
    log.info("engine2 fused (w %.2f, k %.0f): %d rows, %d engine-2-only, %.0fs", E2_W, E2_K, len(f),
             int((~f.set_index(["molecule_id", "key"]).index.isin(e1.set_index(["molecule_id", "key"]).index)).sum()),
             time.time() - start)
    f = f.sort_values("molecule_id", kind="stable").reset_index(drop=True)
    f["cos"] = np.nan  # the library gate stays off on fused rows (CV fused without it)
    return f, f["fused"].to_numpy()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    structures = pd.read_parquet(CODE / "structures.parquet").set_index("normalized_smiles")
    test = pd.read_parquet(COMP / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz", "ionization_mode"])
    queries = pd.DataFrame(
        {
            "molecule_id": test["molecule_id"].to_numpy(),
            "mass": [neutral_mass(p, a) for p, a in zip(test["precursor_mz"], test["adduct"])],
            "ionization_mode": test["ionization_mode"].astype(str).to_numpy(),
        }
    )
    log.info("test: %d spectra, %d molecules", len(test), test.molecule_id.nunique())
    masses = queries.groupby("molecule_id")["mass"].median()

    lib, q_mz, q_int = library_scores(structures, queries)
    pc = pubchem_table(CandidateDB.open(PUBCHEM), masses.dropna(), cap=PUBCHEM_CAP, with_smiles=True)
    log.info("pubchem cap %d: %d candidate rows", PUBCHEM_CAP, len(pc))
    raw_key = structures.dropna(subset=["ik14c"]).drop_duplicates("ik14c").set_index("ik14c")["inchikey14"]
    t = merge_tables(pc, lib, raw_key)
    t["smiles"] = t["pc_smiles"].fillna(t["lib_smiles"])  # PubChem SMILES first, as in CV fingerprints
    t = t.dropna(subset=["smiles"]).reset_index(drop=True)
    boosters = [lgb.Booster(model_file=str(CODE / f)) for f in RANKER_FILE.split(",")]  # several = seed bag
    booster = boosters[0]
    log.info("ranker %s: %d features", RANKER_FILE, booster.num_feature())
    use_fp = (CODE / FP_FILE).exists()
    use_analogs = any(f.startswith("ana_") for f in booster.feature_name())
    use_entropy = any(f.startswith(("ent_", "eana_")) for f in booster.feature_name())
    use_danalogs = any(f.startswith("dana_") for f in booster.feature_name())
    if use_entropy:
        ensure_ms_entropy()  # fail now, not hours later inside the entropy stage
    if use_fp or use_analogs or use_entropy or use_danalogs:
        ensure_rdkit()
        from casmi.fingerprints import morgan_packed

        packed = morgan_packed(t["smiles"].fillna("").tolist(), n_jobs=os.cpu_count() or 1)
        if use_fp:
            t = t.assign(**spectral_scores(t, packed, test, q_mz, q_int))
        if use_analogs:
            t = t.assign(**analog_features(t, packed, structures, test, q_mz, q_int))
        if use_danalogs:
            t = t.assign(**dreams_analog_features(t, packed, structures, test, q_mz, q_int))
        if use_entropy:
            feats = entropy_features(t, packed, structures, test, q_mz, q_int, masses, raw_key)
            t = t.assign(**{c: feats[c].to_numpy() for c in feats.columns})
    zlog: dict = {}
    if FPNET_FILES:
        cols, zlog = fpnet_scores(t, COMP / "test.parquet")
        t = t.assign(**cols)
    t = add_features(t)
    for col in ("tani", "emb", "ana_max", "tani2", "ent_max", "eana_w3", "dana_max"):
        if col in booster.feature_name() and t[col].isna().all():
            raise RuntimeError(f"{RANKER_FILE} expects {col} scores but fpmodel.pt does not provide them")
    if os.environ.get("CASMI_DUMP"):  # local debugging: the full feature table
        t.drop(columns=["pc_smiles", "lib_smiles", "smiles"], errors="ignore").to_parquet(os.environ["CASMI_DUMP"])
    score = np.mean([b.predict(t[booster.feature_name()]) for b in boosters], axis=0)
    if POP_ONLY:
        score = t["pop"].fillna(-1.0).to_numpy(np.float64)
        log.info("POP_ONLY: ranking by documentation alone")
    elif USE_FRAGMENTS:
        try:
            score = fragment_stage(t, score, test, q_mz, q_int)
        except Exception:  # noqa: BLE001 - fall back to the ranker order rather than lose the submission
            log.exception("fragment stage failed; keeping the ranker scores")
    if E2_ROWS and not POP_ONLY:  # fused on the order the CV fusion saw: ranker + fragments, before layout/gate
        try:
            t, score = engine2_fused(t.assign(score=score), structures, zlog)
        except Exception:  # noqa: BLE001 - keep Engine 1 alone rather than lose the submission
            log.exception("engine2 stage failed; keeping the engine 1 order")
    if LAYOUT == "pool_first":
        from casmi.layout import pool_first, pool_mask

        try:
            in_pool = pool_mask(t["lib_key"], t["np"])
            score = pool_first(t["molecule_id"].to_numpy(), score, in_pool, SLOTS)
            log.info("pool-first layout, PubChem slots %s: %.1f%% of rows in the pool", SLOTS, 100 * in_pool.mean())
        except Exception:  # noqa: BLE001 - keep the scored order rather than lose the submission
            log.exception("pool-first layout failed; keeping the scored order")
    t["score"] = library_gate(t, score, GATE_TAU)
    log.info("library gate tau %.2f: %d molecules gated", GATE_TAU, t.loc[t["score"] > 1e5, "molecule_id"].nunique())
    t = t.sort_values(["molecule_id", "score"], ascending=[True, False], kind="stable")
    ids = sorted(test["molecule_id"].unique())
    ranked = {m: [] for m in ids}  # molecules without any candidate still get filled below
    ranked.update({m: g["smiles"].head(MAX_RANK).tolist() for m, g in t.groupby("molecule_id", sort=True)})
    log.info("candidates: %d rows, molecules with candidates %d", len(t), len(ranked))

    pool = structures.reset_index().dropna(subset=["mass"]).drop_duplicates("ik14c")[["normalized_smiles", "mass"]]
    ranked = fill_by_mass(ranked, masses.to_dict(), pool.rename(columns={"normalized_smiles": "smiles"}))
    to_frame(ranked, ids).to_csv(OUT, index=False)
    log.info("wrote %s (%d molecules)", OUT, len(ids))


if __name__ == "__main__":
    main()
