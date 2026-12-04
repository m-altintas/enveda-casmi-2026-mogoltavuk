"""Score candidate structures by ICEBERG or GLACIER forward-predicted spectra (run in casmi-2026-iceberg).

Inputs come from scripts/iceberg_export.py. For every (candidate, query-spectrum condition) the
ICEBERG joint model (MassSpecGym-trained weights in models/iceberg_msg) predicts a spectrum, which is
compared with the measured spectrum by a ppm-tolerance cosine on raw and sqrt intensities.
Conditions are (adduct, collision energy, instrument); unknown energies stay NaN, which ICEBERG
handles with its merged collision embedding.

Writes results/iceberg_<jobs-stem>.parquet: molecule_id, sid, ice_cos, ice_cos_sqrt (mean over
the molecule's spectra) and ice_cos_max. Partial results are checkpointed so the run can resume.

`--model glacier` uses the single GLACIER checkpoint (models/glacier_msg, MassSpecGym weights,
[M+H]+ only) and writes results/glacier_<jobs-stem>.parquet with the same columns. The checkpoint
is read with torch.load(weights_only=True) and loaded into a freshly built model, so no pickled
code from the download is executed.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ms_pred.glacier.joint_model import JointModel as GlacierModel
from ms_pred.iceberg.joint_model import JointModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # casmi needs py3.12, this env is 3.11
from casmi.forward import merge_peaks, tolerance_cosine  # noqa: E402

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
WEIGHTS = ROOT / "models" / "iceberg_msg"
GLACIER_CKPT = ROOT / "models" / "glacier_msg" / "best.ckpt"


INSTRUMENT_FALLBACK = {"Unknown": "QTOF", "IT-FT": "Orbitrap"}  # timsTOF is a QTOF


def conditions(queries: pd.DataFrame, adducts: set[str], instruments: set[str]) -> pd.DataFrame:
    """Keeps spectra the checkpoint supports, maps unsupported instruments to a fallback and adds
    ce_key (energy rounded to 1 eV, -1 for unknown) to group spectra by condition."""
    inst = queries["instrument"].map(lambda i: i if i in instruments else INSTRUMENT_FALLBACK.get(i, "QTOF"))
    q = queries.assign(instrument=inst, ce_key=queries["ce"].round(0).fillna(-1.0))
    keep = q["adduct"].isin(adducts) & q["instrument"].isin(instruments)
    log.info("%d of %d query spectra have a supported adduct (%s)", keep.sum(), len(q), sorted(adducts))
    return q[keep].reset_index(drop=True)


def load_glacier(path: Path) -> GlacierModel:
    """GLACIER from a plain state-dict checkpoint, without unpickling arbitrary objects."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "training_metadata" not in ckpt:  # bare fine-tuned state dict: same model, MSG declaration
        ckpt["training_metadata"] = torch.load(GLACIER_CKPT, map_location="cpu", weights_only=True)["training_metadata"]
    model = GlacierModel(**ckpt["hyper_parameters"])
    model.load_state_dict(ckpt["state_dict"])
    model.on_load_checkpoint(ckpt)
    return model


def predict_specs(model, smiles: list[str], ce: float, prec: float, adduct: str, instrument: str,
                  device: str, max_nodes: int) -> list[np.ndarray]:
    """Predicted (m/z, intensity) arrays; on CUDA out-of-memory the batch is split in halves."""
    n = len(smiles)
    try:
        if isinstance(model, GlacierModel):
            pred = model.predict_mol(smi=smiles, collision_eng=[ce] * n, adduct=[adduct] * n, device=device,
                                     instrument=[instrument] * n)
            return [s.detach().cpu().numpy() for s in pred["spec"]]
        pred = model.predict_mol(smi=smiles, collision_eng=[ce] * n, precursor_mz=[prec] * n, adduct=[adduct] * n,
                                 instrument=[instrument] * n, threshold=0.0, device=device, max_nodes=max_nodes,
                                 canonical_root_smi=False)
        return [s.detach().cpu().numpy() for s in pred["spec"]]
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if n == 1:
            raise
        h = n // 2
        return (predict_specs(model, smiles[:h], ce, prec, adduct, instrument, device, max_nodes)
                + predict_specs(model, smiles[h:], ce, prec, adduct, instrument, device, max_nodes))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", required=True, help="results/iceberg_jobs*.parquet")
    ap.add_argument("--queries", required=True, help="results/iceberg_queries_*.parquet")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-nodes", type=int, default=100)
    ap.add_argument("--model", choices=("iceberg", "glacier"), default="iceberg")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N molecules (timing)")
    ap.add_argument("--gen-ckpt", type=Path, default=WEIGHTS / "gen" / "best.ckpt")
    ap.add_argument("--inten-ckpt", type=Path, default=WEIGHTS / "inten_contr" / "best.ckpt")
    ap.add_argument("--glacier-ckpt", type=Path, default=GLACIER_CKPT)
    ap.add_argument("--tag", default="", help="suffix for the output name (e.g. a fine-tuned weight set)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.model == "glacier":
        model = load_glacier(args.glacier_ckpt).to(device)
        adducts, instruments = set(model.supported_adducts), set(model.supported_instruments)
    else:
        model = JointModel.from_checkpoints(str(args.gen_ckpt), str(args.inten_ckpt))
        model = model.to(device)
        adducts = set(model.gen_model_obj.supported_adducts) & set(model.inten_model_obj.supported_adducts)
        instruments = set(model.gen_model_obj.supported_instruments) & set(model.inten_model_obj.supported_instruments)
    jobs = pd.read_parquet(RESULTS / args.jobs)
    queries = conditions(pd.read_parquet(RESULTS / args.queries), adducts, instruments)
    mols = sorted(set(jobs["molecule_id"]) & set(queries["molecule_id"]))
    if args.limit:
        mols = mols[: args.limit]
    out_path = RESULTS / f"{args.model}{args.tag}_{Path(args.jobs).stem.removeprefix('iceberg_jobs')}.parquet"
    ckpt = out_path.with_suffix(".partial.parquet")
    done = pd.read_parquet(ckpt) if ckpt.exists() and not args.limit else pd.DataFrame()
    finished = set(done["molecule_id"]) if len(done) else set()
    rows: list[dict] = done.to_dict("records") if len(done) else []
    jobs_by_mol = dict(tuple(jobs.groupby("molecule_id")))
    q_by_mol = dict(tuple(queries.groupby("molecule_id")))
    start, n_pred, failed = time.time(), 0, 0
    for k, mol in enumerate(mols):
        if mol in finished:
            continue
        cand = jobs_by_mol[mol]
        qs = q_by_mol[mol]
        conds = qs.drop_duplicates(["adduct", "ce_key", "instrument"])
        scores = {sid: [] for sid in cand["sid"]}
        for _, c in conds.iterrows():
            spectra = qs[(qs["adduct"] == c["adduct"]) & (qs["ce_key"] == c["ce_key"]) & (qs["instrument"] == c["instrument"])]
            ce = float(c["ce"]) if np.isfinite(c["ce"]) else float("nan")
            for b in range(0, len(cand), args.batch_size):
                part = cand.iloc[b: b + args.batch_size]
                n = len(part)
                try:
                    specs = predict_specs(model, part["smiles"].tolist(), ce, float(c["precursor_mz"]),
                                          c["adduct"], c["instrument"], device, args.max_nodes)
                except Exception as exc:  # unparsable structure etc.: skip the batch
                    failed += n
                    log.warning("%s %s: %s", mol, c["adduct"], exc)
                    continue
                n_pred += n
                for sid, spec in zip(part["sid"], specs):
                    pmz, pit = merge_peaks(spec)
                    for _, s in spectra.iterrows():
                        scores[sid].append((tolerance_cosine(s["mz"], s["inten"], pmz, pit),
                                            tolerance_cosine(s["mz"], np.sqrt(s["inten"]), pmz, np.sqrt(pit))))
        for sid, sc in scores.items():
            a = np.array(sc, dtype=float).reshape(-1, 2)
            ok = np.isfinite(a[:, 0])
            rows.append(dict(molecule_id=mol, sid=sid,
                             ice_cos=float(a[ok, 0].mean()) if ok.any() else np.nan,
                             ice_cos_sqrt=float(a[ok, 1].mean()) if ok.any() else np.nan,
                             ice_cos_max=float(a[ok, 0].max()) if ok.any() else np.nan))
        if (k + 1) % 20 == 0:
            el = time.time() - start
            log.info("%d/%d molecules, %d predictions, %.1f pred/s, %d failed", k + 1, len(mols), n_pred,
                     n_pred / max(el, 1e-9), failed)
            if not args.limit:
                pd.DataFrame(rows).to_parquet(ckpt, index=False)
    res = pd.DataFrame(rows)
    target = out_path.with_suffix(".limit.parquet") if args.limit else out_path
    res.to_parquet(target, index=False)
    log.info("wrote %s: %d rows, %d predictions in %.0fs (%d failed)", target.name, len(res), n_pred,
             time.time() - start, failed)


if __name__ == "__main__":
    main()
