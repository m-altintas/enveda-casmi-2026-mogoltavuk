"""Where does a spectrum model's gain get lost in the ranker? (holdout S2, out-of-fold, no fragment stage)

Per molecule: reciprocal rank of the answer by documentation only (`pop`), by each model's embedding
score alone over the full S2 candidate table, and by each model's out-of-fold ranker. Molecules are
bucketed by the answer's documentation rank in its PubChem window. For molecules the new model's
embedding puts at rank 1 but its ranker does not, reports whether the ranker's top candidate is
better documented than the answer.

Example:
    python scripts/diagnose_spectral_dilution.py --old v1=_oof:fpdual_v1 --new mfp=_oofmfp:fpdual_mfp_e4
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from cv_docweight import HOLD, rr  # noqa: E402

from casmi.data import ROOT  # noqa: E402
from casmi.splits import Split  # noqa: E402

log = logging.getLogger(__name__)
RESULTS = ROOT / "results"
BUCKETS = [0, 1, 10, 100, np.inf]
BUCKET_NAMES = ["doc rank 1", "2-10", "11-100", ">100 or outside"]


def parse(spec: str) -> tuple[str, str, str]:
    name, rest = spec.split("=", 1)
    tag, model = rest.split(":")
    return name, tag, model


def emb_rr(table: pd.DataFrame, model: str, ids: np.ndarray) -> pd.Series:
    c = pd.read_parquet(RESULTS / f"cands_{model}_{HOLD}.parquet", columns=["molecule", "ik14", "emb"])
    c = c.drop_duplicates(["molecule", "ik14"]).rename(columns={"molecule": "molecule_id"})
    t = table.merge(c, on=["molecule_id", "ik14"], how="left")
    return rr(t, t["emb"].fillna(-np.inf).to_numpy(), ids)


def oof(tag: str) -> pd.DataFrame:
    t = pd.read_parquet(RESULTS / f"oof{tag}_S2.parquet", columns=["molecule_id", "ik14", "hit", "score"])
    return t.sort_values("molecule_id", kind="stable").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", required=True, help="NAME=OOFTAG:MODEL (reference)")
    ap.add_argument("--new", required=True, help="NAME=OOFTAG:MODEL")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    (old, old_tag, old_model), (new, new_tag, new_model) = parse(args.old), parse(args.new)

    ids = np.array(sorted(Split.load(ROOT / "data" / "splits" / f"{HOLD}.npz").truth))
    table = pd.read_parquet(RESULTS / f"table_{HOLD}_S2.parquet", columns=["molecule_id", "ik14", "pop", "hit"])
    table = table.drop_duplicates(["molecule_id", "ik14"]).sort_values("molecule_id", kind="stable").reset_index(drop=True)
    recall = pd.read_parquet(RESULTS / f"pubchem_recall_{HOLD}.parquet").set_index("molecule")
    doc_rank = recall["rank_sid_pmid_10.0"].where(recall["hit_10.0"]).reindex(ids).fillna(np.inf)

    o_old, o_new = oof(old_tag), oof(new_tag)
    d = pd.DataFrame({
        "pop": rr(table, table["pop"].fillna(-1.0).to_numpy(), ids),
        f"emb_{old}": emb_rr(table, old_model, ids), f"emb_{new}": emb_rr(table, new_model, ids),
        f"ranker_{old}": rr(o_old, o_old["score"].to_numpy(), ids), f"ranker_{new}": rr(o_new, o_new["score"].to_numpy(), ids),
    }, index=ids)
    d["bucket"] = pd.cut(doc_rank, BUCKETS, labels=BUCKET_NAMES, right=True)

    summary = d.groupby("bucket", observed=False).mean()
    summary.insert(0, "n", d.groupby("bucket", observed=False).size())
    summary.loc["all"] = [len(d)] + d.drop(columns="bucket").mean().tolist()
    summary["d_emb"] = summary[f"emb_{new}"] - summary[f"emb_{old}"]
    summary["d_ranker"] = summary[f"ranker_{new}"] - summary[f"ranker_{old}"]
    print(summary.round(3).to_string())

    # Molecules the new embedding solves (rank 1) but the new ranker does not.
    lost = d.index[(d[f"emb_{new}"] == 1.0) & (d[f"ranker_{new}"] < 1.0)]
    top = o_new.loc[o_new.groupby("molecule_id")["score"].idxmax(), ["molecule_id", "ik14"]].set_index("molecule_id")
    pop = table.set_index(["molecule_id", "ik14"])["pop"]
    ans = table[table["hit"]].drop_duplicates("molecule_id").set_index("molecule_id")["pop"]
    top_pop = pd.Series([pop.get((m, top.loc[m, "ik14"]), np.nan) if m in top.index else np.nan for m in lost], index=lost)
    more_doc = float((top_pop > ans.reindex(lost)).mean()) if len(lost) else float("nan")
    print(f"\n{new} embedding rank 1 but {new} ranker not: {len(lost)} molecules; "
          f"ranker's top candidate better documented than the answer in {more_doc:.0%}; "
          f"median ranker RR there {d.loc[lost, f'ranker_{new}'].median():.3f}")
    print("by bucket:", d.loc[lost, "bucket"].value_counts().reindex(BUCKET_NAMES).to_dict())
    out = {"summary": summary.round(4).reset_index().to_dict(orient="records"), "lost": len(lost), "lost_more_documented": more_doc}
    (RESULTS / f"dilution_{old}_vs_{new}.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
