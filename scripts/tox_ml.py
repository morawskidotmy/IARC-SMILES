"""Rank theoretical molecules by predicted carcinogenicity, trained on IARC data.

Research/educational exercise built on the IARC-SMILES dataset:

1. A Random Forest on Morgan fingerprints (+ MW/logP/TPSA) is trained on the
   repository's IARC data: Groups 1 + 2A (known/probable human carcinogens)
   as positives, Group 3 ("not classifiable") as negatives. Group 2B is
   excluded as ambiguous.
2. A combinatorial virtual library is enumerated around structural alerts
   (nitrosoureas, nitrosamines, epoxides, aziridines, Michael acceptors,
   2-chloroethyl arms) mixed with metabolic blockers (CF3, sulfone) and
   inert bulk (phenyl, halogen).
3. The model ranks the library; every hit is annotated with its structural
   alerts -- the same alerts used in ICH M7 (Q)SAR triage to keep such
   features OUT of drug candidates and impurities.

This is NOT a validated toxicity predictor. IARC Group 3 means "not
classifiable", not "safe". The point is showing how stacked structural
alerts concentrate predicted carcinogenicity.

Usage: uv run python scripts/tox_ml.py [--top 15] [--max-mw 500]
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"

POSITIVES = ("group1", "group2a")   # known / probable human carcinogens
NEGATIVES = ("group3",)             # "not classifiable" -- best available negative

N_BITS = 2048
RADIUS = 2
RANDOM_STATE = 42

# Scaffolds as dummy-labelled SMILES: [*:k] marks substitution site k.
CORES = [
    ("phenyl", "[*:1]c1ccccc1"),
    ("phenylene-1,4", "[*:1]c1ccc([*:2])cc1"),
    ("phenylene-1,3", "[*:1]c1cccc([*:2])c1"),
    ("phenylene-1,3,5", "[*:1]c1c([*:2])cc([*:3])cc1"),
    ("2-naphthyl", "[*:1]c1ccc2ccccc2c1"),
    ("naphthalene-diyl", "[*:1]c1ccc2cc([*:2])ccc2c1"),
    ("cyclohexyl", "[*:1]C1CCCCC1"),
    ("ethane-diyl", "[*:1]CC[*:2]"),
    ("propane-diyl", "[*:1]CCC[*:2]"),
]

# Substituents; each carries a single dummy atom with atom map 99.
SUBS = [
    ("N-nitrosamine(Me)", "[*:99]N(C)N=O"),
    ("N-nitrosamine(Et)", "[*:99]N(CC)N=O"),
    ("nitroso-chloroethylamine", "[*:99]N(CCCl)N=O"),
    ("nitrosourea-arm", "[*:99]NC(=O)N(N=O)CCCl"),
    ("bis-nitrosourea-arm", "[*:99]N(N=O)C(=O)N(N=O)CCCl"),
    ("2-chloroethyl", "[*:99]CCCl"),
    ("chlorine", "[*:99]Cl"),
    ("glycidyl-epoxide", "[*:99]C1CO1"),
    ("aziridine", "[*:99]N1CC1"),
    ("acrylate-Michael", "[*:99]C=CC(=O)OC"),
    ("acrylamide-Michael", "[*:99]C=CC(=O)N"),
    ("hydrazine", "[*:99]NN"),
    ("anilino", "[*:99]Nc1ccccc1"),
    ("nitro", "[*:99][N+](=O)[O-]"),
    ("CF3-blocker", "[*:99]C(F)(F)F"),
    ("sulfone-blocker", "[*:99]S(=O)(=O)C"),
    ("phenyl-bulk", "[*:99]c1ccccc1"),
    ("hydroxy", "[*:99]O"),
    ("formyl", "[*:99]C=O"),
    ("nitrile", "[*:99]C#N"),
]

# Structural alerts (ICH M7 style) matched on ranked molecules for display.
ALERT_SMARTS = {
    "N-nitroso": "[NX3][NX2]=[OX1]",
    "nitrosourea": "[CX3](=[OX1])[NX3][NX2]=[OX1]",
    "alkyl-halide": "[CX4][Cl,Br,I]",
    "epoxide": "[OX2]1~[CX4]~[CX4]~1",
    "aziridine": "[NX3]1~[CX4]~[CX4]~1",
    "Michael-acceptor": "[CX3]=[CX3][CX3](=[OX1])",
    "nitro": "[NX3](=[OX1])=[OX1]",
    "aryl-amine": "[c][NX3]",
    "hydrazine": "[NX3][NX3]",
    "aldehyde": "[CX3H1](=[OX1])",
}

# Known potent carcinogens for sanity-checking the model's ranking.
CHAMPIONS = {
    "N-nitrosodimethylamine (NDMA, Group 2A)": "CN(C)N=O",
    "N-methyl-N-nitrosourea (MNU, Group 1)": "CNC(=O)NN=O",
    "carmustine / BCNU (Group 2B)": "ClCCNC(=O)N(CCCl)N=O",
    "theoretical dinitrosourea (last session)": "ClCCN(N=O)C(=O)N(N=O)CCCl",
}


def load_group_smiles(path: Path) -> list[str]:
    return [
        line.split("\t")[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def canon(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def load_dataset() -> tuple[list[str], list[int], dict]:
    pos: set[str] = set()
    neg: set[str] = set()
    invalid = 0
    for group in POSITIVES:
        for smi in load_group_smiles(DATA_DIR / f"{group}.smi"):
            c = canon(smi)
            if c is None:
                invalid += 1
            else:
                pos.add(c)
    for group in NEGATIVES:
        for smi in load_group_smiles(DATA_DIR / f"{group}.smi"):
            c = canon(smi)
            if c is None:
                invalid += 1
            else:
                neg.add(c)
    ambiguous = pos & neg
    pos -= ambiguous
    neg -= ambiguous
    smiles = sorted(pos) + sorted(neg)
    labels = [1] * len(pos) + [0] * len(neg)
    stats = {"pos": len(pos), "neg": len(neg), "ambiguous": len(ambiguous), "invalid": invalid}
    return smiles, labels, stats


def featurize(smiles_list: list[str]) -> np.ndarray:
    X = np.zeros((len(smiles_list), N_BITS + 3), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, RADIUS, nBits=N_BITS)
        DataStructs.ConvertToNumpyArray(fp, X[i, :N_BITS])
        X[i, N_BITS] = Descriptors.MolWt(mol)
        X[i, N_BITS + 1] = Descriptors.MolLogP(mol)
        X[i, N_BITS + 2] = Descriptors.TPSA(mol)
    return X


def attach_at(core: Chem.Mol, site_map: int, sub: Chem.Mol) -> Chem.Mol | None:
    """Bond the core dummy carrying `site_map` to the sub dummy (map 99)."""
    combo = Chem.CombineMols(core, sub)
    d_core = next((a.GetIdx() for a in combo.GetAtoms() if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == site_map), None)
    d_sub = next((a.GetIdx() for a in combo.GetAtoms() if a.GetAtomicNum() == 0 and a.GetAtomMapNum() == 99), None)
    if d_core is None or d_sub is None:
        return None
    n_core = next((n.GetIdx() for n in combo.GetAtomWithIdx(d_core).GetNeighbors() if n.GetAtomicNum() != 0), None)
    n_sub = next((n.GetIdx() for n in combo.GetAtomWithIdx(d_sub).GetNeighbors() if n.GetAtomicNum() != 0), None)
    if n_core is None or n_sub is None:
        return None
    em = Chem.EditableMol(combo)
    em.AddBond(n_core, n_sub, Chem.BondType.SINGLE)
    for idx in sorted((d_core, d_sub), reverse=True):
        em.RemoveAtom(idx)
    out = em.GetMol()
    Chem.SanitizeMol(out)
    return out


def generate_library(max_mw: float) -> tuple[list[str], dict[str, str], int]:
    """Enumerate core+substituent combos. Returns (smiles, provenance, failed)."""
    dataset_smiles: set[str] = set()
    for path in DATA_DIR.glob("group*.smi"):
        dataset_smiles |= {c for c in (canon(s) for s in load_group_smiles(path)) if c}

    unique: dict[str, str] = {}
    failed = 0
    sub_mols = [(name, Chem.MolFromSmiles(smi)) for name, smi in SUBS]

    for core_name, core_smiles in CORES:
        core = Chem.MolFromSmiles(core_smiles)
        site_maps = sorted({a.GetAtomMapNum() for a in core.GetAtoms() if a.GetAtomicNum() == 0})
        for combo in itertools.product(sub_mols, repeat=len(site_maps)):
            try:
                mol = core
                for site_map, (_, sub_mol) in zip(site_maps, combo):
                    mol = attach_at(mol, site_map, sub_mol)
                    if mol is None:
                        break
                if mol is None:
                    failed += 1
                    continue
                c = Chem.MolToSmiles(mol)
                check = Chem.MolFromSmiles(c)
                if check is None:
                    failed += 1
                    continue
                mw = Descriptors.MolWt(check)
                if not (80 <= mw <= max_mw) or c in dataset_smiles:
                    continue
                unique.setdefault(c, f"{core_name} + {' + '.join(n for n, _ in combo)}")
            except Exception:
                failed += 1
    return list(unique), unique, failed


def match_alerts(smiles: str) -> list[str]:
    mol = Chem.MolFromSmiles(smiles)
    return [
        name
        for name, smarts in ALERT_SMARTS.items()
        if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts))
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top", type=int, default=15, help="hits to display")
    parser.add_argument("--max-mw", type=float, default=500.0)
    args = parser.parse_args()

    smiles, labels, stats = load_dataset()
    print("== Dataset ==")
    print(f"  positives (Groups 1+2A): {stats['pos']}")
    print(f"  negatives (Group 3):     {stats['neg']}")
    print(f"  dropped (both classes):  {stats['ambiguous']}  invalid: {stats['invalid']}")

    X = featurize(smiles)
    y = np.array(labels)

    clf = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    auc = cross_val_score(clf, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    ap = cross_val_score(clf, X, y, cv=cv, scoring="average_precision", n_jobs=1)
    print("\n== Model (RF, 2048-bit Morgan r2 + MW/logP/TPSA) ==")
    print(f"  CV ROC-AUC: {auc.mean():.3f} +/- {auc.std():.3f}")
    print(f"  CV PR-AUC:  {ap.mean():.3f}  (baseline {y.mean():.3f})")
    clf.fit(X, y)

    lib, prov, failed = generate_library(args.max_mw)
    print("\n== Virtual library ==")
    print(f"  {len(lib)} unique valid molecules ({failed} failed builds)")
    X_lib = featurize(lib)
    p_lib = clf.predict_proba(X_lib)[:, 1]
    order = np.argsort(-p_lib)

    print("\n== Sanity check: known potent carcinogens ==")
    known = dict(CHAMPIONS)
    for path in sorted(DATA_DIR.glob("group*.smi")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            smi, name = line.split("\t", 1)
            if any(k in name.lower() for k in ("aflatoxin", "dioxin", "mustard", "benzidine", "nitroso", "nitrosourea")):
                c = canon(smi)
                if c:
                    known.setdefault(f"{name.strip()} [{path.stem}]", c)
    Xc = featurize(list(known.values()))
    pc = clf.predict_proba(Xc)[:, 1]
    for name, p in zip(known, pc):
        rank = 1 + int((p_lib > p).sum())
        print(f"  p={p:.3f}  rank #{rank}/{len(lib)}  {name}")

    print(f"\n== Top {args.top} theoretical hits ==")
    for rank, i in enumerate(order[: args.top], start=1):
        smi = lib[i]
        mol = Chem.MolFromSmiles(smi)
        alerts = match_alerts(smi)
        print(f"{rank:2d}. p={p_lib[i]:.3f}  MW={Descriptors.MolWt(mol):6.1f}  logP={Descriptors.MolLogP(mol):5.2f}")
        print(f"    SMILES: {smi}")
        print(f"    built:  {prov[smi]}")
        print(f"    alerts: {', '.join(alerts) or '-'}")
    return 0


if __name__ == "__main__":
    main()
