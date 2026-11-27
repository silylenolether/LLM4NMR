"""Shared conformer deduplication and site-ordering helpers for isolated worker scripts."""

ENERGY_TOL_KCAL = 0.10
RMS_TOL_ANGSTROM = 0.20
MAX_SYMMETRY_MATCHES = 100_000


def strip_carbon_hs(mol):
    """Return (stripped_mol, kept_atom_indices) with carbon-bound hydrogens removed."""
    from rdkit import Chem

    kept = []
    rw = Chem.RWMol(mol)
    for idx in range(mol.GetNumAtoms() - 1, -1, -1):
        atom = mol.GetAtomWithIdx(idx)
        if atom.GetAtomicNum() == 1 and atom.GetDegree() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 6:
            rw.RemoveAtom(idx)
        else:
            kept.append(idx)
    kept.reverse()
    stripped = rw.GetMol()
    stripped.UpdatePropertyCache(strict=False)
    return stripped, kept


def symmetry_rmsd(stripped, prb_cid, ref_cid, *, max_matches=MAX_SYMMETRY_MATCHES):
    """Proper-rotation (SO(3)) symmetry-aware RMSD on a stripped molecule without mutating coords."""
    from rdkit.Chem import rdMolAlign

    if stripped.GetNumAtoms() <= 1:
        return 0.0
    return float(rdMolAlign.GetBestAlignmentTransform(
        stripped, stripped, prbCid=int(prb_cid), refCid=int(ref_cid),
        maxMatches=max_matches, symmetrizeConjugatedTerminalGroups=True, reflect=False,
    )[0])


def _keep_distinct(stripped, ordered, energy_tol, rms_tol):
    kept = []
    for energy, cid in ordered:
        if not any(energy - old_energy <= energy_tol and symmetry_rmsd(stripped, cid, old_id) <= rms_tol
                   for old_energy, old_id in kept):
            kept.append((energy, cid))
    return kept


def deduplicate_conformers(mol, candidates, *, energy_tol=ENERGY_TOL_KCAL, rms_tol=RMS_TOL_ANGSTROM):
    """Keep energy-ordered (energy, conf_id) minima separated by > energy_tol kcal/mol or > rms_tol Å."""
    stripped, _ = strip_carbon_hs(mol)
    ordered = sorted(((float(energy), int(cid)) for energy, cid in candidates), key=lambda item: item[0])
    return _keep_distinct(stripped, ordered, energy_tol, rms_tol)


def deduplicate_positions(mol, items, *, energy_tol=ENERGY_TOL_KCAL, rms_tol=RMS_TOL_ANGSTROM):
    """Indices of energy-ordered (energy, xyz) geometries without symmetry-equivalent repeats."""
    from rdkit import Chem

    if not items:
        return []
    n_atoms = mol.GetNumAtoms()
    stripped, keep = strip_carbon_hs(mol)
    stripped.RemoveAllConformers()
    for idx, (_, xyz) in enumerate(items):
        if len(xyz) != n_atoms:
            raise ValueError(f"Expected {n_atoms} atom coordinates, got {len(xyz)}.")
        conf = Chem.Conformer(len(keep))
        for out_idx, atom_idx in enumerate(keep):
            pos = xyz[atom_idx]
            conf.SetAtomPosition(out_idx, (float(pos[0]), float(pos[1]), float(pos[2])))
        conf.SetId(idx)
        stripped.AddConformer(conf, assignId=False)
    ordered = [(float(items[i][0]), i) for i in sorted(range(len(items)), key=lambda k: items[k][0])]
    return [i for _, i in _keep_distinct(stripped, ordered, energy_tol, rms_tol)]
