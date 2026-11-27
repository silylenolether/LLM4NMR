"""Shared conformer deduplication and site-ordering helpers for isolated worker scripts."""

ENERGY_TOL_KCAL = 0.10
RMS_TOL_ANGSTROM = 0.20
MAX_SYMMETRY_MATCHES = 100_000
VOLUME_EPS = 1e-6


def strip_carbon_hs(mol):
    """Return (stripped_mol, kept_atom_indices) with unmapped natural-abundance carbon-bound H removed."""
    from rdkit import Chem

    kept = []
    rw = Chem.RWMol(mol)
    for idx in range(mol.GetNumAtoms() - 1, -1, -1):
        atom = mol.GetAtomWithIdx(idx)
        if (atom.GetAtomicNum() == 1 and atom.GetIsotope() == 0 and atom.GetAtomMapNum() == 0
                and atom.GetDegree() == 1 and atom.GetNeighbors()[0].GetAtomicNum() == 6):
            rw.RemoveAtom(idx)
        else:
            kept.append(idx)
    kept.reverse()
    stripped = rw.GetMol()
    stripped.UpdatePropertyCache(strict=False)
    return stripped, kept


def symmetry_rmsd(stripped, prb_cid, ref_cid, *, max_matches=MAX_SYMMETRY_MATCHES):
    """Proper-rotation (SO(3)) symmetry-aware RMSD on a stripped molecule without mutating coords."""
    from rdkit import Chem
    from rdkit.Chem import rdMolAlign

    if stripped.GetNumAtoms() <= 1:
        return 0.0
    if any(a.GetAtomMapNum() for a in stripped.GetAtoms()):
        stripped = Chem.Mol(stripped)
        for atom in stripped.GetAtoms():
            if atom.GetAtomMapNum():
                atom.SetIsotope(10_000 * atom.GetAtomMapNum() + atom.GetIsotope())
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
    ordered = sorted(((float(energy), int(cid)) for energy, cid in candidates), key=lambda item: item[0])
    if not ordered:
        return []
    stripped, _ = strip_carbon_hs(mol)
    return _keep_distinct(stripped, ordered, energy_tol, rms_tol)


def deduplicate_positions(mol, items, *, energy_tol=ENERGY_TOL_KCAL, rms_tol=RMS_TOL_ANGSTROM):
    """Indices of energy-ordered (energy, xyz) geometries without symmetry-equivalent repeats."""
    import numpy as np
    from rdkit import Chem

    items = list(items)
    if not items:
        return []
    n_atoms = mol.GetNumAtoms()
    stripped, keep = strip_carbon_hs(mol)
    stripped.RemoveAllConformers()
    for idx, (_, xyz) in enumerate(items):
        arr = np.asarray(xyz, dtype=float)
        if arr.shape != (n_atoms, 3):
            raise ValueError(f"Expected ({n_atoms}, 3) atom coordinates, got {arr.shape}.")
        conf = Chem.Conformer(len(keep))
        for out_idx, atom_idx in enumerate(keep):
            pos = arr[atom_idx]
            conf.SetAtomPosition(out_idx, (float(pos[0]), float(pos[1]), float(pos[2])))
        conf.SetId(idx)
        stripped.AddConformer(conf, assignId=False)
    ordered = [(float(items[i][0]), i) for i in sorted(range(len(items)), key=lambda k: items[k][0])]
    return [i for _, i in _keep_distinct(stripped, ordered, energy_tol, rms_tol)]


def tetrahedral_ch2_sites(mol):
    """Return (n0, n1, h0, h1) index tuples for each untagged 4-coordinate CH2 carbon (n0 < n1, h0 < h1)."""
    from rdkit import Chem

    sites = []
    for atom in mol.GetAtoms():
        if (atom.GetAtomicNum() != 6 or atom.GetDegree() != 4
                or atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED):
            continue
        h_atoms = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        if (len(h_atoms) != 2
                or h_atoms[0].GetIsotope() != h_atoms[1].GetIsotope()
                or any(h.GetDegree() != 1 or h.GetFormalCharge() != 0 or h.GetAtomMapNum() != 0 for h in h_atoms)):
            continue
        hs = sorted(h.GetIdx() for h in h_atoms)
        ns = sorted(n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() != 1)
        if len(ns) == 2:
            sites.append((ns[0], ns[1], hs[0], hs[1]))
    return sites


def _signed_det6(p_n0, p_n1, p_h0, p_h1):
    """Six times signed tetrahedral volume of (n0, n1, h0, h1); negates when h0 and h1 swap."""
    ax, ay, az = float(p_n0[0]) - float(p_h1[0]), float(p_n0[1]) - float(p_h1[1]), float(p_n0[2]) - float(p_h1[2])
    bx, by, bz = float(p_n1[0]) - float(p_h1[0]), float(p_n1[1]) - float(p_h1[1]), float(p_n1[2]) - float(p_h1[2])
    cx, cy, cz = float(p_h0[0]) - float(p_h1[0]), float(p_h0[1]) - float(p_h1[1]), float(p_h0[2]) - float(p_h1[2])
    return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)


def canonicalize_ch2_mol(mol, sites=None):
    """Order each tetrahedral CH2's (h0, h1) 3D coordinates to positive signed volume in every conformer."""
    if sites is None:
        sites = tetrahedral_ch2_sites(mol)
    if not sites:
        return mol
    for conf in mol.GetConformers():
        for n0, n1, h0, h1 in sites:
            p_n0, p_n1 = conf.GetAtomPosition(n0), conf.GetAtomPosition(n1)
            p_h0, p_h1 = conf.GetAtomPosition(h0), conf.GetAtomPosition(h1)
            if _signed_det6((p_n0.x, p_n0.y, p_n0.z), (p_n1.x, p_n1.y, p_n1.z),
                            (p_h0.x, p_h0.y, p_h0.z), (p_h1.x, p_h1.y, p_h1.z)) < -VOLUME_EPS:
                pos0 = (float(p_h0.x), float(p_h0.y), float(p_h0.z))
                pos1 = (float(p_h1.x), float(p_h1.y), float(p_h1.z))
                conf.SetAtomPosition(h0, pos1)
                conf.SetAtomPosition(h1, pos0)
    return mol


def canonicalize_ch2_positions(xyz, sites):
    """Return a copy of (N, 3) coordinates with each tetrahedral CH2's (h0, h1) ordered to positive signed volume."""
    import numpy as np

    out = np.array(xyz, dtype=float, copy=True)
    if out.ndim != 2 or out.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) atom coordinates, got {out.shape}.")
    for n0, n1, h0, h1 in sites:
        if _signed_det6(out[n0], out[n1], out[h0], out[h1]) < -VOLUME_EPS:
            out[[h0, h1]] = out[[h1, h0]]
    return out
