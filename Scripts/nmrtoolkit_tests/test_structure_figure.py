import pytest

from nmrtoolkit import structure_figure
from nmrtoolkit.structure_figure import draw_shift_structures, shift_labels


Chem = pytest.importorskip("rdkit.Chem")
Image = pytest.importorskip("PIL.Image")
ImageChops = pytest.importorskip("PIL.ImageChops")
from rdkit.Chem import rdDepictor  # noqa: E402

TBS_KETONE = "CC(=O)CCCO[Si](C)(C)C(C)(C)C"


def molecule(smiles):
    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def hydrogens(mol, index):
    return [n.GetIdx() for n in mol.GetAtomWithIdx(index).GetNeighbors() if n.GetAtomicNum() == 1]


def same_image(a, b):
    with Image.open(a) as first, Image.open(b) as second:
        return first.size == second.size and ImageChops.difference(first.convert("RGB"),
                                                                   second.convert("RGB")).getbbox() is None


def chain_shifts(mol):
    """Measured-style shifts on the unique chain atoms of the TBS ketone, wherever they are numbered."""
    match = mol.GetSubstructMatch(Chem.MolFromSmarts("[CH3]C(=O)[CH2][CH2][CH2]O[Si]"))
    shifts = {match[1]: 208.6, match[5]: 62.1}
    for position, ppm in zip((0, 3, 4, 5), (2.13, 2.48, 1.76, 3.59)):
        shifts.update({h: ppm for h in hydrogens(mol, match[position])})
    return shifts


def test_labels_sit_on_the_atom_carrying_each_proton():
    mol = molecule("CC(=O)CCO")  # C0 methyl, C1 carbonyl, C3/C4 methylenes, O5 hydroxyl
    h0, h3, h4, h5 = (hydrogens(mol, i) for i in (0, 3, 4, 5))
    shifts = {h0[0]: 2.10, h0[1]: 2.20, h0[2]: 2.30, 0: 30.04, 1: 208.0,
              h3[0]: 2.69, h3[1]: 2.714, 3: 45.0, h4[0]: 3.851, h4[1]: 3.849, h5[0]: 2.5}
    assert shift_labels(mol, shifts) == {0: "2.20 (30.0)", 1: "(208.0)", 3: "2.71/2.69 (45.0)", 4: "3.85", 5: "2.50"}
    silyl = molecule("C[Si](C)(C)O")
    assert shift_labels(silyl, {h: -0.04 for h in hydrogens(silyl, 0)}) == {0: "−0.04"}


def test_one_png_panel_per_engine_and_unknown_indices_reported(tmp_path):
    mol = molecule("COc1cc(OC)cc(OC)c1")
    carbons = {a.GetIdx(): 100.0 + a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6}
    protons = {a.GetIdx(): 3.8 for a in mol.GetAtoms() if a.GetAtomicNum() == 1}
    path = tmp_path / "tmb.png"
    panels = [("CSP5", {**carbons, **protons}), ("CASCADE-2.0", carbons), ("MagNET", protons)]
    assert draw_shift_structures(mol, panels, path, size=(400, 360)) == []
    with Image.open(path) as image:
        assert image.format == "PNG" and image.size == (1200, 360)
    grid = tmp_path / "grid.png"
    warnings = draw_shift_structures(mol, panels + [("other", {999: 1.0, 1: 140.0})], grid, size=(400, 360))
    assert warnings == ["other: atom indices [1, 999] are not H or C atoms of the structure; not drawn."]
    with Image.open(grid) as image:
        assert image.size == (800, 720)


def test_same_compound_gives_the_same_drawing_from_any_smiles(tmp_path):
    typed = molecule(TBS_KETONE)
    other = molecule("CC(C)(C)[Si](C)(C)OCCCC(C)=O")
    rdDepictor.Compute2DCoords(other)  # coordinates stored with explicit H must not matter
    first, second = tmp_path / "first.png", tmp_path / "second.png"
    assert draw_shift_structures(typed, [("Measured", chain_shifts(typed))], first) == []
    assert draw_shift_structures(other, [("Measured", chain_shifts(other))], second) == []
    assert same_image(first, second)


def test_stereoisomers_share_coordinates():
    def coordinates(smiles):
        mol = molecule(smiles)
        canon, source, parsed, mapping = structure_figure._drawing_molecule(mol)
        structure_figure._depict(canon, parsed, mapping, None)
        anchor = mol.GetSubstructMatch(Chem.MolFromSmarts("[CH3][CH](N)c1ccc(O[CH3])cc1"))
        conf = canon.GetConformer()
        return [tuple(round(v, 4) for v in conf.GetAtomPosition(source.index(i)))[:2] for i in anchor]
    assert coordinates("C[C@H](N)c1ccc(OC)cc1") == coordinates("N[C@H](C)c1ccc(OC)cc1") \
        == coordinates("CC(N)c1ccc(OC)cc1")


def test_layout_template_is_followed_and_mismatches_are_reported(tmp_path):
    mol = molecule(TBS_KETONE)
    template = Chem.MolFromSmiles("CC(C)(C)[Si](C)(C)OCCCC(C)=O")  # same compound, other atom order
    rdDepictor.Compute2DCoords(template)
    conf = template.GetConformer()
    for i in range(template.GetNumAtoms()):  # turn the drawing upright
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (-p.y, p.x, 0.0))
    canon, source, parsed, mapping = structure_figure._drawing_molecule(mol)
    assert structure_figure._depict(canon, parsed, mapping, template) == []
    match = canon.GetSubstructMatch(template)
    for t, c in enumerate(match):
        expected, got = conf.GetAtomPosition(t), canon.GetConformer().GetAtomPosition(c)
        assert (round(got.x, 4), round(got.y, 4)) == (round(expected.x, 4), round(expected.y, 4))

    default, followed, mismatched = (tmp_path / f"{n}.png" for n in ("default", "followed", "mismatched"))
    panels = [("CSP5", chain_shifts(mol))]
    assert draw_shift_structures(mol, panels, default) == []
    assert draw_shift_structures(mol, panels, followed, layout=template) == []
    assert not same_image(default, followed)
    other = Chem.MolFromSmiles("CCOC(C)=O")
    rdDepictor.Compute2DCoords(other)
    warnings = draw_shift_structures(mol, panels, mismatched, layout=other)
    assert len(warnings) == 1 and "does not match the structure" in warnings[0]
    assert same_image(default, mismatched)

    trans = Chem.MolFromSmiles("C/C=C/C(=O)O")
    rdDepictor.Compute2DCoords(trans)
    warnings = draw_shift_structures(molecule("C/C=C\\C(=O)O"), [("x", {})], tmp_path / "cis.png", layout=trans)
    assert len(warnings) == 1 and "double-bond geometry" in warnings[0]
