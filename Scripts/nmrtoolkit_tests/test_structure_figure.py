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

    # Tentative '?' markers, parenthesized carbon strings, literal strings with ' (', and NaN/Inf rejection
    tent = {**{h: "1.22?" for h in h0}, 0: "(20.94?)", h3[0]: "2.69?", h3[1]: 2.71,
            h4[0]: "3.85 (m)", 4: 62.1, h5[0]: "2.50 (OH)", 1: "(208?)"}
    assert shift_labels(mol, tent) == {
        0: "1.22? (20.9?)", 1: "(208.0?)", 3: "2.71/2.69?", 4: "3.85 (m) (62.1)", 5: "2.50 (OH)"}
    assert shift_labels(mol, tent, sep="\n") == {
        0: "1.22?\n(20.9?)", 1: "(208.0?)", 3: "2.71/2.69?", 4: "3.85 (m)\n(62.1)", 5: "2.50 (OH)"}
    assert shift_labels(silyl, {0: "-5.3?", **{h: "-0.04?" for h in hydrogens(silyl, 0)}}) == {0: "−0.04? (−5.3?)"}
    for nonfinite in (float("nan"), "nan", "inf", "-inf", "NaN?", "(nan)"):
        with pytest.raises(ValueError, match="Non-finite"):
            shift_labels(mol, {0: nonfinite})


def test_font_supports_unicode_subscripts_and_titles_render(tmp_path):
    for bold in (False, True):
        font = structure_figure._font(18, bold=bold)
        assert bytes(font.getmask("₂")) != bytes(font.getmask("₃"))
        assert bytes(font.getmask("₂")) != bytes(font.getmask("\u0378"))
    mol = molecule("C[Si](C)(C)O[Si](C)(C)C")
    out = tmp_path / "subscripts.png"
    assert draw_shift_structures(mol, [("(TBS)₂O in CDCl₃", {0: "0.01?"})], out) == []
    assert out.is_file()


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
        canon, source = structure_figure._drawing_molecule(mol)
        structure_figure._depict(canon, None)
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
    canon, _ = structure_figure._drawing_molecule(mol)
    assert structure_figure._depict(canon, template) == []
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

    # Acyclic isomer (same atom count, fewer bonds) must be rejected instead of stretching a ring bond.
    hexane = Chem.MolFromSmiles("CCCCCC")
    rdDepictor.Compute2DCoords(hexane)
    cyc_warnings = draw_shift_structures(molecule("C1CCCCC1"), [("x", {})], tmp_path / "cyc.png", layout=hexane)
    assert len(cyc_warnings) == 1 and "does not match the structure" in cyc_warnings[0]

    # Strained trans-cyclooctene falls back cleanly to preserve E double-bond geometry;
    # if both 2D engines fail to preserve double-bond geometry, the figure is refused rather than drawn wrong.
    assert draw_shift_structures(molecule("C1/C=C/CCCCC1"), [("E", {})], tmp_path / "tco.png") == []
    trans = Chem.MolFromSmiles("C/C=C/C(=O)O")
    rdDepictor.Compute2DCoords(trans)
    warnings = draw_shift_structures(molecule("C/C=C\\C(=O)O"), [("x", {})], tmp_path / "cis.png", layout=trans)
    assert len(warnings) == 1 and "double-bond geometry" in warnings[0]

    monkeypatch_geom = structure_figure._geometry_kept
    try:
        structure_figure._geometry_kept = lambda m: False
        bad_png = tmp_path / "wrong_isomer.png"
        with pytest.raises(ValueError, match="double-bond geometry"):
            draw_shift_structures(molecule("C/C=C/C"), [("x", {})], bad_png)
        assert not bad_png.exists()
    finally:
        structure_figure._geometry_kept = monkeypatch_geom
