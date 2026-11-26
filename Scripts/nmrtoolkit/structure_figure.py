"""2D structures labelled with 1H/13C shifts, shared by predicted and measured figures.

Each heavy atom carries one note, ``δH`` over ``(δC)``: protons are shown on the
atom that carries them (CH3/CH4 protons averaged, distinct protons joined as ``a/b``,
tentative shifts marked with ``?``) and unprotonated carbons as ``(δC)``. CoordGen
gives the default canonical depiction so predicted and measured panels share one
orientation and scale, with automatic fallback when ring strain flips an *E/Z* alkene.
"""
import io
import math
from pathlib import Path
import re

NOTE_COLOUR = (20, 50, 120)
LEADER_COLOUR = (150, 150, 150)
TITLE_HEIGHT = 34
MAX_BOND_PX, MIN_BOND_PX = 52, 42
LABEL_ROOM = (1.7, 1.1)  # free margin around the atoms for labels, in bond lengths (x, y)
_NUMERIC_SHIFT_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)(\??)$")
_NONFINITE_RE = re.compile(r"^[+-]?(?:nan|inf|infinity)\??$", re.IGNORECASE)


def _canonical_copy(molecule):
    """Copy rebuilt from canonical SMILES and, per copied atom, its index in ``molecule``."""
    from rdkit import Chem
    smiles = Chem.MolToSmiles(molecule, isomericSmiles=True)
    order = [int(i) for i in molecule.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if i]
    copy = Chem.MolFromSmiles(smiles)
    if copy is None or copy.GetNumAtoms() != len(order):
        copy = Chem.RenumberAtoms(molecule, order)
    return copy, order


def _drawing_molecule(molecule):
    """Canonical heavy-atom molecule and the explicit-H index of each heavy atom."""
    from rdkit import Chem
    heavy = Chem.Mol(molecule)
    for atom in heavy.GetAtoms():
        atom.SetIntProp("source_index", atom.GetIdx())
    heavy = Chem.RemoveAllHs(heavy)
    canon, order = _canonical_copy(heavy)
    return canon, [heavy.GetAtomWithIdx(h).GetIntProp("source_index") for h in order]


def _scale(molecule, bond=1.5):
    """Rescale 2D coordinates to the RDKit bond length and drop z."""
    conf = molecule.GetConformer()
    lengths = sorted((conf.GetAtomPosition(b.GetBeginAtomIdx()) - conf.GetAtomPosition(b.GetEndAtomIdx())).Length()
                     for b in molecule.GetBonds())
    median = lengths[len(lengths) // 2] if lengths else 0.0
    factor = bond / median if median > 0 else 1.0
    for i in range(molecule.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x * factor, p.y * factor, 0.0))


def _geometry_kept(molecule):
    """True if the double-bond geometry read back from the 2D coordinates equals the structure's."""
    from rdkit import Chem
    redrawn = Chem.MolFromMolBlock(Chem.MolToMolBlock(molecule))
    if redrawn is None:
        return False
    copies = [Chem.Mol(molecule), redrawn]
    for copy in copies:
        for atom in copy.GetAtoms():
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for bond in molecule.GetBonds():  # compare only double bonds with a defined geometry
        if bond.GetStereo() == Chem.BondStereo.STEREONONE:
            redrawn.GetBondWithIdx(bond.GetIdx()).SetStereo(Chem.BondStereo.STEREONONE)
    return Chem.MolToSmiles(copies[0]) == Chem.MolToSmiles(copies[1])


def _set_coords(molecule, source, mapping):
    """Copy 2D positions of ``source`` atoms onto ``molecule`` (source atom i -> mapping[i])."""
    from rdkit import Chem
    conf = Chem.Conformer(molecule.GetNumAtoms())
    conf.Set3D(False)
    for i in range(source.GetNumAtoms()):
        conf.SetAtomPosition(mapping[i], source.GetConformer().GetAtomPosition(i))
    molecule.RemoveAllConformers()
    molecule.AddConformer(conf, assignId=True)


def _depict(canon, layout):
    """Set 2D coordinates on ``canon``: follow a full-graph ``layout`` match, else canonical CoordGen."""
    from rdkit import Chem
    from rdkit.Chem import rdCoordGen, rdDepictor
    warnings = []
    if layout is not None:
        template = Chem.RemoveAllHs(Chem.Mol(layout)) if layout.GetNumAtoms() else None
        if template is None or not template.GetNumConformers() or template.GetConformer().Is3D():
            reason = "it has no 2D coordinates"
        else:
            _scale(template)
            same_size = (template.GetNumAtoms() == canon.GetNumAtoms()
                         and template.GetNumBonds() == canon.GetNumBonds())
            match = canon.GetSubstructMatch(template) if same_size else ()
            reason = None if match else "it does not match the structure"
            if match:
                _set_coords(canon, template, match)
                if not _geometry_kept(canon):
                    reason = "its double-bond geometry differs from the structure"
        if reason is None:
            return warnings
        warnings.append(f"Layout template ignored because {reason}; the default depiction was used.")
    # Clear tetrahedral tags on a copy so stereoisomers share heavy-atom coordinates while keeping wedges on canon.
    flat = Chem.Mol(canon)
    for atom in flat.GetAtoms():
        atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    rdCoordGen.AddCoords(flat)
    _scale(flat)
    canon.RemoveAllConformers()
    canon.AddConformer(flat.GetConformer(), assignId=True)
    if not _geometry_kept(canon):
        rdDepictor.Compute2DCoords(flat)
        _scale(flat)
        canon.RemoveAllConformers()
        canon.AddConformer(flat.GetConformer(), assignId=True)
        if not _geometry_kept(canon):
            raise ValueError("Could not generate a 2D depiction that preserves every double-bond geometry.")
    return warnings


def _parse_shift(raw, *, strip_parens=False):
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not math.isfinite(raw):
            raise ValueError(f"Non-finite shift label: {raw!r}")
        return float(raw), False, None
    if isinstance(raw, str):
        text = raw.strip()
        if strip_parens and text.startswith("(") and text.endswith(")"):
            text = text[1:-1].strip()
        if not text:
            return None
        normalized = text.replace("\u2212", "-")
        if _NONFINITE_RE.fullmatch(normalized):
            raise ValueError(f"Non-finite shift label: {raw!r}")
        match = _NUMERIC_SHIFT_RE.fullmatch(normalized)
        if match:
            return float(match.group(1)), bool(match.group(2)), None
        return None, False, text
    raise TypeError(f"Shift label must be a number or string, got {type(raw).__name__}.")


def shift_labels(molecule, shifts, *, sep=" "):
    """Map {atom_index: ppm_or_str} of explicit-H ``molecule`` to {heavy atom index: 'δH (δC)' | 'δH' | '(δC)'}.

    Numeric shifts (or strings like '3.85?' / '104.0?') format 1H to two decimals and 13C to one
    decimal while preserving '?' tentative markers; CH3/CH4 protons are averaged and distinct
    protons on one atom join high-to-low ('2.71/2.69'). Other non-empty strings pass through.
    """
    notes = {}
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        hydrogens = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        parsed_h = [p for h in hydrogens if h in shifts and (p := _parse_shift(shifts[h])) is not None]
        nums = [(val, tent) for val, tent, lit in parsed_h if lit is None]
        lits = [lit for _, _, lit in parsed_h if lit is not None]
        if nums and not lits and atom.GetAtomicNum() == 6 and len(hydrogens) >= 3:
            nums = [(sum(v for v, _ in nums) / len(nums), any(t for _, t in nums))]
        ordered = sorted(nums, key=lambda item: (item[0], not item[1]), reverse=True)
        proton = "/".join(dict.fromkeys([*(f"{v:.2f}{'?' if t else ''}" for v, t in ordered), *lits]))
        carbon = ""
        if atom.GetAtomicNum() == 6 and atom.GetIdx() in shifts:
            pc = _parse_shift(shifts[atom.GetIdx()], strip_parens=True)
            if pc is not None:
                carbon = f"({pc[0]:.1f}{'?' if pc[1] else ''})" if pc[2] is None else f"({pc[2]})"
        text = sep.join(t for t in (proton, carbon) if t).replace("-", "\u2212")
        if text:
            notes[atom.GetIdx()] = text
    return notes


def _font_candidates(bold):
    names = list(("segoeuib.ttf", "DejaVuSans-Bold.ttf", "calibrib.ttf", "arialbd.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf", "calibri.ttf", "arial.ttf"))
    try:
        import matplotlib
        bundled = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / (
            "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        names.insert(2, str(bundled))
    except Exception:
        pass
    return names


def _font(size, bold=False):
    from PIL import ImageFont
    fallback = None
    for name in _font_candidates(bold):
        try:
            loaded = ImageFont.truetype(name, size)
        except OSError:
            continue
        if fallback is None:
            fallback = loaded
        # Reject fonts such as Windows Arial that map Unicode subscripts/superscripts/minus to .notdef.
        notdef = bytes(loaded.getmask("\u0378"))
        if all(bytes(loaded.getmask(ch)) != notdef for ch in ("\u2082", "\u2083", "\u00b9", "\u2212")):
            return loaded
    return fallback or ImageFont.load_default(size)


def _draw_molecule(canon, size):
    """Draw the bare structure at a fixed bond length, centred, with room for labels around it.

    The bond length is the largest up to MAX_BOND_PX that fits ``size``; a structure
    that would need bonds shorter than MIN_BOND_PX enlarges the canvas instead.
    Returns the image, the prepared molecule, atom pixel positions and the bond length.
    """
    from PIL import Image
    from rdkit.Chem.Draw import rdMolDraw2D
    from rdkit.Geometry import Point2D
    prepared = rdMolDraw2D.PrepareMolForDrawing(canon)  # chiral H are appended after the heavy atoms
    conf = prepared.GetConformer()
    xs = [conf.GetAtomPosition(i).x for i in range(prepared.GetNumAtoms())]
    ys = [conf.GetAtomPosition(i).y for i in range(prepared.GetNumAtoms())]
    span_x = (max(xs) - min(xs)) / 1.5 + 2 * LABEL_ROOM[0]  # in bond lengths (coordinates use 1.5)
    span_y = (max(ys) - min(ys)) / 1.5 + 2 * LABEL_ROOM[1]
    width, height = size[0], size[1] - TITLE_HEIGHT
    bl = max(MIN_BOND_PX, min(MAX_BOND_PX, width / span_x, height / span_y))
    width, height = max(width, math.ceil(bl * span_x)), max(height, math.ceil(bl * span_y))
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    half_w, half_h = width / 2 * 1.5 / bl, height / 2 * 1.5 / bl
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    options = drawer.drawOptions()
    options.prepareMolsBeforeDrawing = False
    options.padding = 0.0
    options.bondLineWidth = 2
    options.minFontSize, options.maxFontSize = 12, 22
    drawer.SetScale(width, height, Point2D(cx - half_w, cy - half_h), Point2D(cx + half_w, cy + half_h))
    drawer.DrawMolecule(prepared)
    drawer.FinishDrawing()
    pix = [(drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y) for i in range(prepared.GetNumAtoms())]
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB"), prepared, pix, bl


def _segment_hits_box(p, q, box):
    """True if segment p-q intersects the box (x0, y0, x1, y1) (Liang-Barsky clipping)."""
    t0, t1, d = 0.0, 1.0, (q[0] - p[0], q[1] - p[1])
    for pk, qk in ((-d[0], p[0] - box[0]), (d[0], box[2] - p[0]), (-d[1], p[1] - box[1]), (d[1], box[3] - p[1])):
        if pk == 0:
            if qk < 0:
                return False
        elif pk < 0:
            t0 = max(t0, qk / pk)
        else:
            t1 = min(t1, qk / pk)
        if t0 > t1:
            return False
    return True


def _crosses(p1, p2, q1, q2):
    """True if segments p1-p2 and q1-q2 cross."""
    def orient(a, b, c):
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)
    return orient(p1, p2, q1) != orient(p1, p2, q2) and orient(q1, q2, p1) != orient(q1, q2, p2)


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _box_gap(a, b):
    """Shortest distance between two boxes (0 when they touch or overlap)."""
    return math.hypot(max(b[0] - a[2], 0, a[0] - b[2]), max(b[1] - a[3], 0, a[1] - b[3]))


def _exit(point, u, box):
    """Distance along unit vector ``u`` from ``point`` (inside ``box``) to the box edge."""
    steps = [((hi if uk > 0 else lo) - pk) / uk
             for pk, uk, lo, hi in ((point[0], u[0], box[0], box[2]), (point[1], u[1], box[1], box[3])) if abs(uk) > 1e-9]
    return max(0.0, min(steps)) if steps else 0.0


def _box_distance(box, point):
    return _box_gap(box, (*point, *point))


def _away(prepared, pix, idx):
    """Unit vector pointing away from the bonds of atom ``idx`` (up for isolated atoms)."""
    ax = ay = 0.0
    for n in prepared.GetAtomWithIdx(idx).GetNeighbors():
        dx, dy = pix[n.GetIdx()][0] - pix[idx][0], pix[n.GetIdx()][1] - pix[idx][1]
        norm = math.hypot(dx, dy) or 1.0
        ax, ay = ax - dx / norm, ay - dy / norm
    norm = math.hypot(ax, ay)
    return (ax / norm, ay / norm) if norm > 1e-3 else (0.0, -1.0)


def _obstacles(prepared, pix, bl):
    """Boxes around drawn atom symbols (with their H on the open side) and ring interiors."""
    from rdkit import Chem
    symbols = {}
    for atom in prepared.GetAtoms():
        if atom.GetAtomicNum() == 6 and atom.GetDegree():
            continue
        x, y = pix[atom.GetIdx()]
        half = (0.34 + 0.1 * (len(atom.GetSymbol()) - 1)) * bl
        box = [x - half, y - 0.32 * bl, x + half, y + 0.32 * bl]
        if atom.GetTotalNumHs():  # RDKit writes the H on the side away from the bonds
            ux, uy = _away(prepared, pix, atom.GetIdx())
            if abs(ux) >= abs(uy):
                box[0 if ux < 0 else 2] += (0.6 if atom.GetTotalNumHs() == 1 else 0.85) * bl * (1 if ux > 0 else -1)
            else:
                box[1 if uy < 0 else 3] += 0.3 * bl * (1 if uy > 0 else -1)
        symbols[atom.GetIdx()] = tuple(box)
    boxes = list(symbols.values())
    for ring in Chem.GetSymmSSSR(prepared):
        cx = sum(pix[i][0] for i in ring) / len(ring)
        cy = sum(pix[i][1] for i in ring) / len(ring)
        r = 0.5 * bl if len(ring) >= 6 else 0.4 * bl
        boxes.append((cx - r, cy - r, cx + r, cy + r))
    return boxes, symbols


def _place_labels(image, prepared, pix, bl, notes, font):
    """Write notes {atom: text} beside their atoms with the least clash with the drawing and each other."""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    width, height = image.size
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in prepared.GetBonds()]
    obstacles, symbols = _obstacles(prepared, pix, bl)
    gap = max(4, round(0.1 * bl))
    crowding = {i: sum(math.dist(pix[i], p) < 1.6 * bl for p in pix) for i in notes}
    placed, leaders = [], []
    for idx in sorted(notes, key=lambda i: (-crowding[i], -len(notes[i]), i)):
        text = notes[idx]
        x0, y0, x1, y1 = draw.multiline_textbbox((0, 0), text, font=font, spacing=1, align="center")
        w, h = x1 - x0, y1 - y0
        anchor = symbols.get(idx, (*pix[idx], *pix[idx]))  # drawn symbol box, or the bare carbon position
        other_bonds = [b for b in bonds if idx not in b]
        base = math.atan2(*reversed(_away(prepared, pix, idx)))
        best = None
        for rad in (0.25, 0.4, 0.6, 0.85, 1.15, 1.5, 1.9, 2.4):
            for k in range(-12, 13):
                u = (math.cos(base + math.radians(15 * k)), math.sin(base + math.radians(15 * k)))
                reach = rad * bl + abs(u[0]) * w / 2 + abs(u[1]) * h / 2
                c = (pix[idx][0] + u[0] * reach, pix[idx][1] + u[1] * reach)
                box = (c[0] - w / 2 - gap, c[1] - h / 2 - gap, c[0] + w / 2 + gap, c[1] + h / 2 + gap)
                if box[0] < 2 or box[1] < 2 or box[2] > width - 2 or box[3] > height - 2:
                    continue
                own = _box_distance(box, pix[idx])
                ambiguous = any(_box_distance(box, p) < 0.8 * own for j, p in enumerate(pix) if j != idx)
                gap_to_atom = _box_gap(box, anchor)
                cost = rad + 0.3 * abs(math.radians(15 * k)) + (0.6 if ambiguous else 0.0)
                cost += 100 * sum(_overlap(box, b) for b, _ in placed)
                cost += 30 * sum(_overlap(box, o) for o in obstacles)
                cost += 30 * sum(_segment_hits_box(pix[i], pix[j], box) for i, j in bonds)
                cost += 20 * sum(_segment_hits_box(*line, box) for line in leaders)
                leader = None
                if gap_to_atom > 0.5 * bl or ambiguous:  # a leader shows ownership; it should cross nothing
                    t = min((w / 2 + 1) / abs(u[0]) if abs(u[0]) > 1e-6 else 1e9,
                            (h / 2 + 1) / abs(u[1]) if abs(u[1]) > 1e-6 else 1e9)
                    s = _exit(pix[idx], u, anchor) + 0.2 * bl if idx in symbols else 0.2 * bl
                    leader = ((pix[idx][0] + u[0] * s, pix[idx][1] + u[1] * s), (c[0] - u[0] * t, c[1] - u[1] * t))
                    cost += 20 * sum(_segment_hits_box(*leader, b) for b, _ in placed)
                    cost += 20 * sum(_crosses(*leader, pix[i], pix[j]) for i, j in other_bonds)
                    cost += 20 * sum(_crosses(*leader, *line) for line in leaders)
                    cost += 20 * sum(_segment_hits_box(*leader, o) for j, o in symbols.items() if j != idx)
                if best is None or cost < best[0]:
                    best = (cost, c, box, leader)
        if best is None:  # no in-bounds spot: put it on the atom
            c = pix[idx]
            best = (0, c, (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2), None)
        _, c, box, leader = best
        placed.append((box, (c, text, w, h, x0, y0, leader)))
        if leader:
            leaders.append(leader)
    for _, (c, text, w, h, x0, y0, leader) in placed:
        if leader:
            draw.line(leader, fill=LEADER_COLOUR, width=1)
    for _, (c, text, w, h, x0, y0, leader) in placed:
        draw.multiline_text((c[0] - w / 2 - x0, c[1] - h / 2 - y0), text, fill=NOTE_COLOUR, font=font,
                            spacing=1, align="center")
    return image


def draw_shift_structures(molecule, panels, path, *, layout=None, size=(520, 420)):
    """Write one PNG at ``path`` with side-by-side/grid panels of ``molecule`` (explicit-H RDKit Mol).

    ``panels`` is a list of ``(title, shifts)`` with ``shifts = {atom_index: ppm_or_str}`` for H/C
    atoms (strings such as ``'3.85?'`` mark tentative shifts). Optional 2D ``layout`` sets orientation.
    Returns any warning strings."""
    from PIL import Image, ImageDraw
    if not panels:
        raise ValueError("Supply at least one (title, shifts) panel.")
    canon, source = _drawing_molecule(molecule)
    warnings = _depict(canon, layout)
    to_canon = {s: k for k, s in enumerate(source)}
    base, prepared, pix, bl = _draw_molecule(canon, size)
    width, height = base.size
    font, title_font = _font(max(12, min(16, round(0.29 * bl)))), _font(18, bold=True)
    images = []
    for title, shifts in panels:
        skipped = sorted(i for i in shifts if not 0 <= i < molecule.GetNumAtoms()
                         or molecule.GetAtomWithIdx(i).GetAtomicNum() not in (1, 6))
        if skipped:
            warnings.append(f"{title}: atom indices {skipped} are not H or C atoms of the structure; not drawn.")
        notes = shift_labels(molecule, {i: v for i, v in shifts.items() if i not in skipped}, sep="\n")
        image = Image.new("RGB", (width, height + TITLE_HEIGHT), "white")
        image.paste(_place_labels(base.copy(), prepared, pix, bl, {to_canon[i]: t for i, t in notes.items()}, font),
                    (0, TITLE_HEIGHT))
        ImageDraw.Draw(image).text((12, 8), str(title), fill="black", font=title_font)
        images.append(image)
    ncol = len(images) if len(images) <= 3 else math.ceil(math.sqrt(len(images)))
    nrow = math.ceil(len(images) / ncol)
    pw, ph = images[0].size
    sheet = Image.new("RGB", (pw * ncol, ph * nrow), "white")
    draw = ImageDraw.Draw(sheet)
    for k, image in enumerate(images):
        x, y = (k % ncol) * pw, (k // ncol) * ph
        sheet.paste(image, (x, y))
        if len(images) > 1:
            draw.rectangle([x + 2, y + 2, x + pw - 3, y + ph - 3], outline="#cccccc", width=1)
    sheet.save(path, format="PNG")
    return warnings
