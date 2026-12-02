"""Receptor connectivity protection + certified Meeko recovery.

A first version of this module classified every inter-residue bond that was not
a "same-chain, integer-numbering-difference-of-one" peptide bond as spurious and
handed those pairs to Meeko's ``bonds_to_delete`` on the FIRST attempt.  A real
structure falsified that rule: 1CRN's three SSBOND disulfides (A:3-A:40,
A:4-A:32, A:16-A:26, also recorded as CONECT 20-282 / 26-229 / 116-188) were
all classified as deletable.  Numbering gaps, insertion codes, legitimate
cross-chain links and cyclisation are not evidence of a bad bond.

The rule implemented here is therefore:

* the FIRST Meeko attempt deletes nothing - the normal strict path keeps every
  perceived connection;
* connectivity records (SSBOND, LINK, CONECT and SG-SG disulfide geometry) are
  parsed and act as protection: a protected pair can never be deleted;
* peptide adjacency is decided by the observed residue ORDER in the file
  (which survives numbering gaps and insertion codes), not by ``|n2 - n1| == 1``;
* a pair may only be deleted in the recovery branch, and only with atom-level
  evidence: no protection record, no plausible peptide bond, and a shortest
  atom-atom distance far outside the covalent range.  The atom pair, elements,
  distance and the reason are recorded;
* if no such evidence exists the preparation is refused with a typed error
  instead of deleting a connection to make the template "fit".
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

# A residue whose atoms come closer than this to the box is treated as part of
# the search region: dropping it would change the binding site, so the
# certificate must refuse instead of accepting a silently smaller receptor.
DEFAULT_PROTECTION_ANGSTROM = 6.0


class ReceptorPreparationRecoveryError(RuntimeError):
    """Both Meeko attempts failed; the audit travels with the error.

    The caller must persist ``audit`` so the failure is explainable (which
    residues failed, what was stripped, what the retry said) instead of a
    generic "conversion failed".
    """

    def __init__(self, message: str, audit: dict):
        super().__init__(message)
        self.audit = audit


def _residue_mols(pdb_text: str):
    from meeko import Polymer
    return Polymer._pdb_to_residue_mols(pdb_text, None, "A")


def _parse_connectivity_records(pdb_text: str) -> Dict[str, Any]:
    """SSBOND / LINK / CONECT records as residue- and atom-level protection."""
    ssbond, link, conect_serials = [], [], []
    serial_to_atom: Dict[int, tuple] = {}
    for line in pdb_text.splitlines():
        record = line[:6].strip().upper()
        if record in ("ATOM", "HETATM"):
            try:
                serial = int(line[6:11])
            except ValueError:
                continue
            serial_to_atom[serial] = (
                line[21:22].strip(), line[22:26].strip(), line[26:27].strip(),
                line[17:20].strip(), line[12:16].strip())
        elif record == "SSBOND":
            # SSBOND serNum resName1 chain1 seqNum1 iCode1 resName2 chain2 seqNum2 iCode2
            c1, n1, i1 = line[15:16].strip(), line[17:21].strip(), line[21:22].strip()
            c2, n2, i2 = line[29:30].strip(), line[31:35].strip(), line[35:36].strip()
            ssbond.append(((c1, n1, i1), (c2, n2, i2)))
        elif record == "LINK":
            # LINK atom1 altloc1 resName1 chain1 seqNum1 iCode1 atom2 altloc2 ...
            a1 = line[12:16].strip()
            c1, n1, i1 = line[21:22].strip(), line[22:26].strip(), line[26:27].strip()
            a2 = line[42:46].strip()
            c2, n2, i2 = line[51:52].strip(), line[52:56].strip(), line[56:57].strip()
            link.append(((c1, n1, i1, a1), (c2, n2, i2, a2)))
        elif record == "CONECT":
            numbers = []
            for start_index in range(6, len(line), 5):
                chunk = line[start_index:start_index + 5].strip()
                if not chunk:
                    continue
                try:
                    numbers.append(int(chunk))
                except ValueError:
                    continue
            for other in numbers[1:]:
                conect_serials.append((numbers[0], other))
    conect_pairs = []
    for a, b in conect_serials:
        if a in serial_to_atom and b in serial_to_atom:
            conect_pairs.append((serial_to_atom[a], serial_to_atom[b]))
    return {"ssbond": ssbond, "link": link, "conect": conect_pairs,
            "serial_to_atom": serial_to_atom}


def _residue_atom_index(pdb_text: str) -> Dict[tuple, list]:
    """(chain, resseq, icode) -> [(atom name, element, x, y, z)]."""
    index: Dict[tuple, list] = {}
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        key = (line[21:22].strip(), line[22:26].strip(), line[26:27].strip())
        element = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        index.setdefault(key, []).append((line[12:16].strip(), element) + xyz)
    return index


_COVALENT_RADIUS = {"C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07,
                    "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39, "H": 0.31,
                    "SE": 1.20, "B": 0.84, "SI": 1.11}
# A bond is only called spurious when the closest atom pair is far outside any
# covalent bond at this tolerance.  Everything nearer is treated as a real (or at
# least unproven) connection and is never deleted.
COVALENT_TOLERANCE = 1.6
DEFAULT_COVALENT_TOLERANCE = COVALENT_TOLERANCE


def find_excess_inter_residue_bonds(pdb_text: str,
                                     cif_text: Optional[str] = None) -> Tuple[list, Dict[str, Any]]:
    """Inter-residue connections, classified; only proven spurious pairs are returned.

    ``pairs`` is the (usually empty) list of residue pairs that may be handed to
    Meeko's ``bonds_to_delete`` **in the recovery branch only**.  Every perceived
    pair is reported in ``audit`` with its classification and evidence:

      protected_ssbond / protected_link / protected_conect  connectivity record
      protected_disulfide                                   SG-SG at 1.8-2.3 A
      peptide_adjacent                                      consecutive in file order
                                                            WITH a C-N contact
      spurious_distance                                     no record, no peptide,
                                                            closest atoms beyond
                                                            the covalent range
      unresolved_contact                                    everything else: kept,
                                                            never deleted
    """
    import math
    import meeko.polymer as meeko_polymer

    mols = _residue_mols(pdb_text)
    shaped = {key: (value[0], value[1]) for key, value in mols.items()}
    bonds = meeko_polymer.find_inter_mols_bonds(shaped)
    records = _parse_connectivity_records(pdb_text)
    if cif_text:
        try:
            cif_records = parse_cif_connectivity(cif_text)
            records['ssbond'] = list(records['ssbond']) + list(cif_records['ssbond'])
            records['link'] = list(records['link']) + list(cif_records['link'])
        except Exception:  # noqa: BLE001 - an unparsable cif is not evidence
            pass
    atoms = _residue_atom_index(pdb_text)

    def _key(chain: str, resseq: str, icode: str) -> str:
        try:
            number = str(int(resseq))
        except ValueError:
            number = resseq.strip()
        return f"{chain}:{number}{icode.strip()}"

    order: Dict[str, list] = {}
    for key in atoms:
        order.setdefault(key[0], []).append(key)
    position = {}
    for chain, keys in order.items():
        for index, key in enumerate(keys):
            position[_key(*key)] = index

    ssbond_pairs = {frozenset((_key(*a), _key(*b))) for a, b in records["ssbond"]}
    link_pairs = {frozenset((_key(*a[:3]), _key(*b[:3]))) for a, b in records["link"]}
    conect_pairs = {frozenset((_key(*a[:3]), _key(*b[:3]))) for a, b in records["conect"]}

    def _split(key: str):
        chain, _, rest = key.partition(":")
        number = "".join(ch for ch in rest if ch.isdigit() or ch == "-")
        try:
            return chain, int(number)
        except ValueError:
            return chain, None

    def _peptide_bond(a: str, b: str) -> bool:
        """File-order neighbours AND an actual C-N contact.

        Order alone is not enough: two residues adjacent in file order may span a
        missing loop where their closest atoms are >4 A apart — a gap, not a
        peptide bond.  A real peptide bond needs the C of one residue within
        bonding distance of the N of the other.
        """
        cha, _ = _split(a)
        chb, _ = _split(b)
        if cha != chb or a not in position or b not in position:
            return False
        if abs(position[a] - position[b]) != 1:
            return False
        for first, second in ((a, b), (b, a)):
            carbons = [atom for atom in atoms.get(tuple(_split_key(first)), [])
                       if atom[0] == "C"]
            nitrogens = [atom for atom in atoms.get(tuple(_split_key(second)), [])
                         if atom[0] == "N"]
            for carbon in carbons:
                for nitrogen in nitrogens:
                    if math.dist(carbon[2:5], nitrogen[2:5]) <= 1.8:
                        return True
        return False

    def _closest(a: str, b: str):
        best = None
        for name_a, element_a, x_a, y_a, z_a in atoms.get(tuple(_split_key(a)), []):
            for name_b, element_b, x_b, y_b, z_b in atoms.get(tuple(_split_key(b)), []):
                distance = math.dist((x_a, y_a, z_a), (x_b, y_b, z_b))
                if best is None or distance < best[0]:
                    best = (distance, name_a, element_a, name_b, element_b)
        return best

    def _split_key(key: str):
        chain, _, rest = key.partition(":")
        number = "".join(ch for ch in rest if ch.isdigit() or ch == "-")
        icode = rest[len(number):] if number else rest
        return chain, number, icode

    def _is_disulfide(a: str, b: str) -> bool:
        closest = _closest(a, b)
        return bool(closest and closest[2] == "S" and closest[4] == "S"
                    and 1.8 <= closest[0] <= 2.3)

    def _covalent_limit(element_a: str, element_b: str) -> float:
        radius_a = _COVALENT_RADIUS.get(element_a, 0.77)
        radius_b = _COVALENT_RADIUS.get(element_b, 0.77)
        return (radius_a + radius_b) * COVALENT_TOLERANCE + 0.4

    classified: Dict[str, Dict[str, Any]] = {}
    deletable: list = []
    for (res1, res2), atom_bonds in bonds.items():
        pair = frozenset((res1, res2))
        closest = _closest(res1, res2)
        entry: Dict[str, Any] = {
            "pair": [res1, res2],
            "n_atom_bonds": len(atom_bonds),
            "atoms": (None if closest is None else
                      {"closest_distance_angstrom": round(closest[0], 2),
                       "atom_1": f"{closest[1]}:{closest[2]}",
                       "atom_2": f"{closest[3]}:{closest[4]}"}),
        }
        if pair in ssbond_pairs:
            entry["class"] = "protected_ssbond"
        elif pair in link_pairs:
            entry["class"] = "protected_link"
        elif pair in conect_pairs:
            entry["class"] = "protected_conect"
        elif _is_disulfide(res1, res2):
            entry["class"] = "protected_disulfide"
        elif _peptide_bond(res1, res2):
            entry["class"] = "peptide_adjacent"
        elif closest is not None and closest[0] > _covalent_limit(closest[2], closest[4]):
            entry["class"] = "spurious_distance"
            entry["reason"] = (
                f"no SSBOND/LINK/CONECT record, not adjacent in file order, and the "
                f"closest atom pair ({closest[1]}/{closest[3]}) is {closest[0]:.2f} A "
                f"apart, beyond the covalent range for {closest[2]}/{closest[4]} "
                f"({_covalent_limit(closest[2], closest[4]):.2f} A)")
            deletable.append((res1, res2))
        else:
            entry["class"] = "unresolved_contact"
        classified[f"{res1}|{res2}"] = entry

    counts: Dict[str, int] = {}
    for entry in classified.values():
        counts[entry["class"]] = counts.get(entry["class"], 0) + 1
    audit = {
        "n_residues": len(mols),
        "n_inter_residue_bonds": len(bonds),
        "class_counts": counts,
        "protection_records": {
            "ssbond": len(ssbond_pairs), "link": len(link_pairs),
            "conect": len(conect_pairs),
            "cif_struct_conn_used": bool(cif_text),
        },
        "spurious_pairs": deletable,
        "n_spurious_pairs": len(deletable),
        "connections": classified,
        "policy": ("the strict first attempt deletes nothing; only "
                   "spurious_distance pairs may be deleted in the recovery branch, "
                   "and every deletion carries the atom pair and distance that "
                   "justified it"),
    }
    return deletable, audit


def _ordered_residue_keys(pdb_text: str) -> list:
    keys, seen = [], set()
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        chain = line[21:22].strip()
        try:
            resid = str(int(line[22:26]))
        except ValueError:
            continue
        key = f"{chain}:{resid}"
        if key not in seen:
            seen.add(key)
            keys.append(key)
    return keys


def _slice_residues(pdb_text: str, keep) -> str:
    keep = set(keep)
    out = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            out.append(line)
            continue
        chain = line[21:22].strip()
        try:
            resid = str(int(line[22:26]))
        except ValueError:
            out.append(line)
            continue
        if f"{chain}:{resid}" in keep:
            out.append(line)
    return "\n".join(out) + "\n"


def find_valence_failing_residues(pdb_text: str, max_findings: int = 8) -> list:
    """Residues whose own PDB record fails RDKit sanitisation.

    Meeko parses each residue with RDKit before any template matching; a residue
    whose oxygen already carries three bonds raises ``AtomValenceException``
    there, so the failure is local to ONE residue and can be located without
    guessing (e.g., ``Explicit valence for atom O, 3``).  The search is a
    bisection over residue keys, so it costs O(log n) parses.
    """
    keys = _ordered_residue_keys(pdb_text)

    def _fails(subset) -> bool:
        try:
            _residue_mols(_slice_residues(pdb_text, subset))
            return False
        except Exception as exc:  # noqa: BLE001
            text = f'{type(exc).__name__}: {exc}'.lower()
            if 'valence' in text:
                return True
            return False

    findings = []
    if not _fails(keys):
        # The structure parses as a whole: any failure seen on a SLICE would be
        # an artefact of the slicing (removing neighbours changes altloc and
        # termination handling), so nothing is reported and nothing is removed.
        return []
    remaining = list(keys)
    while remaining and len(findings) < max_findings:
        if not _fails(remaining):
            break
        while len(remaining) > 1:
            middle = len(remaining) // 2
            left = remaining[:middle]
            if _fails(left):
                remaining = left
            else:
                remaining = remaining[middle:]
        findings.append(remaining[0])
        remaining = [k for k in keys if k not in findings]
    return findings


def parse_cif_connectivity(cif_text: str) -> Dict[str, Any]:
    """``_struct_conn`` rows as residue-level protection (mmCIF path).

    The PDB path reads SSBOND/LINK/CONECT; an mmCIF entry carries the same facts
    in ``_struct_conn``.  Both are connectivity evidence, so a structure given as
    mmCIF gets its disulfides and covalent links protected exactly the same way.
    """
    header: list = []
    rows: list = []
    in_loop = False
    for raw in cif_text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            in_loop = False
            continue
        if line == 'loop_':
            in_loop = True
            header = []
            continue
        if line.startswith('_'):
            if in_loop:
                header.append(line.split('.', 1)[1].split()[0])
                continue
            key, _, rest = line.partition(' ')
            value = rest.replace("'", '').replace('"', '').strip()
            header.append((key.split('.', 1)[1] if '.' in key else key, value))
            continue
        if in_loop and header:
            tokens = [t.replace("'", '').replace('"', '') for t in line.split()]
            if len(tokens) >= len(header):
                rows.append(dict(zip(header, tokens)))
    ssbond, link = [], []
    for row in rows:
        conn_type = str(row.get('conn_type_id') or '').lower()
        if conn_type not in ('disulf', 'covale', 'metalc'):
            continue
        def pick(*names):
            for name in names:
                if row.get(name):
                    return row[name]
            return None
        c1 = pick('ptnr1_auth_asym_id', 'ptnr1_label_asym_id')
        n1 = pick('ptnr1_auth_seq_id', 'ptnr1_label_seq_id')
        a1 = pick('ptnr1_label_atom_id', 'ptnr1_auth_atom_id')
        c2 = pick('ptnr2_auth_asym_id', 'ptnr2_label_asym_id')
        n2 = pick('ptnr2_auth_seq_id', 'ptnr2_label_seq_id')
        a2 = pick('ptnr2_label_atom_id', 'ptnr2_auth_atom_id')
        if None in (c1, n1, c2, n2):
            continue
        if conn_type == 'disulf':
            ssbond.append(((c1, n1, ''), (c2, n2, '')))
        else:
            link.append(((c1, n1, '', a1 or ''), (c2, n2, '', a2 or '')))
    return {'ssbond': ssbond, 'link': link, 'n_struct_conn_rows': len(rows)}


def preparation_identity_check(pdb_text: str, pdbqt_text: str) -> Dict[str, Any]:
    """Heavy-atom and hydrogen identity between the input and the prepared PDBQT.

    A preparation that "produced a file" is not the same as a preparation that
    kept the chemistry.  This counts heavy atoms per element on both sides and
    compares them, and it verifies that hydrogens were added to the polar atoms
    (N/O/S) rather than the heavy-atom skeleton having been altered.
    """
    def _element_of_prepared(line):
        """PDBQT carries the atom TYPE in the last column (A/NA/OA/HD/...)."""
        tokens = line.split()
        atom_type = tokens[-1].upper() if tokens else ''
        if atom_type:
            if atom_type in ('A',):
                return 'C'
            if atom_type in ('HD', 'HS', 'H'):
                return 'H'
            if atom_type.startswith('N'):
                return 'N'
            if atom_type.startswith('O'):
                return 'O'
            if atom_type.startswith('S'):
                return 'S'
            if atom_type.startswith('C') and atom_type != 'CL':
                return 'C'
            if atom_type.startswith('CL'):
                return 'CL'
            if atom_type.startswith('BR'):
                return 'BR'
            return atom_type
        return (line[76:78].strip() or line[12:16].strip()[:1]).upper()

    def element_counts(text, prepared):
        heavy, hydrogens = {}, 0
        for line in text.splitlines():
            if not line.startswith(('ATOM', 'HETATM')):
                continue
            element = (_element_of_prepared(line) if prepared
                       else (line[76:78].strip() or line[12:16].strip()[:1]).upper())
            if not element:
                continue
            if element in ('H', 'D'):
                hydrogens += 1
                continue
            heavy[element] = heavy.get(element, 0) + 1
        return heavy, hydrogens

    input_heavy, input_h = element_counts(pdb_text, prepared=False)
    output_heavy, output_h = element_counts(pdbqt_text, prepared=True)
    mismatches = {element: {'input': input_heavy.get(element, 0),
                            'prepared': output_heavy.get(element, 0)}
                  for element in sorted(set(input_heavy) | set(output_heavy))
                  if input_heavy.get(element, 0) != output_heavy.get(element, 0)}
    polar_types = ('N', 'NA', 'NS', 'OA', 'OS', 'SA')
    polar_atoms = 0
    for line in pdbqt_text.splitlines():
        if not line.startswith(('ATOM', 'HETATM')):
            continue
        atom_type = (line.split()[-1].upper() if line.split() else '')
        if atom_type in polar_types:
            polar_atoms += 1
    return {
        'input_heavy_atoms': sum(input_heavy.values()),
        'prepared_heavy_atoms': sum(output_heavy.values()),
        'heavy_atom_mismatches': mismatches,
        'heavy_atoms_preserved': not mismatches,
        'input_hydrogens': input_h,
        'prepared_hydrogens': output_h,
        'hydrogens_added': output_h - input_h,
        'polar_atom_types_in_output': polar_atoms,
        'verdict': ('preserved' if not mismatches else 'heavy_atom_identity_lost'),
    }


def _residue_atoms_near_box(pdb_text: str, residue_keys, box_center, box_size,
                            protection: float) -> list:
    """Residues among ``residue_keys`` with any atom near/inside the box."""
    if box_center is None:
        return []
    try:
        center = [float(box_center[0]), float(box_center[1]), float(box_center[2])]
        half = ([float(box_size[0]) / 2.0, float(box_size[1]) / 2.0,
                 float(box_size[2]) / 2.0] if box_size else [12.0, 12.0, 12.0])
    except (TypeError, IndexError, ValueError):
        return []
    wanted = set(residue_keys)
    closest = {}
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        chain = line[21:22].strip()
        try:
            resid = str(int(line[22:26]))
        except ValueError:
            continue
        key = f"{chain}:{resid}"
        if key not in wanted:
            continue
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        clearance = max(abs(xyz[i] - center[i]) - half[i] for i in range(3))
        if key not in closest or clearance < closest[key]:
            closest[key] = clearance
    return [{'residue': key, 'clearance_angstrom': round(value, 2)}
            for key, value in sorted(closest.items()) if value <= protection]


def polymer_from_pdb_with_recovery(pdb_text: str, templates, mk_prep, *,
                                   box_center=None, box_size=None,
                                   protection_angstrom: float = DEFAULT_PROTECTION_ANGSTROM):
    """Build the Meeko Polymer, preserving every connection unless proven spurious.

    Attempt 1 is the normal STRICT path: nothing is deleted.  Only if it fails
    does the recovery branch run, and there it may delete the pairs that
    ``find_excess_inter_residue_bonds`` proved spurious at the atom level; then
    it retries with ``allow_bad_res=True``.  ``audit['ignored_residues']`` lists
    what Meeko skipped and ``audit['ignored_near_site']`` marks the ones that
    make the certificate refuse.
    """
    from meeko import Polymer

    try:
        excess, bond_audit = find_excess_inter_residue_bonds(pdb_text)
    except Exception as exc:  # noqa: BLE001 - a valence failure aborts perception
        excess, bond_audit = [], {'error': f'{type(exc).__name__}: {exc}'[:200]}
    valence_residues = []
    try:
        valence_residues = find_valence_failing_residues(pdb_text)
    except Exception:  # noqa: BLE001 - locating is best effort, refusal is not
        valence_residues = []
    audit: Dict[str, Any] = {
        'bond_hygiene': bond_audit,
        'valence_failing_residues': valence_residues,
        'removed_residues': list(valence_residues),
        'attempts': [],
        'ignored_residues': [],
        'ignored_near_site': [],
        'recovered': False,
    }
    # Meeko parses every residue with RDKit BEFORE it applies
    # residues_to_delete, so an over-valent residue has to leave the PDB text
    # itself; deleting it later never runs.
    effective_pdb = pdb_text
    if valence_residues:
        keep = [key for key in _ordered_residue_keys(pdb_text)
                if key not in set(valence_residues)]
        effective_pdb = _slice_residues(pdb_text, keep)
        audit['removal_near_site'] = _residue_atoms_near_box(
            pdb_text, valence_residues, box_center, box_size, protection_angstrom)
    # the residue is already gone from effective_pdb; asking Meeko to delete it
    # a second time raises "can't find the following residues to delete"
    residues_to_delete = None

    def _attempt(allow_bad_res: bool, bonds_to_delete):
        return Polymer.from_pdb_string(
            effective_pdb, templates, mk_prep,
            set_template=None, residues_to_delete=residues_to_delete,
            allow_bad_res=allow_bad_res, bonds_to_delete=bonds_to_delete,
            blunt_ends=None, wanted_altloc=None, default_altloc='A')

    first_error = None
    try:
        # strict first attempt: NO bond is deleted, connectivity is preserved
        polymer = _attempt(False, None)
        audit['attempts'].append({'allow_bad_res': False,
                                  'bonds_to_delete': 0, 'status': 'ok'})
        return polymer, audit
    except Exception as exc:  # noqa: BLE001 - fall through to the recovery attempt
        first_error = f'{type(exc).__name__}: {exc}'[:400]
        audit['attempts'].append({'allow_bad_res': False,
                                  'bonds_to_delete': len(excess), 'status': 'failed',
                                  'error': first_error})

    try:
        polymer = _attempt(True, excess or None)
    except Exception as exc:  # noqa: BLE001 - keep the audit on the failure
        audit['attempts'].append({'allow_bad_res': True,
                                  'bonds_to_delete': len(excess), 'status': 'failed',
                                  'error': f'{type(exc).__name__}: {exc}'[:400]})
        raise ReceptorPreparationRecoveryError(
            f'Meeko Polymer failed with and without bond hygiene: {exc}', audit) from exc
    audit['attempts'].append({'allow_bad_res': True,
                              'bonds_to_delete': len(excess), 'status': 'ok'})
    audit['recovered'] = True
    audit['first_error'] = first_error
    ignored = []
    try:
        ignored = sorted(str(r) for r in polymer.get_ignored_monomers())
    except Exception:  # noqa: BLE001 - an unreadable audit is not a pass
        ignored = []
        audit['ignored_unreadable'] = True
    audit['ignored_residues'] = ignored
    if ignored:
        audit['ignored_near_site'] = _residue_atoms_near_box(
            pdb_text, ignored, box_center, box_size, protection_angstrom)
    return polymer, audit
