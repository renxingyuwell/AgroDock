"""Auditable PDBQT records for standalone wwPDB CCD metal ions.

Meeko 0.7 cannot build a ``Polymer`` when some isolated metals are present.
The protein must still be prepared by Meeko; only the monatomic ion record is
handled here.  Charges below are the formal charges of the named CCD
components, not oxidation states inferred from element names or geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


CCD_ION_REGISTRY_VERSION = "wwPDB-CCD-monatomic-2026-09-17"
CCD_SOURCE_RETRIEVED_DATE = "2026-09-17"
CCD_ION_PARAMETERS = {
    # CCD id: (element, formal charge, GNINA PDBQT type, frozen source CIF SHA256)
    "CA": ("CA", 2.0, "Ca", "5713e078d7604837c4169d281dd40da4dfa21e96340f239776cf32bd3946d65d"),
    "CD": ("CD", 2.0, "Cd", "c83b7b314eda45049267ded7a4575a2a151b45c8c7d3451269ab0de10045272c"),
    "CO": ("CO", 2.0, "Co", "0e3f453c6d6a71b53f02ddd2778842af181174594a465303dc2fdda75b6a362c"),
    "CU": ("CU", 2.0, "Cu", "d323810c8e522c79c00d55cbbd2a7463ee1567ea79be1d4f3b1984eab92d81e3"),
    "FE": ("FE", 3.0, "Fe", "448167ce70b1e6265de6f68f9ece64f3bd78f01bfaea31c6d4c378f74f1f441a"),
    "K": ("K", 1.0, "K", "3b918af6f7214439c3744ac66f8fb4b3bc4416ba960df6d9579aa51e29a5c7f5"),
    "MG": ("MG", 2.0, "Mg", "b7d9dd418bc6c6faad45284c27a54c9bee13b2d9a249db31f78284b9a61b2296"),
    "MN": ("MN", 2.0, "Mn", "34069721472535643756eb140039ced4053cec1f4814f69658e7b244ee2bebc6"),
    "NA": ("NA", 1.0, "Na", "325116dae44c0d864aec19f5a44e1236ef309cc2b54e564d8189ee4c024a20ea"),
    "NI": ("NI", 2.0, "Ni", "cdd8b5beaa09784daf2a74e7ae55d348000e159f831a1a42f4dfafce5c836f89"),
    "ZN": ("ZN", 2.0, "Zn", "dfd90cb88732a63f688150e3768c67b26dc9e9dfcd43037e125781a7e9cd9667"),
    "CL": ("CL", -1.0, "Cl", "0ebfed36965cba75818c63b979fe2ff85160fb45d0d8e6b5096ccba917cd452d"),
    "BR": ("BR", -1.0, "Br", "251c2a100e29c2eec983a8fc6024c928851f1021074bdb1f00e764a1c5d7789a"),
}

METAL_ELEMENTS = {
    "LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN",
    "FE", "CO", "NI", "CU", "ZN", "CD", "HG", "AL", "GA",
}
# CCD-identified monatomic anions use the same frozen-record path, but are
# not metals and must never enter metal-coordination validation.
SINGLE_ATOM_ION_ELEMENTS = METAL_ELEMENTS | {"CL", "BR"}


@dataclass(frozen=True)
class PreparedIon:
    source_line: str
    ccd_id: str
    element: str
    formal_charge: float
    atom_type: str
    source_sha256: str
    chain: str
    residue_number: int
    insertion_code: str
    atom_name: str
    x: float
    y: float
    z: float

    @property
    def identity(self) -> list[object]:
        return [self.chain, self.residue_number, self.insertion_code,
                self.ccd_id, self.atom_name]

    def audit_record(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "ccd_id": self.ccd_id,
            "element": self.element.title(),
            "formal_charge": self.formal_charge,
            "pdbqt_atom_type": self.atom_type,
            "charge_source": f"wwPDB_CCD_{self.ccd_id}_pdbx_formal_charge",
            "charge_source_url": f"https://files.rcsb.org/ligands/download/{self.ccd_id}.cif",
            "charge_source_sha256": self.source_sha256,
            "charge_source_retrieved_date": CCD_SOURCE_RETRIEVED_DATE,
            "ion_parameter_registry_version": CCD_ION_REGISTRY_VERSION,
            "typing_source": "GNINA_smina_atom_constants",
            "typing_source_url": "https://github.com/gnina/gnina/blob/master/gninasrc/lib/atom_constants.h",
        }


def _element(line: str) -> str:
    value = line[76:78].strip().upper() if len(line) >= 78 else ""
    return value or line[12:16].strip().lstrip("0123456789")[:2].upper()


def extract_supported_monatomic_ions(pdb_text: str) -> tuple[list[PreparedIon], list[dict[str, object]]]:
    """Return supported standalone ions and unsupported metal records.

    Component identity is authoritative.  An element-only guess is never used
    to assign formal charge because several metals have multiple oxidation
    states and the PDB residue code is what identifies the CCD component.
    """
    ions: list[PreparedIon] = []
    unsupported: list[dict[str, object]] = []
    records: list[tuple[str, str, str, list[object]]] = []
    for line in pdb_text.splitlines():
        if not line.startswith("HETATM"):
            continue
        element = _element(line)
        if element not in SINGLE_ATOM_ION_ELEMENTS:
            continue
        ccd_id = line[17:20].strip().upper()
        identity = [line[21:22].strip(), int(line[22:26]), line[26:27].strip(),
                    ccd_id, line[12:16].strip()]
        records.append((line, element, ccd_id, identity))
    component_counts: dict[tuple[object, ...], int] = {}
    for _, _, _, identity in records:
        component = tuple(identity[:4])
        component_counts[component] = component_counts.get(component, 0) + 1
    for line, element, ccd_id, identity in records:
        params = CCD_ION_PARAMETERS.get(ccd_id)
        if component_counts[tuple(identity[:4])] != 1:
            unsupported.append({"identity": identity, "element": element,
                                "reason": "ccd_component_is_not_monatomic_in_input"})
            continue
        if params is None or params[0] != element:
            unsupported.append({"identity": identity, "element": element,
                                "reason": "missing_unambiguous_ccd_ion_parameter"})
            continue
        ions.append(PreparedIon(
            source_line=line, ccd_id=ccd_id, element=element,
            formal_charge=params[1], atom_type=params[2],
            source_sha256=params[3],
            chain=identity[0], residue_number=identity[1],
            insertion_code=identity[2], atom_name=identity[4],
            x=float(line[30:38]), y=float(line[38:46]), z=float(line[46:54]),
        ))
    return ions, unsupported


def pdbqt_ion_line(ion: PreparedIon, serial: int) -> str:
    """Render a fixed monatomic ion using PDBQT coordinate/charge columns."""
    return (
        f"HETATM{serial:5d} {ion.atom_name:<4} {ion.ccd_id:>3} "
        f"{ion.chain[:1] or ' '}{ion.residue_number:4d}{ion.insertion_code[:1] or ' '}   "
        f"{ion.x:8.3f}{ion.y:8.3f}{ion.z:8.3f}{1.0:6.2f}{0.0:6.2f}    "
        f"{ion.formal_charge:+6.3f} {ion.atom_type:>2}"
    )


def without_ions(pdb_text: str, ions: Iterable[PreparedIon]) -> str:
    removed = {ion.source_line for ion in ions}
    # CONECT records can refer to removed serials and Meeko does not need them
    # for its residue-template based protein preparation.
    return "\n".join(
        line for line in pdb_text.splitlines()
        if line not in removed and not line.startswith("CONECT")
    ) + "\n"
