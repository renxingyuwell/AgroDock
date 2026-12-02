"""Build audited, user-supplied species-paired MSAs for joint prediction.

The protocol deliberately refuses to choose between paralogs.  A species is
retained only when every distinct protein chain supplies exactly one homolog
and the native predictor will not deduplicate that homolog against its query.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import re
import shutil


UNIPROT = re.compile(
    r"(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)(?P<species>[A-Z0-9]{1,5})"
)
UNIREF = re.compile(r"^UniRef100_[^_]+_([^_/]+)")


def species_key(description: str) -> str | None:
    """Return a predictor-native species key without inventing taxonomy."""
    match = UNIPROT.match(description.strip())
    if match:
        return match.group("species")
    match = UNIREF.match(description.strip())
    return match.group(1) if match else None


def a3m_records(path, query: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    description = None
    sequence = ""
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if description is not None:
                records.append((description, sequence))
            description, sequence = line[1:], ""
        elif description is None:
            raise ValueError("invalid_a3m_header")
        else:
            sequence += line
    if description is not None:
        records.append((description, sequence))
    if not records or records[0][1] != query:
        raise ValueError("msa_query_sequence_mismatch")
    for _, sequence in records:
        aligned = "".join(c for c in sequence if not c.islower() and c != ".")
        if len(aligned) != len(query) or any(c not in "ACDEFGHIKLMNPQRSTVWYBXZJUO-" for c in aligned):
            raise ValueError("invalid_a3m_alignment_columns")
    return records


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_paired_msas(proteins, directory, paths):
    """Validate and curate one complete species-paired MSA set."""
    keys = {p["source_chain"] for p in proteins}
    if not isinstance(paths, dict) or set(paths) != keys:
        raise ValueError("paired_msa_paths_require_complete_source_chain_keys")
    if len(proteins) < 2 or len({p["sequence"] for p in proteins}) < 2:
        raise ValueError("species_pairing_requires_distinct_protein_sequences")
    directory = Path(directory)
    parsed = {}
    excluded = []
    seen_sequences = {}
    for protein in proteins:
        chain = protein["source_chain"]
        records = a3m_records(paths[chain], protein["sequence"])
        by_species = {}
        seen = {records[0][1].replace("-", "").replace(".", "").upper()}
        for description, sequence in records[1:]:
            key = species_key(description)
            if key is None:
                raise ValueError("paired_msa_species_header_not_supported")
            if key in by_species:
                raise ValueError("ambiguous_multiple_paired_homologs_per_species")
            by_species[key] = (description, sequence)
            native_sequence = sequence.replace("-", "").replace(".", "").upper()
            if native_sequence in seen:
                excluded.append({"source_chain": chain, "species_key": key,
                                 "reason": "native_sequence_deduplication"})
            seen.add(native_sequence)
        digest = _sha256(paths[chain])
        previous = seen_sequences.setdefault(protein["sequence"], digest)
        if previous != digest:
            raise ValueError("identical_sequence_paired_msa_conflict")
        parsed[chain] = (records[0], by_species)

    common = set.intersection(*(set(rows[1]) for rows in parsed.values()))
    retained = sorted(common - {row["species_key"] for row in excluded})
    if not retained:
        raise ValueError("paired_msa_no_complete_informative_species_keys")
    codes = {key: index + 1 for index, key in enumerate(retained)}
    output = []
    for index, protein in enumerate(proteins):
        chain = protein["source_chain"]
        query, rows = parsed[chain]
        original = directory / f"paired_source_{index:02d}.a3m"
        shutil.copyfile(paths[chain], original)
        curated = directory / f"paired_chain_{index:02d}.a3m"
        content = ">" + query[0] + "\n" + query[1] + "\n" + "".join(
            ">" + rows[key][0] + "\n" + rows[key][1] + "\n" for key in retained
        )
        curated.write_text(content)
        output.append({
            "source_chain": chain,
            "prediction_chain": protein["prediction_chain"],
            "path": str(curated.resolve()),
            "sha256": _sha256(curated),
            "source_path": str(original.resolve()),
            "source_sha256": _sha256(original),
            "paired_species_keys": retained,
            "boltz_species_codes": codes,
            "query_and_paired_sequence_count": len(retained) + 1,
        })
    union = set.union(*(set(rows[1]) for rows in parsed.values()))
    audit = {
        "schema_version": "1.0",
        "policy": "one supplied homolog per native species identifier; complete across chains; no inferred paralog choice",
        "native_header_policy": (
            "Protenix 2.0.0 UniProt/UniRef100 regex; Boltz 2.2.1 CSV uses shared opaque "
            "positive integer codes, not inferred NCBI taxonomy IDs"
        ),
        "shared_observed_species_keys": sorted(common),
        "retained_species_keys": retained,
        "excluded_duplicate_sequences": excluded,
        "unshared_species_keys": sorted(union - common),
        "biological_partner_identity_verified": False,
        "records": output,
    }
    return output, audit


def boltz_paired_csv(protein, unpaired_path, paired_record, path):
    """Combine paired and unpaired rows in Boltz's native CSV representation."""
    query = protein["sequence"]
    paired = a3m_records(paired_record["path"], query)
    unpaired = a3m_records(unpaired_path, query)
    with Path(path).open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence", "key"])
        writer.writerow([query, ""])
        # Paired rows come first so native deduplication cannot replace them by
        # an unpaired occurrence of the same sequence.
        for description, sequence in paired[1:]:
            writer.writerow([
                sequence.replace(".", ""),
                paired_record["boltz_species_codes"][species_key(description)],
            ])
        for _, sequence in unpaired[1:]:
            writer.writerow([sequence.replace(".", ""), ""])
    return {
        "path": str(Path(path).resolve()),
        "sha256": _sha256(path),
        "paired_species_keys": paired_record["paired_species_keys"],
        "boltz_species_codes": paired_record["boltz_species_codes"],
        "policy": "query, curated species rows, supplementary unpaired; native deduplication retained",
    }
