import csv
import re
from pathlib import Path

from io_support.output_writer import protect_inputs


_ATOM = re.compile(r"([^\[]+)\[(\d+)\]\.(.+)")
_COLUMNS = ("frame", "proton", "donor_site", "acceptor_site")


def read_transfer_events(path, topology):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Transfer event list not found: {path}")
    protect_inputs(path)
    compounds = topology.get_compound_types()

    def atom_id(token):
        match = _ATOM.fullmatch(token)
        if match is None or int(match[2]) < 1:
            raise ValueError(f"Invalid atom identity: {token!r}")
        formula, number, label = match.groups()
        index = int(number) - 1
        matches = []
        for compound in compounds:
            if compound.formula != formula or label not in compound.label_to_local_index:
                continue
            rows = topology.get_molecule_atom_ids(compound)
            if index < len(rows):
                matches.append(int(rows[index, compound.label_to_local_index[label]]))
        if len(matches) != 1:
            raise ValueError(f"Could not resolve unique atom identity {token!r} in the current topology.")
        return matches[0]

    with path.open(encoding="utf-8", newline="") as stream:
        header = next(csv.reader([stream.readline().removeprefix("# ")], delimiter=";", skipinitialspace=True))
        if not all(name in header for name in _COLUMNS):
            raise ValueError(f"Missing transfer event columns in {path}.")
        indices = [header.index(name) for name in _COLUMNS]
        events = []
        for row in csv.reader(stream, delimiter=";", skipinitialspace=True):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Wrong number of transfer event fields in {path}.")
            frame, proton, donor, acceptor = (row[i] for i in indices)
            if int(frame) < 1:
                raise ValueError("Transfer-event frame numbers must start at 1.")
            events.append((int(frame) - 1, atom_id(proton), atom_id(donor), atom_id(acceptor)))
    return sorted(events, key=lambda event: event[0])
