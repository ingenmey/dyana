import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from analyses.common.base_analysis import FrameLoopConfig
from io_support.input_providers import NullInputProvider
from analyses.pccf_analysis import (
    PCCFAnalysis,
    PCCFCompoundSelection,
    PCCFConfig,
    TransferEvent,
    _count_transfer_chains,
)


class ProtonTransferTrajectory:
    def __init__(self, proton_x_positions):
        self.box_size = np.array([20.0, 20.0, 20.0], dtype=float)
        self._frames = [self._frame(proton_x) for proton_x in proton_x_positions]
        self.coords = self._frames[0].copy()
        self._frame_pointer = 0

        proton_type = CompoundType(
            type_id=0,
            key=("H", (), "proton"),
            formula="H",
            canonical_labels=("H1",),
            label_to_local_index={"H1": 0},
            local_bonds=tuple(),
            local_elements=("H",),
            atomic_masses=(1.0,),
        )
        acceptor_type = CompoundType(
            type_id=1,
            key=("A2", (), "acceptor"),
            formula="A2",
            canonical_labels=("O1", "O2"),
            label_to_local_index={"O1": 0, "O2": 1},
            local_bonds=((0, 1),),
            local_elements=("O", "O"),
            atomic_masses=(16.0, 16.0),
        )
        self.topology_registry = CompoundTypeRegistry([proton_type, acceptor_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                ("H", (), "proton"): np.array([[0]], dtype=np.int32),
                ("A2", (), "acceptor"): np.array([[1, 2], [3, 4], [5, 6]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 1, 1, 1, 1, 1, 1], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 0, 1, 1, 2, 2], dtype=np.int32),
            atom_to_local_index=np.array([0, 0, 1, 0, 1, 0, 1], dtype=np.int32),
        )

    def _frame(self, proton_x):
        return np.array(
            [
                [proton_x, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.2, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [5.2, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.2, 0.0, 0.0],
            ],
            dtype=float,
        )

    def read_frame(self):
        self._frame_pointer += 1
        if self._frame_pointer >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame_pointer].copy()


class PCCFAnalysisTests(unittest.TestCase):
    def build_config(self, **overrides):
        config = PCCFConfig(
            proton_sites=[PCCFCompoundSelection(compound_index=0, labels=["H"])],
            acceptor_sites=[PCCFCompoundSelection(compound_index=1, labels=["O1", "O2"])],
            acceptor_identity="molecule",
            bond_cutoff=1.0,
            dwell_threshold=1,
            max_unassigned_gap=2,
            max_chain_gaps=[1, 3],
        )
        values = vars(config).copy()
        values.update(overrides)
        return PCCFConfig(**values)

    def test_pccf_config_validates_inputs(self):
        self.assertFalse(self.build_config().write_transfer_events)

        with self.assertRaises(ValueError):
            PCCFConfig(
                proton_sites=[],
                acceptor_sites=[PCCFCompoundSelection(compound_index=1, labels=["O1"])],
            )
        with self.assertRaises(ValueError):
            PCCFCompoundSelection(compound_index=0, labels=[])
        with self.assertRaises(ValueError):
            self.build_config(acceptor_identity="cluster")
        with self.assertRaises(ValueError):
            self.build_config(chain_mechanism="neutral")
        with self.assertRaises(ValueError):
            self.build_config(bond_cutoff=0.0)
        with self.assertRaises(ValueError):
            self.build_config(max_unassigned_gap=-1)
        with self.assertRaises(ValueError):
            self.build_config(max_chain_gaps=[])

    def test_short_unassigned_gap_is_bridged_between_stable_residences(self):
        analysis = PCCFAnalysis(
            ProtonTransferTrajectory([0.1, 0.1, 2.5, 2.5, 5.1, 5.1]),
            input_provider=NullInputProvider(),
        )
        analysis.configure(self.build_config(dwell_threshold=2, max_unassigned_gap=2))

        _process_all_frames(analysis, 6)

        self.assertEqual(
            [(event.frame, event.proton_id, event.donor_context, event.acceptor_context) for event in analysis.transfer_events],
            [(4, 0, 0, 1)],
        )

    def test_unstable_excursion_back_to_original_acceptor_emits_no_transfer(self):
        analysis = PCCFAnalysis(
            ProtonTransferTrajectory([0.1, 0.1, 5.1, 0.1, 0.1]),
            input_provider=NullInputProvider(),
        )
        analysis.configure(self.build_config(dwell_threshold=2, max_unassigned_gap=2))

        _process_all_frames(analysis, 5)

        self.assertEqual(analysis.transfer_events, [])

    def test_long_unassigned_gap_breaks_residence_carry_over(self):
        analysis = PCCFAnalysis(
            ProtonTransferTrajectory([0.1, 0.1, 2.5, 2.5, 2.5, 5.1, 5.1]),
            input_provider=NullInputProvider(),
        )
        analysis.configure(self.build_config(dwell_threshold=2, max_unassigned_gap=2))

        _process_all_frames(analysis, 7)

        self.assertEqual(analysis.transfer_events, [])

    def test_count_transfer_chains_links_relays_by_accept_then_donate_order(self):
        chain_counts = _count_transfer_chains(
            [
                TransferEvent(1, 0, 0, 0, 10, 1, 11),
                TransferEvent(3, 1, 1, 1, 11, 2, 12),
                TransferEvent(20, 2, 2, 4, 14, 1, 11),
                TransferEvent(21, 3, 3, 1, 11, 3, 13),
            ],
            max_chain_gap=30,
            mechanism="acidic",
        )

        self.assertEqual(chain_counts, Counter({1: 2, 2: 2}))

    def test_alkaline_chains_follow_donate_then_accept_order(self):
        chain_counts = _count_transfer_chains(
            [
                TransferEvent(1, 0, 0, 0, 10, 1, 11),
                TransferEvent(3, 1, 1, 2, 12, 0, 10),
                TransferEvent(5, 2, 2, 3, 13, 2, 12),
            ],
            max_chain_gap=10,
            mechanism="alkaline",
        )

        self.assertEqual(chain_counts, Counter({1: 1, 2: 1, 3: 1}))

    def test_back_transfer_is_not_a_chain_in_either_mechanism(self):
        events = [
            TransferEvent(1, 0, 0, 0, 10, 1, 11),
            TransferEvent(2, 0, 0, 1, 11, 0, 10),
        ]

        for mechanism in ("acidic", "alkaline"):
            with self.subTest(mechanism=mechanism):
                self.assertEqual(
                    _count_transfer_chains(events, max_chain_gap=10, mechanism=mechanism),
                    Counter({1: 2}),
                )

    def test_run_writes_gap_specific_outputs_with_stable_events(self):
        analysis = PCCFAnalysis(ProtonTransferTrajectory([0.1, 5.1, 5.1, 10.1]), input_provider=NullInputProvider())
        analysis.configure(self.build_config())
        analysis.configure_frame_loop(
            FrameLoopConfig(start_frame=1, nframes=4, frame_stride=1, update_compounds=False)
        )
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                gap1 = Path("pccf_dt1_gap1_A2_H_[O1-2a_Hp].csv")
                gap3 = Path("pccf_dt1_gap3_A2_H_[O1-2a_Hp].csv")
                self.assertTrue(gap1.exists())
                self.assertTrue(gap3.exists())
                gap1_text = gap1.read_text(encoding="utf-8")
                gap3_text = gap3.read_text(encoding="utf-8")
            finally:
                os.chdir(cwd)

        self.assertEqual(_read_rows(gap1_text), [[1.0, 2.0, 1.0, 1.0]])
        self.assertEqual(_read_rows(gap3_text), [[1.0, 1.0, 0.5, 1.0], [2.0, 1.0, 0.5, 0.5]])

    def test_optional_transfer_output_keeps_exact_acceptor_sites(self):
        analysis = PCCFAnalysis(
            ProtonTransferTrajectory([0.01, 5.19]),
            input_provider=NullInputProvider(),
        )
        analysis.configure(self.build_config(max_chain_gaps=[1], write_transfer_events=True))
        analysis.configure_frame_loop(
            FrameLoopConfig(start_frame=1, nframes=2, frame_stride=1, update_compounds=False)
        )

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                transfer_rows = _read_text_rows(
                    Path("pccf_transfers_dt1_A2_H_[O1-2a_Hp].csv").read_text(encoding="utf-8")
                )
            finally:
                os.chdir(cwd)

        self.assertEqual(
            analysis.transfer_events,
            [
                TransferEvent(
                    frame=1,
                    proton_id=0,
                    proton_atom_id=0,
                    donor_context=0,
                    donor_atom_id=1,
                    acceptor_context=1,
                    acceptor_atom_id=4,
                )
            ],
        )
        self.assertEqual(
            transfer_rows,
            [["2", "H[1].H1", "A2[1]", "A2[1].O1", "A2[2]", "A2[2].O2"]],
        )


def _process_all_frames(analysis, nframes):
    for frame_number in range(nframes):
        analysis.process_frame()
        analysis.processed_frames += 1
        if frame_number == nframes - 1:
            break
        analysis.frame_idx += 1
        analysis.traj.read_frame()


def _read_rows(text: str) -> list[list[float]]:
    rows = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        rows.append([float(value) for value in stripped.split(";")])
    return rows


def _read_text_rows(text: str) -> list[list[str]]:
    return [
        [field.strip() for field in line.split(";")]
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


if __name__ == "__main__":
    unittest.main()
