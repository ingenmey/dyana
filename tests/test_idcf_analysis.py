import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.common.base_analysis import FrameLoopConfig
from analyses.idcf_analysis import (
    IDCFAnalysis,
    IDCFCompoundSelection,
    IDCFConfig,
    _interval_correlation,
)
from core.topology import CompoundType, CompoundTypeRegistry, TopologyFrame
from io_support.input_providers import NullInputProvider


class IdentityTrajectory:
    def __init__(self, proton_x_positions):
        self.box_size = np.array([40.0, 40.0, 40.0])
        self._frames = [self._frame(*positions) for positions in proton_x_positions]
        self.coords = self._frames[0].copy()
        self._frame_pointer = 0

        proton_type = CompoundType(
            type_id=0,
            key=("HP", (), "protons"),
            formula="HP",
            canonical_labels=("H1", "H2"),
            label_to_local_index={"H1": 0, "H2": 1},
            local_bonds=((0, 1),),
            local_elements=("H", "H"),
            atomic_masses=(1.0, 1.0),
        )
        acceptor_type = CompoundType(
            type_id=1,
            key=("A", (), "acceptors"),
            formula="A",
            canonical_labels=("O1",),
            label_to_local_index={"O1": 0},
            local_bonds=tuple(),
            local_elements=("O",),
            atomic_masses=(16.0,),
        )
        self.topology_registry = CompoundTypeRegistry([proton_type, acceptor_type])
        self.topology_frame = TopologyFrame(
            registry=self.topology_registry,
            molecule_atom_ids_by_key={
                proton_type.key: np.array([[0, 1]], dtype=np.int32),
                acceptor_type.key: np.array([[2], [3]], dtype=np.int32),
            },
            atom_to_type_id=np.array([0, 0, 1, 1], dtype=np.int32),
            atom_to_molecule_index=np.array([0, 0, 0, 1], dtype=np.int32),
            atom_to_local_index=np.array([0, 1, 0, 0], dtype=np.int32),
        )

    @staticmethod
    def _frame(proton1_x, proton2_x):
        return np.array(
            [
                [proton1_x, 0.0, 0.0],
                [proton2_x, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
            ]
        )

    def read_frame(self):
        self._frame_pointer += 1
        if self._frame_pointer >= len(self._frames):
            raise ValueError("End of trajectory")
        self.coords = self._frames[self._frame_pointer].copy()


def parse_numeric_table(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            rows.append([float(value) for value in line.split(";")])
    return np.asarray(rows)


class IDCFAnalysisTests(unittest.TestCase):
    def build_config(self, **overrides):
        values = dict(
            proton_sites=[IDCFCompoundSelection(0, ["H1", "H2"])],
            acceptor_sites=[IDCFCompoundSelection(1, ["O1"])],
            acceptor_identity="molecule",
            bond_cutoff=None,
            use_continuous=False,
            apply_correction=True,
            corr_depth=4,
            frame_time_fs=1000.0,
            write_lifetime_histogram=False,
            lifetime_max_ps=None,
            lifetime_bin_count=100,
            lifetime_gap_ps=0.0,
        )
        values.update(overrides)
        return IDCFConfig(**values)

    def run_analysis(self, frames, config, frame_stride=1):
        analysis = IDCFAnalysis(IdentityTrajectory(frames), input_provider=NullInputProvider())
        analysis.configure(config)
        analysis.configure_frame_loop(
            FrameLoopConfig(
                start_frame=1,
                nframes=len(frames),
                frame_stride=frame_stride,
                update_compounds=False,
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            try:
                os.chdir(tmp)
                analysis.run()
                outputs = {
                    path.name: parse_numeric_table(path)
                    for path in Path(tmp).glob("*.csv")
                }
            finally:
                os.chdir(previous)
        return analysis, outputs

    def test_config_and_optional_cutoff(self):
        with self.assertRaises(ValueError):
            self.build_config(lifetime_gap_ps=-1.0)

        analysis = IDCFAnalysis(IdentityTrajectory([(1.6, 1.7)]))
        analysis.configure(self.build_config(bond_cutoff=1.0))
        self.assertEqual(set(analysis._collect_frame_entities()), {(0, ()), (1, ())})

        analysis = IDCFAnalysis(IdentityTrajectory([(1.6, 1.7)]))
        analysis.configure(self.build_config())
        self.assertEqual(set(analysis._collect_frame_entities()), {(0, (0, 1)), (1, ())})

    def test_interval_correlation_matches_binary_definition(self):
        intervals = [(0, 2), (4, 6)]
        occupancy = np.array([1, 1, 0, 0, 1, 1], dtype=float)
        expected = np.correlate(occupancy, occupancy, mode="full")[5:11]

        np.testing.assert_allclose(_interval_correlation(intervals, 6, False), expected)
        np.testing.assert_allclose(_interval_correlation(intervals, 6, True), [4, 2, 0, 0, 0, 0])

    def test_intermittent_outputs_raw_and_corrected_state_and_summary_idcfs(self):
        _, outputs = self.run_analysis(
            [(0.1, 0.2), (0.1, 5.1), (0.1, 0.2)],
            self.build_config(corr_depth=3),
        )

        raw_summary = outputs["idcf_int_raw_A_HP_[O1a_H1-2p].csv"]
        corrected_summary = outputs["idcf_int_corr_A_HP_[O1a_H1-2p].csv"]
        corrected_n0 = outputs["idcf_int_corr_n0_A_HP_[O1a_H1-2p].csv"]
        corrected_n1 = outputs["idcf_int_corr_n1_A_HP_[O1a_H1-2p].csv"]

        np.testing.assert_allclose(raw_summary[:, 1], [1.0, 0.0, 1.0])
        np.testing.assert_allclose(corrected_summary[:, 1], [1.0, -5.0 / 13.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(corrected_n0[:, 1], [1.0, -0.5, 1.75])
        np.testing.assert_allclose(corrected_n1[:, 1], [1.0, -0.2, -0.2])

    def test_continuous_idcf_uses_sampled_frame_time_once(self):
        _, outputs = self.run_analysis(
            [(0.1, 0.2), (0.1, 5.1), (0.1, 0.2), (0.1, 5.1), (0.1, 0.2)],
            self.build_config(use_continuous=True, corr_depth=3),
            frame_stride=2,
        )

        summary = outputs["idcf_con_A_HP_[O1a_H1-2p].csv"]
        np.testing.assert_allclose(summary, [[0.0, 1.0], [2.0, 1.0], [4.0, 1.0]])
        self.assertFalse(any(name.startswith("idcf_corrected") for name in outputs))

    def test_lifetime_histogram_uses_complete_merged_windows(self):
        frames = [
            (0.1, 0.2),
            (0.1, 5.1),
            (0.1, 5.1),
            (0.1, 0.2),
            (0.1, 5.1),
            (0.1, 5.1),
            (0.1, 0.2),
        ]
        _, outputs = self.run_analysis(
            frames,
            self.build_config(
                apply_correction=False,
                write_lifetime_histogram=True,
                lifetime_max_ps=4.0,
                lifetime_bin_count=4,
                lifetime_gap_ps=1.0,
            ),
        )

        self.assertEqual(outputs["idcf_hist_n0_A_HP_[O1a_H1-2p].csv"][:, 1].sum(), 1.0)
        self.assertEqual(outputs["idcf_hist_n2_A_HP_[O1a_H1-2p].csv"][:, 1].sum(), 1.0)
        n1 = outputs["idcf_hist_n1_A_HP_[O1a_H1-2p].csv"]
        self.assertEqual(n1[:, 1].sum(), 0.0)


if __name__ == "__main__":
    unittest.main()
