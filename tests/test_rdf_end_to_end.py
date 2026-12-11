import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.common.channel_specs import DistanceSpec
from analyses.rdf_analysis import RDF, RDFConfig
from core.app_config import load_app_config
import core.trajectory_loader as trajectory_loader
from analyses.common.base_analysis import FrameLoopConfig
from workflow.workflow_prompts import WorkflowPrompts


FIXTURES = Path(__file__).resolve().parent / "fixtures"
RDF_FIXTURES = FIXTURES / "rdf"
RDF_DYNAMIC_FIXTURES = FIXTURES / "rdf_dt"
WATER_FIXTURE = FIXTURES / "water128.xyz"
KOH_FIXTURE = FIXTURES / "koh_h2o.xyz"


class RDFEndToEndTests(unittest.TestCase):
    def test_prepared_water_rdf_matches_reference(self):
        trajectory = None
        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                trajectory = WorkflowPrompts().prepare_trajectory_from_setup(
                    str(WATER_FIXTURE), str(RDF_FIXTURES / "setup.json")
                )
                analysis = RDF(trajectory)
                analysis.configure(
                    RDFConfig(
                        ref_compound_index=0,
                        axis=DistanceSpec(
                            obs_compound_index=0,
                            ref_labels=["O"],
                            obs_labels=["H"],
                            max_distance=10.0,
                            bin_count=1000,
                        ),
                    )
                )
                analysis.configure_frame_loop(
                    FrameLoopConfig(start_frame=1, nframes=-1, frame_stride=1, update_compounds=False)
                )
                analysis.run()
                output = Path("rdf_H2O_H2O_[Or_Ho].csv")
                generated = np.loadtxt(output, delimiter=";")
            finally:
                if trajectory is not None and not trajectory.fin.closed:
                    trajectory.fin.close()
                os.chdir(cwd)

        reference = np.loadtxt(RDF_FIXTURES / output.name, delimiter=";")
        np.testing.assert_allclose(generated, reference)

    def test_dynamic_topology_rdf_matches_reference(self):
        original_scale = trajectory_loader.BOND_DISTANCE_SCALE
        original_overrides = dict(trajectory_loader.BOND_DISTANCE_OVERRIDES)
        trajectory = None
        try:
            config = load_app_config()
            trajectory_loader.BOND_DISTANCE_SCALE = config["BOND_DISTANCE_SCALE"]
            trajectory_loader.BOND_DISTANCE_OVERRIDES.clear()
            trajectory_loader.BOND_DISTANCE_OVERRIDES.update(config["BOND_DISTANCE_OVERRIDES"])

            with tempfile.TemporaryDirectory() as tmp:
                cwd = os.getcwd()
                try:
                    os.chdir(tmp)
                    with open(KOH_FIXTURE, "r", encoding="utf-8") as trajectory_file:
                        trajectory = trajectory_loader.load_trajectory(
                            trajectory_file, "xyz", np.array([22.7274, 22.7274, 22.7274])
                        )
                        trajectory.read_frame()
                        trajectory.rebuild_topology()

                        analysis = RDF(trajectory)
                        analysis.configure(
                            RDFConfig(
                                ref_compound_index=1,
                                axis=DistanceSpec(
                                    obs_compound_index=1,
                                    ref_labels=["O"],
                                    obs_labels=["H1"],
                                    max_distance=10.0,
                                    bin_count=1000,
                                ),
                            )
                        )
                        analysis.configure_frame_loop(
                            FrameLoopConfig(start_frame=1, nframes=-1, frame_stride=1, update_compounds=True)
                        )
                        analysis.run()
                        output = Path("rdf_H3O2_H3O2_[Or_H1o].csv")
                        generated = np.loadtxt(output, delimiter=";")
                finally:
                    if trajectory is not None and not trajectory.fin.closed:
                        trajectory.fin.close()
                    os.chdir(cwd)
        finally:
            trajectory_loader.BOND_DISTANCE_SCALE = original_scale
            trajectory_loader.BOND_DISTANCE_OVERRIDES.clear()
            trajectory_loader.BOND_DISTANCE_OVERRIDES.update(original_overrides)

        reference = np.loadtxt(RDF_DYNAMIC_FIXTURES / output.name, delimiter=";")
        np.testing.assert_allclose(generated, reference)


if __name__ == "__main__":
    unittest.main()
