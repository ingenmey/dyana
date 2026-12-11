import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.common.base_analysis import FrameLoopConfig
from analyses.neighbor_count_analysis import (
    NeighborCountAnalysis,
    NeighborCountConfig,
    ObservableConfig,
    ObservedSiteConfig,
)
from workflow.workflow_prompts import WorkflowPrompts


FIXTURES = Path(__file__).resolve().parent / "fixtures"
NCOUNT_FIXTURES = FIXTURES / "ncount"
LAMMPS_FIXTURE = FIXTURES / "ca(bf4)2_thf.lmp"


class NeighborCountEndToEndTests(unittest.TestCase):
    def test_programmatic_prepared_setup_path_reproduces_reference_ncount(self):
        workflow = WorkflowPrompts()

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            traj = None
            try:
                os.chdir(tmp)
                traj = workflow.prepare_trajectory_from_setup(
                    str(LAMMPS_FIXTURE),
                    str(NCOUNT_FIXTURES / "setup.json"),
                )
                analysis = NeighborCountAnalysis(traj)
                analysis.configure(
                    NeighborCountConfig(
                        ref_compound_index=1,
                        observables=[
                            ObservableConfig(
                                ref_labels=["O"],
                                observed_sites=[
                                    ObservedSiteConfig(compound_index=1, labels=["O"], cutoff=4.0),
                                ],
                            ),
                        ],
                    )
                )
                analysis.configure_frame_loop(
                    FrameLoopConfig(
                        start_frame=1,
                        nframes=-1,
                        frame_stride=1,
                        update_compounds=False,
                    )
                )
                analysis.run()
                marginal_output = Path("ncount_1_C4H8O_C4H8O_[Or_Oo].csv")
                generated = np.loadtxt(marginal_output, delimiter=";")
            finally:
                if traj is not None and getattr(traj, "fin", None) is not None and not traj.fin.closed:
                    traj.fin.close()
                os.chdir(cwd)

        reference = np.loadtxt(NCOUNT_FIXTURES / marginal_output.name, delimiter=";")
        np.testing.assert_allclose(generated, reference)


if __name__ == "__main__":
    unittest.main()
