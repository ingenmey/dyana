import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from analyses.common.base_analysis import FrameLoopConfig


FIXTURES = Path(__file__).resolve().parent / "fixtures"
DENSITY_FIXTURES = FIXTURES / "density"
LAMMPS_FIXTURE = FIXTURES / "ca(bf4)2_thf.lmp"


class DensityEndToEndTests(unittest.TestCase):
    def test_density_matches_reference_output(self):
        from analyses.density_analysis import DensityAnalysis, DensityConfig
        from workflow.workflow_prompts import WorkflowPrompts

        workflow = WorkflowPrompts()

        with tempfile.TemporaryDirectory() as tmp:
            cwd = os.getcwd()
            traj = None
            try:
                os.chdir(tmp)
                traj = workflow.prepare_trajectory_from_setup(str(LAMMPS_FIXTURE), str(DENSITY_FIXTURES / "setup.json"))
                analysis = DensityAnalysis(traj)
                analysis.configure(
                    DensityConfig(
                        axis="z",
                        step_size=0.1,
                        per_compound_normalization=False,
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
                output = Path("dens.csv")
                self.assertTrue(output.exists())
                generated = np.loadtxt(output, delimiter=";")
            finally:
                if traj is not None and getattr(traj, "fin", None) is not None and not traj.fin.closed:
                    traj.fin.close()
                os.chdir(cwd)

        reference = np.loadtxt(DENSITY_FIXTURES / output.name, delimiter=";")
        np.testing.assert_allclose(generated, reference)


if __name__ == "__main__":
    unittest.main()
