from abc import ABC, abstractmethod
from dataclasses import dataclass

from io_support.console import console
from io_support.input_providers import InteractiveInputProvider
from io_support.output_writer import compound_tokens


@dataclass(frozen=True)
class FrameLoopConfig:
    start_frame: int = 1
    nframes: int = -1
    frame_stride: int = 1
    update_compounds: bool = False

    def __post_init__(self):
        if self.start_frame < 1:
            raise ValueError("start_frame must be >= 1.")
        if self.nframes != -1 and self.nframes < 1:
            raise ValueError("nframes must be >= 1 or -1.")
        if self.frame_stride < 1:
            raise ValueError("frame_stride must be >= 1.")


class BaseAnalysis(ABC):
    """Shared lifecycle and frame-loop base for migrated analyses."""

    def __init__(self, traj, input_provider=None):
        self.traj = traj
        self.input_provider = input_provider or InteractiveInputProvider()
        self.frame_idx = 0
        self.processed_frames = 0
        self.update_compounds = False
        self.allow_compound_update = True
        self.start_frame = 1
        self.nframes = -1
        self.frame_stride = 1
        self._analysis_configured = False
        self._frame_loop_configured = False

    def get_input_provider(self, provider=None):
        return provider or self.input_provider

    def bind_config(self, config, include=None, exclude=()):
        self.config = config

        if include is None:
            names = vars(config).keys()
        else:
            names = include

        for name in names:
            if name in exclude:
                continue

            value = getattr(config, name)
            if isinstance(value, list):
                value = list(value)
            elif isinstance(value, dict):
                value = dict(value)
            elif isinstance(value, set):
                value = set(value)

            setattr(self, name, value)

        return self

    def get_compound_types(self):
        return self.traj.topology_frame.get_compound_types()

    def resolve_compound_types(self, indices):
        resolved = []
        for index in indices:
            try:
                compound_type = self.traj.topology_frame.get_compound_type_by_index(index)
            except IndexError as exc:
                raise ValueError(f"{type(self).__name__} compound type index is out of range.") from exc
            resolved.append((compound_type, compound_type.key))
        return resolved

    def selection_entries(self, sites):
        tokens = compound_tokens(self.get_compound_types())
        return [(tokens[key], labels) for labels, (_, key) in zip(
            sites.values(), self.resolve_compound_types(sites)
        )]

    def skip_to_start(self):
        self.frame_idx = 0
        if self.start_frame > 1:
            console.info(f"Skipping forward to frame {self.start_frame}.")
            while self.frame_idx < self.start_frame - 1:
                self.traj.read_frame()
                self.frame_idx += 1

    def _execute_frame_loop(self):
        while self.nframes != 0:
            try:
                should_process = True
                if self.update_compounds:
                    self.traj.rebuild_topology()
                    should_process = self.post_compound_update()

                if should_process:
                    self.process_frame()
                    self.processed_frames += 1
                    if self.processed_frames % 100 == 0:
                        console.progress(f"Processed {self.processed_frames} frames (current frame {self.frame_idx+1})")

                for _ in range(self.frame_stride):
                    if self.nframes > 0:
                        self.nframes -= 1
                        if self.nframes == 0:
                            break
                    self.traj.read_frame()
                    self.frame_idx += 1

            except ValueError:
                console.info("End of trajectory reached.")
                break

            except KeyboardInterrupt:
                console.warn("Interrupt received. Exiting the frame loop and post-processing collected data.")
                break

    def run(self):
        if not self._analysis_configured:
            console.section("Analysis Setup")
            self.setup()
        if not self._frame_loop_configured:
            console.section("Frame Loop")
            frame_loop = self.prompt_frame_loop_config()
            self.configure_frame_loop(frame_loop)
        self.skip_to_start()
        console.section("Run")
        console.plain("Running analysis...")
        self._execute_frame_loop()
        console.section("Results")
        console.key_value("Processed frames", self.processed_frames)
        self.postprocess()

    def setup(self):
        self.configure(self.prompt_config())

    def prompt_config(self, provider=None):
        raise NotImplementedError(f"{type(self).__name__} must implement prompt_config().")

    def configure_frame_loop(self, frame_loop):
        self.update_compounds = bool(frame_loop.update_compounds) if self.allow_compound_update else False
        self.start_frame = frame_loop.start_frame
        self.nframes = frame_loop.nframes
        self.frame_stride = frame_loop.frame_stride
        self._frame_loop_configured = True
        return self

    def mark_configured(self):
        self._analysis_configured = True
        return self

    def prompt_frame_loop_config(self, provider=None):
        input_provider = self.get_input_provider(provider)
        if self.allow_compound_update:
            update_compounds = input_provider.ask_bool(
                "Perform molecule recognition and update compound list in each frame?",
                False,
            )
        else:
            update_compounds = False
            console.info("Per-frame molecule recognition is disabled for this analysis.")

        return FrameLoopConfig(
            update_compounds=update_compounds,
            start_frame=input_provider.ask_int(
                "In which trajectory frame to start processing the trajectory?",
                1,
                minval=1,
            ),
            nframes=input_provider.ask_int(
                "How many trajectory frames to read (from this position on)?",
                -1,
                "all",
            ),
            frame_stride=input_provider.ask_int(
                "Use every n-th read trajectory frame for the analysis:",
                1,
                minval=1,
            ),
        )

    @abstractmethod
    def configure(self, config):
        pass

    def post_compound_update(self):
        return True

    @abstractmethod
    def process_frame(self):
        pass

    @abstractmethod
    def postprocess(self):
        pass

    def compound_selection(self, role="reference", multi=False, prompt_text=None, provider=None):
        input_provider = self.get_input_provider(provider)
        compound_types = list(self.get_compound_types())
        console.plain("")
        console.plain("Available compounds:")
        for i, compound_type in enumerate(compound_types, start=1):
            count = self.traj.topology_frame.get_molecule_count(compound_type)
            console.key_value(str(i), f"{compound_type.formula} (Number: {count})", indent=2)
        console.plain("")

        if multi:
            prompt_str = prompt_text or f"Choose the {role} compounds (comma-separated numbers): "
            choices = input_provider.ask_str(prompt_str).strip()
            idxs = [int(x.strip()) - 1 for x in choices.split(',') if x.strip()]
            return [(i, compound_types[i]) for i in idxs]
        else:
            prompt_str = prompt_text or f"Choose the {role} compound (number): "
            idx = input_provider.ask_int(prompt_str, 1, minval=1) - 1
            return idx, compound_types[idx]

    def atom_selection(self, role="reference", compound=None, prompt_text=None, allow_empty=False, provider=None):
        input_provider = self.get_input_provider(provider)
        if compound is not None:
            default_prompt = "Which atom(s) in {role} compound {compound_num} ({compound_name})? (comma-separated) "
        else:
            default_prompt = "Which atom(s) in {role} compound? (comma-separated) "

        prompt_str = (prompt_text or default_prompt).format(
            role=role,
            compound_num=compound.type_id + 1 if compound else "",
            compound_name=compound.formula if compound else ""
        )

        if compound is not None:
            console.plain(f"Available labels: {', '.join(compound.canonical_labels)}")

        if allow_empty:
            answer = input_provider.ask_str(prompt_str, default="")
        else:
            answer = input_provider.ask_str(prompt_str)

        return [s.strip() for s in answer.split(',') if s.strip()]
