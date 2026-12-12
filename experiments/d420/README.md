# D-420 performance experiments

This branch preserves work in progress separately from the integration candidate. The scripts are research tools with workspace-specific paths. Review the paths and build inputs before rerunning. The original layout placed these folders inside work/ beside the d420-perf checkout. CPU binaries, recordings, local environments and service credentials are excluded. The adaptive input script regenerates the synthetic ocean-front section on a machine with the simulator installed.

The two HF summaries use candidate c86335f7. The depth benchmark covers a 400 m band across 24 sectors and the simulation benchmark uses four one-ping host scenes. Timings do not measure the whole integration suite. See each folder for the corresponding experiments. Production changes live on separate branches.
