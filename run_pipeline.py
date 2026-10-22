"""Entry point of the pipeline.

    python run_pipeline.py --config my_run.config.yaml
    python run_pipeline.py --config my_run.config.yaml --set fusion.epochs=100
    python run_pipeline.py --config my_run.config.yaml --dry-run              # what would run
    python run_pipeline.py --config my_run.config.yaml --dry-run --commands   # with the full commands

The code is in deepsynth/pipeline/. The settings are in the YAML config (see run.config.example.yaml).
"""

from deepsynth.pipeline.runner import main

if __name__ == "__main__":
    main()
