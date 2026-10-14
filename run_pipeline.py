"""Entry point of the pipeline.

    python run_pipeline.py --config my_run.config.yaml
    python run_pipeline.py --config my_run.config.yaml --set vae.z_dim=128
    python run_pipeline.py --config my_run.config.yaml --dry-run

The code is in scripts/pipeline/. The settings are in the YAML config (see run.config.example.yaml).
"""

from scripts.pipeline.runner import main

if __name__ == "__main__":
    main()
