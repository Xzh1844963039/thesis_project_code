# Graduation Thesis Project Code

This repository contains the code, scripts, environment configuration files, selected logs, and project documentation for my undergraduate graduation thesis project.

Project topic:
Gap-aware Chain-of-Thought data optimization for student model learning in mathematical reasoning.

Folder structure:

- code/: Main Python source code, including CoT generation, local CoT revision, data processing, training, merging, and evaluation scripts.
- scripts/: Shell scripts for running training, evaluation, merging, and experiment pipelines.
- configs/: Conda environment files, Python package requirements, and system/GPU information.
- logs/: Selected logs from CoT generation, model training, model merging, and benchmark evaluation.
- models/: Model path records.
- docs/: Check summaries and server-side data/model path notes.

Large data and model files:

Large data files and base model checkpoints are kept on the server instead of being uploaded to GitHub because they exceed GitHub/LFS size limits.

Server project path:

/data/xzh/thesis_project_code

Large data directory on server:

/data/xzh/thesis_project_code/data

Base models on server:

/data/xzh/thesis_project_code/models/checkpoints/Qwen2.5-Math-1.5B
/data/xzh/thesis_project_code/models/checkpoints/Qwen2.5-Math-7B

More details are recorded in:

docs/server_data_and_model_paths.txt
models/model_paths.txt
