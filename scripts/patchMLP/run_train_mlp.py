from kube_jobs import storage, submit_job


submit_job(
    job_name=...,
    username=...,
    cpu=10,
    memory="30Gi",
    shm="30Gi",
    gpu="A40",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/visualize-validation",
        "uv sync --frozen",
        "uv run -m lymph_nodes --config-name=train_patch foundation=... level=... ",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
