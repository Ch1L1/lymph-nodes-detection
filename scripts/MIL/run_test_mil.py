from kube_jobs import storage, submit_job


submit_job(
    job_name=...,
    username=...,
    cpu=8,
    memory="40Gi",
    shm="40Gi",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/mil-top-k",
        "uv sync --frozen",
        "uv run -m lymph_nodes "
        "--config-name=test_mil "
        "foundation=... "
        "level=... "
        "embedding_set=... "
        "model.metrics_threshold=... "
        "mil_type=... "
        "+model.max_bag_size=... "
        "data.num_workers=... "
        "checkpoint=...,",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
