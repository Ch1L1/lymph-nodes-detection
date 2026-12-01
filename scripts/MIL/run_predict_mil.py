from kube_jobs import storage, submit_job


EMBEDDINGS_URI = ...

submit_job(
    job_name=...,
    username=...,
    cpu=8,
    memory="35Gi",
    shm="35Gi",
    gpu=...,
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/mil-top-k",
        "uv sync --frozen",
        f"uv run -m lymph_nodes --config-name=predict_mil "
        f"foundation=... "
        f"level=... "
        f"mil_type=... "
        f"checkpoint=... "
        f"data.num_workers=... "
        f"+model.max_bag_size=... "
        f"embeddings_uri=\"['{EMBEDDINGS_URI}']\"",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
