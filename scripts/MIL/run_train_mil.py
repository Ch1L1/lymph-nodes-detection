from kube_jobs import storage, submit_job


submit_job(
    job_name=...,
    username=...,
    cpu=8,
    memory="70Gi",
    shm="70Gi",
    # gpu="H100",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/mil-top-k",
        "uv sync --frozen",
        "uv run -m lymph_nodes --config-name=train_mil foundation=??? level=??? mil_type=??? model.metrics_threshold=??? model.pos_weight=??? model.max_bag_size=??? data.num_workers=??? data.kfold_splits=???",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
