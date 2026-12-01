from kube_jobs import storage, submit_job


CHECKPOINT = ...
EMBEDDINGS_URIS = [...]
paths_str = "[" + ",".join(EMBEDDINGS_URIS) + "]"

submit_job(
    job_name="lymph-nodes-heatmaps",
    username=...,
    image="cerit.io/rationai/base:2.0.6",
    cpu=8,
    memory="40Gi",
    shm="40Gi",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/visualize-validation",
        "uv sync --frozen",
        (
            "uv run -m lymph_nodes --config-name predict_patch"
            " foundation=... "
            " level=..."
            " model.metrics_threshold=..."
            " ++trainer.callbacks.0.mode=..."
            " +model.loss=..."
            f" checkpoint=\"'{CHECKPOINT}'\""
            f" data.predict.paths={paths_str}"
            f" trainer.callbacks.0.manifest_paths={paths_str}"
        ),
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
