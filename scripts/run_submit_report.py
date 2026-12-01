from kube_jobs import storage, submit_job


submit_job(
    job_name=...,
    username=...,
    image="cerit.io/rationai/base:2.0.6",
    cpu=4,
    memory="10Gi",
    gpu=None,
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/create-report",
        "uv sync --frozen",
        "uv run -m report --config-dir configs/reporting \
        +reporter=... \
        user=tomas-homola \
        mlflow.tracking_uri=http://mlflow-s3.rationai-mlflow \
        reporter.mask_retrievers.0.dir_name=...",
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
