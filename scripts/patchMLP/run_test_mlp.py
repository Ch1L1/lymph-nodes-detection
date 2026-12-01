from kube_jobs import storage, submit_job


CHECKPOINT = ...
RUN_NAME = "Patch MLP Test set"
TEST_PATHS = ...


submit_job(
    job_name=...,
    username=...,
    cpu=5,
    memory="30Gi",
    shm="30Gi",
    # gpu="A40",
    public=False,
    script=[
        "export MLFLOW_TRACKING_URI=http://mlflow-s3.rationai-mlflow",
        "git clone https://gitlab.ics.muni.cz/rationai/digital-pathology/pathology/lymph-nodes.git workdir",
        "cd workdir",
        "git checkout feature/visualize-validation",
        "uv sync --frozen",
        (
            "uv run -m lymph_nodes --config-name=test_patch"
            " foundation=..."
            " model.loss=..."
            " level=..."
            " model.metrics_threshold=..."
            f" 'data.test.paths={TEST_PATHS}'"
            f" 'metadata.run_name=\"{RUN_NAME}\"'"
            f" checkpoint=\"'{CHECKPOINT}'\""
        ),
    ],
    storage=[storage.secure.DATA, storage.secure.PROJECTS],
)
