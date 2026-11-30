"""Utilitários compartilhados para configuração do MLflow."""

import os
from pathlib import Path
from typing import Optional, Tuple


def restore_run_folders(tracking_dir: str) -> None:
    """Recria pastas vazias das execuções, que o git não versiona.

    Sem elas o MLflow responde "Run not found" para execuções antigas e a
    comparação de acurácia antes da promoção deixa de funcionar.
    """
    # Estrutura: <tracking_dir>/<experiment_id>/<run_id>/meta.yaml
    for meta_file in Path(tracking_dir).glob(f"*/{'[0-9a-f]' * 32}/meta.yaml"):
        for folder in ("artifacts", "metrics", "params"):
            (meta_file.parent / folder).mkdir(exist_ok=True)


def resolve_tracking_paths() -> Tuple[str, Optional[str]]:
    """Retorna (tracking_uri, tracking_dir) usando env vars ou defaults."""
    tracking_uri_env = os.environ.get("MLFLOW_TRACKING_URI")
    tracking_dir: Optional[str] = None

    # Versões recentes do MLflow bloqueiam o backend em arquivos (./mlruns) por
    # padrão. O pipeline versiona essa pasta como snapshot, então mantemos o uso.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

    if tracking_uri_env:
        tracking_uri = tracking_uri_env
        if tracking_uri.startswith("file://"):
            tracking_dir = tracking_uri[len("file://") :]
    else:
        repo_dir = os.path.dirname(os.path.abspath(__file__))
        tracking_folder = os.environ.get("MLFLOW_TRACKING_FOLDER")
        if not tracking_folder:
            tracking_folder = "mlruns_ci_snapshot" if os.environ.get("CI") else "mlruns_local"
        if not os.path.isabs(tracking_folder):
            tracking_folder = os.path.join(repo_dir, tracking_folder)
        os.makedirs(tracking_folder, exist_ok=True)
        restore_run_folders(tracking_folder)
        tracking_dir = tracking_folder
        tracking_uri = f"file://{tracking_dir}"

    return tracking_uri, tracking_dir
