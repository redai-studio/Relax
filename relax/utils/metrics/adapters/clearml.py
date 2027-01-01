# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import json
import subprocess
from argparse import Namespace
from pathlib import Path

from relax.utils import tracing
from relax.utils.env import Envs, is_env_set
from relax.utils.logging_utils import get_logger
from relax.utils.misc import SingletonMeta


logger = get_logger(__name__)


def _task_id_path(args: Namespace) -> Path | None:
    if not getattr(args, "clearml_resume", False):
        return None
    if not getattr(args, "use_metrics_service", False):
        logger.warning("--clearml-resume requires --use-metrics-service; skipping automatic resume")
        return None
    save_dir = str(getattr(args, "save", None) or "")
    if not save_dir.strip() or "://" in save_dir:
        logger.warning("--clearml-resume requires a local or shared --save directory; skipping automatic resume")
        return None
    return Path(save_dir) / "clearml_task.json"


def _read_task_id(path: Path) -> str | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        task_id = data.get("task_id") if isinstance(data, dict) else None
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("expected a non-empty task_id string")
        return task_id.strip()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        logger.warning("Ignoring ClearML task metadata at %s: %s", path, error)
        return None


class _ClearMLAdapter(metaclass=SingletonMeta):
    _task = None

    @staticmethod
    def _repo_root() -> Path:
        return Path(__file__).resolve().parents[4]

    @staticmethod
    def _run_git_command(cmds: list[str], directory_path: Path) -> str:
        if not directory_path.is_dir():
            return f"error: directory not found: {directory_path}"

        try:
            subprocess.run(
                ["git", "rev-parse", "--git-dir"],
                cwd=directory_path,
                capture_output=True,
                text=True,
                check=True,
            )
        except Exception as exc:
            return f"error: not a git repository at {directory_path}: {exc}"

        try:
            result = subprocess.run(
                cmds,
                cwd=directory_path,
                capture_output=True,
                text=True,
                check=True,
            )
            return result.stdout
        except subprocess.CalledProcessError as exc:
            return f"error: git command failed: {exc.stderr}"
        except Exception as exc:  # pragma: no cover - defensive logging path
            return f"error: unexpected failure: {exc}"

    def _connect_git_metadata(self, args) -> None:
        repo_root = self._repo_root()
        self._task.set_repo(str(repo_root))
        self._task.set_user_properties(relax_repo_root=str(repo_root))

        # ClearML may serialize the entire configuration as JSON, including Megatron dtypes.
        config_json = json.dumps(vars(args), ensure_ascii=False, indent=2, default=str)
        self._task.connect_configuration(json.loads(config_json), name="Hyperparameters")
        self._task.connect_configuration(
            {
                "repo_root": str(repo_root),
                "config json": config_json,
            },
            name="config",
        )
        self._task.connect_configuration(
            {"git log": self._run_git_command(["git", "--no-pager", "log", "-8"], repo_root)},
            name="git log",
        )
        self._task.connect_configuration(
            {"git status": self._run_git_command(["git", "status"], repo_root)},
            name="git status",
        )

    def __init__(self, args):
        assert args.use_clearml, f"{args.use_clearml=}"
        self.project_name, self.experiment_name, self.tags = self._get_task_info(args)

        import clearml

        task_path = _task_id_path(args)
        saved_task_id = _read_task_id(task_path) if task_path else None
        resume_task_id = (getattr(args, "clearml_resume_task_id", None) or "").strip() or saved_task_id
        self._task: clearml.Task = clearml.Task.init(
            project_name=self.project_name,
            task_name=self.experiment_name,
            tags=self.tags,
            reuse_last_task_id=resume_task_id or False,
            # Relax reports absolute steps. Integer 0 (unlike False) keeps history and zeros the offset before fork.
            continue_last_task=0 if resume_task_id else False,
            output_uri=False,
            auto_connect_frameworks={"tensorboard": False, "pytorch": False},
        )
        if resume_task_id and self._task.id != resume_task_id:
            logger.warning(
                "ClearML task ID mismatch on resume (requested=%s, actual=%s)", resume_task_id, self._task.id
            )
        if task_path and saved_task_id != self._task.id:
            from relax.utils.agentic_obs.writers import atomic_write_json

            atomic_write_json(task_path, {"task_id": self._task.id})
        with tracing.stage("relax.clearml.task") as span:
            span.freeze_end(span.start_time)
            span.set("clearml.project.name", self.project_name)
            span.set("clearml.task.id", self._task.id)
            span.set("clearml.project.id", self._task.project)
            span.set("clearml.task.name", self._task.name)
        try:
            from relax.utils.agentic_obs.tracking import record_clearml_task

            record_clearml_task(args, self._task)
        except Exception as error:
            logger.warning("agentic_obs: ClearML task binding unavailable: %s", error)
        self._connect_git_metadata(args)
        logger.info(
            f"Saving clearml log to project: {self.project_name}, experiment: {self.experiment_name}, tags: {self.tags}"
        )

    def _get_task_info(self, args):
        project_name = args.tb_project_name or Envs.CLEARML_PROJECT
        experiment_name = args.tb_experiment_name or Envs.CLEARML_TASK
        tags = Envs.CLEARML_TAGS

        if not is_env_set("CLEARML_TAGS") and (user := Envs.USER) and (region := Envs.REGION):
            tags = f"userid={user},region={region}"

        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",") if tag.strip()]

        return project_name, experiment_name, tags

    def _get_logger(self):
        return self._task.get_logger()

    def log(self, data, step):
        import numpy as np
        import pandas as pd

        _logger = self._get_logger()
        for k, v in data.items():
            title, series = k.split("/", 1)

            if isinstance(v, int | float | np.floating | np.integer):
                if title == "train" and series.startswith("group/"):
                    parts = series.split("/")
                    if len(parts) == 4 and parts[-1] in {"loss", "tokens", "samples"}:
                        if parts[-1] == "samples":
                            continue
                        series = f"{parts[-1]}/{parts[1]}/{parts[2]}"
                if title == "train" and series.startswith("dataset/"):
                    source, separator, metric = series[len("dataset/") :].rpartition("/")
                    if (
                        separator
                        and source
                        and "/" not in source
                        and metric in {"loss", "tokens", "samples", "token_fraction", "sample_fraction"}
                    ):
                        if metric in {"loss", "tokens"}:
                            series = f"{metric}/{source}"
                        else:
                            continue
                _logger.report_scalar(
                    title=title,
                    series=series,
                    value=v,
                    iteration=step,
                )
            elif isinstance(v, pd.DataFrame):
                _logger.report_table(
                    title=title,
                    series=series,
                    table_plot=v,
                    iteration=step,
                )
            else:
                logger.warning(
                    f'Trainer is attempting to log a value of "{v}" of type {type(v)} for key "{k}". This '
                    f"invocation of ClearML logger's function is incorrect so this attribute was dropped. "
                )

    def finish(self):
        self._task.close()
