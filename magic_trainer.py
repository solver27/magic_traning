

import sys
import os
import json
import yaml
import argparse
import tempfile
import threading
import subprocess
import queue
import multiprocessing
import shutil
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, cast, Union, List, Tuple
import os
import sys
import json
import yaml
import time
import uuid
import shutil
import shlex
import tempfile
import threading
import subprocess
import joblib
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# sklearn used in your original
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
# GUI: PyQt6
try:
    from PyQt6.QtWidgets import (
        QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
        QFileDialog, QSpinBox, QCheckBox, QComboBox, QTextEdit, QMessageBox, QGroupBox
    )
    from PyQt6.QtCore import QProcess, Qt, pyqtSignal, QObject, QProcessEnvironment, QTimer, QThread
    from PyQt6.QtGui import QTextCursor
except Exception as e:
    raise RuntimeError("PyQt6 is required for the GUI. Install with `pip install PyQt6`.") from e

# ML deps used by runner mode
# Note: GUI does not need these at import time; runner mode will import them.
# But to help user, list here for instructions.
RUNNER_DEPS = ["torch", "numpy", "pandas", "scikit-learn", "pyyaml"]
OPTIONAL_DEPS = ["datasets", "transformers", "imblearn", "xgboost", "optuna"]

@dataclass
class MagicConfig:
    black_box: bool = False
    model: Dict[str, Any] = field(default_factory=lambda: {"name": "magic_difformer", "d_model": 512, "num_layers": 8})
    max_total_params: Optional[int] = None
    inference_param_budget: Optional[int] = None
    per_weight_max_params: Dict[str, int] = field(default_factory=dict)
    enforce_prune: bool = False
    prune_method: str = "l1"
    inference: Dict[str, Any] = field(default_factory=lambda: {"device": "cpu", "batch_size": 1, "max_sequence_length": 256})
    logging: Dict[str, Any] = field(default_factory=lambda: {"level": "INFO", "log_dir": "./logs"})
    meta: Dict[str, Any] = field(default_factory=dict)

def magicconfig_to_dict(cfg: MagicConfig) -> dict:
    return {
        "black_box": bool(cfg.black_box),
        "model": dict(cfg.model or {}),
        "max_total_params": cfg.max_total_params,
        "inference_param_budget": cfg.inference_param_budget,
        "per_weight_max_params": dict(cfg.per_weight_max_params or {}),
        "enforce_prune": bool(cfg.enforce_prune),
        "prune_method": cfg.prune_method,
        "inference": dict(cfg.inference or {}),
        "logging": dict(cfg.logging or {}),
        "meta": dict(cfg.meta or {}),
    }

def dict_to_magicconfig(d: dict) -> MagicConfig:
    # safe conversions & defaults
    mc = MagicConfig(
        black_box = bool(d.get("black_box", False)),
        model = d.get("model", {"name":"magic_difformer","d_model":512,"num_layers":8}),
        max_total_params = d.get("max_total_params"),
        inference_param_budget = d.get("inference_param_budget"),
        per_weight_max_params = d.get("per_weight_max_params", {}) or {},
        enforce_prune = bool(d.get("enforce_prune", False)),
        prune_method = d.get("prune_method", "l1"),
        inference = d.get("inference", {"device":"cpu","batch_size":1,"max_sequence_length":256}),
        logging = d.get("logging", {"level":"INFO","log_dir":"./logs"}),
        meta = d.get("meta", {}),
    )
    return mc

import os
import pandas as pd

def _is_hf_identifier_or_url(s: str) -> bool:
    """Return True if string looks like a HuggingFace dataset id or URL."""
    if not isinstance(s, str):
        return False
    s = s.strip()
    if s.startswith("http://") or s.startswith("https://"):
        # rough check for huggingface datasets url
        if "huggingface.co" in s or "/datasets/" in s:
            return True
        return False
    # common HF id format: owner/repo or repo/subset
    if "/" in s and not os.path.exists(s):
        # heuristically treat as HF id
        return True
    return False

def load_any_dataset_as_tabular(ds_info: dict):
    """
    Returns (X, y, is_tabular, err_msg)
    X: np.ndarray or None
    y: np.ndarray or None
    is_tabular: bool
    err_msg: None or str on error
    ds_info is expected to include keys:
      - type: "local"|"hf"|"none"
      - path (for local) or id (for hf)
    """
    try:
        typ = ds_info.get("type", "none")
        if typ == "none" or typ is None:
            return None, None, False, None

        # ---- Hugging Face flow ----
        if typ == "hf":
            # accept URLs or HF ids
            dsid = ds_info.get("id")
            if dsid is None:
                return None, None, False, "HF dataset id not provided."
            try:
                # lazy import to avoid top-level dependency require
                from datasets import load_dataset as hf_load_dataset
            except Exception as e:
                return None, None, False, "datasets library not available. Install `pip install datasets`."

            # If the user accidentally passed an https url, coerce to id:
            dsid_to_use = dsid
            if isinstance(dsid, str) and (dsid.startswith("http://") or dsid.startswith("https://")):
                # attempt to extract owner/repo from url
                # e.g. https://huggingface.co/datasets/owner/repo -> owner/repo
                if "/datasets/" in dsid:
                    try:
                        dsid_to_use = dsid.split("/datasets/")[-1].strip("/")
                    except Exception:
                        dsid_to_use = dsid
            try:
                ds = hf_load_dataset(dsid_to_use)
            except Exception as e:
                # try load with original dsid as fallback
                try:
                    ds = hf_load_dataset(dsid)
                except Exception as e2:
                    return None, None, False, f"Failed to load HF dataset '{dsid}': {e2}"
            # prefer train split
            if "train" in ds:
                train = ds["train"]
                # handle typical supervised text datasets
                if "label" in train.column_names:
                    y = np.array(train["label"])
                    # prefer numeric columns for X; if 'text' exists, use length as simple feature
                    if "text" in train.column_names:
                        X = np.array([[len(str(t))] for t in train["text"]])
                        return X, y, True, None
                    else:
                        cols = [c for c in train.column_names if c != "label"]
                        arrs = []
                        for c in cols:
                            try:
                                col = np.array(train[c])
                                if np.asarray(col).ndim == 1:
                                    arrs.append(col.reshape(-1, 1))
                            except Exception:
                                continue
                        if arrs:
                            X = np.hstack(arrs)
                            return X, y, True, None
                        else:
                            return None, None, False, "HF dataset has labels but no usable numeric/text columns for features."
                else:
                    # No label column -> skip supervised
                    return None, None, False, None
            else:
                return None, None, False, "HF dataset has no 'train' split; skipping supervised training."

        # ---- Local flow ----
        if typ == "local":
            path = ds_info.get("path")
            if path is None:
                return None, None, False, "Local dataset path missing."
            if not os.path.exists(path):
                return None, None, False, f"Local dataset path not found: {path}"

            # If it's a directory that looks like an HF dataset, try to load with datasets
            if os.path.isdir(path):
                # detect dataset_dict.json or dataset_info.json
                if any(os.path.exists(os.path.join(path, fn)) for fn in ("dataset_dict.json", "dataset_info.json", "dataset_infos.json")):
                    try:
                        from datasets import load_dataset as hf_load_dataset
                        ds = hf_load_dataset(path)
                        if "train" in ds:
                            train = ds["train"]
                            if "label" in train.column_names:
                                y = np.array(train["label"])
                                if "text" in train.column_names:
                                    X = np.array([[len(str(t))] for t in train["text"]])
                                    return X, y, True, None
                                else:
                                    cols = [c for c in train.column_names if c != "label"]
                                    arrs = []
                                    for c in cols:
                                        try:
                                            col = np.array(train[c])
                                            if np.asarray(col).ndim == 1:
                                                arrs.append(col.reshape(-1, 1))
                                        except Exception:
                                            continue
                                    if arrs:
                                        X = np.hstack(arrs)
                                        return X, y, True, None
                                    else:
                                        return None, None, False, "Local HF-format dataset has labels but no usable numeric/text columns."
                        return None, None, False, "Local HF-format dataset has no 'train' split."
                    except Exception as e:
                        return None, None, False, f"Failed to load local HF dataset folder: {e}"

            # If file: choose loader by extension
            _, ext = os.path.splitext(path)
            ext = ext.lower()
            try:
                if ext == ".csv":
                    df = pd.read_csv(path)
                elif ext == ".json":
                    # could be record-oriented or array-of-objects
                    try:
                        df = pd.read_json(path)
                    except ValueError:
                        df = pd.read_json(path, lines=True)
                elif ext in (".jsonl", ".ndjson", ".ldjson"):
                    df = pd.read_json(path, lines=True)
                elif ext == ".txt":
                    df = pd.read_csv(path, header=None, names=["text"], sep="\n")
                elif ext == ".parquet":
                    df = pd.read_parquet(path)
                else:
                    return None, None, False, f"Unsupported local dataset format: {ext}"
            except Exception as e:
                return None, None, False, f"Error loading local dataset '{path}': {e}"

            # now try to extract X, y
            if "label" in df.columns:
                y = df["label"].values
                if "text" in df.columns:
                    X = np.array([[len(str(t))] for t in df["text"]])
                else:
                    # use all columns except label
                    X = df.drop(columns=["label"]).values
                return X, y, True, None
            elif "target" in df.columns:
                y = df["target"].values
                X = df.drop(columns=["target"]).values
                return X, y, True, None
            else:
                # fallback: treat last column as label
                if df.shape[1] >= 2:
                    y = df.iloc[:, -1].values
                    X = df.iloc[:, :-1].values
                    return X, y, True, None
                else:
                    return None, None, False, "Local dataset does not contain at least 2 columns (features + label)."
        return None, None, False, "Unknown dataset type."
    except Exception as ex:
        return None, None, False, f"Unexpected dataset loader error: {ex}"


class MagicTrainerGUI(QWidget):
    # signal to safely append text to GUI from background thread
    _append_output_signal = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Magic Trainer — GUI")
        self.resize(980, 720)

        self._init_state()
        self._build_ui()
        self._connect_signals()

        # process state (now uses QProcess)
        self._qproc: Optional[QProcess] = None

        # connect signal to GUI slot
        self._append_output_signal.connect(self._append_to_log_text)
        print("1")

    def _init_state(self):
        # runtime state
        self.last_magiccfg_path = None
        self.temp_dir = Path(tempfile.mkdtemp(prefix="magic_trainer_gui_"))
        self.run_cfg_path = None

    def _build_ui(self):
        layout = QVBoxLayout()

        # Dataset group
        dataset_group = QGroupBox("Dataset")
        dlay = QHBoxLayout()
        self.radio_local = QPushButton("Local Data")
        self.radio_hf = QPushButton("HuggingFace")
        self.local_path_edit = QLineEdit()
        self.browse_btn = QPushButton("Browse Data")
        self.hf_id_edit = QLineEdit()
        self.hf_id_edit.setPlaceholderText("e.g. glue/sst2 or json-owner/dataset_name or namespace/dataset")
        dlay.addWidget(QLabel("Local file:"))
        dlay.addWidget(self.local_path_edit)
        dlay.addWidget(self.browse_btn)
        dlay.addSpacing(10)
        dlay.addWidget(QLabel("HF dataset id:"))
        dlay.addWidget(self.hf_id_edit)
        dataset_group.setLayout(dlay)
        layout.addWidget(dataset_group)

        train_group = QGroupBox("Training Settings")
        tlay = QHBoxLayout()
        left_col = QVBoxLayout()
        right_col = QVBoxLayout()

        self.epochs_spin = QSpinBox(); self.epochs_spin.setRange(1, 100000); self.epochs_spin.setValue(10)
        self.batch_spin = QSpinBox(); self.batch_spin.setRange(1, 65536); self.batch_spin.setValue(64)
        self.save_freq_spin = QSpinBox(); self.save_freq_spin.setRange(1, 100000); self.save_freq_spin.setValue(1)
        left_col.addWidget(QLabel("Epochs:")); left_col.addWidget(self.epochs_spin)
        left_col.addWidget(QLabel("Batch size:")); left_col.addWidget(self.batch_spin)
        left_col.addWidget(QLabel("Save checkpoint every N epochs:")); left_col.addWidget(self.save_freq_spin)

        self.device_combo = QComboBox(); self.device_combo.addItems(["cpu", "cuda"])
        self.dryrun_chk = QCheckBox("Dry run (quick demo)")
        right_col.addWidget(QLabel("Device:")); right_col.addWidget(self.device_combo)
        right_col.addWidget(self.dryrun_chk)
        right_col.addStretch()

        tlay.addLayout(left_col); tlay.addLayout(right_col)
        train_group.setLayout(tlay)
        layout.addWidget(train_group)

        cfg_group = QGroupBox("MagicConfig (model & budgets)")
        clay = QHBoxLayout()
        col1 = QVBoxLayout()
        col2 = QVBoxLayout()

        self.model_name_edit = QLineEdit("magic_difformer")
        self.d_model_spin = QSpinBox(); self.d_model_spin.setRange(1, 65536); self.d_model_spin.setValue(512)
        self.num_layers_spin = QSpinBox(); self.num_layers_spin.setRange(1, 1024); self.num_layers_spin.setValue(8)
        col1.addWidget(QLabel("Model name:")); col1.addWidget(self.model_name_edit)
        col1.addWidget(QLabel("d_model (hidden size):")); col1.addWidget(self.d_model_spin)
        col1.addWidget(QLabel("num_layers:")); col1.addWidget(self.num_layers_spin)

        self.max_params_edit = QLineEdit()
        self.enforce_prune_chk = QCheckBox("Enforce prune to inference budget")
        self.prune_method_combo = QComboBox(); self.prune_method_combo.addItems(["l1", "random"])
        self.inference_batch_spin = QSpinBox(); self.inference_batch_spin.setRange(1, 1024); self.inference_batch_spin.setValue(1)
        self.max_seqlen_spin = QSpinBox(); self.max_seqlen_spin.setRange(1, 8192); self.max_seqlen_spin.setValue(256)
        col2.addWidget(QLabel("max_total_params (optional):")); col2.addWidget(self.max_params_edit)
        col2.addWidget(self.enforce_prune_chk)
        col2.addWidget(QLabel("prune_method:")); col2.addWidget(self.prune_method_combo)
        col2.addWidget(QLabel("inference.batch_size:")); col2.addWidget(self.inference_batch_spin)
        col2.addWidget(QLabel("inference.max_sequence_length:")); col2.addWidget(self.max_seqlen_spin)

        clay.addLayout(col1); clay.addLayout(col2)
        cfg_group.setLayout(clay)
        layout.addWidget(cfg_group)

        logging_group = QGroupBox("Logging & Output")
        llay = QHBoxLayout()
        self.logdir_edit = QLineEdit("./logs")
        self.log_browse_btn = QPushButton("Browse")
        self.log_level_combo = QComboBox(); self.log_level_combo.addItems(["DEBUG","INFO","WARNING","ERROR","CRITICAL"])
        llay.addWidget(QLabel("Log dir:")); llay.addWidget(self.logdir_edit); llay.addWidget(self.log_browse_btn)
        llay.addSpacing(10); llay.addWidget(QLabel("Log level:")); llay.addWidget(self.log_level_combo)
        logging_group.setLayout(llay)
        layout.addWidget(logging_group)

        btn_layout = QHBoxLayout()
        self.save_cfg_btn = QPushButton("Save MagicConfig YAML")
        self.load_cfg_btn = QPushButton("Load MagicConfig YAML")
        self.start_btn = QPushButton("Start Training")
        self.stop_btn = QPushButton("Stop Training")
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.save_cfg_btn); btn_layout.addWidget(self.load_cfg_btn)
        btn_layout.addStretch(); btn_layout.addWidget(self.start_btn); btn_layout.addWidget(self.stop_btn)
        layout.addLayout(btn_layout)

        layout.addWidget(QLabel("Training Log:"))
        self.log_text = QTextEdit(); self.log_text.setReadOnly(True)
        layout.addWidget(self.log_text, stretch=1)

        self.setLayout(layout)

    def _connect_signals(self):
        self.browse_btn.clicked.connect(self._on_browse_local)
        self.log_browse_btn.clicked.connect(self._on_browse_logdir)
        self.save_cfg_btn.clicked.connect(self._on_save_magiccfg)
        self.load_cfg_btn.clicked.connect(self._on_load_magiccfg)
        self.start_btn.clicked.connect(self._on_start_training)
        self.stop_btn.clicked.connect(self._on_stop_training)

    def _on_browse_local(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select local dataset", ".", "All Files (*)")
        if p:
            self.local_path_edit.setText(p)

    def _on_browse_logdir(self):
        p = QFileDialog.getExistingDirectory(self, "Select log directory", ".")
        if p:
            self.logdir_edit.setText(p)

    def _gather_magicconfig(self) -> MagicConfig:
        mc = MagicConfig()
        mc.black_box = False
        mc.model = {
            "name": str(self.model_name_edit.text()).strip(),
            "d_model": int(self.d_model_spin.value()),
            "num_layers": int(self.num_layers_spin.value())
        }
        # optional fields
        mp = self.max_params_edit.text().strip()
        mc.max_total_params = int(mp) if mp else None
        mc.enforce_prune = bool(self.enforce_prune_chk.isChecked())
        mc.prune_method = str(self.prune_method_combo.currentText())
        mc.inference = {
            "device": str(self.device_combo.currentText()),
            "batch_size": int(self.inference_batch_spin.value()),
            "max_sequence_length": int(self.max_seqlen_spin.value()),
        }
        mc.logging = {
            "level": str(self.log_level_combo.currentText()),
            "log_dir": str(self.logdir_edit.text()).strip() or "./logs"
        }
        return mc

    def _on_save_magiccfg(self):
        mc = self._gather_magicconfig()
        p, _ = QFileDialog.getSaveFileName(self, "Save MagicConfig YAML", "magic_config.yaml", "YAML files (*.yaml *.yml)")
        if not p:
            return
        try:
            with open(p, "wt", encoding="utf-8") as f:
                yaml.safe_dump(magicconfig_to_dict(mc), f)
            self.last_magiccfg_path = p
            QMessageBox.information(self, "Saved", f"MagicConfig saved to:\n{p}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save MagicConfig:\n{e}")

    def _on_load_magiccfg(self):
        p, _ = QFileDialog.getOpenFileName(self, "Open MagicConfig YAML", ".", "YAML files (*.yaml *.yml);;All Files (*)")
        if not p:
            return
        try:
            with open(p, "rt", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            mc = dict_to_magicconfig(data)
            # populate fields
            self.model_name_edit.setText(mc.model.get("name", "magic_difformer"))
            self.d_model_spin.setValue(int(mc.model.get("d_model", 512)))
            self.num_layers_spin.setValue(int(mc.model.get("num_layers", 8)))
            self.max_params_edit.setText(str(mc.max_total_params) if mc.max_total_params is not None else "")
            self.enforce_prune_chk.setChecked(bool(mc.enforce_prune))
            if mc.prune_method:
                idx = self.prune_method_combo.findText(mc.prune_method)
                if idx >= 0:
                    self.prune_method_combo.setCurrentIndex(idx)
            inf = mc.inference or {}
            self.inference_batch_spin.setValue(int(inf.get("batch_size", 1)))
            self.max_seqlen_spin.setValue(int(inf.get("max_sequence_length", 256)))
            logg = mc.logging or {}
            self.logdir_edit.setText(str(logg.get("log_dir", "./logs")))
            level = logg.get("level", "INFO")
            li = self.log_level_combo.findText(str(level))
            if li >= 0:
                self.log_level_combo.setCurrentIndex(li)
            self.last_magiccfg_path = p
            QMessageBox.information(self, "Loaded", f"MagicConfig loaded from:\n{p}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to load MagicConfig:\n{e}")

    def _collect_run_config(self) -> dict:
        # dataset_source
        local = self.local_path_edit.text().strip()
        hf_id = self.hf_id_edit.text().strip()
        if local and hf_id:
            # prefer local if both set
            ds = {"type": "local", "path": local}
        elif local:
            ds = {"type": "local", "path": local}
        elif hf_id:
            ds = {"type": "hf", "id": hf_id}
        else:
            ds = {"type": "none"}

        run_cfg = {
            "dataset": ds,
            "training": {
                "epochs": int(self.epochs_spin.value()),
                "batch_size": int(self.batch_spin.value()),
                "save_freq": int(self.save_freq_spin.value()),
                "device": str(self.device_combo.currentText()),
                "dry_run": bool(self.dryrun_chk.isChecked())
            },
            "magiccfg_path": self.last_magiccfg_path  # may be None
        }
        return run_cfg

    def _on_start_training(self):
        # gather magicconfig: either use last saved file or write a temp one
        mc = self._gather_magicconfig()
        if self.last_magiccfg_path is None:
            p = os.path.join(str(self.temp_dir), "magic_config_auto.yaml")
            with open(p, "wt", encoding="utf-8") as f:
                yaml.safe_dump(magicconfig_to_dict(mc), f)
            self.last_magiccfg_path = p

        # create run cfg json
        run_cfg = self._collect_run_config()
        run_cfg_path = os.path.join(str(self.temp_dir), "run_cfg.json")
        with open(run_cfg_path, "wt", encoding="utf-8") as f:
            json.dump(run_cfg, f, indent=2)
        self.run_cfg_path = run_cfg_path

        python = sys.executable or "python"
        script = os.path.abspath(__file__)
        args = ["-u", "-X", "faulthandler", script, "--run-training",
                "--magic_cfg", str(self.last_magiccfg_path), "--run_cfg", run_cfg_path]

        qenv = QProcessEnvironment.systemEnvironment()
        qenv.insert("MPLBACKEND", qenv.value("MPLBACKEND", "Agg"))
        qenv.insert("CUDA_VISIBLE_DEVICES", "")  # force CPU to avoid CUDA driver native crashes while diagnosing
        qenv.insert("OMP_NUM_THREADS", "1")
        qenv.insert("MKL_NUM_THREADS", "1")
        qenv.insert("NUMEXPR_NUM_THREADS", "1")
        qenv.insert("PYTHONUNBUFFERED", "1")
        qenv.insert("PYTHONFAULTHANDLER", "1")

        if self._qproc is not None and self._qproc.state() != QProcess.ProcessState.NotRunning:
            self._safe_emit("[GUI] A training process is already running.\n")
            return

        self._qproc = QProcess(self)
        self._qproc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._qproc.setProcessEnvironment(qenv)
        self._qproc.readyReadStandardOutput.connect(self._on_qproc_stdout)
        self._qproc.finished.connect(self._on_qproc_finished)
        try:
            self._qproc.errorOccurred.connect(self._on_qproc_error)
        except Exception:
            pass
        print("2")
        self._safe_emit(f"[QProcess] starting: {python} {' '.join(args)}\n")
        print("3")
        self._qproc.start(python, args)
        print("Process started")
        self.log_text.append(f"Starting training subprocess (QProcess):\n{python} {' '.join(args)}\n")
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def _on_qproc_stdout(self):
        if self._qproc is None:
            return
        try:
            data = self._qproc.readAllStandardOutput()
            text = bytes(data).decode("utf-8", errors="replace")
        except Exception as e:
            text = f"[QProcess][read error] {e}\n"
        if text:
            self._safe_emit(text)

    def _on_qproc_finished(self, exitCode: int, exitStatus):
        self._safe_emit(f"\n[QProcess] finished exitCode={exitCode} exitStatus={exitStatus}\n")
        print("QProcess finished:", exitCode, exitStatus)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        try:
            if self._qproc is not None:
                self._qproc.deleteLater()
        except Exception:
            pass
        self._qproc = None

    def _on_qproc_error(self, err):
        try:
            self._safe_emit(f"[QProcess] errorOccurred: {err}\n")
        except Exception:
            pass

    def _on_stop_training(self):
        if self._qproc is None:
            self._safe_emit("[GUI] No training process is running.\n")
            self.stop_btn.setEnabled(False)
            self.start_btn.setEnabled(True)
            return

        try:
            self._safe_emit("[GUI] Sending terminate to training process (QProcess)...\n")
            self._qproc.terminate()
            if not self._qproc.waitForFinished(3000):
                self._safe_emit("[GUI] QProcess did not exit - killing...\n")
                self._qproc.kill()
        except Exception as e:
            self._safe_emit(f"[GUI][WARN] Failed to terminate process: {e}\n")
        finally:
            self._qproc = None
            self.stop_btn.setEnabled(False)
            self.start_btn.setEnabled(True)

    def _append_to_log_text(self, text):
        try:
            s = text if isinstance(text, str) else str(text)
            if s == "[__GUI__ENABLE_BUTTONS__]\n":
                self.start_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                return

            try:
                end_op = QTextCursor.MoveOperation.End
            except AttributeError:
                end_op = getattr(QTextCursor, "End", 0)

            self.log_text.moveCursor(end_op)
            self.log_text.insertPlainText(s)
            self.log_text.moveCursor(end_op)

        except Exception as e:
            try:
                print("[_append_to_log_text] failed:", e)
            except Exception:
                pass
    def _append_to_log(self, text: str):
        """helper that emits the signal from GUI thread"""
        if text:
            self._safe_emit(text)

    def _safe_emit(self, payload):
        """Emit payload to GUI safely.

        - Prefer .emit(payload) (fast).
        - If that raises for any reason, queue the slot via QTimer.singleShot(0, ...),
          which posts the callback to the GUI event loop and avoids immediate native conversions.
        - Always convert to str when calling the slot directly.
        """
        try:
            self._append_output_signal.emit(payload)
            return
        except Exception as e:
            try:
                print("[_safe_emit] emit() raised:", e)
            except Exception:
                pass

        try:
            text = payload if isinstance(payload, str) else str(payload)
            QTimer.singleShot(0, lambda t=text: self._append_to_log_text(t))
        except Exception as e:
            try:
                print("[_safe_emit] queued fallback failed, direct call:", e)
                self._append_to_log_text(str(payload))
            except Exception:
                try:
                    import traceback
                    traceback.print_exc()
                except Exception:
                    pass

    def closeEvent(self, event):
        if self._qproc is not None and self._qproc.state() != QProcess.ProcessState.NotRunning:
            r = QMessageBox.question(self, "Exit", "Training is running — kill process and exit?")
            if r == QMessageBox.StandardButton.Yes:
                try:
                    self._qproc.terminate()
                except Exception:
                    pass
                event.accept()
            else:
                event.ignore()
        else:
            event.accept()

def load_configs(magic_cfg_path: str, run_cfg_path: str):
    with open(magic_cfg_path, "rt", encoding="utf-8") as f:
        mc_dict = yaml.safe_load(f) or {}
    with open(run_cfg_path, "rt", encoding="utf-8") as f:
        run_cfg = json.load(f)
    return mc_dict, run_cfg
def magicconfig_to_dict_safe(mc):
    try:
        return magicconfig_to_dict(mc)
    except Exception:
        try:
            return dict(mc.__dict__)
        except Exception:
            return {}

def force_black_box(mc: object) -> bool:
    """Force mc.black_box = False for the run, returning original value."""
    original = bool(getattr(mc, "black_box", False))
    if original:
        print("[Runner] Forcing mc.black_box=False during training (will restore YAML afterwards).")
    try:
        setattr(mc, "black_box", False)
    except Exception:
        try:
            mc.black_box = False
        except Exception:
            pass
    return original

def restore_black_box_yaml(magic_cfg_path: str, original_black_box: bool, mc_obj: object):
    """Try to restore black_box in the YAML on disk (best-effort)."""
    try:
        if os.path.exists(magic_cfg_path):
            try:
                with open(magic_cfg_path, "rt", encoding="utf-8") as f:
                    file_data = yaml.safe_load(f) or {}
            except Exception:
                file_data = None
            if isinstance(file_data, dict):
                file_data["black_box"] = bool(original_black_box)
                with open(magic_cfg_path, "wt", encoding="utf-8") as f_out:
                    yaml.safe_dump(file_data, f_out)
                print(f"[Runner] Restored original black_box={original_black_box} to {magic_cfg_path}.")
                return
        mc_rest: Dict[str, Any] = magicconfig_to_dict_safe(mc_obj)
        mc_rest["black_box"] = bool(original_black_box)
        with open(magic_cfg_path, "wt", encoding="utf-8") as f_out:
            yaml.safe_dump(mc_rest, f_out)
        print(f"[Runner] Wrote MagicConfig YAML at {magic_cfg_path} with black_box={original_black_box}.")
    except Exception as e:
        print("[Runner][WARN] Failed to restore/write MagicConfig YAML:", e)

def write_viz_script(target_path: str):
    """Write the visualizer script to disk. Returns path (target_path)."""
    viz_script = r'''
import argparse, sys, os
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--log", type=str, default=None)
parser.add_argument("--out", type=str, default=None)
parser.add_argument("--frames", type=int, default=None)
parser.add_argument("--fps", type=int, default=None)
_known, _rest = parser.parse_known_args()
LOG_ARG = _known.log
OUT_ARG = _known.out
FRAMES_ARG = _known.frames
FPS_ARG = _known.fps

import json
import math
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Patch
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

LOG_FILE = "arch_log.jsonl"
OUT_VIDEO = "model_brain_glow.mp4"
OUT_SNAPSHOT = "model_brain_glow.png"
FRAMES = 360
FPS = 20

SPRING_K = 8.0
SPRING_ITERS = 200
FINAL_SCALE = 4.0

BASE_SIZE = 700
GLOBAL_PULSE_AMPL = 160
ACTIVE_PULSE_AMPL = 420

HALO_LAYERS = 3
HALO_SCALES = [2.6, 4.6, 8.0]
HALO_BASE_ALPHAS = [0.10, 0.06, 0.03]

# Activation sizing for event-driven visualization
NODE_ENLARGE_AMPL = 750     
NODE_ENLARGE_DURATION = 10     

METAL_COLORS = {
    "gold": "#D4AF37",
    "silver": "#C0C0C0",
    "bronze": "#B9F2FF",
    "copper": "#B87333"
}

# Sparkle params
SPARKLES_PER_NODE = 12
SPARKLE_DURATION = 10
SPARKLE_MAX_RADIUS = 1.2
SPARKLE_BASE_SIZE = 18
SPARKLE_PEAK_ALPHA = 1.0

if LOG_ARG:
    LOG_FILE = LOG_ARG
if OUT_ARG:
    OUT_VIDEO = OUT_ARG
    OUT_SNAPSHOT = os.path.splitext(OUT_VIDEO)[0] + ".png"
if FRAMES_ARG:
    FRAMES = FRAMES_ARG
if FPS_ARG:
    FPS = FPS_ARG

events = []
try:
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
except FileNotFoundError:
    raise SystemExit(f"Log file not found: {LOG_FILE}")

if not events:
    raise SystemExit(f"No valid events in {LOG_FILE} to drive visualization")

nodes = set()
edges = []

for e in events:
    func = e.get("function", "")
    output = e.get("output", {})
    if func:
        nodes.add(func)
    if output and isinstance(output, dict):
        for k, v in output.items():
            if isinstance(v, str):
                if v in nodes:
                    edges.append((func, v))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item in nodes:
                        edges.append((func, item))

if not nodes:
    raise SystemExit("No nodes found in log — nothing to visualize")

nodes_sorted = sorted(nodes)

G = nx.DiGraph()
for n in nodes_sorted:
    G.add_node(n)
for src, dst in edges:
    if src in nodes_sorted and dst in nodes_sorted:
        G.add_edge(src, dst)

node_types = {}
for n in nodes_sorted:
    nl = n.lower()
    if "encoder" in nl:
        node_types[n] = "encoder"
    elif "decoder" in nl:
        node_types[n] = "decoder"
    elif "difformer" in nl or "dif" in nl:
        node_types[n] = "difformer"
    else:
        node_types[n] = "misc"

type_to_metal = {
    "encoder": METAL_COLORS["gold"],
    "decoder": METAL_COLORS["silver"],
    "difformer": METAL_COLORS["bronze"],
    "misc": METAL_COLORS["copper"],
}
node_color_hex = [type_to_metal[node_types[n]] for n in nodes_sorted]
node_color_rgba = [to_rgba(c) for c in node_color_hex]

init_pos = {n: np.random.RandomState(hash(n) & 0xFFFFFFFF).rand(3) - 0.5 for n in nodes_sorted}
pos_3d = nx.spring_layout(G, dim=3, pos=init_pos, k=SPRING_K, iterations=SPRING_ITERS, seed=42)
for k in pos_3d:
    pos_3d[k] = np.array(pos_3d[k], dtype=float) * FINAL_SCALE

xs = np.array([pos_3d[n][0] for n in nodes_sorted], dtype=float)
ys = np.array([pos_3d[n][1] for n in nodes_sorted], dtype=float)
zs = np.array([pos_3d[n][2] for n in nodes_sorted], dtype=float)

fig = plt.figure(figsize=(14, 11))
fig.patch.set_facecolor("black")     
ax = fig.add_subplot(111, projection="3d")
ax.set_facecolor("black")
try:
    ax.xaxis.pane.set_facecolor('black')
    ax.yaxis.pane.set_facecolor('black')
    ax.zaxis.pane.set_facecolor('black')
    ax.xaxis.pane.set_edgecolor('black')
    ax.yaxis.pane.set_edgecolor('black')
    ax.zaxis.pane.set_edgecolor('black')
except Exception:
    try:
        ax.w_xaxis.set_pane_color((0, 0, 0, 1))
        ax.w_yaxis.set_pane_color((0, 0, 0, 1))
        ax.w_zaxis.set_pane_color((0, 0, 0, 1))
    except Exception:
        pass

ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
ax.grid(False)
ax._axis3don = False
halo_scatters = []
halo_facecolors = []
halo_sizes = []
for li in range(HALO_LAYERS):
    base_layer_size = BASE_SIZE * HALO_SCALES[li]
    halo_sizes.append(np.full(len(nodes_sorted), base_layer_size, dtype=float))
    layer_rgba = []
    for rgba in node_color_rgba:
        r, g, b, _ = rgba
        layer_alpha = HALO_BASE_ALPHAS[li]
        layer_rgba.append((r, g, b, layer_alpha))
    halo_facecolors.append(np.array(layer_rgba))
    sc = ax.scatter(xs, ys, zs, s=halo_sizes[li], c=halo_facecolors[li], depthshade=False, linewidths=0, zorder=1+li)
    halo_scatters.append(sc)
node_sizes = np.full(len(nodes_sorted), BASE_SIZE, dtype=float)
sc_nodes = ax.scatter(xs, ys, zs, s=node_sizes, c=node_color_hex, edgecolors="white", linewidths=0.8, depthshade=True, zorder=100)
edge_lines = []
edge_arrows = []
for src, dst in G.edges():
    p0 = pos_3d[src]
    p2 = pos_3d[dst]
    mid = (p0 + p2) / 2.0 + np.array([0.0, np.linalg.norm(p2 - p0) * 0.12, 0.0])
    t_vals = np.linspace(0.0, 1.0, 28)
    bezier = np.outer((1 - t_vals) ** 2, p0) + np.outer(2 * (1 - t_vals) * t_vals, mid) + np.outer(t_vals ** 2, p2)
    line, = ax.plot(bezier[:, 0], bezier[:, 1], bezier[:, 2], color="#FFA500", alpha=0.35, linewidth=1.5, zorder=10)
    edge_lines.append(line)
    arrow_pt = bezier[int(len(bezier) * 0.88)]
    arrow_dot = ax.scatter([arrow_pt[0]], [arrow_pt[1]], [arrow_pt[2]], s=40, c="#FFDD88", marker="o", depthshade=True, zorder=200)
    edge_arrows.append(arrow_dot)
for i, n in enumerate(nodes_sorted):
    x, y, z = xs[i], ys[i], zs[i]
    vec = np.array([x, y, z])
    norm = np.linalg.norm(vec) + 1e-6
    offset = (vec / norm) * 0.25
    ax.text(x + offset[0], y + offset[1], z + offset[2], n, color="white", fontsize=7, zorder=300)

legend_handles = [
    Patch(facecolor=METAL_COLORS["gold"], edgecolor="white", label="encoder"),
    Patch(facecolor=METAL_COLORS["silver"], edgecolor="white", label="decoder"),
    Patch(facecolor=METAL_COLORS["bronze"], edgecolor="white", label="difformer"),
    Patch(facecolor=METAL_COLORS["copper"], edgecolor="white", label="misc"),
]
leg = ax.legend(handles=legend_handles, loc="upper left", facecolor="dimgray", framealpha=0.8, labelcolor="white")
for text in leg.get_texts():
    text.set_color("white")

data_bubble_pos = np.array([np.mean(xs), np.max(ys) + 6.0, np.mean(zs)])
data_text = ax.text(*data_bubble_pos, "DATA\nStep 0", color=METAL_COLORS["gold"], fontsize=12, fontweight="bold", ha="center", zorder=500)

def get_active_indices_from_event(frame: int):
    ev = events[frame % len(events)]
    idxs = []
    func = ev.get("function")
    if func and func in nodes_sorted:
        idxs.append(nodes_sorted.index(func))
    out = ev.get("output", {})
    if isinstance(out, dict):
        for k, v in out.items():
            if isinstance(v, str) and v in nodes_sorted:
                dst_idx = nodes_sorted.index(v)
                if dst_idx not in idxs:
                    idxs.append(dst_idx)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item in nodes_sorted:
                        ii = nodes_sorted.index(item)
                        if ii not in idxs:
                            idxs.append(ii)
    return idxs

N = len(nodes_sorted)
TOTAL_SPARKLES = N * SPARKLES_PER_NODE
particle_node_idx = np.repeat(np.arange(N, dtype=int), SPARKLES_PER_NODE)

rng = np.random.RandomState(12345)
particle_dirs = rng.normal(size=(TOTAL_SPARKLES, 3))
norms = np.linalg.norm(particle_dirs, axis=1) + 1e-12
particle_dirs /= norms[:, None]
particle_scale = rng.rand(TOTAL_SPARKLES) * 0.9 + 0.1

spark_x = np.repeat(xs, SPARKLES_PER_NODE).astype(float)
spark_y = np.repeat(ys, SPARKLES_PER_NODE).astype(float)
spark_z = np.repeat(zs, SPARKLES_PER_NODE).astype(float)
spark_sizes = np.zeros(TOTAL_SPARKLES, dtype=float)
spark_rgba = np.zeros((TOTAL_SPARKLES, 4), dtype=float)

node_spark_timers = np.zeros(N, dtype=int)
node_enlarge_timers = np.zeros(N, dtype=int)

spark_scatter = ax.scatter(spark_x, spark_y, spark_z, s=spark_sizes, c=spark_rgba, depthshade=True, zorder=600)

def activate_node(node_idx):
    """Activate node: sparkle + enlarge"""
    if node_idx is None:
        return
    start = node_idx * SPARKLES_PER_NODE
    end = start + SPARKLES_PER_NODE
    dirs = rng.normal(size=(SPARKLES_PER_NODE, 3))
    dirs /= (np.linalg.norm(dirs, axis=1) + 1e-12)[:, None]
    particle_dirs[start:end] = dirs
    particle_scale[start:end] = rng.rand(SPARKLES_PER_NODE) * 0.9 + 0.1
    # schedule sparkle life and give them an immediate visible alpha and size
    node_spark_timers[node_idx] = SPARKLE_DURATION
    initial_alpha = SPARKLE_PEAK_ALPHA * (0.6 + 0.4 * particle_scale[start:end])
    spark_rgba[start:end, 0:3] = 1.0  # bright white tint -> visible
    spark_rgba[start:end, 3] = initial_alpha
    spark_sizes[start:end] = SPARKLE_BASE_SIZE * (1.0 + 0.4 * particle_scale[start:end])
    # set initial positions to node center
    spark_x[start:end] = xs[node_idx]
    spark_y[start:end] = ys[node_idx]
    spark_z[start:end] = zs[node_idx]
    # node enlarge
    node_enlarge_timers[node_idx] = NODE_ENLARGE_DURATION

def update(frame):
    elev = 18
    azim = (frame * 0.8) % 360
    ax.view_init(elev=elev, azim=azim)

    phases = np.linspace(0, 2 * np.pi, N, endpoint=False)
    base_sizes = BASE_SIZE + GLOBAL_PULSE_AMPL * np.sin(frame / 12.0 + phases)

    active_idxs = get_active_indices_from_event(frame)
    for idx in active_idxs:
        activate_node(idx)

    sizes = base_sizes.copy()
    if node_enlarge_timers.sum() > 0:
        frac = node_enlarge_timers.astype(float) / max(1, NODE_ENLARGE_DURATION)
        sizes += NODE_ENLARGE_AMPL * frac

    try:
        sc_nodes.set_sizes(sizes)
    except Exception:
        # fallback to private attr if needed
        sc_nodes._sizes = sizes

    for li in range(HALO_LAYERS):
        layer_sizes = sizes * HALO_SCALES[li]
        try:
            halo_scatters[li]._sizes = layer_sizes
        except Exception:
            pass
        layer_rgba = halo_rgba_arrays[li].copy() if 'halo_rgba_arrays' in globals() else np.array([list(to_rgba(c)) for c in node_color_hex])
        base_alpha = HALO_BASE_ALPHAS[li]
        pulse = 0.35 * (1.0 + math.sin(frame / 9.0 + li))
        for idx in range(N):
            if node_enlarge_timers[idx] > 0:
                layer_rgba[idx, 3] = min(0.9, base_alpha + pulse + 0.12)
            else:
                layer_rgba[idx, 3] = base_alpha * (0.9 - 0.1 * math.sin(frame / 14.0 + idx))
        try:
            halo_scatters[li]._facecolor3d = layer_rgba
            halo_scatters[li]._edgecolor3d = layer_rgba
        except Exception:
            try:
                halo_scatters[li].set_facecolor(layer_rgba)
            except Exception:
                pass

    facecolors = np.array([list(to_rgba(c)) for c in node_color_hex])
    for idx in range(N):
        if node_enlarge_timers[idx] > 0:
            facecolors[idx, 3] = min(1.0, facecolors[idx, 3] + 0.45)
    try:
        sc_nodes.set_facecolor(facecolors)
    except Exception:
        try:
            sc_nodes._facecolor3d = facecolors
        except Exception:
            pass

    edge_alpha = 0.30 + 0.15 * math.sin(frame / 18.0)
    for line in edge_lines:
        line.set_alpha(edge_alpha)
    for adot in edge_arrows:
        adot.set_alpha(0.6 + 0.2 * math.sin(frame / 10.0))

    data_text.set_text(f"DATA\nStep {frame}")

    if TOTAL_SPARKLES > 0:
        node_life = node_spark_timers.astype(float) / max(1, SPARKLE_DURATION)
        life_p = node_life[particle_node_idx]
        travel_frac = (1.0 - life_p)
        radii = travel_frac * SPARKLE_MAX_RADIUS * (0.4 + 1.6 * particle_scale)

        node_pos_repeated_x = np.repeat(xs, SPARKLES_PER_NODE)
        node_pos_repeated_y = np.repeat(ys, SPARKLES_PER_NODE)
        node_pos_repeated_z = np.repeat(zs, SPARKLES_PER_NODE)
        spark_x[:] = node_pos_repeated_x + particle_dirs[:, 0] * radii
        spark_y[:] = node_pos_repeated_y + particle_dirs[:, 1] * radii
        spark_z[:] = node_pos_repeated_z + particle_dirs[:, 2] * radii

        spark_sizes[:] = SPARKLE_BASE_SIZE * (0.6 + (1.0 - life_p) * 4.0) * (0.6 + 0.8 * particle_scale)
        alphas = (life_p ** 1.2) * SPARKLE_PEAK_ALPHA * (0.5 + 0.5 * particle_scale)
        node_base_rgba = np.repeat(np.array(node_color_rgba), SPARKLES_PER_NODE, axis=0)
        mix_white = 0.85
        spark_rgba[:, 0:3] = mix_white * 1.0 + (1.0 - mix_white) * node_base_rgba[:, 0:3]
        spark_rgba[:, 3] = alphas

        try:
            spark_scatter._offsets3d = (spark_x, spark_y, spark_z)
            spark_scatter._sizes = spark_sizes
            spark_scatter._facecolor3d = spark_rgba
            spark_scatter._edgecolor3d = spark_rgba
        except Exception:
            try:
                spark_scatter.set_offsets(np.c_[spark_x, spark_y])
                spark_scatter.set_sizes(spark_sizes)
                spark_scatter.set_facecolor(spark_rgba)
            except Exception:
                pass

    node_spark_timers[:] = np.maximum(0, node_spark_timers - 1)
    node_enlarge_timers[:] = np.maximum(0, node_enlarge_timers - 1)

    artists = [sc_nodes, data_text, spark_scatter] + halo_scatters + edge_lines + edge_arrows
    return artists

anim = FuncAnimation(fig, update, frames=FRAMES, interval=1000 / FPS, blit=False)

saved = False
try:
    writer = FFMpegWriter(fps=FPS, metadata={"artist": "magic_viz"}, bitrate=5000)
    anim.save(OUT_VIDEO, writer=writer)
    print(f"[INFO] Saved animation to {OUT_VIDEO}")
    saved = True
except Exception as e:
    print(f"[WARNING] Could not save MP4 with ffmpeg writer: {e}")
    try:
        update(0)
        plt.savefig(OUT_SNAPSHOT, dpi=300, facecolor=fig.get_facecolor(), bbox_inches="tight")
        print(f"[INFO] Saved snapshot to {OUT_SNAPSHOT}")
        saved = True
    except Exception as e2:
        print(f"[ERROR] Fallback snapshot save failed: {e2}")

try:
    plt.show()
except Exception:
    pass

if not saved:
    print("[INFO] Visualization ran but no files were written (ffmpeg or file write issues).")
else:
    print("[DONE] Visualization complete.")
'''
    with open(target_path, "wt", encoding="utf-8") as f:
        f.write(viz_script)
    os.chmod(target_path, 0o755)
    return target_path

def write_pyqt6_player_script(target_path: str):
    """Writes a small PyQt6 video player script that accepts file paths on the CLI."""
    player_script = r'''
import sys
from pathlib import Path
def _fallback_open(paths):
    import webbrowser, os
    for p in paths:
        try:
            webbrowser.open(str(Path(p).absolute()))
        except Exception:
            try:
                if sys.platform == "win32":
                    os.startfile(str(Path(p).absolute()))
                elif sys.platform == "darwin":
                    subprocess.call(["open", str(Path(p).absolute())])
                else:
                    subprocess.call(["xdg-open", str(Path(p).absolute())])
            except Exception:
                print("[PLAYER][ERROR] Could not open", p)

try:
    from PyQt6.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QFileDialog
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PyQt6.QtMultimediaWidgets import QVideoWidget
    from PyQt6.QtCore import QUrl
except Exception as e:
    print("[PLAYER] PyQt6 not available:", e)
    _fallback_open(sys.argv[1:])
    sys.exit(0)

def build_and_run(paths):
    app = QApplication(sys.argv)
    main = QWidget()
    main.setWindowTitle("Magic Viz Player")
    main.resize(1000, 700)
    layout = QVBoxLayout()
    video_widget = QVideoWidget()
    layout.addWidget(video_widget)

    player = QMediaPlayer()
    audio = QAudioOutput()
    player.setAudioOutput(audio)
    player.setVideoOutput(video_widget)

    from PyQt6.QtWidgets import QHBoxLayout, QPushButton
    h = QHBoxLayout()
    btn_play = QPushButton("Play")
    btn_stop = QPushButton("Stop")
    btn_next = QPushButton("Next")
    h.addWidget(btn_play); h.addWidget(btn_stop); h.addWidget(btn_next)
    layout.addLayout(h)

    idx = 0
    ulist = [QUrl.fromLocalFile(str(Path(p).absolute())) for p in paths]

    def load_index(i):
        nonlocal idx
        idx = i % len(ulist)
        player.setSource(ulist[idx])

    def on_play():
        player.play()
    def on_stop():
        player.stop()
    def on_next():
        load_index(idx+1)
        player.play()

    btn_play.clicked.connect(on_play)
    btn_stop.clicked.connect(on_stop)
    btn_next.clicked.connect(on_next)

    main.setLayout(layout)
    main.show()

    if ulist:
        load_index(0)
    sys.exit(app.exec())

if __name__ == "__main__":
    import subprocess
    pths = sys.argv[1:]
    if not pths:
        print("Usage: player.py <file1.mp4> [file2.mp4 ...]")
        sys.exit(1)
    build_and_run(pths)
'''
    with open(target_path, "wt", encoding="utf-8") as f:
        f.write(player_script)
    os.chmod(target_path, 0o755)
    return target_path

def is_jsonl(fname: str) -> bool:
    return fname.lower().endswith(".jsonl")

def start_log_watcher(log_dir: str, viz_script_path: str, run_cfg: dict, processed_set: set,
                      viz_processes: list, clip_paths: list, stop_event: threading.Event, start_time: float):
    """
    Watch the whole log_dir for any *.jsonl file created after start_time.
    For each stable file found, spawn the viz_script to render an mp4 (out placed in same log_dir).
    """
    poll_interval = float(run_cfg.get("watcher_poll_interval", 2.0))
    fps = max(6, min(30, int(run_cfg.get("viz_fps", 12))))
    print("[Watcher] Starting log directory watcher:", log_dir)
    while not stop_event.is_set():
        try:
            for fname in os.listdir(log_dir):
                if not is_jsonl(fname):
                    continue
                full = os.path.join(log_dir, fname)
                if full in processed_set:
                    continue
                try:
                    st = os.stat(full)
                except Exception:
                    continue
                if st.st_mtime < start_time - 1e-6:
                    continue
                stable = False
                prev_stat = None
                for _ in range(3):
                    try:
                        st2 = os.stat(full)
                    except Exception:
                        st2 = None
                    if prev_stat is None:
                        prev_stat = st2
                    else:
                        if st2 is not None and prev_stat is not None and st2.st_mtime == prev_stat.st_mtime and st2.st_size == prev_stat.st_size:
                            stable = True
                            break
                        prev_stat = st2
                    time.sleep(0.6)
                if not stable:
                    continue
                processed_set.add(full)
                out_clip = os.path.join(log_dir, f"viz_clip_{Path(fname).stem}_{uuid.uuid4().hex[:8]}.mp4")
                cmd = [sys.executable, viz_script_path, "--log", full, "--out", out_clip, "--fps", str(fps)]
                print("[Watcher] Spawning viz for:", full, "->", out_clip)
                try:
                    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                    viz_processes.append((p, full, out_clip))
                    clip_paths.append(out_clip)
                except Exception as e:
                    print("[Watcher][ERROR] Failed to spawn viz subprocess:", e)
            time.sleep(poll_interval)
        except Exception as e:
            print("[Watcher][ERROR] Exception in watcher thread:", e)
            time.sleep(1.0)
    print("[Watcher] Exiting watcher thread.")

def save_full_model_reliably(model: nn.Module, path: str):
    "Attempt to move model to CPU (safely), save state_dict, then return model to original device if possible."
    try:
        original_device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    except Exception:
        original_device = torch.device("cpu")
    try:
        model_cpu = model
        moved = False
        if str(original_device).startswith("cuda"):
            try:
                model_cpu = model.to(torch.device("cpu"))
                moved = True
            except Exception as e:
                print("[Runner][WARN] Could not move model to CPU before saving:", e)
        sd = model_cpu.state_dict()
        torch.save({"model_state_dict": sd}, path)
        print("[Runner] Saved full MAGIC model checkpoint:", path)
        if moved:
            try:
                model.to(original_device)
            except Exception:
                pass
        return True
    except Exception as e:
        print("[Runner][WARN] Failed to save full model reliably:", e)
        return False

def combine_clips_ffmpeg(clip_paths: List[str], combined_path: str, tmp_dir: str):
    os.makedirs(os.path.dirname(combined_path), exist_ok=True)
    if len(clip_paths) == 1:
        try:
            shutil.copy2(clip_paths[0], combined_path)
            print("[Runner] Only one clip; copied to", combined_path)
            return True
        except Exception as e:
            print("[Runner][WARN] Failed to copy single clip:", e)
            return False
    list_txt = os.path.join(tmp_dir, "ffconcat.txt")
    try:
        with open(list_txt, "wt", encoding="utf-8") as lf:
            for c in clip_paths:
                lf.write(f"file '{os.path.abspath(c)}'\n")
        ff = shutil.which("ffmpeg")
        if ff:
            cmd = [ff, "-y", "-f", "concat", "-safe", "0", "-i", list_txt, "-c", "copy", combined_path]
            print("[Runner] Running ffmpeg concat:", " ".join(shlex.quote(x) for x in cmd))
            try:
                subprocess.check_call(cmd)
                print("[Runner] Combined visualization written to:", combined_path)
                return True
            except subprocess.CalledProcessError as e:
                print("[Runner][WARN] ffmpeg concat failed:", e, "You can combine clips manually:", clip_paths)
                return False
        else:
            print("[Runner][WARN] ffmpeg not found on PATH — cannot auto-concatenate. Clips remain at:")
            for c in clip_paths:
                print("  ", c)
            return False
    except Exception as e:
        print("[Runner][WARN] Failed during clip concatenation:", e)
        return False
from typing import Any, Dict, List, Tuple, Union, Optional

def preprocess_tabular(
    X,
    y,
    max_tfidf_features_per_col: int = 256,
    svd_max_components: int = 256
) -> Tuple["np.ndarray", "np.ndarray", Dict[str, Any]]:
    """
    Convert raw X (numpy array or pandas.DataFrame-like) and y into numeric features and encoded labels.

    Returns:
      X_proc: np.ndarray (n_samples, n_features)
      y_enc: np.ndarray (n_samples,)
      preprocessors: dict {
        "text_vectorizers": {colname_or_index: TfidfVectorizer or (TfidfVectorizer, TruncatedSVD) or "length_feature", ...},
        "scaler": StandardScaler or None,
        "label_encoder": LabelEncoder or None,
        "text_columns": [...],
        "numeric_columns": [...],
        "dense_svd": TruncatedSVD (optional)
      }
    """
    import numpy as np
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    if isinstance(X, pd.DataFrame):
        dfX = X.copy()
    else:
        try:
            dfX = pd.DataFrame(X)
        except Exception:
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            dfX = pd.DataFrame(arr)

    n_samples = len(dfX)
    if y is None:
        raise ValueError("y (labels) must be provided for supervised preprocessing")
    y_arr = np.asarray(y)
    if len(y_arr) != n_samples:
        raise ValueError(f"X and y have mismatched sample counts: {n_samples} vs {len(y_arr)}")

    numeric_cols = dfX.select_dtypes(include=[np.number]).columns.tolist()
    text_cols = dfX.select_dtypes(include=["object", "string"]).columns.tolist()

    feature_parts: List["np.ndarray"] = []
    preprocessors: Dict[str, Any] = {
        "text_vectorizers": {},
        "scaler": None,
        "label_encoder": None,  # type: Optional[LabelEncoder]
        "text_columns": text_cols,
        "numeric_columns": numeric_cols,
        "original_dataframe": dfX if isinstance(dfX, pd.DataFrame) else None,
    }

    if numeric_cols:
        try:
            num_block = dfX[numeric_cols].astype(float).to_numpy()
            feature_parts.append(num_block)
        except Exception:
            num_cols_good = []
            for c in numeric_cols:
                try:
                    col = pd.to_numeric(dfX[c], errors="coerce").fillna(0.0).astype(float).to_numpy()
                    num_cols_good.append(col.reshape(-1, 1))
                except Exception:
                    pass
            if num_cols_good:
                feature_parts.append(np.hstack(num_cols_good))

    if text_cols:
        text_blocks: List["np.ndarray"] = []
        for col in text_cols:
            col_vals = dfX[col].fillna("").astype(str).values
            try:
                vec = TfidfVectorizer(max_features=max_tfidf_features_per_col, stop_words="english")
                mat = vec.fit_transform(col_vals)
                try:
                    mat_dense = mat.toarray()
                    text_blocks.append(mat_dense)
                    preprocessors["text_vectorizers"][str(col)] = vec
                except MemoryError:
                    n_components = min(svd_max_components, max(1, mat.shape[1] - 1))
                    svd = TruncatedSVD(n_components=n_components, random_state=42)
                    mat_reduced = svd.fit_transform(mat)
                    text_blocks.append(mat_reduced)
                    preprocessors["text_vectorizers"][str(col)] = (vec, svd)
            except Exception as e:
                try:
                    lens = np.vectorize(lambda s: len(str(s)))(col_vals).reshape(-1, 1)
                    text_blocks.append(lens)
                    preprocessors["text_vectorizers"][str(col)] = "length_feature"
                except Exception:
                    print(f"[Preprocess][WARN] Skipping text column {col} due to errors: {e}")

        if text_blocks:
            try:
                text_block = np.hstack(text_blocks)
                feature_parts.append(text_block)
            except Exception as e:
                print("[Preprocess][WARN] Failed to horizontally stack text blocks:", e)

    if not feature_parts:
        raise RuntimeError("No usable features found after preprocessing (no numeric or text columns).")

    try:
        X_proc = np.hstack(feature_parts)
    except Exception:
        try:
            X_proc = np.asarray(dfX).astype(float)
        except Exception as e:
            raise RuntimeError("Failed to assemble final feature matrix: " + str(e))

    try:
        max_features_allowed = 4096
        if X_proc.shape[1] > max_features_allowed:
            n_components = min(512, X_proc.shape[1] - 1)
            n_components = max(1, n_components)
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            X_proc = svd.fit_transform(X_proc)
            preprocessors["dense_svd"] = svd
            print(f"[Preprocess] Reduced features via TruncatedSVD -> new dim {X_proc.shape[1]}")
    except Exception as e:
        print("[Preprocess][WARN] Dimensionality reduction step failed or skipped:", e)

    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_proc.astype(float))
        preprocessors["scaler"] = scaler
        X_proc = X_scaled
    except Exception as e:
        print("[Preprocess][WARN] StandardScaler failed; using simple normalization fallback:", e)
        X_proc = (X_proc - X_proc.mean(axis=0)) / (X_proc.std(axis=0) + 1e-9)

    y_arr = np.asarray(y)
    if y_arr.dtype.kind in {"U", "S", "O"}:
        try:
            le = LabelEncoder()
            y_enc = le.fit_transform(y_arr.astype(str))
            preprocessors["label_encoder"] = le
        except Exception as e:
            print("[Preprocess][WARN] LabelEncoder failed; attempting numeric cast:", e)
            try:
                y_enc = y_arr.astype(int)
                preprocessors["label_encoder"] = None
            except Exception:
                raise RuntimeError("Failed to encode labels: " + str(e))
    else:
        y_enc = y_arr.astype(int)
        preprocessors["label_encoder"] = None

    y_enc = np.asarray(y_enc)
    if y_enc.ndim != 1 or y_enc.shape[0] != n_samples:
        raise RuntimeError("Label encoding produced unexpected shape; expected (n_samples,)")

    return X_proc, y_enc, preprocessors


def save_preprocessors(preprocessors: dict, ckpt_dir: str) -> Dict[str, Union[str, List[str]]]:
    """
    Save preprocessors dict components to ckpt_dir using joblib.
    Returns a dict of saved file paths.
    """
    import os
    import joblib
    import tempfile

    os.makedirs(ckpt_dir, exist_ok=True)

    saved: Dict[str, Union[str, List[str]]] = {}
    vectorizer_paths: List[str] = []

    # save full dict (atomic)
    try:
        p_all = os.path.join(ckpt_dir, "preprocessors.joblib")
        tmp = p_all + ".tmp"
        joblib.dump(preprocessors, tmp)
        os.replace(tmp, p_all)
        saved["preprocessors"] = p_all
    except Exception as e:
        print("[SavePrep][WARN] Could not save preprocessors as one file:", e)

    try:
        scaler = preprocessors.get("scaler")
        if scaler is not None:
            p = os.path.join(ckpt_dir, "scaler.joblib")
            tmp = p + ".tmp"
            joblib.dump(scaler, tmp)
            os.replace(tmp, p)
            saved["scaler"] = p
    except Exception as e:
        print("[SavePrep][WARN] Failed to save scaler:", e)

    try:
        le = preprocessors.get("label_encoder")
        if le is not None:
            p = os.path.join(ckpt_dir, "label_encoder.joblib")
            tmp = p + ".tmp"
            joblib.dump(le, tmp)
            os.replace(tmp, p)
            saved["label_encoder"] = p
    except Exception as e:
        print("[SavePrep][WARN] Failed to save label encoder:", e)

    try:
        tv = preprocessors.get("text_vectorizers", {})
        if isinstance(tv, dict) and tv:
            for k, v in tv.items():
                safe_name = ("col_" + str(k)).replace(os.sep, "_").replace(" ", "_")
                p = os.path.join(ckpt_dir, f"tfidf_{safe_name}.joblib")
                try:
                    tmp = p + ".tmp"
                    joblib.dump(v, tmp)
                    os.replace(tmp, p)
                    vectorizer_paths.append(p)
                except Exception as e:
                    print(f"[SavePrep][WARN] Failed to save vectorizer for {k}: {e}")
    except Exception as e:
        print("[SavePrep][WARN] Failed to process text vectorizers:", e)

    if vectorizer_paths:
        saved["vectorizers"] = vectorizer_paths

    return saved

def supervised_training_stage(
    X,
    y,
    model,
    mc,
    run_cfg: Dict[str, Any],
    log_dir: str,
    device
) -> None:
    """
    Trains an autoregressive LM head (single-token target) from tabular inputs,
    prints reconstructed original inputs (dict-of-columns) and textual targets/predictions,
    and saves checkpoints atomically to avoid partial writes.
    """
    import numpy as np
    import torch
    import os
    import json
    import joblib
    import inspect
    import tempfile
    from types import SimpleNamespace
    from typing import Optional, Dict
    from torch.utils.data import TensorDataset, DataLoader
    from safetensors.torch import save_file as safetensor_save

    def _gather_tokenizer_modules(mod):
        mods = []
        if mod is None:
            return mods
        candidates = [
            ("model.tokenizer", getattr(mod, "tokenizer", None)),
            ("transformer.tokenizer", getattr(getattr(mod, "transformer", None), "tokenizer", None)),
            ("transformer.encoder.embed_tokens", getattr(getattr(getattr(mod, "transformer", None), "encoder", None), "embed_tokens", None)),
            ("transformer.decoder.embed_tokens", getattr(getattr(getattr(mod, "transformer", None), "decoder", None), "embed_tokens", None)),
            ("transformer.embed_tokens", getattr(getattr(mod, "transformer", None), "embed_tokens", None)),
        ]
        for name, m in candidates:
            if m is not None:
                mods.append((name, m))
        unique = []
        seen = set()
        for name, m in mods:
            if id(m) not in seen:
                unique.append((name, m))
                seen.add(id(m))
        return unique

    def _save_tokenizer(tokenizer_obj, ckpt_dir, ep):
        saved = {}
        try:
            if hasattr(tokenizer_obj, "state_dict") and callable(getattr(tokenizer_obj, "state_dict")):
                td = tokenizer_obj.state_dict()
                tok_state_path = os.path.join(ckpt_dir, f"tokenizer_state_ep{ep}.pt")
                tmp = tok_state_path + ".tmp"
                torch.save(td, tmp)
                os.replace(tmp, tok_state_path)
                saved["tokenizer_state"] = tok_state_path
        except Exception as e:
            print("[Runner][WARN] Tokenizer torch.state_dict() save failed:", e)
        try:
            tok_obj_path = os.path.join(ckpt_dir, f"tokenizer_obj_ep{ep}.joblib")
            tmp = tok_obj_path + ".tmp"
            joblib.dump(tokenizer_obj, tmp)
            os.replace(tmp, tok_obj_path)
            saved["tokenizer_obj"] = tok_obj_path
        except Exception as e:
            print("[Runner][WARN] Tokenizer joblib dump failed:", e)
        return saved

    def _atomic_torch_save(obj, path: str):
        tmp = path + ".tmp"
        torch.save(obj, tmp)
        os.replace(tmp, path)

    def _atomic_json_save(obj: dict, path: str):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        os.replace(tmp, path)

    def _reconstruct_row(original_X, idx: int):
        try:
            import pandas as pd
            if isinstance(original_X, pd.DataFrame):
                return original_X.iloc[idx].to_dict()
        except Exception:
            pass
        try:
            arr = np.asarray(original_X)
            if arr.ndim == 1:
                return {"col_0": arr[idx].item() if hasattr(arr[idx], "item") else arr[idx]}
            elif arr.ndim == 2:
                row = arr[idx]
                return {f"col_{i}": (row[i].item() if hasattr(row[i], "item") else row[i]) for i in range(row.shape[0])}
        except Exception:
            pass
        return {"row_index": int(idx)}

    def _try_build_magic_tokenizer(model):
        try:
            if hasattr(model, "tokenizer") and model.tokenizer is not None:
                return model.tokenizer
            tr = getattr(model, "transformer", None)
            if tr is None:
                return None
            try:
                from modeling_magic import MagicTokenizer  # type: ignore
                return MagicTokenizer(tr)
            except Exception:
                return getattr(tr, "tokenizer", None)
        except Exception:
            return None

    def _decode_token_to_text(pred_token_id: int, tokenizer_obj, token_to_label_map: Optional[Dict[int, int]], label_encoder_obj):
        try:
            if tokenizer_obj is not None:
                if hasattr(tokenizer_obj, "decode_batch"):
                    out = tokenizer_obj.decode_batch([[int(pred_token_id)]])
                    if isinstance(out, (list, tuple)) and out:
                        return out[0]
                if hasattr(tokenizer_obj, "decode_tokens"):
                    try:
                        return tokenizer_obj.decode_tokens([int(pred_token_id)])
                    except Exception:
                        pass
                if hasattr(tokenizer_obj, "decode"):
                    try:
                        return tokenizer_obj.decode([int(pred_token_id)])
                    except Exception:
                        try:
                            return tokenizer_obj.decode(int(pred_token_id))
                        except Exception:
                            pass
                for method_name in ("detokenize", "decode_from_ids", "ids_to_text", "convert_ids_to_tokens"):
                    if hasattr(tokenizer_obj, method_name):
                        try:
                            fn = getattr(tokenizer_obj, method_name)
                            out = fn([int(pred_token_id)])
                            if isinstance(out, (list, tuple)):
                                return out[0]
                            return out
                        except Exception:
                            pass
        except Exception:
            pass

        try:
            if token_to_label_map is not None and int(pred_token_id) in token_to_label_map:
                label_int = token_to_label_map[int(pred_token_id)]
                if label_encoder_obj is not None:
                    try:
                        return label_encoder_obj.inverse_transform([label_int])[0]
                    except Exception:
                        return str(label_int)
                return str(label_int)
        except Exception:
            pass

        return str(int(pred_token_id))

    def _truncate_text(s: str, max_len: int = 300) -> str:
        if s is None:
            return ""
        s = str(s)
        if len(s) <= max_len:
            return s
        return s[:max_len] + f"... (truncated, {len(s)} chars)"

    batch_size = int(run_cfg.get("training", {}).get("batch_size", (mc.inference.get("batch_size", 1) if hasattr(mc, "inference") else 1)))
    epochs = int(run_cfg.get("training", {}).get("epochs", 5))
    save_freq = int(run_cfg.get("training", {}).get("save_freq", 1))
    dry_run = bool(run_cfg.get("training", {}).get("dry_run", False))
    if dry_run:
        epochs = min(2, epochs)

    ckpt_dir = os.path.join(log_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    print("[Runner] Preprocessing tabular data...")
    X_proc, y_enc, preprocessors = preprocess_tabular(X, y)
    saved_paths = save_preprocessors(preprocessors, ckpt_dir)
    print("[Runner] Saved preprocessors to:", saved_paths)

    if X_proc is None:
        raise RuntimeError("X_proc is None after preprocessing")
    if y_enc is None:
        raise RuntimeError("y_enc is None after preprocessing")

    X_proc = np.asarray(X_proc)
    y_enc = np.asarray(y_enc)

    if X_proc.dtype == object:
        try:
            X_proc = X_proc.astype(float)
        except Exception:
            raise RuntimeError("X_proc has object dtype and cannot be cast to float")

    if y_enc.dtype == object:
        try:
            y_enc = y_enc.astype(int)
        except Exception:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            try:
                y_enc = le.fit_transform(y_enc.astype(str))
                preprocessors["label_encoder"] = le
            except Exception:
                raise RuntimeError("y_enc has object dtype and cannot be cast to int; label encoding also failed")

    print(f"[Runner] X_proc.shape={X_proc.shape} X_proc.dtype={X_proc.dtype} y_enc.shape={y_enc.shape} y_enc.dtype={y_enc.dtype}")

    try:
        if not isinstance(device, torch.device):
            device = torch.device(str(device))
    except Exception:
        device = torch.device("cpu")

    X_tensor = torch.tensor(X_proc).float().to(device)
    y_tensor = torch.tensor(y_enc).long().to(device)

    n = X_proc.shape[0]
    if n <= 1:
        raise RuntimeError("Not enough samples for train/val/test split")
    idx = np.arange(n); np.random.shuffle(idx)
    train_cut = int(0.7 * n); val_cut = int(0.85 * n)
    train_idx, val_idx, test_idx = idx[:train_cut], idx[train_cut:val_cut], idx[val_cut:]
    X_train, y_train = X_tensor[train_idx], y_tensor[train_idx]
    X_val, y_val = X_tensor[val_idx], y_tensor[val_idx]
    X_test, y_test = X_tensor[test_idx], y_tensor[test_idx]

    feat_dim = X_proc.shape[1]
    model_d_model = getattr(model, "d_model", int(mc.model.get("d_model", 512) if hasattr(mc, "model") and isinstance(mc.model, dict) else 512))
    input_proj = torch.nn.Linear(feat_dim, model_d_model).to(device)

    unique_labels = np.unique(y_enc)
    label_to_token: Dict[int, int] = {}
    for i, lab in enumerate(unique_labels):
        label_to_token[int(lab)] = 3 + i
    token_to_label = {v: k for k, v in label_to_token.items()}
    num_label_tokens = len(unique_labels)
    label_vocab_size = 3 + num_label_tokens  # includes PAD/BOS/EOS

    embed_tokens = None
    try:
        decoder_obj = getattr(model, "transformer", None)
        if decoder_obj is not None:
            dec = getattr(getattr(model, "transformer", None), "decoder", None)
            if dec is not None and hasattr(dec, "embed_tokens"):
                embed_tokens = dec.embed_tokens
            else:
                et = getattr(getattr(model, "transformer", None), "embed_tokens", None)
                if et is not None:
                    embed_tokens = et
    except Exception:
        embed_tokens = None

    tied = False
    lm_vocab_size = label_vocab_size
    if embed_tokens is not None and hasattr(embed_tokens, "weight"):
        try:
            model_vocab_size, model_d = embed_tokens.weight.shape
            if model_d != model_d_model:
                embed_tokens = None
            else:
                if model_vocab_size >= label_vocab_size:
                    lm_vocab_size = model_vocab_size
                    tied = True
        except Exception:
            embed_tokens = None

    if tied and embed_tokens is not None:
        lm_head = torch.nn.Linear(model_d_model, lm_vocab_size, bias=False).to(device)
        lm_head.weight = embed_tokens.weight
        print("[Runner] LM head weight tied to model token embeddings (using model vocab).")
    else:
        lm_head = torch.nn.Linear(model_d_model, lm_vocab_size, bias=False).to(device)
        print("[Runner] LM head created (untied). lm_vocab_size=", lm_vocab_size)

    finetune_transformer = bool(mc.meta.get("finetune_transformer", False) if hasattr(mc, "meta") else False)
    train_tokenizer = bool(mc.meta.get("train_tokenizer", False) if hasattr(mc, "meta") else False)
    tokenizer_modules = _gather_tokenizer_modules(model)
    if tokenizer_modules:
        print("[Runner] Found tokenizer-related modules:", [n for n, _ in tokenizer_modules])

    if not finetune_transformer:
        for p in model.parameters():
            p.requires_grad = False
    if train_tokenizer:
        for name, mod in tokenizer_modules:
            try:
                for p in mod.parameters():
                    p.requires_grad = True
                if isinstance(mod, torch.nn.Module):
                    mod.to(device)
            except Exception:
                pass

    train_idx_tensor = torch.tensor(train_idx, dtype=torch.long)
    train_dataset = TensorDataset(train_idx_tensor, X_tensor[train_idx], y_tensor[train_idx])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=max(1, batch_size // 2), shuffle=False)

    params = list(input_proj.parameters()) + list(lm_head.parameters())
    if finetune_transformer:
        params += [p for p in model.parameters() if p.requires_grad]
    if train_tokenizer:
        for _, mod in tokenizer_modules:
            try:
                params += [p for p in mod.parameters() if p.requires_grad]
            except Exception:
                pass

    optimizer: torch.optim.Optimizer = torch.optim.AdamW(params, lr=float(run_cfg.get("training", {}).get("lr", 1e-3)), weight_decay=float(run_cfg.get("training", {}).get("weight_decay", 1e-4)))
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=0)  # PAD id is 0

    real_tokenizer = _try_build_magic_tokenizer(model)
    if real_tokenizer is None:
        print("[Runner] No MagicTokenizer found/constructed; label_encoder will be used for textual mapping if available.")
    else:
        print("[Runner] Using tokenizer for decoding predictions:", type(real_tokenizer).__name__)

    for ep in range(1, epochs + 1):
        if finetune_transformer:
            model.train()
        else:
            model.eval()
        input_proj.train(); lm_head.train()
        total_loss, n_batches = 0.0, 0
        last_xb, last_yb, last_logits = None, None, None
        last_indices = None

        for batch_idx, batch in enumerate(train_loader):
            if len(batch) == 3:
                global_idxs, xb, yb = batch
            else:
                xb, yb = batch
                global_idxs = None

            if global_idxs is not None:
                last_indices = global_idxs.detach().cpu().numpy()
            else:
                last_indices = None

            xb, yb = xb.to(device), yb.to(device)

            batch_label_tokens = torch.tensor([label_to_token[int(int(v))] for v in yb.cpu().numpy()], dtype=torch.long, device=device)

            proj = input_proj(xb)
            pooled = proj
            logits = lm_head(pooled)
            loss = loss_fn(logits, batch_label_tokens)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()); n_batches += 1

            last_xb, last_yb, last_logits = xb.detach().cpu(), yb.detach().cpu(), logits.detach().cpu()

        avg_loss = total_loss / max(1, n_batches)

        input_proj.eval(); lm_head.eval(); model.eval()
        correct, total, val_loss, val_batches = 0, 0, 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                proj = input_proj(xb)
                pooled = proj
                logits = lm_head(pooled)
                batch_label_tokens = torch.tensor([label_to_token[int(int(v))] for v in yb.cpu().numpy()], dtype=torch.long, device=device)
                vloss = float(loss_fn(logits, batch_label_tokens).item())
                val_loss += vloss; val_batches += 1
                preds = logits.argmax(dim=1)
                correct += int((preds == batch_label_tokens).sum().item())
                total += yb.size(0)
        val_acc = correct / total if total > 0 else 0.0

        if last_xb is not None:
            try:
                sample_xb_np = last_xb.numpy() if hasattr(last_xb, "numpy") else np.asarray(last_xb)
            except Exception:
                sample_xb_np = np.asarray(last_xb)

            sample_xb_np = sample_xb_np[:5]
            sample_yb_np = last_yb[:5].numpy() if hasattr(last_yb, "numpy") else np.asarray(last_yb[:5])
            sample_preds_tokens = last_logits[:5].argmax(dim=1).numpy() if hasattr(last_logits, "argmax") else np.asarray(last_logits[:5]).argmax(axis=1)

            examples_to_dump = []
            n_show = min(5, sample_xb_np.shape[0])
            print(f"[Runner][Epoch {ep}/{epochs}] train_loss={avg_loss:.4f} "
                  f"val_loss={(val_loss/max(1,val_batches)) if val_batches>0 else 0.0:.4f} val_acc={val_acc:.4f}")
            print("[Runner] Last batch examples (structured):")
            for i in range(n_show):
                try:
                    global_idx = int(last_indices[i]) if last_indices is not None and i < len(last_indices) else None
                except Exception:
                    global_idx = None

                original_df = preprocessors.get("original_dataframe", None)
                if original_df is not None and global_idx is not None:
                    try:
                        row_obj = _reconstruct_row(original_df, global_idx)
                    except Exception:
                        row_obj = {f"col_{j}": float(sample_xb_np[i][j]) for j in range(sample_xb_np.shape[1])}
                else:
                    try:
                        row_obj = {f"col_{j}": float(sample_xb_np[i][j]) for j in range(sample_xb_np.shape[1])}
                    except Exception:
                        row_obj = {"row_index": global_idx}

                label_encoder = preprocessors.get("label_encoder", None)
                try:
                    tgt_text = (label_encoder.inverse_transform([int(sample_yb_np[i])])[0] if label_encoder is not None else str(int(sample_yb_np[i])))
                except Exception:
                    tgt_text = str(int(sample_yb_np[i]))

                try:
                    pred_token_id = int(sample_preds_tokens[i])
                except Exception:
                    pred_token_id = None
                try:
                    pred_text = _decode_token_to_text(pred_token_id, real_tokenizer, token_to_label if not tied else None, label_encoder)
                except Exception:
                    pred_text = str(pred_token_id)

                print("  >>> SAMPLE", i, f"(global_idx={global_idx})")
                print("      INPUT :", json.dumps(row_obj, ensure_ascii=False))
                print("      TARGET:", _truncate_text(tgt_text, 400))
                print("      PRED  :", _truncate_text(pred_text, 400))
                print("      PRED_TOKEN_ID:", pred_token_id)
                print("      " + "-"*70)

                examples_to_dump.append({
                    "epoch": ep,
                    "sample_index_in_batch": i,
                    "global_index": global_idx,
                    "input": row_obj,
                    "target_text": tgt_text,
                    "pred_text": pred_text,
                    "pred_token_id": pred_token_id,
                    "train_loss": avg_loss,
                    "val_loss": (val_loss/max(1,val_batches)) if val_batches>0 else None,
                    "val_acc": val_acc,
                })

            jsonl_path = os.path.join(ckpt_dir, f"epoch_{ep}_examples.jsonl")
            try:
                with open(jsonl_path, "a", encoding="utf-8") as jf:
                    for ex in examples_to_dump:
                        jf.write(json.dumps(ex, ensure_ascii=False) + "\n")
                print(f"[Runner] Wrote {len(examples_to_dump)} example(s) to {jsonl_path}")
            except Exception as e:
                print("[Runner][WARN] Failed to write examples JSONL:", e)

        if ep % save_freq == 0 or ep == epochs:
            try:
                model_state_path = os.path.join(ckpt_dir, f"model_ep{ep}.pt")
                input_proj_path = os.path.join(ckpt_dir, f"input_proj_ep{ep}.pt")
                lm_head_path = os.path.join(ckpt_dir, f"lm_head_ep{ep}.pt")
                optimizer_path = os.path.join(ckpt_dir, f"optimizer_ep{ep}.pt")
                manifest_path = os.path.join(ckpt_dir, f"checkpoint_ep{ep}_manifest.json")

                _atomic_torch_save(model.state_dict(), model_state_path)
                _atomic_torch_save(input_proj.state_dict(), input_proj_path)
                _atomic_torch_save(lm_head.state_dict(), lm_head_path)
                _atomic_torch_save(optimizer.state_dict(), optimizer_path)

                tokenizer_saved_info = {}
                for name, tok_mod in tokenizer_modules:
                    try:
                        tok_info = _save_tokenizer(tok_mod, ckpt_dir, ep)
                        if tok_info:
                            tokenizer_saved_info[name] = tok_info
                    except Exception as e:
                        print(f"[Runner][WARN] Failed to save tokenizer module {name}: {e}")

                manifest = {
                    "epoch": ep,
                    "model_state": os.path.basename(model_state_path),
                    "input_proj_state": os.path.basename(input_proj_path),
                    "lm_head_state": os.path.basename(lm_head_path),
                    "optimizer_state": os.path.basename(optimizer_path),
                    "label_to_token": label_to_token,
                    "tokenizer_saved_info": tokenizer_saved_info,
                }
                _atomic_json_save(manifest, manifest_path)
                print(f"[Runner] Saved checkpoint components (manifest at {manifest_path})")
            except Exception as e:
                print("[Runner][WARN] Checkpoint component save failed:", e)

            try:
                full_safetensor_path = os.path.join(ckpt_dir, f"magic_full_model_ep{ep}.safetensors")
                combined_state = {}
                for k, v in model.state_dict().items():
                    combined_state["magic_model_" + k] = v.cpu()
                for k, v in input_proj.state_dict().items():
                    combined_state["input_proj_" + k] = v.cpu()
                for k, v in lm_head.state_dict().items():
                    if isinstance(v, torch.Tensor):
                        combined_state["lm_head_" + k] = v.cpu()
                for name, tok_mod in tokenizer_modules:
                    try:
                        if hasattr(tok_mod, "state_dict"):
                            for k, v in tok_mod.state_dict().items():
                                if isinstance(v, torch.Tensor):
                                    combined_state[f"tokenizer_{name.replace('.', '_')}_{k}"] = v.cpu()
                    except Exception:
                        pass
                safetensor_save(combined_state, full_safetensor_path)
                print("[Runner] Saved full model as safetensor:", full_safetensor_path)
            except Exception as e:
                print("[Runner][WARN] Failed to save full model as safetensor:", e)

    try:
        input_proj.eval(); lm_head.eval(); model.eval()
        with torch.no_grad():
            proj = input_proj(X_test)
            pooled = proj
            logits = lm_head(pooled)
            batch_label_tokens = torch.tensor([label_to_token[int(int(v))] for v in y_test.cpu().numpy()], dtype=torch.long, device=device)
            preds = logits.argmax(dim=1)
            test_acc = float((preds == batch_label_tokens).sum().item()) / max(1, y_test.size(0))

            sample_idxs = list(range(min(5, X_test.shape[0])))
            original_df = preprocessors.get("original_dataframe", None)
            reconstructed_rows = []
            for i in sample_idxs:

                if original_df is not None:
                    try:
                        reconstructed_rows.append(_reconstruct_row(original_df, int(test_idx[i])))
                    except Exception:
                        reconstructed_rows.append({f"col_{j}": float(X_test[i, j]) for j in range(X_test.shape[1])})
                else:
                    reconstructed_rows.append({f"col_{j}": float(X_test[i, j]) for j in range(X_test.shape[1])})

            label_encoder = preprocessors.get("label_encoder", None)
            sample_y_text = []
            sample_preds_text = []
            for i in sample_idxs:
                y_val = int(y_test[i].cpu().item())
                if label_encoder is not None:
                    try:
                        sample_y_text.append(label_encoder.inverse_transform([y_val])[0])
                    except Exception:
                        sample_y_text.append(str(y_val))
                else:
                    sample_y_text.append(str(y_val))
                pred_token = int(preds[i].cpu().item())
                sample_preds_text.append(_decode_token_to_text(pred_token, real_tokenizer, token_to_label if not tied else None, label_encoder))

            print("[Runner] Final test accuracy (token-level): {:.4f}".format(test_acc))
            for i in range(len(reconstructed_rows)):
                print("  [TEST SAMPLE {}]".format(i))
                print("    INPUT :", json.dumps(reconstructed_rows[i], ensure_ascii=False))
                print("    TARGET:", _truncate_text(sample_y_text[i], 400))
                print("    PRED  :", _truncate_text(sample_preds_text[i], 400))
                print("    " + "-"*70)

            test_jsonl = os.path.join(ckpt_dir, f"final_test_examples.jsonl")
            final_examples = []
            for i in range(len(reconstructed_rows)):
                final_examples.append({
                    "sample_index": i,
                    "input": reconstructed_rows[i],
                    "target_text": sample_y_text[i],
                    "pred_text": sample_preds_text[i],
                    "test_acc": test_acc
                })
            try:
                with open(test_jsonl, "w", encoding="utf-8") as jf:
                    for ex in final_examples:
                        jf.write(json.dumps(ex, ensure_ascii=False) + "\n")
                print(f"[Runner] Wrote final test examples to {test_jsonl}")
            except Exception as e:
                print("[Runner][WARN] Failed to write final test JSONL:", e)

            print("[Runner] Final test accuracy (token-level): {:.4f}".format(test_acc))
    except Exception as e:
        print("[Runner][WARN] Final test evaluation failed:", e)


def runner_main(magic_cfg_path: str, run_cfg_path: str) -> int:
    """
    Runner (modular) that accepts both:
      - magic_cfg_path: path to MagicConfig YAML
      - run_cfg_path: path to run config JSON

    NOTE: This function **does not** coerce X to float anymore. It expects
    supervised_training_stage / preprocess_tabular to handle heterogeneous data.
    """
    import os
    import time
    import tempfile
    import threading
    import subprocess
    import uuid
    from pathlib import Path
    import numpy as np
    import numbers

    print("Runner (modular) starting...")
    mc_dict, run_cfg = load_configs(magic_cfg_path, run_cfg_path)
    mc = dict_to_magicconfig(mc_dict)

    original_black_box = force_black_box(mc)

    log_dir = "./logs"
    try:
        logging_obj = getattr(mc, "logging", mc_dict.get("logging", {}))
        if isinstance(logging_obj, dict):
            log_dir = logging_obj.get("log_dir", log_dir)
        else:
            log_dir = getattr(logging_obj, "log_dir", log_dir)
    except Exception:
        log_dir = "./logs"
    os.makedirs(log_dir, exist_ok=True)

    runner_tmp_dir = tempfile.mkdtemp(prefix="magic_viz_")
    viz_script_path = os.path.join(runner_tmp_dir, "vis_log_sparkle_eventdriven_fixed.py")
    player_script_path = os.path.join(runner_tmp_dir, "magic_viz_player.py")

    try:
        write_viz_script(viz_script_path)
    except Exception as e:
        print("[Runner][WARN] Could not write viz script:", e)
    try:
        write_pyqt6_player_script(player_script_path)
    except Exception as e:
        print("[Runner][WARN] Could not write player script:", e)

    processed_files = set()
    viz_processes = []
    clip_paths = []
    stop_watcher = threading.Event()

    start_time = time.time()
    watcher_thread = threading.Thread(
        target=start_log_watcher,
        args=(log_dir, viz_script_path, run_cfg, processed_files, viz_processes, clip_paths, stop_watcher, start_time),
        daemon=True
    )
    watcher_thread.start()

    X = None; y = None; is_tabular = False
    ds_info = run_cfg.get("dataset", {"type": "none"})
    try:
        X, y, is_tabular, ds_err = load_any_dataset_as_tabular(ds_info)
        if ds_err:
            if any(k in str(ds_err) for k in ("no 'train' split", "no usable numeric/text columns", "no dataset specified")):
                print(f"[Runner][WARN] {ds_err} -- skipping supervised training.")
                X = None; y = None; is_tabular = False
            else:
                print("[Runner][ERROR] Dataset loading failure:", ds_err)
                stop_watcher.set(); watcher_thread.join(timeout=2.0)
                try:
                    restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
                except Exception:
                    pass
                return 1
        else:
            if is_tabular and X is not None and y is not None:
                try:
                    print(f"[Runner] Loaded tabular dataset: X.shape={getattr(X, 'shape', None)} y.shape={getattr(y, 'shape', None)}")
                except Exception:
                    print("[Runner] Loaded tabular dataset.")
            else:
                print("[Runner] Dataset loaded but not supervised-compatible; skipping supervised stage.")
    except Exception as e:
        print("[Runner][ERROR] Dataset loading failure:", e)
        stop_watcher.set(); watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        return 1
    try:
        mm = __import__("modeling_magic")
    except Exception as e:
        print("[Runner][ERROR] Failed to import modeling_magic: ", e)
        stop_watcher.set(); watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise

    MAGIC_cls = getattr(mm, "MAGIC", None)
    apply_magic_config_fn = getattr(mm, "apply_magic_config", None)
    MagicModelTracer = getattr(mm, "MagicModelTracer", None)
    if MAGIC_cls is None:
        stop_watcher.set(); watcher_thread.join(timeout=2.0)
        restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        raise RuntimeError("modeling_magic.MAGIC class not found — this runner requires it.")

    model_cfg = getattr(mc, "model", {}) or {}
    if "num_encoder_layers" in model_cfg or "num_decoder_layers" in model_cfg:
        num_encoder_layers = int(model_cfg.get("num_encoder_layers", 1))
        num_decoder_layers = int(model_cfg.get("num_decoder_layers", 1))
    else:
        num_layers = int(model_cfg.get("num_layers", 4))
        num_encoder_layers = max(1, num_layers // 2)
        num_decoder_layers = max(1, num_layers - num_encoder_layers)

    d_model_cfg = int(model_cfg.get("d_model", 512))
    vocab_size_raw = model_cfg.get("vocab_size", None)
    num_virtual_tokens = int(model_cfg.get("num_virtual_tokens", 0))

    kwargs = {
        "num_encoder_layers": num_encoder_layers,
        "num_decoder_layers": num_decoder_layers,
        "num_virtual_tokens": num_virtual_tokens,
    }

    vs_int = None
    if isinstance(vocab_size_raw, int):
        vs_int = vocab_size_raw
    elif isinstance(vocab_size_raw, numbers.Number):
        vs_int = int(vocab_size_raw)
    elif isinstance(vocab_size_raw, str):
        s = vocab_size_raw.strip()
        if s.isdigit():
            vs_int = int(s)

    if vs_int is not None:
        kwargs["vocab_size"] = vs_int

    try:
        import torch
        device = torch.device(run_cfg.get("training", {}).get("device", getattr(mc, "inference", {}).get("device", "cpu")))
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            print("[Runner][WARN] CUDA requested but not available. Falling back to CPU.")
            device = torch.device("cpu")
    except Exception:
        try:
            import torch
            device = torch.device("cpu")
        except Exception:
            device = None
    print(f"[Runner] Instantiating MAGIC with kwargs: {kwargs}, device={device}, d_model={d_model_cfg}")
    try:
        try:
            model = MAGIC_cls(device=device, **kwargs)
        except TypeError:
            model = MAGIC_cls(**kwargs)
            try:
                if device is not None:
                    model.to(device)
            except Exception:
                pass
    except Exception as e:
        print("[Runner][ERROR] MAGIC instantiation failed:", e)
        stop_watcher.set(); watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise

    if apply_magic_config_fn is None:
        try:
            setattr(model, "magic_config", mc)
        except Exception:
            pass
    else:
        try:
            model = apply_magic_config_fn(mc, model)
        except Exception as e:
            print("[Runner][ERROR] apply_magic_config failed:", e)
            stop_watcher.set(); watcher_thread.join(timeout=2.0)
            try:
                restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
            except Exception:
                pass
            raise

    if MagicModelTracer is not None:
        try:
            tracer_obj = MagicModelTracer(model=model, arch_map={}, artifacts_dir=os.path.join(log_dir, "magic_tracer_artifacts"))
            tracer_results = tracer_obj.test()
            print("[Runner] MagicModelTracer.test() completed.")
        except Exception as e:
            print("[Runner][WARN] MagicModelTracer.test() failed:", e)
    try:
        if is_tabular and X is not None and y is not None:
            print("[Runner] Starting supervised training stage...")
            supervised_training_stage(X, y, model, mc, run_cfg, log_dir, device)
        else:
            print("[Runner] No tabular labeled dataset available -> supervised stage skipped.")
    except Exception as e:
        print("[Runner][ERROR] Supervised training stage failed:", e)
        stop_watcher.set(); watcher_thread.join(timeout=2.0)
        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception:
            pass
        raise
    finally:
        print("[Runner] Stopping watcher and waiting for visualizations to complete...")
        stop_watcher.set()
        watcher_thread.join(timeout=5.0)

        for p_info in list(viz_processes):
            p, src_log, clip = p_info
            if p is None:
                continue
            try:
                out, _ = p.communicate(timeout=30)
                if out:
                    print(f"[VIZ:{src_log}] {out}")
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

        if clip_paths:
            combined_path = os.path.join(log_dir, "checkpoints", "combined_viz.mp4")
            try:
                ok = combine_clips_ffmpeg(clip_paths, combined_path, runner_tmp_dir)
                if ok:
                    try:
                        subprocess.Popen([sys.executable, player_script_path, combined_path])
                    except Exception as e:
                        print("[Runner][WARN] Failed to spawn player:", e)
                else:
                    try:
                        subprocess.Popen([sys.executable, player_script_path] + clip_paths)
                    except Exception as e:
                        print("[Runner][WARN] Failed to spawn player:", e)
            except Exception:
                pass

        try:
            restore_black_box_yaml(magic_cfg_path, original_black_box, mc)
        except Exception as e:
            print("[Runner][WARN] Unexpected error while attempting to restore black_box in YAML:", e)

    print("[Runner] Runner completed successfully.")
    return 0

def parse_cli():
    p = argparse.ArgumentParser()
    p.add_argument("--run-training", action="store_true", help="Run in training runner mode (used by GUI).")
    p.add_argument("--magic_cfg", type=str, default=None, help="Path to MagicConfig YAML")
    p.add_argument("--run_cfg", type=str, default=None, help="Path to run config JSON")
    return p.parse_args()

def main():
    args = parse_cli()
    if args.run_training:
        if not args.magic_cfg or not args.run_cfg:
            print("runner mode requires --magic_cfg and --run_cfg")
            return 2
        try:
            rc = runner_main(args.magic_cfg, args.run_cfg)
            if isinstance(rc, int):
                sys.exit(rc)
            else:
                sys.exit(0)
        except Exception as e:
            import traceback
            traceback.print_exc()
            sys.exit(1)
    else:
        app = QApplication(sys.argv)
        w = MagicTrainerGUI()
        w.show()
        app.exec()

if __name__ == "__main__":
    main()
