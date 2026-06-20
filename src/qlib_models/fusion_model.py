from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from qlib.data.dataset.handler import DataHandlerLP
from qlib.log import get_module_logger
from qlib.model.base import Model
from qlib.model.utils import ConcatDataset
from qlib.data.dataset.weight import Reweighter
from qlib.utils import get_or_create_path


def parse_gpu_ids(GPU) -> list[int]:
    if GPU is None:
        return []
    if isinstance(GPU, str):
        text = GPU.strip()
        if text.lower() in {"", "none", "cpu", "-1"}:
            return []
        return [int(item.strip()) for item in text.split(",") if item.strip()]
    if isinstance(GPU, (list, tuple)):
        return [int(item) for item in GPU]
    gpu_id = int(GPU)
    return [] if gpu_id < 0 else [gpu_id]


class MultiSourceFusionNet(nn.Module):
    def __init__(
        self,
        seq_feature_dim: int,
        static_feature_dim: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        seq_encoder: str = "gru",
        nhead: int = 4,
    ):
        super().__init__()
        self.seq_feature_dim = seq_feature_dim
        self.static_feature_dim = static_feature_dim
        self.seq_encoder_type = seq_encoder.lower()

        if self.seq_encoder_type == "gru":
            self.seq_encoder = nn.GRU(
                input_size=seq_feature_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
            seq_out_dim = hidden_size
        elif self.seq_encoder_type == "transformer":
            self.input_proj = nn.Linear(seq_feature_dim, hidden_size)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=hidden_size * 4,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.seq_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.attn_pool = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))
            seq_out_dim = hidden_size
        else:
            raise ValueError(f"Unknown seq_encoder: {seq_encoder}")

        self.static_encoder = nn.Sequential(
            nn.Linear(static_feature_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
        )
        self.seq_norm = nn.LayerNorm(seq_out_dim)
        self.gate = nn.Sequential(nn.Linear(seq_out_dim + hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size), nn.Sigmoid())
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def encode_sequence(self, seq_x: torch.Tensor) -> torch.Tensor:
        if self.seq_encoder_type == "gru":
            _, hidden = self.seq_encoder(seq_x)
            return self.seq_norm(hidden[-1])

        z = self.input_proj(seq_x)
        z = self.seq_encoder(z)
        weights = torch.softmax(self.attn_pool(z).squeeze(-1), dim=1).unsqueeze(-1)
        return self.seq_norm((z * weights).sum(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_x = x[:, :, : self.seq_feature_dim]
        static_x = x[:, -1, self.seq_feature_dim : self.seq_feature_dim + self.static_feature_dim]
        seq_emb = self.encode_sequence(seq_x)
        static_emb = self.static_encoder(static_x)
        gate = self.gate(torch.cat([seq_emb, static_emb], dim=-1))
        fused = gate * seq_emb + (1.0 - gate) * static_emb
        return self.head(fused).squeeze(-1)


class MultiSourceFusionModel(Model):
    """Qlib Model wrapper for a sequence + static gated fusion network."""

    def __init__(
        self,
        seq_feature_dim=20,
        static_feature_dim=8,
        hidden_size=64,
        num_layers=2,
        dropout=0.1,
        seq_encoder="gru",
        nhead=4,
        n_epochs=30,
        lr=0.001,
        metric="loss",
        batch_size=4096,
        early_stop=5,
        loss="mse",
        optimizer="adam",
        n_jobs=4,
        prefetch_factor=2,
        GPU=0,
        seed=None,
        eval_train=False,
        init_checkpoint=None,
        finetune_mode="all",
        **kwargs,
    ):
        self.logger = get_module_logger("MultiSourceFusionModel")
        self.seq_feature_dim = int(seq_feature_dim)
        self.static_feature_dim = int(static_feature_dim)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout = float(dropout)
        self.seq_encoder = seq_encoder
        self.nhead = int(nhead)
        self.n_epochs = int(n_epochs)
        self.lr = float(lr)
        self.metric = metric
        self.batch_size = int(batch_size)
        self.early_stop = int(early_stop)
        self.loss = loss
        self.optimizer = optimizer.lower()
        self.n_jobs = int(n_jobs)
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.seed = seed
        self.eval_train = bool(eval_train)
        self.init_checkpoint = init_checkpoint
        self.finetune_mode = str(finetune_mode or "all").lower()
        requested_gpu_ids = parse_gpu_ids(GPU)
        available_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.gpu_ids = [gpu_id for gpu_id in requested_gpu_ids if 0 <= gpu_id < available_gpu_count]
        self.device = torch.device(f"cuda:{self.gpu_ids[0]}" if self.gpu_ids else "cpu")

        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.net = MultiSourceFusionNet(
            seq_feature_dim=self.seq_feature_dim,
            static_feature_dim=self.static_feature_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            seq_encoder=self.seq_encoder,
            nhead=self.nhead,
        ).to(self.device)
        if len(self.gpu_ids) > 1:
            self.net = nn.DataParallel(self.net, device_ids=self.gpu_ids, output_device=self.gpu_ids[0])
        if self.init_checkpoint:
            self._load_initial_checkpoint(self.init_checkpoint)
        self._apply_finetune_mode(self.finetune_mode)
        if self.optimizer == "adam":
            self.train_optimizer = optim.Adam(self._trainable_parameters(), lr=self.lr)
        elif self.optimizer == "adamw":
            self.train_optimizer = optim.AdamW(self._trainable_parameters(), lr=self.lr, weight_decay=1e-4)
        else:
            raise NotImplementedError(f"optimizer {optimizer} is not supported")
        self.fitted = False
        device_desc = str(self.device)
        if len(self.gpu_ids) > 1:
            device_desc = f"{self.device} DataParallel({self.gpu_ids})"
        self.logger.info(
            "Fusion model setting:\nseq_feature_dim=%s\nstatic_feature_dim=%s\nseq_encoder=%s\nhidden_size=%s\n"
            "num_layers=%s\nbatch_size=%s\nnum_workers=%s\nprefetch_factor=%s\ndevice=%s\neval_train=%s\n"
            "init_checkpoint=%s\nfinetune_mode=%s\ntrainable_params=%s",
            self.seq_feature_dim,
            self.static_feature_dim,
            self.seq_encoder,
            self.hidden_size,
            self.num_layers,
            self.batch_size,
            self.n_jobs,
            self.prefetch_factor,
            device_desc,
            self.eval_train,
            self.init_checkpoint,
            self.finetune_mode,
            sum(p.numel() for p in self.net.parameters() if p.requires_grad),
        )

    def _trainable_parameters(self):
        params = [p for p in self.net.parameters() if p.requires_grad]
        if not params:
            raise ValueError(f"No trainable parameters under finetune_mode={self.finetune_mode}.")
        return params

    def _base_model(self):
        return self.net.module if isinstance(self.net, nn.DataParallel) else self.net

    def _load_initial_checkpoint(self, checkpoint) -> None:
        path = Path(str(checkpoint)).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"init_checkpoint does not exist: {path}")

        state_dict = None
        try:
            payload = torch.load(path, map_location=self.device)
        except Exception:
            with path.open("rb") as fh:
                payload = pickle.load(fh)

        if isinstance(payload, dict):
            if "state_dict" in payload:
                state_dict = payload["state_dict"]
            elif all(isinstance(key, str) for key in payload.keys()):
                state_dict = payload
        if state_dict is None and hasattr(payload, "_model_state_dict"):
            state_dict = payload._model_state_dict()
        if state_dict is None and hasattr(payload, "net"):
            model = payload.net.module if isinstance(payload.net, nn.DataParallel) else payload.net
            state_dict = model.state_dict()
        if state_dict is None:
            raise ValueError(f"Unsupported init_checkpoint payload: {path}")

        self._load_model_state_dict(state_dict)
        self.logger.info("Loaded initial checkpoint from %s", path)

    def _apply_finetune_mode(self, mode: str) -> None:
        model = self._base_model()
        if mode in {"", "all", "full"}:
            for param in model.parameters():
                param.requires_grad = True
            return
        for param in model.parameters():
            param.requires_grad = False
        if mode == "head":
            modules = [model.head]
        elif mode in {"head_gate", "gate_head"}:
            modules = [model.gate, model.head]
        elif mode in {"static_head", "static"}:
            modules = [model.static_encoder, model.gate, model.head]
        else:
            raise ValueError("finetune_mode must be one of all/full/head/head_gate/static_head.")
        for module in modules:
            for param in module.parameters():
                param.requires_grad = True

    def _loader_kwargs(self, shuffle: bool, drop_last: bool) -> dict:
        kwargs = {
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "num_workers": self.n_jobs,
            "drop_last": drop_last,
            "pin_memory": self.device.type == "cuda",
        }
        if self.n_jobs > 0:
            kwargs["persistent_workers"] = True
            kwargs["prefetch_factor"] = self.prefetch_factor
        return kwargs

    def loss_fn(self, pred, label, weight=None):
        mask = torch.isfinite(label)
        if weight is None:
            weight = torch.ones_like(label)
        if self.loss == "mse":
            return torch.mean(weight[mask] * (pred[mask] - label[mask]) ** 2)
        raise ValueError(f"unknown loss `{self.loss}`")

    def metric_fn(self, pred, label):
        return -self.loss_fn(pred, label)

    def train_epoch(self, data_loader):
        self.net.train()
        for data, weight in data_loader:
            feature = data[:, :, 0:-1].to(self.device, non_blocking=True).float()
            label = data[:, -1, -1].to(self.device, non_blocking=True)
            weight = weight.to(self.device, non_blocking=True)
            pred = self.net(feature)
            loss = self.loss_fn(pred, label, weight)
            self.train_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.net.parameters(), 3.0)
            self.train_optimizer.step()

    def test_epoch(self, data_loader):
        self.net.eval()
        losses = []
        scores = []
        with torch.no_grad():
            for data, weight in data_loader:
                feature = data[:, :, 0:-1].to(self.device, non_blocking=True).float()
                label = data[:, -1, -1].to(self.device, non_blocking=True)
                weight = weight.to(self.device, non_blocking=True)
                pred = self.net(feature)
                loss = self.loss_fn(pred, label, weight)
                losses.append(loss.item())
                scores.append(self.metric_fn(pred, label).item())
        return float(np.mean(losses)), float(np.mean(scores))

    def fit(self, dataset, evals_result=dict(), save_path=None, reweighter=None):
        dl_train = dataset.prepare("train", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        dl_valid = dataset.prepare("valid", col_set=["feature", "label"], data_key=DataHandlerLP.DK_L)
        if dl_train.empty or dl_valid.empty:
            raise ValueError("Empty data from dataset, please check your dataset config.")
        dl_train.config(fillna_type="ffill+bfill")
        dl_valid.config(fillna_type="ffill+bfill")

        if reweighter is None:
            wl_train = np.ones(len(dl_train))
            wl_valid = np.ones(len(dl_valid))
        elif isinstance(reweighter, Reweighter):
            wl_train = reweighter.reweight(dl_train)
            wl_valid = reweighter.reweight(dl_valid)
        else:
            raise ValueError("Unsupported reweighter type.")

        train_loader = DataLoader(
            ConcatDataset(dl_train, wl_train),
            **self._loader_kwargs(shuffle=True, drop_last=True),
        )
        valid_loader = DataLoader(
            ConcatDataset(dl_valid, wl_valid),
            **self._loader_kwargs(shuffle=False, drop_last=True),
        )

        save_path = get_or_create_path(save_path)
        best_score = -np.inf
        best_epoch = 0
        best_param = copy.deepcopy(self._model_state_dict())
        stop_steps = 0
        evals_result["train"] = []
        evals_result["valid"] = []
        self.fitted = True

        for epoch in range(self.n_epochs):
            self.logger.info("Epoch%d:", epoch)
            self.logger.info("training...")
            self.train_epoch(train_loader)
            self.logger.info("evaluating...")
            train_score = np.nan
            if self.eval_train:
                _, train_score = self.test_epoch(train_loader)
            val_loss, val_score = self.test_epoch(valid_loader)
            self.logger.info("train %.6f, valid %.6f, valid_loss %.6f", train_score, val_score, val_loss)
            evals_result["train"].append(train_score)
            evals_result["valid"].append(val_score)

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                stop_steps = 0
                best_param = copy.deepcopy(self._model_state_dict())
            else:
                stop_steps += 1
                if stop_steps >= self.early_stop:
                    self.logger.info("early stop")
                    break

        self.logger.info("best score: %.6lf @ %d", best_score, best_epoch)
        self._load_model_state_dict(best_param)
        torch.save(best_param, save_path)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _model_state_dict(self):
        return self._base_model().state_dict()

    def _load_model_state_dict(self, state_dict):
        self._base_model().load_state_dict(state_dict)

    def predict(self, dataset):
        if not self.fitted:
            raise ValueError("model is not fitted yet!")
        dl_test = dataset.prepare("test", col_set=["feature", "label"], data_key=DataHandlerLP.DK_I)
        dl_test.config(fillna_type="ffill+bfill")
        test_loader = DataLoader(dl_test, **self._loader_kwargs(shuffle=False, drop_last=False))
        self.net.eval()
        preds = []
        with torch.no_grad():
            for data in test_loader:
                feature = data[:, :, 0:-1].to(self.device, non_blocking=True).float()
                pred = self.net(feature).detach().cpu().numpy()
                preds.append(pred)
        return pd.Series(np.concatenate(preds), index=dl_test.get_index())
