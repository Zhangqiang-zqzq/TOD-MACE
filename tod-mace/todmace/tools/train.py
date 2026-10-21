###########################################################################################
# Training script
# Authors: Ilyes Batatia, Gregor Simm, David Kovacs
# This program is distributed under the MIT License (see MIT.md)
# Modified for Pure EDA Energy Prediction (Total System Energy strictly enforced)
###########################################################################################

import dataclasses
import logging
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.distributed
from torch.nn.parallel import DistributedDataParallel
from torch.optim import LBFGS
from torch.optim.swa_utils import SWALR, AveragedModel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch_ema import ExponentialMovingAverage
from torchmetrics import Metric

from todmace.cli.visualise_train import TrainingPlotter

from . import torch_geometric
from .checkpoint import CheckpointHandler, CheckpointState
from .torch_tools import to_numpy
from .utils import (
    MetricsLogger,
    compute_mae,
    compute_q95,
    compute_rel_mae,
    compute_rel_rmse,
    compute_rmse,
    filter_nonzero_weight,
)


@dataclasses.dataclass
class SWAContainer:
    model: AveragedModel
    scheduler: SWALR
    start: int
    loss_fn: torch.nn.Module

print(">>> Confirmation: Currently using the modified kcal/mol code (clean EDA Total Energy prediction version) <<<")


def valid_err_log(
        valid_loss,
        eval_metrics,
        logger,
        log_errors,
        epoch=None,
        valid_loader_name="Default",
):
    eval_metrics["mode"] = "eval"
    eval_metrics["epoch"] = epoch
    eval_metrics["head"] = valid_loader_name
    logger.log(eval_metrics)

    if epoch is None:
        inintial_phrase = "Initial"
    else:
        inintial_phrase = f"Epoch {epoch}"

    # 提取总体系误差指标
    rmse_e = eval_metrics.get("rmse_e", 0.0)
    mae_e = eval_metrics.get("mae_e", 0.0)
    min_err = eval_metrics.get("min_err", 0.0)
    max_err = eval_metrics.get("max_err", 0.0)

    # 强制所有日志打印总分子体系误差，剔除 per_atom 逻辑
    logging.info(
        f"{inintial_phrase}: head: {valid_loader_name}, loss={valid_loss:8.4f}, "
        f"RMSE_detaE={rmse_e:8.4f} kcal/mol, "
        f"MAE_detaE={mae_e:8.4f} kcal/mol, "
        f"Range_detaE=[{min_err:8.4f}, {max_err:8.4f}]"
    )


def _checkpoint_metric_value(
        checkpoint_metric: str,
        valid_loss: float,
        eval_metrics: Dict[str, Any],
) -> float:
    if checkpoint_metric == "loss":
        return float(valid_loss)
    if checkpoint_metric == "rmse_detae":
        rmse = eval_metrics.get("rmse_e", None)
        if rmse is None:
            raise RuntimeError(
                "Cannot select a checkpoint by RMSE_detaE because validation "
                "did not produce the 'rmse_e' metric. Check the energy target "
                "and energy weights in the validation data."
            )
        return float(rmse)
    raise ValueError(f"Unknown checkpoint metric: {checkpoint_metric}")


def train(
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        train_loader: DataLoader,
        valid_loaders: Dict[str, DataLoader],
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.ExponentialLR,
        start_epoch: int,
        max_num_epochs: int,
        patience: int,
        checkpoint_metric: str,
        checkpoint_handler: CheckpointHandler,
        logger: MetricsLogger,
        eval_interval: int,
        output_args: Dict[str, bool],
        device: torch.device,
        log_errors: str,
        swa: Optional[SWAContainer] = None,
        ema: Optional[ExponentialMovingAverage] = None,
        max_grad_norm: Optional[float] = 10.0,
        log_wandb: bool = False,
        distributed: bool = False,
        save_all_checkpoints: bool = False,
        plotter: TrainingPlotter = None,
        distributed_model: Optional[DistributedDataParallel] = None,
        train_sampler: Optional[DistributedSampler] = None,
        rank: Optional[int] = 0,
):
    best_checkpoint_metric = np.inf
    valid_loss = np.inf
    patience_counter = 0
    swa_start = True
    keep_last = False
    if log_wandb:
        import wandb

    if max_grad_norm is not None:
        logging.info(f"Using gradient clipping with tolerance={max_grad_norm:.3f}")

    logging.info("")
    logging.info("===========TRAINING===========")
    logging.info("Started training, reporting errors on validation set")
    logging.info("Loss metrics on validation set")
    epoch = start_epoch

    # log validation loss before _any_ training
    for valid_loader_name, valid_loader in valid_loaders.items():
        valid_loss_head, eval_metrics = evaluate(
            model=model,
            loss_fn=loss_fn,
            data_loader=valid_loader,
            output_args=output_args,
            device=device,
        )
        valid_err_log(
            valid_loss_head, eval_metrics, logger, log_errors, None, valid_loader_name
        )
    valid_loss = valid_loss_head
    current_checkpoint_metric = _checkpoint_metric_value(
        checkpoint_metric, valid_loss_head, eval_metrics
    )
    metric_label = "validation loss" if checkpoint_metric == "loss" else "RMSE_detaE"
    logging.info(
        "Selecting the best checkpoint by minimum %s (initial value: %.6f)",
        metric_label,
        current_checkpoint_metric,
    )

    exit_now = torch.zeros(1, device=device) if distributed else None
    while epoch < max_num_epochs:
        if swa is None or epoch < swa.start:
            if epoch > start_epoch:
                lr_scheduler.step(
                    metrics=valid_loss
                )
        else:
            if swa_start:
                logging.info("Changing loss based on Stage Two Weights")
                best_checkpoint_metric = np.inf
                swa_start = False
                keep_last = True
            loss_fn = swa.loss_fn
            swa.model.update_parameters(model)
            if epoch > start_epoch:
                swa.scheduler.step()

        if distributed:
            train_sampler.set_epoch(epoch)
        if "ScheduleFree" in type(optimizer).__name__:
            optimizer.train()

        train_one_epoch(
            model=model,
            loss_fn=loss_fn,
            data_loader=train_loader,
            optimizer=optimizer,
            epoch=epoch,
            output_args=output_args,
            max_grad_norm=max_grad_norm,
            ema=ema,
            logger=logger,
            device=device,
            distributed=distributed,
            distributed_model=distributed_model,
            rank=rank,
        )
        if distributed:
            torch.distributed.barrier()

        # Validate
        if epoch % eval_interval == 0:
            model_to_evaluate = (
                model if distributed_model is None else distributed_model
            )
            param_context = (
                ema.average_parameters() if ema is not None else nullcontext()
            )
            if "ScheduleFree" in type(optimizer).__name__:
                optimizer.eval()
            with param_context:
                wandb_log_dict = {}
                for valid_loader_name, valid_loader in valid_loaders.items():
                    valid_loss_head, eval_metrics = evaluate(
                        model=model_to_evaluate,
                        loss_fn=loss_fn,
                        data_loader=valid_loader,
                        output_args=output_args,
                        device=device,
                    )
                    if rank == 0:
                        valid_err_log(
                            valid_loss_head,
                            eval_metrics,
                            logger,
                            log_errors,
                            epoch,
                            valid_loader_name,
                        )

                        try:
                            base_model = model_to_evaluate.module if hasattr(model_to_evaluate,
                                                                             'module') else model_to_evaluate

                            phys_weight = base_model.node_embedding.phys_residual[-1].weight
                            weight_norm = torch.norm(phys_weight, p=2).item()

                            logging.info(f" [Epoch {epoch}] Phys_Branch_Norm (L2): {weight_norm:.6f}")

                            if log_wandb:
                                import wandb
                                wandb.log({"Phys_Branch_Norm": weight_norm, "epoch": epoch}, commit=False)

                        except Exception as e:
                            logging.debug(
                                f"Failed to detect physics weights (possibly due to model structure path mismatch): {e}")
                        # ==========================================
                        if log_wandb:
                            wandb_log_dict[valid_loader_name] = {
                                "epoch": epoch,
                                "valid_loss": valid_loss_head,
                                "valid_rmse_e": eval_metrics[
                                    "rmse_e"
                                ],
                            }
                valid_loss = valid_loss_head
                current_checkpoint_metric = _checkpoint_metric_value(
                    checkpoint_metric, valid_loss_head, eval_metrics
                )
            if log_wandb:
                wandb.log(wandb_log_dict)
            if rank == 0:
                if current_checkpoint_metric >= best_checkpoint_metric:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if swa is not None and epoch < swa.start:
                            logging.info(
                                f"Stopping optimization after {patience_counter} epochs without improvement and starting Stage Two"
                            )
                            epoch = swa.start
                        else:
                            logging.info(
                                f"Stopping optimization after {patience_counter} epochs without improvement"
                            )
                            if exit_now is not None:
                                exit_now.fill_(1)
                    if save_all_checkpoints:
                        param_context = (
                            ema.average_parameters()
                            if ema is not None
                            else nullcontext()
                        )
                        with param_context:
                            checkpoint_handler.save(
                                state=CheckpointState(model, optimizer, lr_scheduler),
                                epochs=epoch,
                                keep_last=True,
                            )
                else:
                    best_checkpoint_metric = current_checkpoint_metric
                    patience_counter = 0
                    logging.info(
                        "New best checkpoint: %s=%.6f at epoch %d",
                        metric_label,
                        best_checkpoint_metric,
                        epoch,
                    )
                    param_context = (
                        ema.average_parameters() if ema is not None else nullcontext()
                    )
                    with param_context:
                        checkpoint_handler.save(
                            state=CheckpointState(model, optimizer, lr_scheduler),
                            epochs=epoch,
                            keep_last=keep_last,
                        )
                        keep_last = False or save_all_checkpoints
        if distributed:
            torch.distributed.barrier()
        if exit_now is not None:
            torch.distributed.broadcast(exit_now, src=0)
            if exit_now == 1:
                break

        epoch += 1

    logging.info("Training complete")


def train_one_epoch(
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        data_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        output_args: Dict[str, bool],
        max_grad_norm: Optional[float],
        ema: Optional[ExponentialMovingAverage],
        logger: MetricsLogger,
        device: torch.device,
        distributed: bool,
        distributed_model: Optional[DistributedDataParallel] = None,
        rank: Optional[int] = 0,
) -> None:
    model_to_train = model if distributed_model is None else distributed_model
    model_to_train.train()

    if isinstance(optimizer, LBFGS):
        _, opt_metrics = take_step_lbfgs(
            model=model_to_train,
            loss_fn=loss_fn,
            data_loader=data_loader,
            optimizer=optimizer,
            ema=ema,
            output_args=output_args,
            max_grad_norm=max_grad_norm,
            device=device,
            distributed=distributed,
            rank=rank,
        )
        opt_metrics["mode"] = "opt"
        opt_metrics["epoch"] = epoch
        if rank == 0:
            logger.log(opt_metrics)
    else:
        for batch in data_loader:
            _, opt_metrics = take_step(
                model=model_to_train,
                loss_fn=loss_fn,
                batch=batch,
                optimizer=optimizer,
                ema=ema,
                output_args=output_args,
                max_grad_norm=max_grad_norm,
                device=device,
            )
            opt_metrics["mode"] = "opt"
            opt_metrics["epoch"] = epoch
            if rank == 0:
                logger.log(opt_metrics)


def take_step(
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        batch: torch_geometric.batch.Batch,
        optimizer: torch.optim.Optimizer,
        ema: Optional[ExponentialMovingAverage],
        output_args: Dict[str, bool],
        max_grad_norm: Optional[float],
        device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    start_time = time.time()
    batch = batch.to(device, non_blocking=(device.type == "cuda"))
    batch_dict = batch.to_dict()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        output = model(
            batch_dict,
            training=True,
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
        )
        loss = loss_fn(pred=output, ref=batch)
        loss.backward()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        return loss

    loss = closure()
    optimizer.step()

    if ema is not None:
        ema.update()

    loss_dict = {
        "loss": to_numpy(loss),
        "time": time.time() - start_time,
    }

    return loss, loss_dict


def take_step_lbfgs(
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        data_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        ema: Optional[ExponentialMovingAverage],
        output_args: Dict[str, bool],
        max_grad_norm: Optional[float],
        device: torch.device,
        distributed: bool,
        rank: int,
) -> Tuple[float, Dict[str, Any]]:
    start_time = time.time()
    logging.debug(
        f"Max Allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.2f} MB"
    )

    total_sample_count = 0
    for batch in data_loader:
        total_sample_count += batch.num_graphs

    if distributed:
        global_sample_count = torch.tensor(total_sample_count, device=device)
        torch.distributed.all_reduce(
            global_sample_count, op=torch.distributed.ReduceOp.SUM
        )
        total_sample_count = global_sample_count.item()

    signal = torch.zeros(1, device=device) if distributed else None

    def closure():
        if distributed:
            if rank == 0:
                signal.fill_(1)
                torch.distributed.broadcast(signal, src=0)

            for param in model.parameters():
                torch.distributed.broadcast(param.data, src=0)

        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)

        for batch in data_loader:
            batch = batch.to(device)
            batch_dict = batch.to_dict()
            output = model(
                batch_dict,
                training=True,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )
            batch_loss = loss_fn(pred=output, ref=batch)
            batch_loss = batch_loss * (batch.num_graphs / total_sample_count)

            batch_loss.backward()
            total_loss += batch_loss

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        if distributed:
            torch.distributed.all_reduce(total_loss, op=torch.distributed.ReduceOp.SUM)
        return total_loss

    if distributed:
        if rank == 0:
            loss = optimizer.step(closure)
            signal.fill_(0)
            torch.distributed.broadcast(signal, src=0)
        else:
            while True:
                torch.distributed.broadcast(signal, src=0)
                if signal.item() == 0:
                    break
                if signal.item() == 1:
                    loss = closure()

        for param in model.parameters():
            torch.distributed.broadcast(param.data, src=0)
    else:
        loss = optimizer.step(closure)

    if ema is not None:
        ema.update()

    loss_dict = {
        "loss": to_numpy(loss),
        "time": time.time() - start_time,
    }

    return loss, loss_dict


@contextmanager
def preserve_grad_state(model):
    requires_grad_backup = {param: param.requires_grad for param in model.parameters()}
    try:
        for param in model.parameters():
            param.requires_grad = False
        yield
    finally:
        for param, requires_grad in requires_grad_backup.items():
            param.requires_grad = requires_grad


def evaluate(
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        data_loader: DataLoader,
        output_args: Dict[str, bool],
        device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    metrics = MACELoss(loss_fn=loss_fn).to(device)

    start_time = time.time()
    was_training = model.training
    model.eval()

    with preserve_grad_state(model), torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device, non_blocking=(device.type == "cuda"))
            batch_dict = batch.to_dict()
            output = model(
                batch_dict,
                training=False,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )
            avg_loss, aux = metrics(batch, output)
    model.train(was_training)
    avg_loss, aux = metrics.compute()
    aux["time"] = time.time() - start_time
    metrics.reset()

    return avg_loss, aux


class MACELoss(Metric):
    def __init__(self, loss_fn: torch.nn.Module):
        super().__init__()
        self.loss_fn = loss_fn
        self.add_state("total_loss", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("num_data", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("E_computed", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("delta_es", default=[], dist_reduce_fx="cat")

    def update(self, batch, output):
        loss = self.loss_fn(pred=output, ref=batch)
        self.total_loss += loss * batch.num_graphs
        self.num_data += batch.num_graphs

        if output.get("energy") is not None and batch.energy is not None:
            # 只计算总分子体系能量残差
            # Signed residual convention: reference - prediction.  RMSE/MAE
            # are insensitive to the sign, but Range_detaE is not.
            self.delta_es.append(batch.energy - output["energy"])
            self.E_computed += filter_nonzero_weight(
                batch, self.delta_es, batch.weight, batch.energy_weight
            )

    def convert(self, delta: Union[torch.Tensor, List[torch.Tensor]]) -> np.ndarray:
        if isinstance(delta, list):
            if len(delta) == 0:
                return np.array([])
            delta = torch.cat(delta)
        return to_numpy(delta)

    def compute(self):
        class NoneMultiply:
            def __mul__(self, other):
                return NoneMultiply()

            def __rmul__(self, other):
                return NoneMultiply()

            def __imul__(self, other):
                return NoneMultiply()

            def __format__(self, format_spec):
                return str(None)

        aux = defaultdict(NoneMultiply)
        aux["loss"] = to_numpy(self.total_loss / self.num_data).item()

        if self.E_computed:
            delta_es = self.convert(self.delta_es)

            # 只返回体系总体能量误差指标
            aux["mae_e"] = compute_mae(delta_es)
            aux["rmse_e"] = compute_rmse(delta_es)
            aux["min_err"] = np.min(delta_es) if len(delta_es) > 0 else 0.0
            aux["max_err"] = np.max(delta_es) if len(delta_es) > 0 else 0.0

        return aux["loss"], aux
