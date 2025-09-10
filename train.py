import math
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, open_dict

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.utilities.model_summary import summarize

from strhub.data.module import SceneTextDataModule
from strhub.models.base import BaseSystem
from strhub.models.utils import get_pretrained_weights


# Copied from OneCycleLR
def _annealing_cos(start, end, pct):
    'Cosine anneal from `start` to `end` as pct goes from 0.0 to 1.0.'
    cos_out = math.cos(math.pi * pct) + 1
    return end + (start - end) / 2.0 * cos_out


def get_swa_lr_factor(warmup_pct, swa_epoch_start, div_factor=25, final_div_factor=1e4) -> float:
    """Get the SWA LR factor for the given `swa_epoch_start`. Assumes OneCycleLR Scheduler."""
    total_steps = 1000  # Can be anything. We use 1000 for convenience.
    start_step = int(total_steps * warmup_pct) - 1
    end_step = total_steps - 1
    step_num = int(total_steps * swa_epoch_start) - 1
    pct = (step_num - start_step) / (end_step - start_step)
    return _annealing_cos(1, 1 / (div_factor * final_div_factor), pct)


@hydra.main(config_path='configs', config_name='main', version_base='1.2')
def main(config: DictConfig):
    trainer_strategy = 'auto'
    with open_dict(config):
        # Resolve absolute path to data.root_dir
        config.data.root_dir = hydra.utils.to_absolute_path(config.data.root_dir)
        # Special handling for GPU-affected config
        gpu = config.trainer.get('accelerator') == 'gpu'
        devices = config.trainer.get('devices', 0)
        if gpu:
            # Use mixed-precision training
            config.trainer.precision = 'bf16-mixed' if torch.get_autocast_gpu_dtype() is torch.bfloat16 else '16-mixed'
        if gpu and devices > 1:
            # Use DDP with optimizations
            trainer_strategy = DDPStrategy(find_unused_parameters=False, gradient_as_bucket_view=True)
            # Scale steps-based config
            config.trainer.val_check_interval //= devices
            if config.trainer.get('max_steps', -1) > 0:
                config.trainer.max_steps //= devices

    # Special handling for PLMDecoder
    if config.model.get('perm_mirrored', False):
        assert config.model.perm_num % 2 == 0, 'perm_num should be even if perm_mirrored = True'

    # Initialize model (all parameters are randomly initialized)
    model: BaseSystem = hydra.utils.instantiate(config.model)
    print("Model initialized with random weights.")

    # Load stage-specific checkpoint
    train_stage = config.model.get('train_stage', 'stage1')
    checkpoint_path = None
    if train_stage == 'stage1':
        print("Stage1: No checkpoint loaded, using randomly initialized parameters.")
    
    elif train_stage == 'stage2' and config.get('stage1_ckpt_path') is not None:#是'stage2'且配置文件中指定了stage1的模型检查点路径
        checkpoint_path = config.stage1_ckpt_path
        print(f"Stage2: Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)#weights_only=True只加载权重而不加载其他检查点信息
        model_dict = model.state_dict()#获取当前模型（stage2模型）的状态字典（包含所有参数）
        pretrained_dict = checkpoint['state_dict']#从加载的检查点中获取'state_dict'（包含stage1模型的所有参数）
        # Load all matching parameters, unmatched parameters keep random initialization
        missing_keys = [k for k in model_dict.keys() if k not in pretrained_dict]#找出当前模型存在但stage1检查点中不存在的参数名（这些参数将保持随机初始化）
        unexpected_keys = [k for k in pretrained_dict.keys() if k not in model_dict]#找出stage1检查点中存在但当前模型不需要的参数名（这些参数将被忽略）
        model_dict.update({k: v for k, v in pretrained_dict.items() if k in model_dict})#用stage1的参数更新当前模型的参数字典，只更新两者共有的参数
        model.load_state_dict(model_dict, strict=False)#将更新后的参数字典加载到模型中，strict=False表示允许部分加载（不强制要求完全匹配）
        print(f"Stage2 checkpoint loaded: {len(pretrained_dict)} parameters loaded, "
              f"{len(missing_keys)} parameters kept random initialization.")#打印加载统计信息：加载的参数总数和保持随机初始化的参数数量
        print(f"Missing keys: {missing_keys}")#打印未加载的参数名（保持随机初始化的参数）
        print(f"Unexpected keys: {unexpected_keys}")#打印检查点中多余的参数名（未被使用的参数）
    
    elif train_stage == 'stage3' and config.get('stage2_ckpt_path') is not None:
        checkpoint_path = config.stage2_ckpt_path
        print(f"Stage3: Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model_dict = model.state_dict()
        pretrained_dict = checkpoint['state_dict']
        # Load all matching parameters, unmatched parameters keep random initialization
        missing_keys = [k for k in model_dict.keys() if k not in pretrained_dict]
        unexpected_keys = [k for k in pretrained_dict.keys() if k not in model_dict]
        model_dict.update({k: v for k, v in pretrained_dict.items() if k in model_dict})
        model.load_state_dict(model_dict, strict=False)
        print(f"Stage3 checkpoint loaded: {len(pretrained_dict)} parameters loaded, "
              f"{len(missing_keys)} parameters kept random initialization.")
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
    
    elif config.ckpt_path is not None:
        print(f"Loading checkpoint from {config.ckpt_path}")
        checkpoint = torch.load(config.ckpt_path, map_location='cpu', weights_only=True)
        model_dict = model.state_dict()
        pretrained_dict = checkpoint['state_dict']
        missing_keys = [k for k in model_dict.keys() if k not in pretrained_dict]
        unexpected_keys = [k for k in pretrained_dict.keys() if k not in model_dict]
        model_dict.update({k: v for k, v in pretrained_dict.items() if k in model_dict})
        model.load_state_dict(model_dict, strict=False)
        print(f"Checkpoint loaded: {len(pretrained_dict)} parameters loaded, "
              f"{len(missing_keys)} parameters kept random initialization.")
        print(f"Missing keys: {missing_keys}")
        print(f"Unexpected keys: {unexpected_keys}")
    
    elif config.pretrained is not None:
        print(f"Loading pretrained weights from {config.pretrained}")
        m = model.model if config.model._target_.endswith('VS2DF') else model
        m.load_state_dict(get_pretrained_weights(config.pretrained), strict=False)
        print("Pretrained weights loaded successfully.")

    # Print model summary
    print(summarize(model, max_depth=2))

    datamodule: SceneTextDataModule = hydra.utils.instantiate(config.data)

    checkpoint = ModelCheckpoint(
        monitor='val_accuracy',
        mode='max',
        save_top_k=3,
        save_last=True,
        filename='{epoch}-{step}-{val_accuracy:.4f}-{val_NED:.4f}',
    )
    cwd = (
        HydraConfig.get().runtime.output_dir
        if config.ckpt_path is None
        else str(Path(config.ckpt_path).parents[1].absolute())
    )
    trainer: Trainer = hydra.utils.instantiate(
        config.trainer,
        logger=TensorBoardLogger(cwd, '', '.'),
        strategy=trainer_strategy,
        enable_model_summary=False,
        callbacks=[checkpoint],
    )

    # Save checkpoint with all parameters
    trainer.fit(model, datamodule=datamodule, ckpt_path=config.ckpt_path)
    if trainer.global_rank == 0:
        last_checkpoint = checkpoint.last_model_path
        if last_checkpoint:
            print(f"Saved checkpoint at {last_checkpoint} with {len(model.state_dict())} parameters.")


if __name__ == '__main__':
    main()
