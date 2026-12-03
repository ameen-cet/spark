import torch
import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import LayerNorm
# from transformers import AutoTokenizer
from typing import List, Optional, Tuple
# from transformers import WavLMModel, RobertaModel
import numpy as np
import random

def compute_mask_indices(
    shape: Tuple[int, int],
    mask_prob: float,
    device: torch.device,
    padding_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    batch_size, sequence_length = shape
    mask = torch.zeros((batch_size, sequence_length), dtype=torch.bool, device=device)

    for batch_idx in range(batch_size):
        # target_masked_frames = int(sequence_length * mask_prob)  # Compute total frames to be masked
        masked_frames = 0  # Track masked frame count
        current_frame = 0
        while current_frame < sequence_length:
            if random.random() < mask_prob:  # Decide whether to mask this position
                mask_length = 8 if random.random() < 0.8 else 16 
                if current_frame + mask_length > sequence_length:
                    break  # Stop if we can't fit an 8 or 16-length mask
                mask[batch_idx, current_frame:current_frame + mask_length] = True
                masked_frames += mask_length  # Update masked frame count

                # Move forward exactly by `mask_length`
                current_frame += mask_length  
            else:
                current_frame += 8  # Skip forward in steps of 8

    return mask
    
def get_masked_indexes(mask_indices: torch.Tensor) -> list:
    masked_indexes = []
    for i in range(mask_indices.shape[0]):
        masked_indexes.append(torch.nonzero(mask_indices[i]).squeeze(1).tolist())
    return masked_indexes


def get_masked_frames_and_values(mask: torch.Tensor):
   
    batch_size, _ = mask.shape
    batch_masked_indices = []
    batch_values = []

    for batch_idx in range(batch_size):
        masked_indices = []
        values = []
        
        for frame_idx in range(0, mask.shape[1], 8):  # Check every 8th frame
            if mask[batch_idx, frame_idx]:  # If the frame is masked
                masked_indices.append(frame_idx)  # Store masked frame index
                
                start_value = frame_idx // 8  # Compute correct mapping
                value_set = [start_value + 50 * i for i in range(8)]
                values.extend(value_set)  # Flatten into a single list

        batch_masked_indices.append(masked_indices)
        batch_values.append(values)

    # Find max length to pad shorter batches
    max_indices_len = max(len(indices) for indices in batch_masked_indices)
    max_values_len = max(len(values) for values in batch_values)
    # Create padded tensors
    masked_indices_tensor = torch.full((batch_size, max_indices_len), -1, dtype=torch.int64)
    values_tensor = torch.full((batch_size, max_values_len), -1, dtype=torch.int64)

    for i, (indices, values) in enumerate(zip(batch_masked_indices, batch_values)):
        masked_indices_tensor[i, :len(indices)] = torch.tensor(indices, dtype=torch.int64)
        values_tensor[i, :len(values)] = torch.tensor(values, dtype=torch.int64)

    return masked_indices_tensor, values_tensor

class Metric:
    def __init__(self):
        self.steps = 0
        self.value = 0

    def update(self, value):
        self.steps += 1
        self.value += (value - self.value) / self.steps
        return self.value

    def reset(self):
        self.steps = 0
        self.value = 0


def save_checkpoint(
    checkpoint_dir,
    hubert,
    optimizer,
    scaler,
    step,
    loss,
    best,
    logger,
):
    state = {
        "hubert": hubert.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "loss": loss,
    }
    checkpoint_dir.mkdir(exist_ok=True, parents=True)
    checkpoint_path = checkpoint_dir / f"model-{step}.pt"
    torch.save(state, checkpoint_path)
    if best:
        best_path = checkpoint_dir / "model-best.pt"
        torch.save(state, best_path)
    logger.info(f"Saved checkpoint: {checkpoint_path.stem}")


def load_checkpoint(
    load_path,
    hubert,
    optimizer,
    scaler,
    rank,
    logger,
):
    logger.info(f"Loading checkpoint from {load_path}")
    checkpoint = torch.load(load_path, map_location={"cuda:0": f"cuda:{rank}"})
    hubert.load_state_dict(checkpoint["hubert"])
    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    step, loss = checkpoint.get("step", 0), checkpoint.get("loss", float("inf"))
    return step, loss
