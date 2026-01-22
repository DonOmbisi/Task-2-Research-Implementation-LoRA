import torch
import torch.nn as nn
from loralayer import LoRALinear

def main():
    # Define a standard linear layer
    in_features = 512
    out_features = 1024
    linear = nn.Linear(in_features, out_features)

    # Wrap with LoRA
    lora_linear = LoRALinear(linear, r=8, alpha=16)

    # Random input
    x = torch.randn(2, in_features)

    # Forward pass
    output = lora_linear(x)
    print(f"Output shape: {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in lora_linear.parameters())
    trainable_params = sum(p.numel() for p in lora_linear.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters (LoRA only): {trainable_params}")
    print(f"Efficiency gain: {100 * trainable_params / total_params:.2f}% trainable")

if __name__ == "__main__":
    main()
