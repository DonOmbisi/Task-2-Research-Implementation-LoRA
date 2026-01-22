import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    """
    LoRA: Low-Rank Adaptation for nn.Linear layers.
    Freezes original weights and adds trainable low-rank matrices A and B.
    """
    def __init__(self, linear_layer: nn.Linear, r: int = 4, alpha: float = 1.0):
        """
        Args:
            linear_layer: The original nn.Linear layer to wrap.
            r: Rank of LoRA (smaller -> fewer parameters).
            alpha: Scaling factor for LoRA update.
        """
        super().__init__()
        self.linear = linear_layer
        self.r = r
        self.alpha = alpha

        # Freeze original linear layer
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        # LoRA matrices
        self.A = nn.Parameter(torch.randn(r, self.linear.in_features) * 0.01)  # Small random init
        self.B = nn.Parameter(torch.zeros(self.linear.out_features, r))       # Initialize to zeros

        # Scaling factor
        self.scaling = self.alpha / r

    def forward(self, x):
        # Original linear output
        original = self.linear(x)

        # LoRA update: x @ A.T @ B.T
        lora_update = (x @ self.A.T) @ self.B.T
        return original + self.scaling * lora_update
