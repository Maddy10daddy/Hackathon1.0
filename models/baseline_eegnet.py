"""
Baseline EEGNet architecture for motor imagery classification.
Traditional neural network without dendritic optimization.

Reference:
    Lawhern et al. (2018). EEGNet: A Compact Convolutional Network for EEG-based
    Brain-Computer Interfaces. Journal of Neural Engineering.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EEGNet_Baseline(nn.Module):
    """
    Traditional EEGNet architecture without dendritic optimization.
    
    This is the baseline model that we'll compare against the dendritic version.
    """
    
    def __init__(
        self,
        num_channels=64,
        num_classes=4,
        sampling_rate=160,
        dropout_rate=0.5,
        kernel_length=64,
        F1=8,
        D=2,
        F2=16,
        norm_rate=0.25
    ):
        """
        Args:
            num_channels: Number of EEG channels
            num_classes: Number of output classes
            sampling_rate: Sampling rate of the data
            dropout_rate: Dropout probability
            kernel_length: Length of temporal convolution
            F1: Number of temporal filters
            D: Depth multiplier (number of spatial filters per temporal filter)
            F2: Number of pointwise filters
            norm_rate: Max norm constraint for Dense layer
        """
        super(EEGNet_Baseline, self).__init__()
        
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.kernel_length = kernel_length
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.norm_rate = norm_rate
        
        # Block 1: Temporal convolution
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding='same', bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)
        
        # Block 1: Depthwise spatial convolution
        self.depthwise = nn.Conv2d(
            F1, F1 * D, (num_channels, 1),
            groups=F1, bias=False
        )
        self.batchnorm2 = nn.BatchNorm2d(F1 * D)
        self.activation1 = nn.ELU()
        self.avgpool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Block 2: Separable convolution
        self.separable_conv = nn.Conv2d(
            F1 * D, F2, (1, 16),
            padding='same', bias=False
        )
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.activation2 = nn.ELU()
        self.avgpool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Classification head
        # Output size depends on input size, we'll calculate it dynamically
        self.flatten = nn.Flatten()
        
        # Classifier will be initialized in first forward pass
        self.classifier = None
        self._classifier_initialized = False
        
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, num_timepoints)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Add singleton dimension for Conv2d
        # Shape: (batch, 1, channels, timepoints)
        if len(x.shape) == 3:
            x = x.unsqueeze(1)
        
        # Block 1: Temporal convolution
        x = self.conv1(x)
        x = self.batchnorm1(x)
        
        # Block 1: Depthwise spatial convolution
        x = self.depthwise(x)
        x = self.batchnorm2(x)
        x = self.activation1(x)
        x = self.avgpool1(x)
        x = self.dropout1(x)
        
        # Block 2: Separable convolution
        x = self.separable_conv(x)
        x = self.batchnorm3(x)
        x = self.activation2(x)
        x = self.avgpool2(x)
        x = self.dropout2(x)
        
        # Flatten
        x = self.flatten(x)
        
        # Initialize classifier on first forward pass
        if not self._classifier_initialized:
            self.classifier = nn.Linear(x.shape[1], self.num_classes)
            if x.is_cuda:
                self.classifier = self.classifier.cuda()
            self._classifier_initialized = True
        
        # Classification
        x = self.classifier(x)
        
        return x
    
    def count_parameters(self):
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size(self):
        """Get model size in MB."""
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in self.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_mb = (param_size + buffer_size) / 1024**2
        return size_mb

def create_baseline_model(config):
    """
    Create baseline EEGNet model from config.
    
    Args:
        config: Dictionary with model configuration
    
    Returns:
        model: EEGNet_Baseline instance
    """
    model = EEGNet_Baseline(
        num_channels=config.get('num_channels', 64),
        num_classes=config.get('num_classes', 4),
        sampling_rate=config.get('sampling_rate', 160),
        dropout_rate=config.get('dropout_rate', 0.5),
        kernel_length=config.get('kernel_length', 64),
        F1=config.get('F1', 8),
        D=config.get('D', 2),
        F2=config.get('F2', 16),
        norm_rate=config.get('norm_rate', 0.25)
    )
    
    return model

if __name__ == '__main__':
    # Test model
    print("Testing EEGNet Baseline Model")
    print("="*50)
    
    model = EEGNet_Baseline(
        num_channels=64,
        num_classes=4,
        sampling_rate=160
    )
    
    # Test forward pass
    batch_size = 8
    num_channels = 64
    num_timepoints = 480  # 3 seconds at 160 Hz
    
    x = torch.randn(batch_size, num_channels, num_timepoints)
    print(f"\nInput shape: {x.shape}")
    
    output = model(x)
    print(f"Output shape: {output.shape}")
    
    # Model statistics
    print(f"\n📊 Model Statistics:")
    print(f"   Parameters: {model.count_parameters():,}")
    print(f"   Model size: {model.get_model_size():.2f} MB")
    
    # Print architecture
    print(f"\n🏗️  Architecture:")
    print(model)
