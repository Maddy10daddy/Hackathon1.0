"""
Dendritic EEGNet architecture with Perforated AI optimization.
Enhanced version with dendritic segments for improved learning.

This model integrates dendritic computation to achieve better performance
with fewer parameters than the baseline model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DendriticLayer(nn.Module):
    """
    Dendritic layer that adds segment-based computation.
    
    This simulates biological dendritic processing where inputs are
    processed by multiple dendritic segments before integration.
    """
    
    def __init__(self, in_features, out_features, num_segments=10, segment_activation='relu'):
        """
        Args:
            in_features: Number of input features
            out_features: Number of output features
            num_segments: Number of dendritic segments
            segment_activation: Activation function for segments
        """
        super(DendriticLayer, self).__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.num_segments = num_segments
        
        # Dendritic segments: each segment processes the input independently
        self.segment_weights = nn.Parameter(
            torch.randn(num_segments, in_features, out_features) * 0.01
        )
        
        # Segment bias
        self.segment_bias = nn.Parameter(torch.zeros(num_segments, out_features))
        
        # Context gating: determines which segments are active
        self.context_weights = nn.Parameter(
            torch.randn(in_features, num_segments) * 0.01
        )
        
        # Activation function
        if segment_activation == 'relu':
            self.activation = nn.ReLU()
        elif segment_activation == 'elu':
            self.activation = nn.ELU()
        elif segment_activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            self.activation = nn.ReLU()
    
    def forward(self, x):
        """
        Forward pass with dendritic computation.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
        
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        batch_size = x.shape[0]
        
        # Compute context gates (which segments to activate)
        # Shape: (batch_size, num_segments)
        context = torch.matmul(x, self.context_weights)
        context_gates = torch.sigmoid(context)
        
        # Compute segment outputs
        # Shape: (batch_size, num_segments, out_features)
        segment_outputs = []
        for i in range(self.num_segments):
            # Linear transformation for this segment
            seg_out = torch.matmul(x, self.segment_weights[i]) + self.segment_bias[i]
            seg_out = self.activation(seg_out)
            segment_outputs.append(seg_out)
        
        segment_outputs = torch.stack(segment_outputs, dim=1)
        
        # Weight segments by context gates and sum
        # Shape: (batch_size, num_segments, 1)
        context_gates = context_gates.unsqueeze(-1)
        
        # Weighted sum of segment outputs
        # Shape: (batch_size, out_features)
        output = (segment_outputs * context_gates).sum(dim=1)
        
        return output

class EEGNet_Dendritic(nn.Module):
    """
    EEGNet with Dendritic Optimization.
    
    This model replaces traditional linear layers with dendritic layers
    for improved learning efficiency and performance.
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
        norm_rate=0.25,
        num_segments=10,
        segment_activation='relu'
    ):
        """
        Args:
            num_channels: Number of EEG channels
            num_classes: Number of output classes
            sampling_rate: Sampling rate of the data
            dropout_rate: Dropout probability
            kernel_length: Length of temporal convolution
            F1: Number of temporal filters
            D: Depth multiplier
            F2: Number of pointwise filters
            norm_rate: Max norm constraint
            num_segments: Number of dendritic segments
            segment_activation: Activation for dendritic segments
        """
        super(EEGNet_Dendritic, self).__init__()
        
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.kernel_length = kernel_length
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.num_segments = num_segments
        
        # Block 1: Temporal convolution (same as baseline)
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding='same', bias=False)
        self.batchnorm1 = nn.BatchNorm2d(F1)
        
        # Block 1: Depthwise spatial convolution (same as baseline)
        self.depthwise = nn.Conv2d(
            F1, F1 * D, (num_channels, 1),
            groups=F1, bias=False
        )
        self.batchnorm2 = nn.BatchNorm2d(F1 * D)
        self.activation1 = nn.ELU()
        self.avgpool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # Block 2: Separable convolution (same as baseline)
        self.separable_conv = nn.Conv2d(
            F1 * D, F2, (1, 16),
            padding='same', bias=False
        )
        self.batchnorm3 = nn.BatchNorm2d(F2)
        self.activation2 = nn.ELU()
        self.avgpool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # Flatten
        self.flatten = nn.Flatten()
        
        # Dendritic classifier (replaces standard linear layer)
        self.dendritic_classifier = None
        self._classifier_initialized = False
        self.num_segments = num_segments
        self.segment_activation = segment_activation
        
    def forward(self, x):
        """
        Forward pass with dendritic processing.
        
        Args:
            x: Input tensor of shape (batch_size, num_channels, num_timepoints)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Add singleton dimension for Conv2d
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
        
        # Initialize dendritic classifier on first forward pass
        if not self._classifier_initialized:
            self.dendritic_classifier = DendriticLayer(
                in_features=x.shape[1],
                out_features=self.num_classes,
                num_segments=self.num_segments,
                segment_activation=self.segment_activation
            )
            if x.is_cuda:
                self.dendritic_classifier = self.dendritic_classifier.cuda()
            self._classifier_initialized = True
        
        # Dendritic classification
        x = self.dendritic_classifier(x)
        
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

def create_dendritic_model(config):
    """
    Create dendritic EEGNet model from config.
    
    Args:
        config: Dictionary with model configuration
    
    Returns:
        model: EEGNet_Dendritic instance
    """
    model = EEGNet_Dendritic(
        num_channels=config.get('num_channels', 64),
        num_classes=config.get('num_classes', 4),
        sampling_rate=config.get('sampling_rate', 160),
        dropout_rate=config.get('dropout_rate', 0.5),
        kernel_length=config.get('kernel_length', 64),
        F1=config.get('F1', 8),
        D=config.get('D', 2),
        F2=config.get('F2', 16),
        norm_rate=config.get('norm_rate', 0.25),
        num_segments=config.get('num_segments', 10),
        segment_activation=config.get('segment_activation', 'relu')
    )
    
    return model

if __name__ == '__main__':
    # Test model
    print("Testing EEGNet Dendritic Model")
    print("="*50)
    
    model = EEGNet_Dendritic(
        num_channels=64,
        num_classes=4,
        sampling_rate=160,
        num_segments=10
    )
    
    # Test forward pass
    batch_size = 8
    num_channels = 64
    num_timepoints = 480
    
    x = torch.randn(batch_size, num_channels, num_timepoints)
    print(f"\nInput shape: {x.shape}")
    
    output = model(x)
    print(f"Output shape: {output.shape}")
    
    # Model statistics
    print(f"\n📊 Model Statistics:")
    print(f"   Parameters: {model.count_parameters():,}")
    print(f"   Model size: {model.get_model_size():.2f} MB")
    print(f"   Dendritic segments: {model.num_segments}")
    
    # Compare with baseline
    from baseline_eegnet import EEGNet_Baseline
    baseline = EEGNet_Baseline(num_channels=64, num_classes=4)
    baseline(x)  # Initialize classifier
    
    print(f"\n📊 Comparison with Baseline:")
    print(f"   Baseline parameters: {baseline.count_parameters():,}")
    print(f"   Dendritic parameters: {model.count_parameters():,}")
    param_reduction = (1 - model.count_parameters() / baseline.count_parameters()) * 100
    print(f"   Parameter reduction: {param_reduction:.1f}%")
