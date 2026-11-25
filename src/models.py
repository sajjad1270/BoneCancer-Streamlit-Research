import torch.nn as nn
from torchvision import models


# ============================================================
# MOBILENETV3 LARGE
# ============================================================

def create_mobilenet_v3(
    num_classes: int = 2,
    pretrained: bool = True,
):
    """
    Create MobileNetV3 Large for binary classification.
    """

    weights = (
        models.MobileNet_V3_Large_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.mobilenet_v3_large(
        weights=weights
    )

    # Replace final classifier
    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


# ============================================================
# DENSENET121
# ============================================================

def create_densenet121(
    num_classes: int = 2,
    pretrained: bool = True,
):
    """
    Create DenseNet121 for binary classification.
    """

    weights = (
        models.DenseNet121_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.densenet121(
        weights=weights
    )

    # Replace final classifier
    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        num_classes
    )

    return model


# ============================================================
# EFFICIENTNET-B4
# ============================================================

def create_efficientnet_b4(
    num_classes: int = 2,
    pretrained: bool = True,
):
    """
    Create EfficientNet-B4 for binary classification.
    """

    weights = (
        models.EfficientNet_B4_Weights.DEFAULT
        if pretrained
        else None
    )

    model = models.efficientnet_b4(
        weights=weights
    )

    # Replace final classifier
    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


# ============================================================
# PARAMETER COUNT
# ============================================================

def count_parameters(model):

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable