import copy
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def cifar_batch_norm(num_features: int) -> nn.BatchNorm2d:
    return nn.BatchNorm2d(num_features, affine=False)


def _replace_batch_norm(module: nn.Module, use_bn: bool) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            if use_bn:
                replacement = nn.BatchNorm2d(
                    child.num_features,
                    eps=child.eps,
                    momentum=child.momentum,
                    affine=False,
                    track_running_stats=child.track_running_stats,
                )
                if child.track_running_stats:
                    replacement.running_mean.copy_(child.running_mean)
                    replacement.running_var.copy_(child.running_var)
                    replacement.num_batches_tracked.copy_(child.num_batches_tracked)
            else:
                replacement = nn.Identity()
            setattr(module, name, replacement)
        else:
            _replace_batch_norm(child, use_bn)


def build_cifar_resnet18(num_classes: int = 10, use_bn: bool = True):
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes, bias=False)
    _replace_batch_norm(model, use_bn=use_bn)
    return model


class FDCNN(nn.Module):
    """Deterministic CIFAR ResNet-18.

    All analog trainable parameters are conv/linear weight tensors. Biases are
    disabled and BatchNorm affine parameters are disabled, so ex-situ mapping
    has a clear target set.
    """

    def __init__(self, num_classes: int = 10, use_bn: bool = True):
        super().__init__()
        self.backbone = build_cifar_resnet18(num_classes=num_classes, use_bn=use_bn)

    def forward(self, x, sample: bool = False):
        return self.backbone(x)


class BBBBase(nn.Module):
    @staticmethod
    def rho_to_sigma(rho):
        return F.softplus(rho)

    @staticmethod
    def sigma_to_rho(sigma, eps: float = 1e-12):
        sigma = torch.as_tensor(sigma).clamp_min(eps)
        return torch.log(torch.expm1(sigma))

    @staticmethod
    def gaussian_kl(mu_q, sigma_q, prior_sigma: float):
        prior_sigma_t = torch.as_tensor(prior_sigma, dtype=mu_q.dtype, device=mu_q.device)
        return torch.log(prior_sigma_t / sigma_q) + (sigma_q**2 + mu_q**2) / (2 * prior_sigma_t**2) - 0.5


class BBBConv2d(BBBBase):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias: bool = False,
        prior_sigma: float = 0.01,
        posterior_init_sigma: float = 0.01,
    ):
        super().__init__()
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups
        self.use_bias = bias
        self.prior_sigma = prior_sigma
        self.posterior_init_sigma = posterior_init_sigma

        kh, kw = self.kernel_size
        self.weight_mu = nn.Parameter(torch.empty(out_channels, in_channels // groups, kh, kw))
        self.weight_rho = nn.Parameter(torch.empty(out_channels, in_channels // groups, kh, kw))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_channels))
            self.bias_rho = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_rho", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu, mode="fan_out", nonlinearity="relu")
        rho_value = self.sigma_to_rho(torch.tensor(self.posterior_init_sigma)).item()
        self.weight_rho.data.fill_(rho_value)
        if self.use_bias:
            nn.init.zeros_(self.bias_mu)
            self.bias_rho.data.fill_(rho_value)

    def sample_parameter(self, mu, rho):
        return mu + torch.randn_like(mu) * self.rho_to_sigma(rho)

    def forward(self, x, sample: bool = True):
        if self.training or sample:
            weight = self.sample_parameter(self.weight_mu, self.weight_rho)
            bias = self.sample_parameter(self.bias_mu, self.bias_rho) if self.use_bias else None
        else:
            weight = self.weight_mu
            bias = self.bias_mu if self.use_bias else None
        return F.conv2d(x, weight, bias, self.stride, self.padding, self.dilation, self.groups)

    def kl_loss(self):
        sigma = self.rho_to_sigma(self.weight_rho)
        kl = self.gaussian_kl(self.weight_mu, sigma, self.prior_sigma).sum()
        if self.use_bias:
            bias_sigma = self.rho_to_sigma(self.bias_rho)
            kl = kl + self.gaussian_kl(self.bias_mu, bias_sigma, self.prior_sigma).sum()
        return kl


class BBBLinear(BBBBase):
    def __init__(
        self,
        in_features,
        out_features,
        bias: bool = False,
        prior_sigma: float = 0.01,
        posterior_init_sigma: float = 0.01,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.prior_sigma = prior_sigma
        self.posterior_init_sigma = posterior_init_sigma

        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_rho = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias_mu", None)
            self.register_parameter("bias_rho", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight_mu, mode="fan_in", nonlinearity="linear")
        rho_value = self.sigma_to_rho(torch.tensor(self.posterior_init_sigma)).item()
        self.weight_rho.data.fill_(rho_value)
        if self.use_bias:
            nn.init.zeros_(self.bias_mu)
            self.bias_rho.data.fill_(rho_value)

    def sample_parameter(self, mu, rho):
        return mu + torch.randn_like(mu) * self.rho_to_sigma(rho)

    def forward(self, x, sample: bool = True):
        if self.training or sample:
            weight = self.sample_parameter(self.weight_mu, self.weight_rho)
            bias = self.sample_parameter(self.bias_mu, self.bias_rho) if self.use_bias else None
        else:
            weight = self.weight_mu
            bias = self.bias_mu if self.use_bias else None
        return F.linear(x, weight, bias)

    def kl_loss(self):
        sigma = self.rho_to_sigma(self.weight_rho)
        kl = self.gaussian_kl(self.weight_mu, sigma, self.prior_sigma).sum()
        if self.use_bias:
            bias_sigma = self.rho_to_sigma(self.bias_rho)
            kl = kl + self.gaussian_kl(self.bias_mu, bias_sigma, self.prior_sigma).sum()
        return kl


class HBCNN(nn.Module):
    """Hybrid Bayesian CNN: deterministic ResNet-18 feature extractor + Bayesian FC."""

    def __init__(
        self,
        num_classes: int = 10,
        prior_sigma: float = 0.01,
        posterior_init_sigma: float = 0.01,
        use_bn: bool = True,
        pretrained_backbone: Optional[nn.Module] = None,
        freeze_features: bool = True,
    ):
        super().__init__()
        backbone = build_cifar_resnet18(num_classes=num_classes, use_bn=use_bn) if pretrained_backbone is None else copy.deepcopy(pretrained_backbone)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.bayes_fc = BBBLinear(
            512,
            num_classes,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )
        self.set_feature_trainable(not freeze_features)

    def set_feature_trainable(self, trainable: bool):
        for param in self.features.parameters():
            param.requires_grad = trainable

    def freeze_features(self):
        self.set_feature_trainable(False)

    def unfreeze_features(self):
        self.set_feature_trainable(True)

    def forward_features(self, x):
        x = self.features(x)
        return torch.flatten(x, 1)

    def forward(self, x, sample: bool = True):
        x = self.forward_features(x)
        logits = self.bayes_fc(x, sample=sample)
        return logits, self.bayes_fc.kl_loss()


class DownsampleBBB(nn.Module):
    def __init__(self, in_channels, out_channels, stride, prior_sigma, posterior_init_sigma):
        super().__init__()
        self.conv = BBBConv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )
        self.bn = cifar_batch_norm(out_channels)

    def forward(self, x, sample: bool = True):
        return self.bn(self.conv(x, sample=sample))

    def kl_loss(self):
        return self.conv.kl_loss()


class BasicBlockBBB(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, prior_sigma=0.01, posterior_init_sigma=0.01):
        super().__init__()
        self.conv1 = BBBConv2d(
            inplanes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )
        self.bn1 = cifar_batch_norm(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = BBBConv2d(
            planes,
            planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )
        self.bn2 = cifar_batch_norm(planes)
        self.downsample = downsample

    def forward(self, x, sample: bool = True):
        identity = x
        out = self.relu(self.bn1(self.conv1(x, sample=sample)))
        out = self.bn2(self.conv2(out, sample=sample))
        if self.downsample is not None:
            identity = self.downsample(x, sample=sample)
        return self.relu(out + identity)

    def kl_loss(self):
        kl = self.conv1.kl_loss() + self.conv2.kl_loss()
        if self.downsample is not None:
            kl = kl + self.downsample.kl_loss()
        return kl


class SequentialWithSample(nn.Sequential):
    def forward(self, x, sample: bool = True):
        for module in self:
            x = module(x, sample=sample)
        return x


class FBCNN(nn.Module):
    """Bayesian CIFAR ResNet-18 with Bayesian conv/linear layers."""

    def __init__(self, num_classes: int = 10, prior_sigma: float = 0.01, posterior_init_sigma: float = 0.01):
        super().__init__()
        self.inplanes = 64
        self.prior_sigma = prior_sigma
        self.posterior_init_sigma = posterior_init_sigma

        self.conv1 = BBBConv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )
        self.bn1 = cifar_batch_norm(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = BBBLinear(
            512,
            num_classes,
            bias=False,
            prior_sigma=prior_sigma,
            posterior_init_sigma=posterior_init_sigma,
        )

    def _make_layer(self, planes, blocks, stride):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = DownsampleBBB(
                self.inplanes,
                planes,
                stride,
                self.prior_sigma,
                self.posterior_init_sigma,
            )
        layers = [
            BasicBlockBBB(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.prior_sigma,
                self.posterior_init_sigma,
            )
        ]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(
                BasicBlockBBB(
                    self.inplanes,
                    planes,
                    prior_sigma=self.prior_sigma,
                    posterior_init_sigma=self.posterior_init_sigma,
                )
            )
        return SequentialWithSample(*layers)

    def forward(self, x, sample: bool = True):
        x = self.relu(self.bn1(self.conv1(x, sample=sample)))
        x = self.maxpool(x)
        x = self.layer1(x, sample=sample)
        x = self.layer2(x, sample=sample)
        x = self.layer3(x, sample=sample)
        x = self.layer4(x, sample=sample)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        logits = self.fc(x, sample=sample)
        return logits, self.kl_loss()

    def kl_loss(self):
        device = self.fc.weight_mu.device
        total = torch.zeros((), dtype=self.fc.weight_mu.dtype, device=device)
        for module in self.modules():
            if isinstance(module, (BBBConv2d, BBBLinear)):
                total = total + module.kl_loss()
        return total
