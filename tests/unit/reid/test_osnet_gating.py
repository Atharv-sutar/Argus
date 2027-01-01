import torch
import torch.nn as nn

from src.reid.backbones.osnet import OSBlock, osnet_x0_25, osnet_x1_0


def test_osblock_applies_per_stream_channel_gating():
    """Verify OSBlock applies ChannelGate to each multi-scale branch before summation."""
    torch.manual_seed(0)
    block = OSBlock(in_channels=16, out_channels=16).eval()
    with torch.no_grad():
        nn.init.normal_(block.gate.fc1.weight, std=1.0)
        nn.init.normal_(block.gate.fc2.weight, std=1.0)
        nn.init.normal_(block.gate.fc2.bias, std=0.5)
    x = torch.randn(2, 16, 32, 16) + 0.5

    with torch.no_grad():
        y_block = block(x)

        identity = x
        x1 = block.conv1(x)
        expected_x2 = (
            block.gate(block.conv2a(x1))
            + block.gate(block.conv2b(x1))
            + block.gate(block.conv2c(x1))
            + block.gate(block.conv2d(x1))
        )
        expected = block.relu(block.conv3(expected_x2) + identity)

        # Buggy pre-fix sum-then-gate form must NOT match fixed OSBlock output
        buggy_x2 = block.gate(block.conv2a(x1) + block.conv2b(x1) + block.conv2c(x1) + block.conv2d(x1))
        buggy = block.relu(block.conv3(buggy_x2) + identity)

    assert torch.allclose(y_block, expected, atol=1e-6)
    assert not torch.allclose(y_block, buggy, atol=1e-4)


def test_osnet_fc_includes_relu_and_shape():
    """Verify OSNet._construct_fc_layer includes trailing ReLU and yields 512D embeddings."""
    torch.manual_seed(42)
    for builder in (osnet_x0_25, osnet_x1_0):
        model = builder(pretrained=False).eval()
        assert any(isinstance(m, nn.ReLU) for m in model.fc.modules())
        x = torch.randn(2, 3, 256, 128)
        with torch.no_grad():
            feat = model(x)
        assert feat.shape == (2, 512)
        # ReLU output in eval must be non-negative
        assert feat.min().item() >= 0.0
