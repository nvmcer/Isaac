import importlib.util
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch

SPEC = importlib.util.spec_from_file_location(
    "train_with_accumulation",
    Path(__file__).parents[1] / "scripts" / "train_with_accumulation.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FakeAccelerator:
    def autocast(self):
        return nullcontext()

    def backward(self, loss):
        loss.backward()

    def clip_grad_norm_(self, parameters, maximum):
        return torch.nn.utils.clip_grad_norm_(parameters, maximum)

    def unwrap_model(self, policy, keep_fp32_wrapper=True):
        return policy


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        return self.weight.square(), {}


def test_optimizer_steps_only_after_requested_micro_batches():
    policy = TinyPolicy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
    update = MODULE.accumulation_update(2)
    metrics = SimpleNamespace()
    accelerator = FakeAccelerator()

    _, first = update(metrics, policy, None, optimizer, 10, accelerator)
    assert not first["optimizer_step"]
    assert policy.weight.item() == 1.0

    _, second = update(metrics, policy, None, optimizer, 10, accelerator)
    assert second["optimizer_step"]
    assert torch.isclose(policy.weight, torch.tensor(0.8))
