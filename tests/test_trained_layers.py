import os

import pytest
import torch
from safetensors.torch import save_file

import config
from sentiment import add_trained_layers


def test_trained_layers_replace_only_their_part(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    bottom = model[0].weight.clone()
    path = str(tmp_path / "top.safetensors")
    save_file({"1.weight": torch.full((2, 2), 0.5).half()}, path)
    assert add_trained_layers(model, path) == 1
    assert torch.equal(model[1].weight, torch.full((2, 2), 0.5)) and torch.equal(model[0].weight, bottom)
    assert model[1].weight.dtype == torch.float32


def test_a_file_for_another_model_is_refused(tmp_path):
    path = str(tmp_path / "wrong.safetensors")
    save_file({"other.weight": torch.zeros(2)}, path)
    with pytest.raises(ValueError):
        add_trained_layers(torch.nn.Linear(2, 2), path)


def test_the_repo_ships_the_layers_under_githubs_limit():
    path = os.path.join(os.path.dirname(config.__file__), "model", "finbert_top_layers.safetensors")
    assert 10e6 < os.path.getsize(path) < 100e6
