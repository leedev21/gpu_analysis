import pytest
from theory.core.loaders import loader


@pytest.mark.parametrize("path", ["readout/bossa_nova"])
def test_nsys_loader(
    path: str,
):
    nsys_loader = loader.load('bossa_nova', cfg={'path': path,})