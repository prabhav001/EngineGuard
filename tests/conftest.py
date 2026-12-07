import pytest

from engineguard.synthetic import make_synthetic_h5


@pytest.fixture(scope="session")
def h5_path(tmp_path_factory):
    return make_synthetic_h5(tmp_path_factory.mktemp("data") / "synthetic.h5")
