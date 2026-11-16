import pytest

from l2s import data


@pytest.fixture(scope="session")
def split_ds():
    if not data.DEFAULT_CACHE.exists():
        pytest.skip("run `python -m l2s.data build` first")
    ds = data.load()
    tr, te = data.split(len(ds.genes))
    return data.standardized_dataset(ds, tr), tr, te
