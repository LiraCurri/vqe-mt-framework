"""Makes the helper modules in this folder importable from the tests."""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))


@pytest.fixture(scope="session")
def analysed(tmp_path_factory):
    """Results directory of the small campaign of `analysis_campaign`,
    executed once for all tests of the analysis."""
    import analysis_campaign
    return analysis_campaign.build(tmp_path_factory.mktemp("analysed"))
