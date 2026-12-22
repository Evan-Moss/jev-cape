from importlib.metadata import version

import jev_cape


def test_version_matches_package_metadata():
    assert jev_cape.__version__ == version("jev-cape")
