from importlib.metadata import version, PackageNotFoundError
from packaging.version import Version, InvalidVersion


def get_pkg_version(pkg_name: str) -> Version | None:
    try:
        return Version(version(pkg_name))
    except PackageNotFoundError:
        return None
    except InvalidVersion:
        return None


def is_pkg_version_ge(pkg_name: str, target: str) -> bool:
    v = get_pkg_version(pkg_name)
    if v is None:
        return False
    return v >= Version(target)


def is_pkg_version_lt(pkg_name: str, target: str) -> bool:
    v = get_pkg_version(pkg_name)
    if v is None:
        return False
    return v < Version(target)
