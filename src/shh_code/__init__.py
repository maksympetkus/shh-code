"""shh-code: a terminal coding agent for attested, end-to-end encrypted models."""
# The one place the version is set: pyproject.toml reads it from here ([tool.setuptools.dynamic]).
__version__ = "0.5.0"


def package_version() -> str:
    """The installed distribution's version (what pip and uv see), or __version__ when shh_code runs without
    its metadata (straight from a source tree on sys.path)."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("shh-code")
    except PackageNotFoundError:
        return __version__
