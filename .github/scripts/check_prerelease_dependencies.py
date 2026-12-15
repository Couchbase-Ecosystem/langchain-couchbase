import sys
import tomllib

from packaging.requirements import Requirement
from packaging.version import Version

if __name__ == "__main__":
    # Get the TOML file path from the command line argument
    toml_file = sys.argv[1]

    # read toml file
    with open(toml_file, "rb") as file:
        toml_data = tomllib.load(file)

    # see if we're releasing a pre-release (alpha, beta, rc or dev) ourselves
    version = toml_data["project"]["version"]
    releasing_rc = Version(version).is_prerelease

    # if not, make sure no dependency pins or allows a prerelease
    if not releasing_rc:
        for dep in toml_data["project"]["dependencies"]:
            req = Requirement(dep)
            # True when any specifier names a pre-release or development
            # version (alpha, beta, rc or dev), e.g. ==2.0b1 or >=2.0.dev1.
            if req.specifier.prereleases:
                raise ValueError(
                    f"Dependency {req.name} has a prerelease version. "
                    "Please remove this."
                )

        prerelease = toml_data.get("tool", {}).get("uv", {}).get("prerelease")
        if prerelease and prerelease != "disallow":
            raise ValueError(
                f"[tool.uv] prerelease is set to {prerelease!r}. Please remove this."
            )
