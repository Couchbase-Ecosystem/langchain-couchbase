import sys
import tomllib

from packaging.requirements import Requirement

if __name__ == "__main__":
    # Get the TOML file path from the command line argument
    toml_file = sys.argv[1]

    # read toml file
    with open(toml_file, "rb") as file:
        toml_data = tomllib.load(file)

    # see if we're releasing an rc
    version = toml_data["project"]["version"]
    releasing_rc = "rc" in version or "dev" in version

    # if not, make sure no dependency pins or allows a prerelease
    if not releasing_rc:
        for dep in toml_data["project"]["dependencies"]:
            req = Requirement(dep)
            if any(spec.version and "rc" in spec.version for spec in req.specifier):
                raise ValueError(
                    f"Dependency {req.name} has a prerelease version. "
                    "Please remove this."
                )

        prerelease = toml_data.get("tool", {}).get("uv", {}).get("prerelease")
        if prerelease and prerelease != "disallow":
            raise ValueError(
                f"[tool.uv] prerelease is set to {prerelease!r}. Please remove this."
            )
