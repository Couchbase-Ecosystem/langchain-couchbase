import importlib.util
import sys
import traceback

if __name__ == "__main__":
    files = sys.argv[1:]
    has_failure = False
    for file in files:
        try:
            # Loader.load_module() was removed in Python 3.15. Register the
            # module in sys.modules before running it, as load_module() did and
            # a normal import does: some code looks itself up there (e.g.
            # dataclasses with postponed annotations on Python < 3.15).
            spec = importlib.util.spec_from_file_location("x", file)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            try:
                spec.loader.exec_module(module)
            finally:
                sys.modules.pop(spec.name, None)
        except Exception:
            has_failure = True
            print(file)  # noqa: T201
            traceback.print_exc()
            print()  # noqa: T201

    sys.exit(1 if has_failure else 0)
