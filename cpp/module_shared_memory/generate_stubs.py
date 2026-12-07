"""Generate stubs from the exact extension built by CMake, including editable installs."""

import importlib.util
import sys

from pybind11_stubgen import main


if __name__ == "__main__":
    extension_path, output_dir = sys.argv[1:]
    module_name = "system_shm_py"
    spec = importlib.util.spec_from_file_location(module_name, extension_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    sys.argv = [sys.argv[0], module_name, "-o", output_dir]
    main()
