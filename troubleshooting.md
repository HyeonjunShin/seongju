
```
(.venv) uon@uon:~/hyeonjun/seongju$ pip install .
Processing /home/uon/hyeonjun/seongju
  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Installing backend dependencies ... done
  Preparing metadata (pyproject.toml) ... done
Requirement already satisfied: numpy>=1.23 in ./.venv/lib/python3.12/site-packages (from system-shm-py==0.1.0) (2.5.5)
Building wheels for collected packages: system-shm-py
  Building wheel for system-shm-py (pyproject.toml) ... error
  error: subprocess-exited-with-error
  × Building wheel for system-shm-py (pyproject.toml) did not run successfully.
  │ exit code: 1
  ╰─> [28 lines of output]
      *** scikit-build-core 1.1.2 using CMake 3.28.3 (wheel)
      *** Configuring CMake...
      loading initial cache file /tmp/tmpbh21zst_/build/CMakeInit.txt
      -- The CXX compiler identification is GNU 13.3.0
      -- Detecting CXX compiler ABI info
      -- Detecting CXX compiler ABI info - done
      -- Check for working CXX compiler: /usr/bin/x86_64-linux-gnu-g++ - skipped
      -- Detecting CXX compile features
      -- Detecting CXX compile features - done
      -- Found Python: /home/uon/hyeonjun/seongju/.venv/bin/python3 (found version "3.12.3") found components: Interpreter Development.Module
      -- pybind11 v3.1.0
      -- Performing Test HAS_FLTO_AUTO
      -- Performing Test HAS_FLTO_AUTO - Success
      -- Configuring done (3.0s)
      -- Generating done (0.0s)
      -- Build files have been written to: /tmp/tmpbh21zst_/build
      *** Building project with Ninja...
      [1/2] Building CXX object cpp/module_shared_memory/CMakeFiles/system_shm_py.dir/bindings.cpp.o
      FAILED: [code=1] cpp/module_shared_memory/CMakeFiles/system_shm_py.dir/bindings.cpp.o
      /usr/bin/x86_64-linux-gnu-g++ -Dsystem_shm_py_EXPORTS -I/home/uon/hyeonjun/seongju/cpp/module_shared_memory -I/home/uon/hyeonjun/seongju/cpp/common -isystem /usr/include/python3.12 -isystem /tmp/tmpbh21zst_/build/_deps/pybind11-src/include -O3 -DNDEBUG -std=gnu++20 -fPIC -fvisibility=hidden -flto=auto -fno-fat-lto-objects -MD -MT cpp/module_shared_memory/CMakeFiles/system_shm_py.dir/bindings.cpp.o -MF cpp/module_shared_memory/CMakeFiles/system_shm_py.dir/bindings.cpp.o.d -o cpp/module_shared_memory/CMakeFiles/system_shm_py.dir/bindings.cpp.o -c /home/uon/hyeonjun/seongju/cpp/module_shared_memory/bindings.cpp
      In file included from /home/uon/hyeonjun/seongju/cpp/module_shared_memory/bindings.cpp:6:
      /home/uon/hyeonjun/seongju/cpp/module_shared_memory/system_shm.hpp:2:10: fatal error: boost/interprocess/shared_memory_object.hpp: No such file or directory
          2 | #include <boost/interprocess/shared_memory_object.hpp>
            |          ^~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
      compilation terminated.
      ninja: build stopped: subcommand failed.
  *** CMake build failed
  [end of output]
  note: This error originates from a subprocess, and is likely not a problem with pip.
  ERROR: Failed building wheel for system-shm-py
Failed to build system-shm-py
ERROR: Could not build wheels for system-shm-py, which is required to install pyproject.toml-based projects
```

```
sudo apt update
sudo apt install libboost-dev
pip install .
```


```
python python/module_detection/main.py 
[DetectionDaemon] Connected to shared memory 'system_shm'.
[DetectionDaemon] Error: [ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model from /home/uon/hyeonjun/seongju/python/module_detection/melon_convnext_small_fp16_rgb.onnx failed:Protobuf parsing failed.
```

```
sudo apt update
sudo apt install git-lfs
git lfs install
git lfs pull
python python/module_detection/main.py
```