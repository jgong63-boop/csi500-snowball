import ctypes
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .pricing import simulate


def benchmark(terms, market, normals):
    with TemporaryDirectory() as temporary:
        lib = Path(temporary) / "gbm.so"
        source = Path(__file__).resolve().parents[1] / "cpp" / "gbm.cpp"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-shared",
                        "-fPIC", str(source), "-o", str(lib)], check=True)
        cpp = ctypes.CDLL(str(lib)).gbm_price
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        cpp.argtypes = [array] + [ctypes.c_int] * 5 + [ctypes.c_double] * 6 + [array]
        cpp.restype = None
        draws = np.ascontiguousarray(normals, dtype=np.float64)
        buffer = np.empty(draws.shape[1])

        def native():
            cpp(draws, len(buffer), terms.days, terms.first_call, terms.call_every, terms.year,
                terms.ki, terms.ko, terms.coupon, market.rate, market.dividend, market.vol, buffer)
            return buffer

        def python():
            return simulate(terms, market, draws)["pv"]

        error = float(np.max(np.abs(native() - python())))
        if error > 1e-10:
            raise AssertionError(f"C++ and Python disagree path by path ({error})")
        result = {"paths": len(buffer), "max_path_error": error}
        for label, function in (("python", python), ("cpp", native)):
            timings = []
            for _ in range(5):
                start = perf_counter()
                function()
                timings.append(perf_counter() - start)
            result[label + "_ms"] = float(np.median(timings) * 1000)
        result["speedup"] = result["python_ms"] / result["cpp_ms"]
        return result
