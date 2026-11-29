"""Pruebas ocultas para el evaluate() generado por el modelo.
Uso: python -I hidden_tests.py <ruta/al/modulo.py>
Carga el modulo por ruta (sin ejecutar su bloque __main__) y prueba casos que el modelo no vio.
"""
import importlib.util
import math
import sys

spec = importlib.util.spec_from_file_location("generated", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
evaluate = mod.evaluate

OK_CASES = [
    ("1+2*3", 7), ("(1+2)*3", 9), ("10/4", 2.5), ("2^3^2", 512), ("(2^3)^2", 64),
    ("-2^2", -4), ("(-2)^2", 4), ("--3", 3), ("2*-3", -6), ("+-+3", -3), ("-(-(-1))", -1),
    ("2^-1", 0.5), ("2^-2^2", 2 ** -4), ("-2^-2", -0.25), ("3.5+.5", 4), ("  1 +\t2 ", 3),
    ("((((7))))", 7), ("8/2/2", 2), ("8-3-2", 3), ("2*3^2", 18), ("-3*-3", 9),
    ("1-2^2*3+4/2", -9), ("0.1+0.2", 0.3), ("2^0.5", math.sqrt(2)), ("1e0" if False else "4", 4),
]
ERROR_CASES = ["", "   ", "(", ")", "(1+2", "1+2)", "1+", "*1", "1 2", "2^", "1+*2", "abc", "1$2", "()", "1..2", "."]

passed = failed = 0
for expr, want in OK_CASES:
    try:
        got = evaluate(expr)
        if math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12):
            passed += 1
        else:
            failed += 1; print(f"FAIL valor  {expr!r}: esperado {want}, obtuvo {got}")
    except Exception as e:
        failed += 1; print(f"FAIL error  {expr!r}: esperado {want}, lanzo {type(e).__name__}: {e}")
for expr in ERROR_CASES:
    try:
        got = evaluate(expr)
        failed += 1; print(f"FAIL sin error {expr!r}: devolvio {got}")
    except ValueError:
        passed += 1
    except Exception as e:
        failed += 1; print(f"FAIL tipo   {expr!r}: esperado ValueError, lanzo {type(e).__name__}: {e}")
for expr in ["1/0", "1/(2-2)", "0/0"]:
    try:
        evaluate(expr); failed += 1; print(f"FAIL sin error {expr!r}")
    except ZeroDivisionError:
        passed += 1
    except Exception as e:
        failed += 1; print(f"FAIL tipo   {expr!r}: esperado ZeroDivisionError, lanzo {type(e).__name__}")
print(f"\nOCULTAS: {passed}/{passed + failed} correctas")
