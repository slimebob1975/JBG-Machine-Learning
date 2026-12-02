"""Execute the real Dark Numbers worker-count statements without ML dependencies."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "src" / "JBGHandler.py"

def compute_dark_workers(global_cap, folds=5, repeats=2, logical_cpus=12):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PredictionsHandler")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_calculate_dark_number_corrections")
    # Extract exact code from the implementation, not a parallel reimplementation.
    anchor = next(node for node in ast.walk(method) if isinstance(node, ast.Assign) and
                  any(isinstance(t, ast.Name) and t.id == "total_jobs" for t in node.targets))
    from JBGResourceMonitor157 import resolve_parallel_workers
    module = ast.fix_missing_locations(ast.Module(body=[anchor], type_ignores=[]))
    def resolve(requested, **kwargs):
        return resolve_parallel_workers(requested, max_cores=logical_cpus or 1, **kwargs)
    ctx = dict(self=SimpleNamespace(handler=SimpleNamespace(STANDARD_DESIRED_N_JOBS=global_cap)),
               resolve_parallel_workers=resolve, n_splits=folds, n_repeats=repeats)
    exec(compile(module, str(SOURCE), "exec"), ctx)
    return ctx["total_jobs"]

class DarkNumberWorkerCount157bTests(unittest.TestCase):
    def test_minus_one_means_available_parallelism(self):
        self.assertEqual(compute_dark_workers(-1, 5, 2, 12), 10)
    def test_explicit_positive_cap(self):
        self.assertEqual(compute_dark_workers(3, 5, 2, 12), 3)
    def test_missing_cpu_info(self):
        self.assertEqual(compute_dark_workers(-1, 5, 2, None), 1)
    def test_no_more_workers_than_jobs(self):
        self.assertEqual(compute_dark_workers(-1, 2, 2, 32), 4)

if __name__ == "__main__": unittest.main()
