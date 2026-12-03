"""302v: ordinary estimators, the server and workers do not load neural-network frameworks."""
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _neural_installed():
    import JBGMeta
    return all(JBGMeta.library_installed(name) for name in ("TORCH", "KERAS", "FLAX"))


# 303f: a server or image built without the neural networks has nothing to load here.
needs_neural = pytest.mark.skipif(not _neural_installed(),
                                  reason="PyTorch, TensorFlow or JAX not installed (303f)")
HEAVY = ("torch", "tensorflow", "keras", "skorch", "scikeras", "jax", "flax", "optax")


def loaded_after(code):
    """Run code in a fresh interpreter; return the heavy top-level modules it loaded."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), *filter(None, [env.get("PYTHONPATH")])])
    probe = code + (
        "\nimport sys, json\n"
        f"print(json.dumps(sorted({{n.split('.')[0] for n in sys.modules}} & set({HEAVY!r}))))\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                            cwd=ROOT / "src", env=env, timeout=240)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_engine_server_and_worker_modules_stay_light():
    assert loaded_after(
        "import JBGTransformers, JBGMeta, JBGAlgorithmFactories, JBGHandler, "
        "JBGFeatureSearch, JBGRunWorker, JBGFastAPIServer"
    ) == []


def test_ordinary_estimator_stays_light():
    assert loaded_after(
        "from JBGAlgorithmFactories import AlgorithmEstimatorFactories as F\n"
        "f = F.__new__(F)\n"
        "f.do_LRN(100, 10)"
    ) == []


@needs_neural
def test_neural_estimators_still_load():
    loaded = loaded_after(
        "from JBGAlgorithmFactories import AlgorithmEstimatorFactories as F\n"
        "f = F.__new__(F)\n"
        "assert type(f.do_TORA(100, 10)).__name__ == 'NNClassifier3PL'\n"
        "assert type(f.do_KERA(100, 10)).__name__ == 'MLPKerasClassifier'\n"
        "assert type(f.do_FLAX(100, 10)).__name__ == 'FlaxClassifier'"
    )
    assert {"torch", "tensorflow", "jax"} <= set(loaded)


@needs_neural
def test_models_saved_before_302v_resolve_the_old_class_paths():
    import JBGNeuralEstimators
    import JBGTransformers
    for name in ("BaseNeuralNetClassifier", "NNClassifier3PL", "MLPKerasClassifier"):
        # A protocol 0 pickle of a class reference, as older model files hold it.
        old = pickle.loads(f"cJBGTransformers\n{name}\n.".encode("ascii"))
        assert old is getattr(JBGNeuralEstimators, name) is getattr(JBGTransformers, name)
    with pytest.raises(AttributeError):
        JBGTransformers.NoSuchName


@needs_neural
def test_checkpoint_directory_is_unchanged():
    import JBGNeuralEstimators
    import JBGTransformers
    assert Path(JBGNeuralEstimators.__file__).parent == Path(JBGTransformers.__file__).parent
