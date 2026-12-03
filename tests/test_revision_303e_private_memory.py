"""303e: run memory as private (USS) or proportional (PSS) memory, not RSS."""
from collections import namedtuple
from pathlib import Path

import psutil
import pytest

import JBGRunResources as resources

ROOT = Path(__file__).resolve().parents[1]
Full = namedtuple("Full", "rss uss pss")
WindowsFull = namedtuple("WindowsFull", "rss uss")
Basic = namedtuple("Basic", "rss")


class Fake:
    def __init__(self, full=None, rss=900, denied=False):
        self.full, self.rss, self.denied = full, rss, denied

    def memory_full_info(self):
        if self.denied:
            raise psutil.AccessDenied()
        return self.full

    def memory_info(self):
        return Basic(self.rss)


@pytest.mark.parametrize("process,expected", [
    (Fake(Full(900, 700, 750)), 750),            # Linux: proportional
    (Fake(WindowsFull(900, 700)), 700),          # Windows: private, as the Task Manager
    (Fake(denied=True), 900),                    # not allowed: resident
    (Fake(Full(900, 0, 0)), 900),                # nothing given: resident
])
def test_process_memory(process, expected):
    assert resources.process_memory(process) == expected


def test_vanished_processes_reach_the_caller():
    class Gone(Fake):
        def memory_full_info(self):
            raise psutil.NoSuchProcess(1)
    with pytest.raises(psutil.NoSuchProcess):
        resources.process_memory(Gone())


def test_a_real_sample_is_not_more_than_resident_memory():
    process = psutil.Process()
    assert 0 < resources.process_memory(process) <= process.memory_info().rss * 1.01
    assert resources.sample()["memory_mb"] > 0


def test_texts_name_private_memory():
    sv = (ROOT / "src" / "web" / "i18n" / "sv.po").read_text(encoding="utf-8")
    assert "som Aktivitetshanteraren visar det" in sv
    assert "residenta minne." not in sv
    source = (ROOT / "src" / "JBGResourceMonitor157.py").read_text(encoding="utf-8")
    assert "process_tree_memory=" in source and "memory_info().rss" not in source
