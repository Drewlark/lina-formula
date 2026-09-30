from pathlib import Path

from lina.systems import load_system_file

from conftest import ROOT


def test_template_loads_and_validates():
    s = load_system_file(ROOT / "systems" / "_template" / "system.yaml")
    assert s.id == "my_system"
    assert [i for i in s.issues if i.level == "error"] == []
    assert s.entries and s.slot_templates and s.reminders and s.pattern_tags and s.equivalences
