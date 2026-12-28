"""A field an object gains inside one arm is gone again when the next arm begins.

A restore wrote back every field the snapshot had and left the ones it did not
have. The workspace makes `last_broadcast_arousal` at its first strong broadcast,
so a moment saved before that began its second copy with the first copy's note.
"""

from __future__ import annotations

import copy
import pickle
import threading

from core.subject.snapshot import _organ_state, _restore_organ


class Inner:
    def __init__(self) -> None:
        self.level = 1.0


class Organ:
    def __init__(self) -> None:
        self.count = 0
        self.inner = Inner()
        self.lock = threading.Lock()

    def announce(self) -> None:
        self.last = {"ignition": 0.8}


def test_what_an_arm_added_is_gone_and_what_was_there_is_back() -> None:
    organ = Organ()
    saved = _organ_state(organ)
    organ.announce()
    organ.count = 5
    organ.inner.seen = 3

    _restore_organ(organ, saved)

    assert not hasattr(organ, "last")
    assert not hasattr(organ.inner, "seen")
    assert (organ.count, organ.inner.level) == (0, 1.0)


def test_every_arm_begins_where_the_first_did() -> None:
    organ = Organ()
    saved = _organ_state(organ)
    began = []
    for _ in range(3):
        _restore_organ(organ, saved)
        began.append(sorted(vars(organ)))
        organ.announce()

    assert began[0] == began[1] == began[2]


def test_a_field_the_copy_left_out_was_there_and_stays() -> None:
    organ = Organ()
    lock = organ.lock
    saved = _organ_state(organ)
    assert "lock" not in saved and "lock" in saved.had

    _restore_organ(organ, saved)

    assert organ.lock is lock


def test_a_lock_or_a_method_made_since_is_the_processs_and_stays() -> None:
    organ = Organ()
    saved = _organ_state(organ)
    organ.late = made = threading.Lock()
    organ.hook = organ.announce

    _restore_organ(organ, saved)

    assert organ.late is made
    assert callable(organ.hook)


def test_a_field_made_before_the_moment_was_saved_is_kept() -> None:
    organ = Organ()
    organ.announce()
    saved = _organ_state(organ)
    organ.last = None

    _restore_organ(organ, saved)

    assert organ.last == {"ignition": 0.8}


def test_the_names_travel_with_a_copy_and_to_another_process() -> None:
    saved = _organ_state(Organ())
    for again in (copy.copy(saved), copy.deepcopy(saved), pickle.loads(pickle.dumps(saved))):
        assert dict(again).keys() == dict(saved).keys()
        assert again.had == saved.had


def test_a_plain_dict_of_fields_says_nothing_about_what_was_missing() -> None:
    organ = Organ()
    saved = dict(_organ_state(organ))
    organ.announce()

    _restore_organ(organ, saved)

    assert organ.last == {"ignition": 0.8}
