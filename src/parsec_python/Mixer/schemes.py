"""The mixer of an SCF loop with the opt-in scheme of :mod:`.magnetization` around it, and the check of every mixer
switch before the SCF (:mod:`.anderson_schedule` too)."""

from __future__ import annotations

from .anderson_schedule import anderson_depth_setting, anderson_period_setting
from .magnetization import (
    magnetization_mixer,
    magnetization_mixing_setting,
    mixing_stall_setting,
    rotation_mixing_setting,
)


def scheme_mixer(mixer, *, channels: int = 1, points: int | None = None):
    """``mixer`` with the magnetization parameter of the joined spin channels (``channels=2``) or of the field of a
    non-collinear loop of ``points`` points, from the start or after a stall, where the switches ask for it; otherwise
    the mixer object itself."""

    return magnetization_mixer(mixer, channels=channels, points=points)


def mixer_note(mixer) -> tuple[str, ...]:
    """The NOTEs the wrappers of a mixer have for the iteration record (the switch of :mod:`.magnetization` after a
    stall, the class checks of :mod:`.metal_class`), outermost first, else nothing."""

    notes = []
    for _ in range(8):
        if mixer is None:
            break
        # (the method of the wrapper's own class: a wrapper forwards unknown names to the mixer it holds)
        take = getattr(type(mixer), "take_note", None)
        if callable(take):
            notes.extend(take(mixer))
        mixer = getattr(mixer, "__dict__", {}).get("inner")
    return tuple(notes)


def validate_mixer_switches() -> None:
    """Read every mixer switch, so that an unknown value is refused before the SCF (``ValueError``)."""

    anderson_period_setting()
    anderson_depth_setting()
    magnetization_mixing_setting()
    rotation_mixing_setting()
    mixing_stall_setting()
    from .metal_class import bulk_metal_preconditioner_setting

    bulk_metal_preconditioner_setting()


__all__ = ["mixer_note", "scheme_mixer", "validate_mixer_switches"]
