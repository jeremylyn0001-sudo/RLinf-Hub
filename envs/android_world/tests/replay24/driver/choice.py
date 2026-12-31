"""Typed device-field declaration for the existing English-language fixtures."""

from datetime import timedelta

# Units are part of the fixture schema. No goal, app, action index or target value.
MILLISECOND_FIELDS = ("screen_off_timeout", "timeout")


def bind_choice(owner, facts):
    fields = [k for k in MILLISECOND_FIELDS if type(facts.get(k)) is int]
    if len(fields) != 1 or len(owner["labels"]) != 1:
        return None
    number, _, unit = owner["labels"][0].partition(" ")
    if not number.isascii() or not number.isdecimal() or len(number) > 9:
        return None
    unit = unit.lower().removesuffix("s") + "s"
    if unit not in ("milliseconds", "seconds", "minutes", "hours", "days"):
        return None
    duration = timedelta(**{unit: int(number)})
    return fields[0], duration // timedelta(milliseconds=1)
