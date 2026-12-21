"""``numpy.lib.NumpyVersion``."""

import re as _re


class NumpyVersion:
    """A NumPy version string that compares as versions do: ``NumpyVersion("1.7.0") < "1.7.1"``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.NumpyVersion.html"""

    __hash__ = None

    def __init__(self, vstring):
        main = _re.match(r"(\d+)\.(\d+)\.(\d+)", vstring)
        if main is None:
            raise ValueError("Not a valid numpy version string")
        self.vstring, self.version = vstring, main.group()
        self.major, self.minor, self.bugfix = map(int, main.groups())
        rest = vstring[main.end():]
        pre = _re.match(r"(a|b|rc)\d", rest)
        self.pre_release = "final" if not rest else pre.group() if pre else ""
        self.is_devversion = bool(_re.search(r".dev", vstring))

    def _key(self):
        return (self.major, self.minor, self.bugfix, self.pre_release == "final", self.pre_release,
                not self.is_devversion)

    def _compare(self, other, op):
        if not isinstance(other, (str, NumpyVersion)):
            raise ValueError("Invalid object to compare with NumpyVersion.")  # noqa: TRY004  (as NumPy)
        return op(self._key(), (NumpyVersion(other) if isinstance(other, str) else other)._key())

    def __lt__(self, other):
        return self._compare(other, tuple.__lt__)

    def __le__(self, other):
        return self._compare(other, tuple.__le__)

    def __eq__(self, other):
        return self._compare(other, tuple.__eq__)

    def __ne__(self, other):
        return self._compare(other, tuple.__ne__)

    def __gt__(self, other):
        return self._compare(other, tuple.__gt__)

    def __ge__(self, other):
        return self._compare(other, tuple.__ge__)

    def __repr__(self):
        return f"NumpyVersion({self.vstring})"


NumpyVersion.__module__ = "numers.lib"
