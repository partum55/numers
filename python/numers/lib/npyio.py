"""``numpy.lib.npyio``: the arrays of an ``.npz`` archive, and files that may be remote or compressed."""

import os as _os

from .._io import NpzFile

__all__ = ["DataSource", "NpzFile"]


def _openers():
    """The function that opens files with each extension."""
    openers = {"": open}
    for ext, module in ((".bz2", "bz2"), (".gz", "gzip"), (".xz", "lzma"), (".lzma", "lzma")):
        try:
            openers[ext] = __import__(module).open
        except ImportError:  # an optional part of Python
            pass
    return openers


class DataSource:
    """Opens local files and URLs, also compressed ones; a URL is first downloaded below ``destpath``.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.npyio.DataSource.html"""

    def __init__(self, destpath=_os.curdir):
        self._tmp = None
        if not destpath:
            import tempfile
            self._tmp = tempfile.TemporaryDirectory()  # removed with this object
            destpath = self._tmp.name
        self._destpath = _os.path.abspath(destpath)

    @staticmethod
    def _isurl(path):
        from urllib.parse import urlparse
        parts = urlparse(path)
        return bool(parts.scheme and parts.netloc)

    def abspath(self, path):
        """Where ``path`` is, or would be, below the directory of this source; never outside it."""
        from urllib.parse import urlparse
        path = path.removeprefix(self._destpath)
        parts = urlparse(path)
        places = _os.path.normpath(_os.path.splitdrive(parts.netloc + "/" + parts.path)[1]).split(_os.sep)
        return _os.path.join(self._destpath, *(p for p in places if p not in ("", _os.curdir, _os.pardir)))

    def _find(self, path):
        """The local file or URL that ``path`` names, perhaps with the extension of a compressed one."""
        exts = [""] if _os.path.splitext(path)[1] in _openers() and _os.path.splitext(path)[1] else _openers()
        here, there = [path + e for e in exts], [self.abspath(path) + e for e in exts]
        for name in there + here if self._isurl(path) else here + there:
            if _os.path.exists(name):
                return name
            if self._isurl(name):
                from urllib.error import URLError
                from urllib.request import urlopen
                try:
                    urlopen(name).close()
                except URLError:
                    continue
                return name
        return None

    def exists(self, path):
        """Whether ``path`` is a file here, below the directory of this source, or a URL that answers."""
        return self._find(path) is not None

    def open(self, path, mode="r", encoding=None, newline=None):
        """``path`` as an open file."""
        if self._isurl(path) and set(mode) & set("w+"):
            raise ValueError("URLs are not writeable")
        found = self._find(path)
        if found is None:
            raise FileNotFoundError(f"{path} not found.")
        if self._isurl(found):
            import shutil
            from urllib.request import urlopen
            local = self.abspath(found)
            _os.makedirs(_os.path.dirname(local), exist_ok=True)
            with urlopen(found) as source, open(local, "wb") as f:
                shutil.copyfileobj(source, f)
            found = local
        opener = _openers().get(_os.path.splitext(found)[1], open)
        return opener(found, mode=mode, encoding=encoding, newline=newline)
