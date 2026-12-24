"""Writes the two files of notices that ship with numers. Needs `cargo about` (0.9.3).

    python tools/third_party.py                   both (with NumPy installed and `cargo fetch` done)
    python tools/third_party.py --dependencies    THIRD_PARTY_DEPENDENCIES.md, which CI checks

THIRD_PARTY.md, for the code that numers translates or follows, is taken from the license files that NumPy and the
libm crate ship, so that no text is retyped. THIRD_PARTY_DEPENDENCIES.md has the licenses of the Rust libraries in
the wheels, as `cargo about` finds them.
"""

import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

INTRO = """# Third-party notices

numers is under the MIT license (`LICENSE`). Parts of it are translations of, or closely follow, the software below,
whose notices apply to those parts. The licenses of the Rust libraries in the wheels are in
`THIRD_PARTY_DEPENDENCIES.md`.

<!-- Written by tools/third_party.py. -->
"""


def block(text):
    return "```text\n" + "\n".join(line.rstrip() for line in text.strip().splitlines()) + "\n```\n"


def libm():
    return max(pathlib.Path.home().glob(".cargo/registry/src/*/libm-0.2.*"))


def sun():
    """The notice that fdlibm's files carry, as the libm crate keeps it."""
    source = (libm() / "src/math/rem_pio2_large.rs").read_text()
    notice = re.search(r"Copyright \(C\) 1993 by Sun.*?is preserved\.", source, re.DOTALL).group(0)
    return block(re.sub(r"(?m)^[ \t]*(\*|//)[ \t]?", "", notice))


def musl():
    """musl's MIT license: its copyright line and the permission that goes with it."""
    text = (libm() / "LICENSE.txt").read_text()
    permission = text[text.index("Permission is hereby granted") : text.index("SOFTWARE.\n") + len("SOFTWARE.")]
    holders = re.search(r"Copyright © \d{4}-\d{4} Rich Felker, et al\.", text).group(0)
    return block(f"{holders}\n\n{permission}")


def translated():
    """THIRD_PARTY.md."""
    import numpy.random.bit_generator

    numpy_dir = pathlib.Path(numpy.__file__).resolve().parent
    licenses = next(numpy_dir.parent.glob(f"numpy-{numpy.__version__}*.dist-info")) / "licenses"

    def theirs(path):
        return block((licenses / path).read_text())

    seed = numpy.random.bit_generator.__doc__
    # NumPy's own license: what follows "----" is of the libraries that its wheels bundle.
    own = block((licenses / "LICENSE.txt").read_text().split("\n----")[0])
    sections = [
        (
            "NumPy",
            """The Python package in `python/numers` follows the Python code, signatures, docstrings and messages of
NumPy's modules of the same names. In the crate, printing is a port of `numpy/_core/arrayprint.py`, and many
loops follow NumPy's C sources.""",
            own,
        ),
        ("numpy.ma", "`numers::ma` and `python/numers/ma` follow `numpy/ma`.", theirs("numpy/ma/LICENSE")),
        (
            "numpy.random",
            "The generators and the legacy functions follow `numpy.random`, which grew out of randomgen.",
            theirs("numpy/random/LICENSE.md"),
        ),
        (
            "Distributions and their ziggurat tables",
            "From `numpy/random/src/distributions`.",
            theirs("numpy/random/src/distributions/LICENSE.md"),
        ),
        ("MT19937", "Ported from NumPy's `mt19937.c`.", theirs("numpy/random/src/mt19937/LICENSE.md")),
        ("PCG64", "Ported from NumPy's `pcg64.h`.", theirs("numpy/random/src/pcg64/LICENSE.md")),
        ("Philox", "Ported from NumPy's `philox.h`.", theirs("numpy/random/src/philox/LICENSE.md")),
        ("SFC64", "Ported from NumPy's `sfc64.h`.", theirs("numpy/random/src/sfc64/LICENSE.md")),
        ("SeedSequence", "As NumPy's `bit_generator.pyx` has it.", block(seed[seed.index("The MIT License") :])),
        (
            "fdlibm",
            """The elementary functions of `kernels/math.rs` and their AVX-512 forms follow fdlibm, mostly as musl
has it.""",
            sun(),
        ),
        (
            "musl",
            """`cbrt`, `scalbn` and the `f32` sine and cosine follow musl. The `f32` `tanh` uses a polynomial of Cephes,
by Stephen L. Moshier, as does `i0`, through NumPy.""",
            musl(),
        ),
    ]
    return INTRO + "".join(f"\n## {title}\n\n{what}\n\n{text}" for title, what, text in sections)


def dependencies():
    """THIRD_PARTY_DEPENDENCIES.md."""
    # Offline: only what the crates ship, so that the file comes out the same on any machine and day.
    command = ["cargo", "about", "generate", "--format", "json", "--fail", "--offline", "--locked"]
    command += ["--manifest-path", str(ROOT / "crates/numers-py/Cargo.toml")]
    found = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, cwd=ROOT).stdout)
    out = [
        "# Licenses of the Rust libraries in the wheels\n",
        "The binary wheels of numers contain code of the crates below. Where a crate ships no license file, the",
        "standard text of its license stands here.\n",
    ]
    for lic in found["licenses"]:
        # A crate of this repository has no registry as its source.
        crates = {f"- {u['crate']['name']} {u['crate']['version']}" for u in lic["used_by"] if u["crate"]["source"]}
        if crates:
            out.append(f"## {lic['name']}\n\n" + "\n".join(sorted(crates)) + f"\n\n{block(lic['text'])}")
    return "\n".join(out)


if "--dependencies" not in sys.argv:
    (ROOT / "THIRD_PARTY.md").write_text(translated())
(ROOT / "THIRD_PARTY_DEPENDENCIES.md").write_text(dependencies())
