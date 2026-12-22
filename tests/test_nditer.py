"""``numers.nditer`` and ``numers.nested_iters`` against NumPy.

Most tests run one script with both modules and compare what it saw.
"""

import numpy as np
import pytest

import numers as nm


def plain(x):
    """Values of either library as comparable Python objects."""
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if isinstance(x, (np.ndarray, nm.ndarray)):
        return (x.dtype.name, x.shape, x.tolist(), bool(x.flags.writeable))
    if isinstance(x, (np.dtype, nm.dtype)):
        return x.name
    return x


def same(script):
    ours, theirs = [plain(script(mod)) for mod in (nm, np)]
    assert ours == theirs


def arange(mod, *shape, dtype="i8"):
    return mod.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)


LAYOUTS = {
    "c": lambda a: a,
    "f": lambda a: a.T,
    "rev": lambda a: a[::-1, :, ::-1],
    "gap": lambda a: a[:, ::2],
    "perm": lambda a: a.transpose(1, 2, 0),
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("order", ["C", "F", "A", "K"])
def test_orders(layout, order):
    def script(mod):
        a = LAYOUTS[layout](arange(mod, 2, 3, 4))
        it = mod.nditer(a, order=order)
        before = it.ndim, it.shape, it.itersize
        seen = [int(x) for x in it]
        chunks = [x.tolist() for x in mod.nditer(a, flags=["external_loop"], order=order)]
        return seen, chunks, before, it.finished

    same(script)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("index", ["multi_index", "c_index", "f_index"])
def test_indices(layout, index):
    def script(mod):
        a = LAYOUTS[layout](arange(mod, 2, 3, 4))
        it = mod.nditer(a, flags=[index])
        name = "multi_index" if index == "multi_index" else "index"
        seen = []
        while not it.finished:
            seen.append((int(it[0]), getattr(it, name), it.iterindex))
            it.iternext()
        it.reset()
        setattr(it, name, (1, 2, 1) if index == "multi_index" else 7)
        if index == "multi_index" and it.shape != a.shape:
            seen.append("shape")
        at = (int(it[0]), getattr(it, name), it.iterindex)
        return seen, at, it.shape, it.has_index, it.has_multi_index

    def safe(mod):
        try:
            return script(mod)
        except IndexError:
            return "out of bounds"

    same(safe)


def test_broadcast_and_allocate():
    def script(mod):
        a, b = arange(mod, 2, 3), mod.array([10, 20, 30], dtype="f4")
        with mod.nditer([a, b, None]) as it:
            for x, y, z in it:
                z[...] = x + y
            return it.operands[2], it.dtypes, it.nop, len(it)

    same(script)


@pytest.mark.parametrize("order", ["C", "F", "K"])
def test_readwrite(order):
    def script(mod):
        a = arange(mod, 2, 3)
        with mod.nditer(a, op_flags=["readwrite"], order=order) as it:
            for x in it:
                x[...] = 2 * x + it.iterindex
        return a

    same(script)


def test_scalars_lists_and_numpy_operands():
    def script(mod):
        return [[(int(x), int(y)) for x, y in mod.nditer([[1, 2, 3], 4])], [int(x) for x in mod.nditer(5)]]

    same(script)
    a = np.arange(6).reshape(2, 3)
    with nm.nditer(a, op_flags=["readwrite"]) as it:
        for x in it:
            x[...] = x * 10
    assert a.tolist() == [[0, 10, 20], [30, 40, 50]]


@pytest.mark.parametrize("buffersize", [0, 1, 4, 100])
@pytest.mark.parametrize("flags", [["buffered"], ["buffered", "external_loop"],
                                   ["buffered", "external_loop", "grow_inner"]])
def test_buffered_casts(buffersize, flags):
    def script(mod):
        a = arange(mod, 4, 6, dtype="i4")[::2]
        it = mod.nditer(a, flags=flags, op_flags=["readwrite"], op_dtypes=["f8"], casting="unsafe",
                        buffersize=buffersize)
        seen = []
        with it:
            for x in it:
                seen.append(x.tolist())
                x[...] = x / 2
        return seen, a

    same(script)


def test_copy_and_updateifcopy():
    def script(mod):
        a = arange(mod, 2, 3, dtype="f4")
        seen = [x.tolist() for x in mod.nditer(a, op_flags=["readonly", "copy"], op_dtypes="f8")]
        with mod.nditer(a, op_flags=[["readwrite", "updateifcopy"]], op_dtypes=["f8"], casting="same_kind") as it:
            for x in it:
                x[...] = x + 0.5
            during = a.copy()
        return seen, during, a

    same(script)


def test_reduction():
    def script(mod):
        a = arange(mod, 2, 3, 4)
        out = mod.zeros((2, 4), dtype="i8")
        with mod.nditer([a, out], flags=["reduce_ok"], op_flags=[["readonly"], ["readwrite"]],
                        op_axes=[None, [0, -1, 1]]) as it:
            for x, y in it:
                y[...] += x
        with mod.nditer([a, None], flags=["reduce_ok", "buffered", "delay_bufalloc", "external_loop"],
                        op_flags=[["readonly"], ["readwrite", "allocate"]], op_axes=[None, [0, -1, None]]) as it:
            delayed = it.has_delayed_bufalloc
            it.operands[1][...] = 0
            it.reset()
            for x, y in it:
                for i in range(x.size):
                    y[i if y.strides[0] else 0] += x[i]
            total = it.operands[1]
        return out, total, delayed

    same(script)


def test_itershape_and_common_dtype():
    def script(mod):
        with mod.nditer([mod.arange(3), None], itershape=(2, 3), op_axes=[[-1, 0], None]) as it:
            for x, y in it:
                y[...] = x
            made = it.operands[1]
        it = mod.nditer([mod.arange(2, dtype="i4"), mod.arange(2, dtype="f4")], flags=["common_dtype", "buffered"])
        return made, it.dtypes, [(x.dtype.name, float(x), float(y)) for x, y in it]

    same(script)


def test_positions():
    def script(mod):
        a = arange(mod, 3, 4)
        it = mod.nditer(a.T, flags=["ranged"])
        first = next(it).tolist()
        it.iterrange = (3, 9)
        part = [int(x) for x in it]
        it.iterindex = 5
        at = (int(it.value), it.iterindex, it.iterrange, it.finished)
        copy = it.copy()
        it.iternext()
        return first, part, at, int(copy[0]), int(it[0]), int(it[-1])

    same(script)


def test_changing_the_iterator():
    def script(mod):
        a = arange(mod, 2, 3, 4)
        it = mod.nditer(a, flags=["multi_index"])
        it.remove_axis(1)
        removed = (it.shape, it.itersize, [int(x) for x in it])
        it = mod.nditer(a, flags=["multi_index"])
        it.remove_multi_index()
        it.enable_external_loop()
        views = mod.nditer([a, a[0, 0]]).itviews
        return removed, it.ndim, [x.tolist() for x in it], views

    same(script)


def test_slices_and_assignment():
    def script(mod):
        a, b = mod.arange(3), mod.zeros(3)
        it = mod.nditer([a, b], op_flags=[["readonly"], ["writeonly"]])
        with it:
            while not it.finished:
                it[1] = it[0] * 2
                it.iternext()
        it = mod.nditer([a, b])
        return b, it[0:2], it[:], it[-1]

    same(script)


def test_allocate_in_nested():
    for mod in (np, nm):
        with pytest.raises(ValueError):
            mod.nested_iters([mod.arange(6).reshape(2, 3), None], [[1], [0]])


@pytest.mark.parametrize("flags", [["multi_index"], ["buffered"], []])
def test_documented_reduction(flags):
    def script(mod):
        a = arange(mod, 2, 3, 4)
        delayed = ["delay_bufalloc"] if "buffered" in flags else []
        it = mod.nditer([a, None], flags=["reduce_ok", *flags, *delayed],
                        op_flags=[["readonly"], ["readwrite", "allocate"]], op_axes=[None, [0, 1, -1]])
        with it:
            it.operands[1][...] = 0
            it.reset()
            for x, y in it:
                y[...] += x
            return it.operands[1]

    same(script)


def test_zero_size():
    def script(mod):
        it = mod.nditer(mod.zeros((0, 3)), flags=["zerosize_ok"])
        return list(it), it.finished, it.itersize

    same(script)


@pytest.mark.parametrize("axes", [[[0], [1, 2]], [[1], [2, 0]], [[0], [1], [2]], [[2, 0], [1]]])
@pytest.mark.parametrize("flags", [[], ["multi_index"], ["c_index"]])
def test_nested(axes, flags):
    def script(mod):
        a = arange(mod, 2, 3, 4)
        iters = mod.nested_iters(a, axes, flags=flags)

        def walk(level):
            it, seen = iters[level], []
            for x in it:
                at = it.multi_index if "multi_index" in flags else it.index if "c_index" in flags else None
                seen.append((at, walk(level + 1) if level + 1 < len(iters) else int(x)))
            return seen

        return len(iters), walk(0)

    same(script)


def test_nested_buffers():
    def script(mod):
        a = arange(mod, 2, 3, dtype="i4")
        i, j = mod.nested_iters([a, mod.zeros((2, 3))], [[1], [0]], op_flags=[["readonly"], ["writeonly"]],
                                op_dtypes=["f8", None], flags=["buffered"])
        for _ in i:
            for x, y in j:
                y[...] = x * 3
        out = i.operands[1]
        i.close()
        j.close()
        return out

    same(script)


@pytest.mark.parametrize("make, error", [
    (lambda m: m.nditer([]), ValueError),
    (lambda m: m.nditer(m.arange(3), flags=["nope"]), ValueError),
    (lambda m: m.nditer(m.arange(3), op_flags=["nope"]), ValueError),
    (lambda m: m.nditer(m.arange(3), flags=["c_index", "f_index"]), ValueError),
    (lambda m: m.nditer(m.arange(3), flags=["c_index", "external_loop"]), ValueError),
    (lambda m: m.nditer([m.arange(3), m.arange(2)]), ValueError),
    (lambda m: m.nditer(m.arange(3), op_dtypes=["f8"]), TypeError),
    (lambda m: m.nditer([m.arange(3), None], op_flags=[["writeonly"], ["readwrite", "allocate"]]), TypeError),
    (lambda m: m.nditer(m.arange(3), flags=["buffered"], op_dtypes=["i1"]), TypeError),
    (lambda m: m.nditer(m.zeros(0)), ValueError),
    (lambda m: m.nditer(m.arange(3), order="Z"), ValueError),
    (lambda m: m.nditer(m.arange(3)).multi_index, ValueError),
    (lambda m: m.nditer(m.arange(3)).index, ValueError),
    (lambda m: m.nditer(m.arange(3))[1], IndexError),
    (lambda m: m.nditer(m.arange(3))[::-1], ValueError),
    (lambda m: m.nditer(m.arange(3)).__setitem__(0, 1), RuntimeError),
    (lambda m: m.nested_iters(m.arange(3), [[0]]), ValueError),
    (lambda m: m.nested_iters(m.arange(3), [[0], [0]]), ValueError),
])
def test_errors(make, error):
    with pytest.raises(error):
        make(np)
    with pytest.raises(error):
        make(nm)


def test_past_the_end_and_closed():
    for mod in (np, nm):
        it = mod.nditer(mod.arange(2))
        list(it)
        for name in ("value", "shape", "iterindex"):
            with pytest.raises(ValueError):
                getattr(it, name)
        assert it.finished and not it.iternext()
        it.reset()
        assert int(it.value) == 0
        with it:
            pass
        with pytest.raises(ValueError):
            it.operands


@pytest.mark.parametrize("flags", [[], ["external_loop"]])
@pytest.mark.parametrize("buffersize", [0, 1, 3, 5])
@pytest.mark.parametrize("out", [(2, 1, 1), (1, 3, 1), (1, 1, 2), (2, 1, 2), (1, 1, 1)])
def test_ranged_buffered_reduction(out, buffersize, flags):
    """Every range, against NumPy without buffers."""
    def run(mod, start, end, extra, **kw):
        o = mod.zeros(out, "i8")
        it = mod.nditer([mod.arange(12).reshape(2, 3, 2), o], ["reduce_ok", "ranged", *extra],
                        [["readonly"], ["readwrite"]], **kw)
        it.iterrange = (start, end)
        for x, y in it:
            if y.ndim:
                for i in range(len(y)):  # one element at a time: the chunk repeats an output
                    y[i] += x[i]
            else:
                y[...] += x
        it.close()
        return o.tolist()

    for start in range(12):
        for end in range(start + 1, 13):
            want = run(np, start, end, [], order="C")
            got = run(nm, start, end, ["buffered", *flags], buffersize=buffersize, order="C")
            assert got == want, (start, end)


@pytest.mark.parametrize("flags", [[], ["delay_bufalloc"]])
def test_remove_multi_index_of_a_buffered_iterator(flags):
    def script(mod):
        a = arange(mod, 2, 3)
        it = mod.nditer(a, flags=["buffered", "multi_index", *flags], op_dtypes="f8", casting="safe")
        it.reset()
        it.remove_multi_index()
        return it.ndim, it.shape, [float(x) for x in it]

    same(script)


def test_closed_inner_level():
    i, j = nm.nested_iters(nm.arange(6).reshape(2, 3), [[0], [1]])
    j.close()
    with pytest.raises(ValueError, match="invalid"):
        j.value
    with pytest.raises(ValueError, match="invalid"):
        i.iternext()
