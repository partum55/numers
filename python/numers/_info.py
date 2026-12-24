"""``numers.info``."""


def _array_info(a, output):
    import sys
    flags = a.flags
    print(f"class:  {type(a).__name__}\nshape:  {a.shape}\nstrides:  {a.strides}\nitemsize:  {a.itemsize}\n"
          f"aligned:  {flags['ALIGNED']}\ncontiguous:  {flags['C_CONTIGUOUS']}\n"
          f"fortran:  {flags['F_CONTIGUOUS'] and not flags['C_CONTIGUOUS']}\n"
          f"data pointer: {hex(a.__array_interface__['data'][0])}\nbyteorder:  {sys.byteorder}\nbyteswap:  False\n"
          f"type: {a.dtype}", file=output)


def _find(name, module, seen):
    """``(module name, object)`` for each public ``name`` in ``module`` and the numers modules below it."""
    import types
    seen.add(module)
    if name in vars(module):
        yield module.__name__, vars(module)[name]
    for m in list(vars(module).values()):
        if isinstance(m, types.ModuleType) and m.__name__.startswith("numers") and m not in seen:
            yield from _find(name, m, seen)


def _wrap(name, signature, width):
    """``name`` and its signature, in lines of about ``width`` characters."""
    first, *rest = signature.split(", ")
    lines = [name + first]
    for part in rest:
        if len(lines[-1]) + len(part) + 2 > width:
            lines[-1] += ","
            lines.append(" " * (len(name) + 1) + part)
        else:
            lines[-1] += ", " + part
    return "\n".join(lines)


def info(object=None, maxwidth=76, output=None, toplevel="numers"):
    """Prints the documentation of a function, class or module, found by name if a string is given, or the
    memory layout of an array.

    See https://numpy.org/doc/stable/reference/generated/numpy.info.html"""
    import importlib
    import inspect
    import pydoc

    from ._numers import Array
    if object is None:
        object = info
    if isinstance(object, Array):
        _array_info(object, output)
        return
    if isinstance(object, str):
        found = []
        for place, obj in _find(object, importlib.import_module(toplevel), set()):
            if any(obj is o for o in found):
                print(f"\n     *** Repeat reference found in {place} *** ", file=output)
            else:
                print(f"     *** Found in {place} ***", file=output)
                info(obj, maxwidth, output)
                print("-" * maxwidth, file=output)
            found.append(obj)
        print(f"\n     *** Total of {len(found)} references found. ***" if found else f"Help for {object} not found.",
              file=output)
        return
    if inspect.isroutine(object) or inspect.isclass(object):
        try:
            signature = str(inspect.signature(object))
        except (TypeError, ValueError):
            signature = "()"
        name = object.__name__
        print(" " + _wrap(name, signature, maxwidth) + "\n", file=output)
    print(inspect.getdoc(object), file=output)
    if inspect.isclass(object):
        methods = [m for m in pydoc.allmethods(object) if not m.startswith("_")]
        if methods:
            print("\n\nMethods:\n", file=output)
        for m in methods:
            print(f"  {m}  --  {pydoc.splitdoc(inspect.getdoc(getattr(object, m)) or 'None')[0]}", file=output)
