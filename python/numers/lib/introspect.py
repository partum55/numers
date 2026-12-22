"""``numpy.lib.introspect``: which CPU features the functions use."""

__all__ = ["opt_func_info"]


def opt_func_info(func_name=None, signature=None):
    """The CPU features chosen function by function: none, as all loops of numers use the same ones.

    See https://numpy.org/doc/stable/reference/generated/numpy.lib.introspect.opt_func_info.html"""
    return {}
