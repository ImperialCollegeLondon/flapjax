from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields, is_dataclass
from typing import Any, Protocol, Self, TypeVar, cast

from jax import Array, tree_util
from jax import numpy as jnp


class SupportsPytree(Protocol):
    def _dynamic_names(self) -> Sequence[str]: ...

    def _static_names(self) -> Sequence[str]: ...


T = TypeVar("T", bound=SupportsPytree)


def make_pytree[T](cls: type[T]) -> type[T]:
    """
    Register a class as a JAX pytree.

    When applying to classes, define ``_static: ClassVar[tuple[str, ...]]``, listing
    field names whose values are hashable / non-traced. Dynamic children are
    auto-derived from ``vars(self)`` at flatten time. Instance attributes set
    outside ``__init__`` become part of the pytree structure.

    """
    static_attr = getattr(cls, "_static", None)

    if isinstance(static_attr, tuple):
        static_names: tuple[str, ...] = tuple(static_attr)  # type: ignore[arg-type]
        static_set = frozenset(static_names)

        def flatten_func(self: T) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            state = vars(self)
            dynamic_names = tuple(k for k in state if k not in static_set)
            children = tuple(state[k] for k in dynamic_names)
            static_vals = tuple(state[k] for k in static_names)
            return children, (dynamic_names, static_vals)

        def unflatten_func(aux_data: tuple[Any, ...], children: tuple[Any, ...]) -> T:
            dynamic_names, static_vals = aux_data
            obj = cls.__new__(cls)
            for name, val in zip(dynamic_names, children):
                setattr(obj, name, val)
            for name, val in zip(static_names, static_vals):
                setattr(obj, name, val)
            return obj

    else:
        raise TypeError(
            f"@make_pytree on {cls.__name__}: needs a `_static: "
            f"ClassVar[tuple[str, ...]]` class attribute"
        )

    tree_util.register_pytree_node(cls, flatten_func, unflatten_func)
    return cls


def check_type(obj: Any, type_: type) -> None:
    if not isinstance(obj, type_):
        raise TypeError(f"Expected {type_}, but got {obj}.")


def dv_or[V](dv_val: V | None, fallback: V) -> V:
    r"""
    Return``dv_val`` if it is not None, otherwise return ``fallback``. Used to collapse the
    ``dv.x if dv.x is not None else self.x`` calls when combining two classes of design variables.
    """
    return dv_val if dv_val is not None else fallback


class Keep:
    r"""
    Sentinel type for leaving design variables at their current value.

    A distinct sentinel is needed because ``None`` is already a meaningful value for several
    design variables.
    """

    _instance: Keep | None = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cast(Self, cls._instance)

    def __repr__(self) -> str:
        return "KEEP"

    def __bool__(self) -> bool:
        raise TypeError(
            "The KEEP sentinel has no truth value; compare with `is KEEP` instead."
        )


KEEP = Keep()
r"""Sentinel meaning "reuse the value currently held by the object"."""


def keep_or[V](value: V | Keep, current: V) -> V:
    r"""
    Resolve a possible sentinel design variable against the value currently held by the object.
    :param value: Supplied value, or :data:`KEEP` to reuse ``current``.
    :param current: Value currently held by the object.
    :return: ``current`` if ``value`` is :data:`KEEP`, otherwise ``value``.
    """
    return current if isinstance(value, Keep) else value


def keep_or_required[V](value: V | Keep, current: V | None, name: str) -> V:
    r"""
    Resolve a sentinel design variable which has no meaningful unset value.
    :param value: Supplied value, or :data:`KEEP` to reuse ``current``.
    :param current: Value currently held by the object, read from its private backing field so that an
    unset design variable is reported here rather than raising on the read.
    :param name: Design variable name, used in the error message.
    :return: ``current`` if ``value`` is :data:`KEEP`, otherwise ``value``.
    """
    if not isinstance(value, Keep):
        if value is None:
            raise ValueError(
                f"{name} has no meaningful `None` value; pass `KEEP` to leave it unchanged"
            )
        return value
    if current is None:
        raise ValueError(f"{name} has not been set, so it must be supplied here")
    return current


def dv_or_keep[V](dv_val: V | None) -> V | Keep:
    r"""
    Map a design variable entry which was not requested (``None``) onto :data:`KEEP`, so that the value
    currently held by the object is reused rather than read eagerly.
    """
    return KEEP if dv_val is None else dv_val


def pytree_clone[V](obj: V) -> V:
    r"""
    Cheap clone of a pytree-registered object
    """
    leaves, treedef = tree_util.tree_flatten(obj)
    return tree_util.tree_unflatten(treedef, leaves)


def shallow_as_dict(obj: Any) -> dict[str, Any]:
    if not is_dataclass(obj):
        raise TypeError("object must be a dataclass")
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def index_to_arr(
        index: int | Array | Sequence[int] | slice | None, n_entries: int
) -> Array:
    r"""
    Convert an input index to an Array index.
    :param index: Index to apply to a sequence
    :param n_entries: Number of entries in the full un-indexed sequence
    :return: Array index corresponding to the input index
    """
    if isinstance(index, slice):
        return jnp.arange(n_entries)[index]
    elif isinstance(index, Sequence):
        return jnp.array(index)
    elif isinstance(index, Array):
        return index
    elif isinstance(index, int):
        return jnp.array([index])
    elif index is None:
        return jnp.arange(n_entries)
    else:
        raise TypeError("index must be a slices, sequence of ints, or Array")


def nested_list_to_tuple(a: list[Any]) -> tuple[Any, ...]:
    r"""
    Convert nested lists to nested tuples.
    """

    def inner_func(a_: Any) -> Any:
        try:
            return tuple(nested_list_to_tuple(i) for i in a_)
        except TypeError:
            return a_

    return inner_func(a)


class RequiredAttr[V]:
    r"""
    Descriptor for an attribute that must be assigned before it can be read.

    Replaces the repeated ``@property`` / ``@<name>.setter`` pair that raises when the backing
    value is still ``None``.

    The value is stored under ``_<name>``, so pytree flattening (which walks ``vars(self)``) and
    any existing direct access to the private field are unaffected.

    :param message: Optional override for the error raised when the attribute is unset.
    """

    def __init__(self, message: str | None = None) -> None:
        self._message = message

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name
        self._private = f"_{name}"

    def __get__(self, obj: Any, objtype: type | None = None) -> V:
        if obj is None:
            return self  # type: ignore[return-value]
        value = getattr(obj, self._private, None)
        if value is None:
            raise ValueError(self._message or f"{self._name} has not been set")
        return value

    def __set__(self, obj: Any, value: V | None) -> None:
        setattr(obj, self._private, value)
