"""The first problem of a record a contract refuses, as one line: the field it sits at, when it sits at one, and pydantic's words."""

from pydantic import ValidationError


def first_problem(error: ValidationError) -> str:
    """The first problem of a record outside its contract, with the field it sits at when it sits at one."""

    first = error.errors()[0]
    where = ".".join(str(part) for part in first["loc"])
    if where == "":
        return first["msg"]

    return f"{where}: {first['msg']}"
