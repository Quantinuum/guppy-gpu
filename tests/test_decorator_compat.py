from guppy_gpu import decorator


def test_register_type_member_uses_new_api(monkeypatch):
    calls = []

    class DefStore:
        def register_type_member(self, *args):
            calls.append(("register_type_member", args))

        def register_impl(self, *args):
            calls.append(("register_impl", args))

    monkeypatch.setattr(decorator, "DEF_STORE", DefStore())

    decorator.register_type_member("type-id", "member", "member-id")

    assert calls == [("register_type_member", ("type-id", "member", "member-id"))]


def test_register_type_member_falls_back_to_register_impl(monkeypatch):
    calls = []

    class DefStore:
        def register_impl(self, *args):
            calls.append(("register_impl", args))

    monkeypatch.setattr(decorator, "DEF_STORE", DefStore())

    decorator.register_type_member("type-id", "member", "member-id")

    assert calls == [("register_impl", ("type-id", "member", "member-id"))]


def test_custom_function_def_filters_kwargs_for_old_signature(monkeypatch):
    class CustomFunctionDef:
        def __init__(
            self,
            *,
            id,
            name,
            defined_at,
            ty,
            call_checker,
            call_compiler,
            higher_order_value,
            higher_order_func_id,
            has_signature,
        ):
            self.kwargs = {
                "id": id,
                "name": name,
                "defined_at": defined_at,
                "ty": ty,
                "call_checker": call_checker,
                "call_compiler": call_compiler,
                "higher_order_value": higher_order_value,
                "higher_order_func_id": higher_order_func_id,
                "has_signature": has_signature,
            }

    monkeypatch.setattr(decorator, "CustomFunctionDef", CustomFunctionDef)

    result = decorator.custom_function_def(
        "id",
        "name",
        "defined_at",
        "ty",
        "call_checker",
        "call_compiler",
        True,
        "higher_order_func_id",
        True,
    )

    assert result.kwargs == {
        "id": "id",
        "name": "name",
        "defined_at": "defined_at",
        "ty": "ty",
        "call_checker": "call_checker",
        "call_compiler": "call_compiler",
        "higher_order_value": True,
        "higher_order_func_id": "higher_order_func_id",
        "has_signature": True,
    }


def test_custom_function_def_includes_has_var_args_when_supported(monkeypatch):
    class CustomFunctionDef:
        def __init__(
            self,
            *,
            id,
            name,
            defined_at,
            ty,
            call_checker,
            call_compiler,
            higher_order_value,
            higher_order_func_id,
            has_var_args,
            has_signature,
        ):
            self.kwargs = {
                "id": id,
                "name": name,
                "defined_at": defined_at,
                "ty": ty,
                "call_checker": call_checker,
                "call_compiler": call_compiler,
                "higher_order_value": higher_order_value,
                "higher_order_func_id": higher_order_func_id,
                "has_var_args": has_var_args,
                "has_signature": has_signature,
            }

    monkeypatch.setattr(decorator, "CustomFunctionDef", CustomFunctionDef)

    result = decorator.custom_function_def(
        "id",
        "name",
        "defined_at",
        "ty",
        "call_checker",
        "call_compiler",
        True,
        "higher_order_func_id",
        True,
    )

    assert result.kwargs == {
        "id": "id",
        "name": "name",
        "defined_at": "defined_at",
        "ty": "ty",
        "call_checker": "call_checker",
        "call_compiler": "call_compiler",
        "higher_order_value": True,
        "higher_order_func_id": "higher_order_func_id",
        "has_var_args": False,
        "has_signature": True,
    }
