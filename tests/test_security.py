"""Segurança do sandbox AST (Cortex 2.1.0).

A validação da 2.0 bloqueava import/eval/open, mas deixava passar acesso a
atributos dunder — a via clássica de fuga de sandboxes Python
(().__class__.__bases__[0].__subclasses__() expõe a hierarquia de classes e,
a partir dela, subclasses com acesso a os/subprocess).
"""

import asyncio

from cortex.core.schemas import ToolCallRequest
from cortex.tools.registry import ToolRegistry


def _run(code: str):
    registry = ToolRegistry()
    return asyncio.run(
        registry.execute(ToolCallRequest(tool_name="python_ast_sandbox", arguments={"code": code}))
    )


def test_sandbox_blocks_dunder_class_escape():
    res = _run("x = ().__class__.__bases__[0].__subclasses__()")
    assert res.success is False
    assert "PermissionError" in (res.error or "")


def test_sandbox_blocks_dunder_attribute_on_any_object():
    res = _run("x = [].__class__")
    assert res.success is False
    assert "PermissionError" in (res.error or "")


def test_sandbox_blocks_dunder_name_access():
    res = _run("b = __builtins__")
    assert res.success is False
    assert "PermissionError" in (res.error or "")


def test_sandbox_blocks_private_attribute_access():
    res = _run("x = 'abc'._secret")
    assert res.success is False
    assert "PermissionError" in (res.error or "")


def test_sandbox_still_allows_public_attribute_access():
    res = _run("r = math.sqrt(16)\nj = json.dumps({'a': 1})")
    assert res.success is True
    assert "4.0" in str(res.output)


def test_sandbox_still_allows_underscore_loop_variable():
    res = _run("total = 0\nfor _ in range(3):\n    total += 1")
    assert res.success is True
    assert "3" in str(res.output)


def test_sandbox_still_blocks_import_and_open():
    assert _run("import os").success is False
    assert _run("f = open('/etc/passwd')").success is False
    assert _run("eval('1+1')").success is False
