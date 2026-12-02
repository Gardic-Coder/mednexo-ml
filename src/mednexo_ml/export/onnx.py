"""Exportación a ONNX."""

from __future__ import annotations

from pathlib import Path


def build_smoke_model(path: str | Path) -> Path:
    """Crea un ONNX trivial (``output = input + 1``) para validar el pipeline.

    No es un modelo clínico: solo comprueba que el formato, el checker y el
    flujo de artefactos funcionan antes de entrenar nada de verdad.
    """
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError as exc:  # pragma: no cover - depende del extra dev
        raise ImportError("falta 'onnx'. Instala con: pip install -e '.[dev]'") from exc

    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 4])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
    bias = helper.make_tensor("bias", TensorProto.FLOAT, [1, 4], [1.0, 1.0, 1.0, 1.0])
    node = helper.make_node("Add", ["input", "bias"], ["output"])
    graph = helper.make_graph([node], "mednexo_smoke", [inp], [out], [bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(target))
    return target
