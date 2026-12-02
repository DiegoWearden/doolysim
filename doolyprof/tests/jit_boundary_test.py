"""What the tracer hands to code outside PyTorch (tracer/hooks.py).

FlashAttention 4 (vLLM's vllm_flash_attn/cute) compiles CuTe DSL kernels with cute.compile and
launches what it returns; a TaintedInt sliding window failed the compile ("unable to convert ...
to Numeric"), so tainted scalars are unwrapped there as they are at Triton launches.
FlashAttention 3's _vllm_fa3_C::fwd returns Tensor[] with undefined entries ([out, lse, None,
None]); converting that list back to C++ after TaintedTensor's dispatch failed, so ops returning
Tensor[] go to the dispatch directly.

Runs directly: ``python doolyprof/tests/jit_boundary_test.py``. CPU only.
"""
import collections
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import torch  # noqa: E402

from doolyprof.tracer import hooks  # noqa: E402
from doolyprof.tracer.hooks import install_hooks  # noqa: E402

install_hooks()

from doolyprof.tracer import enable_taint_tracking  # noqa: E402
from doolyprof.tracer.tensor import TaintedTensor  # noqa: E402
from doolyprof.tracer.types import DimTaint, Taint, TaintedFloat, TaintedInt  # noqa: E402

enable_taint_tracking()

WINDOW = TaintedInt(4096, Taint("MODEL_CONFIG"))


def test_strip_keeps_containers_without_tainted_scalars():
    size = torch.Size([3, 4])
    assert hooks._strip_tainted_scalars(size) is size  # torch.Size(*items) would fail
    Pair = collections.namedtuple("Pair", "a b")
    plain = Pair(None, 2)
    assert hooks._strip_tainted_scalars(plain) is plain
    args = [1, (2, 3), {"k": 4}]
    assert hooks._strip_tainted_scalars(args) is args
    got = hooks._strip_tainted_scalars((WINDOW, Pair(WINDOW, 1), [TaintedFloat(0.5, Taint("MODEL_CONFIG"))]))
    assert got == (4096, Pair(4096, 1), [0.5]), got
    assert type(got[0]) is int and type(got[1]) is Pair and type(got[1].a) is int and type(got[2][0]) is float


SEEN = []


class FakeCompile:
    """Stands in for cute.compile: an object that also takes options as compile[...]."""
    def __getitem__(self, options):
        return FakeCompile()

    def __call__(self, kernel, *args):
        SEEN.append(("compile", [type(a) for a in args]))

        def launch(*a):
            SEEN.append(("launch", [type(x) for x in a]))
            return "launched"
        launch.name = "fake kernel"
        return launch


def test_cute_compile_and_launch_get_plain_scalars():
    cute = types.SimpleNamespace(compile=FakeCompile())
    hooks._patch_cute_compile(cute)
    try:
        SEEN.clear()
        kernel = cute.compile(object(), WINDOW, 0, None)
        assert kernel(WINDOW, TaintedFloat(0.125, Taint("MODEL_CONFIG"))) == "launched"
        assert kernel.name == "fake kernel"  # the compiled kernel's own attributes stay reachable
        cute.compile["--opt"](object(), WINDOW)  # an options instance is patched too
        assert SEEN == [("compile", [int, int, type(None)]), ("launch", [int, float]), ("compile", [int])], SEEN
    finally:
        hooks._unpatch_cute_compile(cute)
    SEEN.clear()
    cute.compile(object(), WINDOW)
    assert SEEN == [("compile", [TaintedInt])], SEEN


def test_cute_plain_function_compile():
    def compile_(kernel, *args):
        SEEN.append(("compile", [type(a) for a in args]))
        return None
    cute = types.SimpleNamespace(compile=compile_)
    hooks._patch_cute_compile(cute)
    SEEN.clear()
    assert cute.compile(object(), WINDOW) is None
    assert SEEN == [("compile", [int])], SEEN
    hooks._unpatch_cute_compile(cute)
    assert cute.compile is compile_


LIB = torch.library.Library("dooly_jit_test", "DEF")
LIB.define("pieces(Tensor x) -> Tensor[]")
LIB.impl("pieces", lambda x: [x + 1, x * 2], "CompositeExplicitAutograd")


def test_tensor_list_ops_found_by_schema():
    assert hooks._tensor_list_overload(torch.ops.dooly_jit_test.pieces) is torch.ops.dooly_jit_test.pieces.default
    assert hooks._tensor_list_overload(torch.ops.dooly_jit_test.pieces.default) is not None
    assert hooks._tensor_list_overload(torch.ops.aten.add) is None  # several overloads
    assert hooks._tensor_list_overload(torch.ops.aten.relu.default) is None  # returns Tensor
    assert hooks._tensor_list_overload(torch.nn.functional.relu) is None  # not an op


def _check_pieces(out):
    assert isinstance(out, list) and len(out) == 2, out
    assert all(isinstance(o, TaintedTensor) for o in out), [type(o) for o in out]
    assert torch.equal(torch.Tensor(out[0].detach()), torch.ones(5, 3))
    dims = [str(getattr(d, "taint", d)) for d in out[1]._dim_taints]
    assert dims[0] == "NUM_TOKS", dims


def test_tensor_list_op_on_tainted_tensor():
    x = TaintedTensor(torch.zeros(5, 3), (DimTaint.from_taint(Taint("NUM_TOKS")), None))
    _check_pieces(torch.ops.dooly_jit_test.pieces(x))  # through __torch_function__
    _check_pieces(torch.ops.dooly_jit_test.pieces.default(x))
    with torch._C.DisableTorchFunction():  # as inside a custom op's body
        _check_pieces(torch.ops.dooly_jit_test.pieces(x))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
