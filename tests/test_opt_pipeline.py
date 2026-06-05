"""Opt-pipeline regression tests.

Validate that Tuppu IR survives a full external `opt` + `llc` pass
once `strip_inliner_lifetime_on_gcroots` is applied between them.
The bug these guard against:

  - opt's inliner inserts `@llvm.lifetime.{start,end}` around
    inlined allocas to enable stack coloring.
  - LLVM's Shadow Stack GC Lowering pass replaces `@llvm.gcroot`'d
    allocas with StackEntry slots — but the lifetime markers stay
    attached, so llc's stack coloring reuses the slot and clobbers
    the StackEntry's `.next` field. The chain leaks at exit.
  - Symptom: gc_fini aborts with
    `tuppu: GC llvm_gc_root_chain leak at exit: chain head=...`

Programs here are chosen to force inlining of a clone helper (`copy
p.lex`) into `main` — that's the smallest pattern that reproducibly
triggers the bug at -O1+. We compile through the full
opt(O1|O2) -> scrub -> llc -> clang pipeline and check both exit
code AND clean stdout (the leak aborts AFTER a partial stdio flush,
losing the second print's output).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tuppu.driver import (
    compile_sources_to_ir,
    dedupe_gcroot_intrinsics,
    scrub_post_opt_ir,
    stdlib_files,
    strip_inliner_lifetime_on_gcroots,
)


REQUIRES_EXTERNAL_TOOLS = pytest.mark.skipif(
    not (shutil.which("opt") and shutil.which("llc") and shutil.which("clang")),
    reason="external opt / llc / clang not on PATH",
)


def _compile_via_opt(src: str, tmp_path: Path, opt_level: str) -> Path:
    """Run the opt+scrub+llc+clang pipeline, returning the binary path.
    The scrub step is the fix under test — omitting it reproduces the
    chain leak."""
    files = stdlib_files() + [tmp_path / "main.tpu"]
    (tmp_path / "main.tpu").write_text(src)
    sources = [(str(p), p.read_text()) for p in files]
    ir = compile_sources_to_ir(sources)
    (tmp_path / "in.ll").write_text(ir)
    subprocess.run(
        ["opt", f"-passes=default<{opt_level}>", "-S",
         str(tmp_path / "in.ll"), "-o", str(tmp_path / "opt.ll")],
        check=True, capture_output=True,
    )
    (tmp_path / "opt.ll").write_text(
        scrub_post_opt_ir((tmp_path / "opt.ll").read_text()),
    )
    subprocess.run(
        ["llc", "-filetype=obj", "-relocation-model=pic",
         str(tmp_path / "opt.ll"), "-o", str(tmp_path / "out.o")],
        check=True, capture_output=True,
    )
    # Build the GC runtime once per test invocation (tmp_path is unique).
    runtime_src = (
        Path(__file__).resolve().parents[1] / "runtime" / "tuppu_gc.c"
    )
    subprocess.run(
        ["clang", "-c", "-O2", "-Wall",
         str(runtime_src), "-o", str(tmp_path / "gc.o")],
        check=True, capture_output=True,
    )
    binary = tmp_path / "prog"
    subprocess.run(
        ["clang", str(tmp_path / "out.o"), str(tmp_path / "gc.o"),
         "-o", str(binary)],
        check=True, capture_output=True,
    )
    return binary


# `copy p.lex` triggers the clone helper for the str-bearing Lex struct;
# the helper has gcroot allocas that get inlined into main by opt. That
# inlined gcroot's slot is what the inliner adds lifetime markers around,
# letting llc's stack coloring corrupt the StackEntry chain pointer.
_MUT_COPY_SRC = (
    "tablet Lex { buf: str, pos: i64 }\n"
    "tablet Parser { lex: Lex, depth: i64 }\n"
    "fn advance(mut l: Lex) { l.pos = l.pos + 1 }\n"
    "fn main() -> i32 {\n"
    "  mut p: Parser = Parser {\n"
    "    lex: Lex { buf: \"hel\" + \"lo\", pos: 0 },\n"
    "    depth: 0,\n"
    "  }\n"
    "  mut l: Lex = copy p.lex\n"
    "  advance(l)\n"
    "  p.lex = l\n"
    "  println(p.lex.buf)\n"
    "  println(p.lex.pos)\n"
    "  0\n"
    "}\n"
)


@REQUIRES_EXTERNAL_TOOLS
@pytest.mark.parametrize("level", ["O1", "O2"])
def test_mut_copy_survives_opt(tmp_path, level):
    binary = _compile_via_opt(_MUT_COPY_SRC, tmp_path, level)
    r = subprocess.run([str(binary)], capture_output=True, timeout=30)
    assert r.returncode == 0, (
        f"binary exited {r.returncode}; stderr=\n{r.stderr.decode()}"
    )
    assert r.stdout == b"hello\n1\n", (
        f"unexpected stdout: {r.stdout!r}; the leak aborts mid-flush, "
        f"truncating output to b'hello\\n'"
    )
    assert b"llvm_gc_root_chain leak" not in r.stderr, (
        f"chain leak still present: {r.stderr.decode()}"
    )


@REQUIRES_EXTERNAL_TOOLS
def test_strip_is_idempotent():
    # Apply the scrub twice; result should match a single application.
    ir = compile_sources_to_ir([
        ("<main>", _MUT_COPY_SRC),
    ])
    once = scrub_post_opt_ir(ir)
    twice = scrub_post_opt_ir(once)
    assert once == twice


@REQUIRES_EXTERNAL_TOOLS
def test_linked_list_survives_O2(tmp_path):
    # Real example that reproduces both bugs the scrub addresses:
    # (1) lifetime-on-gcroot chain corruption from inlining the clone
    # helper for the Cons{head,tail} struct, and (2) duplicate gcroot
    # intrinsics from jump-threading the `while cur != lost` loop.
    # Pre-fix: llc segfaults inside Shadow Stack GC Lowering on @main.
    src = (Path(__file__).resolve().parents[1]
           / "examples" / "linked_list.tpu").read_text()
    binary = _compile_via_opt(src, tmp_path, "O2")
    r = subprocess.run([str(binary)], capture_output=True, timeout=30)
    assert r.returncode == 0, (
        f"binary exited {r.returncode}; stderr=\n{r.stderr.decode()}"
    )
    assert r.stdout.startswith(b"length: 5\n"), (
        f"unexpected stdout head: {r.stdout[:80]!r}"
    )
    assert b"99 not in list" in r.stdout
    assert b"llvm_gc_root_chain leak" not in r.stderr


def test_dedupe_drops_repeated_gcroot():
    # Synthetic IR with the shape jump threading produces: two gcroot
    # intrinsics referencing the same slot in different basic blocks.
    # The dedupe should keep one and drop the other.
    ir_in = """\
define void @f() gc "shadow-stack" {
entry:
  %slot = alloca ptr
  br i1 true, label %a, label %b
a:
  call void @llvm.gcroot(ptr %slot, ptr null)
  ret void
b:
  call void @llvm.gcroot(ptr %slot, ptr null)
  ret void
}

declare void @llvm.gcroot(ptr, ptr)
"""
    out = dedupe_gcroot_intrinsics(ir_in)
    # Exactly one @llvm.gcroot call line remains.
    gcr_calls = sum(
        1 for ln in out.splitlines()
        if "call void @llvm.gcroot" in ln
    )
    assert gcr_calls == 1, out


def test_dedupe_is_per_function():
    # Two functions, each with one gcroot for `%slot`. Dedupe must
    # preserve both — slot names are function-scoped.
    ir_in = """\
define void @f() gc "shadow-stack" {
entry:
  %slot = alloca ptr
  call void @llvm.gcroot(ptr %slot, ptr null)
  ret void
}

define void @g() gc "shadow-stack" {
entry:
  %slot = alloca ptr
  call void @llvm.gcroot(ptr %slot, ptr null)
  ret void
}

declare void @llvm.gcroot(ptr, ptr)
"""
    out = dedupe_gcroot_intrinsics(ir_in)
    gcr_calls = sum(
        1 for ln in out.splitlines()
        if "call void @llvm.gcroot" in ln
    )
    assert gcr_calls == 2, out


@REQUIRES_EXTERNAL_TOOLS
def test_strip_preserves_non_gcroot_lifetimes(tmp_path):
    # A lifetime marker on an alloca NOT referenced by gcroot must
    # survive — the scrub is targeted at the gcroot conflict only,
    # general stack coloring elsewhere is fine.
    ir_in = """\
define void @no_roots() {
entry:
  %x = alloca i8
  call void @llvm.lifetime.start.p0(i64 1, ptr %x)
  call void @llvm.lifetime.end.p0(i64 1, ptr %x)
  ret void
}

define void @with_root() gc "shadow-stack" {
entry:
  %slot = alloca ptr
  call void @llvm.gcroot(ptr %slot, ptr null)
  call void @llvm.lifetime.start.p0(i64 8, ptr %slot)
  call void @llvm.lifetime.end.p0(i64 8, ptr %slot)
  ret void
}

declare void @llvm.gcroot(ptr, ptr)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)
"""
    out = strip_inliner_lifetime_on_gcroots(ir_in)
    # @no_roots's call survives, @with_root's call is stripped.
    # Count only `call` lines so the matching `declare` doesn't confuse
    # the substring tally.
    call_start = sum(
        1 for ln in out.splitlines()
        if "call void @llvm.lifetime.start" in ln
    )
    call_end = sum(
        1 for ln in out.splitlines()
        if "call void @llvm.lifetime.end" in ln
    )
    assert call_start == 1, out
    assert call_end == 1, out
