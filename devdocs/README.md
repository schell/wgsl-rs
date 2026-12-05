# wgsl-rs devdocs

Internal developer documentation. Operator-facing material lives in `book/` (mdBook,
CI-checked); decisions land in `DEVLOG.md`. Everything here is internal design, kept
out of the rendered manual.

| Document | Status | About |
|---|---|---|
| [syn-first-rehome.md](syn-first-rehome.md) | Agreed 2026-12-04, implementation open | Design for [wgslrs-20](#beads/wgslrs-20): module source text is the artifact, the gate visitor is the proof of subset, the owned AST/IR layers are deleted, and templates dissolve into runtime-traversal monomorphization |
