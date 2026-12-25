# ovo-session

Append-only JSONL session storage and projection for the ovo agent harness,
a port of pi's `session-manager.ts`.

`Session::serialize_branch` serializes the active branch as a portable
linear version 3 JSONL document: a fresh session header keeps the session id
and cwd, entries keep their ids and other fields, and the parent chain is
rewritten in root-to-leaf order. Export-only trailing entries receive the
final parent and export timestamp from their factory and must form one valid,
duplicate-free continuation of the branch. Serialization never mutates the
source tree.

`SessionManager::export_jsonl` publishes that document for file-backed and
in-memory sessions. Relative destinations resolve against the caller-supplied
working directory, a leading `~` resolves against the caller-supplied home,
and the default destination is `session-<ISO timestamp with ':' and '.'
replaced by '-'>.jsonl` in that working directory. Parents are created
recursively, and the file is written through a private
temporary sibling before an atomic replacement. Existing destinations must
be readable files and must not alias the source session file.
Errors before replacement leave the previous destination untouched, and the
returned path is absolute. Exported sessions can contain personal history.
