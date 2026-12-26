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
be readable files. From creation, even before the first message is written,
the source reserves its filename and requires its ancestors to remain
directories. An alias or either file occupying a directory needed by the
other returns `BranchExportError::SourceConflict` before creating parents.
A failed export preserves the previous destination. Success returns its
absolute path.
Exported sessions can contain personal history.
