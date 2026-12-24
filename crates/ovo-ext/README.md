# ovo-ext

Statically linked Rust extensions run with the host's trust and permissions.
There is no stable Rust ABI. Give each factory a stable public id and pass it
to `Runner::load`. The runner awaits linked extensions in host order and then
built-ins. Returning an error discards the whole factory's registrations and
adds an owner and operation to `Runner::diagnostics`.
