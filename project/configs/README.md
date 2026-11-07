Configuration files are JSON. `env.sh` sets Hugging Face cache paths to a
writable shared directory and disables the Xet backend. Training configs are
identical for all three supervision methods except for the `method` field, to
keep optimization settings fair.
