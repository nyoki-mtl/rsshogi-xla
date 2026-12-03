.PHONY: help check check-xla format format-check lint test test-rust doc reference docs

help:
	@echo "Targets: check check-xla format format-check lint test doc reference docs"

check: format-check lint test doc reference

# PJRT プラグインを使う検査。RSSHOGI_XLA_PJRT_PLUGIN にプラグインの共有ライブラリを指定する。
check-xla:
	@test -n "$$RSSHOGI_XLA_PJRT_PLUGIN" || (echo "RSSHOGI_XLA_PJRT_PLUGIN is not set" >&2; exit 1)
	cargo test --locked --release -p rsshogi-xla -- --ignored --test-threads=1
	cargo run --locked --release -p rsshogi-xla --example pjrt_connection

format:
	cargo fmt --all

format-check:
	cargo fmt --all -- --check

lint:
	cargo clippy --workspace --all-targets --all-features --locked -- -D warnings

test: test-rust

test-rust:
	cargo test --workspace --all-targets --all-features --locked
	cargo test --workspace --doc --all-features --locked

doc:
	cargo doc --workspace --no-deps --all-features --locked

reference:
	cargo run --locked -p rsshogi-xla --example reference_position

docs:
	mdbook build docs/book
