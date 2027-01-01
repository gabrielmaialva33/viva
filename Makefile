# VIVA Makefile - Sentient Digital Life
# =====================================

.PHONY: all build nif test clean run dev epic bench serve format lint check docs deps help site village stop glands-cpu jolt native-inheritance

# Colors
GREEN  := \033[0;32m
YELLOW := \033[0;33m
CYAN   := \033[0;36m
RESET  := \033[0m

# Erlang include path
ERL_INCLUDE := $(shell erl -eval 'io:format("~s", [code:lib_dir(erts, include)])' -s init stop -noshell 2>/dev/null)
ERL_INTERFACE := $(shell erl -eval 'io:format("~s", [code:lib_dir(erl_interface, include)])' -s init stop -noshell 2>/dev/null)
ERL_ROOT := $(shell erl -eval 'io:format("~s", [code:root_dir()])' -s init stop -noshell 2>/dev/null)

# Compiler flags
CC := gcc
CFLAGS := -O3 -mavx2 -mfma -fPIC -Wall -Wextra
LDFLAGS := -shared

# cudarc 0.19 has no CUDA 13.5 bindings yet; the 13.4 ones work with it.
CUDA_PATH ?= /opt/cuda
CUDA_TOOLKIT := $(shell sed -n 's/^\#define CUDA_VERSION *//p' $(CUDA_PATH)/include/cuda.h 2>/dev/null)
ifeq ($(CUDA_TOOLKIT),13050)
export CUDARC_CUDA_VERSION ?= 13040
endif

# Paths
C_SRC := native/c
PRIV := priv
GLEAM_DIRS := src test site/live/src site/live/test

# The version of Biome is the one in the first line of biome.json.
BIOME := npx --yes @biomejs/biome@$(shell sed -n 's|.*/schemas/\([0-9.]*\)/.*|\1|p' biome.json)

# Default target
all: build

# =============================================================================
# BUILD
# =============================================================================

## Build NIF and Gleam project
build: nif burn
	@echo "$(CYAN)[BUILD]$(RESET) Compiling Gleam..."
	@gleam build
	@$(MAKE) copy-nifs

## Build SIMD NIF
nif: $(PRIV)/viva_simd_nif.so

$(PRIV)/viva_simd_nif.so: $(C_SRC)/viva_simd_nif.c
	@mkdir -p $(PRIV)
	@echo "$(CYAN)[NIF]$(RESET) Compiling SIMD NIF..."
	@$(CC) $(CFLAGS) -I$(ERL_INCLUDE) -I$(ERL_ROOT)/usr/include -I$(ERL_INTERFACE) $(LDFLAGS) -o $@ $<

## Build viva_burn Rust NIF (GPU-accelerated neural ops)
burn:
	@echo "$(CYAN)[BURN]$(RESET) Compiling Rust NIF (CUDA/GPU)..."
	@cd native/viva_burn && cargo build --release
	@mkdir -p $(PRIV)
	@cp native/viva_burn/target/release/libviva_burn.so $(PRIV)/viva_burn.so
	@echo "$(GREEN)[BURN]$(RESET) viva_burn.so ready"

## Build viva_glands Rust NIF without CUDA dependencies
glands-cpu:
	@echo "$(CYAN)[GLANDS]$(RESET) Compiling Rust NIF (CPU)..."
	@cd native/viva_glands && cargo build --release --no-default-features --features avx2 -j 4
	@mkdir -p $(PRIV)/native
	@cp native/viva_glands/target/release/libviva_glands.so $(PRIV)/native/libviva_glands.so
	@echo "$(GREEN)[GLANDS]$(RESET) libviva_glands.so ready"

## Build viva_jolt Rust NIF (Jolt Physics, CPU; needs a C++17 compiler, CMake and libclang)
jolt:
	@echo "$(CYAN)[JOLT]$(RESET) Compiling Rust NIF (Jolt Physics)..."
	@cd native/viva_jolt && cargo build --release --locked
	@mkdir -p $(PRIV)/native
	@cp native/viva_jolt/target/release/libviva_jolt.so $(PRIV)/native/libviva_jolt.so
	@echo "$(GREEN)[JOLT]$(RESET) libviva_jolt.so ready"

## Build the inheritance experiment as a program, for --engine=native (CPU, not a NIF)
native-inheritance:
	@echo "$(CYAN)[NATIVE]$(RESET) Compiling viva_inheritance..."
	@cd native/viva_inheritance && cargo build --release --locked
	@mkdir -p $(PRIV)/native
	@install native/viva_inheritance/target/release/viva_inheritance $(PRIV)/native/viva_inheritance
	@echo "$(GREEN)[NATIVE]$(RESET) $(PRIV)/native/viva_inheritance ready"

## Copy NIFs to build output
copy-nifs:
	@mkdir -p build/dev/erlang/viva/priv
	@cp $(PRIV)/*.so build/dev/erlang/viva/priv/ 2>/dev/null || true
	@if [ -d $(PRIV)/native ]; then \
		mkdir -p build/dev/erlang/viva/priv/native; \
		cp $(PRIV)/native/*.so build/dev/erlang/viva/priv/native/ 2>/dev/null || true; \
	fi

## Download dependencies
deps:
	@echo "$(CYAN)[DEPS]$(RESET) Downloading dependencies..."
	@gleam deps download

# =============================================================================
# RUN
# =============================================================================

## Run VIVA simulation (20 ticks)
run: build
	@gleam run

## Run VIVA with custom ticks: make run-n TICKS=100
run-n: build
	@gleam run -- --ticks=$(TICKS) --hz=10

## Run epic simulation (all 7 pillars)
epic: build
	@gleam run -- epic --vivas=5 --ticks=200

## Run VIVA server (background, telemetry on :8080)
serve: build
	@echo "$(GREEN)[VIVA]$(RESET) Starting server on http://localhost:8080"
	@echo "$(YELLOW)[VIVA]$(RESET) Press Ctrl+C to stop"
	@gleam run -- --ticks=999999 --hz=1

## Stop any running VIVA processes
stop:
	@echo "$(YELLOW)[STOP]$(RESET) Killing VIVA processes..."
	@pkill -f "beam.smp.*viva" 2>/dev/null || true
	@echo "$(GREEN)[STOP]$(RESET) Done"

# =============================================================================
# TEST & QUALITY
# =============================================================================

## Run all tests
test: build
	@echo "$(CYAN)[TEST]$(RESET) Running tests..."
	@gleam test

## Run benchmarks
bench: build
	@echo "$(CYAN)[BENCH]$(RESET) Running benchmarks..."
	@gleam run -- bench

## Type check
check:
	@echo "$(CYAN)[CHECK]$(RESET) Type checking..."
	@gleam check

## Format code
format:
	@echo "$(CYAN)[FORMAT]$(RESET) Formatting code..."
	@gleam format $(GLEAM_DIRS)
	@$(BIOME) check --write

## Check the format of the Gleam code, and the format and lint of the site's JavaScript, CSS and JSON (biome.json)
lint:
	@gleam format --check $(GLEAM_DIRS)
	@$(BIOME) ci --error-on-warnings

# =============================================================================
# DOCS & SITE
# =============================================================================

## Generate documentation
docs:
	@echo "$(CYAN)[DOCS]$(RESET) Generating documentation..."
	@gleam docs build

## Assemble the public site in dist/, as GitHub Pages does
site: docs
	@echo "$(CYAN)[SITE]$(RESET) Assembling dist/..."
	@site/build.sh dist

## Build the playable village in build/village/ and open it on http://127.0.0.1:8130/village/play.html
village:
	@site/village/build.sh build/village
	@echo "$(GREEN)[VILLAGE]$(RESET) http://127.0.0.1:8130/village/play.html (Ctrl+C stops it)"
	@python3 -m http.server 8130 --bind 127.0.0.1 --directory build/village

# =============================================================================
# CLEAN
# =============================================================================

## Clean build artifacts
clean:
	@echo "$(YELLOW)[CLEAN]$(RESET) Removing build artifacts..."
	@rm -f $(PRIV)/viva_simd_nif.so
	@rm -f $(PRIV)/viva_burn.so
	@rm -f $(PRIV)/native/libviva_jolt.so $(PRIV)/native/viva_inheritance
	@rm -rf build
	@rm -f erl_crash.dump
	@echo "$(GREEN)[CLEAN]$(RESET) Done"

## Deep clean (including deps and Rust build)
distclean: clean
	@rm -rf _build deps
	@cd native/viva_burn && cargo clean 2>/dev/null || true
	@cd native/viva_jolt && cargo clean 2>/dev/null || true
	@cd native/viva_inheritance && cargo clean 2>/dev/null || true

# =============================================================================
# DEV
# =============================================================================

## Development mode (watch + run)
dev:
	@echo "$(GREEN)[DEV]$(RESET) Starting development mode..."
	@echo "$(YELLOW)[DEV]$(RESET) Run 'make run' in another terminal"
	@watchexec -e gleam -r "gleam build"

## Quick status check
status:
	@echo "$(CYAN)=== VIVA Status ===$(RESET)"
	@echo "Gleam: $$(gleam --version)"
	@echo "Erlang: $$(erl -eval 'erlang:display(erlang:system_info(otp_release)), halt().' -noshell 2>&1)"
	@echo "Tests: $$(gleam test 2>&1 | grep -E '^\d+ tests' || echo 'run make test')"
	@pgrep -f "beam.smp.*viva" > /dev/null && echo "Server: $(GREEN)Running$(RESET)" || echo "Server: $(YELLOW)Stopped$(RESET)"

# =============================================================================
# HELP
# =============================================================================

## Show this help
help:
	@echo ""
	@echo "$(GREEN)VIVA$(RESET) - Sentient Digital Life"
	@echo "================================"
	@echo ""
	@echo "$(CYAN)Usage:$(RESET) make [target]"
	@echo ""
	@echo "$(YELLOW)Build:$(RESET)"
	@echo "  build     Build NIF and Gleam project"
	@echo "  nif       Build SIMD NIF only"
	@echo "  jolt      Build Jolt Physics NIF (optional)"
	@echo "  native-inheritance  Build the program of --engine=native (optional)"
	@echo "  deps      Download dependencies"
	@echo ""
	@echo "$(YELLOW)Run:$(RESET)"
	@echo "  run       Run VIVA simulation (20 ticks)"
	@echo "  run-n     Run with custom ticks: make run-n TICKS=100"
	@echo "  epic      Run epic simulation (all 7 pillars)"
	@echo "  serve     Run server (telemetry on :8080)"
	@echo "  stop      Stop running VIVA processes"
	@echo ""
	@echo "$(YELLOW)Test & Quality:$(RESET)"
	@echo "  test      Run all tests"
	@echo "  bench     Run benchmarks"
	@echo "  check     Type check"
	@echo "  format    Format code"
	@echo "  lint      Check formatting, and lint the site"
	@echo ""
	@echo "$(YELLOW)Docs:$(RESET)"
	@echo "  docs      Generate documentation"
	@echo "  site      Assemble the public site in dist/"
	@echo "  village   Build the village and serve it on this computer"
	@echo ""
	@echo "$(YELLOW)Clean:$(RESET)"
	@echo "  clean     Clean build artifacts"
	@echo "  distclean Deep clean (including deps)"
	@echo ""
	@echo "$(YELLOW)Dev:$(RESET)"
	@echo "  dev       Watch mode (needs watchexec)"
	@echo "  status    Quick status check"
	@echo ""
