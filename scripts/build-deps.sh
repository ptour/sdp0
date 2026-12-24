# Linux source builds for install.sh. Called only after user confirmation.
# Keep the build in the foreground so failures and Ctrl-C propagate normally.
# File descriptor 3 goes to the terminal, while the full output goes to the log.
build_stage() (
    local stage=$1 start=$SECONDS monitor previous
    shift
    printf '  %s | %s...\n' "$name" "$stage" >&3
    previous=$(wc -c < "$log")
    (
        local size detail latest
        while sleep 5; do
            size=$(wc -c < "$log")
            detail="waiting for build output"
            if (( size > previous )); then
                latest=$(tail -c 8192 "$log" | tail -n 1)
                if [[ $latest =~ ([[:alnum:]_.+-]+\.(cpp|cc|c|S|s|f|F))([[:space:]]|$) ]]; then
                    detail=${BASH_REMATCH[1]}
                else
                    detail=${latest:0:88}
                fi
            fi
            printf '  %s | %s | %ds | %s\n' "$name" "$stage" "$((SECONDS-start))" "$detail" >&3
            previous=$size
        done
    ) &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    "$@"
)

# Keep the arbitrary-precision stack together so FLINT uses the same GMP and MPFR.
build_dependency() (
    set -e
    local name=$1 url=$2 hash=$3
    shift 3
    local src="$scratch/$name" archive="$scratch/$name.tar"
    mkdir "$src"
    printf 'Downloading %s...\n' "$name"
    curl -fLsS --proto '=https' --proto-redir '=https' --retry 2 -o "$archive" "$url"
    (cd "$scratch" && printf '%s  %s.tar\n' "$hash" "$name" | sha256sum -c -)
    tar -xf "$archive" --strip-components=1 -C "$src"
    cd "$src"
    local log="$deps/$name-build.log"
    printf 'Building %s (%s jobs). Log: %s\n' "$name" "$jobs" "$log"
    exec 3>&2 >"$log" 2>&1
    trap 'if (( $? != 0 )); then printf "Build failed. See %s\n" "$log" >&3; tail -n 15 "$log" >&3; fi' EXIT
    if [[ $name == OpenBLAS ]]; then
        # The solver calls BLAS from multiple threads and does not use LAPACK.
        local flags=(NOFORTRAN=1 NO_LAPACK=1 USE_THREAD=0 USE_LOCKING=1
                     "PREFIX=$deps" "MAKE_NB_JOBS=$jobs")
        build_stage Compiling make -j"$jobs" "${flags[@]}"
        build_stage Installing make "${flags[@]}" install
    else
        build_stage Configuring ./configure --prefix="$deps" --enable-shared --disable-static "$@"
        build_stage Compiling make -j"$jobs"
        build_stage Installing make install
    fi
    printf '  %s | Installed\n' "$name" >&3
)

build_math() {
    build_dependency GMP https://ftp.gnu.org/gnu/gmp/gmp-6.3.0.tar.xz \
        a3c2b80201b89e68616f4ad30bc66aee4927c3ce50e33929ca819d5c43538898
    build_dependency MPFR https://www.mpfr.org/mpfr-4.2.1/mpfr-4.2.1.tar.xz \
        277807353a6726978996945af13e52829e3abd7a9a5b7fb2793894e18f1fcbb2 \
        --with-gmp="$deps"
    build_dependency FLINT https://github.com/flintlib/flint/releases/download/v3.3.1/flint-3.3.1.tar.gz \
        64d70e513076cfa971e0410b58c1da5d35112913e9a56b44e2c681b459d3eafb \
        --with-gmp="$deps" --with-mpfr="$deps"
}

build_blas() {
    build_dependency OpenBLAS https://codeload.github.com/OpenMathLib/OpenBLAS/tar.gz/refs/tags/v0.3.30 \
        27342cff518646afb4c2b976d809102e368957974c250a25ccc965e53063c95d
}
