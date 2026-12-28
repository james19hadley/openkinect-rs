#!/usr/bin/env bash
# One-action release script for openkinect-rs.
#
# Safe default: --dry-run (verifies git state, versions, CHANGELOG, tags, fmt,
# clippy, rustdoc, tests, and `cargo publish --workspace --dry-run --locked`).
#
# Execute full release: ./scripts/release.sh --execute
# Optional flags: --skip-push, --skip-publish, --skip-gh-release,
#                 --remote <name>, --branch <name>, --allow-dev-remote

set -euo pipefail

MODE="dry-run"
SKIP_PUSH=0
SKIP_PUBLISH=0
SKIP_GH_RELEASE=0
ALLOW_DEV_REMOTE=0
REMOTE="origin"
BRANCH=""

usage() {
  cat <<'EOF'
Usage: ./scripts/release.sh [OPTIONS]

Options:
  --dry-run           Run all preflight checks and dry-run packaging (default)
  --execute           Run preflight checks, tag, push, publish crates, and create GitHub Release
  --skip-push         (with --execute) Do not push branch/tag to remote
  --skip-publish      (with --execute) Do not publish crates to crates.io
  --skip-gh-release   (with --execute) Do not create GitHub Release via gh
  --remote <name>     Git remote name (default: origin)
  --branch <name>     Git branch to push (default: current branch, or main)
  --allow-dev-remote  Allow releasing against a remote URL ending in '-dev'
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      MODE="dry-run"
      shift
      ;;
    --execute)
      MODE="execute"
      shift
      ;;
    --skip-push)
      SKIP_PUSH=1
      shift
      ;;
    --skip-publish)
      SKIP_PUBLISH=1
      shift
      ;;
    --skip-gh-release)
      SKIP_GH_RELEASE=1
      shift
      ;;
    --remote)
      REMOTE="${2:?--remote requires a value}"
      shift 2
      ;;
    --branch)
      BRANCH="${2:?--branch requires a value}"
      shift 2
      ;;
    --allow-dev-remote)
      ALLOW_DEV_REMOTE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

if [[ -z "${BRANCH}" ]]; then
  detected_branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
  if [[ -n "${detected_branch}" && "${detected_branch}" != "HEAD" ]]; then
    BRANCH="${detected_branch}"
  else
    BRANCH="main"
  fi
fi

step() {
  printf '\n==> %s\n' "$1"
}

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

parse_workspace_version() {
  awk '
    /^\[workspace\.package\]/ { in_ws=1; next }
    /^\[/ { in_ws=0 }
    in_ws && /^version[[:space:]]*=/ {
      gsub(/"/, "", $3)
      print $3
      exit
    }
  ' Cargo.toml
}

extract_changelog_section() {
  local ver="$1"
  awk -v ver="${ver}" '
    $0 ~ "^## \\[" ver "\\]" { in_sec=1; print; next }
    in_sec && /^## \[/ { exit }
    in_sec { print }
  ' CHANGELOG.md
}

VERSION="$(parse_workspace_version)"
[[ -n "${VERSION}" ]] || die "could not parse [workspace.package] version from Cargo.toml"
TAG="v${VERSION}"

echo "openkinect-rs release tool"
echo "  mode:    ${MODE}"
echo "  version: ${VERSION}"
echo "  tag:     ${TAG}"
echo "  remote:  ${REMOTE}"
echo "  branch:  ${BRANCH}"

if [[ "${MODE}" == "execute" && "${SKIP_PUSH}" -eq 0 ]]; then
  current_branch="$(git rev-parse --abbrev-ref HEAD)"
  if [[ "${current_branch}" != "${BRANCH}" ]]; then
    die "current branch '${current_branch}' != target branch '${BRANCH}' (checkout '${BRANCH}' or pass --branch/--skip-push)"
  fi
fi

step "1/8 Checking git working tree cleanliness"
dirty_tracked="$(git status --porcelain --untracked-files=no)"
if [[ -n "${dirty_tracked}" ]]; then
  echo "${dirty_tracked}" >&2
  die "tracked files have uncommitted changes; commit or stash before releasing"
fi

# Warn (do not fail) on untracked non-ignored files in root (e.g. local config files),
# but fail if any untracked files exist inside crates/ where cargo package would pick them up.
untracked_in_crates="$(git status --porcelain -- crates/ | awk '$1 == "??" { print $2 }')"
if [[ -n "${untracked_in_crates}" ]]; then
  echo "${untracked_in_crates}" >&2
  die "untracked files exist under crates/; remove or commit them before releasing"
fi

untracked_root="$(git status --porcelain | awk '$1 == "??" { print $2 }')"
if [[ -n "${untracked_root}" ]]; then
  echo "note: ignoring untracked non-crate root file(s):"
  while IFS= read -r f; do
    printf '  %s\n' "${f}"
  done <<< "${untracked_root}"
fi

step "2/8 Verifying version consistency across crates, CMakeLists.txt, and CHANGELOG.md"
for crate_name in freenect freenect2 openkinect openkinect-ffi; do
  crate_ver="$(cargo pkgid -p "${crate_name}" | sed -E 's/.*[@#]([0-9]+\.[0-9]+\.[0-9]+([^+ ]*)?).*/\1/')"
  [[ "${crate_ver}" == "${VERSION}" ]] || die "crate '${crate_name}' version '${crate_ver}' != '${VERSION}'"
  echo "  crate ${crate_name}: ${crate_ver}"
done

# Verify internal path+version dependency pins match workspace version
for dep_line in \
  "crates/openkinect/Cargo.toml:freenect" \
  "crates/openkinect/Cargo.toml:freenect2" \
  "crates/openkinect-ffi/Cargo.toml:openkinect"; do
  manifest="${dep_line%%:*}"
  dep="${dep_line##*:}"
  dep_ver="$(awk -v d="${dep}" '$1 == d && /version[[:space:]]*=/ { match($0, /version[[:space:]]*=[[:space:]]*"([^"]+)"/, m); print m[1]; exit }' "${manifest}")"
  [[ "${dep_ver}" == "${VERSION}" ]] || die "${manifest}: dependency '${dep}' version '${dep_ver}' != '${VERSION}'"
  echo "  dep ${manifest} -> ${dep} = ${dep_ver}"
done

cmake_ver="$(awk '/VERSION[[:space:]]+[0-9]+\.[0-9]+\.[0-9]+/ { print $2; exit }' crates/openkinect-ffi/CMakeLists.txt)"
[[ "${cmake_ver}" == "${VERSION}" ]] || die "crates/openkinect-ffi/CMakeLists.txt VERSION '${cmake_ver}' != '${VERSION}'"
echo "  CMakeLists.txt: ${cmake_ver}"

[[ -f CHANGELOG.md ]] || die "CHANGELOG.md not found"
CHANGELOG_NOTES="$(extract_changelog_section "${VERSION}")"
[[ -n "${CHANGELOG_NOTES}" ]] || die "CHANGELOG.md does not contain a '## [${VERSION}]' section"
echo "  CHANGELOG.md: found section '## [${VERSION}]' ($(printf '%s\n' "${CHANGELOG_NOTES}" | wc -l) lines)"

step "3/8 Checking tag '${TAG}' on remote '${REMOTE}'"
if remote_url="$(git remote get-url "${REMOTE}" 2>/dev/null)"; then
  echo "  remote '${REMOTE}' URL: ${remote_url}"
  if [[ "${remote_url}" =~ -dev(\.git)?$ && "${ALLOW_DEV_REMOTE}" -eq 0 ]]; then
    if [[ "${MODE}" == "execute" ]]; then
      die "refusing to execute release against dev remote '${REMOTE}' (${remote_url}); run from the public repo or pass --allow-dev-remote"
    else
      echo "  warning: remote '${REMOTE}' (${remote_url}) ends in '-dev'; --execute will refuse unless --allow-dev-remote is passed"
    fi
  fi
  if remote_tag="$(git ls-remote --tags "${REMOTE}" "refs/tags/${TAG}" 2>/dev/null)"; then
    if [[ -n "${remote_tag}" ]]; then
      die "tag '${TAG}' already exists on remote '${REMOTE}': ${remote_tag}"
    fi
    echo "  remote '${REMOTE}' does not have tag '${TAG}' (ok)"
  else
    if [[ "${MODE}" == "execute" && "${SKIP_PUSH}" -eq 0 ]]; then
      die "failed to query remote '${REMOTE}' for existing tags"
    else
      echo "  warning: could not query remote '${REMOTE}' (offline/auth); continuing dry-run"
    fi
  fi
else
  if [[ "${MODE}" == "execute" && "${SKIP_PUSH}" -eq 0 ]]; then
    die "git remote '${REMOTE}' is not configured"
  else
    echo "  warning: git remote '${REMOTE}' not configured; continuing dry-run"
  fi
fi

step "4/8 Running cargo fmt --all -- --check"
cargo fmt --all -- --check

step "5/8 Running cargo clippy (default and --all-features)"
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings

step "6/8 Running RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps --all-features"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

step "7/8 Running cargo test --workspace"
cargo test --workspace

step "8/8 Running cargo publish --workspace --dry-run --locked"
if cargo publish --help | grep -q -- '--workspace'; then
  cargo publish --workspace --dry-run --locked
else
  echo "  note: cargo publish --workspace unavailable; falling back to per-crate cargo package --locked"
  for pkg in freenect freenect2 openkinect openkinect-ffi; do
    cargo package -p "${pkg}" --locked --no-verify
  done
fi

if [[ "${MODE}" == "dry-run" ]]; then
  echo ""
  echo "DRY-RUN PASSED for openkinect-rs ${TAG}!"
  echo "Run './scripts/release.sh --execute' to tag, push, publish, and create the GitHub Release."
  exit 0
fi

# ======================== EXECUTE MODE ========================

head_sha="$(git rev-parse HEAD)"
if git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
  tag_sha="$(git rev-list -n 1 "${TAG}")"
  if [[ "${tag_sha}" != "${head_sha}" ]]; then
    die "local tag '${TAG}' already exists and points to ${tag_sha}, not HEAD (${head_sha})"
  fi
fi

if [[ "${SKIP_PUSH}" -eq 0 ]]; then
  step "Pushing '${BRANCH}' to '${REMOTE}'"
  git push "${REMOTE}" "${BRANCH}"
else
  echo "Skipping branch push (--skip-push)"
fi

if [[ "${SKIP_PUBLISH}" -eq 0 ]]; then
  step "Publishing workspace crates to crates.io"
  if cargo publish --help | grep -q -- '--workspace'; then
    cargo publish --workspace --locked
  else
    echo "  note: cargo <1.90 detected; publishing crates sequentially in topological order"
    for pkg in freenect freenect2 openkinect openkinect-ffi; do
      echo "  publishing ${pkg} ${VERSION}..."
      cargo publish -p "${pkg}" --locked
      if [[ "${pkg}" != "openkinect-ffi" ]]; then
        echo "  waiting 20s for crates.io index propagation..."
        sleep 20
      fi
    done
  fi
else
  echo "Skipping crates.io publish (--skip-publish)"
fi

step "Creating annotated git tag '${TAG}'"
if git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
  echo "  local tag '${TAG}' already points to HEAD (${head_sha})"
else
  git tag -a "${TAG}" -m "Release openkinect-rs ${TAG}"
  echo "  created annotated tag '${TAG}' at ${head_sha}"
fi

if [[ "${SKIP_PUSH}" -eq 0 ]]; then
  step "Pushing tag '${TAG}' to '${REMOTE}'"
  git push "${REMOTE}" "${TAG}"
else
  echo "Skipping tag push (--skip-push)"
fi

if [[ "${SKIP_GH_RELEASE}" -eq 0 ]]; then
  step "Creating GitHub Release '${TAG}'"
  if ! command -v gh >/dev/null 2>&1; then
    echo "  warning: 'gh' CLI not found; skipping GitHub Release (tag push triggers .github/workflows/release.yml)"
  elif ! gh auth status >/dev/null 2>&1; then
    echo "  warning: 'gh' is not authenticated; skipping GitHub Release (tag push triggers .github/workflows/release.yml)"
  else
    notes_tmp="$(mktemp)"
    trap 'rm -f "${notes_tmp}"' EXIT
    printf '%s\n' "${CHANGELOG_NOTES}" > "${notes_tmp}"

    if gh release view "${TAG}" >/dev/null 2>&1; then
      echo "  GitHub Release '${TAG}' already exists; updating notes"
      gh release edit "${TAG}" --title "openkinect-rs ${TAG}" --notes-file "${notes_tmp}"
    else
      gh release create "${TAG}" \
        --title "openkinect-rs ${TAG}" \
        --notes-file "${notes_tmp}"
    fi
  fi
else
  echo "Skipping GitHub Release (--skip-gh-release)"
fi

echo ""
echo "RELEASE ${TAG} COMPLETE!"
