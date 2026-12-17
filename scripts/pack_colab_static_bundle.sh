#!/usr/bin/env bash
# Pack ECHO's offline static-geo & Natural Earth bundle for Google Colab G4 / H100
# so Colab NEVER has to hit EarthEnv's anti-bot HTTP endpoint.
#
# Usage:
#   bash scripts/pack_colab_static_bundle.sh           # Full 1 km bundle (~275 MB)
#   bash scripts/pack_colab_static_bundle.sh --compact # Compact 2 km strided bundle (~65-80 MB)
#   bash scripts/pack_colab_static_bundle.sh --both    # Pack both full 1 km and compact 2 km bundles
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="full"
for arg in "$@"; do
    case "$arg" in
        --compact) MODE="compact" ;;
        --both|--all) MODE="both" ;;
        --full) MODE="full" ;;
        -h|--help)
            echo "Usage: $0 [--full | --compact | --both]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $arg" >&2
            exit 1
            ;;
    esac
done

LC_1KM="static_geo/na_landcover_1km.npz"
NE_DIR="prep/.ne50m_cache"
NB_FILE="scripts/echo_colab_cuda.ipynb"
OUT_DIR="colab_bundle"

if [ ! -f "$LC_1KM" ]; then
    echo "ERROR: Missing $LC_1KM. Bake EarthEnv TIFs first via:" >&2
    echo "  python3 prep/static_geo.py --bake-earthenv static_geo/earthenv_1km --out static_geo/na_landcover_1km.npz" >&2
    exit 1
fi
if [ ! -d "$NE_DIR" ] || [ -z "$(ls -A "$NE_DIR"/*.geojson 2>/dev/null || true)" ]; then
    echo "ERROR: Missing Natural Earth 50m GeoJSON cache in $NE_DIR" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

pack_full() {
    local archive="${OUT_DIR}/echo_colab_static_bundle.tar.gz"
    local items=("$LC_1KM" "$NE_DIR")
    if [ -f "$NB_FILE" ]; then
        items+=("$NB_FILE")
    fi
    echo "[pack] Creating full 1 km Colab bundle -> ${archive} ..."
    COPYFILE_DISABLE=1 tar -czf "$archive" "${items[@]}"
    local sz
    sz="$(du -h "$archive" | awk '{print $1}')"
    echo "[pack] Wrote ${archive} (${sz})"
    tar -tzf "$archive" | sed 's/^/  - /'
}

pack_compact() {
    local archive="${OUT_DIR}/echo_colab_static_bundle_2km.tar.gz"
    local tmpdir
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' RETURN

    mkdir -p "${tmpdir}/static_geo" "${tmpdir}/prep" "${tmpdir}/scripts"
    echo "[pack] Building 2 km strided EarthEnv LUT (::2, exact ECHO 2 km resolution)..."
    python3 - "$LC_1KM" "${tmpdir}/static_geo/na_landcover_2km.npz" <<'PY'
import sys
import numpy as np

src_path, dst_path = sys.argv[1], sys.argv[2]
with np.load(src_path) as d:
    out = {}
    for k in d.files:
        arr = d[k]
        if k in ("lat", "lon"):
            out[k] = arr[::2].astype(np.float32)
        elif arr.ndim == 2:
            out[k] = arr[::2, ::2]
        elif k == "source":
            out[k] = np.array("EarthEnv_2km_Consensus_Seasonal_v2")
        else:
            out[k] = arr
    np.savez_compressed(dst_path, **out)
    print(f"[pack] Compact LUT: lat={out['lat'].shape}, lon={out['lon'].shape}, keys={len(out)}")
PY

    cp -R "$NE_DIR" "${tmpdir}/prep/.ne50m_cache"
    if [ -f "$NB_FILE" ]; then
        cp "$NB_FILE" "${tmpdir}/scripts/echo_colab_cuda.ipynb"
    fi

    local rel_items=("static_geo/na_landcover_2km.npz" "prep/.ne50m_cache")
    if [ -f "${tmpdir}/scripts/echo_colab_cuda.ipynb" ]; then
        rel_items+=("scripts/echo_colab_cuda.ipynb")
    fi
    echo "[pack] Creating compact 2 km Colab bundle -> ${archive} ..."
    COPYFILE_DISABLE=1 tar -C "$tmpdir" -czf "${ROOT_DIR}/${archive}" "${rel_items[@]}"
    local sz
    sz="$(du -h "$archive" | awk '{print $1}')"
    echo "[pack] Wrote ${archive} (${sz})"
    tar -tzf "$archive" | sed 's/^/  - /'
}

case "$MODE" in
    full)    pack_full ;;
    compact) pack_compact ;;
    both)    pack_full; echo ""; pack_compact ;;
esac

echo ""
echo "Next step: upload the .tar.gz bundle (and scripts/echo_colab_cuda.ipynb) to Google Drive:"
echo "  /MyDrive/ECHO/"
echo "Then open scripts/echo_colab_cuda.ipynb in Google Colab (G4 Blackwell 96 GB or H100 80 GB)."
