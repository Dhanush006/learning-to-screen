#!/usr/bin/env bash
# Fetch raw inputs into data/raw. Never uses the genedisco package loaders.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw
# Schmidt et al. (2022) IFN-γ / IL-2 screens, as shipped in the GeneDisco 1.0.5 wheel (Apache-2.0).
# The wheel is only unzipped; the genedisco package is never installed or imported (its loaders misalign genes).
PY=${PY:-python3}
need=0
for r in ifng il2; do for d in 1 2; do [ -f "data/raw/schmidt_${r}_d${d}.gene_summary.txt" ] || need=1; done; done
if [ "$need" = 1 ]; then
  W=data/raw/genedisco_wheel
  mkdir -p "$W"
  ls "$W"/genedisco-1.0.5-*.whl >/dev/null 2>&1 || "$PY" -m pip download -q genedisco==1.0.5 --no-deps -d "$W"
  "$PY" -I - "$W" <<'PYEOF'
import glob, sys, zipfile
z = zipfile.ZipFile(glob.glob(sys.argv[1] + "/genedisco-1.0.5-*.whl")[0])
for n in z.namelist():
    if n.startswith("genedisco/datasets/screens/schmidt_") and n.endswith(".gene_summary.txt"):
        open("data/raw/" + n.rsplit("/", 1)[1], "wb").write(z.read(n))
PYEOF
fi
B=https://groups.csail.mit.edu/cb/mashup/vectors
for f in string_human_genes.txt string_human_mashup_vectors_d800.txt; do
  [ -f "data/raw/$f" ] || curl -fL --retry 3 -o "data/raw/$f" "$B/$f"
done
# GenePT ada-002 text embeddings (Zenodo 10833191, CC BY 4.0)
Z=data/raw/genept/GenePT_emebdding_v2.zip
mkdir -p data/raw/genept
if [ ! -f data/raw/genept/GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle ]; then
  [ -f "$Z" ] || curl -fL --retry 3 -o "$Z" "https://zenodo.org/records/10833191/files/GenePT_emebdding_v2.zip?download=1"
  [ "$(md5 -q "$Z" 2>/dev/null || md5sum "$Z" | cut -d' ' -f1)" = "3f6ce4317e3a0091978ae5cb8fbf05a3" ] || { echo "GenePT md5 mismatch"; exit 1; }
  (cd data/raw/genept && unzip -o -q GenePT_emebdding_v2.zip)
fi
ls -la data/raw
