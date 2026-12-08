#!/usr/bin/env bash
# ninfer-easy (Linux) — NInfer + Qwen 4 35B-A3B on one NVIDIA card, without the fiddly parts.
#
#   ./ninfer-easy.sh check                     is this machine ready?
#   ./ninfer-easy.sh run                       looks at your card, picks the best Qwen 4 35B-A3B that fits, starts it
#   ./ninfer-easy.sh models                    which model and context fit this card (nothing is downloaded)
#   ./ninfer-easy.sh convert my-qwen4.gguf     your own Qwen 4 35B-A3B GGUF (fine-tune, uncensored...) -> NInfer
#   ./ninfer-easy.sh run --model models/X.ninfer --table models/X-ngram-table.ninfer
#
# Options:  --dir DIR (default ./ninfer)   --port N (8080)   --ctx N (default: the most that fits)   --gpu N
#           --quant q8_0|q4_k_m|iq4_xs|iq3_s|iq3_xxs-uncensored|iq2_s|iq1_s (skip the question)
#           --vram GB (plan for this much free VRAM)   --yes
#           --release TAG (default: latest)   --id NAME (model name for apps, default qwen4-35b-a3b)
#           --table-format iq4_nl|q8_0|bf16 (run: n-gram table to download; iq4_nl 11.5 GB by default)
#           --vision   --mmproj FILE (convert)   --no-browser
#           run ... -- <extra ninfer-serve options>
#
# NInfer is https://github.com/iamwavecut/ninfer-all (Apache-2.0). This helper only downloads it and calls it.
set -euo pipefail

GH=iamwavecut/ninfer-all
HF=https://huggingface.co
MODEL_REPO=WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3
MODEL_FILE=Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
TABLE_REPO=WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3
# n-gram tables by the author: BF16 41 GB (his recommendation), Q8_0 21.8 GB, IQ4_NL 11.5 GB (default here: smallest download)
BASE_REPO=Qwen/Qwen4-35B-A3B
# Ready NInfer files of Qwen 4 35B-A3B by WaveCut, best quality first: key|repo|file|bytes|note
MODELS=(
  "q8_0|WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-v3|Qwen4-35B-A3B-Q8_0-ninfer-v3.ninfer|39374825216|best quality (48 GB cards)"
  "q4_k_m|WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3|Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer|24811153152|very good (32 GB cards)"
  "iq4_xs|WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3|Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer|21638727424|good, the one in our video (24 GB cards)"
  "iq3_s|WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3|Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer|18232594688|a bit weaker, more room for context"
  "iq3_xxs-uncensored|WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3|Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer|17282912512|uncensored version"
  "iq2_s|WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-v3|Qwen4-35B-A3B-GSQ-RCO-IQ2_S-ninfer-v3.ninfer|14969385216|noticeably weaker"
  "iq1_s|WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-v3|Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer|10850150144|weakest, for 16 GB cards"
)
# Memory on the card, measured with IQ4_XS on an RTX 4090 (2026-12-08): the file + about 470 MiB for buffers
# + 23.5 MiB per 1,024 tokens of context (BF16 KV cache); we keep 200 MiB spare.
BASE_MIB=470 KV_MIB_PER_1K=23.5 SPARE_MIB=200 MIN_CTX=4096 GOOD_CTX=16384 MAX_CTX=131072

DIR=./ninfer PORT=8080 CTX=0 GPU= RELEASE= VISION= MMPROJ= BROWSER=1 MODEL= TABLE= ID=qwen4-35b-a3b EXTRA=() TABLE_FMT=iq4_nl VRAM= QUANT= YES=

say()  { printf '\033[1;35m»\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m✓\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m✗\033[0m %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is missing — install it ($2)"; }

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

CMD=${1:-}; [ $# -gt 0 ] && shift
POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --ctx) CTX=$2; shift 2 ;;
    --gpu) GPU=$2; shift 2 ;;
    --release) RELEASE=$2; shift 2 ;;
    --model) MODEL=$2; shift 2 ;;
    --table) TABLE=$2; shift 2 ;;
    --id) ID=$2; shift 2 ;;
    --table-format) TABLE_FMT=$2; shift 2 ;;
    --vram) VRAM=$2; shift 2 ;;
    --quant) QUANT=$2; shift 2 ;;
    --yes|-y) YES=1; shift ;;
    --mmproj) MMPROJ=$2; shift 2 ;;
    --vision) VISION=1; shift ;;
    --no-browser) BROWSER=; shift ;;
    -h|--help) usage ;;
    --) shift; EXTRA=("$@"); break ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) POS+=("$1"); shift ;;
  esac
done
mkdir -p "$DIR"; DIR=$(cd "$DIR" && pwd)
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # CUDA numbers the cards the way nvidia-smi does

free_bytes() { df -B1 --output=avail "$1" | tail -1 | tr -d ' '; }
gib() { LC_ALL=C awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1e9}'; }

# ---------------------------------------------------------------- check
pick_gpu() {
  local rows; rows=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits)
  if [ -z "$GPU" ]; then GPU=$(printf '%s\n' "$rows" | sort -t, -k2 -n -r | head -1 | cut -d, -f1 | tr -d ' '); fi
  GPU_FREE=$(printf '%s\n' "$rows" | awk -F', *' -v g="$GPU" '$1==g{print $2}')
  [ -n "$GPU_FREE" ] || die "there is no GPU number $GPU (nvidia-smi lists: $(printf '%s' "$rows" | cut -d, -f1 | tr '\n' ' '))"
  GPU_CC=$(nvidia-smi -i "$GPU" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' || true)
  GPU_NAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
}

check() {
  local strict=${1:-}
  [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "this is the Linux x64 helper (on Windows use ninfer-easy.ps1)"
  need curl "sudo apt install curl"; need tar "sudo apt install tar"; need sha256sum "coreutils"
  command -v nvidia-smi >/dev/null 2>&1 || die "no NVIDIA driver found (nvidia-smi is missing) — install the NVIDIA driver first"
  local cuda; cuda=$(nvidia-smi | grep -oE 'CUDA (UMD )?Version: [0-9.]+' | head -1 | awk '{print $NF}' || true)
  [ -n "$cuda" ] || die "nvidia-smi does not answer — is the NVIDIA driver loaded?"
  [ "${cuda%%.*}" -ge 12 ] || die "the driver supports CUDA $cuda; NInfer needs a driver for CUDA 12 or newer — update the NVIDIA driver"
  ok "NVIDIA driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) (CUDA $cuda)"
  pick_gpu
  ok "GPU $GPU: $GPU_NAME, compute ${GPU_CC:-?}, $GPU_FREE MiB free"
  if [ -n "$GPU_CC" ] && [ "${GPU_CC%%.*}" -lt 7 ]; then die "this card is older than Volta (compute $GPU_CC); NInfer needs compute 7.0 or newer"; fi
  local small; small=$(need_mib "$(field 6 4)" "$MIN_CTX")
  if awk -v b="$(budget_mib)" -v n="$small" 'BEGIN{exit !(b < n)}'; then
    local msg="the smallest Qwen 4 35B-A3B needs about $(awk -v n="$small" 'BEGIN{printf "%.1f", n/1024}') GB of free VRAM; GPU $GPU has $(awk -v b="$(budget_mib)" 'BEGIN{printf "%.1f", b/1024}') GB free"
    [ -n "$strict" ] && die "$msg — close other GPU programs or pick a card with --gpu N" || warn "$msg"
  fi
  ok "glibc $( (ldd --version 2>/dev/null || true) | head -1 | awk '{print $NF}') (tested: Ubuntu 24.04)"
  ok "free disk in $DIR: $(gib "$(free_bytes "$DIR")") (model 11-39 GB depending on the card + n-gram table 11.5 GB)"
}

# ---------------------------------------------------------------- which model fits
field() { printf '%s' "${MODELS[$1]}" | cut -d'|' -f"$2"; }   # model index, field number
budget_mib() { if [ -n "$VRAM" ]; then awk -v g="$VRAM" 'BEGIN{print g*1024}'; else echo "$GPU_FREE"; fi; }
need_mib() { awk -v b="$1" -v c="$2" -v base=$BASE_MIB -v sp=$SPARE_MIB -v kv=$KV_MIB_PER_1K 'BEGIN{printf "%d", b/1048576+base+sp+kv*c/1024}'; }
fit_ctx() {
  awk -v free="$(budget_mib)" -v b="$1" -v base=$BASE_MIB -v sp=$SPARE_MIB -v kv=$KV_MIB_PER_1K -v max=$MAX_CTX \
    'BEGIN{c=int((free-b/1048576-base-sp)/kv)*1024; if (c>max) c=max; print c}'
}
show_models() {
  if [ -n "$VRAM" ]; then say "planning for $VRAM GB of free VRAM (--vram)"
  else say "GPU $GPU $GPU_NAME: $(awk -v b="$(budget_mib)" 'BEGIN{printf "%.1f", b/1024}') GB of VRAM free right now"; fi
  REC=; local i c n=${#MODELS[@]}
  for ((i = 0; i < n; i++)); do
    c=$(fit_ctx "$(field $i 4)")
    if [ -z "$REC" ] && [ "$(field $i 1)" != iq3_xxs-uncensored ] && [ "$c" -ge "$GOOD_CTX" ]; then REC=$i; fi
  done
  if [ -z "$REC" ]; then for ((i = n - 1; i >= 0; i--)); do [ "$(fit_ctx "$(field $i 4)")" -ge "$MIN_CTX" ] && { REC=$i; break; }; done; fi
  echo
  for ((i = 0; i < n; i++)); do
    c=$(fit_ctx "$(field $i 4)")
    local mark="  " fits; [ "$i" = "${REC:-x}" ] && mark="->"
    if [ "$c" -lt "$MIN_CTX" ]; then fits="does not fit"; else fits="fits, context up to $((c / 1024))K"; fi
    printf '%s %d  %-19s %5s GB  %-27s %s\n' "$mark" $((i + 1)) "$(field $i 1)" "$(awk -v b="$(field $i 4)" 'BEGIN{printf "%.1f", b/1e9}')" "$fits" "$(field $i 5)"
  done
  echo
  echo "   Bigger file = smarter model. Context = how much text it keeps in mind at once (1K is about 750 words)."
  echo "   Free VRAM depends on what else runs: close games and video in browsers to fit a bigger model."
  echo
}
choose_model() {
  show_models
  local i=-1 k n=${#MODELS[@]}
  if [ -n "$QUANT" ]; then
    for ((k = 0; k < n; k++)); do [ "$(field $k 1)" = "${QUANT,,}" ] && i=$k; done
    [ "$i" -ge 0 ] || die "--quant $QUANT is not one of: $(for ((k = 0; k < n; k++)); do printf '%s ' "$(field $k 1)"; done)"
  elif [ -z "$REC" ]; then
    die "no Qwen 4 35B-A3B fits in $(awk -v b="$(budget_mib)" 'BEGIN{printf "%.1f", b/1024}') GB of free VRAM — close other GPU programs, or use a bigger card"
  elif [ -n "$YES" ] || [ ! -t 0 ]; then
    i=$REC
  else
    local ans; read -r -p "Which one? Enter = $((REC + 1)) ($(field "$REC" 1)): " ans
    if [ -z "$ans" ]; then i=$REC
    elif [[ "$ans" =~ ^[0-9]+$ ]] && [ "$ans" -ge 1 ] && [ "$ans" -le "$n" ]; then i=$((ans - 1))
    else die "type a number from 1 to $n"; fi
  fi
  PICK_KEY=$(field $i 1) PICK_REPO=$(field $i 2) PICK_FILE=$(field $i 3)
  local fit; fit=$(fit_ctx "$(field $i 4)")
  if [ "$CTX" -le 0 ]; then
    [ "$fit" -ge "$MIN_CTX" ] || die "$PICK_KEY does not fit in the free VRAM — pick a smaller one"
    CTX=$fit
  elif [ "$CTX" -gt "$fit" ]; then warn "--ctx $CTX is more than fits ($fit) — the server may refuse to start"; fi
  ok "model $PICK_KEY, context $CTX tokens"
}

# ---------------------------------------------------------------- release
resolve_release() {
  local api=https://api.github.com/repos/$GH/releases/latest json
  [ -n "$RELEASE" ] && api=https://api.github.com/repos/$GH/releases/tags/$RELEASE
  json=$(curl -fsSL -m 30 -H 'Accept: application/vnd.github+json' "$api") \
    || die "cannot read the NInfer release list from GitHub ($api)"
  TAG=$(printf '%s' "$json" | grep -o '"tag_name": *"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/' || true)
  URLS=$(printf '%s' "$json" | grep -o '"browser_download_url": *"[^"]*"' | sed 's/.*"\(https[^"]*\)"$/\1/' || true)
  [ -n "$TAG" ] && [ -n "$URLS" ] || die "GitHub answered without a release — try again later, or pass --release TAG"
  local want='ninfer-linux-x64-cuda12\.9-sm70-75-80-86-89-[0-9a-f]{12}'
  if [ -n "${GPU_CC:-}" ] && [ "${GPU_CC%%.*}" -ge 12 ]; then want='ninfer-linux-x64-cuda13\.4-sm75-80-86-89-120a-[0-9a-f]{12}'; fi
  VOLS=$(printf '%s\n' "$URLS" | grep -E "/${want}\.tar\.gz\.[0-9]{3}$" | sort || true)
  [ -n "$VOLS" ] || die "release $TAG has no Linux build that matches this card ($want)"
  NAME=$(basename "$(printf '%s\n' "$VOLS" | head -1)"); NAME=${NAME%.tar.gz.*}
  SUMS=$(printf '%s\n' "$URLS" | grep -F "/SHA256SUMS-$NAME.txt" | head -1 || true)
}

get_release() {
  resolve_release
  REL_DIR=$DIR/$NAME
  if [ -x "$REL_DIR/ninfer-serve" ]; then ok "NInfer $TAG is already unpacked"; return; fi
  say "NInfer $TAG: downloading $NAME"
  mkdir -p "$DIR/downloads"
  local u
  for u in $VOLS ${SUMS:+$SUMS}; do fetch "$u" "$DIR/downloads/$(basename "$u")"; done
  if [ -n "$SUMS" ]; then
    (cd "$DIR/downloads" && sha256sum -c --quiet "$(basename "$SUMS")") || die "checksum mismatch — delete $DIR/downloads and run again"
    ok "checksums match"
  else
    warn "this release has no SHA256SUMS file for $NAME — not verified"
  fi
  say "unpacking"
  (cd "$DIR/downloads" && cat "$NAME".tar.gz.[0-9][0-9][0-9]) | tar -xz -C "$DIR"
  [ -x "$REL_DIR/ninfer-serve" ] || die "unpacked, but $REL_DIR/ninfer-serve is missing"
  (cd "$REL_DIR" && sha256sum -c --quiet SHA256SUMS.txt) || die "the unpacked files do not match SHA256SUMS.txt"
  ok "NInfer $TAG ready: $REL_DIR"
}

# ---------------------------------------------------------------- downloads
fetch() {  # url out — resumes, keeps a .part until complete
  local url=$1 out=$2
  [ -s "$out" ] && { ok "$(basename "$out") is already here"; return; }
  curl -fL --retry 5 --retry-delay 5 -C - -# -o "$out.part" "$url" || die "download failed: $url (run again to resume)"
  mv "$out.part" "$out"
}

hf_fetch() {  # repo file out — checks the size Hugging Face reports
  local repo=$1 file=$2 out=$3 url want have
  url=$HF/$repo/resolve/main/$file
  want=$(curl -fsSI -m 30 "$url" | tr -d '\r' | awk -F': ' 'tolower($1)=="x-linked-size"{print $2}' | tail -1 || true)
  if [ -s "$out" ]; then
    have=$(stat -c %s "$out")
    if [ -z "$want" ] || [ "$want" = "$have" ]; then ok "$file is already here"; return; fi
    warn "$file is $have bytes, Hugging Face says $want — resuming"; mv "$out" "$out.part"
  fi
  if [ -n "$want" ]; then
    local avail; avail=$(free_bytes "$(dirname "$out")")
    [ "$avail" -gt "$want" ] || die "not enough disk for $file: needs $(gib "$want"), $(gib "$avail") free"
    say "$file ($(gib "$want"))"
  fi
  fetch "$url" "$out"
}

# ---------------------------------------------------------------- run
run() {
  check strict
  mkdir -p "$DIR/models"
  if [ -n "$MODEL" ]; then
    [ -f "$MODEL" ] || die "no such model file: $MODEL"
    MODEL=$(realpath "$MODEL")
    [ -z "$TABLE" ] || { [ -f "$TABLE" ] || die "no such table file: $TABLE"; TABLE=$(realpath "$TABLE"); }
    if [ "$CTX" -le 0 ]; then
      CTX=$(fit_ctx "$(stat -c %s "$MODEL")")
      [ "$CTX" -ge "$MIN_CTX" ] || die "$(basename "$MODEL") does not fit in the free VRAM"
      ok "context $CTX tokens (the most that fits next to this model)"
    fi
    get_release
  else
    choose_model
    get_release
    local TFMT; case "$TABLE_FMT" in iq4_nl|IQ4_NL) TFMT=IQ4_NL ;; q8_0|Q8_0) TFMT=Q8_0 ;; bf16|BF16) TFMT=BF16 ;; *) die "--table-format is iq4_nl, q8_0 or bf16" ;; esac
    local TABLE_FILE=Qwen4-35B-A3B-ngram-table-$TFMT-ninfer-v3.ninfer
    say "Qwen 4 35B-A3B $PICK_KEY (ready NInfer files by WaveCut, n-gram table $TFMT)"
    hf_fetch "$PICK_REPO" "$PICK_FILE" "$DIR/models/$PICK_FILE"
    hf_fetch "$TABLE_REPO" "$TABLE_FILE" "$DIR/models/$TABLE_FILE"
    MODEL=$DIR/models/$PICK_FILE; TABLE=$DIR/models/$TABLE_FILE
  fi
  local log=$DIR/ninfer-serve.log args=("$MODEL" --model-id "$ID" --max-context "$CTX" --port "$PORT")
  [ -n "$TABLE" ] && args+=(--ngram-table "$TABLE")
  [ -n "$VISION" ] && args+=(--vision)
  args+=("${EXTRA[@]}")
  if curl -fs -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then die "something already answers on port $PORT — stop it or use --port N"; fi
  say "starting the server on GPU $GPU (log: $log)"
  # its own process group: ninfer-serve starts a worker process, and stopping must reach both
  (cd "$REL_DIR" && CUDA_VISIBLE_DEVICES=$GPU exec setsid ./ninfer-serve "${args[@]}") >"$log" 2>&1 &
  SPID=$!
  trap 'echo; stop_server; say "server stopped"; exit 0' INT TERM
  local t=0
  until curl -fs -m 2 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; do
    kill -0 $SPID 2>/dev/null || { tail -n 25 "$log" >&2; die "the server stopped while loading — the log lines above say why"; }
    t=$((t+1)); [ $((t % 15)) -eq 0 ] && say "loading the model... ${t}s"
    sleep 1
  done
  ok "ready in ${t}s"
  echo
  local webui=; curl -fs -m 3 -o /dev/null "http://127.0.0.1:$PORT/" 2>/dev/null && webui=1
  if [ -n "$webui" ]; then echo "   Chat in your browser:  http://localhost:$PORT"
  else echo "   This NInfer build has no chat page. Chat with any OpenAI-compatible app pointed at the API below."; fi
  echo "   API for your apps:     http://localhost:$PORT/v1   (OpenAI- and Anthropic-compatible, model \"$ID\", no API key)"
  echo "   Stop: Ctrl+C"
  echo
  if [ -n "$webui" ] && [ -n "$BROWSER" ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:$PORT" >/dev/null 2>&1 || true
  fi
  tail -n 0 -f "$log" --pid=$SPID 2>/dev/null &
  wait $SPID || true
  trap - INT TERM; stop_server
}

stop_server() {
  kill -TERM -- "-$SPID" 2>/dev/null || kill -TERM "$SPID" 2>/dev/null || true
  local i; for i in $(seq 1 40); do kill -0 -- "-$SPID" 2>/dev/null || return 0; sleep 0.5; done
  kill -KILL -- "-$SPID" 2>/dev/null || true
}

# ---------------------------------------------------------------- convert
gguf_info() {  # prints: arch has_mtp has_table table_type bad_types   (reads only the GGUF header, no extra packages)
  "$PY0" - "$1" <<'EOF'
import struct, sys
f = open(sys.argv[1], "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def rs(): return f.read(rd("Q")).decode("utf-8", "replace")
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
         35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3"}
# block types NInfer's converter reads (tools/convert/sources/gguf.py, release 2026-12-08.1)
READS = {0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 39, 40, 42, 142, 143}
def skip(t):
    if t in SZ: f.seek(SZ[t], 1)
    elif t == 8: f.seek(rd("Q"), 1)
    elif t == 9:
        it, n = rd("I"), rd("Q")
        if it in SZ: f.seek(SZ[it] * n, 1)
        else:
            for _ in range(n): skip(it)
    else: raise SystemExit("bad GGUF value type %d" % t)
if f.read(4) != b"GGUF": raise SystemExit("not a GGUF file")
rd("I"); nt, nkv = rd("Q"), rd("Q")
arch = "?"
for _ in range(nkv):
    k, t = rs(), rd("I")
    if k == "general.architecture" and t == 8: arch = rs()
    else: skip(t)
mtp = table = 0; ttype = "-"; bad = set()
for _ in range(nt):
    name = rs(); nd = rd("I"); f.seek(8 * nd, 1); ty = rd("I"); f.seek(8, 1)
    if name.startswith("blk.40."): mtp = 1
    if name == "per_layer_token_embd.weight": table = 1; ttype = NAMES.get(ty, str(ty))
    if ty not in READS: bad.add(NAMES.get(ty, "type%d" % ty))
print(arch or "?", mtp, table, ttype, ",".join(sorted(bad)) or "-")
EOF
}

convert() {
  [ ${#POS[@]} -ge 1 ] || die "which GGUF? usage: ./ninfer-easy.sh convert my-qwen4.gguf"
  local g; g=$(realpath "${POS[0]}"); [ -f "$g" ] || die "no such file: ${POS[0]}"
  need git "sudo apt install git"; need curl "sudo apt install curl"
  PY0=
  for p in python3.13 python3.12 python3.11 python3; do
    command -v $p >/dev/null 2>&1 && $p -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null && { PY0=$p; break; }
  done
  [ -n "$PY0" ] || die "the converter needs Python 3.11 or newer"
  $PY0 -c 'import venv, ensurepip' 2>/dev/null || die "Python can't make a virtual env — sudo apt install python3-venv"

  local arch mtp table ttype bad
  read -r arch mtp table ttype bad < <(gguf_info "$g") || die "could not read $g as a GGUF"
  [ "$arch" = qwen4exp ] || die "this helper converts Qwen 4 35B-A3B GGUFs (architecture qwen4exp); yours is '$arch'. Other families: https://github.com/$GH/blob/master/docs/weight-conversion.md"
  [ "$bad" = - ] || die "this GGUF has tensors in $bad, which NInfer's converter cannot read. Take another quant of the same model: a K-quant (Q4_K_M, Q5_K_M, Q6_K), Q8_0 or an IQ quant (IQ4_XS, IQ3_M, IQ2_M...). Note: bartowski's Q5_K_M keeps its n-gram table in Q5_1 - his IQ4_XS or any Unsloth quant works"
  local tsrc=$g
  if [ "$table" != 1 ]; then
    local sib=${g/-00001-of-00002.gguf/-00002-of-00002.gguf} sinfo=""
    [ "$sib" != "$g" ] && [ -f "$sib" ] && sinfo=$(gguf_info "$sib")
    if [ -n "$sinfo" ] && [ "$(echo "$sinfo" | awk '{print $3}')" = 1 ]; then
      [ "$(echo "$sinfo" | awk '{print $5}')" = - ] || die "the second part has tensors NInfer's converter cannot read: $(echo "$sinfo" | awk '{print $5}')"
      tsrc=$sib; ttype=$(echo "$sinfo" | awk '{print $4}')
    else die "the n-gram table is not in this file — put the second part (…-00002-of-00002.gguf) next to it"; fi
  fi
  case "$ttype" in IQ4_NL|Q8_0|BF16) ;; *) die "the n-gram table is stored as $ttype; NInfer reads tables in BF16, Q8_0 or IQ4_NL. Take another quant of the model (e.g. IQ4_XS or an Unsloth one)";; esac
  local comps=text; [ "$mtp" = 1 ] && comps=text,mtp
  local srcs=(--source "gguf=$g" --source "ngram=$tsrc")
  if [ -n "$MMPROJ" ]; then [ -f "$MMPROJ" ] || die "no such mmproj: $MMPROJ"; comps=$comps,vision; srcs+=(--source "vision=$(realpath "$MMPROJ")"); fi
  ok "Qwen 4 35B-A3B GGUF: parts $comps, n-gram table $ttype in $(basename "$tsrc"), all block types readable"

  local name; name=$(basename "$g" .gguf); name=${name%-00001-of-00002}
  name=$(printf '%s' "$name" | tr 'A-Z' 'a-z' | tr -c 'a-z0-9._-' '-')
  mkdir -p "$DIR/models"
  local out=$DIR/models/$name-ninfer-v3.ninfer tout=$DIR/models/$name-ngram-table-ninfer-v3.ninfer
  local need_b=$(( $(stat -c %s "$g") + 2000000000 )); [ "$(free_bytes "$DIR")" -gt "$need_b" ] || die "not enough disk in $DIR: needs about $(gib $need_b)"

  resolve_release
  local env=$DIR/convert-env src=$DIR/ninfer-src-$TAG base=$DIR/base/Qwen4-35B-A3B PY=$DIR/convert-env/bin/python
  if [ ! -x "$PY" ] || ! "$PY" -c 'import torch, numpy, gguf, huggingface_hub' 2>/dev/null; then
    say "Python packages for the converter (CPU PyTorch, about 1 GB, once)"
    $PY0 -m venv "$env"
    "$PY" -m pip install -q --upgrade pip
    "$PY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    "$PY" -m pip install -q numpy gguf safetensors huggingface_hub
  fi
  ok "converter packages: torch $("$PY" -c 'import torch; print(torch.__version__)')"
  if [ ! -d "$src/tools/convert" ]; then
    say "NInfer converter source, release $TAG (only its tools/ folder)"
    rm -rf "$src"
    { git -c advice.detachedHead=false clone -q --depth 1 --filter=blob:none --sparse --branch "$TAG" "https://github.com/$GH.git" "$src" \
        && git -C "$src" sparse-checkout set tools; } >"$DIR/git.log" 2>&1 || { cat "$DIR/git.log" >&2; die "could not get the converter source"; }
  fi
  ok "converter source: $src"
  if [ ! -f "$base/config.json" ]; then
    say "Qwen 4 35B-A3B config + tokenizer (a few MB from $BASE_REPO)"
    HF_HUB_DISABLE_PROGRESS_BARS=1 "$PY" -c 'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=["*.json", "tokenizer-compat/*"])' \
      "$BASE_REPO" "$base" >"$DIR/hf.log" 2>&1 || { cat "$DIR/hf.log" >&2; die "could not download the Qwen 4 config from Hugging Face"; }
  fi
  ok "base config: $base"

  say "converting the model (CPU, a few minutes) -> $out"
  (cd "$src" && "$PY" -m tools.convert --model "$base" --recipe qwen3_8_flash_next_gguf --components "$comps" "${srcs[@]}" \
      --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b --proposal --out "$out")
  say "converting the n-gram table -> $tout"
  (cd "$src" && "$PY" -m tools.convert --model "$base" --recipe qwen3_8_flash_next_gguf --components ngram --source "ngram=$tsrc" \
      --device cpu --rows-per-chunk 65536 --out "$tout")
  echo
  ok "done. Start it with:"
  echo "   $0 run --model $out --table $tout${MMPROJ:+ --vision}"
  echo "   (in your apps the model is called \"qwen4-35b-a3b\"; change it with --id NAME)"
}

case "$CMD" in
  check) check ;;
  models) check; show_models ;;
  run) run ;;
  convert) convert ;;
  ""|-h|--help|help) usage ;;
  *) warn "unknown command '$CMD'"; usage 1 ;;
esac
