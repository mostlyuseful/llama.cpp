#!/usr/bin/env bash
# Run one full-cache CPU-projector control. From the repository root:
# N_PARALLEL=1 PORT=18973 bash scripts/mmproj-borrow-control.sh
set -eu -o pipefail
: "${PORT:?}" "${N_PARALLEL:?}"
case "$N_PARALLEL" in 1|2) ;; *) exit 2 ;; esac
snap=/mnt/datenrampe/.cache/huggingface/hub/models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF/snapshots/0742705378427bf2655f4cfbbfa4cc1a03d37a97
mkdir -p .tmp
out=$(mktemp -d ".tmp/mmproj-control-${N_PARALLEL}.XXXXXX")
echo "results: $out"
url=http://127.0.0.1:$PORT
pid=0
watcher=0
cleanup() {
    if (( watcher )); then kill "$watcher" 2>/dev/null || true; wait "$watcher" 2>/dev/null || true; fi
    if (( pid )); then kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
check_load() {
    local other
    other=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | awk -F, -v ours="$pid" '$1+0 != ours {print}') || return 1
    if [[ -n "$other" ]]; then echo "other GPU client: $other"; return 1; fi
    other=$(ps -eo pid=,pcpu=,etimes=,comm= | awk -v ours="$pid" '$1 != ours && $2 >= 90 && $3 >= 2 {print}') || return 1
    if [[ -n "$other" ]]; then echo "competing CPU workload: $other"; return 1; fi
}
check_load
if ss -H -ltn "sport = :$PORT" | grep -q .; then echo 'port occupied' >&2; exit 1; fi
placement=(--no-mmproj-offload)
projector=(--mmproj "$snap/mmproj-Qwen4-35B-A3B-BF16.gguf")
cache_mib=7800
case "${MODE:-control}" in
    borrow|cancel) binary=build/bin/llama-server; placement=(--mmproj-moe-borrow) ;;
    control) binary=build/bin/llama-server ;;
    resident) binary=build/bin/llama-server; placement=(); cache_mib=${RESIDENT_MIB:?} ;;
    text-only) binary=build/bin/llama-server; placement=(--no-mmproj); projector=() ;;
    lease) binary=build/bin/test-moe-cache-lease ;;
    image-lease) binary=build/bin/test-mtmd-lease ;;
    *) exit 2 ;;
esac
diagnostic=()
if [[ ${MIXED_LOAD:-0} == 1 && ${MIXED_NO_PROMPT_CACHE:-0} == 1 ]]; then
    diagnostic=(--cache-ram 0)
    printf '%s\n' 'RSS attribution control: --cache-ram 0' >"$out/diagnostic.txt"
fi
"$binary" "${diagnostic[@]}" --host 127.0.0.1 --port "$PORT" --alias qwen4-35b-a3b-ista-iq3-xxs \
    --model "$snap/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" \
    --ple "$snap/ngram/Qwen4-35B-A3B-ngram-BF16.gguf" "${projector[@]}" \
    "${placement[@]}" --jinja --ctx-size 524288 --parallel "$N_PARALLEL" --flash-attn on \
    --cache-type-k bf16 --cache-type-v q8_0 --gpu-layers all --cpu-moe --moe-cache-mib "$cache_mib" \
    --moe-cache-cpu-share 0 --load-mode none --lazy-mode auto --fit off --spec-type none \
    --no-warmup --threads 8 --image-min-tokens 1024 -lv 4 >"$out/server.log" 2>&1 &
pid=$!
(
    while kill -0 "$pid" 2>/dev/null; do
        if ! check_load >>"$out/contention.log"; then kill "$pid" 2>/dev/null || true; exit 1; fi
        sleep 2
    done
) & watcher=$!
if [[ $binary != build/bin/llama-server ]]; then
    status=0
    wait "$pid" || status=$?
    pid=0
    [[ ! -s "$out/contention.log" ]] && exit "$status"
    exit 1
fi
for ((i=0;i<120;i++)); do
    kill -0 "$pid" || exit 1
    if curl -fs "$url/health" >"$out/health.json"; then break; fi
    sleep 1
done
jq -e '.status == "ok"' "$out/health.json" >/dev/null
base64 -w0 tools/mtmd/test-1.jpeg >"$out/image.b64"
kinds=(text image)
[[ ${MODE:-control} != text-only ]] || kinds=(text)
for kind in "${kinds[@]}"; do
    jq -n --arg kind "$kind" --rawfile img "$out/image.b64" '{model:"qwen4-35b-a3b-ista-iq3-xxs",messages:[{role:"user",content:(if $kind=="text" then "Say hello." else [{type:"text",text:"Describe the image."},{type:"image_url",image_url:{url:("data:image/jpeg;base64,"+$img)}}] end)}],max_tokens:8,temperature:0,seed:1}' >"$out/$kind-request.json"
    curl -sS --max-time 180 -H 'Content-Type: application/json' --data-binary "@$out/$kind-request.json" "$url/v1/chat/completions" >"$out/$kind.json"
    jq -e '.choices[0].finish_reason != null and .usage.completion_tokens > 0' "$out/$kind.json" >/dev/null
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv >"$out/$kind-memory.csv"
done
if [[ ${MODE:-control} == cancel ]]; then
    bash scripts/mmproj-borrow-cancel.sh "$out" "$url" "$N_PARALLEL"
fi
if [[ ${TEXT_HEAVY:-0} == 1 ]]; then
    node scripts/mmproj-text-heavy.mjs "$url" "$out" "$N_PARALLEL"
elif [[ ${MIXED_LOAD:-0} == 1 ]]; then
    magick -limit thread 1 tools/mtmd/test-1.jpeg -resize 2560x1952! -quality 90 "$out/high.jpg"
    node scripts/mmproj-mixed-load.mjs "$url" "$out" "$pid" "$N_PARALLEL" "${MODE:-control}"
elif [[ ${MODE:-control} == borrow && $N_PARALLEL == 2 ]]; then
    post() {
        curl -sS --max-time 180 -H 'Content-Type: application/json' --data-binary "@$out/$1-request.json" "$url/v1/chat/completions" >"$out/$1.json"
        jq -e '.choices[0].finish_reason != null and .usage.completion_tokens > 0' "$out/$1.json" >/dev/null
    }
    jq '.messages[0].content="Explain long division in detail." | .max_tokens=192 | .cache_prompt=false' "$out/text-request.json" >"$out/parallel-text-request.json"
    jq '.cache_prompt=false' "$out/image-request.json" >"$out/parallel-image-request.json"
    post parallel-text & first=$!
    sleep 0.3
    post parallel-image; wait "$first"
    cp "$out/parallel-image-request.json" "$out/second-image-request.json"
    post parallel-image & first=$!
    post second-image; wait "$first"
fi
[[ ! -s "$out/contention.log" ]]
