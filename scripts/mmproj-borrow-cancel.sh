#!/usr/bin/env bash
# Called by the smoke harness after one successful text and image request.
set -eu -o pipefail
out=$1
url=$2/v1/chat/completions
slots=$3
client=0
peer=0
cleanup() {
    if (( client )); then kill "$client" 2>/dev/null || true; wait "$client" 2>/dev/null || true; fi
    if (( peer )); then kill "$peer" 2>/dev/null || true; wait "$peer" 2>/dev/null || true; fi
}
trap cleanup EXIT
post() {
    curl -fsS --max-time 100 -H 'Content-Type: application/json' --data-binary "@$1" "$url"
}
now_us() { perl -MTime::HiRes=clock_gettime,CLOCK_MONOTONIC -e 'printf "%.0f\n", 1e6*clock_gettime(CLOCK_MONOTONIC)'; }
jq '.stream=true | .cache_prompt=false | .max_tokens=512' "$out/image-request.json" >"$out/cancel-request.json"
jq '.cache_prompt=false' "$out/image-request.json" >"$out/retry-request.json"
jq '.messages[0].content="Explain long division in detail." | .cache_prompt=false | .max_tokens=192' "$out/text-request.json" >"$out/peer-request.json"
for phase in upload encode; do
    if (( slots == 2 )); then
        post "$out/peer-request.json" >"$out/peer-$phase.json" & peer=$!
        sleep 0.3
    fi
    offset=$((1 + $(stat -c %s "$out/server.log")))
    curl -fsSN --max-time 100 -H 'Content-Type: application/json' --data-binary "@$out/cancel-request.json" "$url" >"$out/disconnected-$phase.sse" & client=$!
    log="$out/cancel-$phase.log"
    for ((i=0;i<1000;i++)); do
        tail -c +"$offset" "$out/server.log" >"$log"
        grep -q "lease_${phase}_begin_us=" "$log" && break
        kill -0 "$client" || exit 1
        sleep 0.005
    done
    grep -q "lease_${phase}_begin_us=" "$log"
    before=$(now_us)
    kill "$client"; status=0; wait "$client" || status=$?; client=0
    after=$(now_us)
    [[ $status == 143 ]]
    # The scheduler can finish submitted GPU work before consuming the cancel.
    for ((i=0;i<300;i++)); do
        tail -c +"$offset" "$out/server.log" >"$log"
        if grep -q 'restored .* bytes of bank capacity' "$log" && grep -q 'cancel task, id_task =' "$log"; then break; fi
        sleep 0.05
    done
    begin=$(sed -n "s/.*lease_${phase}_begin_us=\([0-9]*\).*/\1/p" "$log")
    end=$(sed -n "s/.*lease_${phase}_end_us=\([0-9]*\).*/\1/p" "$log")
    echo "$phase: GPU phase [$begin,$end] client close [$before,$after]" | tee "$out/cancel-$phase-times.txt"
    [[ -n "$begin" && -n "$end" ]] && (( begin <= before && after <= end )) || exit 1
    task=$(sed -n 's/.*| task \([0-9]*\) | processing task.*/\1/p' "$log" | tail -1)
    [[ -n "$task" ]] && grep -Eq "cancel task, id_task = ${task}([^0-9]|$)" "$log" || exit 1
    grep -q 'restored .* bytes of bank capacity' "$log"
    if (( peer )); then wait "$peer"; peer=0; jq -e '.usage.completion_tokens > 0' "$out/peer-$phase.json" >/dev/null; fi
    post "$out/retry-request.json" >"$out/retry-$phase.json"
    jq -e --slurpfile ref "$out/image.json" '.usage.completion_tokens > 0 and .choices[0].message == $ref[0].choices[0].message' "$out/retry-$phase.json" >/dev/null
done
