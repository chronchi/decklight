# BASH_ENV of delegated OpenCode runs (scripts/dev/delegate.sh): every non-interactive bash the agent starts sources this
# first. When the reviewer has written or changed $DELEGATE_STEER since the last delivery, its text is printed once
# at the top of that command's output, so the agent reads it on its next shell call (no polling, no guessing).
# Deliveries are logged to $DELEGATE_STEER.ack. Silent and cheap otherwise (one stat).
if [ -n "${DELEGATE_STEER:-}" ] && [ -s "$DELEGATE_STEER" ]; then
  _m=$(stat -c %Y.%s "$DELEGATE_STEER" 2>/dev/null)
  _seen=$(cat "$DELEGATE_STEER.seen" 2>/dev/null)
  if [ "$_m" != "$_seen" ]; then
    printf '%s' "$_m" > "$DELEGATE_STEER.seen"
    printf '\n=== STEER FROM THE REVIEWER (%s) ===\n' "$(date -d @"${_m%.*}" +%FT%T)"
    cat "$DELEGATE_STEER"
    printf '=== END STEER: follow it now; it overrides the brief where they differ ===\n\n'
    printf '%s delivered %s bytes\n' "$(date +%FT%T)" "$(stat -c %s "$DELEGATE_STEER")" >> "$DELEGATE_STEER.ack"
  fi
  unset _m _seen
fi
