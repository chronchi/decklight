#!/usr/bin/env bash
# HTTPS on this laptop's tailnet address without root, for any project's server (the explainer books use it:
# docs/explainers/GUIDE.md, Offline). A private certificate authority restricted by X.509 name constraints to one IP
# address (it cannot vouch for any other address or name), and a server certificate for that address, good for any
# port. The phone installs ca.crt once; any server then loads server.crt and server.key.
#   bash scripts/dev/tailnet_https.sh <tailnet IP>    # makes the CA once, a fresh server certificate each run
# Files go to $TAILNET_HTTPS (default ~/.local/share/tailnet-https; ca.key never leaves the laptop). Never write the
# IP into git.
set -euo pipefail
ip=${1:?usage: tls.sh <tailnet IP>}
[[ $ip =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "tls.sh: $ip is not an IPv4 address" >&2; exit 2; }
D=${TAILNET_HTTPS:-$HOME/.local/share/tailnet-https}
mkdir -p "$D"
chmod 700 "$D"
if [[ ! -f $D/ca.key ]]; then
  openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 1825 -subj "/CN=Laptop tailnet HTTPS ($ip only)" \
    -keyout "$D/ca.key" -out "$D/ca.crt" \
    -addext "basicConstraints=critical,CA:TRUE,pathlen:0" -addext "keyUsage=critical,keyCertSign,cRLSign" \
    -addext "nameConstraints=critical,permitted;IP:$ip/255.255.255.255"
fi
openssl x509 -in "$D/ca.crt" -noout -ext nameConstraints | grep -q "IP:$ip/255.255.255.255" \
  || { echo "tls.sh: $D/ca.crt is not constrained to $ip; delete $D and run again" >&2; exit 2; }
openssl req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -subj "/CN=$ip" -keyout "$D/server.key" -out "$D/server.csr"
openssl x509 -req -in "$D/server.csr" -CA "$D/ca.crt" -CAkey "$D/ca.key" -CAcreateserial -days 397 -out "$D/server.crt" \
  -extfile <(printf "subjectAltName=IP:%s\nbasicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\nextendedKeyUsage=serverAuth\n" "$ip")
rm -f "$D/server.csr"
chmod 600 "$D"/*.key
openssl verify -CAfile "$D/ca.crt" "$D/server.crt"
echo "install on the phone (once): $D/ca.crt; servers load $D/server.crt and $D/server.key"
